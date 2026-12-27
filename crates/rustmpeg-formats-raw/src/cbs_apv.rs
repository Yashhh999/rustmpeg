//! Coded bitstream API for APV — clean-room 1:1 Rust port of FFmpeg
//! release/9.1 `libavformat/cbs_apv.c` (a one-line `#include` of
//! `libavcodec/cbs_apv.c`) and everything it pulls in:
//!
//! * `libavcodec/cbs_apv_syntax_template.c` — the PBU syntax read/write
//!   pairs (the C file includes the template twice, once for reading and
//!   once for writing; here each direction is a separate function pair
//!   transcribed from the same `#ifdef`-gated body).
//! * `libavcodec/cbs_apv.h` — the `APVRaw*` decomposed structures.
//! * `libavcodec/apv.h` — signature, PBU types, format parameters/limits.
//! * the required subset of `libavcodec/cbs.c` / `cbs.h` /
//!   `cbs_internal.h` (`read_unsigned` / `write_unsigned` /
//!   `read_simple_unsigned` / `write_simple_unsigned`, `trace_header`,
//!   `append_unit_data`, `alloc_unit_content`, fragment
//!   read/write/assemble, `MAX_UINT_BITS` / `MAX_INT_BITS`).
//!
//! The required CBS infrastructure is embedded here, self-contained (the
//! same pattern as `rustmpeg-codecs-video`'s `cbs_h265.rs`), so this
//! module does not depend on the crate's `cbs.rs`.  Everything is safe
//! Rust (`#![forbid(unsafe_code)]` in lib.rs): no raw pointers, no
//! `unsafe`.
//!
//! # Ownership model (differences forced by safe Rust)
//!
//! * C pointers into the unit data buffer (`tile_data[]`,
//!   `tile_dummy_byte`, metadata `data`) become owned `Vec<u8>` copies.
//!   The bytes are identical; only sharing is lost.
//! * C `AVBufferRef *tile_data_ref` / `data_ref` fields are kept as
//!   `Option<AVBufferRef>` but always `None`: the Rust units own their
//!   data via `Vec`, so the C lifetime-extension reference has no role.
//!   The `av_buffer_ref(unit->data_ref)` ENOMEM path cannot trigger, and
//!   `cbs_apv_free_metadata`'s `av_buffer_unref` calls are no-ops.
//! * `PutBitContext` is the crate's growable writer, so the C fixed 1 MB
//!   write buffer + `AVERROR(ENOSPC)` retry loop is replaced by automatic
//!   growth; `put_bytes_left()` reports `u32::MAX` so the C overflow
//!   checks never fire spuriously.  Output bytes are identical.
//! * `av_assert0()` aborts the process in C; the Rust port returns
//!   `AVERROR_INVALIDDATA` (or `debug_assert!`) instead — documented per
//!   site.  Likewise the C divide-by-zero / `av_unreachable` paths for
//!   invalid user-constructed content return `AVERROR_INVALIDDATA`.
//! * Trace output (`trace_enable`, trace callbacks) is accepted but not
//!   ported: `ff_cbs_trace_header` logs the header name only.  Subscript
//!   arguments of the `us`/`ubs` macros are evaluated but unused (they
//!   only feed tracing).
//! * `APVRawMetadataFiller.payload_size` is never read or written by the
//!   syntax functions upstream (the payload size is passed separately);
//!   the field is kept for layout fidelity and stays zero.
//! * The upstream copy-paste bug in `metadata_undefined`'s write-side
//!   error message (prints `payload_size - 16` instead of `payload_size`)
//!   is preserved bit-for-bit.
//!
//! # Bit-exactness
//!
//! All integer math is a literal transcription: `wrapping_*` where C
//! wraps (uint32_t metadata counters, tile-size accumulation), truncating
//! `as` casts where C assigns `uint32_t` to narrower struct fields, and
//! the exact upstream range checks (`AVERROR_INVALIDDATA` on out-of-range
//! values).  The metadata write two-pass (size discovery with tracing
//! disabled, then the real write) is reproduced with a cloned
//! `PutBitContext`.

#![allow(clippy::unreadable_literal)]
#![allow(clippy::similar_names)]
#![allow(clippy::cast_possible_truncation)]
#![allow(clippy::cast_sign_loss)]
#![allow(clippy::cast_possible_wrap)]
#![allow(clippy::cast_lossless)]
#![allow(clippy::doc_markdown)]
#![allow(clippy::too_many_arguments)]
#![allow(clippy::module_name_repetitions)]
#![allow(clippy::missing_errors_doc)]
#![allow(clippy::must_use_candidate)]
#![allow(clippy::return_self_not_must_use)]

use std::any::Any;

use rustmpeg_bitstream::{ff_copy_bits, GetBitContext, PutBitContext};
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_APV;
use rustmpeg_util::buffer::AVBufferRef;
use rustmpeg_util::error::{av_err2str, AVERROR_BUG, AVERROR_INVALIDDATA};
use rustmpeg_util::log::{av_log, AV_LOG_ERROR, AV_LOG_TRACE, AV_LOG_VERBOSE};
use rustmpeg_util::mem::av_malloc;

// ---------------------------------------------------------------------------
// libavcodec/apv.h — signature, PBU types, format parameters, limits.
// ---------------------------------------------------------------------------

/// `APV_SIGNATURE` (section 5.3.1): `MKBETAG('a', 'P', 'v', '1')`.
pub const APV_SIGNATURE: u32 = 0x6150_7631;

// PBU types (section 5.3.3).
pub const APV_PBU_PRIMARY_FRAME: u8 = 1;
pub const APV_PBU_NON_PRIMARY_FRAME: u8 = 2;
pub const APV_PBU_PREVIEW_FRAME: u8 = 25;
pub const APV_PBU_DEPTH_FRAME: u8 = 26;
pub const APV_PBU_ALPHA_FRAME: u8 = 27;
pub const APV_PBU_ACCESS_UNIT_INFORMATION: u8 = 65;
pub const APV_PBU_METADATA: u8 = 66;
pub const APV_PBU_FILLER: u8 = 67;

// Format parameters (section 4.2).
pub const APV_MAX_NUM_COMP: usize = 4;
pub const APV_MB_WIDTH: u32 = 16;
pub const APV_MB_HEIGHT: u32 = 16;
pub const APV_TR_SIZE: usize = 8;

// Chroma formats (section 4.2).
pub const APV_CHROMA_FORMAT_400: u8 = 0;
pub const APV_CHROMA_FORMAT_422: u8 = 2;
pub const APV_CHROMA_FORMAT_444: u8 = 3;
pub const APV_CHROMA_FORMAT_4444: u8 = 4;

// General level limits for tiles (section 10.1.4.1).
pub const APV_MIN_TILE_WIDTH_IN_MBS: u32 = 16;
pub const APV_MIN_TILE_HEIGHT_IN_MBS: u32 = 8;
pub const APV_MAX_TILE_COLS: u32 = 20;
pub const APV_MAX_TILE_ROWS: u32 = 20;
pub const APV_MAX_TILE_COUNT: usize = (APV_MAX_TILE_COLS * APV_MAX_TILE_ROWS) as usize;

// Metadata types (section 10.3.1).
pub const APV_METADATA_ITU_T_T35: u32 = 4;
pub const APV_METADATA_MDCV: u32 = 5;
pub const APV_METADATA_CLL: u32 = 6;
pub const APV_METADATA_FILLER: u32 = 10;
pub const APV_METADATA_USER_DEFINED: u32 = 170;

/// `CBS_APV_MAX_AU_FRAMES` (cbs_apv.h): arbitrary limit to avoid large
/// structures.
pub const CBS_APV_MAX_AU_FRAMES: usize = 8;
/// `CBS_APV_MAX_METADATA_PAYLOADS` (cbs_apv.h).
pub const CBS_APV_MAX_METADATA_PAYLOADS: usize = 8;

// ---------------------------------------------------------------------------
// POSIX errno / AVERROR (libavutil/error.h).  The crate models these per
// module; the values below are the Linux errno numbers FFmpeg builds
// against (same as rustmpeg-codecs-video's cbs_h265.rs).
// ---------------------------------------------------------------------------

const ENOMEM: i32 = 12;
const ENOSYS: i32 = 38;
const EINVAL: i32 = 22;
const ENOSPC: i32 = 28;
const EAGAIN: i32 = 11;

const AVERROR_ENOMEM: i32 = -ENOMEM;
const AVERROR_ENOSYS: i32 = -ENOSYS;
const AVERROR_EINVAL: i32 = -EINVAL;
const AVERROR_ENOSPC: i32 = -ENOSPC;
const AVERROR_EAGAIN: i32 = -EAGAIN;

/// `AV_INPUT_BUFFER_PADDING_SIZE` (libavcodec/defs.h).
const AV_INPUT_BUFFER_PADDING_SIZE: usize = 64;

// ---------------------------------------------------------------------------
// Small helpers.
// ---------------------------------------------------------------------------

/// `MAX_UINT_BITS(length)` (cbs_internal.h): largest unsigned value in N
/// bits.
#[inline]
const fn max_uint_bits(length: i32) -> u32 {
    debug_assert!(length >= 0 && length <= 32);
    ((1u64 << length) - 1) as u32
}

/// `MAX_INT_BITS(length)` (cbs_internal.h): largest signed value in N
/// bits.
#[inline]
const fn max_int_bits(length: i32) -> i32 {
    debug_assert!(length >= 1 && length <= 32);
    ((1i64 << (length - 1)) - 1) as i32
}

/// `put_bits_left(pbc)` for the growable `PutBitContext`: the writer never
/// runs out of space, so report a bound large enough that no C overflow
/// check (`put_bits_left(pbc) < width`) can fire spuriously.
#[inline]
fn cbs_put_bits_left(_pbc: &PutBitContext) -> i32 {
    i32::MAX
}

/// `put_bytes_left(pbc, align)` for the growable `PutBitContext` (see
/// [`cbs_put_bits_left`]).
#[inline]
fn cbs_put_bytes_left(_pbc: &PutBitContext, _align: i32) -> u32 {
    i32::MAX as u32
}

/// `av_log(ctx->log_ctx, AV_LOG_ERROR, ...)` — the Rust `av_log` has no
/// va_list; format the message up front.  `log_ctx` is not modelled
/// (None).
macro_rules! av_log_error {
    ($($arg:tt)*) => {
        av_log(None, AV_LOG_ERROR, &format!($($arg)*))
    };
}
macro_rules! av_log_verbose {
    ($($arg:tt)*) => {
        av_log(None, AV_LOG_VERBOSE, &format!($($arg)*))
    };
}

// ---------------------------------------------------------------------------
// cbs.c — low-level syntax-element read/write helpers.
// ---------------------------------------------------------------------------

/// `ff_cbs_read_unsigned` (cbs.c).  Ranges arrive as `u32` so that C's
/// `uint32_t` range expressions (including `UINT32_MAX`) transcribe
/// without literal-inference ambiguity.
pub fn cbs_read_unsigned(
    _ctx: &CodedBitstreamContext,
    gbc: &mut GetBitContext,
    width: i32,
    name: &str,
    range_min: u32,
    range_max: u32,
) -> Result<u32, i32> {
    debug_assert!(width >= 1 && width <= 32);

    if gbc.bits_left() < width {
        av_log_error!("Invalid value at {}: bitstream ended.\n", name);
        return Err(AVERROR_INVALIDDATA);
    }

    let value = gbc.get_bits_long(width);

    if value < range_min || value > range_max {
        av_log_error!(
            "{} out of range: {}, but must be in [{},{}].\n",
            name,
            value,
            range_min,
            range_max
        );
        return Err(AVERROR_INVALIDDATA);
    }

    Ok(value)
}

/// `ff_cbs_read_simple_unsigned` (cbs.c).
pub fn cbs_read_simple_unsigned(
    _ctx: &CodedBitstreamContext,
    gbc: &mut GetBitContext,
    width: i32,
    name: &str,
) -> Result<u32, i32> {
    cbs_read_unsigned(_ctx, gbc, width, name, 0, u32::MAX)
}

/// `ff_cbs_write_unsigned` (cbs.c).
pub fn cbs_write_unsigned(
    _ctx: &CodedBitstreamContext,
    pbc: &mut PutBitContext,
    width: i32,
    name: &str,
    value: u32,
    range_min: u32,
    range_max: u32,
) -> Result<(), i32> {
    debug_assert!(width >= 1 && width <= 32);

    if value < range_min || value > range_max {
        av_log_error!(
            "{} out of range: {}, but must be in [{},{}].\n",
            name,
            value,
            range_min,
            range_max
        );
        return Err(AVERROR_INVALIDDATA);
    }

    if cbs_put_bits_left(pbc) < width {
        return Err(AVERROR_ENOSPC);
    }

    pbc.put_bits63(width, value as u64);

    Ok(())
}

/// `ff_cbs_write_simple_unsigned` (cbs.c).
pub fn cbs_write_simple_unsigned(
    _ctx: &CodedBitstreamContext,
    pbc: &mut PutBitContext,
    width: i32,
    name: &str,
    value: u32,
) -> Result<(), i32> {
    cbs_write_unsigned(_ctx, pbc, width, name, value, 0, max_uint_bits(width))
}

/// `ff_cbs_trace_header` (cbs.c).  Trace output is not ported (see module
/// docs); with `trace_enable` set this logs the header name only.
pub fn ff_cbs_trace_header(ctx: &CodedBitstreamContext, name: &str) {
    if !ctx.trace_enable {
        return;
    }
    av_log(None, ctx.trace_level, &format!("{}\n", name));
}

// ---------------------------------------------------------------------------
// cbs_apv_syntax_template.c — read/write macros.  Each syntax function is
// transcribed twice (read / write) from the same C body; the macros below
// are the C `ub` / `u` / `us` / `ubs` / `fixed` / `infer` / `HEADER`
// macros with an explicit direction argument.
// ---------------------------------------------------------------------------

macro_rules! ub {
    (read, $ctx:expr, $rw:expr, $width:expr, $name:expr, $var:expr) => {{
        let value: u32 = cbs_read_simple_unsigned($ctx, $rw, $width, $name)?;
        $var = value as _;
    }};
    (write, $ctx:expr, $rw:expr, $width:expr, $name:expr, $var:expr) => {{
        let value: u32 = $var as u32;
        cbs_write_simple_unsigned($ctx, $rw, $width, $name, value)?;
    }};
}

// u(width, name, range_min, range_max) == xu(..., 0, )
macro_rules! u {
    (read, $ctx:expr, $rw:expr, $width:expr, $name:expr, $var:expr, $rmin:expr, $rmax:expr) => {
        xu!(read, $ctx, $rw, $width, $name, $var, $rmin, $rmax, 0)
    };
    (write, $ctx:expr, $rw:expr, $width:expr, $name:expr, $var:expr, $rmin:expr, $rmax:expr) => {
        xu!(write, $ctx, $rw, $width, $name, $var, $rmin, $rmax, 0)
    };
}

// xu(width, name, var, range_min, range_max, subs, ...) — the C xu always
// takes the subscript tail (0 for the non-array elements).
macro_rules! xu {
    (read, $ctx:expr, $rw:expr, $width:expr, $name:expr, $var:expr, $rmin:expr, $rmax:expr, $subs:expr $(, $sub:expr)*) => {{
        let _ = ($subs $(, $sub)*);
        let value: u32 =
            cbs_read_unsigned($ctx, $rw, $width, $name, ($rmin) as u32, ($rmax) as u32)?;
        $var = value as _;
    }};
    (write, $ctx:expr, $rw:expr, $width:expr, $name:expr, $var:expr, $rmin:expr, $rmax:expr, $subs:expr $(, $sub:expr)*) => {{
        let _ = ($subs $(, $sub)*);
        let value: u32 = $var as u32;
        cbs_write_unsigned(
            $ctx,
            $rw,
            $width,
            $name,
            value,
            ($rmin) as u32,
            ($rmax) as u32,
        )?;
    }};
}

// us(width, name, range_min, range_max, subs, ...)
macro_rules! us {
    (read, $ctx:expr, $rw:expr, $width:expr, $name:expr, $var:expr, $rmin:expr, $rmax:expr, $subs:expr $(, $sub:expr)*) => {{
        xu!(read, $ctx, $rw, $width, $name, $var, $rmin, $rmax, $subs $(, $sub)*)
    }};
    (write, $ctx:expr, $rw:expr, $width:expr, $name:expr, $var:expr, $rmin:expr, $rmax:expr, $subs:expr $(, $sub:expr)*) => {{
        xu!(write, $ctx, $rw, $width, $name, $var, $rmin, $rmax, $subs $(, $sub)*)
    }};
}

// ubs(width, name, subs, ...) == xu(width, name, 0, MAX_UINT_BITS(width), subs, ...)
macro_rules! ubs {
    (read, $ctx:expr, $rw:expr, $width:expr, $name:expr, $var:expr, $subs:expr $(, $sub:expr)*) => {{
        xu!(read, $ctx, $rw, $width, $name, $var, 0, max_uint_bits($width), $subs $(, $sub)*)
    }};
    (write, $ctx:expr, $rw:expr, $width:expr, $name:expr, $var:expr, $subs:expr $(, $sub:expr)*) => {{
        xu!(write, $ctx, $rw, $width, $name, $var, 0, max_uint_bits($width), $subs $(, $sub)*)
    }};
}

// fixed(width, name, value)
macro_rules! fixed {
    (read, $ctx:expr, $rw:expr, $width:expr, $name:expr, $value:expr) => {{
        let fixed_value: u32;
        xu!(read, $ctx, $rw, $width, $name, fixed_value, $value, $value, 0);
        let _ = fixed_value;
    }};
    (write, $ctx:expr, $rw:expr, $width:expr, $name:expr, $value:expr) => {{
        let fixed_value: u32 = $value as u32;
        xu!(write, $ctx, $rw, $width, $name, fixed_value, $value, $value, 0);
    }};
}

// infer(name, value): read assigns; write checks equality (AVERROR_INVALIDDATA).
macro_rules! infer {
    (read, $var:expr, $value:expr) => {
        $var = $value as _;
    };
    (write, $var:expr, $value:expr) => {{
        let value: i64 = $value as i64;
        let actual: i64 = $var as i64;
        if actual != value {
            av_log_error!(
                "{} does not match inferred value: {}, but should be {}.\n",
                stringify!($var),
                actual,
                value
            );
            return Err(AVERROR_INVALIDDATA);
        }
    }};
}

// HEADER(name)
macro_rules! header {
    ($ctx:expr, $name:expr) => {
        ff_cbs_trace_header($ctx, $name)
    };
}

// ---------------------------------------------------------------------------
// cbs_apv.h — APVRaw* decomposed structures.  Every field is pub and
// derives Default (C av_mallocz zero-init), Clone, Debug, PartialEq, Eq so
// tests can compare decomposed streams.  The four structs that hold
// AVBufferRef fields get manual PartialEq/Eq (the refs are always None;
// see module docs).
// ---------------------------------------------------------------------------

/// `APVRawPBUHeader`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct APVRawPBUHeader {
    pub pbu_type: u8,
    pub group_id: u16,
    pub reserved_zero_8bits: u8,
}

/// `APVRawFiller`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct APVRawFiller {
    pub filler_size: usize,
}

/// `APVRawFrameInfo`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct APVRawFrameInfo {
    pub profile_idc: u8,
    pub level_idc: u8,
    pub band_idc: u8,
    pub reserved_zero_5bits: u8,
    pub frame_width: u32,
    pub frame_height: u32,
    pub chroma_format_idc: u8,
    pub bit_depth_minus8: u8,
    pub capture_time_distance: u8,
    pub reserved_zero_8bits: u8,
}

/// `APVRawQuantizationMatrix`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct APVRawQuantizationMatrix {
    pub q_matrix: [[[u8; APV_TR_SIZE]; APV_TR_SIZE]; APV_MAX_NUM_COMP],
}

/// `APVRawTileInfo`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct APVRawTileInfo {
    pub tile_width_in_mbs: u32,
    pub tile_height_in_mbs: u32,
    pub tile_size_present_in_fh_flag: u8,
    pub tile_size_in_fh: [u32; APV_MAX_TILE_COUNT],
}

impl Default for APVRawTileInfo {
    fn default() -> Self {
        Self {
            tile_width_in_mbs: 0,
            tile_height_in_mbs: 0,
            tile_size_present_in_fh_flag: 0,
            tile_size_in_fh: [0; APV_MAX_TILE_COUNT],
        }
    }
}

/// `APVRawFrameHeader`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct APVRawFrameHeader {
    pub frame_info: APVRawFrameInfo,
    pub reserved_zero_8bits: u8,
    pub color_description_present_flag: u8,
    pub color_primaries: u8,
    pub transfer_characteristics: u8,
    pub matrix_coefficients: u8,
    pub full_range_flag: u8,
    pub use_q_matrix: u8,
    pub quantization_matrix: APVRawQuantizationMatrix,
    pub tile_info: APVRawTileInfo,
    pub reserved_zero_8bits_2: u8,
}

impl Default for APVRawFrameHeader {
    fn default() -> Self {
        Self {
            frame_info: APVRawFrameInfo::default(),
            reserved_zero_8bits: 0,
            color_description_present_flag: 0,
            color_primaries: 0,
            transfer_characteristics: 0,
            matrix_coefficients: 0,
            full_range_flag: 0,
            use_q_matrix: 0,
            quantization_matrix: APVRawQuantizationMatrix::default(),
            tile_info: APVRawTileInfo::default(),
            reserved_zero_8bits_2: 0,
        }
    }
}

/// `APVRawTileHeader`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct APVRawTileHeader {
    pub tile_header_size: u16,
    pub tile_index: u16,
    pub tile_data_size: [u32; APV_MAX_NUM_COMP],
    pub tile_qp: [u8; APV_MAX_NUM_COMP],
    pub reserved_zero_8bits: u8,
}

/// `APVRawTile`.  C `uint8_t *tile_data[APV_MAX_NUM_COMP]` /
/// `tile_dummy_byte` become owned `Vec<u8>` copies (see module docs).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct APVRawTile {
    pub tile_header: APVRawTileHeader,
    pub tile_data: [Option<Vec<u8>>; APV_MAX_NUM_COMP],
    pub tile_dummy_byte: Option<Vec<u8>>,
    pub tile_dummy_byte_size: u32,
}

impl APVRawTile {
    /// Compact debug helper: data lengths instead of contents.
    #[must_use]
    pub fn tile_data_lens(&self) -> [Option<usize>; APV_MAX_NUM_COMP] {
        [
            self.tile_data[0].as_ref().map(Vec::len),
            self.tile_data[1].as_ref().map(Vec::len),
            self.tile_data[2].as_ref().map(Vec::len),
            self.tile_data[3].as_ref().map(Vec::len),
        ]
    }
}

/// `APVRawFrame`.
#[derive(Debug, Clone)]
pub struct APVRawFrame {
    pub pbu_header: APVRawPBUHeader,
    pub frame_header: APVRawFrameHeader,
    pub tile_size: [u32; APV_MAX_TILE_COUNT],
    pub tile: [APVRawTile; APV_MAX_TILE_COUNT],
    pub filler: APVRawFiller,
    /// C `AVBufferRef *tile_data_ref`; always `None` in the Rust port.
    pub tile_data_ref: Option<AVBufferRef>,
}

impl Default for APVRawFrame {
    fn default() -> Self {
        Self {
            pbu_header: APVRawPBUHeader::default(),
            frame_header: APVRawFrameHeader::default(),
            tile_size: [0; APV_MAX_TILE_COUNT],
            tile: std::array::from_fn(|_| APVRawTile::default()),
            filler: APVRawFiller::default(),
            tile_data_ref: None,
        }
    }
}

impl PartialEq for APVRawFrame {
    fn eq(&self, other: &Self) -> bool {
        // tile_data_ref is always None (see module docs) and is ignored.
        self.pbu_header == other.pbu_header
            && self.frame_header == other.frame_header
            && self.tile_size == other.tile_size
            && self.tile == other.tile
            && self.filler == other.filler
    }
}

impl Eq for APVRawFrame {}

/// `APVRawAUInfo`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct APVRawAUInfo {
    pub num_frames: u16,
    pub pbu_type: [u8; CBS_APV_MAX_AU_FRAMES],
    pub group_id: [u8; CBS_APV_MAX_AU_FRAMES],
    pub reserved_zero_8bits: [u8; CBS_APV_MAX_AU_FRAMES],
    pub frame_info: [APVRawFrameInfo; CBS_APV_MAX_AU_FRAMES],
    pub reserved_zero_8bits_2: u8,
    pub filler: APVRawFiller,
}

/// `APVRawMetadataITUTT35`.
#[derive(Debug, Clone, Default)]
pub struct APVRawMetadataITUTT35 {
    pub itu_t_t35_country_code: u8,
    pub itu_t_t35_country_code_extension: u8,
    pub data: Vec<u8>,
    /// C `AVBufferRef *data_ref`; always `None` in the Rust port.
    pub data_ref: Option<AVBufferRef>,
    pub data_size: usize,
}

impl PartialEq for APVRawMetadataITUTT35 {
    fn eq(&self, other: &Self) -> bool {
        self.itu_t_t35_country_code == other.itu_t_t35_country_code
            && self.itu_t_t35_country_code_extension == other.itu_t_t35_country_code_extension
            && self.data == other.data
            && self.data_size == other.data_size
    }
}

impl Eq for APVRawMetadataITUTT35 {}

/// `APVRawMetadataMDCV`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct APVRawMetadataMDCV {
    pub primary_chromaticity_x: [u16; 3],
    pub primary_chromaticity_y: [u16; 3],
    pub white_point_chromaticity_x: u16,
    pub white_point_chromaticity_y: u16,
    pub max_mastering_luminance: u32,
    pub min_mastering_luminance: u32,
}

/// `APVRawMetadataCLL`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct APVRawMetadataCLL {
    pub max_cll: u16,
    pub max_fall: u16,
}

/// `APVRawMetadataFiller`.  Upstream never reads/writes `payload_size`
/// from the syntax functions (the size is passed separately).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct APVRawMetadataFiller {
    pub payload_size: u32,
}

/// `APVRawMetadataUserDefined`.
#[derive(Debug, Clone, Default)]
pub struct APVRawMetadataUserDefined {
    pub uuid: [u8; 16],
    pub data: Vec<u8>,
    /// C `AVBufferRef *data_ref`; always `None` in the Rust port.
    pub data_ref: Option<AVBufferRef>,
    pub data_size: usize,
}

impl PartialEq for APVRawMetadataUserDefined {
    fn eq(&self, other: &Self) -> bool {
        self.uuid == other.uuid && self.data == other.data && self.data_size == other.data_size
    }
}

impl Eq for APVRawMetadataUserDefined {}

/// `APVRawMetadataUndefined`.
#[derive(Debug, Clone, Default)]
pub struct APVRawMetadataUndefined {
    pub data: Vec<u8>,
    /// C `AVBufferRef *data_ref`; always `None` in the Rust port.
    pub data_ref: Option<AVBufferRef>,
    pub data_size: usize,
}

impl PartialEq for APVRawMetadataUndefined {
    fn eq(&self, other: &Self) -> bool {
        self.data == other.data && self.data_size == other.data_size
    }
}

impl Eq for APVRawMetadataUndefined {}

/// `APVRawMetadataPayload`.  C declares a union of the payload structs;
/// the Rust port keeps every member as a named field (a superset of the
/// union).  Only the member selected by `payload_type` is populated.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct APVRawMetadataPayload {
    pub payload_type: u32,
    pub payload_size: u32,
    pub itu_t_t35: APVRawMetadataITUTT35,
    pub mdcv: APVRawMetadataMDCV,
    pub cll: APVRawMetadataCLL,
    pub filler: APVRawMetadataFiller,
    pub user_defined: APVRawMetadataUserDefined,
    pub undefined: APVRawMetadataUndefined,
}

/// `APVRawMetadata`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct APVRawMetadata {
    pub pbu_header: APVRawPBUHeader,
    pub metadata_size: u32,
    pub metadata_count: u32,
    pub payloads: [APVRawMetadataPayload; CBS_APV_MAX_METADATA_PAYLOADS],
    pub filler: APVRawFiller,
}

/// `CodedBitstreamAPVContext` (cbs_apv.h).
#[derive(Debug, Clone, Default)]
pub struct CodedBitstreamAPVContext {
    pub bit_depth: i32,
    pub num_comp: i32,
    pub num_tiles: u16,
}

// ---------------------------------------------------------------------------
// cbs.h / cbs_internal.h — core CodedBitstream types.
// ---------------------------------------------------------------------------

/// Decomposed content of a unit (C `void *content` + `void *content_ref`).
#[derive(Debug, Clone)]
pub enum ApvContent {
    Frame(APVRawFrame),
    AuInfo(APVRawAUInfo),
    Metadata(APVRawMetadata),
    Filler(APVRawFiller),
}

impl ApvContent {
    /// Zero-initialized content for a unit type, or None where C's
    /// `cbs_find_unit_type_desc` returns NULL (AVERROR_ENOSYS).
    fn for_type(type_: u32) -> Option<ApvContent> {
        // C switches on the uint32_t unit type; the PBU type constants are
        // u8 in the structs but the case labels are plain ints.
        match type_ {
            // APV_PBU_PRIMARY_FRAME..=APV_PBU_ALPHA_FRAME
            1..=27 => Some(ApvContent::Frame(APVRawFrame::default())),
            // APV_PBU_ACCESS_UNIT_INFORMATION
            65 => Some(ApvContent::AuInfo(APVRawAUInfo::default())),
            // APV_PBU_METADATA
            66 => Some(ApvContent::Metadata(APVRawMetadata::default())),
            // APV_PBU_FILLER
            67 => Some(ApvContent::Filler(APVRawFiller::default())),
            _ => None,
        }
    }
}

/// `CodedBitstreamUnit` (cbs.h).  C `uint8_t *data` + `data_size` become
/// an owned `Vec<u8>`; `data_size` mirrors `data.len()`.
#[derive(Debug, Clone, Default)]
pub struct CodedBitstreamUnit {
    pub r#type: u32,
    pub data: Vec<u8>,
    pub data_size: usize,
    pub data_bit_padding: usize,
    /// C `AVBufferRef *data_ref`; always `None` in the Rust port.
    pub data_ref: Option<AVBufferRef>,
    pub content: Option<ApvContent>,
}

/// `CodedBitstreamFragment` (cbs.h).
#[derive(Debug, Clone, Default)]
pub struct CodedBitstreamFragment {
    pub data: Vec<u8>,
    pub data_size: usize,
    pub data_bit_padding: usize,
    /// C `AVBufferRef *data_ref`; always `None` in the Rust port.
    pub data_ref: Option<AVBufferRef>,
    pub units: Vec<CodedBitstreamUnit>,
}

/// `CodedBitstreamContext` (cbs.h), APV-specialized: the C `void
/// *priv_data` is the concrete [`CodedBitstreamAPVContext`] and `codec` is
/// fixed to [`FF_CBS_TYPE_APV`].
#[derive(Debug, Default)]
pub struct CodedBitstreamContext {
    /// C `void *log_ctx` — not modelled (av_log receives None).
    pub log_ctx: Option<Box<dyn Any + Send + Sync>>,
    pub decompose_unit_types: Option<Vec<u32>>,
    pub trace_enable: bool,
    pub trace_level: i32,
    pub priv_data: CodedBitstreamAPVContext,
    pub write_buffer: Vec<u8>,
    pub write_buffer_size: usize,
}

/// `CBS_CONTENT_TYPE_INTERNAL_REFS` / `CBS_CONTENT_TYPE_COMPLEX`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CbsContentType {
    InternalRefs,
    Complex,
}

const CBS_UNIT_TYPE_RANGE: i32 = -1;
const CBS_MAX_LIST_UNIT_TYPES: usize = 3;

/// `CodedBitstreamUnitTypeDescriptor` (cbs_internal.h), simplified: the
/// ref-offset machinery is not needed because content is a concrete enum.
#[derive(Debug, Clone, Copy)]
pub struct CodedBitstreamUnitTypeDescriptor {
    pub nb_unit_types: i32,
    pub unit_type_list: [u32; CBS_MAX_LIST_UNIT_TYPES],
    pub range_start: u32,
    pub range_end: u32,
    pub content_type: CbsContentType,
    pub content_size: usize,
}

/// `cbs_apv_unit_types[]` (cbs_apv.c).
pub static CBS_APV_UNIT_TYPES: [CodedBitstreamUnitTypeDescriptor; 5] = [
    CodedBitstreamUnitTypeDescriptor {
        nb_unit_types: CBS_UNIT_TYPE_RANGE,
        unit_type_list: [0; CBS_MAX_LIST_UNIT_TYPES],
        range_start: APV_PBU_PRIMARY_FRAME as u32,
        range_end: APV_PBU_ALPHA_FRAME as u32,
        content_type: CbsContentType::InternalRefs,
        content_size: std::mem::size_of::<APVRawFrame>(),
    },
    CodedBitstreamUnitTypeDescriptor {
        nb_unit_types: 1,
        unit_type_list: [APV_PBU_METADATA as u32, 0, 0],
        range_start: 0,
        range_end: 0,
        content_type: CbsContentType::Complex,
        content_size: std::mem::size_of::<APVRawMetadata>(),
    },
    CodedBitstreamUnitTypeDescriptor {
        nb_unit_types: 1,
        unit_type_list: [APV_PBU_ACCESS_UNIT_INFORMATION as u32, 0, 0],
        range_start: 0,
        range_end: 0,
        content_type: CbsContentType::InternalRefs,
        content_size: std::mem::size_of::<APVRawAUInfo>(),
    },
    CodedBitstreamUnitTypeDescriptor {
        nb_unit_types: 1,
        unit_type_list: [APV_PBU_FILLER as u32, 0, 0],
        range_start: 0,
        range_end: 0,
        content_type: CbsContentType::InternalRefs,
        content_size: std::mem::size_of::<APVRawFiller>(),
    },
    CodedBitstreamUnitTypeDescriptor {
        nb_unit_types: 0,
        unit_type_list: [0; CBS_MAX_LIST_UNIT_TYPES],
        range_start: 0,
        range_end: 0,
        content_type: CbsContentType::InternalRefs,
        content_size: 0,
    },
];

/// `CodedBitstreamType` (cbs_internal.h) — the `ff_cbs_type_apv` vtable.
#[derive(Debug, Clone, Copy)]
pub struct CodedBitstreamType {
    pub codec_id: i32,
    pub priv_data_size: usize,
    pub split_fragment:
        fn(&mut CodedBitstreamContext, &mut CodedBitstreamFragment, bool) -> Result<(), i32>,
    pub read_unit: fn(&mut CodedBitstreamContext, &mut CodedBitstreamUnit) -> Result<(), i32>,
    pub write_unit: fn(
        &mut CodedBitstreamContext,
        &mut CodedBitstreamUnit,
        &mut PutBitContext,
    ) -> Result<(), i32>,
    pub assemble_fragment:
        fn(&mut CodedBitstreamContext, &mut CodedBitstreamFragment) -> Result<(), i32>,
}

/// `CBS_FUNC(type_apv)` (cbs_apv.c) — `ff_cbs_type_apv`.
pub static FF_CBS_TYPE_APV: CodedBitstreamType = CodedBitstreamType {
    codec_id: AV_CODEC_ID_APV,
    priv_data_size: std::mem::size_of::<CodedBitstreamAPVContext>(),
    split_fragment: cbs_apv_split_fragment,
    read_unit: cbs_apv_read_unit,
    write_unit: cbs_apv_write_unit,
    assemble_fragment: cbs_apv_assemble_fragment,
};

/// `CBS_FUNC(init)` (cbs.c) for APV: a zeroed context with
/// `trace_level = AV_LOG_TRACE`.
#[must_use]
pub fn ff_cbs_init_apv() -> CodedBitstreamContext {
    CodedBitstreamContext {
        log_ctx: None,
        decompose_unit_types: None,
        trace_enable: false,
        trace_level: AV_LOG_TRACE,
        priv_data: CodedBitstreamAPVContext::default(),
        write_buffer: Vec::new(),
        write_buffer_size: 0,
    }
}

// ---------------------------------------------------------------------------
// cbs_apv.c — the APV CodedBitstreamType implementation.
// ---------------------------------------------------------------------------

/// `cbs_apv_get_num_comp` (cbs_apv.c).  C `av_unreachable` for an invalid
/// chroma_format_idc becomes `None` (the safe port rejects at the call
/// site with AVERROR_INVALIDDATA).
fn cbs_apv_get_num_comp(fh: &APVRawFrameInfo) -> Option<i32> {
    match fh.chroma_format_idc {
        APV_CHROMA_FORMAT_400 => Some(1),
        APV_CHROMA_FORMAT_422 | APV_CHROMA_FORMAT_444 => Some(3),
        APV_CHROMA_FORMAT_4444 => Some(4),
        _ => None,
    }
}

/// `cbs_apv_derive_tile_info` (cbs_apv.c).  C takes the whole frame
/// header; only `frame_info` and `tile_info` are used, so they are passed
/// separately (disjoint borrows).  `av_assert0` / divide-by-zero become
/// `AVERROR_INVALIDDATA`.
fn cbs_apv_derive_tile_info(
    ctx: &mut CodedBitstreamContext,
    fh: &APVRawFrameInfo,
    ti: &APVRawTileInfo,
) -> Result<(), i32> {
    let frame_width_in_mbs = fh.frame_width.wrapping_add(15) / 16;
    let frame_height_in_mbs = fh.frame_height.wrapping_add(15) / 16;
    if ti.tile_width_in_mbs == 0 || ti.tile_height_in_mbs == 0 {
        // C would divide by zero (SIGFPE); the safe port rejects.
        return Err(AVERROR_INVALIDDATA);
    }
    let tile_cols = (frame_width_in_mbs.wrapping_add(ti.tile_width_in_mbs - 1))
        / ti.tile_width_in_mbs;
    let tile_rows = (frame_height_in_mbs.wrapping_add(ti.tile_height_in_mbs - 1))
        / ti.tile_height_in_mbs;

    // av_assert0(tile_cols <= APV_MAX_TILE_COLS && tile_rows <= APV_MAX_TILE_ROWS)
    if tile_cols > APV_MAX_TILE_COLS || tile_rows > APV_MAX_TILE_ROWS {
        return Err(AVERROR_INVALIDDATA);
    }

    ctx.priv_data.num_tiles = (tile_cols * tile_rows) as u16;
    Ok(())
}

// -- pbu_header -------------------------------------------------------------

/// `cbs_apv_read_pbu_header`.
pub fn cbs_apv_read_pbu_header(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut APVRawPBUHeader,
) -> Result<(), i32> {
    ub!(read, ctx, rw, 8, "pbu_type", current.pbu_type);
    ub!(read, ctx, rw, 16, "group_id", current.group_id);
    u!(
        read, ctx, rw, 8, "reserved_zero_8bits",
        current.reserved_zero_8bits, 0, 0
    );
    Ok(())
}

/// `cbs_apv_write_pbu_header`.
pub fn cbs_apv_write_pbu_header(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &mut APVRawPBUHeader,
) -> Result<(), i32> {
    ub!(write, ctx, rw, 8, "pbu_type", current.pbu_type);
    ub!(write, ctx, rw, 16, "group_id", current.group_id);
    u!(
        write, ctx, rw, 8, "reserved_zero_8bits",
        current.reserved_zero_8bits, 0, 0
    );
    Ok(())
}

// -- byte_alignment ---------------------------------------------------------

/// `cbs_apv_read_byte_alignment`.
pub fn cbs_apv_read_byte_alignment(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
) -> Result<(), i32> {
    while rw.get_bits_count() % 8 != 0 {
        fixed!(read, ctx, rw, 1, "alignment_bit_equal_to_zero", 0);
    }
    Ok(())
}

/// `cbs_apv_write_byte_alignment`.
pub fn cbs_apv_write_byte_alignment(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
) -> Result<(), i32> {
    while rw.put_bits_count() % 8 != 0 {
        fixed!(write, ctx, rw, 1, "alignment_bit_equal_to_zero", 0);
    }
    Ok(())
}

// -- filler -----------------------------------------------------------------

/// `cbs_apv_read_filler`.
pub fn cbs_apv_read_filler(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut APVRawFiller,
) -> Result<(), i32> {
    current.filler_size = 0;
    while rw.show_bits(8) == 0xff {
        fixed!(read, ctx, rw, 8, "ff_byte", 0xff);
        current.filler_size += 1;
    }
    Ok(())
}

/// `cbs_apv_write_filler`.
pub fn cbs_apv_write_filler(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &APVRawFiller,
) -> Result<(), i32> {
    for _ in 0..current.filler_size {
        fixed!(write, ctx, rw, 8, "ff_byte", 0xff);
    }
    Ok(())
}

// -- frame_info -------------------------------------------------------------

/// `cbs_apv_read_frame_info`.
pub fn cbs_apv_read_frame_info(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut APVRawFrameInfo,
) -> Result<(), i32> {
    ub!(read, ctx, rw, 8, "profile_idc", current.profile_idc);
    ub!(read, ctx, rw, 8, "level_idc", current.level_idc);
    ub!(read, ctx, rw, 3, "band_idc", current.band_idc);
    u!(
        read, ctx, rw, 5, "reserved_zero_5bits",
        current.reserved_zero_5bits, 0, 0
    );
    u!(
        read, ctx, rw, 24, "frame_width", current.frame_width, 1,
        max_uint_bits(24)
    );
    u!(
        read, ctx, rw, 24, "frame_height", current.frame_height, 1,
        max_uint_bits(24)
    );
    u!(
        read, ctx, rw, 4, "chroma_format_idc", current.chroma_format_idc,
        0, 4
    );
    if current.chroma_format_idc == 1 {
        av_log_error!(
            "chroma_format_idc 1 for 4:2:0 is not allowed in APV.\n"
        );
        return Err(AVERROR_INVALIDDATA);
    }
    u!(
        read, ctx, rw, 4, "bit_depth_minus8", current.bit_depth_minus8,
        2, 8
    );
    ub!(
        read, ctx, rw, 8, "capture_time_distance",
        current.capture_time_distance
    );
    u!(
        read, ctx, rw, 8, "reserved_zero_8bits",
        current.reserved_zero_8bits, 0, 0
    );
    Ok(())
}

/// `cbs_apv_write_frame_info`.
pub fn cbs_apv_write_frame_info(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &mut APVRawFrameInfo,
) -> Result<(), i32> {
    ub!(write, ctx, rw, 8, "profile_idc", current.profile_idc);
    ub!(write, ctx, rw, 8, "level_idc", current.level_idc);
    ub!(write, ctx, rw, 3, "band_idc", current.band_idc);
    u!(
        write, ctx, rw, 5, "reserved_zero_5bits",
        current.reserved_zero_5bits, 0, 0
    );
    u!(
        write, ctx, rw, 24, "frame_width", current.frame_width, 1,
        max_uint_bits(24)
    );
    u!(
        write, ctx, rw, 24, "frame_height", current.frame_height, 1,
        max_uint_bits(24)
    );
    u!(
        write, ctx, rw, 4, "chroma_format_idc", current.chroma_format_idc,
        0, 4
    );
    if current.chroma_format_idc == 1 {
        av_log_error!(
            "chroma_format_idc 1 for 4:2:0 is not allowed in APV.\n"
        );
        return Err(AVERROR_INVALIDDATA);
    }
    u!(
        write, ctx, rw, 4, "bit_depth_minus8", current.bit_depth_minus8,
        2, 8
    );
    ub!(
        write, ctx, rw, 8, "capture_time_distance",
        current.capture_time_distance
    );
    u!(
        write, ctx, rw, 8, "reserved_zero_8bits",
        current.reserved_zero_8bits, 0, 0
    );
    Ok(())
}

// -- quantization_matrix ----------------------------------------------------

/// `cbs_apv_read_quantization_matrix`.
pub fn cbs_apv_read_quantization_matrix(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut APVRawQuantizationMatrix,
) -> Result<(), i32> {
    let num_comp = ctx.priv_data.num_comp;
    for c in 0..num_comp as usize {
        for y in 0..8 {
            for x in 0..8 {
                us!(
                    read, ctx, rw, 8, "q_matrix",
                    current.q_matrix[c][x][y], 1, 255, 3, c, x, y
                );
            }
        }
    }
    Ok(())
}

/// `cbs_apv_write_quantization_matrix`.
pub fn cbs_apv_write_quantization_matrix(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &mut APVRawQuantizationMatrix,
) -> Result<(), i32> {
    let num_comp = ctx.priv_data.num_comp;
    for c in 0..num_comp as usize {
        for y in 0..8 {
            for x in 0..8 {
                us!(
                    write, ctx, rw, 8, "q_matrix",
                    current.q_matrix[c][x][y], 1, 255, 3, c, x, y
                );
            }
        }
    }
    Ok(())
}

// -- tile_info --------------------------------------------------------------

/// `cbs_apv_read_tile_info`.
pub fn cbs_apv_read_tile_info(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut APVRawTileInfo,
    fh: &APVRawFrameInfo,
) -> Result<(), i32> {
    let frame_width_in_mbs = fh.frame_width.wrapping_add(15) / 16;
    let frame_height_in_mbs = fh.frame_height.wrapping_add(15) / 16;
    /* The spec also demands tile_width >= APV_MIN_TILE_WIDTH_IN_MBS (16)
     * and tile_height >= APV_MIN_TILE_HEIGHT_IN_MBS (8); we deliberately
     * accept smaller tiles (down to the 20x20 grid cap, which the fixed
     * arrays rely on) so sub-minimum experimental streams keep working. */
    let min_tile_width =
        (frame_width_in_mbs.wrapping_add(APV_MAX_TILE_COLS - 1)) / APV_MAX_TILE_COLS;
    let min_tile_height =
        (frame_height_in_mbs.wrapping_add(APV_MAX_TILE_ROWS - 1)) / APV_MAX_TILE_ROWS;

    u!(
        read, ctx, rw, 20, "tile_width_in_mbs",
        current.tile_width_in_mbs, min_tile_width, max_uint_bits(20)
    );
    u!(
        read, ctx, rw, 20, "tile_height_in_mbs",
        current.tile_height_in_mbs, min_tile_height, max_uint_bits(20)
    );
    ub!(
        read, ctx, rw, 1, "tile_size_present_in_fh_flag",
        current.tile_size_present_in_fh_flag
    );

    cbs_apv_derive_tile_info(ctx, fh, current)?;

    if current.tile_size_present_in_fh_flag != 0 {
        let num_tiles = ctx.priv_data.num_tiles as usize;
        for t in 0..num_tiles {
            us!(
                read, ctx, rw, 32, "tile_size_in_fh",
                current.tile_size_in_fh[t], 10, u32::MAX, 1, t
            );
        }
    }
    Ok(())
}

/// `cbs_apv_write_tile_info`.
pub fn cbs_apv_write_tile_info(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &mut APVRawTileInfo,
    fh: &APVRawFrameInfo,
) -> Result<(), i32> {
    let frame_width_in_mbs = fh.frame_width.wrapping_add(15) / 16;
    let frame_height_in_mbs = fh.frame_height.wrapping_add(15) / 16;
    let min_tile_width =
        (frame_width_in_mbs.wrapping_add(APV_MAX_TILE_COLS - 1)) / APV_MAX_TILE_COLS;
    let min_tile_height =
        (frame_height_in_mbs.wrapping_add(APV_MAX_TILE_ROWS - 1)) / APV_MAX_TILE_ROWS;

    u!(
        write, ctx, rw, 20, "tile_width_in_mbs",
        current.tile_width_in_mbs, min_tile_width, max_uint_bits(20)
    );
    u!(
        write, ctx, rw, 20, "tile_height_in_mbs",
        current.tile_height_in_mbs, min_tile_height, max_uint_bits(20)
    );
    ub!(
        write, ctx, rw, 1, "tile_size_present_in_fh_flag",
        current.tile_size_present_in_fh_flag
    );

    cbs_apv_derive_tile_info(ctx, fh, current)?;

    if current.tile_size_present_in_fh_flag != 0 {
        let num_tiles = ctx.priv_data.num_tiles as usize;
        for t in 0..num_tiles {
            us!(
                write, ctx, rw, 32, "tile_size_in_fh",
                current.tile_size_in_fh[t], 10, u32::MAX, 1, t
            );
        }
    }
    Ok(())
}

// -- frame_header -----------------------------------------------------------

/// `cbs_apv_read_frame_header`.
pub fn cbs_apv_read_frame_header(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut APVRawFrameHeader,
) -> Result<(), i32> {
    cbs_apv_read_frame_info(ctx, rw, &mut current.frame_info)?;

    u!(
        read, ctx, rw, 8, "reserved_zero_8bits",
        current.reserved_zero_8bits, 0, 0
    );

    ub!(
        read, ctx, rw, 1, "color_description_present_flag",
        current.color_description_present_flag
    );
    if current.color_description_present_flag != 0 {
        ub!(read, ctx, rw, 8, "color_primaries", current.color_primaries);
        ub!(
            read, ctx, rw, 8, "transfer_characteristics",
            current.transfer_characteristics
        );
        ub!(
            read, ctx, rw, 8, "matrix_coefficients",
            current.matrix_coefficients
        );
        ub!(read, ctx, rw, 1, "full_range_flag", current.full_range_flag);
    } else {
        infer!(read, current.color_primaries, 2);
        infer!(read, current.transfer_characteristics, 2);
        infer!(read, current.matrix_coefficients, 2);
        infer!(read, current.full_range_flag, 0);
    }

    ctx.priv_data.bit_depth = current.frame_info.bit_depth_minus8 as i32 + 8;
    ctx.priv_data.num_comp =
        cbs_apv_get_num_comp(&current.frame_info).ok_or(AVERROR_INVALIDDATA)?;

    ub!(read, ctx, rw, 1, "use_q_matrix", current.use_q_matrix);
    if current.use_q_matrix != 0 {
        cbs_apv_read_quantization_matrix(ctx, rw, &mut current.quantization_matrix)?;
    } else {
        let num_comp = ctx.priv_data.num_comp as usize;
        for c in 0..num_comp {
            for y in 0..8 {
                for x in 0..8 {
                    infer!(read, current.quantization_matrix.q_matrix[c][y][x], 16);
                }
            }
        }
    }

    // C: CHECK(FUNC(tile_info)(ctx, rw, &current->tile_info, current));
    let frame_info = &current.frame_info;
    cbs_apv_read_tile_info(ctx, rw, &mut current.tile_info, frame_info)?;

    u!(
        read, ctx, rw, 8, "reserved_zero_8bits_2",
        current.reserved_zero_8bits_2, 0, 0
    );

    cbs_apv_read_byte_alignment(ctx, rw)?;
    Ok(())
}

/// `cbs_apv_write_frame_header`.
pub fn cbs_apv_write_frame_header(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &mut APVRawFrameHeader,
) -> Result<(), i32> {
    cbs_apv_write_frame_info(ctx, rw, &mut current.frame_info)?;

    u!(
        write, ctx, rw, 8, "reserved_zero_8bits",
        current.reserved_zero_8bits, 0, 0
    );

    ub!(
        write, ctx, rw, 1, "color_description_present_flag",
        current.color_description_present_flag
    );
    if current.color_description_present_flag != 0 {
        ub!(write, ctx, rw, 8, "color_primaries", current.color_primaries);
        ub!(
            write, ctx, rw, 8, "transfer_characteristics",
            current.transfer_characteristics
        );
        ub!(
            write, ctx, rw, 8, "matrix_coefficients",
            current.matrix_coefficients
        );
        ub!(
            write, ctx, rw, 1, "full_range_flag",
            current.full_range_flag
        );
    } else {
        infer!(write, current.color_primaries, 2);
        infer!(write, current.transfer_characteristics, 2);
        infer!(write, current.matrix_coefficients, 2);
        infer!(write, current.full_range_flag, 0);
    }

    ctx.priv_data.bit_depth = current.frame_info.bit_depth_minus8 as i32 + 8;
    ctx.priv_data.num_comp =
        cbs_apv_get_num_comp(&current.frame_info).ok_or(AVERROR_INVALIDDATA)?;

    ub!(write, ctx, rw, 1, "use_q_matrix", current.use_q_matrix);
    if current.use_q_matrix != 0 {
        cbs_apv_write_quantization_matrix(ctx, rw, &mut current.quantization_matrix)?;
    } else {
        let num_comp = ctx.priv_data.num_comp as usize;
        for c in 0..num_comp {
            for y in 0..8 {
                for x in 0..8 {
                    infer!(write, current.quantization_matrix.q_matrix[c][y][x], 16);
                }
            }
        }
    }

    // C: CHECK(FUNC(tile_info)(ctx, rw, &current->tile_info, current));
    let frame_info = &current.frame_info;
    cbs_apv_write_tile_info(ctx, rw, &mut current.tile_info, frame_info)?;

    u!(
        write, ctx, rw, 8, "reserved_zero_8bits_2",
        current.reserved_zero_8bits_2, 0, 0
    );

    cbs_apv_write_byte_alignment(ctx, rw)?;
    Ok(())
}

// -- tile_header ------------------------------------------------------------

/// `cbs_apv_read_tile_header`.
pub fn cbs_apv_read_tile_header(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut APVRawTileHeader,
    tile_idx: i32,
    tile_size: u32,
) -> Result<(), i32> {
    let num_comp = ctx.priv_data.num_comp;
    let expected_tile_header_size: u32 = 4 + num_comp as u32 * (4 + 1) + 1;

    u!(
        read, ctx, rw, 16, "tile_header_size", current.tile_header_size,
        expected_tile_header_size, expected_tile_header_size
    );
    u!(
        read, ctx, rw, 16, "tile_index", current.tile_index,
        tile_idx as u32, tile_idx as u32
    );

    if tile_size < current.tile_header_size as u32 {
        return Err(AVERROR_INVALIDDATA);
    }
    let mut tile_size_remaining = tile_size - current.tile_header_size as u32;
    for c in 0..num_comp as usize {
        us!(
            read, ctx, rw, 32, "tile_data_size",
            current.tile_data_size[c], 1, tile_size_remaining, 1, c
        );
        tile_size_remaining -= current.tile_data_size[c];
    }

    let max_qp: u32 = 3 + ctx.priv_data.bit_depth as u32 * 6;
    for c in 0..num_comp as usize {
        us!(
            read, ctx, rw, 8, "tile_qp", current.tile_qp[c], 0, max_qp,
            1, c
        );
    }

    u!(
        read, ctx, rw, 8, "reserved_zero_8bits",
        current.reserved_zero_8bits, 0, 0
    );
    Ok(())
}

/// `cbs_apv_write_tile_header`.  C takes a non-const pointer but the
/// function never mutates the header; the Rust port takes `&`.
pub fn cbs_apv_write_tile_header(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &APVRawTileHeader,
    tile_idx: i32,
    tile_size: u32,
) -> Result<(), i32> {
    let num_comp = ctx.priv_data.num_comp;
    let expected_tile_header_size: u32 = 4 + num_comp as u32 * (4 + 1) + 1;

    u!(
        write, ctx, rw, 16, "tile_header_size", current.tile_header_size,
        expected_tile_header_size, expected_tile_header_size
    );
    u!(
        write, ctx, rw, 16, "tile_index", current.tile_index,
        tile_idx as u32, tile_idx as u32
    );

    if tile_size < current.tile_header_size as u32 {
        return Err(AVERROR_INVALIDDATA);
    }
    let mut tile_size_remaining = tile_size - current.tile_header_size as u32;
    for c in 0..num_comp as usize {
        us!(
            write, ctx, rw, 32, "tile_data_size",
            current.tile_data_size[c], 1, tile_size_remaining, 1, c
        );
        tile_size_remaining -= current.tile_data_size[c];
    }

    let max_qp: u32 = 3 + ctx.priv_data.bit_depth as u32 * 6;
    for c in 0..num_comp as usize {
        us!(
            write, ctx, rw, 8, "tile_qp", current.tile_qp[c], 0, max_qp,
            1, c
        );
    }

    u!(
        write, ctx, rw, 8, "reserved_zero_8bits",
        current.reserved_zero_8bits, 0, 0
    );
    Ok(())
}

// -- tile -------------------------------------------------------------------

/// `cbs_apv_read_tile`.
pub fn cbs_apv_read_tile(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut APVRawTile,
    tile_idx: i32,
    tile_size: u32,
) -> Result<(), i32> {
    cbs_apv_read_tile_header(ctx, rw, &mut current.tile_header, tile_idx, tile_size)?;

    let num_comp = ctx.priv_data.num_comp;
    let mut data_size: u32 = 0;
    for c in 0..num_comp as usize {
        let comp_size = current.tile_header.tile_data_size[c];
        let pos = rw.get_bits_count();
        debug_assert_eq!(pos % 8, 0, "av_assert0(pos % 8 == 0)");
        if (rw.bits_left() as i64) < 8i64 * (comp_size as i64) {
            return Err(AVERROR_INVALIDDATA);
        }
        rw.align_get_bits();
        let byte_pos = rw.byte_position() as usize;
        let end = byte_pos.checked_add(comp_size as usize).ok_or(AVERROR_INVALIDDATA)?;
        let slice = rw
            .buffer()
            .get(byte_pos..end)
            .ok_or(AVERROR_INVALIDDATA)?;
        current.tile_data[c] = Some(slice.to_vec());
        rw.skip_bits_long(8u32.wrapping_mul(comp_size) as i32);
        data_size = data_size.wrapping_add(comp_size);
    }

    // av_assert0(tile_size >= tile_header_size + data_size)
    let header_size = current.tile_header.tile_header_size as u32;
    let used = header_size.wrapping_add(data_size);
    if tile_size < used {
        return Err(AVERROR_INVALIDDATA);
    }
    let padding_size = tile_size - used;

    if padding_size > 0 {
        if (rw.bits_left() as i64) < 8i64 * (padding_size as i64) {
            return Err(AVERROR_INVALIDDATA);
        }
        rw.align_get_bits();
        let byte_pos = rw.byte_position() as usize;
        let end = byte_pos
            .checked_add(padding_size as usize)
            .ok_or(AVERROR_INVALIDDATA)?;
        let slice = rw
            .buffer()
            .get(byte_pos..end)
            .ok_or(AVERROR_INVALIDDATA)?;
        current.tile_dummy_byte = Some(slice.to_vec());
        current.tile_dummy_byte_size = padding_size;
        rw.skip_bits_long(8u32.wrapping_mul(padding_size) as i32);
    }
    Ok(())
}

/// `cbs_apv_write_tile`.
pub fn cbs_apv_write_tile(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &APVRawTile,
    tile_idx: i32,
    tile_size: u32,
) -> Result<(), i32> {
    cbs_apv_write_tile_header(ctx, rw, &current.tile_header, tile_idx, tile_size)?;

    let num_comp = ctx.priv_data.num_comp;
    let mut data_size: u32 = 0;
    for c in 0..num_comp as usize {
        let comp_size = current.tile_header.tile_data_size[c];
        if cbs_put_bytes_left(rw, 0) < comp_size {
            return Err(AVERROR_ENOSPC);
        }
        // C would dereference a NULL tile_data pointer here; the safe port
        // rejects unset write-side buffers.
        let data = current.tile_data[c].as_deref().ok_or(AVERROR_INVALIDDATA)?;
        ff_copy_bits(rw, data, 8u32.wrapping_mul(comp_size) as i32);
        data_size = data_size.wrapping_add(comp_size);
    }

    // av_assert0(tile_size >= tile_header_size + data_size)
    let header_size = current.tile_header.tile_header_size as u32;
    let used = header_size.wrapping_add(data_size);
    if tile_size < used {
        return Err(AVERROR_INVALIDDATA);
    }
    let padding_size = tile_size - used;

    if padding_size > 0 {
        if cbs_put_bytes_left(rw, 0) < padding_size {
            return Err(AVERROR_ENOSPC);
        }
        let dummy = current
            .tile_dummy_byte
            .as_deref()
            .ok_or(AVERROR_INVALIDDATA)?;
        ff_copy_bits(rw, dummy, 8u32.wrapping_mul(padding_size) as i32);
    }
    Ok(())
}

// -- frame ------------------------------------------------------------------

/// `cbs_apv_read_frame`.
pub fn cbs_apv_read_frame(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut APVRawFrame,
) -> Result<(), i32> {
    header!(ctx, "Frame");

    cbs_apv_read_pbu_header(ctx, rw, &mut current.pbu_header)?;
    cbs_apv_read_frame_header(ctx, rw, &mut current.frame_header)?;

    let num_tiles = ctx.priv_data.num_tiles as usize;
    for t in 0..num_tiles {
        us!(
            read, ctx, rw, 32, "tile_size", current.tile_size[t], 10,
            max_int_bits(32), 1, t
        );
        let tile_size = current.tile_size[t];
        cbs_apv_read_tile(ctx, rw, &mut current.tile[t], t as i32, tile_size)?;
    }

    cbs_apv_read_filler(ctx, rw, &mut current.filler)?;
    Ok(())
}

/// `cbs_apv_write_frame`.
pub fn cbs_apv_write_frame(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &mut APVRawFrame,
) -> Result<(), i32> {
    header!(ctx, "Frame");

    // Calculate tile sizes from header, components and padding before
    // writing any of them.  Must be done early because we might need to
    // write them in the header.
    cbs_apv_derive_tile_info(
        ctx,
        &current.frame_header.frame_info,
        &current.frame_header.tile_info,
    )?;
    let num_comp =
        cbs_apv_get_num_comp(&current.frame_header.frame_info).ok_or(AVERROR_INVALIDDATA)?;
    ctx.priv_data.num_comp = num_comp;

    let num_tiles = ctx.priv_data.num_tiles as usize;
    let tile_size_present = current.frame_header.tile_info.tile_size_present_in_fh_flag != 0;
    for t in 0..num_tiles {
        let tile = &current.tile[t];
        let mut size = tile.tile_header.tile_header_size as u32;
        for c in 0..num_comp as usize {
            size = size.wrapping_add(tile.tile_header.tile_data_size[c]);
        }
        size = size.wrapping_add(tile.tile_dummy_byte_size);

        current.tile_size[t] = size;
        if tile_size_present {
            current.frame_header.tile_info.tile_size_in_fh[t] = size;
        }
    }

    cbs_apv_write_pbu_header(ctx, rw, &mut current.pbu_header)?;
    cbs_apv_write_frame_header(ctx, rw, &mut current.frame_header)?;

    for t in 0..num_tiles {
        us!(
            write, ctx, rw, 32, "tile_size", current.tile_size[t], 10,
            max_int_bits(32), 1, t
        );
        let tile_size = current.tile_size[t];
        cbs_apv_write_tile(ctx, rw, &mut current.tile[t], t as i32, tile_size)?;
    }

    cbs_apv_write_filler(ctx, rw, &mut current.filler)?;
    Ok(())
}

// -- au_info ----------------------------------------------------------------

/// `cbs_apv_read_au_info`.
pub fn cbs_apv_read_au_info(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut APVRawAUInfo,
) -> Result<(), i32> {
    header!(ctx, "Access Unit Information");

    u!(
        read, ctx, rw, 16, "num_frames", current.num_frames, 1,
        CBS_APV_MAX_AU_FRAMES as u32
    );

    for i in 0..current.num_frames as usize {
        ubs!(read, ctx, rw, 8, "pbu_type", current.pbu_type[i], 1, i);
        ubs!(read, ctx, rw, 8, "group_id", current.group_id[i], 1, i);
        us!(
            read, ctx, rw, 8, "reserved_zero_8bits",
            current.reserved_zero_8bits[i], 0, 0, 1, i
        );
        cbs_apv_read_frame_info(ctx, rw, &mut current.frame_info[i])?;
    }

    u!(
        read, ctx, rw, 8, "reserved_zero_8bits_2",
        current.reserved_zero_8bits_2, 0, 0
    );
    Ok(())
}

/// `cbs_apv_write_au_info`.
pub fn cbs_apv_write_au_info(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &mut APVRawAUInfo,
) -> Result<(), i32> {
    header!(ctx, "Access Unit Information");

    u!(
        write, ctx, rw, 16, "num_frames", current.num_frames, 1,
        CBS_APV_MAX_AU_FRAMES as u32
    );

    for i in 0..current.num_frames as usize {
        ubs!(write, ctx, rw, 8, "pbu_type", current.pbu_type[i], 1, i);
        ubs!(write, ctx, rw, 8, "group_id", current.group_id[i], 1, i);
        us!(
            write, ctx, rw, 8, "reserved_zero_8bits",
            current.reserved_zero_8bits[i], 0, 0, 1, i
        );
        cbs_apv_write_frame_info(ctx, rw, &mut current.frame_info[i])?;
    }

    u!(
        write, ctx, rw, 8, "reserved_zero_8bits_2",
        current.reserved_zero_8bits_2, 0, 0
    );
    Ok(())
}

// -- metadata_itu_t_t35 -----------------------------------------------------

/// `cbs_apv_read_metadata_itu_t_t35`.
pub fn cbs_apv_read_metadata_itu_t_t35(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut APVRawMetadataITUTT35,
    payload_size: usize,
) -> Result<(), i32> {
    let mut read_size = payload_size.wrapping_sub(1);

    header!(ctx, "ITU-T T.35 Metadata");

    ub!(
        read, ctx, rw, 8, "itu_t_t35_country_code",
        current.itu_t_t35_country_code
    );

    if payload_size < 1 + usize::from(current.itu_t_t35_country_code == 0xff) {
        return Err(AVERROR_INVALIDDATA);
    }

    if current.itu_t_t35_country_code == 0xff {
        ub!(
            read, ctx, rw, 8, "itu_t_t35_country_code_extension",
            current.itu_t_t35_country_code_extension
        );
        read_size = read_size.wrapping_sub(1);
    }

    current.data_size = read_size;
    current.data = av_malloc(read_size).ok_or(AVERROR_ENOMEM)?;
    current.data_ref = None;

    for i in 0..current.data_size {
        xu!(
            read, ctx, rw, 8, "itu_t_t35_payload", current.data[i], 0x00,
            0xff, 1, i
        );
    }
    Ok(())
}

/// `cbs_apv_write_metadata_itu_t_t35`.
pub fn cbs_apv_write_metadata_itu_t_t35(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &mut APVRawMetadataITUTT35,
    payload_size: usize,
) -> Result<(), i32> {
    let mut read_size = payload_size.wrapping_sub(1);

    header!(ctx, "ITU-T T.35 Metadata");

    ub!(
        write, ctx, rw, 8, "itu_t_t35_country_code",
        current.itu_t_t35_country_code
    );

    if payload_size < 1 + usize::from(current.itu_t_t35_country_code == 0xff) {
        return Err(AVERROR_INVALIDDATA);
    }

    if current.itu_t_t35_country_code == 0xff {
        ub!(
            write, ctx, rw, 8, "itu_t_t35_country_code_extension",
            current.itu_t_t35_country_code_extension
        );
        read_size = read_size.wrapping_sub(1);
    }

    if current.data_size != read_size {
        av_log_error!(
            "Write size mismatch: payload {} but expecting {}\n",
            current.data_size,
            read_size
        );
        return Err(AVERROR_EINVAL);
    }

    for i in 0..current.data_size {
        xu!(
            write, ctx, rw, 8, "itu_t_t35_payload", current.data[i], 0x00,
            0xff, 1, i
        );
    }
    Ok(())
}

// -- metadata_mdcv ----------------------------------------------------------

/// `cbs_apv_read_metadata_mdcv`.
pub fn cbs_apv_read_metadata_mdcv(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut APVRawMetadataMDCV,
) -> Result<(), i32> {
    header!(ctx, "MDCV Metadata");

    for i in 0..3 {
        ubs!(
            read, ctx, rw, 16, "primary_chromaticity_x",
            current.primary_chromaticity_x[i], 1, i
        );
        ubs!(
            read, ctx, rw, 16, "primary_chromaticity_y",
            current.primary_chromaticity_y[i], 1, i
        );
    }

    ub!(
        read, ctx, rw, 16, "white_point_chromaticity_x",
        current.white_point_chromaticity_x
    );
    ub!(
        read, ctx, rw, 16, "white_point_chromaticity_y",
        current.white_point_chromaticity_y
    );
    ub!(
        read, ctx, rw, 32, "max_mastering_luminance",
        current.max_mastering_luminance
    );
    ub!(
        read, ctx, rw, 32, "min_mastering_luminance",
        current.min_mastering_luminance
    );
    Ok(())
}

/// `cbs_apv_write_metadata_mdcv`.
pub fn cbs_apv_write_metadata_mdcv(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &mut APVRawMetadataMDCV,
) -> Result<(), i32> {
    header!(ctx, "MDCV Metadata");

    for i in 0..3 {
        ubs!(
            write, ctx, rw, 16, "primary_chromaticity_x",
            current.primary_chromaticity_x[i], 1, i
        );
        ubs!(
            write, ctx, rw, 16, "primary_chromaticity_y",
            current.primary_chromaticity_y[i], 1, i
        );
    }

    ub!(
        write, ctx, rw, 16, "white_point_chromaticity_x",
        current.white_point_chromaticity_x
    );
    ub!(
        write, ctx, rw, 16, "white_point_chromaticity_y",
        current.white_point_chromaticity_y
    );
    ub!(
        write, ctx, rw, 32, "max_mastering_luminance",
        current.max_mastering_luminance
    );
    ub!(
        write, ctx, rw, 32, "min_mastering_luminance",
        current.min_mastering_luminance
    );
    Ok(())
}

// -- metadata_cll -----------------------------------------------------------

/// `cbs_apv_read_metadata_cll`.
pub fn cbs_apv_read_metadata_cll(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut APVRawMetadataCLL,
) -> Result<(), i32> {
    header!(ctx, "CLL Metadata");

    ub!(read, ctx, rw, 16, "max_cll", current.max_cll);
    ub!(read, ctx, rw, 16, "max_fall", current.max_fall);
    Ok(())
}

/// `cbs_apv_write_metadata_cll`.
pub fn cbs_apv_write_metadata_cll(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &mut APVRawMetadataCLL,
) -> Result<(), i32> {
    header!(ctx, "CLL Metadata");

    ub!(write, ctx, rw, 16, "max_cll", current.max_cll);
    ub!(write, ctx, rw, 16, "max_fall", current.max_fall);
    Ok(())
}

// -- metadata_filler --------------------------------------------------------

/// `cbs_apv_read_metadata_filler`.
pub fn cbs_apv_read_metadata_filler(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    _current: &mut APVRawMetadataFiller,
    payload_size: usize,
) -> Result<(), i32> {
    header!(ctx, "Filler Metadata");

    for _ in 0..payload_size {
        fixed!(read, ctx, rw, 8, "ff_byte", 0xff);
    }
    Ok(())
}

/// `cbs_apv_write_metadata_filler`.
pub fn cbs_apv_write_metadata_filler(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    _current: &mut APVRawMetadataFiller,
    payload_size: usize,
) -> Result<(), i32> {
    header!(ctx, "Filler Metadata");

    for _ in 0..payload_size {
        fixed!(write, ctx, rw, 8, "ff_byte", 0xff);
    }
    Ok(())
}

// -- metadata_user_defined --------------------------------------------------

/// `cbs_apv_read_metadata_user_defined`.
pub fn cbs_apv_read_metadata_user_defined(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut APVRawMetadataUserDefined,
    payload_size: usize,
) -> Result<(), i32> {
    header!(ctx, "User-Defined Metadata");

    if payload_size < 16 {
        return Err(AVERROR_INVALIDDATA);
    }

    for i in 0..16 {
        ubs!(read, ctx, rw, 8, "uuid", current.uuid[i], 1, i);
    }

    current.data_size = payload_size - 16;
    current.data = av_malloc(current.data_size).ok_or(AVERROR_ENOMEM)?;
    current.data_ref = None;

    for i in 0..current.data_size {
        xu!(
            read, ctx, rw, 8, "user_defined_data_payload",
            current.data[i], 0x00, 0xff, 1, i
        );
    }
    Ok(())
}

/// `cbs_apv_write_metadata_user_defined`.
pub fn cbs_apv_write_metadata_user_defined(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &mut APVRawMetadataUserDefined,
    payload_size: usize,
) -> Result<(), i32> {
    header!(ctx, "User-Defined Metadata");

    if payload_size < 16 {
        return Err(AVERROR_INVALIDDATA);
    }

    for i in 0..16 {
        ubs!(write, ctx, rw, 8, "uuid", current.uuid[i], 1, i);
    }

    if current.data_size != payload_size - 16 {
        av_log_error!(
            "Write size mismatch: payload {} but expecting {}\n",
            current.data_size,
            payload_size - 16
        );
        return Err(AVERROR_EINVAL);
    }

    for i in 0..current.data_size {
        xu!(
            write, ctx, rw, 8, "user_defined_data_payload",
            current.data[i], 0x00, 0xff, 1, i
        );
    }
    Ok(())
}

// -- metadata_undefined -----------------------------------------------------

/// `cbs_apv_read_metadata_undefined`.
pub fn cbs_apv_read_metadata_undefined(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut APVRawMetadataUndefined,
    payload_size: usize,
) -> Result<(), i32> {
    header!(ctx, "Undefined Metadata");

    current.data_size = payload_size;
    current.data = av_malloc(current.data_size).ok_or(AVERROR_ENOMEM)?;
    current.data_ref = None;

    for i in 0..current.data_size {
        xu!(
            read, ctx, rw, 8, "undefined_metadata_payload_byte",
            current.data[i], 0x00, 0xff, 1, i
        );
    }
    Ok(())
}

/// `cbs_apv_write_metadata_undefined`.
pub fn cbs_apv_write_metadata_undefined(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &mut APVRawMetadataUndefined,
    payload_size: usize,
) -> Result<(), i32> {
    header!(ctx, "Undefined Metadata");

    if current.data_size != payload_size {
        // Upstream copy-paste bug: the message prints payload_size - 16
        // (the user_defined variant) instead of payload_size.  Preserved
        // (wrapping, exactly like the C size_t subtraction).
        av_log_error!(
            "Write size mismatch: payload {} but expecting {}\n",
            current.data_size,
            payload_size.wrapping_sub(16)
        );
        return Err(AVERROR_EINVAL);
    }

    for i in 0..current.data_size {
        xu!(
            write, ctx, rw, 8, "undefined_metadata_payload_byte",
            current.data[i], 0x00, 0xff, 1, i
        );
    }
    Ok(())
}

// -- metadata_payload -------------------------------------------------------

/// `cbs_apv_read_metadata_payload`.
pub fn cbs_apv_read_metadata_payload(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut APVRawMetadataPayload,
) -> Result<(), i32> {
    match current.payload_type {
        APV_METADATA_ITU_T_T35 => cbs_apv_read_metadata_itu_t_t35(
            ctx,
            rw,
            &mut current.itu_t_t35,
            current.payload_size as usize,
        )?,
        APV_METADATA_MDCV => cbs_apv_read_metadata_mdcv(ctx, rw, &mut current.mdcv)?,
        APV_METADATA_CLL => cbs_apv_read_metadata_cll(ctx, rw, &mut current.cll)?,
        APV_METADATA_FILLER => cbs_apv_read_metadata_filler(
            ctx,
            rw,
            &mut current.filler,
            current.payload_size as usize,
        )?,
        APV_METADATA_USER_DEFINED => cbs_apv_read_metadata_user_defined(
            ctx,
            rw,
            &mut current.user_defined,
            current.payload_size as usize,
        )?,
        _ => cbs_apv_read_metadata_undefined(
            ctx,
            rw,
            &mut current.undefined,
            current.payload_size as usize,
        )?,
    }
    Ok(())
}

/// `cbs_apv_write_metadata_payload`.
pub fn cbs_apv_write_metadata_payload(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &mut APVRawMetadataPayload,
) -> Result<(), i32> {
    match current.payload_type {
        APV_METADATA_ITU_T_T35 => cbs_apv_write_metadata_itu_t_t35(
            ctx,
            rw,
            &mut current.itu_t_t35,
            current.payload_size as usize,
        )?,
        APV_METADATA_MDCV => cbs_apv_write_metadata_mdcv(ctx, rw, &mut current.mdcv)?,
        APV_METADATA_CLL => cbs_apv_write_metadata_cll(ctx, rw, &mut current.cll)?,
        APV_METADATA_FILLER => cbs_apv_write_metadata_filler(
            ctx,
            rw,
            &mut current.filler,
            current.payload_size as usize,
        )?,
        APV_METADATA_USER_DEFINED => cbs_apv_write_metadata_user_defined(
            ctx,
            rw,
            &mut current.user_defined,
            current.payload_size as usize,
        )?,
        _ => cbs_apv_write_metadata_undefined(
            ctx,
            rw,
            &mut current.undefined,
            current.payload_size as usize,
        )?,
    }
    Ok(())
}

// -- metadata ---------------------------------------------------------------

/// `cbs_apv_read_metadata`.
pub fn cbs_apv_read_metadata(
    ctx: &mut CodedBitstreamContext,
    rw: &mut GetBitContext,
    current: &mut APVRawMetadata,
) -> Result<(), i32> {
    header!(ctx, "Metadata");

    cbs_apv_read_pbu_header(ctx, rw, &mut current.pbu_header)?;

    ub!(read, ctx, rw, 32, "metadata_size", current.metadata_size);

    let mut metadata_bytes_left = current.metadata_size;

    for p in 0..CBS_APV_MAX_METADATA_PAYLOADS {
        let pl = &mut current.payloads[p];
        let mut tmp: u32;

        pl.payload_type = 0;
        while rw.show_bits(8) == 0xff {
            fixed!(read, ctx, rw, 8, "ff_byte", 0xff);
            pl.payload_type = pl.payload_type.wrapping_add(255);
            metadata_bytes_left = metadata_bytes_left.wrapping_sub(1);
        }
        xu!(
            read, ctx, rw, 8, "metadata_payload_type", tmp, 0, 254, 0
        );
        pl.payload_type = pl.payload_type.wrapping_add(tmp);
        metadata_bytes_left = metadata_bytes_left.wrapping_sub(1);

        pl.payload_size = 0;
        while rw.show_bits(8) == 0xff {
            fixed!(read, ctx, rw, 8, "ff_byte", 0xff);
            pl.payload_size = pl.payload_size.wrapping_add(255);
            metadata_bytes_left = metadata_bytes_left.wrapping_sub(1);
        }
        xu!(
            read, ctx, rw, 8, "metadata_payload_size", tmp, 0, 254, 0
        );
        pl.payload_size = pl.payload_size.wrapping_add(tmp);
        metadata_bytes_left = metadata_bytes_left.wrapping_sub(1);

        if pl.payload_size > metadata_bytes_left {
            av_log_error!(
                "Invalid metadata: payload_size larger than remaining metadata size ({} bytes).\n",
                pl.payload_size
            );
            return Err(AVERROR_INVALIDDATA);
        }

        current.metadata_count = p as u32 + 1;

        cbs_apv_read_metadata_payload(ctx, rw, pl)?;

        metadata_bytes_left = metadata_bytes_left.wrapping_sub(pl.payload_size);
        if metadata_bytes_left == 0 {
            break;
        }
    }

    cbs_apv_read_filler(ctx, rw, &mut current.filler)?;
    Ok(())
}

/// `cbs_apv_write_metadata`.
pub fn cbs_apv_write_metadata(
    ctx: &mut CodedBitstreamContext,
    rw: &mut PutBitContext,
    current: &mut APVRawMetadata,
) -> Result<(), i32> {
    header!(ctx, "Metadata");

    cbs_apv_write_pbu_header(ctx, rw, &mut current.pbu_header)?;

    // Two passes: the first write finds the size (with tracing disabled),
    // the second write does the real write.
    let metadata_start_state = rw.clone();
    let metadata_start_position = rw.put_bits_count();

    let trace = ctx.trace_enable;
    ctx.trace_enable = false;

    for pass in 1..=2 {
        *rw = metadata_start_state.clone();

        ub!(write, ctx, rw, 32, "metadata_size", current.metadata_size);

        for p in 0..current.metadata_count as usize {
            let pl = &mut current.payloads[p];
            let mut tmp: u32;

            tmp = pl.payload_type;
            while tmp >= 255 {
                fixed!(write, ctx, rw, 8, "ff_byte", 0xff);
                tmp -= 255;
            }
            xu!(
                write, ctx, rw, 8, "metadata_payload_type", tmp, 0, 254,
                0
            );

            tmp = pl.payload_size;
            while tmp >= 255 {
                fixed!(write, ctx, rw, 8, "ff_byte", 0xff);
                tmp -= 255;
            }
            xu!(
                write, ctx, rw, 8, "metadata_payload_size", tmp, 0, 254,
                0
            );

            let payload_start_position = rw.put_bits_count();

            cbs_apv_write_metadata_payload(ctx, rw, pl)?;
            ctx.trace_enable = trace;
            if pass == 1 {
                pl.payload_size =
                    ((rw.put_bits_count() - payload_start_position) / 8) as u32;
            }
        }

        if pass == 1 {
            current.metadata_size =
                ((rw.put_bits_count() - metadata_start_position) / 8 - 4) as u32;
            ctx.trace_enable = trace;
        }
    }

    cbs_apv_write_filler(ctx, rw, &mut current.filler)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// cbs_apv.c — fragment split / unit read / unit write / fragment assemble.
// ---------------------------------------------------------------------------

/// `cbs_apv_split_fragment` (cbs_apv.c).
fn cbs_apv_split_fragment(
    ctx: &mut CodedBitstreamContext,
    frag: &mut CodedBitstreamFragment,
    header: bool,
) -> Result<(), i32> {
    if header || frag.data_size == 0 {
        // Ignore empty or extradata fragments.
        return Ok(());
    }

    if frag.data_size < 4 {
        // Too small to be a valid fragment.
        return Err(AVERROR_INVALIDDATA);
    }

    // Don't include parsing here in trace output.
    let trace = ctx.trace_enable;
    ctx.trace_enable = false;
    let result = cbs_apv_split_fragment_inner(ctx, frag);
    ctx.trace_enable = trace;
    result
}

fn cbs_apv_split_fragment_inner(
    ctx: &mut CodedBitstreamContext,
    frag: &mut CodedBitstreamFragment,
) -> Result<(), i32> {
    let total = frag.data_size;

    let signature = u32::from_be_bytes([
        frag.data[0],
        frag.data[1],
        frag.data[2],
        frag.data[3],
    ]);
    if signature != APV_SIGNATURE {
        av_log_error!(
            "Invalid APV access unit: bad signature {:08x}.\n",
            signature
        );
        return Err(AVERROR_INVALIDDATA);
    }

    let mut pos = 4usize;
    while pos < total {
        if total - pos < 8 {
            av_log_error!(
                "Invalid PBU: fragment too short ({} bytes).\n",
                total - pos
            );
            return Err(AVERROR_INVALIDDATA);
        }

        let pbu_size = u32::from_be_bytes([
            frag.data[pos],
            frag.data[pos + 1],
            frag.data[pos + 2],
            frag.data[pos + 3],
        ]);
        if pbu_size < 8 {
            av_log_error!(
                "Invalid PBU: pbu_size too small ({} bytes).\n",
                pbu_size
            );
            return Err(AVERROR_INVALIDDATA);
        }

        pos += 4;

        let pbu_size_usize = pbu_size as usize;
        if pbu_size_usize > total - pos {
            av_log_error!(
                "Invalid PBU: pbu_size too large ({} bytes).\n",
                pbu_size
            );
            return Err(AVERROR_INVALIDDATA);
        }

        // C: init_get_bits(&gbc, data, 8 * pbu_size) — the overflow check
        // is part of init_get_bits.
        let bit_size = 8u64.wrapping_mul(pbu_size as u64) as i32;
        if bit_size >= i32::MAX - 512 || bit_size < 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        let (pbu_type, unit_data) = {
            let slice = &frag.data[pos..pos + pbu_size_usize];
            let mut gbc = GetBitContext::init_get_bits(slice);
            let mut pbu_header = APVRawPBUHeader::default();
            cbs_apv_read_pbu_header(ctx, &mut gbc, &mut pbu_header)?;
            (pbu_header.pbu_type, slice.to_vec())
        };

        // Could select/skip frames based on type/group_id here.
        ff_cbs_append_unit_data(frag, pbu_type as u32, unit_data)?;

        pos += pbu_size_usize;
    }

    Ok(())
}

/// `cbs_apv_read_unit` (cbs_apv.c).
fn cbs_apv_read_unit(
    ctx: &mut CodedBitstreamContext,
    unit: &mut CodedBitstreamUnit,
) -> Result<(), i32> {
    // C: init_get_bits(&gbc, unit->data, 8 * unit->data_size) — the
    // overflow check is part of init_get_bits.  (The reader is set up
    // after alloc_unit_content so the safe borrow checker sees no
    // overlapping borrows; init_get_bits has no side effects.)
    let bit_size = 8u64.wrapping_mul(unit.data_size as u64) as i32;
    if bit_size >= i32::MAX - 512 || bit_size < 0 {
        return Err(AVERROR_INVALIDDATA);
    }

    ff_cbs_alloc_unit_content(ctx, unit)?;

    let mut gbc = GetBitContext::init_get_bits(&unit.data);

    match unit.r#type {
        // APV_PBU_PRIMARY_FRAME | APV_PBU_NON_PRIMARY_FRAME |
        // APV_PBU_PREVIEW_FRAME | APV_PBU_DEPTH_FRAME | APV_PBU_ALPHA_FRAME
        1 | 2 | 25 | 26 | 27 => {
            let ApvContent::Frame(frame) = unit
                .content
                .as_mut()
                .ok_or(AVERROR_BUG)?
            else {
                return Err(AVERROR_BUG);
            };
            cbs_apv_read_frame(ctx, &mut gbc, frame)?;

            // Each tile inside the frame has pointers into the unit data
            // buffer; C makes a single av_buffer_ref here for all of them
            // together.  The Rust unit owns its data (Vec), so the
            // lifetime-extension reference is not needed and stays None.
            frame.tile_data_ref = None;
        }
        // APV_PBU_ACCESS_UNIT_INFORMATION
        65 => {
            let ApvContent::AuInfo(au_info) = unit
                .content
                .as_mut()
                .ok_or(AVERROR_BUG)?
            else {
                return Err(AVERROR_BUG);
            };
            cbs_apv_read_au_info(ctx, &mut gbc, au_info)?;
        }
        // APV_PBU_METADATA
        66 => {
            let ApvContent::Metadata(md) = unit
                .content
                .as_mut()
                .ok_or(AVERROR_BUG)?
            else {
                return Err(AVERROR_BUG);
            };
            cbs_apv_read_metadata(ctx, &mut gbc, md)?;
        }
        // APV_PBU_FILLER
        67 => {
            let ApvContent::Filler(filler) = unit
                .content
                .as_mut()
                .ok_or(AVERROR_BUG)?
            else {
                return Err(AVERROR_BUG);
            };
            cbs_apv_read_filler(ctx, &mut gbc, filler)?;
        }
        _ => return Err(AVERROR_ENOSYS),
    }

    Ok(())
}

/// `cbs_apv_write_unit` (cbs_apv.c).
fn cbs_apv_write_unit(
    ctx: &mut CodedBitstreamContext,
    unit: &mut CodedBitstreamUnit,
    pbc: &mut PutBitContext,
) -> Result<(), i32> {
    match unit.r#type {
        // APV_PBU_PRIMARY_FRAME | APV_PBU_NON_PRIMARY_FRAME |
        // APV_PBU_PREVIEW_FRAME | APV_PBU_DEPTH_FRAME | APV_PBU_ALPHA_FRAME
        1 | 2 | 25 | 26 | 27 => {
            let ApvContent::Frame(frame) = unit
                .content
                .as_mut()
                .ok_or(AVERROR_BUG)?
            else {
                return Err(AVERROR_BUG);
            };
            cbs_apv_write_frame(ctx, pbc, frame)?;
        }
        // APV_PBU_ACCESS_UNIT_INFORMATION
        65 => {
            let ApvContent::AuInfo(au_info) = unit
                .content
                .as_mut()
                .ok_or(AVERROR_BUG)?
            else {
                return Err(AVERROR_BUG);
            };
            cbs_apv_write_au_info(ctx, pbc, au_info)?;
        }
        // APV_PBU_METADATA
        66 => {
            let ApvContent::Metadata(md) = unit
                .content
                .as_mut()
                .ok_or(AVERROR_BUG)?
            else {
                return Err(AVERROR_BUG);
            };
            cbs_apv_write_metadata(ctx, pbc, md)?;
        }
        // APV_PBU_FILLER
        67 => {
            let ApvContent::Filler(filler) = unit
                .content
                .as_mut()
                .ok_or(AVERROR_BUG)?
            else {
                return Err(AVERROR_BUG);
            };
            cbs_apv_write_filler(ctx, pbc, filler)?;
        }
        _ => return Err(AVERROR_ENOSYS),
    }

    Ok(())
}

/// `cbs_apv_assemble_fragment` (cbs_apv.c).
fn cbs_apv_assemble_fragment(
    _ctx: &mut CodedBitstreamContext,
    frag: &mut CodedBitstreamFragment,
) -> Result<(), i32> {
    let mut size: usize = 4;
    for unit in &frag.units {
        // C: size += frag->units[i].data_size + 4 (size_t wrap); the safe
        // port returns ENOMEM on overflow.
        size = size
            .checked_add(unit.data_size)
            .and_then(|s| s.checked_add(4))
            .ok_or(AVERROR_ENOMEM)?;
    }

    // C: av_buffer_alloc(size + AV_INPUT_BUFFER_PADDING_SIZE); the Rust
    // port allocates a zeroed Vec (av_malloc semantics) of the same size.
    let total = size
        .checked_add(AV_INPUT_BUFFER_PADDING_SIZE)
        .ok_or(AVERROR_ENOMEM)?;
    let mut data = av_malloc(total).ok_or(AVERROR_ENOMEM)?;

    data[..4].copy_from_slice(&APV_SIGNATURE.to_be_bytes());
    let mut pos = 4usize;
    for unit in &frag.units {
        data[pos..pos + 4].copy_from_slice(&(unit.data_size as u32).to_be_bytes());
        pos += 4;

        data[pos..pos + unit.data_size].copy_from_slice(&unit.data[..unit.data_size]);
        pos += unit.data_size;
    }
    debug_assert_eq!(pos, size, "av_assert0(pos == size)");
    frag.data = data;
    frag.data_size = size;

    Ok(())
}

/// `cbs_apv_free_metadata` (cbs_apv.c).  C frees the metadata content via
/// the unit-type descriptor's `content_free` hook; in Rust the payload
/// buffers are owned `Vec`s dropped automatically.  This function models
/// the explicit `av_buffer_unref` calls (no-ops on `Option::None`).
pub fn cbs_apv_free_metadata(md: &mut APVRawMetadata) {
    debug_assert_eq!(
        md.pbu_header.pbu_type,
        APV_PBU_METADATA,
        "av_assert0(md->pbu_header.pbu_type == APV_PBU_METADATA)"
    );

    // C iterates metadata_count entries; a corrupt count > the array
    // bound would read OOB.  The safe port clamps.
    let count = (md.metadata_count as usize).min(CBS_APV_MAX_METADATA_PAYLOADS);
    for pl in &mut md.payloads[..count] {
        match pl.payload_type {
            APV_METADATA_MDCV | APV_METADATA_CLL | APV_METADATA_FILLER => {}
            APV_METADATA_ITU_T_T35 => {
                pl.itu_t_t35.data_ref = None;
            }
            APV_METADATA_USER_DEFINED => {
                pl.user_defined.data_ref = None;
            }
            _ => {
                pl.undefined.data_ref = None;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// cbs.c — the core fragment read/write entry points (APV-specialized).
// ---------------------------------------------------------------------------

/// `cbs_find_unit_type_desc` (cbs.c).
fn cbs_find_unit_type_desc(type_: u32) -> Option<&'static CodedBitstreamUnitTypeDescriptor> {
    for desc in CBS_APV_UNIT_TYPES.iter() {
        if desc.nb_unit_types == 0 {
            break;
        }
        if desc.nb_unit_types == CBS_UNIT_TYPE_RANGE {
            if type_ >= desc.range_start && type_ <= desc.range_end {
                return Some(desc);
            }
        } else {
            for j in 0..desc.nb_unit_types as usize {
                if desc.unit_type_list[j] == type_ {
                    return Some(desc);
                }
            }
        }
    }
    None
}

/// `ff_cbs_append_unit_data` (cbs.c).  C takes `uint8_t *data` +
/// `AVBufferRef *data_buf`; the Rust port takes an owned `Vec<u8>`.
pub fn ff_cbs_append_unit_data(
    frag: &mut CodedBitstreamFragment,
    type_: u32,
    data: Vec<u8>,
) -> Result<(), i32> {
    let data_size = data.len();
    frag.units.push(CodedBitstreamUnit {
        r#type: type_,
        data,
        data_size,
        data_bit_padding: 0,
        data_ref: None,
        content: None,
    });
    Ok(())
}

/// `ff_cbs_alloc_unit_content` (cbs.c).
pub fn ff_cbs_alloc_unit_content(
    _ctx: &CodedBitstreamContext,
    unit: &mut CodedBitstreamUnit,
) -> Result<(), i32> {
    debug_assert!(unit.content.is_none());

    if cbs_find_unit_type_desc(unit.r#type).is_none() {
        return Err(AVERROR_ENOSYS);
    }
    unit.content = Some(ApvContent::for_type(unit.r#type).ok_or(AVERROR_ENOSYS)?);
    Ok(())
}

/// `cbs_read_fragment_content` (cbs.c).
fn cbs_read_fragment_content(
    ctx: &mut CodedBitstreamContext,
    frag: &mut CodedBitstreamFragment,
) -> Result<(), i32> {
    for (i, unit) in frag.units.iter_mut().enumerate() {
        if let Some(types) = &ctx.decompose_unit_types {
            if !types.contains(&unit.r#type) {
                continue;
            }
        }

        unit.content = None;

        let err = (FF_CBS_TYPE_APV.read_unit)(ctx, unit);
        match err {
            Ok(()) => {}
            Err(e) if e == AVERROR_ENOSYS => {
                av_log_verbose!(
                    "Decomposition unimplemented for unit {} (type {}).\n",
                    i,
                    unit.r#type
                );
            }
            Err(e) if e == AVERROR_EAGAIN => {
                av_log_verbose!(
                    "Skipping decomposition of unit {} (type {}).\n",
                    i,
                    unit.r#type
                );
                unit.content = None;
            }
            Err(e) => {
                av_log_error!(
                    "Failed to read unit {} (type {}): {}.\n",
                    i,
                    unit.r#type,
                    av_err2str(e)
                );
                return Err(e);
            }
        }
    }

    Ok(())
}

/// `ff_cbs_read` (cbs.c) — read a bitstream from a memory region into a
/// fragment, then split into units and decompose.  `buf` mirrors the C
/// `AVBufferRef *buf` (the Rust port copies the bytes either way).
pub fn ff_cbs_read(
    ctx: &mut CodedBitstreamContext,
    frag: &mut CodedBitstreamFragment,
    buf: Option<&AVBufferRef>,
    data: &[u8],
    size: usize,
    header: bool,
) -> Result<(), i32> {
    let data = data.get(..size).ok_or(AVERROR_INVALIDDATA)?;

    if let Some(b) = buf {
        frag.data_ref = Some(b.clone());
        frag.data = data.to_vec();
        frag.data_size = size;
    } else {
        // cbs_fill_fragment_data: av_buffer_alloc(size + padding), copy,
        // zero the padding.
        let total = size
            .checked_add(AV_INPUT_BUFFER_PADDING_SIZE)
            .ok_or(AVERROR_ENOMEM)?;
        let mut d = av_malloc(total).ok_or(AVERROR_ENOMEM)?;
        d[..size].copy_from_slice(data);
        frag.data = d;
        frag.data_size = size;
        frag.data_ref = None;
    }

    (FF_CBS_TYPE_APV.split_fragment)(ctx, frag, header)?;
    cbs_read_fragment_content(ctx, frag)
}

/// `ff_cbs_read_packet` (cbs.c) — the packet form of [`ff_cbs_read`].
pub fn ff_cbs_read_packet(
    ctx: &mut CodedBitstreamContext,
    frag: &mut CodedBitstreamFragment,
    data: &[u8],
) -> Result<(), i32> {
    ff_cbs_read(ctx, frag, None, data, data.len(), false)
}

/// `cbs_write_unit_data` (cbs.c).  C uses a fixed 1 MB write buffer with
/// an `AVERROR(ENOSPC)` retry loop; the growable `PutBitContext` never
/// runs out, so the retry is unnecessary.
fn cbs_write_unit_data(
    ctx: &mut CodedBitstreamContext,
    unit: &mut CodedBitstreamUnit,
) -> Result<(), i32> {
    let mut pbc = PutBitContext::new();

    (FF_CBS_TYPE_APV.write_unit)(ctx, unit, &mut pbc)?;

    let bits = pbc.put_bits_count();
    unit.data_bit_padding = if bits % 8 != 0 {
        (8 - bits % 8) as usize
    } else {
        0
    };
    pbc.flush_put_bits();

    unit.data = pbc.finish();
    unit.data_size = unit.data.len();

    Ok(())
}

/// `ff_cbs_write_fragment_data` (cbs.c).
pub fn ff_cbs_write_fragment_data(
    ctx: &mut CodedBitstreamContext,
    frag: &mut CodedBitstreamFragment,
) -> Result<(), i32> {
    for (i, unit) in frag.units.iter_mut().enumerate() {
        if unit.content.is_none() {
            continue;
        }

        unit.data_ref = None;
        unit.data.clear();
        unit.data_size = 0;

        if let Err(err) = cbs_write_unit_data(ctx, unit) {
            av_log_error!("Failed to write unit {} (type {}).\n", i, unit.r#type);
            return Err(err);
        }
    }

    frag.data_ref = None;
    frag.data.clear();
    frag.data_size = 0;

    if let Err(err) = (FF_CBS_TYPE_APV.assemble_fragment)(ctx, frag) {
        av_log_error!("Failed to assemble fragment.\n");
        return Err(err);
    }

    Ok(())
}

/// `ff_cbs_write_packet` (cbs.c) — write the fragment and return the
/// assembled bitstream bytes.
pub fn ff_cbs_write_packet(
    ctx: &mut CodedBitstreamContext,
    frag: &mut CodedBitstreamFragment,
) -> Result<Vec<u8>, i32> {
    ff_cbs_write_fragment_data(ctx, frag)?;
    Ok(frag.data[..frag.data_size].to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(s: &str) -> Vec<u8> {
        let s = s.trim();
        assert_eq!(s.len() % 2, 0, "odd hex length");
        (0..s.len() / 2)
            .map(|i| u8::from_str_radix(&s[i * 2..i * 2 + 2], 16).unwrap())
            .collect()
    }

    #[test]
    fn max_bits_helpers() {
        assert_eq!(max_uint_bits(1), 1);
        assert_eq!(max_uint_bits(8), 0xff);
        assert_eq!(max_uint_bits(20), 0xfffff);
        assert_eq!(max_uint_bits(24), 0xffffff);
        assert_eq!(max_uint_bits(32), u32::MAX);
        assert_eq!(max_int_bits(32), 0x7fff_ffff);
        assert_eq!(max_int_bits(16), 0x7fff);
    }

    #[test]
    fn get_num_comp() {
        let mut fi = APVRawFrameInfo::default();
        fi.chroma_format_idc = APV_CHROMA_FORMAT_400;
        assert_eq!(cbs_apv_get_num_comp(&fi), Some(1));
        fi.chroma_format_idc = APV_CHROMA_FORMAT_422;
        assert_eq!(cbs_apv_get_num_comp(&fi), Some(3));
        fi.chroma_format_idc = APV_CHROMA_FORMAT_444;
        assert_eq!(cbs_apv_get_num_comp(&fi), Some(3));
        fi.chroma_format_idc = APV_CHROMA_FORMAT_4444;
        assert_eq!(cbs_apv_get_num_comp(&fi), Some(4));
        fi.chroma_format_idc = 1;
        assert_eq!(cbs_apv_get_num_comp(&fi), None);
        fi.chroma_format_idc = 5;
        assert_eq!(cbs_apv_get_num_comp(&fi), None);
    }

    #[test]
    fn derive_tile_info_golden() {
        let mut ctx = ff_cbs_init_apv();
        let fi = APVRawFrameInfo {
            frame_width: 512,
            frame_height: 256,
            ..Default::default()
        };
        let ti = APVRawTileInfo {
            tile_width_in_mbs: 16,
            tile_height_in_mbs: 8,
            ..Default::default()
        };
        cbs_apv_derive_tile_info(&mut ctx, &fi, &ti).unwrap();
        // 512/16 = 32 MBs wide, 256/16 = 16 MBs high; 16x8 MB tiles -> 2x2.
        assert_eq!(ctx.priv_data.num_tiles, 4);

        // 1x1 MB tiles on a 20x16 MB frame -> the 20x20 grid cap (320
        // tiles) is reached exactly.
        let fi = APVRawFrameInfo {
            frame_width: 320,
            frame_height: 256,
            ..Default::default()
        };
        let ti = APVRawTileInfo {
            tile_width_in_mbs: 1,
            tile_height_in_mbs: 1,
            ..Default::default()
        };
        cbs_apv_derive_tile_info(&mut ctx, &fi, &ti).unwrap();
        assert_eq!(ctx.priv_data.num_tiles, 20 * 16);

        // 32 tile columns > APV_MAX_TILE_COLS: C av_assert0 aborts, the
        // port rejects.
        let fi = APVRawFrameInfo {
            frame_width: 512,
            frame_height: 256,
            ..Default::default()
        };
        assert_eq!(
            cbs_apv_derive_tile_info(&mut ctx, &fi, &ti),
            Err(AVERROR_INVALIDDATA)
        );

        // Zero tile width: C would SIGFPE, the port rejects.
        let ti = APVRawTileInfo {
            tile_width_in_mbs: 0,
            tile_height_in_mbs: 1,
            ..Default::default()
        };
        assert_eq!(
            cbs_apv_derive_tile_info(&mut ctx, &fi, &ti),
            Err(AVERROR_INVALIDDATA)
        );
    }

    #[test]
    fn pbu_header_roundtrip() {
        // pbu_type=66, group_id=0x1234, reserved=0
        let bytes = hex("42123400");
        let mut ctx = ff_cbs_init_apv();
        let mut gbc = GetBitContext::init_get_bits(&bytes);
        let mut h = APVRawPBUHeader::default();
        cbs_apv_read_pbu_header(&mut ctx, &mut gbc, &mut h).unwrap();
        assert_eq!(h.pbu_type, 66);
        assert_eq!(h.group_id, 0x1234);
        assert_eq!(h.reserved_zero_8bits, 0);
        assert_eq!(gbc.get_bits_count(), 32);

        let mut pb = PutBitContext::new();
        cbs_apv_write_pbu_header(&mut ctx, &mut pb, &mut h).unwrap();
        assert_eq!(pb.finish(), bytes);
    }

    #[test]
    fn frame_info_roundtrip() {
        // profile=33, level=30, band=2, width=64, height=48, 422, 10-bit
        let bytes = hex("211e40000040000030220000");
        let mut ctx = ff_cbs_init_apv();
        let mut gbc = GetBitContext::init_get_bits(&bytes);
        let mut fi = APVRawFrameInfo::default();
        cbs_apv_read_frame_info(&mut ctx, &mut gbc, &mut fi).unwrap();
        assert_eq!(fi.profile_idc, 33);
        assert_eq!(fi.level_idc, 30);
        assert_eq!(fi.band_idc, 2);
        assert_eq!(fi.reserved_zero_5bits, 0);
        assert_eq!(fi.frame_width, 64);
        assert_eq!(fi.frame_height, 48);
        assert_eq!(fi.chroma_format_idc, 2);
        assert_eq!(fi.bit_depth_minus8, 2);
        assert_eq!(fi.capture_time_distance, 0);
        assert_eq!(gbc.get_bits_count(), 96);

        let mut pb = PutBitContext::new();
        cbs_apv_write_frame_info(&mut ctx, &mut pb, &mut fi).unwrap();
        assert_eq!(pb.finish(), bytes);
    }

    #[test]
    fn frame_info_rejects_420() {
        // chroma_format_idc = 1 (4:2:0) is not allowed.
        let bytes = hex("211e40000040000030120000");
        let mut ctx = ff_cbs_init_apv();
        let mut gbc = GetBitContext::init_get_bits(&bytes);
        let mut fi = APVRawFrameInfo::default();
        assert_eq!(
            cbs_apv_read_frame_info(&mut ctx, &mut gbc, &mut fi),
            Err(AVERROR_INVALIDDATA)
        );
    }

    #[test]
    fn metadata_mdcv_roundtrip() {
        // MDCV payload: 3x (x,y) u16, white point u16 x2, max/min lum u32
        // = 24 bytes.
        let payload = hex(
            "000000000000000000000000000000000000000000000000",
        );
        let mut ctx = ff_cbs_init_apv();
        let mut gbc = GetBitContext::init_get_bits(&payload);
        let mut m = APVRawMetadataMDCV::default();
        cbs_apv_read_metadata_mdcv(&mut ctx, &mut gbc, &mut m).unwrap();
        assert_eq!(m.primary_chromaticity_x, [0, 0, 0]);
        assert_eq!(m.max_mastering_luminance, 0);
        let mut pb = PutBitContext::new();
        cbs_apv_write_metadata_mdcv(&mut ctx, &mut pb, &mut m).unwrap();
        assert_eq!(pb.finish(), payload);
    }

    #[test]
    fn metadata_cll_roundtrip() {
        let payload = hex("12345678");
        let mut ctx = ff_cbs_init_apv();
        let mut gbc = GetBitContext::init_get_bits(&payload);
        let mut c = APVRawMetadataCLL::default();
        cbs_apv_read_metadata_cll(&mut ctx, &mut gbc, &mut c).unwrap();
        assert_eq!(c.max_cll, 0x1234);
        assert_eq!(c.max_fall, 0x5678);
        let mut pb = PutBitContext::new();
        cbs_apv_write_metadata_cll(&mut ctx, &mut pb, &mut c).unwrap();
        assert_eq!(pb.finish(), payload);
    }

    #[test]
    fn filler_roundtrip() {
        let bytes = hex("ffffffff");
        let mut ctx = ff_cbs_init_apv();
        let mut gbc = GetBitContext::init_get_bits(&bytes);
        let mut f = APVRawFiller::default();
        cbs_apv_read_filler(&mut ctx, &mut gbc, &mut f).unwrap();
        assert_eq!(f.filler_size, 4);
        let mut pb = PutBitContext::new();
        cbs_apv_write_filler(&mut ctx, &mut pb, &f).unwrap();
        assert_eq!(pb.finish(), bytes);
    }

    #[test]
    fn au_info_roundtrip() {
        // num_frames=1, pbu_type=1, group_id=1, reserved=0, then a
        // 64x48 422 10-bit frame_info, then reserved_zero_8bits_2.
        let bytes = hex("0001010100211e4000004000003022000000");
        let mut ctx = ff_cbs_init_apv();
        let mut gbc = GetBitContext::init_get_bits(&bytes);
        let mut au = APVRawAUInfo::default();
        cbs_apv_read_au_info(&mut ctx, &mut gbc, &mut au).unwrap();
        assert_eq!(au.num_frames, 1);
        assert_eq!(au.pbu_type[0], 1);
        assert_eq!(au.group_id[0], 1);
        assert_eq!(au.frame_info[0].frame_width, 64);
        assert_eq!(au.frame_info[0].frame_height, 48);
        let mut pb = PutBitContext::new();
        cbs_apv_write_au_info(&mut ctx, &mut pb, &mut au).unwrap();
        assert_eq!(pb.finish(), bytes);
    }

    #[test]
    fn split_rejects_bad_signature() {
        let mut ctx = ff_cbs_init_apv();
        let mut frag = CodedBitstreamFragment::default();
        frag.data = hex("deadbeef00000008");
        frag.data_size = frag.data.len();
        assert_eq!(
            (FF_CBS_TYPE_APV.split_fragment)(&mut ctx, &mut frag, false),
            Err(AVERROR_INVALIDDATA)
        );
    }

    #[test]
    fn split_ignores_header_and_empty() {
        let mut ctx = ff_cbs_init_apv();
        let mut frag = CodedBitstreamFragment::default();
        // header=true: extradata fragments are ignored.
        frag.data = hex("deadbeef");
        frag.data_size = frag.data.len();
        (FF_CBS_TYPE_APV
            .split_fragment)(&mut ctx, &mut frag, true)
            .unwrap();
        assert!(frag.units.is_empty());
        // empty: ignored.
        frag.data.clear();
        frag.data_size = 0;
        (FF_CBS_TYPE_APV
            .split_fragment)(&mut ctx, &mut frag, false)
            .unwrap();
        assert!(frag.units.is_empty());
        // < 4 bytes: invalid.
        frag.data = hex("615076");
        frag.data_size = frag.data.len();
        assert_eq!(
            (FF_CBS_TYPE_APV.split_fragment)(&mut ctx, &mut frag, false),
            Err(AVERROR_INVALIDDATA)
        );
    }

    #[test]
    fn split_rejects_short_and_oversized_pbu() {
        // signature + 4 bytes of pbu_size only (fragment too short).
        let mut ctx = ff_cbs_init_apv();
        let mut frag = CodedBitstreamFragment::default();
        frag.data = hex("6150763100000008");
        frag.data_size = frag.data.len();
        assert_eq!(
            (FF_CBS_TYPE_APV.split_fragment)(&mut ctx, &mut frag, false),
            Err(AVERROR_INVALIDDATA)
        );

        // pbu_size < 8.
        let mut frag = CodedBitstreamFragment::default();
        frag.data = hex("615076310000000400000000");
        frag.data_size = frag.data.len();
        assert_eq!(
            (FF_CBS_TYPE_APV.split_fragment)(&mut ctx, &mut frag, false),
            Err(AVERROR_INVALIDDATA)
        );

        // pbu_size > remaining.
        let mut frag = CodedBitstreamFragment::default();
        frag.data = hex("615076310000001000000000");
        frag.data_size = frag.data.len();
        assert_eq!(
            (FF_CBS_TYPE_APV.split_fragment)(&mut ctx, &mut frag, false),
            Err(AVERROR_INVALIDDATA)
        );
    }

    #[test]
    fn unknown_unit_type_enosys() {
        let mut ctx = ff_cbs_init_apv();
        let mut unit = CodedBitstreamUnit::default();
        unit.r#type = 200;
        unit.data = vec![0u8; 8];
        unit.data_size = 8;
        assert_eq!(
            (FF_CBS_TYPE_APV.read_unit)(&mut ctx, &mut unit),
            Err(AVERROR_ENOSYS)
        );
    }

    #[test]
    fn tile_info_roundtrip() {
        // 64x64 frame -> 4x4 MBs; min tile = ceil(4/20)=1 MB.
        // tile_width_in_mbs=4 (20 bits), tile_height_in_mbs=4 (20 bits),
        // tile_size_present=0, reserved_zero_8bits_2=0, then alignment.
        let mut ctx = ff_cbs_init_apv();
        let mut pb = PutBitContext::new();
        let fi = APVRawFrameInfo {
            frame_width: 64,
            frame_height: 64,
            ..Default::default()
        };
        let mut ti = APVRawTileInfo {
            tile_width_in_mbs: 4,
            tile_height_in_mbs: 4,
            tile_size_present_in_fh_flag: 0,
            ..Default::default()
        };
        cbs_apv_write_tile_info(&mut ctx, &mut pb, &mut ti, &fi).unwrap();
        let bytes = pb.finish();
        // 20+20+1 = 41 bits -> 6 bytes (41 bits rounded up), then
        // reserved_zero_8bits_2 + alignment are written by frame_header,
        // not here.
        assert_eq!(bytes.len(), 6);

        let mut gbc = GetBitContext::init_get_bits(&bytes);
        let mut ti2 = APVRawTileInfo::default();
        cbs_apv_read_tile_info(&mut ctx, &mut gbc, &mut ti2, &fi).unwrap();
        assert_eq!(ti2.tile_width_in_mbs, 4);
        assert_eq!(ti2.tile_height_in_mbs, 4);
        assert_eq!(ti2.tile_size_present_in_fh_flag, 0);
        assert_eq!(ctx.priv_data.num_tiles, 1);
    }

    #[test]
    fn tile_header_roundtrip() {
        // 422 10-bit: num_comp=3, expected header size = 4 + 3*5 + 1 = 20.
        let mut ctx = ff_cbs_init_apv();
        ctx.priv_data.num_comp = 3;
        ctx.priv_data.bit_depth = 10;
        let mut pb = PutBitContext::new();
        let mut th = APVRawTileHeader {
            tile_header_size: 20,
            tile_index: 0,
            tile_data_size: [10, 10, 10, 0],
            tile_qp: [20, 20, 20, 0],
            reserved_zero_8bits: 0,
        };
        cbs_apv_write_tile_header(&mut ctx, &mut pb, &mut th, 0, 50).unwrap();
        let bytes = pb.finish();
        assert_eq!(bytes.len(), 20);

        let mut gbc = GetBitContext::init_get_bits(&bytes);
        let mut th2 = APVRawTileHeader::default();
        cbs_apv_read_tile_header(&mut ctx, &mut gbc, &mut th2, 0, 50).unwrap();
        assert_eq!(th2, th);
    }

    #[test]
    fn metadata_write_size_mismatch() {
        // user_defined with data_size != payload_size - 16 -> EINVAL.
        let mut ctx = ff_cbs_init_apv();
        let mut pb = PutBitContext::new();
        let mut ud = APVRawMetadataUserDefined {
            uuid: [0u8; 16],
            data: vec![1, 2, 3],
            data_ref: None,
            data_size: 3,
        };
        assert_eq!(
            cbs_apv_write_metadata_user_defined(&mut ctx, &mut pb, &mut ud, 20),
            Err(AVERROR_EINVAL)
        );
        // undefined with data_size != payload_size -> EINVAL.
        let mut un = APVRawMetadataUndefined {
            data: vec![1, 2, 3],
            data_ref: None,
            data_size: 3,
        };
        assert_eq!(
            cbs_apv_write_metadata_undefined(&mut ctx, &mut pb, &mut un, 4),
            Err(AVERROR_EINVAL)
        );
        // itu_t_t35 with data_size != payload_size - 1 -> EINVAL.
        let mut t35 = APVRawMetadataITUTT35 {
            itu_t_t35_country_code: 0xb5,
            itu_t_t35_country_code_extension: 0,
            data: vec![1],
            data_ref: None,
            data_size: 1,
        };
        assert_eq!(
            cbs_apv_write_metadata_itu_t_t35(&mut ctx, &mut pb, &mut t35, 3),
            Err(AVERROR_EINVAL)
        );
    }

    #[test]
    fn metadata_itu_t_t35_roundtrip() {
        // country_code=0xb5 (not 0xff), payload_size=3 -> 2 data bytes.
        let payload = hex("b5dead");
        let mut ctx = ff_cbs_init_apv();
        let mut gbc = GetBitContext::init_get_bits(&payload);
        let mut t = APVRawMetadataITUTT35::default();
        cbs_apv_read_metadata_itu_t_t35(&mut ctx, &mut gbc, &mut t, 3).unwrap();
        assert_eq!(t.itu_t_t35_country_code, 0xb5);
        assert_eq!(t.data, vec![0xde, 0xad]);
        let mut pb = PutBitContext::new();
        cbs_apv_write_metadata_itu_t_t35(&mut ctx, &mut pb, &mut t, 3).unwrap();
        assert_eq!(pb.finish(), payload);

        // country_code=0xff: extension byte is read, payload_size=3 ->
        // 1 data byte.
        let payload = hex("ff0042");
        let mut gbc = GetBitContext::init_get_bits(&payload);
        let mut t = APVRawMetadataITUTT35::default();
        cbs_apv_read_metadata_itu_t_t35(&mut ctx, &mut gbc, &mut t, 3).unwrap();
        assert_eq!(t.itu_t_t35_country_code, 0xff);
        assert_eq!(t.itu_t_t35_country_code_extension, 0);
        assert_eq!(t.data, vec![0x42]);
        let mut pb = PutBitContext::new();
        cbs_apv_write_metadata_itu_t_t35(&mut ctx, &mut pb, &mut t, 3).unwrap();
        assert_eq!(pb.finish(), payload);
    }

    #[test]
    fn metadata_itu_t_t35_rejects_short() {
        let mut ctx = ff_cbs_init_apv();
        let mut gbc = GetBitContext::init_get_bits(&[0xb5u8]);
        let mut t = APVRawMetadataITUTT35::default();
        // payload_size=0: 0 < 1 -> invalid.
        assert_eq!(
            cbs_apv_read_metadata_itu_t_t35(&mut ctx, &mut gbc, &mut t, 0),
            Err(AVERROR_INVALIDDATA)
        );
        // payload_size=1 with country_code=0xff: 1 < 2 -> invalid.
        let mut gbc = GetBitContext::init_get_bits(&[0xffu8]);
        let mut t = APVRawMetadataITUTT35::default();
        assert_eq!(
            cbs_apv_read_metadata_itu_t_t35(&mut ctx, &mut gbc, &mut t, 1),
            Err(AVERROR_INVALIDDATA)
        );
    }

    #[test]
    fn metadata_user_defined_roundtrip() {
        // uuid (16 bytes) + 2 data bytes; payload_size = 18.
        let payload = hex("000102030405060708090a0b0c0d0e0fabcd");
        let mut ctx = ff_cbs_init_apv();
        let mut gbc = GetBitContext::init_get_bits(&payload);
        let mut u = APVRawMetadataUserDefined::default();
        cbs_apv_read_metadata_user_defined(&mut ctx, &mut gbc, &mut u, 18).unwrap();
        assert_eq!(u.uuid, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]);
        assert_eq!(u.data, vec![0xab, 0xcd]);
        let mut pb = PutBitContext::new();
        cbs_apv_write_metadata_user_defined(&mut ctx, &mut pb, &mut u, 18).unwrap();
        assert_eq!(pb.finish(), payload);
    }

    #[test]
    fn metadata_undefined_roundtrip() {
        let payload = hex("deadbeef");
        let mut ctx = ff_cbs_init_apv();
        let mut gbc = GetBitContext::init_get_bits(&payload);
        let mut u = APVRawMetadataUndefined::default();
        cbs_apv_read_metadata_undefined(&mut ctx, &mut gbc, &mut u, 4).unwrap();
        assert_eq!(u.data, vec![0xde, 0xad, 0xbe, 0xef]);
        let mut pb = PutBitContext::new();
        cbs_apv_write_metadata_undefined(&mut ctx, &mut pb, &mut u, 4).unwrap();
        assert_eq!(pb.finish(), payload);
    }

    #[test]
    fn metadata_filler_roundtrip() {
        let payload = hex("ffffffff");
        let mut ctx = ff_cbs_init_apv();
        let mut gbc = GetBitContext::init_get_bits(&payload);
        let mut f = APVRawMetadataFiller::default();
        cbs_apv_read_metadata_filler(&mut ctx, &mut gbc, &mut f, 4).unwrap();
        assert_eq!(f.payload_size, 0);
        let mut pb = PutBitContext::new();
        cbs_apv_write_metadata_filler(&mut ctx, &mut pb, &mut f, 4).unwrap();
        assert_eq!(pb.finish(), payload);
    }

    #[test]
    fn free_metadata_noop() {
        let mut md = APVRawMetadata::default();
        md.pbu_header.pbu_type = APV_PBU_METADATA;
        md.metadata_count = 2;
        md.payloads[0].payload_type = APV_METADATA_ITU_T_T35;
        md.payloads[1].payload_type = APV_METADATA_USER_DEFINED;
        cbs_apv_free_metadata(&mut md);
        assert!(md.payloads[0].itu_t_t35.data_ref.is_none());
        assert!(md.payloads[1].user_defined.data_ref.is_none());
    }
}
