//! `libavcodec/cbs_mpeg2.c` + `cbs_mpeg2_syntax_template.c` + `cbs_mpeg2.h`
//! (+ the `avpriv_find_start_code` helper from `libavcodec/utils.c` used by
//! `cbs_mpeg2_split_fragment`) — MPEG-1/2 video coded bitstream syntax
//! (FFmpeg release/9.1).
//!
//! # Scope
//!
//! This is the MPEG-2 backend for the generic Coded Bitstream framework
//! ported in [`crate::cbs`]: the codec-specific [`CodedBitstreamType`]
//! vtable (`ff_cbs_type_mpeg2`), the raw syntax structures (`MPEG2Raw*`),
//! the read/write syntax template (the C `#include`-twice macro trick) and
//! the start-code splitter.  The generic machinery (fragments, units,
//! content management, bit-level range-checked readers, tracing) lives in
//! `cbs.rs` and is used directly.
//!
//! Ported pieces:
//!
//! * `cbs_mpeg2.h` — start-code / extension-ID constants, all `MPEG2Raw*`
//!   structures, `CodedBitstreamMPEG2Context`.
//! * `cbs_mpeg2.c` — `cbs_mpeg2_split_fragment`, `cbs_mpeg2_read_unit`,
//!   `cbs_mpeg2_write_header`, `cbs_mpeg2_write_slice`,
//!   `cbs_mpeg2_write_unit`, `cbs_mpeg2_assemble_fragment`,
//!   `cbs_mpeg2_unit_types[]`, `ff_cbs_type_mpeg2`.
//! * `cbs_mpeg2_syntax_template.c` — `sequence_header`, `user_data`,
//!   `sequence_extension`, `sequence_display_extension`,
//!   `group_of_pictures_header`, `extra_information`, `picture_header`,
//!   `picture_coding_extension`, `quant_matrix_extension`,
//!   `picture_display_extension`, `extension_data`, `slice_header`,
//!   `sequence_end`.
//! * `utils.c` — `avpriv_find_start_code` (the only start-code scanner
//!   `split_fragment` needs).
//!
//! # Rust mapping
//!
//! * The C read/write template is included twice with different macros
//!   (`READ` / `WRITE`).  Rust expresses it once: every syntax function is
//!   generic over the [`CbsRw`] trait, implemented by `GetBitContext`
//!   (read) and `PutBitContext` (write).  Field accesses go through
//!   `&mut` so the read impl stores the parsed value and the write impl
//!   serialises the current one, exactly like the C macros; `infer()`
//!   assigns on read and logs a warning on write (it never errors, as in C).
//! * C `uint8_t *` + `AVBufferRef *` pairs (`user_data`,
//!   `extra_information`, slice `data`) become owned `Vec<u8>` (the slice
//!   tail is `Option<Vec<u8>>`, `None` = the C NULL pointer).  The bytes
//!   are identical; only the refcounted sharing is lost (see "Documented
//!   limits").
//! * C `void *content` is the crate's `CbsContent` (`Box<dyn Any>`); the
//!   [`CodedBitstreamUnitTypeDescriptor`] table supplies `new_content` /
//!   `clone_content` constructors (the C `type.ref.offsets` generic
//!   `memcpy` + `AVBufferRef` re-ref machinery cannot be expressed in safe
//!   Rust — the content type's `Clone` replaces it).
//! * C `union data` of `MPEG2RawExtensionData` is a Rust enum
//!   ([`MPEG2RawExtensionDataUnion`]); the variant is selected by
//!   `extension_start_code_identifier`.
//! * Errors are the exact upstream `i32` AVERROR values; the syntax
//!   functions return `Result<(), i32>` and the vtable boundary converts
//!   back to `i32`.
//!
//! # Documented limits (forced by safe Rust / the crate type model)
//!
//! * `init_get_bits` cannot fail in Rust (the C `init_get_bits` error path
//!   for a negative bit size is unreachable: `unit->data_size` is a
//!   `usize`).  The checked [`GetBitContext`] zero-fills past the end.
//! * The slice `data_ref` (`av_buffer_ref(unit->data_ref)`) is not modelled:
//!   the tail is an owned copy.  `ff_cbs_make_unit_writable` /
//!   `ff_cbs_make_unit_refcounted` still work (the content `Clone` deep
//!   copies the tail).
//! * `cbs_mpeg2_split_fragment` copies the fragment data before scanning
//!   (safe Rust cannot hold the fragment borrow and append units at once);
//!   C shares the fragment buffer zero-copy.  The unit bytes are identical.
//! * The C fixed 1 MiB write buffer + `AVERROR(ENOSPC)` retry loop is
//!   replaced by the growable [`PutBitContext`]; the
//!   `slice->data_size + 1 > put_bits_left(pbc) / 8` check in
//!   `cbs_mpeg2_write_slice` is therefore omitted (house convention, see
//!   `cbs.rs`).  In-bounds writes are byte-identical.
//! * `av_assert0` aborts are `assert!` (panic) in Rust.
//! * `av_log` receives `None` as the AVClass context (the crate's log
//!   model); the message text is identical.
//! * Allocation failure is not modelled (Vec growth aborts on OOM).
//!
//! # Traps
//!
//! * `quant_matrix_extension` reads/writes `intra_quantiser_matrix` (the
//!   *luma* matrix) even for `load_chroma_intra_quantiser_matrix` — this is
//!   the literal release/9.1 C code (a long-standing upstream quirk);
//!   `chroma_intra_quantiser_matrix` is never touched by the template.
//!   Ported bit-exactly.
//! * `cbs_mpeg2_read_unit` rejects a slice header that consumes *exactly*
//!   all bits (`if (!get_bits_left(&gbc)) return AVERROR_INVALIDDATA;`) but
//!   accepts an overread (negative `bits_left`); the checked reader makes
//!   overreads impossible on the success path, so `pos / 8 <= data_size`
//!   always holds here.
//! * `cbs_mpeg2_split_fragment` resets `start_code = UINT32_MAX` before
//!   each `avpriv_find_start_code` call so a Sequence End at the very end
//!   of the fragment is not re-used: the trailing `00 00 01 B7` becomes a
//!   1-byte unit and the *previous* unit excludes it.
//! * `avpriv_find_start_code` returns a pointer just past the 4-byte start
//!   code (`00 00 01 XX`) and stores the whole 32-bit word in `state`;
//!   `state >> 8 == 0x000001` is the "found" test, `state & 0xff` the unit
//!   type.  The `start--` post-decrement in `split_fragment` re-scans from
//!   the current identifier byte.
//! * `nextbits(width, compare, var)` assigns `var` only when
//!   `get_bits_left(rw) >= width` (C short-circuit); the write side is
//!   `#define nextbits(width, compare, var) (var)` — it returns the field
//!   value and consumes nothing.
//! * `sequence_display_extension` patches a read colour description of 0
//!   to 2 (unknown) with a warning; the write side uses `uir` (range
//!   `[1,255]`), so a 0 written by hand is `AVERROR_INVALIDDATA`.
//! * `extra_information` / `user_data` are length-prefixed by *bit
//!   exhaustion*: the read side counts `1`-marker + 8-bit pairs until the
//!   next bit is 0 (or the unit ends), rewinds, then re-reads.  The write
//!   side emits exactly `extra_information_length` / `user_data_length`
//!   pairs plus the terminating 0 marker.
//! * The first bit after `quantiser_scale_code` is peeked as
//!   `slice_extension_flag`, so `extra_information_slice` pairs are only
//!   reachable once the slice extension (`slice_extension_flag` +
//!   `intra_slice` + `slice_picture_id_enable` + `slice_picture_id`) has
//!   been consumed — a slice whose first extra bit is 1 is a slice
//!   extension, not an extra-information pair.
//! * MPEG-2 has no emulation prevention: a `00 00 01` sequence inside user
//!   data or an extension payload is split as a new start code by
//!   `cbs_mpeg2_split_fragment` (exactly like C).  Fixtures must avoid it.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::missing_errors_doc,
    clippy::missing_panics_doc,
    clippy::must_use_candidate,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::doc_markdown,
    // C-faithful patterns:
    clippy::too_many_arguments,     // the C xuia/xsi macro signatures
    clippy::needless_range_loop,    // the C `for (i = 0; i < 64; i++)` loops
    clippy::collapsible_if,         // the C nested `if (scalable) { if (...) }`
    clippy::large_enum_variant,     // the C union (QuantMatrix is 260 bytes)
)]

use std::any::Any;
use std::sync::OnceLock;

use rustmpeg_bitstream::{GetBitContext, PutBitContext};
use rustmpeg_util::codec_par::AV_INPUT_BUFFER_PADDING_SIZE;
use rustmpeg_util::error::{averror, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME};
use rustmpeg_util::frame::AVBuffer;
use rustmpeg_util::log::{av_log, AV_LOG_ERROR, AV_LOG_WARNING};

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_MPEG2VIDEO;

use crate::cbs::{
    CbsContentType, CbsContent, CbsUnitTypeSpec, CodedBitstreamFragment, CodedBitstreamType,
    CodedBitstreamContext, CodedBitstreamUnit, CodedBitstreamUnitTypeDescriptor,
    ff_cbs_alloc_unit_content, ff_cbs_append_unit_data, ff_cbs_init, ff_cbs_read_simple_unsigned,
    ff_cbs_read_signed, ff_cbs_read_unsigned, ff_cbs_register_type, ff_cbs_trace_header,
    ff_cbs_write_signed, ff_cbs_write_simple_unsigned, ff_cbs_write_unsigned, max_int_bits,
    max_uint_bits, min_int_bits,
};

/// `AVERROR(ENOMEM)` — POSIX `ENOMEM` is 12.
pub const AVERROR_ENOMEM: i32 = averror(12);
/// `AVERROR(ENOSYS)` — POSIX `ENOSYS` is 38.
pub const AVERROR_ENOSYS: i32 = averror(38);

// ---------------------------------------------------------------------------
// cbs_mpeg2.h — start codes and extension IDs
// ---------------------------------------------------------------------------

/// `MPEG2_START_PICTURE`.
pub const MPEG2_START_PICTURE: u32 = 0x00;
/// `MPEG2_START_SLICE_MIN`.
pub const MPEG2_START_SLICE_MIN: u32 = 0x01;
/// `MPEG2_START_SLICE_MAX`.
pub const MPEG2_START_SLICE_MAX: u32 = 0xaf;
/// `MPEG2_START_USER_DATA`.
pub const MPEG2_START_USER_DATA: u32 = 0xb2;
/// `MPEG2_START_SEQUENCE_HEADER`.
pub const MPEG2_START_SEQUENCE_HEADER: u32 = 0xb3;
/// `MPEG2_START_SEQUENCE_ERROR`.
pub const MPEG2_START_SEQUENCE_ERROR: u32 = 0xb4;
/// `MPEG2_START_EXTENSION`.
pub const MPEG2_START_EXTENSION: u32 = 0xb5;
/// `MPEG2_START_SEQUENCE_END`.
pub const MPEG2_START_SEQUENCE_END: u32 = 0xb7;
/// `MPEG2_START_GROUP`.
pub const MPEG2_START_GROUP: u32 = 0xb8;

/// `MPEG2_START_IS_SLICE(type)`.
#[inline]
pub const fn mpeg2_start_is_slice(type_: u32) -> bool {
    type_ >= MPEG2_START_SLICE_MIN && type_ <= MPEG2_START_SLICE_MAX
}

/// `MPEG2_EXTENSION_SEQUENCE`.
pub const MPEG2_EXTENSION_SEQUENCE: u32 = 0x1;
/// `MPEG2_EXTENSION_SEQUENCE_DISPLAY`.
pub const MPEG2_EXTENSION_SEQUENCE_DISPLAY: u32 = 0x2;
/// `MPEG2_EXTENSION_QUANT_MATRIX`.
pub const MPEG2_EXTENSION_QUANT_MATRIX: u32 = 0x3;
/// `MPEG2_EXTENSION_COPYRIGHT`.
pub const MPEG2_EXTENSION_COPYRIGHT: u32 = 0x4;
/// `MPEG2_EXTENSION_SEQUENCE_SCALABLE`.
pub const MPEG2_EXTENSION_SEQUENCE_SCALABLE: u32 = 0x5;
/// `MPEG2_EXTENSION_PICTURE_DISPLAY`.
pub const MPEG2_EXTENSION_PICTURE_DISPLAY: u32 = 0x7;
/// `MPEG2_EXTENSION_PICTURE_CODING`.
pub const MPEG2_EXTENSION_PICTURE_CODING: u32 = 0x8;
/// `MPEG2_EXTENSION_PICTURE_SPATIAL_SCALABLE`.
pub const MPEG2_EXTENSION_PICTURE_SPATIAL_SCALABLE: u32 = 0x9;
/// `MPEG2_EXTENSION_PICTURE_TEMPORAL_SCALABLE`.
pub const MPEG2_EXTENSION_PICTURE_TEMPORAL_SCALABLE: u32 = 0xa;
/// `MPEG2_EXTENSION_CAMERA_PARAMETERS`.
pub const MPEG2_EXTENSION_CAMERA_PARAMETERS: u32 = 0xb;
/// `MPEG2_EXTENSION_ITU_T`.
pub const MPEG2_EXTENSION_ITU_T: u32 = 0xc;

// ---------------------------------------------------------------------------
// utils.c — avpriv_find_start_code
// ---------------------------------------------------------------------------

/// `avpriv_find_start_code` (`libavcodec/utils.c`), ported literally
/// (sliding 32-bit state, the 3-byte priming loop and the
/// `FFMIN(p, end) - 4` rewind).
///
/// Scans `data[pos..end]` for the next `00 00 01` start code.  Returns the
/// position just past the 4-byte start code (`00 00 01 XX`) and stores the
/// whole 32-bit word in `*state` (`state >> 8 == 0x000001` when found,
/// `state & 0xff` is the identifier byte).  When no start code is found the
/// return is `end` and `*state` is the last 4 bytes scanned.
///
/// # Panics
///
/// Panics if `pos > end` or `end > data.len()` (C `av_assert0(p <= end)`
/// plus the slice contract).
pub fn avpriv_find_start_code(data: &[u8], mut pos: usize, end: usize, state: &mut u32) -> usize {
    // av_assert0(p <= end); if (p >= end) return end;
    assert!(pos <= end, "avpriv_find_start_code: pos > end");
    assert!(end <= data.len(), "avpriv_find_start_code: end > data.len()");
    if pos >= end {
        return end;
    }

    for _ in 0..3 {
        let tmp = state.wrapping_shl(8);
        // *state = tmp + *(p++);
        *state = tmp.wrapping_add(u32::from(data[pos]));
        pos += 1;
        if tmp == 0x100 || pos == end {
            return pos;
        }
    }

    while pos < end {
        // if (p[-1] > 1) p += 3; else if (p[-2]) p += 2;
        // else if (p[-3]|(p[-1]-1)) p++; else { p++; break; }
        if data[pos - 1] > 1 {
            pos += 3;
        } else if data[pos - 2] != 0 {
            pos += 2;
        } else if data[pos - 3] != 0 || data[pos - 1] != 1 {
            pos += 1;
        } else {
            pos += 1;
            break;
        }
    }

    // p = FFMIN(p, end) - 4; *state = AV_RB32(p); return p + 4;
    // The priming loop guarantees pos >= 3 and end >= 4 here, so the
    // subtraction cannot underflow (C relies on the same invariant).
    let p = pos.min(end) - 4;
    *state = u32::from_be_bytes([data[p], data[p + 1], data[p + 2], data[p + 3]]);
    p + 4
}

// ---------------------------------------------------------------------------
// cbs_mpeg2.h — raw syntax structures (field types/order exact)
// ---------------------------------------------------------------------------

/// `MPEG2RawSequenceHeader`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MPEG2RawSequenceHeader {
    pub sequence_header_code: u8,
    pub horizontal_size_value: u16,
    pub vertical_size_value: u16,
    pub aspect_ratio_information: u8,
    pub frame_rate_code: u8,
    pub bit_rate_value: u32,
    pub vbv_buffer_size_value: u16,
    pub constrained_parameters_flag: u8,
    pub load_intra_quantiser_matrix: u8,
    pub intra_quantiser_matrix: [u8; 64],
    pub load_non_intra_quantiser_matrix: u8,
    pub non_intra_quantiser_matrix: [u8; 64],
}

impl Default for MPEG2RawSequenceHeader {
    fn default() -> Self {
        // [u8; 64] does not implement Default; the C content is av_mallocz'd.
        Self {
            sequence_header_code: 0,
            horizontal_size_value: 0,
            vertical_size_value: 0,
            aspect_ratio_information: 0,
            frame_rate_code: 0,
            bit_rate_value: 0,
            vbv_buffer_size_value: 0,
            constrained_parameters_flag: 0,
            load_intra_quantiser_matrix: 0,
            intra_quantiser_matrix: [0; 64],
            load_non_intra_quantiser_matrix: 0,
            non_intra_quantiser_matrix: [0; 64],
        }
    }
}

/// `MPEG2RawUserData`.
///
/// C: `uint8_t *user_data` + `AVBufferRef *user_data_ref` +
/// `size_t user_data_length`.  Rust owns the bytes in `user_data`
/// (`user_data_ref` is not modelled; the `Vec` keeps them alive).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MPEG2RawUserData {
    pub user_data_start_code: u8,
    pub user_data: Vec<u8>,
    pub user_data_length: usize,
}

/// `MPEG2RawSequenceExtension`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MPEG2RawSequenceExtension {
    pub profile_and_level_indication: u8,
    pub progressive_sequence: u8,
    pub chroma_format: u8,
    pub horizontal_size_extension: u8,
    pub vertical_size_extension: u8,
    pub bit_rate_extension: u16,
    pub vbv_buffer_size_extension: u8,
    pub low_delay: u8,
    pub frame_rate_extension_n: u8,
    pub frame_rate_extension_d: u8,
}

/// `MPEG2RawSequenceDisplayExtension`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MPEG2RawSequenceDisplayExtension {
    pub video_format: u8,
    pub colour_description: u8,
    pub colour_primaries: u8,
    pub transfer_characteristics: u8,
    pub matrix_coefficients: u8,
    pub display_horizontal_size: u16,
    pub display_vertical_size: u16,
}

/// `MPEG2RawGroupOfPicturesHeader`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MPEG2RawGroupOfPicturesHeader {
    pub group_start_code: u8,
    pub time_code: u32,
    pub closed_gop: u8,
    pub broken_link: u8,
}

/// `MPEG2RawExtraInformation`.
///
/// C: `uint8_t *extra_information` + `AVBufferRef *extra_information_ref` +
/// `size_t extra_information_length`.  Rust owns the bytes in
/// `extra_information` (the ref is not modelled).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MPEG2RawExtraInformation {
    pub extra_information: Vec<u8>,
    pub extra_information_length: usize,
}

/// `MPEG2RawPictureHeader`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MPEG2RawPictureHeader {
    pub picture_start_code: u8,
    pub temporal_reference: u16,
    pub picture_coding_type: u8,
    pub vbv_delay: u16,
    pub full_pel_forward_vector: u8,
    pub forward_f_code: u8,
    pub full_pel_backward_vector: u8,
    pub backward_f_code: u8,
    pub extra_information_picture: MPEG2RawExtraInformation,
}

/// `MPEG2RawPictureCodingExtension`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MPEG2RawPictureCodingExtension {
    pub f_code: [[u8; 2]; 2],
    pub intra_dc_precision: u8,
    pub picture_structure: u8,
    pub top_field_first: u8,
    pub frame_pred_frame_dct: u8,
    pub concealment_motion_vectors: u8,
    pub q_scale_type: u8,
    pub intra_vlc_format: u8,
    pub alternate_scan: u8,
    pub repeat_first_field: u8,
    pub chroma_420_type: u8,
    pub progressive_frame: u8,
    pub composite_display_flag: u8,
    pub v_axis: u8,
    pub field_sequence: u8,
    pub sub_carrier: u8,
    pub burst_amplitude: u8,
    pub sub_carrier_phase: u8,
}

/// `MPEG2RawQuantMatrixExtension`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MPEG2RawQuantMatrixExtension {
    pub load_intra_quantiser_matrix: u8,
    pub intra_quantiser_matrix: [u8; 64],
    pub load_non_intra_quantiser_matrix: u8,
    pub non_intra_quantiser_matrix: [u8; 64],
    pub load_chroma_intra_quantiser_matrix: u8,
    pub chroma_intra_quantiser_matrix: [u8; 64],
    pub load_chroma_non_intra_quantiser_matrix: u8,
    pub chroma_non_intra_quantiser_matrix: [u8; 64],
}

impl Default for MPEG2RawQuantMatrixExtension {
    fn default() -> Self {
        // [u8; 64] does not implement Default; the C content is av_mallocz'd.
        Self {
            load_intra_quantiser_matrix: 0,
            intra_quantiser_matrix: [0; 64],
            load_non_intra_quantiser_matrix: 0,
            non_intra_quantiser_matrix: [0; 64],
            load_chroma_intra_quantiser_matrix: 0,
            chroma_intra_quantiser_matrix: [0; 64],
            load_chroma_non_intra_quantiser_matrix: 0,
            chroma_non_intra_quantiser_matrix: [0; 64],
        }
    }
}

/// `MPEG2RawPictureDisplayExtension`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MPEG2RawPictureDisplayExtension {
    pub frame_centre_horizontal_offset: [i16; 3],
    pub frame_centre_vertical_offset: [i16; 3],
}

/// The `union data` of `MPEG2RawExtensionData` (C union → Rust enum).
///
/// The active variant is selected by `extension_start_code_identifier`;
/// `Default` is the zeroed C union (all variants are zero bytes, the first
/// member `sequence` is used).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MPEG2RawExtensionDataUnion {
    Sequence(MPEG2RawSequenceExtension),
    SequenceDisplay(MPEG2RawSequenceDisplayExtension),
    QuantMatrix(MPEG2RawQuantMatrixExtension),
    PictureCoding(MPEG2RawPictureCodingExtension),
    PictureDisplay(MPEG2RawPictureDisplayExtension),
}

impl Default for MPEG2RawExtensionDataUnion {
    fn default() -> Self {
        Self::Sequence(MPEG2RawSequenceExtension::default())
    }
}

impl MPEG2RawExtensionDataUnion {
    /// `&mut current->data.sequence` (replaces the variant if needed).
    pub fn sequence_mut(&mut self) -> &mut MPEG2RawSequenceExtension {
        if !matches!(self, Self::Sequence(_)) {
            *self = Self::Sequence(MPEG2RawSequenceExtension::default());
        }
        match self {
            Self::Sequence(d) => d,
            _ => unreachable!(),
        }
    }

    /// `&mut current->data.sequence_display` (replaces the variant if needed).
    pub fn sequence_display_mut(&mut self) -> &mut MPEG2RawSequenceDisplayExtension {
        if !matches!(self, Self::SequenceDisplay(_)) {
            *self = Self::SequenceDisplay(MPEG2RawSequenceDisplayExtension::default());
        }
        match self {
            Self::SequenceDisplay(d) => d,
            _ => unreachable!(),
        }
    }

    /// `&mut current->data.quant_matrix` (replaces the variant if needed).
    pub fn quant_matrix_mut(&mut self) -> &mut MPEG2RawQuantMatrixExtension {
        if !matches!(self, Self::QuantMatrix(_)) {
            *self = Self::QuantMatrix(MPEG2RawQuantMatrixExtension::default());
        }
        match self {
            Self::QuantMatrix(d) => d,
            _ => unreachable!(),
        }
    }

    /// `&mut current->data.picture_coding` (replaces the variant if needed).
    pub fn picture_coding_mut(&mut self) -> &mut MPEG2RawPictureCodingExtension {
        if !matches!(self, Self::PictureCoding(_)) {
            *self = Self::PictureCoding(MPEG2RawPictureCodingExtension::default());
        }
        match self {
            Self::PictureCoding(d) => d,
            _ => unreachable!(),
        }
    }

    /// `&mut current->data.picture_display` (replaces the variant if needed).
    pub fn picture_display_mut(&mut self) -> &mut MPEG2RawPictureDisplayExtension {
        if !matches!(self, Self::PictureDisplay(_)) {
            *self = Self::PictureDisplay(MPEG2RawPictureDisplayExtension::default());
        }
        match self {
            Self::PictureDisplay(d) => d,
            _ => unreachable!(),
        }
    }
}

/// `MPEG2RawExtensionData`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MPEG2RawExtensionData {
    pub extension_start_code: u8,
    pub extension_start_code_identifier: u8,
    pub data: MPEG2RawExtensionDataUnion,
}

/// `MPEG2RawSliceHeader`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MPEG2RawSliceHeader {
    pub slice_vertical_position: u8,
    pub slice_vertical_position_extension: u8,
    pub priority_breakpoint: u8,
    pub quantiser_scale_code: u8,
    pub slice_extension_flag: u8,
    pub intra_slice: u8,
    pub slice_picture_id_enable: u8,
    pub slice_picture_id: u8,
    pub extra_information_slice: MPEG2RawExtraInformation,
}

/// `MPEG2RawSlice`.
///
/// C: `MPEG2RawSliceHeader header` + `uint8_t *data` + `AVBufferRef
/// *data_ref` + `size_t data_size` + `int data_bit_start`.  Rust owns the
/// tail copy in `data` (`None` = the C NULL pointer, i.e. header-only);
/// `data_ref` is not modelled.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MPEG2RawSlice {
    pub header: MPEG2RawSliceHeader,
    pub data: Option<Vec<u8>>,
    pub data_size: usize,
    pub data_bit_start: i32,
}

/// `MPEG2RawSequenceEnd`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MPEG2RawSequenceEnd {
    pub sequence_end_code: u8,
}

/// `CodedBitstreamMPEG2Context` (the codec private data).
///
/// Elements stored in headers which are required for other decoding.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CodedBitstreamMPEG2Context {
    pub horizontal_size: u16,
    pub vertical_size: u16,
    pub scalable: u8,
    pub scalable_mode: u8,
    pub progressive_sequence: u8,
    pub number_of_frame_centre_offsets: u8,
}

// ---------------------------------------------------------------------------
// The read/write syntax template.
//
// cbs_mpeg2.c includes cbs_mpeg2_syntax_template.c twice with different
// macros (READ / WRITE).  Rust expresses this once: every syntax function is
// generic over CbsRw, implemented by GetBitContext (read) and PutBitContext
// (write).  Field accesses go through &mut so the read impl stores the
// parsed value and the write impl serialises the current one; infer()
// assigns on read and logs a warning on write, exactly like the C macros.
// ---------------------------------------------------------------------------

/// Read/write direction of the syntax template (the C `#ifdef READ`).
pub trait CbsRw: Sized {
    /// `true` for the GetBitContext (read) instantiation.
    fn read_mode(&self) -> bool;

    /// `GetBitContext start = *rw` / `*rw = start` (read side only).
    fn clone_ctx(&self) -> Self;
    /// `*rw = start` (read side only).
    fn restore_ctx(&mut self, saved: &Self);

    /// `get_bits_left(rw)`.
    fn bits_left(&self) -> i32;
    /// `get_bits_count(rw)` / `put_bits_count(pbc)`.
    fn bit_count(&self) -> i32;
    /// `skip_bits(rw, n)`.
    fn skip_bits(&mut self, n: i32);
    /// `show_bits(rw, n)`.
    fn show_bits(&self, n: i32) -> u32;

    /// `ui(width, name)` — simple unsigned, range `[0, MAX_UINT_BITS(width)]`.
    fn ui_u8(&mut self, ctx: &mut CodedBitstreamContext, f: &mut u8, width: i32, name: &str) -> Result<(), i32>;
    fn ui_u16(&mut self, ctx: &mut CodedBitstreamContext, f: &mut u16, width: i32, name: &str) -> Result<(), i32>;
    fn ui_u32(&mut self, ctx: &mut CodedBitstreamContext, f: &mut u32, width: i32, name: &str) -> Result<(), i32>;

    /// `xuia(width, name, *f, range_min, range_max, subs)` — the C `ui` /
    /// `uir` / `uis` / `uirs` macros (range_min 0 or 1).
    fn xu_u8(&mut self, ctx: &mut CodedBitstreamContext, f: &mut u8, width: i32, name: &str, subs: Option<&[i32]>, range_min: u32, range_max: u32) -> Result<(), i32>;
    fn xu_u16(&mut self, ctx: &mut CodedBitstreamContext, f: &mut u16, width: i32, name: &str, subs: Option<&[i32]>, range_min: u32, range_max: u32) -> Result<(), i32>;

    /// `xsi(width, name, *f, subs, MIN_INT_BITS(width), MAX_INT_BITS(width))`.
    fn xs_i16(&mut self, ctx: &mut CodedBitstreamContext, f: &mut i16, width: i32, name: &str, subs: Option<&[i32]>, range_min: i32, range_max: i32) -> Result<(), i32>;

    /// `bit(name, value)` — one bit that must equal `value` (read) / is
    /// written (write).
    fn bit(&mut self, ctx: &mut CodedBitstreamContext, name: &str, value: u32) -> Result<(), i32>;

    /// `nextbits(width, compare, *f)` — read: peek and assign `*f` only
    /// when `bits_left >= width`, return the comparison; write: return the
    /// truthiness of `*f` (C `#define nextbits(width, compare, var) (var)`).
    fn nextbits_u8(&mut self, ctx: &mut CodedBitstreamContext, width: i32, compare: u32, f: &mut u8) -> Result<bool, i32>;

    /// `infer(name, *f, value)` — read: assign; write: warn on mismatch
    /// (never an error, as in C).
    fn infer_u8(&mut self, ctx: &mut CodedBitstreamContext, name: &str, f: &mut u8, value: u8) -> Result<(), i32>;
}

impl<'a> CbsRw for GetBitContext<'a> {
    fn read_mode(&self) -> bool {
        true
    }
    fn clone_ctx(&self) -> Self {
        *self
    }
    fn restore_ctx(&mut self, saved: &Self) {
        *self = *saved;
    }
    fn bits_left(&self) -> i32 {
        GetBitContext::bits_left(self)
    }
    fn bit_count(&self) -> i32 {
        GetBitContext::get_bits_count(self)
    }
    fn skip_bits(&mut self, n: i32) {
        GetBitContext::skip_bits(self, n)
    }
    fn show_bits(&self, n: i32) -> u32 {
        GetBitContext::show_bits(self, n)
    }

    fn ui_u8(&mut self, ctx: &mut CodedBitstreamContext, f: &mut u8, width: i32, name: &str) -> Result<(), i32> {
        let mut value = 0u32;
        let err = ff_cbs_read_simple_unsigned(ctx, self, width, name, &mut value);
        if err < 0 {
            return Err(err);
        }
        *f = value as u8;
        Ok(())
    }
    fn ui_u16(&mut self, ctx: &mut CodedBitstreamContext, f: &mut u16, width: i32, name: &str) -> Result<(), i32> {
        let mut value = 0u32;
        let err = ff_cbs_read_simple_unsigned(ctx, self, width, name, &mut value);
        if err < 0 {
            return Err(err);
        }
        *f = value as u16;
        Ok(())
    }
    fn ui_u32(&mut self, ctx: &mut CodedBitstreamContext, f: &mut u32, width: i32, name: &str) -> Result<(), i32> {
        let mut value = 0u32;
        let err = ff_cbs_read_simple_unsigned(ctx, self, width, name, &mut value);
        if err < 0 {
            return Err(err);
        }
        *f = value;
        Ok(())
    }

    fn xu_u8(&mut self, ctx: &mut CodedBitstreamContext, f: &mut u8, width: i32, name: &str, subs: Option<&[i32]>, range_min: u32, range_max: u32) -> Result<(), i32> {
        let mut value = 0u32;
        let err = ff_cbs_read_unsigned(ctx, self, width, name, subs, &mut value, range_min, range_max);
        if err < 0 {
            return Err(err);
        }
        *f = value as u8;
        Ok(())
    }
    fn xu_u16(&mut self, ctx: &mut CodedBitstreamContext, f: &mut u16, width: i32, name: &str, subs: Option<&[i32]>, range_min: u32, range_max: u32) -> Result<(), i32> {
        let mut value = 0u32;
        let err = ff_cbs_read_unsigned(ctx, self, width, name, subs, &mut value, range_min, range_max);
        if err < 0 {
            return Err(err);
        }
        *f = value as u16;
        Ok(())
    }

    fn xs_i16(&mut self, ctx: &mut CodedBitstreamContext, f: &mut i16, width: i32, name: &str, subs: Option<&[i32]>, range_min: i32, range_max: i32) -> Result<(), i32> {
        let mut value = 0i32;
        let err = ff_cbs_read_signed(ctx, self, width, name, subs, &mut value, range_min, range_max);
        if err < 0 {
            return Err(err);
        }
        *f = value as i16;
        Ok(())
    }

    fn bit(&mut self, ctx: &mut CodedBitstreamContext, name: &str, value: u32) -> Result<(), i32> {
        let mut read = 0u32;
        let err = ff_cbs_read_unsigned(ctx, self, 1, name, None, &mut read, value, value);
        if err < 0 {
            return Err(err);
        }
        Ok(())
    }

    fn nextbits_u8(&mut self, _ctx: &mut CodedBitstreamContext, width: i32, compare: u32, f: &mut u8) -> Result<bool, i32> {
        // C short-circuit: var is assigned only when bits_left >= width.
        if self.bits_left() >= width {
            let value = self.show_bits(width);
            *f = value as u8;
            Ok(value == compare)
        } else {
            Ok(false)
        }
    }

    fn infer_u8(&mut self, _ctx: &mut CodedBitstreamContext, _name: &str, f: &mut u8, value: u8) -> Result<(), i32> {
        *f = value;
        Ok(())
    }
}

impl CbsRw for PutBitContext {
    fn read_mode(&self) -> bool {
        false
    }
    fn clone_ctx(&self) -> Self {
        self.clone()
    }
    fn restore_ctx(&mut self, saved: &Self) {
        *self = saved.clone();
    }
    fn bits_left(&self) -> i32 {
        // Unused on the write side (the C write template never calls
        // get_bits_left); report a huge bound so any accidental use passes.
        i32::MAX
    }
    fn bit_count(&self) -> i32 {
        PutBitContext::put_bits_count(self)
    }
    fn skip_bits(&mut self, _n: i32) {
        // Unused on the write side.
    }
    fn show_bits(&self, _n: i32) -> u32 {
        // Unused on the write side.
        0
    }

    fn ui_u8(&mut self, ctx: &mut CodedBitstreamContext, f: &mut u8, width: i32, name: &str) -> Result<(), i32> {
        let err = ff_cbs_write_simple_unsigned(ctx, self, width, name, u32::from(*f));
        if err < 0 {
            return Err(err);
        }
        Ok(())
    }
    fn ui_u16(&mut self, ctx: &mut CodedBitstreamContext, f: &mut u16, width: i32, name: &str) -> Result<(), i32> {
        let err = ff_cbs_write_simple_unsigned(ctx, self, width, name, u32::from(*f));
        if err < 0 {
            return Err(err);
        }
        Ok(())
    }
    fn ui_u32(&mut self, ctx: &mut CodedBitstreamContext, f: &mut u32, width: i32, name: &str) -> Result<(), i32> {
        let err = ff_cbs_write_simple_unsigned(ctx, self, width, name, *f);
        if err < 0 {
            return Err(err);
        }
        Ok(())
    }

    fn xu_u8(&mut self, ctx: &mut CodedBitstreamContext, f: &mut u8, width: i32, name: &str, subs: Option<&[i32]>, range_min: u32, range_max: u32) -> Result<(), i32> {
        let err = ff_cbs_write_unsigned(ctx, self, width, name, subs, u32::from(*f), range_min, range_max);
        if err < 0 {
            return Err(err);
        }
        Ok(())
    }
    fn xu_u16(&mut self, ctx: &mut CodedBitstreamContext, f: &mut u16, width: i32, name: &str, subs: Option<&[i32]>, range_min: u32, range_max: u32) -> Result<(), i32> {
        let err = ff_cbs_write_unsigned(ctx, self, width, name, subs, u32::from(*f), range_min, range_max);
        if err < 0 {
            return Err(err);
        }
        Ok(())
    }

    fn xs_i16(&mut self, ctx: &mut CodedBitstreamContext, f: &mut i16, width: i32, name: &str, subs: Option<&[i32]>, range_min: i32, range_max: i32) -> Result<(), i32> {
        let err = ff_cbs_write_signed(ctx, self, width, name, subs, i32::from(*f), range_min, range_max);
        if err < 0 {
            return Err(err);
        }
        Ok(())
    }

    fn bit(&mut self, ctx: &mut CodedBitstreamContext, name: &str, value: u32) -> Result<(), i32> {
        let err = ff_cbs_write_unsigned(ctx, self, 1, name, None, value, value, value);
        if err < 0 {
            return Err(err);
        }
        Ok(())
    }

    fn nextbits_u8(&mut self, _ctx: &mut CodedBitstreamContext, _width: i32, _compare: u32, f: &mut u8) -> Result<bool, i32> {
        // C write: #define nextbits(width, compare, var) (var)
        Ok(*f != 0)
    }

    fn infer_u8(&mut self, _ctx: &mut CodedBitstreamContext, name: &str, f: &mut u8, value: u8) -> Result<(), i32> {
        if *f != value {
            // C: av_log(ctx->log_ctx, AV_LOG_WARNING, "Warning: %s does not
            // match inferred value: %"PRId64", but should be %"PRId64".\n", ...).
            av_log(
                None,
                AV_LOG_WARNING,
                &format!(
                    "Warning: {name} does not match inferred value: {}, but should be {}.\n",
                    i64::from(*f),
                    i64::from(value)
                ),
            );
        }
        Ok(())
    }
}

/// `HEADER(name)` — `ff_cbs_trace_header(ctx, name)`.
#[inline]
fn header(ctx: &mut CodedBitstreamContext, name: &str) {
    ff_cbs_trace_header(ctx, name);
}

// ---------------------------------------------------------------------------
// cbs_mpeg2_syntax_template.c — the syntax functions, generic over CbsRw
// (the C includes the template twice, once per direction).
// ---------------------------------------------------------------------------

/// `FUNC(sequence_header)`.
pub fn sequence_header<R: CbsRw>(
    ctx: &mut CodedBitstreamContext,
    rw: &mut R,
    current: &mut MPEG2RawSequenceHeader,
) -> Result<(), i32> {
    header(ctx, "Sequence Header");

    rw.ui_u8(ctx, &mut current.sequence_header_code, 8, "sequence_header_code")?;

    rw.xu_u16(ctx, &mut current.horizontal_size_value, 12, "horizontal_size_value", None, 1, max_uint_bits(12) as u32)?;
    rw.xu_u16(ctx, &mut current.vertical_size_value, 12, "vertical_size_value", None, 1, max_uint_bits(12) as u32)?;

    {
        let mpeg2 = ctx
            .priv_data_as_mut::<CodedBitstreamMPEG2Context>()
            .expect("CodedBitstreamMPEG2Context");
        mpeg2.horizontal_size = current.horizontal_size_value;
        mpeg2.vertical_size = current.vertical_size_value;
    }

    rw.xu_u8(ctx, &mut current.aspect_ratio_information, 4, "aspect_ratio_information", None, 1, max_uint_bits(4) as u32)?;
    rw.xu_u8(ctx, &mut current.frame_rate_code, 4, "frame_rate_code", None, 1, max_uint_bits(4) as u32)?;
    rw.ui_u32(ctx, &mut current.bit_rate_value, 18, "bit_rate_value")?;

    rw.bit(ctx, "marker_bit", 1)?;

    rw.ui_u16(ctx, &mut current.vbv_buffer_size_value, 10, "vbv_buffer_size_value")?;
    rw.ui_u8(ctx, &mut current.constrained_parameters_flag, 1, "constrained_parameters_flag")?;

    rw.ui_u8(ctx, &mut current.load_intra_quantiser_matrix, 1, "load_intra_quantiser_matrix")?;
    if current.load_intra_quantiser_matrix != 0 {
        for i in 0..64 {
            let subs = [1i32, i as i32];
            rw.xu_u8(ctx, &mut current.intra_quantiser_matrix[i], 8, "intra_quantiser_matrix[i]", Some(&subs), 1, max_uint_bits(8) as u32)?;
        }
    }

    rw.ui_u8(ctx, &mut current.load_non_intra_quantiser_matrix, 1, "load_non_intra_quantiser_matrix")?;
    if current.load_non_intra_quantiser_matrix != 0 {
        for i in 0..64 {
            let subs = [1i32, i as i32];
            rw.xu_u8(ctx, &mut current.non_intra_quantiser_matrix[i], 8, "non_intra_quantiser_matrix[i]", Some(&subs), 1, max_uint_bits(8) as u32)?;
        }
    }

    Ok(())
}

/// `FUNC(user_data)`.
pub fn user_data<R: CbsRw>(
    ctx: &mut CodedBitstreamContext,
    rw: &mut R,
    current: &mut MPEG2RawUserData,
) -> Result<(), i32> {
    header(ctx, "User Data");

    rw.ui_u8(ctx, &mut current.user_data_start_code, 8, "user_data_start_code")?;

    if rw.read_mode() {
        let k = rw.bits_left();
        // av_assert0(k % 8 == 0)
        assert_eq!(k % 8, 0, "user_data: bit length not a multiple of 8");
        let k = (k / 8) as usize;
        current.user_data_length = k;
        if k > 0 {
            // C: av_buffer_allocz(k + AV_INPUT_BUFFER_PADDING_SIZE); the
            // Rust Vec owns the k logical bytes (the padding tail is not
            // represented; the checked reader zero-fills past the end).
            current.user_data = vec![0u8; k];
        }
    }

    for k in 0..current.user_data_length {
        let subs = [1i32, k as i32];
        rw.xu_u8(ctx, &mut current.user_data[k], 8, "user_data[k]", Some(&subs), 0, max_uint_bits(8) as u32)?;
    }

    Ok(())
}

/// `FUNC(sequence_extension)`.
pub fn sequence_extension<R: CbsRw>(
    ctx: &mut CodedBitstreamContext,
    rw: &mut R,
    current: &mut MPEG2RawSequenceExtension,
) -> Result<(), i32> {
    header(ctx, "Sequence Extension");

    rw.ui_u8(ctx, &mut current.profile_and_level_indication, 8, "profile_and_level_indication")?;
    rw.ui_u8(ctx, &mut current.progressive_sequence, 1, "progressive_sequence")?;
    rw.ui_u8(ctx, &mut current.chroma_format, 2, "chroma_format")?;
    rw.ui_u8(ctx, &mut current.horizontal_size_extension, 2, "horizontal_size_extension")?;
    rw.ui_u8(ctx, &mut current.vertical_size_extension, 2, "vertical_size_extension")?;

    {
        let mpeg2 = ctx
            .priv_data_as_mut::<CodedBitstreamMPEG2Context>()
            .expect("CodedBitstreamMPEG2Context");
        mpeg2.horizontal_size =
            (mpeg2.horizontal_size & 0xfff) | (u16::from(current.horizontal_size_extension) << 12);
        mpeg2.vertical_size =
            (mpeg2.vertical_size & 0xfff) | (u16::from(current.vertical_size_extension) << 12);
        mpeg2.progressive_sequence = current.progressive_sequence;
    }

    rw.ui_u16(ctx, &mut current.bit_rate_extension, 12, "bit_rate_extension")?;
    rw.bit(ctx, "marker_bit", 1)?;
    rw.ui_u8(ctx, &mut current.vbv_buffer_size_extension, 8, "vbv_buffer_size_extension")?;
    rw.ui_u8(ctx, &mut current.low_delay, 1, "low_delay")?;
    rw.ui_u8(ctx, &mut current.frame_rate_extension_n, 2, "frame_rate_extension_n")?;
    rw.ui_u8(ctx, &mut current.frame_rate_extension_d, 5, "frame_rate_extension_d")?;

    Ok(())
}

/// `FUNC(sequence_display_extension)`.
pub fn sequence_display_extension<R: CbsRw>(
    ctx: &mut CodedBitstreamContext,
    rw: &mut R,
    current: &mut MPEG2RawSequenceDisplayExtension,
) -> Result<(), i32> {
    header(ctx, "Sequence Display Extension");

    rw.ui_u8(ctx, &mut current.video_format, 3, "video_format")?;

    rw.ui_u8(ctx, &mut current.colour_description, 1, "colour_description")?;
    if current.colour_description != 0 {
        if rw.read_mode() {
            // READ_AND_PATCH(name): ui(8, name); if 0 -> 2 + warning.
            rw.ui_u8(ctx, &mut current.colour_primaries, 8, "colour_primaries")?;
            if current.colour_primaries == 0 {
                current.colour_primaries = 2;
                av_log(
                    None,
                    AV_LOG_WARNING,
                    "colour_primaries in a sequence display extension had the invalid value 0. Setting it to 2 (meaning unknown) instead.\n",
                );
            }
            rw.ui_u8(ctx, &mut current.transfer_characteristics, 8, "transfer_characteristics")?;
            if current.transfer_characteristics == 0 {
                current.transfer_characteristics = 2;
                av_log(
                    None,
                    AV_LOG_WARNING,
                    "transfer_characteristics in a sequence display extension had the invalid value 0. Setting it to 2 (meaning unknown) instead.\n",
                );
            }
            rw.ui_u8(ctx, &mut current.matrix_coefficients, 8, "matrix_coefficients")?;
            if current.matrix_coefficients == 0 {
                current.matrix_coefficients = 2;
                av_log(
                    None,
                    AV_LOG_WARNING,
                    "matrix_coefficients in a sequence display extension had the invalid value 0. Setting it to 2 (meaning unknown) instead.\n",
                );
            }
        } else {
            rw.xu_u8(ctx, &mut current.colour_primaries, 8, "colour_primaries", None, 1, max_uint_bits(8) as u32)?;
            rw.xu_u8(ctx, &mut current.transfer_characteristics, 8, "transfer_characteristics", None, 1, max_uint_bits(8) as u32)?;
            rw.xu_u8(ctx, &mut current.matrix_coefficients, 8, "matrix_coefficients", None, 1, max_uint_bits(8) as u32)?;
        }
    } else {
        rw.infer_u8(ctx, "colour_primaries", &mut current.colour_primaries, 2)?;
        rw.infer_u8(ctx, "transfer_characteristics", &mut current.transfer_characteristics, 2)?;
        rw.infer_u8(ctx, "matrix_coefficients", &mut current.matrix_coefficients, 2)?;
    }

    rw.ui_u16(ctx, &mut current.display_horizontal_size, 14, "display_horizontal_size")?;
    rw.bit(ctx, "marker_bit", 1)?;
    rw.ui_u16(ctx, &mut current.display_vertical_size, 14, "display_vertical_size")?;

    Ok(())
}

/// `FUNC(group_of_pictures_header)`.
pub fn group_of_pictures_header<R: CbsRw>(
    ctx: &mut CodedBitstreamContext,
    rw: &mut R,
    current: &mut MPEG2RawGroupOfPicturesHeader,
) -> Result<(), i32> {
    header(ctx, "Group of Pictures Header");

    rw.ui_u8(ctx, &mut current.group_start_code, 8, "group_start_code")?;

    rw.ui_u32(ctx, &mut current.time_code, 25, "time_code")?;
    rw.ui_u8(ctx, &mut current.closed_gop, 1, "closed_gop")?;
    rw.ui_u8(ctx, &mut current.broken_link, 1, "broken_link")?;

    Ok(())
}

/// `FUNC(extra_information)`.
pub fn extra_information<R: CbsRw>(
    ctx: &mut CodedBitstreamContext,
    rw: &mut R,
    current: &mut MPEG2RawExtraInformation,
    element_name: &str,
    marker_name: &str,
) -> Result<(), i32> {
    if rw.read_mode() {
        // C: GetBitContext start = *rw; ... *rw = start;
        let start = rw.clone_ctx();
        let mut k = 0usize;
        let mut bit = 0u8;
        // for (k = 0; nextbits(1, 1, bit); k++) skip_bits(rw, 1 + 8);
        while rw.nextbits_u8(ctx, 1, 1, &mut bit)? {
            rw.skip_bits(1 + 8);
            k += 1;
        }
        current.extra_information_length = k;
        if k > 0 {
            rw.restore_ctx(&start);
            // C: av_buffer_allocz(k + AV_INPUT_BUFFER_PADDING_SIZE).
            current.extra_information = vec![0u8; k];
        }
    }

    for k in 0..current.extra_information_length {
        rw.bit(ctx, marker_name, 1)?;
        let subs = [1i32, k as i32];
        rw.xu_u8(ctx, &mut current.extra_information[k], 8, element_name, Some(&subs), 0, 255)?;
    }

    rw.bit(ctx, marker_name, 0)?;

    Ok(())
}

/// `FUNC(picture_header)`.
pub fn picture_header<R: CbsRw>(
    ctx: &mut CodedBitstreamContext,
    rw: &mut R,
    current: &mut MPEG2RawPictureHeader,
) -> Result<(), i32> {
    header(ctx, "Picture Header");

    rw.ui_u8(ctx, &mut current.picture_start_code, 8, "picture_start_code")?;

    rw.ui_u16(ctx, &mut current.temporal_reference, 10, "temporal_reference")?;
    rw.xu_u8(ctx, &mut current.picture_coding_type, 3, "picture_coding_type", None, 1, max_uint_bits(3) as u32)?;
    rw.ui_u16(ctx, &mut current.vbv_delay, 16, "vbv_delay")?;

    if current.picture_coding_type == 2 || current.picture_coding_type == 3 {
        rw.ui_u8(ctx, &mut current.full_pel_forward_vector, 1, "full_pel_forward_vector")?;
        rw.ui_u8(ctx, &mut current.forward_f_code, 3, "forward_f_code")?;
    }

    if current.picture_coding_type == 3 {
        rw.ui_u8(ctx, &mut current.full_pel_backward_vector, 1, "full_pel_backward_vector")?;
        rw.ui_u8(ctx, &mut current.backward_f_code, 3, "backward_f_code")?;
    }

    extra_information(ctx, rw, &mut current.extra_information_picture, "extra_information_picture[k]", "extra_bit_picture")?;

    Ok(())
}

/// `FUNC(picture_coding_extension)`.
pub fn picture_coding_extension<R: CbsRw>(
    ctx: &mut CodedBitstreamContext,
    rw: &mut R,
    current: &mut MPEG2RawPictureCodingExtension,
) -> Result<(), i32> {
    header(ctx, "Picture Coding Extension");

    rw.xu_u8(ctx, &mut current.f_code[0][0], 4, "f_code[0][0]", None, 1, max_uint_bits(4) as u32)?;
    rw.xu_u8(ctx, &mut current.f_code[0][1], 4, "f_code[0][1]", None, 1, max_uint_bits(4) as u32)?;
    rw.xu_u8(ctx, &mut current.f_code[1][0], 4, "f_code[1][0]", None, 1, max_uint_bits(4) as u32)?;
    rw.xu_u8(ctx, &mut current.f_code[1][1], 4, "f_code[1][1]", None, 1, max_uint_bits(4) as u32)?;

    rw.ui_u8(ctx, &mut current.intra_dc_precision, 2, "intra_dc_precision")?;
    rw.ui_u8(ctx, &mut current.picture_structure, 2, "picture_structure")?;
    rw.ui_u8(ctx, &mut current.top_field_first, 1, "top_field_first")?;
    rw.ui_u8(ctx, &mut current.frame_pred_frame_dct, 1, "frame_pred_frame_dct")?;
    rw.ui_u8(ctx, &mut current.concealment_motion_vectors, 1, "concealment_motion_vectors")?;
    rw.ui_u8(ctx, &mut current.q_scale_type, 1, "q_scale_type")?;
    rw.ui_u8(ctx, &mut current.intra_vlc_format, 1, "intra_vlc_format")?;
    rw.ui_u8(ctx, &mut current.alternate_scan, 1, "alternate_scan")?;
    rw.ui_u8(ctx, &mut current.repeat_first_field, 1, "repeat_first_field")?;
    rw.ui_u8(ctx, &mut current.chroma_420_type, 1, "chroma_420_type")?;
    rw.ui_u8(ctx, &mut current.progressive_frame, 1, "progressive_frame")?;

    {
        let mpeg2 = ctx
            .priv_data_as_mut::<CodedBitstreamMPEG2Context>()
            .expect("CodedBitstreamMPEG2Context");
        if mpeg2.progressive_sequence != 0 {
            if current.repeat_first_field != 0 {
                mpeg2.number_of_frame_centre_offsets = if current.top_field_first != 0 { 3 } else { 2 };
            } else {
                mpeg2.number_of_frame_centre_offsets = 1;
            }
        } else if current.picture_structure == 1 || current.picture_structure == 2 {
            // Top field / bottom field.
            mpeg2.number_of_frame_centre_offsets = 1;
        } else if current.repeat_first_field != 0 {
            mpeg2.number_of_frame_centre_offsets = 3;
        } else {
            mpeg2.number_of_frame_centre_offsets = 2;
        }
    }

    rw.ui_u8(ctx, &mut current.composite_display_flag, 1, "composite_display_flag")?;
    if current.composite_display_flag != 0 {
        rw.ui_u8(ctx, &mut current.v_axis, 1, "v_axis")?;
        rw.ui_u8(ctx, &mut current.field_sequence, 3, "field_sequence")?;
        rw.ui_u8(ctx, &mut current.sub_carrier, 1, "sub_carrier")?;
        rw.ui_u8(ctx, &mut current.burst_amplitude, 7, "burst_amplitude")?;
        rw.ui_u8(ctx, &mut current.sub_carrier_phase, 8, "sub_carrier_phase")?;
    }

    Ok(())
}

/// `FUNC(quant_matrix_extension)`.
pub fn quant_matrix_extension<R: CbsRw>(
    ctx: &mut CodedBitstreamContext,
    rw: &mut R,
    current: &mut MPEG2RawQuantMatrixExtension,
) -> Result<(), i32> {
    header(ctx, "Quant Matrix Extension");

    rw.ui_u8(ctx, &mut current.load_intra_quantiser_matrix, 1, "load_intra_quantiser_matrix")?;
    if current.load_intra_quantiser_matrix != 0 {
        for i in 0..64 {
            let subs = [1i32, i as i32];
            rw.xu_u8(ctx, &mut current.intra_quantiser_matrix[i], 8, "intra_quantiser_matrix[i]", Some(&subs), 1, max_uint_bits(8) as u32)?;
        }
    }

    rw.ui_u8(ctx, &mut current.load_non_intra_quantiser_matrix, 1, "load_non_intra_quantiser_matrix")?;
    if current.load_non_intra_quantiser_matrix != 0 {
        for i in 0..64 {
            let subs = [1i32, i as i32];
            rw.xu_u8(ctx, &mut current.non_intra_quantiser_matrix[i], 8, "non_intra_quantiser_matrix[i]", Some(&subs), 1, max_uint_bits(8) as u32)?;
        }
    }

    // TRAP: release/9.1 reads/writes intra_quantiser_matrix (luma) even for
    // the chroma-intra flag; chroma_intra_quantiser_matrix is never touched.
    rw.ui_u8(ctx, &mut current.load_chroma_intra_quantiser_matrix, 1, "load_chroma_intra_quantiser_matrix")?;
    if current.load_chroma_intra_quantiser_matrix != 0 {
        for i in 0..64 {
            let subs = [1i32, i as i32];
            rw.xu_u8(ctx, &mut current.intra_quantiser_matrix[i], 8, "intra_quantiser_matrix[i]", Some(&subs), 1, max_uint_bits(8) as u32)?;
        }
    }

    rw.ui_u8(ctx, &mut current.load_chroma_non_intra_quantiser_matrix, 1, "load_chroma_non_intra_quantiser_matrix")?;
    if current.load_chroma_non_intra_quantiser_matrix != 0 {
        for i in 0..64 {
            let subs = [1i32, i as i32];
            rw.xu_u8(ctx, &mut current.chroma_non_intra_quantiser_matrix[i], 8, "chroma_non_intra_quantiser_matrix[i]", Some(&subs), 1, max_uint_bits(8) as u32)?;
        }
    }

    Ok(())
}

/// `FUNC(picture_display_extension)`.
pub fn picture_display_extension<R: CbsRw>(
    ctx: &mut CodedBitstreamContext,
    rw: &mut R,
    current: &mut MPEG2RawPictureDisplayExtension,
) -> Result<(), i32> {
    header(ctx, "Picture Display Extension");

    let n = ctx
        .priv_data_as::<CodedBitstreamMPEG2Context>()
        .map_or(0, |mpeg2| mpeg2.number_of_frame_centre_offsets);
    for i in 0..n as usize {
        let subs = [1i32, i as i32];
        rw.xs_i16(ctx, &mut current.frame_centre_horizontal_offset[i], 16, "frame_centre_horizontal_offset[i]", Some(&subs), min_int_bits(16) as i32, max_int_bits(16) as i32)?;
        rw.bit(ctx, "marker_bit", 1)?;
        rw.xs_i16(ctx, &mut current.frame_centre_vertical_offset[i], 16, "frame_centre_vertical_offset[i]", Some(&subs), min_int_bits(16) as i32, max_int_bits(16) as i32)?;
        rw.bit(ctx, "marker_bit", 1)?;
    }

    Ok(())
}

/// `FUNC(extension_data)`.
pub fn extension_data<R: CbsRw>(
    ctx: &mut CodedBitstreamContext,
    rw: &mut R,
    current: &mut MPEG2RawExtensionData,
) -> Result<(), i32> {
    header(ctx, "Extension Data");

    rw.ui_u8(ctx, &mut current.extension_start_code, 8, "extension_start_code")?;
    rw.ui_u8(ctx, &mut current.extension_start_code_identifier, 4, "extension_start_code_identifier")?;

    match u32::from(current.extension_start_code_identifier) {
        MPEG2_EXTENSION_SEQUENCE => sequence_extension(ctx, rw, current.data.sequence_mut()),
        MPEG2_EXTENSION_SEQUENCE_DISPLAY => {
            sequence_display_extension(ctx, rw, current.data.sequence_display_mut())
        }
        MPEG2_EXTENSION_QUANT_MATRIX => quant_matrix_extension(ctx, rw, current.data.quant_matrix_mut()),
        MPEG2_EXTENSION_PICTURE_DISPLAY => {
            picture_display_extension(ctx, rw, current.data.picture_display_mut())
        }
        MPEG2_EXTENSION_PICTURE_CODING => {
            picture_coding_extension(ctx, rw, current.data.picture_coding_mut())
        }
        _ => {
            av_log(
                None,
                AV_LOG_ERROR,
                &format!(
                    "Extension ID {} not supported.\n",
                    current.extension_start_code_identifier
                ),
            );
            Err(AVERROR_PATCHWELCOME)
        }
    }
}

/// `FUNC(slice_header)`.
pub fn slice_header<R: CbsRw>(
    ctx: &mut CodedBitstreamContext,
    rw: &mut R,
    current: &mut MPEG2RawSliceHeader,
) -> Result<(), i32> {
    header(ctx, "Slice Header");

    let (vertical_size, scalable, scalable_mode) = {
        let mpeg2 = ctx
            .priv_data_as::<CodedBitstreamMPEG2Context>()
            .expect("CodedBitstreamMPEG2Context");
        (mpeg2.vertical_size, mpeg2.scalable, mpeg2.scalable_mode)
    };

    rw.ui_u8(ctx, &mut current.slice_vertical_position, 8, "slice_vertical_position")?;

    if vertical_size > 2800 {
        rw.ui_u8(ctx, &mut current.slice_vertical_position_extension, 3, "slice_vertical_position_extension")?;
    }
    if scalable != 0 {
        if scalable_mode == 0 {
            rw.ui_u8(ctx, &mut current.priority_breakpoint, 7, "priority_breakpoint")?;
        }
    }

    rw.xu_u8(ctx, &mut current.quantiser_scale_code, 5, "quantiser_scale_code", None, 1, max_uint_bits(5) as u32)?;

    if rw.nextbits_u8(ctx, 1, 1, &mut current.slice_extension_flag)? {
        rw.ui_u8(ctx, &mut current.slice_extension_flag, 1, "slice_extension_flag")?;
        rw.ui_u8(ctx, &mut current.intra_slice, 1, "intra_slice")?;
        rw.ui_u8(ctx, &mut current.slice_picture_id_enable, 1, "slice_picture_id_enable")?;
        rw.ui_u8(ctx, &mut current.slice_picture_id, 6, "slice_picture_id")?;
    }

    extra_information(ctx, rw, &mut current.extra_information_slice, "extra_information_slice[k]", "extra_bit_slice")?;

    Ok(())
}

/// `FUNC(sequence_end)`.
pub fn sequence_end<R: CbsRw>(
    ctx: &mut CodedBitstreamContext,
    rw: &mut R,
    current: &mut MPEG2RawSequenceEnd,
) -> Result<(), i32> {
    header(ctx, "Sequence End");

    rw.ui_u8(ctx, &mut current.sequence_end_code, 8, "sequence_end_code")?;

    Ok(())
}

// ---------------------------------------------------------------------------
// cbs_mpeg2.c — the CodedBitstreamType vtable
// ---------------------------------------------------------------------------

/// `ff_cbs_type_mpeg2` (the C `const CodedBitstreamType`).
pub struct CbsMpeg2Type;

/// Content constructors for the unit type table (the C `type.ref.offsets`
/// generic machinery is replaced by these, see the module docs).
fn new_picture_header() -> CbsContent {
    Box::new(MPEG2RawPictureHeader::default())
}
fn clone_picture_header(src: &CbsContent) -> CbsContent {
    Box::new(src.downcast_ref::<MPEG2RawPictureHeader>().expect("MPEG2RawPictureHeader").clone())
}
fn new_slice() -> CbsContent {
    Box::new(MPEG2RawSlice::default())
}
fn clone_slice(src: &CbsContent) -> CbsContent {
    Box::new(src.downcast_ref::<MPEG2RawSlice>().expect("MPEG2RawSlice").clone())
}
fn new_user_data() -> CbsContent {
    Box::new(MPEG2RawUserData::default())
}
fn clone_user_data(src: &CbsContent) -> CbsContent {
    Box::new(src.downcast_ref::<MPEG2RawUserData>().expect("MPEG2RawUserData").clone())
}
fn new_sequence_header() -> CbsContent {
    Box::new(MPEG2RawSequenceHeader::default())
}
fn clone_sequence_header(src: &CbsContent) -> CbsContent {
    Box::new(src.downcast_ref::<MPEG2RawSequenceHeader>().expect("MPEG2RawSequenceHeader").clone())
}
fn new_extension_data() -> CbsContent {
    Box::new(MPEG2RawExtensionData::default())
}
fn clone_extension_data(src: &CbsContent) -> CbsContent {
    Box::new(src.downcast_ref::<MPEG2RawExtensionData>().expect("MPEG2RawExtensionData").clone())
}
fn new_sequence_end() -> CbsContent {
    Box::new(MPEG2RawSequenceEnd::default())
}
fn clone_sequence_end(src: &CbsContent) -> CbsContent {
    Box::new(src.downcast_ref::<MPEG2RawSequenceEnd>().expect("MPEG2RawSequenceEnd").clone())
}
fn new_group_of_pictures_header() -> CbsContent {
    Box::new(MPEG2RawGroupOfPicturesHeader::default())
}
fn clone_group_of_pictures_header(src: &CbsContent) -> CbsContent {
    Box::new(src.downcast_ref::<MPEG2RawGroupOfPicturesHeader>().expect("MPEG2RawGroupOfPicturesHeader").clone())
}

/// `cbs_mpeg2_unit_types[]` (the C array, end-of-list sentinel excluded).
static CBS_MPEG2_UNIT_TYPES: [CodedBitstreamUnitTypeDescriptor; 7] = [
    // CBS_UNIT_TYPE_INTERNAL_REF(MPEG2_START_PICTURE, MPEG2RawPictureHeader,
    //                            extra_information_picture.extra_information)
    CodedBitstreamUnitTypeDescriptor {
        nb_unit_types: 1,
        unit_type: CbsUnitTypeSpec::List([MPEG2_START_PICTURE, 0, 0]),
        content_type: CbsContentType::InternalRefs,
        content_size: core::mem::size_of::<MPEG2RawPictureHeader>(),
        new_content: new_picture_header,
        clone_content: Some(clone_picture_header),
    },
    // { range 0x01..=0xaf, INTERNAL_REFS, sizeof(MPEG2RawSlice),
    //   offsets = { header.extra_information_slice.extra_information, data } }
    CodedBitstreamUnitTypeDescriptor {
        nb_unit_types: crate::cbs::CBS_UNIT_TYPE_RANGE,
        unit_type: CbsUnitTypeSpec::Range {
            start: MPEG2_START_SLICE_MIN,
            end: MPEG2_START_SLICE_MAX,
        },
        content_type: CbsContentType::InternalRefs,
        content_size: core::mem::size_of::<MPEG2RawSlice>(),
        new_content: new_slice,
        clone_content: Some(clone_slice),
    },
    // CBS_UNIT_TYPE_INTERNAL_REF(MPEG2_START_USER_DATA, MPEG2RawUserData, user_data)
    CodedBitstreamUnitTypeDescriptor {
        nb_unit_types: 1,
        unit_type: CbsUnitTypeSpec::List([MPEG2_START_USER_DATA, 0, 0]),
        content_type: CbsContentType::InternalRefs,
        content_size: core::mem::size_of::<MPEG2RawUserData>(),
        new_content: new_user_data,
        clone_content: Some(clone_user_data),
    },
    // CBS_UNIT_TYPE_POD(MPEG2_START_SEQUENCE_HEADER, MPEG2RawSequenceHeader)
    CodedBitstreamUnitTypeDescriptor {
        nb_unit_types: 1,
        unit_type: CbsUnitTypeSpec::List([MPEG2_START_SEQUENCE_HEADER, 0, 0]),
        content_type: CbsContentType::InternalRefs,
        content_size: core::mem::size_of::<MPEG2RawSequenceHeader>(),
        new_content: new_sequence_header,
        clone_content: Some(clone_sequence_header),
    },
    // CBS_UNIT_TYPE_POD(MPEG2_START_EXTENSION, MPEG2RawExtensionData)
    CodedBitstreamUnitTypeDescriptor {
        nb_unit_types: 1,
        unit_type: CbsUnitTypeSpec::List([MPEG2_START_EXTENSION, 0, 0]),
        content_type: CbsContentType::InternalRefs,
        content_size: core::mem::size_of::<MPEG2RawExtensionData>(),
        new_content: new_extension_data,
        clone_content: Some(clone_extension_data),
    },
    // CBS_UNIT_TYPE_POD(MPEG2_START_SEQUENCE_END, MPEG2RawSequenceEnd)
    CodedBitstreamUnitTypeDescriptor {
        nb_unit_types: 1,
        unit_type: CbsUnitTypeSpec::List([MPEG2_START_SEQUENCE_END, 0, 0]),
        content_type: CbsContentType::InternalRefs,
        content_size: core::mem::size_of::<MPEG2RawSequenceEnd>(),
        new_content: new_sequence_end,
        clone_content: Some(clone_sequence_end),
    },
    // CBS_UNIT_TYPE_POD(MPEG2_START_GROUP, MPEG2RawGroupOfPicturesHeader)
    CodedBitstreamUnitTypeDescriptor {
        nb_unit_types: 1,
        unit_type: CbsUnitTypeSpec::List([MPEG2_START_GROUP, 0, 0]),
        content_type: CbsContentType::InternalRefs,
        content_size: core::mem::size_of::<MPEG2RawGroupOfPicturesHeader>(),
        new_content: new_group_of_pictures_header,
        clone_content: Some(clone_group_of_pictures_header),
    },
];

impl CodedBitstreamType for CbsMpeg2Type {
    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_MPEG2VIDEO
    }

    fn priv_data_size(&self) -> usize {
        core::mem::size_of::<CodedBitstreamMPEG2Context>()
    }

    fn unit_types(&self) -> Option<&'static [CodedBitstreamUnitTypeDescriptor]> {
        Some(&CBS_MPEG2_UNIT_TYPES)
    }

    /// `cbs_mpeg2_split_fragment`.
    fn split_fragment(
        &self,
        _ctx: &mut CodedBitstreamContext,
        frag: &mut CodedBitstreamFragment,
        _header: bool,
    ) -> i32 {
        // C scans frag->data in place; safe Rust copies first (the unit
        // bytes are identical, only the zero-copy sharing is lost).
        let data = frag.data().to_vec();
        let data_size = frag.data_size;
        let mut start_code: u32 = u32::MAX;

        let mut start = avpriv_find_start_code(&data, 0, data_size, &mut start_code);
        if start_code >> 8 != 0x000001 {
            // No start code found.
            return AVERROR_INVALIDDATA;
        }

        loop {
            let unit_type = start_code & 0xff;

            // Reset start_code to ensure that avpriv_find_start_code()
            // really reads a new start code and does not reuse the old
            // start code in any way (as e.g. happens when there is a
            // Sequence End unit at the very end of a packet).
            start_code = u32::MAX;
            // C: end = avpriv_find_start_code(start--, ...); — the call
            // gets the old start, then start is decremented (post-decrement).
            let prev = start;
            debug_assert!(prev >= 1, "split_fragment: start underflow");
            start = prev - 1;
            let end = avpriv_find_start_code(&data, prev, data_size, &mut start_code);

            // start points to the byte containing the start_code_identifier
            // (may be the last byte of fragment->data); end points to the
            // byte following the byte containing the start code identifier
            // (or to the end of fragment->data).
            let unit_size = if start_code >> 8 == 0x000001 {
                // Unit runs from start to the beginning of the start code
                // pointed to by end (including any padding zeroes).
                (end - 4) - start
            } else {
                // We didn't find a start code, so this is the final unit.
                end - start
            };

            // C passes frag->data_ref so the unit shares the fragment
            // buffer; the Rust data copy is not inside that buffer, so the
            // framework copies the unit bytes (identical content).
            let data_ref = frag.data_ref.clone();
            let err = ff_cbs_append_unit_data(
                frag,
                unit_type,
                &data[start..start + unit_size],
                unit_size,
                data_ref.as_ref(),
            );
            if err < 0 {
                return err;
            }

            start = end;

            // Do we have a further unit to add to the fragment?
            if start_code >> 8 != 0x000001 {
                break;
            }
        }

        0
    }

    /// `cbs_mpeg2_read_unit`.
    fn read_unit(
        &self,
        ctx: &mut CodedBitstreamContext,
        unit: &mut CodedBitstreamUnit,
    ) -> i32 {
        // C: init_get_bits(&gbc, unit->data, 8 * unit->data_size).  The
        // Rust init_get_bits derives the size from the slice and cannot
        // fail (see the module docs).
        let data = unit.data().to_vec();
        let mut gbc = GetBitContext::init_get_bits(&data);

        let err = ff_cbs_alloc_unit_content(ctx, unit);
        if err < 0 {
            return err;
        }

        if mpeg2_start_is_slice(unit.type_) {
            let err = {
                let slice = unit
                    .content_as_mut::<MPEG2RawSlice>()
                    .expect("MPEG2RawSlice content");
                slice_header(ctx, &mut gbc, &mut slice.header)
            };
            if let Err(e) = err {
                return e;
            }

            if gbc.bits_left() == 0 {
                return AVERROR_INVALIDDATA;
            }

            let pos = gbc.get_bits_count();
            let len = unit.data_size;
            // C: slice->data = unit->data + pos / 8 (a valid pointer even
            // when pos/8 == len).  Safe Rust clamps to the unit data; on any
            // successful header read pos/8 <= len (the checked reader never
            // advances past size_in_bits), so the clamp is a no-op.
            let byte_pos = ((pos / 8) as usize).min(data.len());
            let slice = unit
                .content_as_mut::<MPEG2RawSlice>()
                .expect("MPEG2RawSlice content");
            slice.data_size = len.saturating_sub(byte_pos);
            slice.data = Some(data[byte_pos..].to_vec());
            slice.data_bit_start = pos % 8;
            // C: slice->data_ref = av_buffer_ref(unit->data_ref) — not
            // modelled (the tail is an owned copy).
        } else {
            let err = match unit.type_ {
                MPEG2_START_PICTURE => {
                    let c = unit
                        .content_as_mut::<MPEG2RawPictureHeader>()
                        .expect("MPEG2RawPictureHeader content");
                    picture_header(ctx, &mut gbc, c)
                }
                MPEG2_START_USER_DATA => {
                    let c = unit
                        .content_as_mut::<MPEG2RawUserData>()
                        .expect("MPEG2RawUserData content");
                    user_data(ctx, &mut gbc, c)
                }
                MPEG2_START_SEQUENCE_HEADER => {
                    let c = unit
                        .content_as_mut::<MPEG2RawSequenceHeader>()
                        .expect("MPEG2RawSequenceHeader content");
                    sequence_header(ctx, &mut gbc, c)
                }
                MPEG2_START_EXTENSION => {
                    let c = unit
                        .content_as_mut::<MPEG2RawExtensionData>()
                        .expect("MPEG2RawExtensionData content");
                    extension_data(ctx, &mut gbc, c)
                }
                MPEG2_START_GROUP => {
                    let c = unit
                        .content_as_mut::<MPEG2RawGroupOfPicturesHeader>()
                        .expect("MPEG2RawGroupOfPicturesHeader content");
                    group_of_pictures_header(ctx, &mut gbc, c)
                }
                MPEG2_START_SEQUENCE_END => {
                    let c = unit
                        .content_as_mut::<MPEG2RawSequenceEnd>()
                        .expect("MPEG2RawSequenceEnd content");
                    sequence_end(ctx, &mut gbc, c)
                }
                _ => return AVERROR_ENOSYS,
            };
            if let Err(e) = err {
                return e;
            }
        }

        0
    }

    /// `cbs_mpeg2_write_unit`.
    fn write_unit(
        &self,
        ctx: &mut CodedBitstreamContext,
        unit: &mut CodedBitstreamUnit,
        pbc: &mut PutBitContext,
    ) -> i32 {
        if mpeg2_start_is_slice(unit.type_) {
            write_slice(ctx, unit, pbc)
        } else {
            write_header(ctx, unit, pbc)
        }
    }

    /// `cbs_mpeg2_assemble_fragment`.
    fn assemble_fragment(
        &self,
        _ctx: &mut CodedBitstreamContext,
        frag: &mut CodedBitstreamFragment,
    ) -> i32 {
        let mut size = 0usize;
        for i in 0..frag.nb_units.max(0) as usize {
            size += 3 + frag.units[i].data_size;
        }

        // C: av_buffer_alloc(size + AV_INPUT_BUFFER_PADDING_SIZE) then
        // memset(data + size, 0, AV_INPUT_BUFFER_PADDING_SIZE).
        let mut buf = vec![0u8; size + AV_INPUT_BUFFER_PADDING_SIZE];

        let mut dp = 0usize;
        for i in 0..frag.nb_units.max(0) as usize {
            let unit = &frag.units[i];

            buf[dp] = 0;
            buf[dp + 1] = 0;
            buf[dp + 2] = 1;
            dp += 3;

            // C: memcpy(data + dp, unit->data, unit->data_size).  The view
            // is clamped to data_size; any shortfall (impossible in normal
            // flow) stays zero, matching the C zero padding.
            let d = unit.data();
            let n = unit.data_size.min(d.len());
            buf[dp..dp + n].copy_from_slice(&d[..n]);
            dp += unit.data_size;
        }

        // av_assert0(dp == size)
        assert_eq!(dp, size, "assemble_fragment: size mismatch");

        frag.data_ref = Some(AVBuffer::from_arc(std::sync::Arc::new(buf)));
        frag.data_offset = 0;
        frag.data_size = size;
        0
    }

    fn new_priv_data(&self) -> Option<Box<dyn Any + Send + Sync>> {
        Some(Box::new(CodedBitstreamMPEG2Context::default()))
    }
}

/// `cbs_mpeg2_write_header` (static in C).
fn write_header(
    ctx: &mut CodedBitstreamContext,
    unit: &mut CodedBitstreamUnit,
    pbc: &mut PutBitContext,
) -> i32 {
    let err = match unit.type_ {
        MPEG2_START_PICTURE => {
            let c = unit
                .content_as_mut::<MPEG2RawPictureHeader>()
                .expect("MPEG2RawPictureHeader content");
            picture_header(ctx, pbc, c)
        }
        MPEG2_START_USER_DATA => {
            let c = unit
                .content_as_mut::<MPEG2RawUserData>()
                .expect("MPEG2RawUserData content");
            user_data(ctx, pbc, c)
        }
        MPEG2_START_SEQUENCE_HEADER => {
            let c = unit
                .content_as_mut::<MPEG2RawSequenceHeader>()
                .expect("MPEG2RawSequenceHeader content");
            sequence_header(ctx, pbc, c)
        }
        MPEG2_START_EXTENSION => {
            let c = unit
                .content_as_mut::<MPEG2RawExtensionData>()
                .expect("MPEG2RawExtensionData content");
            extension_data(ctx, pbc, c)
        }
        MPEG2_START_GROUP => {
            let c = unit
                .content_as_mut::<MPEG2RawGroupOfPicturesHeader>()
                .expect("MPEG2RawGroupOfPicturesHeader content");
            group_of_pictures_header(ctx, pbc, c)
        }
        MPEG2_START_SEQUENCE_END => {
            let c = unit
                .content_as_mut::<MPEG2RawSequenceEnd>()
                .expect("MPEG2RawSequenceEnd content");
            sequence_end(ctx, pbc, c)
        }
        _ => {
            av_log(
                None,
                AV_LOG_ERROR,
                &format!("Write unimplemented for start code {:02x}.\n", unit.type_),
            );
            return AVERROR_PATCHWELCOME;
        }
    };
    err.map_or_else(|e| e, |_| 0)
}

/// `cbs_mpeg2_write_slice` (static in C).
fn write_slice(
    ctx: &mut CodedBitstreamContext,
    unit: &mut CodedBitstreamUnit,
    pbc: &mut PutBitContext,
) -> i32 {
    let err = {
        let slice = unit
            .content_as_mut::<MPEG2RawSlice>()
            .expect("MPEG2RawSlice content");
        slice_header(ctx, pbc, &mut slice.header)
    };
    if let Err(e) = err {
        return e;
    }

    let slice = unit
        .content_as_mut::<MPEG2RawSlice>()
        .expect("MPEG2RawSlice content");
    // C: if (slice->data) — the pointer is non-NULL after any successful
    // read; None models the C NULL (header-only) slice.
    if let Some(data) = &slice.data {
        let data_size = slice.data_size;
        let data_bit_start = slice.data_bit_start;

        // av_assert0(slice->data_bit_start >= 0 &&
        //            slice->data_size > slice->data_bit_start / 8)
        assert!(
            data_bit_start >= 0 && data_size > (data_bit_start / 8) as usize,
            "write_slice: invalid slice data"
        );

        let rest = data_size - ((data_bit_start + 7) / 8) as usize;
        let mut pos = (data_bit_start / 8) as usize;

        // C: if (slice->data_size + 1 > put_bits_left(pbc) / 8)
        //    return AVERROR(ENOSPC); — omitted: the Rust PutBitContext is
        //    growable (house convention, see the module docs).

        // First copy the remaining bits of the first byte.
        if data_bit_start % 8 != 0 {
            let n = 8 - data_bit_start % 8;
            let byte = data.get(pos).copied().unwrap_or(0);
            pos += 1;
            // C: *pos++ & MAX_UINT_BITS(8 - slice->data_bit_start % 8)
            let mask = max_uint_bits(n) as u32;
            pbc.put_bits(n, u64::from(u32::from(byte) & mask));
        }

        if pbc.put_bits_count() % 8 == 0 {
            // If the writer is aligned at this point, memcpy can be used to
            // improve performance.  This is the normal case.
            pbc.flush_put_bits();
            // C: memcpy(put_bits_ptr(pbc), pos, rest); skip_put_bytes(pbc, rest).
            // The growable writer appends at the current byte position.
            let end = pos + rest;
            let chunk = data.get(pos..end).unwrap_or(&[]);
            pbc.put_bytes_at_ptr(chunk);
        } else {
            // If not, we have to copy manually.
            let mut rest = rest;
            while rest > 3 {
                // C: put_bits32(pbc, AV_RB32(pos));
                let v = u32::from_be_bytes([
                    data.get(pos).copied().unwrap_or(0),
                    data.get(pos + 1).copied().unwrap_or(0),
                    data.get(pos + 2).copied().unwrap_or(0),
                    data.get(pos + 3).copied().unwrap_or(0),
                ]);
                pbc.put_bits32(v);
                pos += 4;
                rest -= 4;
            }
            while rest > 0 {
                // C: put_bits(pbc, 8, *pos);
                let b = data.get(pos).copied().unwrap_or(0);
                pbc.put_bits(8, u64::from(b));
                pos += 1;
                rest -= 1;
            }
            // Align with zeros.
            let pad = 8 - pbc.put_bits_count() % 8;
            pbc.put_bits(pad, 0);
        }
    }

    0
}

/// `ff_cbs_type_mpeg2` as a static (the C `const CodedBitstreamType`).
pub static FF_CBS_TYPE_MPEG2: CbsMpeg2Type = CbsMpeg2Type;

/// Register [`FF_CBS_TYPE_MPEG2`] in the global CBS type table (idempotent).
pub fn ff_cbs_mpeg2_register() {
    static ONCE: OnceLock<()> = OnceLock::new();
    ONCE.get_or_init(|| ff_cbs_register_type(&FF_CBS_TYPE_MPEG2));
}

/// `ff_cbs_init(ctx, AV_CODEC_ID_MPEG2VIDEO, log_ctx)` convenience wrapper:
/// registers the MPEG-2 type and creates the context.
///
/// # Errors
///
/// `AVERROR(EINVAL)` when the type cannot be registered/initialised (never
/// in practice), `AVERROR(ENOMEM)` on private-data allocation failure.
pub fn ff_cbs_init_mpeg2(
    log_ctx: Option<&'static str>,
) -> Result<Box<CodedBitstreamContext>, i32> {
    ff_cbs_mpeg2_register();
    ff_cbs_init(AV_CODEC_ID_MPEG2VIDEO, log_ctx)
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_util::error::AVERROR_INVALIDDATA;

    fn hex_bytes(s: &str) -> Vec<u8> {
        let s: String = s.split_whitespace().collect();
        (0..s.len() / 2)
            .map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap())
            .collect()
    }

    #[test]
    fn start_code_constants() {
        assert!(mpeg2_start_is_slice(0x01));
        assert!(mpeg2_start_is_slice(0xaf));
        assert!(!mpeg2_start_is_slice(0x00));
        assert!(!mpeg2_start_is_slice(0xb0));
        assert_eq!(MPEG2_START_PICTURE, 0x00);
        assert_eq!(MPEG2_START_USER_DATA, 0xb2);
        assert_eq!(MPEG2_START_SEQUENCE_HEADER, 0xb3);
        assert_eq!(MPEG2_START_EXTENSION, 0xb5);
        assert_eq!(MPEG2_START_SEQUENCE_END, 0xb7);
        assert_eq!(MPEG2_START_GROUP, 0xb8);
        assert_eq!(MPEG2_EXTENSION_SEQUENCE, 0x1);
        assert_eq!(MPEG2_EXTENSION_PICTURE_CODING, 0x8);
    }

    #[test]
    fn find_start_code_basic() {
        // 00 00 01 B3 at 0, payload, 00 00 01 B8 later.
        let data = hex_bytes("000001b3 01020304 000001b8 0506");
        let mut state = u32::MAX;
        let p = avpriv_find_start_code(&data, 0, data.len(), &mut state);
        assert_eq!(p, 4);
        assert_eq!(state, 0x0000_01b3);
        let mut state = u32::MAX;
        let p = avpriv_find_start_code(&data, p, data.len(), &mut state);
        assert_eq!(p, 12);
        assert_eq!(state, 0x0000_01b8);
        // No more start codes: returns end.
        let mut state = u32::MAX;
        let p = avpriv_find_start_code(&data, p, data.len(), &mut state);
        assert_eq!(p, data.len());
        assert_ne!(state >> 8, 0x000001);
    }

    #[test]
    fn find_start_code_rewind() {
        // The scanner rewinds 4 bytes: state is the 32-bit word ending at
        // the returned position.
        let data = hex_bytes("aabbcc 000001b3");
        let mut state = u32::MAX;
        let p = avpriv_find_start_code(&data, 0, data.len(), &mut state);
        assert_eq!(p, 7);
        assert_eq!(state, 0x0000_01b3);
    }

    #[test]
    fn split_fragment_two_units() {
        // 00 00 01 B3 <valid seq header> 00 00 01 B7  (sequence end at the
        // very end — the start-code reset trap).
        let data = hex_bytes("000001b3 04003023ffffe018 000001b7");
        let mut ctx = ff_cbs_init_mpeg2(None).unwrap();
        let mut frag = CodedBitstreamFragment::default();
        assert_eq!(crate::cbs::ff_cbs_read(&mut ctx, &mut frag, None, &data), 0);
        assert_eq!(frag.nb_units, 2);
        assert_eq!(frag.units[0].type_, MPEG2_START_SEQUENCE_HEADER);
        assert_eq!(frag.units[0].data(), &hex_bytes("b304003023ffffe018"));
        assert_eq!(frag.units[1].type_, MPEG2_START_SEQUENCE_END);
        // The trailing sequence end is a 1-byte unit (the start code reset
        // trap): the previous unit excludes it.
        assert_eq!(frag.units[1].data(), &[0xb7]);
    }

    #[test]
    fn split_fragment_no_start_code() {
        let data = hex_bytes("0102030405");
        let mut ctx = ff_cbs_init_mpeg2(None).unwrap();
        let mut frag = CodedBitstreamFragment::default();
        assert_eq!(
            crate::cbs::ff_cbs_read(&mut ctx, &mut frag, None, &data),
            AVERROR_INVALIDDATA
        );
    }

    #[test]
    fn sequence_header_roundtrip() {
        // Sequence header: 64x48, aspect 2, frame_rate 3, bit_rate 0x3FFFF,
        // marker, vbv 0x3FF, constrained 0, no quant matrices.
        // 0xB3 04 00 30 23 FF FF E0 18  (ffmpeg mpeg2video default)
        let data = hex_bytes("000001b3 04003023ffffe018");
        let mut ctx = ff_cbs_init_mpeg2(None).unwrap();
        let mut frag = CodedBitstreamFragment::default();
        assert_eq!(crate::cbs::ff_cbs_read(&mut ctx, &mut frag, None, &data), 0);
        assert_eq!(frag.nb_units, 1);
        let c = frag.units[0]
            .content_as::<MPEG2RawSequenceHeader>()
            .expect("content");
        assert_eq!(c.sequence_header_code, 0xb3);
        assert_eq!(c.horizontal_size_value, 64);
        assert_eq!(c.vertical_size_value, 48);
        assert_eq!(c.aspect_ratio_information, 2);
        assert_eq!(c.frame_rate_code, 3);
        assert_eq!(c.bit_rate_value, 0x3_ffff);
        assert_eq!(c.vbv_buffer_size_value, 0x3);
        assert_eq!(c.constrained_parameters_flag, 0);
        assert_eq!(c.load_intra_quantiser_matrix, 0);
        assert_eq!(c.load_non_intra_quantiser_matrix, 0);
        let mpeg2 = ctx.priv_data_as::<CodedBitstreamMPEG2Context>().unwrap();
        assert_eq!(mpeg2.horizontal_size, 64);
        assert_eq!(mpeg2.vertical_size, 48);

        assert_eq!(crate::cbs::ff_cbs_write_fragment_data(&mut ctx, &mut frag), 0);
        assert_eq!(frag.data(), data.as_slice());
    }

    #[test]
    fn sequence_display_extension_patch() {
        // Sequence display extension with colour_description=1 and all three
        // colour fields 0 -> patched to 2.
        // B5 02 <video_format=3, colour_description=1> 00 00 00
        //   <display_h=14, marker, display_v=14>
        // Build with a PutBitContext for clarity.
        let mut pbc = PutBitContext::new();
        pbc.put_bits(8, 0xb5); // extension_start_code
        pbc.put_bits(4, 2); // extension_start_code_identifier
        pbc.put_bits(3, 3); // video_format
        pbc.put_bits(1, 1); // colour_description
        pbc.put_bits(8, 0); // colour_primaries (invalid 0)
        pbc.put_bits(8, 0); // transfer_characteristics
        pbc.put_bits(8, 0); // matrix_coefficients
        // 0x2000 (not 64) avoids a false 00 00 01 start code in the payload
        // (the three zero colour bytes followed by 0x01 would split the unit).
        pbc.put_bits(14, 0x2000); // display_horizontal_size
        pbc.put_bits(1, 1); // marker
        pbc.put_bits(14, 0x2000); // display_vertical_size
        pbc.flush_put_bits();
        let body = pbc.finish();
        let mut data = hex_bytes("000001");
        data.extend_from_slice(&body);

        let mut ctx = ff_cbs_init_mpeg2(None).unwrap();
        let mut frag = CodedBitstreamFragment::default();
        assert_eq!(crate::cbs::ff_cbs_read(&mut ctx, &mut frag, None, &data), 0);
        let c = frag.units[0]
            .content_as::<MPEG2RawExtensionData>()
            .expect("content");
        assert_eq!(c.extension_start_code_identifier, 2);
        let d = match &c.data {
            MPEG2RawExtensionDataUnion::SequenceDisplay(d) => d,
            _ => panic!("wrong variant"),
        };
        assert_eq!(d.colour_primaries, 2);
        assert_eq!(d.transfer_characteristics, 2);
        assert_eq!(d.matrix_coefficients, 2);

        // Writing back reproduces the patched (canonical) bytes, not the
        // original 0-valued ones.
        assert_eq!(crate::cbs::ff_cbs_write_fragment_data(&mut ctx, &mut frag), 0);
        let out = frag.data().to_vec();
        assert_ne!(out, data);
        let mut expect = Vec::new();
        let mut pbc = PutBitContext::new();
        pbc.put_bits(8, 0xb5);
        pbc.put_bits(4, 2);
        pbc.put_bits(3, 3);
        pbc.put_bits(1, 1);
        pbc.put_bits(8, 2);
        pbc.put_bits(8, 2);
        pbc.put_bits(8, 2);
        pbc.put_bits(14, 0x2000);
        pbc.put_bits(1, 1);
        pbc.put_bits(14, 0x2000);
        pbc.flush_put_bits();
        expect.extend_from_slice(&[0, 0, 1]);
        expect.extend_from_slice(&pbc.finish());
        assert_eq!(out, expect);
    }

    #[test]
    fn quant_matrix_chroma_intra_trap() {
        // load_chroma_intra_quantiser_matrix=1 reads into intra_quantiser_matrix
        // (the release/9.1 quirk).  Build: B5 03 1 <64 bytes> 0 0 0.
        let mut pbc = PutBitContext::new();
        pbc.put_bits(8, 0xb5);
        pbc.put_bits(4, 3); // quant_matrix
        pbc.put_bits(1, 0); // load_intra
        pbc.put_bits(1, 0); // load_non_intra
        pbc.put_bits(1, 1); // load_chroma_intra
        for i in 0..64 {
            // uirs range is [1,255]: values must be non-zero.
            pbc.put_bits(8, (i + 1) as u64);
        }
        pbc.put_bits(1, 0); // load_chroma_non_intra
        pbc.flush_put_bits();
        let body = pbc.finish();
        let mut data = hex_bytes("000001");
        data.extend_from_slice(&body);

        let mut ctx = ff_cbs_init_mpeg2(None).unwrap();
        let mut frag = CodedBitstreamFragment::default();
        assert_eq!(crate::cbs::ff_cbs_read(&mut ctx, &mut frag, None, &data), 0);
        let c = frag.units[0]
            .content_as::<MPEG2RawExtensionData>()
            .expect("content");
        let d = match &c.data {
            MPEG2RawExtensionDataUnion::QuantMatrix(d) => d,
            _ => panic!("wrong variant"),
        };
        assert_eq!(d.load_chroma_intra_quantiser_matrix, 1);
        for i in 0..64 {
            assert_eq!(d.intra_quantiser_matrix[i], (i + 1) as u8, "intra[{i}]");
            assert_eq!(d.chroma_intra_quantiser_matrix[i], 0, "chroma_intra[{i}]");
        }
        // Round trip is byte-exact (the quirk is symmetric).
        assert_eq!(crate::cbs::ff_cbs_write_fragment_data(&mut ctx, &mut frag), 0);
        assert_eq!(frag.data(), data.as_slice());
    }

    #[test]
    fn slice_header_and_data_roundtrip() {
        // A minimal slice with a byte-aligned header and the MPEG-2 slice
        // extension: 00 00 01 01 <svp=1> <quant=5> <slice_extension_flag=1>
        // <intra_slice=1> <slice_picture_id_enable=1> <slice_picture_id=42>
        // <extra_information_slice: 1 pair + final 0>
        // = 8+5+1+1+1+6+9+1 = 32 bits, then 2 data bytes.
        //
        // NOTE: the first bit after quantiser_scale_code is peeked as
        // slice_extension_flag, so extra_information_slice pairs can only
        // follow once the extension (or a 0 extra bit) has been consumed.
        let mut pbc = PutBitContext::new();
        pbc.put_bits(8, 0x01); // slice_vertical_position
        pbc.put_bits(5, 5); // quantiser_scale_code
        pbc.put_bits(1, 1); // slice_extension_flag = 1
        pbc.put_bits(1, 1); // intra_slice
        pbc.put_bits(1, 1); // slice_picture_id_enable
        pbc.put_bits(6, 42); // slice_picture_id
        pbc.put_bits(1, 1); // extra_bit_slice = 1
        pbc.put_bits(8, 0x01); // extra_information_slice[0]
        pbc.put_bits(1, 0); // extra_bit_slice = 0 (final)
        pbc.put_bits(8, 0xde); // slice data
        pbc.put_bits(8, 0xad);
        pbc.flush_put_bits();
        let body = pbc.finish();
        let mut data = hex_bytes("000001");
        data.extend_from_slice(&body);

        let mut ctx = ff_cbs_init_mpeg2(None).unwrap();
        let mut frag = CodedBitstreamFragment::default();
        assert_eq!(crate::cbs::ff_cbs_read(&mut ctx, &mut frag, None, &data), 0);
        assert_eq!(frag.nb_units, 1);
        let c = frag.units[0].content_as::<MPEG2RawSlice>().expect("content");
        assert_eq!(c.header.slice_vertical_position, 1);
        assert_eq!(c.header.quantiser_scale_code, 5);
        assert_eq!(c.header.slice_extension_flag, 1);
        assert_eq!(c.header.intra_slice, 1);
        assert_eq!(c.header.slice_picture_id_enable, 1);
        assert_eq!(c.header.slice_picture_id, 42);
        assert_eq!(c.header.extra_information_slice.extra_information_length, 1);
        assert_eq!(c.header.extra_information_slice.extra_information, [0x01]);
        assert_eq!(c.data_bit_start, 0);
        assert_eq!(c.data_size, 2);
        assert_eq!(c.data.as_deref(), Some(&[0xde, 0xad][..]));

        assert_eq!(crate::cbs::ff_cbs_write_fragment_data(&mut ctx, &mut frag), 0);
        assert_eq!(frag.data(), data.as_slice());
    }

    #[test]
    fn slice_header_unaligned_data() {
        // Slice header with a 1-bit extra_information_picture-style tail so
        // the data starts mid-byte: quant(5) + extra_bit(1)=0 -> 6 bits
        // header, data starts at bit 6 of the second byte... Build:
        // 01 (8 bits) + quant 5 bits + extra_bit 0 (1 bit) = 14 bits, then
        // data bits.  data_bit_start = 14 % 8 = 6.
        let mut pbc = PutBitContext::new();
        pbc.put_bits(8, 0x01);
        pbc.put_bits(5, 5);
        pbc.put_bits(1, 0); // extra_bit_slice = 0
        // 14 bits so far; now 20 data bits.
        pbc.put_bits(20, 0xabcde);
        pbc.flush_put_bits();
        let body = pbc.finish();
        let mut data = hex_bytes("000001");
        data.extend_from_slice(&body);

        let mut ctx = ff_cbs_init_mpeg2(None).unwrap();
        let mut frag = CodedBitstreamFragment::default();
        assert_eq!(crate::cbs::ff_cbs_read(&mut ctx, &mut frag, None, &data), 0);
        let c = frag.units[0].content_as::<MPEG2RawSlice>().expect("content");
        assert_eq!(c.data_bit_start, 6);
        // data_size = len - pos/8 = len - 1.
        assert_eq!(c.data_size, body.len() - 1);
        assert_eq!(crate::cbs::ff_cbs_write_fragment_data(&mut ctx, &mut frag), 0);
        assert_eq!(frag.data(), data.as_slice());
    }

    #[test]
    fn extension_unsupported_id() {
        // B5 04 (copyright extension) -> AVERROR_PATCHWELCOME.
        let data = hex_bytes("000001b5 40000000");
        let mut ctx = ff_cbs_init_mpeg2(None).unwrap();
        let mut frag = CodedBitstreamFragment::default();
        let err = crate::cbs::ff_cbs_read(&mut ctx, &mut frag, None, &data);
        assert_eq!(err, AVERROR_PATCHWELCOME);
    }

    #[test]
    fn sequence_error_unit_passthrough() {
        // 0xB4 is not in the unit type table: read_unit returns ENOSYS, the
        // framework logs and keeps the bitstream-only unit; write passes it
        // through unchanged.
        let data = hex_bytes("000001b4 01020304");
        let mut ctx = ff_cbs_init_mpeg2(None).unwrap();
        let mut frag = CodedBitstreamFragment::default();
        assert_eq!(crate::cbs::ff_cbs_read(&mut ctx, &mut frag, None, &data), 0);
        assert_eq!(frag.nb_units, 1);
        assert!(frag.units[0].content_as::<MPEG2RawSequenceHeader>().is_none());
        assert_eq!(crate::cbs::ff_cbs_write_fragment_data(&mut ctx, &mut frag), 0);
        assert_eq!(frag.data(), data.as_slice());
    }

    #[test]
    fn register_idempotent() {
        ff_cbs_mpeg2_register();
        ff_cbs_mpeg2_register();
        let ctx = ff_cbs_init_mpeg2(Some("test")).unwrap();
        assert_eq!(ctx.codec.unwrap().codec_id(), AV_CODEC_ID_MPEG2VIDEO);
        assert!(ctx.priv_data_as::<CodedBitstreamMPEG2Context>().is_some());
    }
}
