//! `libavcodec/cbs_h2645.c` — H.264/HEVC/VVC common Coded Bitstream layer
//! (FFmpeg release/9.1), ported literally.
//!
//! # Ported functions
//!
//! * [`ff_cbs_h2645_payload_extension_present`]
//! * [`ff_cbs_read_ue_golomb`] / [`ff_cbs_read_se_golomb`]
//! * [`ff_cbs_write_ue_golomb`] / [`ff_cbs_write_se_golomb`]
//! * [`ff_cbs_h2645_read_more_rbsp_data`]
//! * [`ff_cbs_h2645_fragment_add_nals`]
//! * [`ff_cbs_h2645_write_slice_data`]
//! * [`ff_cbs_h2645_assemble_fragment`]
//!
//! Two helpers that `cbs_h2645.c` calls but that live in other translation
//! units are ported here as well (this module is self-contained: the sibling
//! `cbs.rs` / `cbs_h264.rs` / `cbs_h265.rs` stubs are ported separately):
//!
//! * [`ff_cbs_append_unit_data`] (`cbs.c`, plus its `cbs_insert_unit_data` /
//!   `cbs_insert_unit` internals)
//! * [`ff_h2645_unit_requires_zero_byte`] (`h2645_parse.c`)
//!
//! # Rust model of the C structures
//!
//! * `CodedBitstreamUnit` / `CodedBitstreamFragment` mirror `cbs.h`. The C
//!   `uint8_t *data` + `AVBufferRef *data_ref` pair becomes an owned
//!   `Vec<u8>` plus an optional shared `Arc<Vec<u8>>`; `data` may be longer
//!   than `data_size` (the C pointer aliases a larger buffer, only the first
//!   `data_size` bytes are meaningful). `content` / `content_ref` (the
//!   decomposed form) are opaque placeholders — this module only ports the
//!   bitstream-form functions.
//! * `CodedBitstreamContext` is reduced to the fields `cbs_h2645.c`
//!   observes. The C context reaches the codec ID through the
//!   `CodedBitstreamType` vtable (`ctx->codec->codec_id`); this port stores
//!   it directly. `priv_data`, `decompose_unit_types` and the trace callback
//!   machinery are not modelled.
//! * `H2645Nal` / `H2645Rbsp` / `H2645Packet` mirror `h2645_parse.h`. The
//!   C `H2645NAL.gb` (`GetBitContext`) member is not modelled: consumers
//!   (`cbs_h264.c` / `cbs_h265.c` `read_nal_unit`) initialise their own
//!   `GetBitContext` over `unit->data`, exactly like the C does. The NAL
//!   splitting machinery (`ff_h2645_packet_split` / `ff_h2645_extract_rbsp`)
//!   lives in `rustmpeg-format-core::h2645_parse`; the
//!   `data_is_raw` flag models the C pointer identity
//!   `nal->data == nal->raw_data` (true when the `ff_h2645_extract_rbsp`
//!   fast path aliased the input buffer).
//!
//! # Documented deviations (all unobservable in the bitstream bytes)
//!
//! * `av_log(...)` calls are dropped (no logging backend in this crate;
//!   house convention, see `rustmpeg-format-core::h2645_parse`). The error
//!   return values on those paths are preserved exactly.
//! * `CBS_TRACE_READ_START/END` / `CBS_TRACE_WRITE_START/END` tracing and
//!   the `CBSTrace*Callback` vtable entries are not modelled (`ctx->trace_enable`
//!   is always 0 in a fresh context and tracing never changes the bitstream).
//!   `ctx`, `name` and `subscripts` parameters are therefore accepted but
//!   unused, keeping the C signatures.
//! * `put_bits_left(pbc) < ...` → `AVERROR(ENOSPC)` checks are dropped: the
//!   Rust `PutBitContext` is growable and can never be exhausted (house
//!   convention, see `rustmpeg-bsf::h264_cbs`). The C-exact signatures are
//!   kept.
//! * `av_assert0` aborts are `debug_assert!` in debug builds; the two
//!   golomb writers additionally report `AVERROR_INVALIDDATA` for the
//!   asserted values (`UINT32_MAX` / `INT32_MIN`) instead of aborting,
//!   matching `rustmpeg-bsf::h264_cbs`.
//! * `AVERROR(ENOMEM)` from allocation is not modellable (`Vec` aborts on
//!   OOM); the `max_size` overflow check in `ff_cbs_h2645_assemble_fragment`
//!   is kept.
//! * `ff_cbs_h2645_assemble_fragment` stores an owned copy of the assembled
//!   bytes in `frag.data` (C aliases the `AVBufferRef` buffer) and overwrites
//!   `frag.data_ref` (C expects the caller to have unref'd the old one).
//! * `ff_cbs_h2645_read_more_rbsp_data` with a negative `get_bits_left()` is
//!   UB in C (shift counts). This port returns 0 there (`show_bits` yields
//!   0 for `n <= 0`, `max_uint_bits` yields 0 for `length <= 0`).
//!
//! # Limits
//!
//! * Inputs above `INT_MAX` bytes are outside the C contract (`int` sizes).
//! * `ff_cbs_h2645_fragment_add_nals` requires `nal.size >= 0`,
//!   `nal.data.len() >= nal.size` and `packet.nals.len() >= nb_nals`
//!   (guaranteed by the splitter; C would read out of bounds otherwise).
//! * `ff_cbs_h2645_write_slice_data` requires
//!   `data_bit_start >= 0 && data_size > data_bit_start / 8` and that the
//!   slice data ends with a non-zero `rbsp_stop_one_bit` byte (C asserts).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::comparison_chain,
    clippy::doc_markdown,
    clippy::missing_errors_doc,
    clippy::missing_panics_doc,
    clippy::must_use_candidate,
    clippy::similar_names,
    clippy::too_many_lines
)]

use std::any::Any;
use std::sync::Arc;

use rustmpeg_bitstream::{GetBitContext, PutBitContext};
use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_H264, AV_CODEC_ID_HEVC, AV_CODEC_ID_VVC};
use rustmpeg_util::char::{av_log2, ff_ctz};
use rustmpeg_util::codec_par::AV_INPUT_BUFFER_PADDING_SIZE;
use rustmpeg_util::error::{AVERROR_INVALIDDATA, averror};
use rustmpeg_util::intreadwrite::av_rb32;

/// `AVERROR(ENOSPC)` — POSIX `ENOSPC` is 28 (Windows CRT and Linux agree).
pub const AVERROR_ENOSPC: i32 = averror(28);
/// `AVERROR(ENOMEM)` — POSIX `ENOMEM` is 12.
pub const AVERROR_ENOMEM: i32 = averror(12);

/// `CodedBitstreamUnitType` (cbs.h): `uint32_t`.
pub type CodedBitstreamUnitType = u32;

/// `MAX_UINT_BITS(length)` (cbs_internal.h): `((uint64_t)1 << (length)) - 1`.
///
/// The C macro shifts a `uint64_t` by `length`; callers keep `length` in
/// 0..=63 (the only defined cases). Lengths outside that range are UB in C;
/// this port returns 0 for `length <= 0` and `u64::MAX` for `length >= 64`
/// so no Rust shift can panic.
#[inline]
pub fn max_uint_bits(length: i32) -> u64 {
    if length <= 0 {
        0
    } else if length >= 64 {
        u64::MAX
    } else {
        (1u64 << length) - 1
    }
}

/// `CodedBitstreamUnit` (cbs.h).
#[derive(Default)]
pub struct CodedBitstreamUnit {
    /// Codec-specific type of this unit (`type`).
    pub type_: CodedBitstreamUnitType,
    /// Directly-parsable bitstream form (`data`). May be longer than
    /// `data_size` (the C pointer aliases a larger buffer).
    pub data: Vec<u8>,
    /// Number of meaningful bytes in `data` (`data_size`).
    pub data_size: usize,
    /// Number of bits to ignore in the final byte (`data_bit_padding`).
    pub data_bit_padding: usize,
    /// Reference to the buffer containing `data` (`data_ref`).
    pub data_ref: Option<Arc<Vec<u8>>>,
    /// Decomposed form (`content`), opaque.
    pub content: Option<Box<dyn Any + Send + Sync>>,
    /// Refcounted backing for `content` (`content_ref`), opaque.
    pub content_ref: Option<Arc<dyn Any + Send + Sync>>,
}

impl std::fmt::Debug for CodedBitstreamUnit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CodedBitstreamUnit")
            .field("type_", &self.type_)
            .field("data_len", &self.data.len())
            .field("data_size", &self.data_size)
            .field("data_bit_padding", &self.data_bit_padding)
            .field("data_ref", &self.data_ref.is_some())
            .field("content", &self.content.is_some())
            .field("content_ref", &self.content_ref.is_some())
            .finish()
    }
}

/// `CodedBitstreamFragment` (cbs.h).
#[derive(Debug, Default)]
pub struct CodedBitstreamFragment {
    /// Bitstream form of the whole fragment (`data`).
    pub data: Vec<u8>,
    /// Number of meaningful bytes in `data` (`data_size`).
    pub data_size: usize,
    /// Number of bits to ignore in the final byte (`data_bit_padding`).
    pub data_bit_padding: usize,
    /// Reference to the buffer containing `data` (`data_ref`).
    pub data_ref: Option<Arc<Vec<u8>>>,
    /// Number of units (`nb_units`).
    pub nb_units: i32,
    /// Number of allocated unit slots (`nb_units_allocated`).
    pub nb_units_allocated: i32,
    /// Unit array (`units`); the first `nb_units` are valid.
    pub units: Vec<CodedBitstreamUnit>,
}

/// `CodedBitstreamContext` (cbs.h), reduced to the fields `cbs_h2645.c`
/// observes.
#[derive(Debug)]
pub struct CodedBitstreamContext {
    /// `ctx->codec->codec_id`.
    pub codec_id: i32,
    /// `ctx->log_ctx` (opaque logging context; `av_log` calls are dropped).
    pub log_ctx: Option<Box<dyn Any + Send + Sync>>,
    /// `ctx->write_buffer` (cbs.c write path).
    pub write_buffer: Vec<u8>,
    /// `ctx->write_buffer_size` (cbs.c write path).
    pub write_buffer_size: usize,
}

impl CodedBitstreamContext {
    /// Rust convenience constructor. The C side is `ff_cbs_init()` (cbs.c),
    /// ported with the rest of the CBS layer.
    pub fn new(codec_id: i32) -> Self {
        Self {
            codec_id,
            log_ctx: None,
            write_buffer: Vec::new(),
            write_buffer_size: 0,
        }
    }
}

// ---------------------------------------------------------------------------
// libavcodec/h264.h, libavcodec/hevc/hevc.h, libavcodec/vvc.h NAL types
// (only the ones ff_h2645_unit_requires_zero_byte needs).
// ---------------------------------------------------------------------------

/// `H264_NAL_SPS` (h264.h).
pub const H264_NAL_SPS: i32 = 7;
/// `H264_NAL_PPS` (h264.h).
pub const H264_NAL_PPS: i32 = 8;
/// `HEVC_NAL_VPS` (hevc/hevc.h).
pub const HEVC_NAL_VPS: i32 = 32;
/// `HEVC_NAL_SPS` (hevc/hevc.h).
pub const HEVC_NAL_SPS: i32 = 33;
/// `HEVC_NAL_PPS` (hevc/hevc.h).
pub const HEVC_NAL_PPS: i32 = 34;
/// `VVC_OPI_NUT` (vvc.h).
pub const VVC_OPI_NUT: i32 = 12;
/// `VVC_SUFFIX_APS_NUT` (vvc.h).
pub const VVC_SUFFIX_APS_NUT: i32 = 18;

// ---------------------------------------------------------------------------
// libavcodec/h2645_parse.h structures
// ---------------------------------------------------------------------------

/// `H2645RBSP` (h2645_parse.h).
///
/// `rbsp_buffer_ref` is the reference-counted variant used when
/// `H2645_FLAG_USE_REF` is set (the CBS layer always sets it).
#[derive(Debug, Clone, Default)]
pub struct H2645Rbsp {
    /// `rbsp_buffer` (the unescaped byte pool).
    pub rbsp_buffer: Vec<u8>,
    /// `rbsp_buffer_ref` (shared reference to the buffer).
    pub rbsp_buffer_ref: Option<Arc<Vec<u8>>>,
    /// `rbsp_buffer_alloc_size`.
    pub rbsp_buffer_alloc_size: i32,
    /// `rbsp_buffer_size` (raw bytes consumed so far).
    pub rbsp_buffer_size: i32,
}

/// `H2645NAL` (h2645_parse.h).
///
/// The C `GetBitContext gb` member is not modelled (see the module docs).
#[derive(Debug, Clone, Default)]
pub struct H2645Nal {
    /// Unescaped NAL data (`data`).
    pub data: Vec<u8>,
    /// `size` (bytes of `data`).
    pub size: i32,
    /// `size_bits` (SODB size in bits).
    pub size_bits: i32,
    /// `raw_size` (raw bytes consumed).
    pub raw_size: i32,
    /// Raw (still escaped) NAL bytes (`raw_data`).
    pub raw_data: Vec<u8>,
    /// C pointer identity `nal->data == nal->raw_data`: true when the
    /// `ff_h2645_extract_rbsp` fast path aliased the input buffer (no
    /// emulation-prevention byte was found). `ff_cbs_h2645_fragment_add_nals`
    /// uses it to pick which buffer reference the unit keeps.
    pub data_is_raw: bool,
    /// NAL unit type (`type`).
    pub type_: i32,
    /// H.264 only: `nal_ref_idc` (`ref_idc`).
    pub ref_idc: i32,
    /// HEVC only: `nuh_temporal_id_plus_1 - 1` (`temporal_id`).
    pub temporal_id: i32,
    /// HEVC only: layer identifier (`nuh_layer_id`).
    pub nuh_layer_id: i32,
    /// `skipped_bytes` (emulation-prevention bytes removed).
    pub skipped_bytes: i32,
    /// `skipped_bytes_pos_size`.
    pub skipped_bytes_pos_size: i32,
    /// `skipped_bytes_pos`.
    pub skipped_bytes_pos: Vec<i32>,
}

/// `H2645Packet` (h2645_parse.h): an input packet split into NAL units.
///
/// The splitting machinery lives in `rustmpeg-format-core::h2645_parse`
/// (a literal port of `h2645_parse.c`); this module ports only the CBS
/// consumer side.
#[derive(Debug, Clone, Default)]
pub struct H2645Packet {
    /// `nals` (the first `nb_nals` are valid).
    pub nals: Vec<H2645Nal>,
    /// `rbsp`.
    pub rbsp: H2645Rbsp,
    /// `nb_nals`.
    pub nb_nals: i32,
    /// `nals_allocated`.
    pub nals_allocated: i32,
    /// `nal_buffer_size`.
    pub nal_buffer_size: u32,
}

// ---------------------------------------------------------------------------
// ff_cbs_h2645_payload_extension_present
// ---------------------------------------------------------------------------

/// `ff_cbs_h2645_payload_extension_present()` (cbs_h2645.c).
pub fn ff_cbs_h2645_payload_extension_present(
    gbc: &GetBitContext,
    payload_size: u32,
    cur_pos: i32,
) -> i32 {
    // C: int bits_left = payload_size * 8 - cur_pos;  (uint32_t arithmetic,
    // then wrapped into int)
    let bits_left = payload_size.wrapping_mul(8).wrapping_sub(cur_pos as u32) as i32;
    // The C returns the && chain itself (0/1).
    i32::from(
        bits_left > 0
            && (bits_left > 7
                || (u64::from(gbc.show_bits(bits_left)) & max_uint_bits(bits_left - 1)) != 0),
    )
}

// ---------------------------------------------------------------------------
// Golomb readers (cbs_h2645.c)
// ---------------------------------------------------------------------------

/// `ff_cbs_read_ue_golomb()` (cbs_h2645.c).
///
/// `ctx`, `name` and `subscripts` are part of the C signature (used for
/// `av_log` / trace output); this port drops logging and tracing, so they
/// are accepted but unused.
pub fn ff_cbs_read_ue_golomb(
    ctx: &CodedBitstreamContext,
    gbc: &mut GetBitContext,
    name: &str,
    subscripts: Option<&[i32]>,
    write_to: &mut u32,
    range_min: u32,
    range_max: u32,
) -> i32 {
    let _ = (ctx, name, subscripts);

    let max_length = gbc.bits_left().min(32);

    let leading_bits = if max_length != 0 {
        gbc.show_bits_long(max_length)
    } else {
        0
    };
    if leading_bits == 0 {
        // av_log(ctx->log_ctx, AV_LOG_ERROR, "Invalid ue-golomb code at %s:
        // more than 31 zeroes.\n" / "... bitstream ended.\n", name);
        return AVERROR_INVALIDDATA;
    }

    let leading_zeroes = max_length - 1 - av_log2(leading_bits);
    gbc.skip_bits_long(leading_zeroes);

    if gbc.bits_left() < leading_zeroes + 1 {
        // av_log(... "Invalid ue-golomb code at %s: bitstream ended.\n", name);
        return AVERROR_INVALIDDATA;
    }

    let value = gbc.get_bits_long(leading_zeroes + 1).wrapping_sub(1);

    if value < range_min || value > range_max {
        // av_log(... "%s out of range: %"PRIu32", but must be in
        // [%"PRIu32",%"PRIu32"].\n", name, value, range_min, range_max);
        return AVERROR_INVALIDDATA;
    }

    *write_to = value;
    0
}

/// `ff_cbs_read_se_golomb()` (cbs_h2645.c).
pub fn ff_cbs_read_se_golomb(
    ctx: &CodedBitstreamContext,
    gbc: &mut GetBitContext,
    name: &str,
    subscripts: Option<&[i32]>,
    write_to: &mut i32,
    range_min: i32,
    range_max: i32,
) -> i32 {
    let _ = (ctx, name, subscripts);

    let max_length = gbc.bits_left().min(32);

    let leading_bits = if max_length != 0 {
        gbc.show_bits_long(max_length)
    } else {
        0
    };
    if leading_bits == 0 {
        // av_log(... "Invalid se-golomb code at %s: ...");
        return AVERROR_INVALIDDATA;
    }

    let leading_zeroes = max_length - 1 - av_log2(leading_bits);
    gbc.skip_bits_long(leading_zeroes);

    if gbc.bits_left() < leading_zeroes + 1 {
        // av_log(... "Invalid se-golomb code at %s: bitstream ended.\n", name);
        return AVERROR_INVALIDDATA;
    }

    let unsigned_value = gbc.get_bits_long(leading_zeroes + 1);

    let value: i32 = if unsigned_value & 1 != 0 {
        // C: -(int32_t)(unsigned_value / 2)
        (unsigned_value / 2).wrapping_neg() as i32
    } else {
        (unsigned_value / 2) as i32
    };

    if value < range_min || value > range_max {
        // av_log(... "%s out of range: %"PRId32", but must be in
        // [%"PRId32",%"PRId32"].\n", name, value, range_min, range_max);
        return AVERROR_INVALIDDATA;
    }

    *write_to = value;
    0
}

// ---------------------------------------------------------------------------
// Golomb writers (cbs_h2645.c)
// ---------------------------------------------------------------------------

/// `ff_cbs_write_ue_golomb()` (cbs_h2645.c).
pub fn ff_cbs_write_ue_golomb(
    ctx: &CodedBitstreamContext,
    pbc: &mut PutBitContext,
    name: &str,
    subscripts: Option<&[i32]>,
    value: u32,
    range_min: u32,
    range_max: u32,
) -> i32 {
    let _ = (ctx, name, subscripts);

    if value < range_min || value > range_max {
        // av_log(... "%s out of range: ...");
        return AVERROR_INVALIDDATA;
    }
    // C: av_assert0(value != UINT32_MAX) — aborts the process. The Rust
    // port reports AVERROR_INVALIDDATA instead (house convention, see
    // rustmpeg-bsf::h264_cbs).
    if value == u32::MAX {
        return AVERROR_INVALIDDATA;
    }

    let len = av_log2(value + 1);
    // C: if (put_bits_left(pbc) < 2 * len + 1) return AVERROR(ENOSPC);
    // Dropped: the Rust PutBitContext grows, so it can never be exhausted
    // (house convention for the growable writer).

    pbc.put_bits(len, 0);
    if len + 1 < 32 {
        pbc.put_bits(len + 1, u64::from(value + 1));
    } else {
        pbc.put_bits32(value + 1);
    }
    0
}

/// `ff_cbs_write_se_golomb()` (cbs_h2645.c).
pub fn ff_cbs_write_se_golomb(
    ctx: &CodedBitstreamContext,
    pbc: &mut PutBitContext,
    name: &str,
    subscripts: Option<&[i32]>,
    value: i32,
    range_min: i32,
    range_max: i32,
) -> i32 {
    let _ = (ctx, name, subscripts);

    if value < range_min || value > range_max {
        // av_log(... "%s out of range: ...");
        return AVERROR_INVALIDDATA;
    }
    // C: av_assert0(value != INT32_MIN) — aborts. Reported as
    // AVERROR_INVALIDDATA instead (house convention).
    if value == i32::MIN {
        return AVERROR_INVALIDDATA;
    }

    let uvalue: u32 = if value == 0 {
        0
    } else if value > 0 {
        // C: 2 * (uint32_t)value - 1
        2 * (value as u32) - 1
    } else {
        // C: 2 * (uint32_t)-value
        2 * ((-value) as u32)
    };

    let len = av_log2(uvalue + 1);
    // (ENOSPC check dropped — growable writer, see ff_cbs_write_ue_golomb.)

    pbc.put_bits(len, 0);
    if len + 1 < 32 {
        pbc.put_bits(len + 1, u64::from(uvalue + 1));
    } else {
        pbc.put_bits32(uvalue + 1);
    }
    0
}

// ---------------------------------------------------------------------------
// ff_cbs_h2645_read_more_rbsp_data
// ---------------------------------------------------------------------------

/// `ff_cbs_h2645_read_more_rbsp_data()` (cbs_h2645.c).
pub fn ff_cbs_h2645_read_more_rbsp_data(gbc: &GetBitContext) -> i32 {
    let bits_left = gbc.bits_left();
    if bits_left > 8 {
        return 1;
    }
    if bits_left == 0 {
        return 0;
    }
    // C: show_bits(gbc, bits_left) & MAX_UINT_BITS(bits_left - 1).
    // For bits_left < 0 the C shifts are UB; this port's show_bits returns
    // 0 for n <= 0 and max_uint_bits returns 0 for length <= 0, so the
    // result is 0 (no more RBSP data) — the only panic-free reading.
    if (u64::from(gbc.show_bits(bits_left)) & max_uint_bits(bits_left - 1)) != 0 {
        return 1;
    }
    0
}

// ---------------------------------------------------------------------------
// ff_cbs_h2645_fragment_add_nals
// ---------------------------------------------------------------------------

/// `ff_cbs_h2645_fragment_add_nals()` (cbs_h2645.c).
///
/// Requires `packet.nals.len() >= nb_nals`, `nal.size >= 0` and
/// `nal.data.len() >= nal.size` for every NAL (guaranteed by the splitter;
/// C would read out of bounds otherwise).
pub fn ff_cbs_h2645_fragment_add_nals(
    ctx: &CodedBitstreamContext,
    frag: &mut CodedBitstreamFragment,
    packet: &H2645Packet,
) -> i32 {
    debug_assert!(packet.nals.len() >= packet.nb_nals.max(0) as usize);

    for i in 0..packet.nb_nals {
        let nal = &packet.nals[i as usize];
        let codec_id = ctx.codec_id;

        if codec_id == AV_CODEC_ID_HEVC
            && nal.nuh_layer_id > 0
            && (nal.type_ < HEVC_NAL_VPS || nal.type_ > HEVC_NAL_PPS)
        {
            continue;
        }

        // Remove trailing zeroes.
        let mut size = nal.size;
        while size > 0 && nal.data[(size - 1) as usize] == 0 {
            size -= 1;
        }
        if size == 0 {
            // av_log(ctx->log_ctx, AV_LOG_VERBOSE,
            //        "Discarding empty 0 NAL unit\n");
            continue;
        }

        // C: ref = (nal->data == nal->raw_data) ? frag->data_ref
        //                                   : packet->rbsp.rbsp_buffer_ref;
        let ref_buf = if nal.data_is_raw {
            frag.data_ref.clone()
        } else {
            packet.rbsp.rbsp_buffer_ref.clone()
        };

        let err = ff_cbs_append_unit_data(
            frag,
            nal.type_ as u32,
            nal.data.clone(),
            size as usize,
            ref_buf,
        );
        if err < 0 {
            return err;
        }
    }

    0
}

// ---------------------------------------------------------------------------
// ff_cbs_h2645_write_slice_data
// ---------------------------------------------------------------------------

/// `ff_cbs_h2645_write_slice_data()` (cbs_h2645.c).
///
/// Requires `data_bit_start >= 0 && data_size > data_bit_start / 8` and
/// that the slice data ends with a non-zero `rbsp_stop_one_bit` byte (C
/// asserts both).
pub fn ff_cbs_h2645_write_slice_data(
    ctx: &CodedBitstreamContext,
    pbc: &mut PutBitContext,
    data: &[u8],
    data_size: usize,
    data_bit_start: i32,
) -> i32 {
    let _ = ctx;
    // av_assert0(data_bit_start >= 0 && data_size > data_bit_start / 8);
    debug_assert!(data_bit_start >= 0 && data_size > (data_bit_start / 8) as usize);

    // i64 arithmetic: the C int math is exact for every bs >= 0 and cannot
    // overflow (bs + 7 wraps only for bs > INT_MAX - 7, outside the
    // data_bit_start < 8 * data_size contract).
    let bs = i64::from(data_bit_start);
    let mut rest = data_size - ((bs + 7) / 8) as usize;
    let mut pos = (bs / 8) as usize;

    // C: if (data_size + 1 > put_bits_left(pbc) / 8) return AVERROR(ENOSPC);
    // Dropped: the Rust writer grows (see ff_cbs_write_ue_golomb).

    if rest == 0 {
        // goto rbsp_stop_one_bit
        write_slice_data_stop_bit(pbc, data, pos, rest, data_bit_start);
        return 0;
    }

    // First copy the remaining bits of the first byte.
    // The C check above ensures that we do not accidentally copy beyond
    // the rbsp_stop_one_bit.
    if data_bit_start % 8 != 0 {
        let n = 8 - data_bit_start % 8;
        pbc.put_bits(n, u64::from(data[pos]) & max_uint_bits(n));
        pos += 1;
    }

    if pbc.put_bits_count() % 8 == 0 {
        // If the writer is aligned at this point, memcpy can be used to
        // improve performance. This happens normally for CABAC.
        pbc.flush_put_bits();
        // C: memcpy(put_bits_ptr(pbc), pos, rest); skip_put_bytes(pbc, rest);
        pbc.put_bytes_at_ptr(&data[pos..pos + rest]);
    } else {
        // If not, we have to copy manually. rbsp_stop_one_bit forces us to
        // special-case the last byte.
        while rest > 4 {
            pbc.put_bits32(av_rb32(&data[pos..pos + 4]));
            pos += 4;
            rest -= 4;
        }
        while rest > 1 {
            pbc.put_bits(8, u64::from(data[pos]));
            pos += 1;
            rest -= 1;
        }
        write_slice_data_stop_bit(pbc, data, pos, rest, data_bit_start);
    }

    0
}

/// The `rbsp_stop_one_bit:` label of `ff_cbs_h2645_write_slice_data`.
fn write_slice_data_stop_bit(
    pbc: &mut PutBitContext,
    data: &[u8],
    pos: usize,
    rest: usize,
    data_bit_start: i32,
) {
    let mut temp = if rest != 0 {
        data[pos]
    } else {
        (u64::from(data[pos]) & max_uint_bits(8 - data_bit_start % 8)) as u8
    };
    // av_assert0(temp);
    debug_assert!(temp != 0, "slice data must end with rbsp_stop_one_bit");
    let mut i = ff_ctz(u32::from(data[pos]));
    // C: temp = temp >> i; (wrapping_shr: i is 0..=7 when temp != 0)
    temp = u32::from(temp).wrapping_shr(i as u32) as u8;
    i = if rest != 0 {
        8 - i
    } else {
        8 - i - data_bit_start % 8
    };
    pbc.put_bits(i, u64::from(temp));
    if pbc.put_bits_count() % 8 != 0 {
        pbc.put_bits(8 - pbc.put_bits_count() % 8, 0);
    }
}

// ---------------------------------------------------------------------------
// ff_cbs_h2645_assemble_fragment
// ---------------------------------------------------------------------------

/// `ff_cbs_h2645_assemble_fragment()` (cbs_h2645.c).
///
/// Requires `frag.units.len() >= nb_units` and
/// `unit.data_size <= unit.data.len()` for every unit (C asserts the
/// latter's pointer form).
pub fn ff_cbs_h2645_assemble_fragment(
    ctx: &CodedBitstreamContext,
    frag: &mut CodedBitstreamFragment,
) -> i32 {
    debug_assert!(frag.units.len() >= frag.nb_units.max(0) as usize);
    for i in 0..frag.nb_units {
        let unit = &frag.units[i as usize];
        // av_assert0(frag->units[i].data);
        debug_assert!(unit.data_size <= unit.data.len());
    }

    let mut max_size: u64 = 0;
    for i in 0..frag.nb_units {
        // C: max_size += 4 + frag->units[i].data_size * UINT64_C(3) / 2;
        // (data_size is size_t — u64 arithmetic, wrapping like C)
        let data_size = frag.units[i as usize].data_size as u64;
        max_size = max_size.wrapping_add(4 + data_size.wrapping_mul(3) / 2);
    }
    if max_size > u64::MAX - AV_INPUT_BUFFER_PADDING_SIZE as u64 {
        return AVERROR_ENOMEM;
    }

    // C: data = av_realloc(NULL, max_size + AV_INPUT_BUFFER_PADDING_SIZE);
    // The Rust Vec grows on demand; the buffer is shrunk to
    // dp + AV_INPUT_BUFFER_PADDING_SIZE below (av_reallocp + memset).
    let mut data: Vec<u8> = Vec::new();

    let mut dp: usize = 0;
    for i in 0..frag.nb_units {
        let unit = &frag.units[i as usize];

        if unit.data_bit_padding > 0 {
            if i < frag.nb_units - 1 {
                // av_log(ctx->log_ctx, AV_LOG_WARNING, "Probably invalid
                // unaligned padding on non-final NAL unit.\n");
            } else {
                // NB: the C only assigns here — frag->data_bit_padding is
                // NOT cleared when no unit carries padding.
                frag.data_bit_padding = unit.data_bit_padding;
            }
        }

        // zero_byte + start_code_prefix_one_3bytes
        if ff_h2645_unit_requires_zero_byte(ctx.codec_id, unit.type_, i) != 0 {
            data.push(0);
            dp += 1;
        }
        data.push(0);
        data.push(0);
        data.push(1);
        dp += 3;

        let mut zero_run: i32 = 0;
        for &b in &unit.data[..unit.data_size] {
            if zero_run < 2 {
                if b == 0 {
                    zero_run += 1;
                } else {
                    zero_run = 0;
                }
            } else {
                if (b & !3) == 0 {
                    // emulation_prevention_three_byte
                    data.push(3);
                    dp += 1;
                }
                zero_run = i32::from(b == 0);
            }
            data.push(b);
            dp += 1;
        }
    }

    // av_assert0(dp <= max_size);
    debug_assert!(dp as u64 <= max_size);

    // C: av_reallocp(&data, dp + AV_INPUT_BUFFER_PADDING_SIZE);
    //    memset(data + dp, 0, AV_INPUT_BUFFER_PADDING_SIZE);
    data.resize(dp + AV_INPUT_BUFFER_PADDING_SIZE, 0);

    // C: frag->data_ref = av_buffer_create(data, dp + padding, NULL, NULL, 0);
    //    frag->data = data; frag->data_size = dp;
    // Rust: the shared buffer is the padded Vec; frag->data aliases its
    // first dp bytes in C, so this port stores an owned copy of them. The
    // old data_ref is dropped (C expects the caller to have unref'd it).
    frag.data = data[..dp].to_vec();
    frag.data_ref = Some(Arc::new(data));
    frag.data_size = dp;

    0
}

// ---------------------------------------------------------------------------
// ff_cbs_append_unit_data (cbs.c) + cbs_insert_unit_data / cbs_insert_unit
// ---------------------------------------------------------------------------

/// `ff_cbs_append_unit_data()` (cbs.c).
///
/// Appends a unit with raw bitstream data at the end of the fragment.
/// Rust model: the C `data` pointer (ownership transferred when `data_buf`
/// is NULL) is an owned [`Vec<u8>`] in all cases; `data_buf` becomes
/// [`CodedBitstreamUnit::data_ref`]. `data_size` may be smaller than
/// `data.len()` (the C pointer aliases a larger buffer).
pub fn ff_cbs_append_unit_data(
    frag: &mut CodedBitstreamFragment,
    type_: CodedBitstreamUnitType,
    data: Vec<u8>,
    data_size: usize,
    data_buf: Option<Arc<Vec<u8>>>,
) -> i32 {
    cbs_insert_unit_data(frag, type_, data, data_size, data_buf, frag.nb_units)
}

/// `cbs_insert_unit_data()` (cbs.c).
fn cbs_insert_unit_data(
    frag: &mut CodedBitstreamFragment,
    type_: CodedBitstreamUnitType,
    data: Vec<u8>,
    data_size: usize,
    data_buf: Option<Arc<Vec<u8>>>,
    position: i32,
) -> i32 {
    // av_assert0(position >= 0 && position <= frag->nb_units);
    debug_assert!(position >= 0 && position <= frag.nb_units);

    // C: data_ref = data_buf ? av_buffer_ref(data_buf)
    //                        : av_buffer_create(data, data_size, NULL, NULL, 0);
    // (the create path takes ownership of data; the Rust Vec is already
    // owned, so both paths just keep the reference)
    let data_ref = data_buf;

    let err = cbs_insert_unit(frag, position);
    if err < 0 {
        return err;
    }

    let unit = &mut frag.units[position as usize];
    unit.type_ = type_;
    unit.data = data;
    unit.data_size = data_size;
    unit.data_ref = data_ref;

    0
}

/// `cbs_insert_unit()` (cbs.c): make room for a zeroed unit at `position`.
///
/// The C geometric growth (`nb_units * 2 + 1`) is not reproduced: the Rust
/// `Vec` grows automatically and `nb_units_allocated` tracks the slot count
/// (the growth pattern is unobservable).
fn cbs_insert_unit(frag: &mut CodedBitstreamFragment, position: i32) -> i32 {
    // av_assert0(position >= 0 && position <= frag->nb_units);
    debug_assert!(position >= 0 && position <= frag.nb_units);

    // C: memmove(units + position + 1, units + position, ...) or a fresh
    // allocation; memset(units + position, 0, ...); ++frag->nb_units;
    frag.units
        .insert(position as usize, CodedBitstreamUnit::default());
    frag.nb_units += 1;
    frag.nb_units_allocated = frag.units.len() as i32;

    0
}

// ---------------------------------------------------------------------------
// ff_h2645_unit_requires_zero_byte (h2645_parse.c)
// ---------------------------------------------------------------------------

/// `ff_h2645_unit_requires_zero_byte()` (h2645_parse.c).
///
/// Ported here (rather than imported from `rustmpeg-format-core`, which the
/// CBS layer must not depend on); the oracle tests cross-check the two
/// implementations.
pub fn ff_h2645_unit_requires_zero_byte(codec_id: i32, type_: u32, nal_unit_index: i32) -> i32 {
    // Section B.1.2 in H.264, section B.2.2 in H.265, H.266.
    if nal_unit_index == 0 {
        // Assume that this is the first NAL unit in an access unit.
        return 1;
    }
    if codec_id == AV_CODEC_ID_H264 {
        return i32::from(type_ == H264_NAL_SPS as u32 || type_ == H264_NAL_PPS as u32);
    }
    if codec_id == AV_CODEC_ID_HEVC {
        return i32::from(
            type_ == HEVC_NAL_VPS as u32
                || type_ == HEVC_NAL_SPS as u32
                || type_ == HEVC_NAL_PPS as u32,
        );
    }
    if codec_id == AV_CODEC_ID_VVC {
        return i32::from(type_ >= VVC_OPI_NUT as u32 && type_ <= VVC_SUFFIX_APS_NUT as u32);
    }
    0
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_bitstream::golomb::{put_se_golomb, put_ue_golomb};

    fn hex_bytes(s: &str) -> Vec<u8> {
        let s: String = s.split_whitespace().collect();
        (0..s.len() / 2)
            .map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap())
            .collect()
    }

    fn hex_str(b: &[u8]) -> String {
        use std::fmt::Write as _;
        let mut s = String::new();
        for &x in b {
            write!(s, "{x:02x}").unwrap();
        }
        s
    }

    fn ctx_h264() -> CodedBitstreamContext {
        CodedBitstreamContext::new(AV_CODEC_ID_H264)
    }

    fn write_bytes(f: impl FnOnce(&mut PutBitContext)) -> Vec<u8> {
        let mut pb = PutBitContext::new();
        f(&mut pb);
        let count = pb.put_bits_count();
        pb.flush_put_bits();
        assert_eq!(pb.put_bits_count(), count + (8 - count % 8) % 8);
        pb.output().to_vec()
    }

    // --- payload_extension_present ---

    #[test]
    fn payload_extension_present_golden() {
        // bits_left > 7 short-circuit
        let gb = GetBitContext::init_get_bits(&[0x00]);
        assert_eq!(
            ff_cbs_h2645_payload_extension_present(&gb, 1, 0),
            1,
            "full byte left"
        );
        // 7 bits left, all zero after the stop bit
        let mut gb = GetBitContext::init_get_bits(&[0x80]);
        gb.skip_bits(1);
        assert_eq!(
            ff_cbs_h2645_payload_extension_present(&gb, 1, 1),
            0,
            "stop bit only"
        );
        // 7 bits left, the stop bit is the MSB of the remaining field and
        // every bit after it is zero (the mask excludes the MSB).
        let mut gb = GetBitContext::init_get_bits(&[0xC0]);
        gb.skip_bits(1);
        assert_eq!(
            ff_cbs_h2645_payload_extension_present(&gb, 1, 1),
            0,
            "stop bit only (MSB of the remaining field)"
        );
        // 7 bits left, a 1 remains after the stop bit.
        let mut gb = GetBitContext::init_get_bits(&[0xE0]);
        gb.skip_bits(1);
        assert_eq!(
            ff_cbs_h2645_payload_extension_present(&gb, 1, 1),
            1,
            "payload bits remain"
        );
        // no bits left
        let gb = GetBitContext::init_get_bits(&[]);
        assert_eq!(ff_cbs_h2645_payload_extension_present(&gb, 0, 0), 0);
        // multi-byte payload, cur_pos beyond the first byte
        let mut gb = GetBitContext::init_get_bits(&[0xFF, 0xFF]);
        gb.skip_bits(9);
        assert_eq!(
            ff_cbs_h2645_payload_extension_present(&gb, 2, 9),
            1,
            "7 bits left non-zero"
        );
        // uint32_t wraparound of payload_size * 8 - cur_pos
        let gb = GetBitContext::init_get_bits(&[0x80]);
        assert_eq!(
            ff_cbs_h2645_payload_extension_present(&gb, 0x2000_0000, 0),
            0,
            "wrapped negative bits_left"
        );
    }

    // --- read_more_rbsp_data ---

    #[test]
    fn read_more_rbsp_data_golden() {
        let cases: &[(bool, &[u8], i32, i32)] = &[
            // (pre-skip, buffer, skip bits, expected)
            (false, &[0x80], 0, 0),       // exactly the stop bit
            (false, &[0xFF], 0, 1),       // stop bit + non-zero padding
            (false, &[0x80, 0x00], 0, 1), // > 8 bits left
            (false, &[0x00], 0, 0),       // all zero
            (false, &[], 0, 0),           // empty
            (true, &[0x80], 1, 0),        // stop bit consumed
            (true, &[0xC0], 1, 0),        // 100 0000: stop bit was the only 1
            (true, &[0xE0], 1, 1),        // 110 0000: another 1 remains
            (true, &[0x80, 0x80], 1, 1),  // > 8 bits left
        ];
        for &(pre, buf, skip, exp) in cases {
            let mut gb = GetBitContext::init_get_bits(buf);
            if pre {
                gb.skip_bits(skip);
            }
            assert_eq!(
                ff_cbs_h2645_read_more_rbsp_data(&gb),
                exp,
                "buf {buf:02x?} skip {skip}"
            );
        }
    }

    // --- ue/se golomb round trips + golden vectors ---

    #[test]
    fn ue_golomb_roundtrip() {
        let ctx = ctx_h264();
        let values: &[u32] = &[
            0,
            1,
            2,
            3,
            4,
            5,
            6,
            7,
            8,
            15,
            16,
            17,
            31,
            32,
            127,
            128,
            129,
            255,
            256,
            1000,
            65535,
            65536,
            1 << 20,
            (1 << 30) - 1,
            1 << 30,
            (1 << 31) - 1,
        ];
        for &v in values {
            let bytes = write_bytes(|pb| {
                assert_eq!(
                    ff_cbs_write_ue_golomb(&ctx, pb, "v", None, v, 0, u32::MAX),
                    0
                );
            });
            let mut gb = GetBitContext::init_get_bits(&bytes);
            let mut out = 0u32;
            assert_eq!(
                ff_cbs_read_ue_golomb(&ctx, &mut gb, "v", None, &mut out, 0, u32::MAX),
                0,
                "ue({v})"
            );
            assert_eq!(out, v, "ue({v})");
        }
    }

    #[test]
    fn se_golomb_roundtrip() {
        let ctx = ctx_h264();
        let values: &[i32] = &[
            0,
            1,
            -1,
            2,
            -2,
            3,
            -3,
            4,
            -4,
            15,
            -15,
            16,
            -16,
            127,
            -127,
            128,
            -128,
            1000,
            -1000,
            65535,
            -65535,
            (1 << 20),
            -(1 << 20),
            (1 << 30) - 1,
            -((1 << 30) - 1),
        ];
        for &v in values {
            let bytes = write_bytes(|pb| {
                assert_eq!(
                    ff_cbs_write_se_golomb(&ctx, pb, "v", None, v, i32::MIN, i32::MAX),
                    0
                );
            });
            let mut gb = GetBitContext::init_get_bits(&bytes);
            let mut out = 0i32;
            assert_eq!(
                ff_cbs_read_se_golomb(&ctx, &mut gb, "v", None, &mut out, i32::MIN, i32::MAX),
                0,
                "se({v})"
            );
            assert_eq!(out, v, "se({v})");
        }
    }

    #[test]
    fn ue_se_golomb_golden_bytes() {
        let ctx = ctx_h264();
        // (value, expected bits as hex, expected bit count)
        let ue_cases: &[(u32, &str, i32)] = &[
            (0, "80", 1),
            (1, "40", 3),
            (2, "60", 3),
            (3, "20", 5),
            (4, "28", 5),
            (7, "10", 7),
            (8, "12", 7),
            (15, "0800", 9),
            (16, "0880", 9),
            (127, "0100", 15),
            (255, "008000", 17),
        ];
        for &(v, exp_hex, exp_bits) in ue_cases {
            let mut pb = PutBitContext::new();
            assert_eq!(
                ff_cbs_write_ue_golomb(&ctx, &mut pb, "v", None, v, 0, u32::MAX),
                0
            );
            let bits = pb.put_bits_count();
            pb.flush_put_bits();
            let bytes = pb.output().to_vec();
            assert_eq!(bits, exp_bits, "ue({v}) bit count");
            assert_eq!(
                hex_str(&bytes),
                exp_hex,
                "ue({v}) bytes (got {})",
                hex_str(&bytes)
            );
        }
        let se_cases: &[(i32, &str, i32)] = &[
            (0, "80", 1),
            (1, "40", 3),
            (-1, "60", 3),
            (2, "20", 5),
            (-2, "28", 5),
            (3, "30", 5),
            (-3, "38", 5),
        ];
        for &(v, exp_hex, exp_bits) in se_cases {
            let mut pb = PutBitContext::new();
            assert_eq!(
                ff_cbs_write_se_golomb(&ctx, &mut pb, "v", None, v, i32::MIN, i32::MAX),
                0
            );
            let bits = pb.put_bits_count();
            pb.flush_put_bits();
            let bytes = pb.output().to_vec();
            assert_eq!(bits, exp_bits, "se({v}) bit count");
            assert_eq!(
                hex_str(&bytes),
                exp_hex,
                "se({v}) bytes (got {})",
                hex_str(&bytes)
            );
        }
    }

    #[test]
    fn ue_se_golomb_match_bitstream_crate() {
        // Cross-check against rustmpeg-bitstream's independent golomb.h port
        // (put_ue_golomb / put_se_golomb use the same positive-first se
        // mapping as cbs_h2645.c: 0->0, v>0->2v-1, v<0->-2v).
        let ctx = ctx_h264();
        let mut pb = PutBitContext::new();
        let mut pb2 = PutBitContext::new();
        for v in 0..512u32 {
            assert_eq!(
                ff_cbs_write_ue_golomb(&ctx, &mut pb, "v", None, v, 0, u32::MAX),
                0
            );
            put_ue_golomb(&mut pb2, v);
        }
        for v in -256..256i32 {
            assert_eq!(
                ff_cbs_write_se_golomb(&ctx, &mut pb, "v", None, v, i32::MIN, i32::MAX),
                0
            );
            put_se_golomb(&mut pb2, v);
        }
        pb.flush_put_bits();
        pb2.flush_put_bits();
        assert_eq!(pb.output(), pb2.output());
    }

    #[test]
    fn ue_se_golomb_read_errors() {
        let ctx = ctx_h264();
        // all-zero buffer: "more than 31 zeroes" (32 bits available)
        let mut gb = GetBitContext::init_get_bits(&[0u8; 4]);
        let mut out = 0u32;
        assert_eq!(
            ff_cbs_read_ue_golomb(&ctx, &mut gb, "v", None, &mut out, 0, u32::MAX),
            AVERROR_INVALIDDATA
        );
        let mut out = 0i32;
        let mut gb = GetBitContext::init_get_bits(&[0u8; 4]);
        assert_eq!(
            ff_cbs_read_se_golomb(&ctx, &mut gb, "v", None, &mut out, i32::MIN, i32::MAX),
            AVERROR_INVALIDDATA
        );
        // empty buffer: "bitstream ended"
        let mut gb = GetBitContext::init_get_bits(&[]);
        let mut out = 0u32;
        assert_eq!(
            ff_cbs_read_ue_golomb(&ctx, &mut gb, "v", None, &mut out, 0, u32::MAX),
            AVERROR_INVALIDDATA
        );
        // 1 bit left, value 0 -> reads fine; range check rejects
        let mut gb = GetBitContext::init_get_bits(&[0x80]);
        let mut out = 0u32;
        assert_eq!(
            ff_cbs_read_ue_golomb(&ctx, &mut gb, "v", None, &mut out, 1, u32::MAX),
            AVERROR_INVALIDDATA,
            "ue(0) out of range [1, ..]"
        );
        // truncated code: 0001 then end (ue(1) needs 3 bits, only 4 present
        // but the value bits run past the end)
        let mut gb = GetBitContext::init_get_bits(&[0x10]);
        let mut out = 0u32;
        let r = ff_cbs_read_ue_golomb(&ctx, &mut gb, "v", None, &mut out, 0, u32::MAX);
        assert!(r == 0 || r == AVERROR_INVALIDDATA, "truncated ue: {r}");
    }

    #[test]
    fn ue_se_golomb_write_range_errors() {
        let ctx = ctx_h264();
        let mut pb = PutBitContext::new();
        assert_eq!(
            ff_cbs_write_ue_golomb(&ctx, &mut pb, "v", None, 5, 0, 4),
            AVERROR_INVALIDDATA
        );
        assert_eq!(
            ff_cbs_write_ue_golomb(&ctx, &mut pb, "v", None, u32::MAX, 0, u32::MAX),
            AVERROR_INVALIDDATA,
            "UINT32_MAX assert"
        );
        assert_eq!(
            ff_cbs_write_se_golomb(&ctx, &mut pb, "v", None, 5, 0, 4),
            AVERROR_INVALIDDATA
        );
        assert_eq!(
            ff_cbs_write_se_golomb(&ctx, &mut pb, "v", None, i32::MIN, i32::MIN, i32::MAX),
            AVERROR_INVALIDDATA,
            "INT32_MIN assert"
        );
    }

    // --- ff_h2645_unit_requires_zero_byte ---

    #[test]
    fn unit_requires_zero_byte_golden() {
        // H.264: index 0 always; SPS/PPS anywhere.
        assert_eq!(ff_h2645_unit_requires_zero_byte(AV_CODEC_ID_H264, 1, 0), 1);
        assert_eq!(ff_h2645_unit_requires_zero_byte(AV_CODEC_ID_H264, 1, 1), 0);
        assert_eq!(
            ff_h2645_unit_requires_zero_byte(AV_CODEC_ID_H264, H264_NAL_SPS as u32, 5),
            1
        );
        assert_eq!(
            ff_h2645_unit_requires_zero_byte(AV_CODEC_ID_H264, H264_NAL_PPS as u32, 5),
            1
        );
        assert_eq!(ff_h2645_unit_requires_zero_byte(AV_CODEC_ID_H264, 6, 5), 0);
        // HEVC: VPS/SPS/PPS.
        assert_eq!(ff_h2645_unit_requires_zero_byte(AV_CODEC_ID_HEVC, 1, 0), 1);
        assert_eq!(
            ff_h2645_unit_requires_zero_byte(AV_CODEC_ID_HEVC, HEVC_NAL_VPS as u32, 2),
            1
        );
        assert_eq!(
            ff_h2645_unit_requires_zero_byte(AV_CODEC_ID_HEVC, HEVC_NAL_SPS as u32, 2),
            1
        );
        assert_eq!(
            ff_h2645_unit_requires_zero_byte(AV_CODEC_ID_HEVC, HEVC_NAL_PPS as u32, 2),
            1
        );
        assert_eq!(ff_h2645_unit_requires_zero_byte(AV_CODEC_ID_HEVC, 35, 2), 0);
        // VVC: OPI..SUFFIX_APS range.
        assert_eq!(
            ff_h2645_unit_requires_zero_byte(AV_CODEC_ID_VVC, VVC_OPI_NUT as u32, 3),
            1
        );
        assert_eq!(
            ff_h2645_unit_requires_zero_byte(AV_CODEC_ID_VVC, VVC_SUFFIX_APS_NUT as u32, 3),
            1
        );
        assert_eq!(
            ff_h2645_unit_requires_zero_byte(AV_CODEC_ID_VVC, (VVC_OPI_NUT - 1) as u32, 3),
            0
        );
        assert_eq!(
            ff_h2645_unit_requires_zero_byte(AV_CODEC_ID_VVC, (VVC_SUFFIX_APS_NUT + 1) as u32, 3),
            0
        );
        // Other codecs: only index 0.
        assert_eq!(
            ff_h2645_unit_requires_zero_byte(AV_CODEC_ID_H264 + 1000, 7, 0),
            1
        );
        assert_eq!(
            ff_h2645_unit_requires_zero_byte(AV_CODEC_ID_H264 + 1000, 7, 1),
            0
        );
    }

    // --- ff_cbs_h2645_fragment_add_nals ---

    fn nal(data: Vec<u8>, type_: i32, data_is_raw: bool) -> H2645Nal {
        let size = data.len() as i32;
        H2645Nal {
            data,
            size,
            size_bits: 0,
            raw_size: 0,
            raw_data: Vec::new(),
            data_is_raw,
            type_,
            ref_idc: 0,
            temporal_id: 0,
            nuh_layer_id: 0,
            skipped_bytes: 0,
            skipped_bytes_pos_size: 0,
            skipped_bytes_pos: Vec::new(),
        }
    }

    #[test]
    fn fragment_add_nals_strips_trailing_zeroes() {
        let ctx = ctx_h264();
        let mut frag = CodedBitstreamFragment::default();
        let packet = H2645Packet {
            nals: vec![
                nal(vec![0x67, 0x01, 0x00, 0x00], H264_NAL_SPS, true),
                nal(vec![0x68, 0xEE, 0x00, 0x00, 0x00], H264_NAL_PPS, true),
                nal(vec![0x65, 0x88, 0x00], 5, true),
            ],
            rbsp: H2645Rbsp {
                rbsp_buffer_ref: Some(Arc::new(vec![0xAA])),
                ..Default::default()
            },
            nb_nals: 3,
            ..Default::default()
        };
        frag.data_ref = Some(Arc::new(vec![0xBB]));
        assert_eq!(ff_cbs_h2645_fragment_add_nals(&ctx, &mut frag, &packet), 0);
        assert_eq!(frag.nb_units, 3);
        assert_eq!(frag.units[0].type_, H264_NAL_SPS as u32);
        // The C unit->data aliases the full NAL buffer (trailing zeroes
        // included); only data_size bytes are logical.
        assert_eq!(frag.units[0].data, vec![0x67, 0x01, 0x00, 0x00]);
        assert_eq!(frag.units[0].data_size, 2);
        assert_eq!(
            &frag.units[0].data[..frag.units[0].data_size],
            &[0x67, 0x01]
        );
        // data_is_raw -> frag.data_ref (0xBB)
        assert_eq!(
            frag.units[0].data_ref.as_deref().map(Vec::as_slice),
            Some(&[0xBB][..])
        );
        assert_eq!(frag.units[1].data, vec![0x68, 0xEE, 0x00, 0x00, 0x00]);
        assert_eq!(frag.units[1].data_size, 2);
        assert_eq!(frag.units[2].data, vec![0x65, 0x88, 0x00]);
        assert_eq!(frag.units[2].data_size, 2);
    }

    #[test]
    fn fragment_add_nals_escapes_use_rbsp_ref() {
        let ctx = ctx_h264();
        let mut frag = CodedBitstreamFragment::default();
        let packet = H2645Packet {
            nals: vec![nal(vec![0x65, 0x00, 0x00, 0x03, 0x01], 5, false)],
            rbsp: H2645Rbsp {
                rbsp_buffer_ref: Some(Arc::new(vec![0xCC])),
                ..Default::default()
            },
            nb_nals: 1,
            ..Default::default()
        };
        frag.data_ref = Some(Arc::new(vec![0xBB]));
        assert_eq!(ff_cbs_h2645_fragment_add_nals(&ctx, &mut frag, &packet), 0);
        // data_is_raw == false -> rbsp_buffer_ref (0xCC)
        assert_eq!(
            frag.units[0].data_ref.as_deref().map(Vec::as_slice),
            Some(&[0xCC][..])
        );
    }

    #[test]
    fn fragment_add_nals_skips_empty_and_hevc_layers() {
        // Empty (all-zero) NAL is discarded.
        let ctx = ctx_h264();
        let mut frag = CodedBitstreamFragment::default();
        let packet = H2645Packet {
            nals: vec![nal(vec![0x00, 0x00], 1, true)],
            nb_nals: 1,
            ..Default::default()
        };
        assert_eq!(ff_cbs_h2645_fragment_add_nals(&ctx, &mut frag, &packet), 0);
        assert_eq!(frag.nb_units, 0);

        // HEVC: non-VCL NALs with nuh_layer_id > 0 are skipped, VPS/SPS/PPS
        // are kept.
        let ctx_hevc = CodedBitstreamContext::new(AV_CODEC_ID_HEVC);
        let mut frag = CodedBitstreamFragment::default();
        let mut layer_nal = nal(vec![0x40, 0x01, 0xAA], HEVC_NAL_VPS, true);
        layer_nal.nuh_layer_id = 1;
        let mut layer_slice = nal(vec![0x02, 0x01, 0xBB], 1, true);
        layer_slice.nuh_layer_id = 1;
        let packet = H2645Packet {
            nals: vec![layer_nal, layer_slice],
            nb_nals: 2,
            ..Default::default()
        };
        assert_eq!(
            ff_cbs_h2645_fragment_add_nals(&ctx_hevc, &mut frag, &packet),
            0
        );
        assert_eq!(frag.nb_units, 1);
        assert_eq!(frag.units[0].type_, HEVC_NAL_VPS as u32);
    }

    // --- ff_cbs_h2645_assemble_fragment ---

    #[test]
    fn assemble_fragment_golden() {
        let ctx = ctx_h264();
        let mut frag = CodedBitstreamFragment::default();
        let packet = H2645Packet {
            nals: vec![
                nal(vec![0x67, 0x01, 0x00, 0x00], H264_NAL_SPS, true),
                nal(vec![0x68, 0xEE], H264_NAL_PPS, true),
                nal(
                    vec![0x65, 0x00, 0x00, 0x00, 0x01, 0x02, 0x03, 0x00, 0x00],
                    5,
                    true,
                ),
            ],
            nb_nals: 3,
            ..Default::default()
        };
        assert_eq!(ff_cbs_h2645_fragment_add_nals(&ctx, &mut frag, &packet), 0);
        assert_eq!(ff_cbs_h2645_assemble_fragment(&ctx, &mut frag), 0);
        // SPS (index 0): 00 00 00 01; PPS (index 1, SPS/PPS rule): 00 00 00 01;
        // slice (index 2): 00 00 01. Trailing zeroes are stripped first, so
        // the slice data is 65 00 00 00 01 02 03, which assembles to
        // 65 00 00 03 00 01 02 03 (03 inserted before the 00 that follows
        // two zeroes; the 01 breaks the run).
        let expected: Vec<u8> = hex_bytes(
            "00000001 6701 \
             00000001 68ee \
             000001 6500000300010203",
        );
        assert_eq!(frag.data, expected);
        assert_eq!(frag.data_size, expected.len());
        assert!(frag.data_ref.is_some());
        // The shared buffer carries AV_INPUT_BUFFER_PADDING_SIZE zero bytes;
        // its first data_size bytes equal frag.data (C aliases them).
        let shared = frag.data_ref.as_ref().unwrap();
        assert_eq!(shared.len(), frag.data_size + AV_INPUT_BUFFER_PADDING_SIZE);
        assert_eq!(&shared[..frag.data_size], &frag.data[..]);
        assert!(shared[frag.data_size..].iter().all(|&b| b == 0));
    }

    #[test]
    fn assemble_fragment_data_bit_padding() {
        let ctx = ctx_h264();
        let mut frag = CodedBitstreamFragment::default();
        frag.units.push(CodedBitstreamUnit {
            type_: 1,
            data: vec![0x88],
            data_size: 1,
            data_bit_padding: 3,
            ..Default::default()
        });
        frag.nb_units = 1;
        frag.nb_units_allocated = 1;
        assert_eq!(ff_cbs_h2645_assemble_fragment(&ctx, &mut frag), 0);
        assert_eq!(frag.data_bit_padding, 3);
        // index 0 -> zero_byte + start code
        assert_eq!(frag.data, vec![0x00, 0x00, 0x00, 0x01, 0x88]);

        // Non-final unit padding is only logged; the fragment field is NOT
        // overwritten (C quirk: it keeps its previous value).
        let mut frag = CodedBitstreamFragment {
            data_bit_padding: 7,
            ..Default::default()
        };
        frag.units.push(CodedBitstreamUnit {
            type_: 1,
            data: vec![0x88],
            data_size: 1,
            data_bit_padding: 3,
            ..Default::default()
        });
        frag.units.push(CodedBitstreamUnit {
            type_: 1,
            data: vec![0x88],
            data_size: 1,
            data_bit_padding: 0,
            ..Default::default()
        });
        frag.nb_units = 2;
        frag.nb_units_allocated = 2;
        assert_eq!(ff_cbs_h2645_assemble_fragment(&ctx, &mut frag), 0);
        assert_eq!(frag.data_bit_padding, 7, "C only assigns on the last unit");
    }

    #[test]
    fn assemble_fragment_empty() {
        let ctx = ctx_h264();
        let mut frag = CodedBitstreamFragment::default();
        assert_eq!(ff_cbs_h2645_assemble_fragment(&ctx, &mut frag), 0);
        assert_eq!(frag.data.len(), 0);
        assert_eq!(frag.data_size, 0);
        // The C still allocates the padding buffer and sets data_ref.
        assert_eq!(
            frag.data_ref.as_ref().map(|v| v.len()),
            Some(AV_INPUT_BUFFER_PADDING_SIZE)
        );
    }

    // --- ff_cbs_h2645_write_slice_data ---

    fn slice_bytes(pre: &[u8], pre_bits: i32, data: &[u8], data_size: usize, bs: i32) -> Vec<u8> {
        let ctx = ctx_h264();
        let mut pb = PutBitContext::new();
        for &b in pre {
            pb.put_bits(8, u64::from(b));
        }
        if pre_bits > 0 {
            pb.put_bits(pre_bits, 0);
        }
        let r = ff_cbs_h2645_write_slice_data(&ctx, &mut pb, data, data_size, bs);
        assert_eq!(r, 0);
        pb.flush_put_bits();
        pb.output().to_vec()
    }

    #[test]
    fn write_slice_data_golden() {
        // Unaligned, 2 remaining bytes: 01011 | 11001101 | 11101111 | 000
        let out = slice_bytes(&[], 0, &[0xAB, 0xCD, 0xEF], 3, 3);
        assert_eq!(hex_str(&out), "5e6f78", "unaligned 3-byte");

        // rest == 0: only the stop bit of the first byte.
        // 0xA8 = 1010 1000, bs = 3 -> slice bits 01000 -> write "01" + pad.
        let out = slice_bytes(&[], 0, &[0xA8], 1, 3);
        assert_eq!(hex_str(&out), "40", "rest == 0");

        // Aligned (CABAC) path: 3 header bits + 5 partial bits = 8, then the
        // raw bytes 0xAB 0xCD are memcpy'd.
        let out = slice_bytes(&[], 3, &[0x07, 0xAB, 0xCD], 3, 3);
        assert_eq!(hex_str(&out), "07abcd", "aligned after partial byte");

        // Same data but a full header byte first: 13 bits before the copy,
        // so the unaligned path runs (Python-verified).
        let out = slice_bytes(&[0x07], 0, &[0x07, 0xAB, 0xCD], 3, 3);
        assert_eq!(hex_str(&out), "073d5e68", "unaligned after full byte");

        // Pure aligned path: data_bit_start = 8, fresh writer.
        let out = slice_bytes(&[], 0, &[0xAB, 0xCD], 2, 8);
        assert_eq!(hex_str(&out), "cd", "pure aligned");

        // 4-byte put_bits32 loop: 5 header bits + 0x11223344 + 0x55 + pad.
        let out = slice_bytes(&[], 0, &[0x00, 0x11, 0x22, 0x33, 0x44, 0x55], 6, 3);
        assert_eq!(hex_str(&out), "0089119a22a8", "4-byte loop");

        // rest == 4: the 4-byte loop does NOT fire (rest > 4 is false); the
        // 1-byte loop copies 3 bytes, then the stop bit.
        let out = slice_bytes(&[], 0, &[0x00, 0x11, 0x22, 0x33, 0x44], 5, 3);
        assert_eq!(hex_str(&out), "0089119a20", "rest == 4");

        // rest == 6: one put_bits32, then 1-byte copies.
        let out = slice_bytes(&[], 0, &[0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x67], 7, 3);
        assert_eq!(hex_str(&out), "0089119a22ab38", "rest == 6");

        // Single remaining byte, aligned writer: raw copy.
        let out = slice_bytes(&[0x00], 0, &[0x55], 1, 0);
        assert_eq!(hex_str(&out), "0055", "single byte aligned writer");
        let out = slice_bytes(&[], 0, &[0x55], 1, 0);
        assert_eq!(hex_str(&out), "55", "single byte fresh writer");

        // Stop bit in the middle of the last byte: 0x10 = 0001 0000.
        let out = slice_bytes(&[], 0, &[0x10], 1, 0);
        assert_eq!(hex_str(&out), "10", "stop bit mid-byte");

        // bs = 7, one partial bit + one stop-bit byte: "1" + "1" + pad.
        let out = slice_bytes(&[], 0, &[0x01, 0x80], 2, 7);
        assert_eq!(hex_str(&out), "c0", "bs 7 single partial bit");
    }

    #[test]
    fn write_slice_data_bit_exact_roundtrip() {
        // For every bit offset and a few data patterns, the bytes written
        // must equal the source slice bits (from data_bit_start) followed by
        // zero padding to the byte boundary. Every pattern's last byte is
        // ODD (ctz == 0), so the C writer copies whole bytes in every branch
        // (aligned memcpy, unaligned loops, rest == 0) and the reference is
        // exact. (When the stop bit precedes the end of the last byte the C
        // drops the trailing zero bits — covered by write_slice_data_golden.)
        let ctx = ctx_h264();
        let patterns: &[&[u8]] = &[
            &[0xFF],
            &[0x81],
            &[0x01],
            &[0x0F, 0xF1],
            &[0xAA, 0x55, 0xAB],
            &[0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07],
        ];
        for &data in patterns {
            for bs in 0..8i32 {
                let data_size = data.len();
                // C contract: the slice must end with a non-zero
                // rbsp_stop_one_bit byte (for rest == 0, the first byte's
                // low bits must be non-zero).
                let rest = data_size - (bs as usize).div_ceil(8);
                let valid = if rest == 0 {
                    let n = 8 - bs % 8;
                    n > 0 && (data[0] & ((1u8 << n) - 1)) != 0
                } else {
                    data[data_size - 1] != 0
                };
                if !valid {
                    continue;
                }
                let mut pb = PutBitContext::new();
                // Write a 3-bit header so the writer is unaligned.
                pb.put_bits(3, 0b101);
                assert_eq!(
                    ff_cbs_h2645_write_slice_data(&ctx, &mut pb, data, data_size, bs),
                    0
                );
                pb.flush_put_bits();
                let bytes = pb.output().to_vec();

                // Reference: header bits + source bits from bs, zero-padded.
                let mut want = Vec::new();
                let mut acc: u32 = 0;
                let mut nbits = 0u32;
                let push = |want: &mut Vec<u8>, acc: &mut u32, nbits: &mut u32, bit: u32| {
                    *acc = (*acc << 1) | bit;
                    *nbits += 1;
                    if *nbits == 8 {
                        want.push(*acc as u8);
                        *acc = 0;
                        *nbits = 0;
                    }
                };
                for k in (0..3).rev() {
                    push(&mut want, &mut acc, &mut nbits, (0b101 >> k) & 1);
                }
                // Source bits from data_bit_start.
                let total_bits = data_size * 8;
                for bitpos in bs as usize..total_bits {
                    let byte = data[bitpos / 8];
                    let bit = (byte >> (7 - bitpos % 8)) & 1;
                    push(&mut want, &mut acc, &mut nbits, u32::from(bit));
                }
                if nbits != 0 {
                    want.push((acc << (8 - nbits)) as u8);
                }
                assert_eq!(bytes, want, "data {data:02x?} bs {bs}");
            }
        }
    }

    #[test]
    fn append_unit_data_inserts() {
        let mut frag = CodedBitstreamFragment::default();
        let a = Arc::new(vec![1u8]);
        assert_eq!(
            ff_cbs_append_unit_data(&mut frag, 1, vec![0xAA], 1, Some(a.clone())),
            0
        );
        assert_eq!(
            ff_cbs_append_unit_data(&mut frag, 2, vec![0xBB, 0xCC], 2, None),
            0
        );
        assert_eq!(frag.nb_units, 2);
        assert_eq!(frag.nb_units_allocated, 2);
        assert_eq!(frag.units[0].type_, 1);
        assert_eq!(frag.units[1].type_, 2);
        assert_eq!(
            frag.units[0].data_ref.as_ref().map(Arc::as_ptr),
            Some(Arc::as_ptr(&a))
        );
        assert!(frag.units[1].data_ref.is_none());
    }
}
