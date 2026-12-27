//! AV1 parser - literal port of `libavcodec/av1_parser.c` (`FFmpeg` release/9.1).
//!
//! The parser never splits or buffers: `*out_data = data; *out_size = size;`
//! and it returns `size` in every path. It walks the packet's OBUs through
//! the `CodedBitstream` (`CBS`) AV1 reader (`cbs_av1.c` /
//! `cbs_av1_syntax_template.c`) and fills the parser context
//! (`key_frame`, `pict_type`, `picture_structure`, `width`, `height`,
//! `format`) plus the codec context (`profile`, `level`, `colorspace`,
//! `color_primaries`, `color_trc`, `color_range`, `sample_aspect_ratio`,
//! `framerate`).
//!
//! # Reused infrastructure
//!
//! * [`crate::av1::CbsAv1Context`] is the `CodedBitstreamAV1Context`
//!   private data; [`crate::av1::CbsAv1Context::read_sequence_header`] and
//!   [`crate::av1::CbsAv1Context::read_uncompressed_header`] are the
//!   `sequence_header_obu` / `uncompressed_header` syntax readers.
//! * [`crate::av1::SequenceHeader`] / [`crate::av1::FrameHeader`] are the
//!   `AV1RawSequenceHeader` / `AV1RawFrameHeader` payload structs.
//! * OBU splitting (`cbs_av1_split_fragment`), the OBU header syntax
//!   (`cbs_av1_read_obu_header`), the `frame_header_obu` wrapper
//!   (redundant-header validation, frame-header byte storage),
//!   `tile_group_obu`, `temporal_delimiter_obu`, `trailing_bits`,
//!   `byte_alignment` and `ff_av1_framerate` are ported here literally.
//!
//! # Traps
//!
//! * Every call resets `key_frame = -1`, `pict_type = NONE`,
//!   `picture_structure = UNKNOWN`; `width`/`height`/`format` are NOT
//!   reset and keep their previous values when no shown frame is found.
//! * On `ff_cbs_read` failure or a missing sequence header the function
//!   returns `size` after the reset (the per-frame fields stay at the
//!   reset values, the format/profile block is skipped).
//! * The format/profile/level/color/framerate block runs whenever a
//!   sequence header is known - even for a packet with no frame OBU (e.g.
//!   a sequence-header-only packet, or the EOF flush call with `size == 0`).
//! * Extradata is parsed once (`parsed_extradata`), on the first `parse`
//!   call, with `header = 1`: an `AV1CodecConfigurationRecord` v1
//!   (first byte `0x80 | 1`) skips its 4-byte header before the OBUs.
//! * `av_reduce` for the SAR is recomputed for *every* shown frame unit;
//!   the last one wins.
//! * `operating_point` keeps its `-1` `AVOption` default, so
//!   `operating_point_idc` stays 0 and the `CBS` layer filter never drops
//!   any OBU.
//! * A frame header OBU without a preceding sequence header dereferences
//!   NULL in C (crash); this port returns `AVERROR_INVALIDDATA` instead.
//! * Redundant frame headers are validated bit-for-bit against the stored
//!   frame header bytes (the `frame_header_copy` read loop).
//!
//! # Documented limits
//!
//! * `av_log` is not modelled (no logging backend in this crate).
//! * `av_assert0`/`av_assert2` become `debug_assert!` or errors (C aborts).
//! * The OBU header is parsed twice (split + `read_unit`), exactly like C
//! * `cbs_av1_split_fragment` re-parses in `cbs_av1_read_unit`; the
//!   results are identical.
//! * The frame-header bytes are copied out of the unit buffer (C keeps a
//!   refcounted reference into the fragment).
//! * The `av1.rs` bit readers do not bounds-check every single-flag read
//!   (pre-existing); on truncated inputs they may consume zero bits where
//!   C's checked CBS readers error. The trailing-bits check still rejects
//!   most overreads.
//! * `AV1_OBU_TILE_LIST` / `AV1_OBU_METADATA` / `AV1_OBU_PADDING` are not
//!   in `decompose_unit_types`, so their content is never read (they are
//!   inert units in the fragment).
//! * The parser does not extract extradata (that is the
//!   `extract_extradata` BSF's job in libavformat).

// Casts mirror the C implicit conversions of the original code.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap
)]

use rustmpeg_bitstream::GetBitContext;
use rustmpeg_codec_core::avcodec::AVCodecContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_AV1;
use rustmpeg_codec_core::parser::{
    av_parser_init, AVCodecParser, AVCodecParserContext, ParserImpl, ParserRegistry,
};
use rustmpeg_util::averror;
use rustmpeg_util::csp::{AVCOL_PRI_BT709, AVCOL_SPC_RGB, AVCOL_TRC_IEC61966_2_1};
use rustmpeg_util::frame::picture_type;
use rustmpeg_util::pixfmt::{
    AV_PIX_FMT_GBRP, AV_PIX_FMT_GBRP10, AV_PIX_FMT_GRAY8, AV_PIX_FMT_NONE, AV_PIX_FMT_YUV420P,
    AV_PIX_FMT_YUV422P, AV_PIX_FMT_YUV444P,
};
use rustmpeg_util::rational::{av_reduce, AVRational};
use rustmpeg_util::{AVERROR_INVALIDDATA, AVPacket};

use crate::av1::{
    CbsAv1Context, FrameHeader, SequenceHeader, AV1_FRAME_INTRA_ONLY, AV1_FRAME_INTER,
    AV1_FRAME_KEY, AV1_FRAME_SWITCH, AV1_OBU_FRAME, AV1_OBU_FRAME_HEADER, AV1_OBU_PADDING,
    AV1_OBU_REDUNDANT_FRAME_HEADER, AV1_OBU_SEQUENCE_HEADER, AV1_OBU_TEMPORAL_DELIMITER,
    AV1_OBU_TILE_GROUP, AV1_OBU_TILE_LIST,
};

/// `AV_PICTURE_STRUCTURE_UNKNOWN` (`libavcodec/avcodec.h`).
pub const AV_PICTURE_STRUCTURE_UNKNOWN: i32 = 0;
/// `AV_PICTURE_STRUCTURE_TOP` (`libavcodec/avcodec.h`).
pub const AV_PICTURE_STRUCTURE_TOP: i32 = 1;
/// `AV_PICTURE_STRUCTURE_BOTTOM` (`libavcodec/avcodec.h`).
pub const AV_PICTURE_STRUCTURE_BOTTOM: i32 = 2;
/// `AV_PICTURE_STRUCTURE_FRAME` (`libavcodec/avcodec.h`).
pub const AV_PICTURE_STRUCTURE_FRAME: i32 = 3;

/// `AVCOL_RANGE_MPEG` (`libavutil/avutil.h`).
pub const AVCOL_RANGE_MPEG: i32 = 1;
/// `AVCOL_RANGE_JPEG` (`libavutil/avutil.h`).
pub const AVCOL_RANGE_JPEG: i32 = 2;

// Native-endian pixel-format aliases used by av1_parser.c. On little-endian
// hosts (the only supported ones here) FFmpeg's pixfmt.h `#define`s these to
// the `*LE` variants; the numeric values are from libavutil/pixfmt.h (see
// rustmpeg-util's pixdesc_data.rs table). rustmpeg-util exports the 8-bit
// and GBRP/GBRP10 names; the rest are defined here.
/// `AV_PIX_FMT_YUV444P10` (= `AV_PIX_FMT_YUV444P10LE`, 68).
pub const AV_PIX_FMT_YUV444P10: i32 = 68;
/// `AV_PIX_FMT_YUV422P10` (= `AV_PIX_FMT_YUV422P10LE`, 64).
pub const AV_PIX_FMT_YUV422P10: i32 = 64;
/// `AV_PIX_FMT_YUV420P10` (= `AV_PIX_FMT_YUV420P10LE`, 62).
pub const AV_PIX_FMT_YUV420P10: i32 = 62;
/// `AV_PIX_FMT_YUV444P12` (= `AV_PIX_FMT_YUV444P12LE`, 131).
pub const AV_PIX_FMT_YUV444P12: i32 = 131;
/// `AV_PIX_FMT_YUV422P12` (= `AV_PIX_FMT_YUV422P12LE`, 127).
pub const AV_PIX_FMT_YUV422P12: i32 = 127;
/// `AV_PIX_FMT_YUV420P12` (= `AV_PIX_FMT_YUV420P12LE`, 123).
pub const AV_PIX_FMT_YUV420P12: i32 = 123;
/// `AV_PIX_FMT_GRAY10` (= `AV_PIX_FMT_GRAY10LE`, 168).
pub const AV_PIX_FMT_GRAY10: i32 = 168;
/// `AV_PIX_FMT_GRAY12` (= `AV_PIX_FMT_GRAY12LE`, 166).
pub const AV_PIX_FMT_GRAY12: i32 = 166;
/// `AV_PIX_FMT_GBRP12` (= `AV_PIX_FMT_GBRP12LE`, 135).
pub const AV_PIX_FMT_GBRP12: i32 = 135;

/// `AVERROR(EAGAIN)` (errno 11): `cbs_av1_read_unit`'s drop-obu signal.
const AVERROR_EAGAIN: i32 = averror(11);
/// `AVERROR(ENOSYS)` (errno 38): unimplemented unit type.
const AVERROR_ENOSYS: i32 = averror(38);

/// `MAX_FRAGMENT_OBUS` (`cbs_av1.c`).
const MAX_FRAGMENT_OBUS: usize = 1 << 16;

/// `decompose_unit_types[]` (`av1_parser.c`): the only unit types whose
/// content is read (`cbs_read_fragment_content` skips everything else).
const DECOMPOSE_UNIT_TYPES: [u8; 6] = [
    AV1_OBU_TEMPORAL_DELIMITER,
    AV1_OBU_SEQUENCE_HEADER,
    AV1_OBU_FRAME_HEADER,
    AV1_OBU_TILE_GROUP,
    AV1_OBU_FRAME,
    AV1_OBU_REDUNDANT_FRAME_HEADER,
];

/// `pix_fmts_8bit[2][2]` (`av1_parser.c`), indexed `[subsampling_x][subsampling_y]`.
const PIX_FMTS_8BIT: [[i32; 2]; 2] = [
    [AV_PIX_FMT_YUV444P, AV_PIX_FMT_NONE],
    [AV_PIX_FMT_YUV422P, AV_PIX_FMT_YUV420P],
];
/// `pix_fmts_10bit[2][2]`.
const PIX_FMTS_10BIT: [[i32; 2]; 2] = [
    [AV_PIX_FMT_YUV444P10, AV_PIX_FMT_NONE],
    [AV_PIX_FMT_YUV422P10, AV_PIX_FMT_YUV420P10],
];
/// `pix_fmts_12bit[2][2]`.
const PIX_FMTS_12BIT: [[i32; 2]; 2] = [
    [AV_PIX_FMT_YUV444P12, AV_PIX_FMT_NONE],
    [AV_PIX_FMT_YUV422P12, AV_PIX_FMT_YUV420P12],
];
/// `pix_fmts_rgb[3]`, indexed `[high_bitdepth + twelve_bit]`.
const PIX_FMTS_RGB: [i32; 3] = [AV_PIX_FMT_GBRP, AV_PIX_FMT_GBRP10, AV_PIX_FMT_GBRP12];

// ============================================================================
// CBS fragment model (cbs.h / cbs_av1.h)
// ============================================================================

/// `AV1RawOBUHeader` (`cbs_av1.h`).
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
struct ObuHeader {
    obu_forbidden_bit: u8,
    obu_type: u8,
    obu_extension_flag: u8,
    obu_has_size_field: u8,
    obu_reserved_1bit: u8,
    temporal_id: u8,
    spatial_id: u8,
    extension_header_reserved_3bits: u8,
}

/// `CodedBitstreamUnit` (`cbs.h`): one OBU of a temporal unit.
///
/// `data` is the full OBU (header + size field + payload), a slice of the
/// input buffer (C points into the refcounted fragment copy).
struct CbsUnit<'a> {
    /// `unit->type` (from `cbs_av1_split_fragment`).
    obu_type: u8,
    /// `unit->data` / `unit->data_size`.
    data: &'a [u8],
    /// Parsed `AV1RawOBUHeader` (`read_unit` re-parses it from `data`).
    header: Option<ObuHeader>,
    /// Parsed `AV1RawFrameHeader` payload (only for `AV1_OBU_FRAME` /
    /// `AV1_OBU_FRAME_HEADER` units; C keeps it in `unit->content`).
    frame: Option<FrameHeader>,
}

/// `AV1ParseContext` (`av1_parser.c`): the parser private state.
///
/// This is the state held by [`Av1Parser`] (the `ParserImpl` private data).
pub struct Av1Parser {
    /// `CodedBitstreamContext *cbc`: the AV1 CBS private data
    /// (`CodedBitstreamAV1Context`). The generic wrapper (`log_ctx`,
    /// `decompose_unit_types`, trace) is not needed: the parser always uses
    /// the AV1 type with the fixed [`DECOMPOSE_UNIT_TYPES`] list.
    cbc: CbsAv1Context,
    /// `av1->sequence_header`: the most recently parsed sequence header.
    /// C keeps a refcounted pointer into the fragment; Rust owns a clone.
    sequence_header: Option<SequenceHeader>,
    /// `s->parsed_extradata`.
    parsed_extradata: bool,
}

impl Av1Parser {
    /// `av1_parser_init` (`ff_cbs_init(AV_CODEC_ID_AV1)` + defaults).
    #[must_use]
    pub fn new() -> Self {
        Self {
            cbc: CbsAv1Context::default(),
            sequence_header: None,
            parsed_extradata: false,
        }
    }

    /// `ff_av1_framerate` (`libavcodec/av1_parse.c`).
    ///
    /// `ticks_per_frame = 1 + num_ticks_per_picture_minus_1`,
    /// `units_per_tick = num_units_in_display_tick`,
    /// `time_scale = time_scale`. Returns `{0, 1}` when any input is zero,
    /// when the product would overflow, or when the reduction is not exact.
    #[must_use]
    pub fn framerate(ticks_per_frame: i64, units_per_tick: i64, time_scale: i64) -> AVRational {
        ff_av1_framerate(ticks_per_frame, units_per_tick, time_scale)
    }

    /// The CBS private data (mostly for tests).
    #[must_use]
    pub fn cbs(&self) -> &CbsAv1Context {
        &self.cbc
    }

    /// The current sequence header (mostly for tests).
    #[must_use]
    pub fn sequence_header(&self) -> Option<&SequenceHeader> {
        self.sequence_header.as_ref()
    }

    /// `av1_parser_parse` (`av1_parser.c`). Returns the C return value
    /// (`size` in every path); the caller builds the output packet from
    /// the whole input buffer (C sets `*out_data = data; *out_size = size`).
    fn av1_parser_parse(
        &mut self,
        ctx: &mut AVCodecParserContext,
        avctx: &mut AVCodecContext,
        data: &[u8],
    ) -> i32 {
        let size = data.len() as i32;

        // *out_data = data; *out_size = size;  (handled by the caller)

        ctx.key_frame = -1;
        ctx.pict_type = picture_type::NONE;
        ctx.picture_structure = AV_PICTURE_STRUCTURE_UNKNOWN;

        // s->cbc->log_ctx = avctx;  (logging not modelled)

        if avctx.extradata_size > 0 && !self.parsed_extradata {
            self.parsed_extradata = true;

            // ff_cbs_read_extradata_from_codec(s->cbc, td, avctx)
            if self.read_extradata(avctx.extradata()).is_err() {
                // av_log(avctx, AV_LOG_WARNING, "Failed to parse extradata.\n");
            }

            // ff_cbs_fragment_reset(td): the fragment is local to the read.
        }

        // ret = ff_cbs_read(s->cbc, td, NULL, data, size);
        let Ok(mut units) = split_fragment(data, false) else {
            // av_log(avctx, AV_LOG_ERROR, "Failed to parse temporal unit.\n");
            return parse_end(size);
        };
        if self.read_fragment_content(&mut units).is_err() {
            // av_log(avctx, AV_LOG_ERROR, "Failed to parse temporal unit.\n");
            return parse_end(size);
        }

        if self.sequence_header.is_none() {
            // av_log(avctx, AV_LOG_ERROR, "No sequence header available\n");
            return parse_end(size);
        }

        parse_units(ctx, avctx, &units);
        self.set_format_fields(ctx, avctx);

        parse_end(size)
    }

    /// `ff_cbs_read_extradata_from_codec` (`cbs.c`): `cbs_read_data(..., header = 1)`.
    fn read_extradata(&mut self, data: &[u8]) -> Result<(), i32> {
        let mut units = split_fragment(data, true)?;
        self.read_fragment_content(&mut units)?;
        Ok(())
    }

    /// `cbs_read_fragment_content` (`cbs.c`): read each unit whose type is
    /// in `decompose_unit_types`. `AVERROR(ENOSYS)` is logged and skipped,
    /// `AVERROR(EAGAIN)` drops the unit content, anything else fails.
    fn read_fragment_content(&mut self, units: &mut [CbsUnit<'_>]) -> Result<(), i32> {
        for unit in units.iter_mut() {
            if !DECOMPOSE_UNIT_TYPES.contains(&unit.obu_type) {
                continue;
            }

            // unit->content is NULL before read_unit (fresh fragment).
            match self.read_unit(unit) {
                Ok(()) => {}
                Err(e) if e == AVERROR_ENOSYS => {
                    // av_log(AV_LOG_VERBOSE, "Decomposition unimplemented ...")
                }
                Err(e) if e == AVERROR_EAGAIN => {
                    // av_log(AV_LOG_VERBOSE, "Skipping decomposition ...");
                    // av_refstruct_unref(&unit->content_ref); unit->content = NULL;
                }
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }

    /// `cbs_av1_read_unit` (`cbs_av1.c`).
    fn read_unit(&mut self, unit: &mut CbsUnit<'_>) -> Result<(), i32> {
        let mut gb = GetBitContext::init_get_bits(unit.data);

        // err = cbs_av1_read_obu_header(ctx, &gbc, &obu->header);
        let (header, obu_size, start_pos) = read_obu_header_and_size(&mut gb, unit.data.len())?;
        // av_assert0(obu->header.obu_type == unit->type)
        debug_assert_eq!(header.obu_type, unit.obu_type);
        unit.header = Some(header);

        // The obu_header syntax stores the layer ids in the CBS context.
        self.cbc.temporal_id = header.temporal_id;
        self.cbc.spatial_id = header.spatial_id;

        // Layer filtering. operating_point_idc stays 0 for the parser
        // (operating_point keeps its -1 default), so this never drops.
        if header.obu_extension_flag != 0
            && header.obu_type != AV1_OBU_SEQUENCE_HEADER
            && header.obu_type != AV1_OBU_TEMPORAL_DELIMITER
            && self.cbc.operating_point_idc != 0
        {
            let in_temporal_layer =
                (u32::from(self.cbc.operating_point_idc) >> u32::from(self.cbc.temporal_id)) & 1;
            let in_spatial_layer = (u32::from(self.cbc.operating_point_idc)
                >> (u32::from(self.cbc.spatial_id) + 8))
                & 1;
            if in_temporal_layer == 0 || in_spatial_layer == 0 {
                return Err(AVERROR_EAGAIN); // drop_obu()
            }
        }

        match header.obu_type {
            AV1_OBU_SEQUENCE_HEADER => {
                let mut seq = SequenceHeader::default();
                self.cbc.read_sequence_header(&mut gb, &mut seq)?;

                // priv->operating_point >= 0 block: skipped. The parser never
                // sets operating_point (AVOption default -1), so
                // operating_point_idc is never updated from the sequence header.
                self.sequence_header = Some(seq);
            }
            AV1_OBU_TEMPORAL_DELIMITER => {
                // cbs_av1_read_temporal_delimiter_obu: seen_frame_header = 0.
                self.cbc.seen_frame_header = false;
            }
            AV1_OBU_FRAME_HEADER | AV1_OBU_REDUNDANT_FRAME_HEADER => {
                // C dereferences priv->sequence_header unconditionally; guard
                // the NULL case (C would crash) with INVALIDDATA.
                let seq = self
                    .sequence_header
                    .clone()
                    .ok_or(AVERROR_INVALIDDATA)?;
                let mut fh = FrameHeader::default();
                self.read_frame_header_obu(
                    &mut gb,
                    &seq,
                    &mut fh,
                    header.obu_type == AV1_OBU_REDUNDANT_FRAME_HEADER,
                )?;
                if header.obu_type == AV1_OBU_FRAME_HEADER {
                    unit.frame = Some(fh);
                }
            }
            AV1_OBU_FRAME => {
                let seq = self
                    .sequence_header
                    .clone()
                    .ok_or(AVERROR_INVALIDDATA)?;
                let mut fh = FrameHeader::default();
                // cbs_av1_read_frame_obu: frame_header_obu + byte_alignment,
                // then falls through to the TILE_GROUP case.
                self.read_frame_header_obu(&mut gb, &seq, &mut fh, false)?;
                byte_alignment(&mut gb)?;
                self.read_tile_group_data(&mut gb, unit.data.len())?;
                unit.frame = Some(fh);
            }
            AV1_OBU_TILE_GROUP => {
                self.read_tile_group_data(&mut gb, unit.data.len())?;
            }
            _ => return Err(AVERROR_ENOSYS),
        }

        // end_pos = get_bits_count(&gbc);
        let end_pos = gb.get_bits_count();
        // av_assert0(end_pos <= unit->data_size * 8)
        if end_pos > unit.data.len() as i32 * 8 {
            return Err(AVERROR_INVALIDDATA);
        }

        if obu_size > 0
            && header.obu_type != AV1_OBU_TILE_GROUP
            && header.obu_type != AV1_OBU_TILE_LIST
            && header.obu_type != AV1_OBU_FRAME
        {
            let nb_bits = obu_size as i64 * 8 + i64::from(start_pos) - i64::from(end_pos);
            if nb_bits <= 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            read_trailing_bits(&mut gb, nb_bits as i32)?;
        }

        Ok(())
    }

    /// `frame_header_obu` (`cbs_av1_syntax_template.c`): the wrapper around
    /// `uncompressed_header` handling `seen_frame_header`, redundant headers
    /// and the frame-header byte storage.
    fn read_frame_header_obu(
        &mut self,
        gb: &mut GetBitContext,
        seq: &SequenceHeader,
        fh: &mut FrameHeader,
        redundant: bool,
    ) -> Result<(), i32> {
        if self.cbc.seen_frame_header {
            if !redundant {
                // av_log(AV_LOG_ERROR, "Invalid repeated frame header OBU.\n");
                return Err(AVERROR_INVALIDDATA);
            }

            // Redundant Frame Header: validate bit-for-bit against the
            // stored frame header (the frame_header_copy read loop).
            // av_assert0(priv->frame_header_ref && priv->frame_header)
            let size_bits = self.cbc.frame_header_size;
            let stored = self.cbc.frame_header.clone();
            let mut fh_gb = GetBitContext::init_get_bits(&stored);
            let mut i = 0usize;
            while i < size_bits {
                let b = (size_bits - i).min(8) as i32;
                let val = fh_gb.get_bits(b);
                // xf(b, frame_header_copy[i], val, val, val, 1, i / 8):
                // read b bits, range-checked to equal the stored value.
                let value = read_unsigned(gb, b)?;
                if value != val {
                    return Err(AVERROR_INVALIDDATA);
                }
                i += 8;
            }
        } else {
            // Redundant headers used as frame headers parse normally (READ).
            let start_pos = gb.get_bits_count();

            self.cbc.read_uncompressed_header(gb, seq, fh)?;

            self.cbc.tile_num = 0;

            if fh.show_existing_frame != 0 {
                self.cbc.seen_frame_header = false;
            } else {
                self.cbc.seen_frame_header = true;

                let fh_bits = gb.get_bits_count() - start_pos;
                let fh_start = (start_pos / 8) as usize;
                let fh_bytes = ((fh_bits + 7) / 8) as usize;
                self.cbc.frame_header_size = fh_bits as usize;

                // C refs the unit buffer (rw_buffer_ref); Rust copies the
                // header bytes out of it.
                let buf = gb.buffer();
                let end = (fh_start + fh_bytes).min(buf.len());
                self.cbc.frame_header = buf[fh_start..end].to_vec();
            }
        }

        Ok(())
    }

    /// The `AV1_OBU_TILE_GROUP` case body of `cbs_av1_read_unit` (also the
    /// fall-through target of `AV1_OBU_FRAME`): `cbs_av1_ref_tile_data` +
    /// `cbs_av1_read_tile_group_obu` + `cbs_av1_ref_tile_data`.
    fn read_tile_group_data(&mut self, gb: &mut GetBitContext, data_len: usize) -> Result<(), i32> {
        if !self.cbc.seen_frame_header {
            return Err(AVERROR_INVALIDDATA);
        }

        // cbs_av1_ref_tile_data (first call).
        let pos = gb.get_bits_count();
        if pos >= data_len as i32 * 8 {
            // av_log(AV_LOG_ERROR, "Bitstream ended before any data ...")
            return Err(AVERROR_INVALIDDATA);
        }
        // av_assert0(pos % 8 == 0)
        if pos % 8 != 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        // cbs_av1_read_tile_group_obu.
        let num_tiles = i32::from(self.cbc.tile_cols) * i32::from(self.cbc.tile_rows);
        let tile_start_and_end_present_flag = if num_tiles > 1 {
            gb.get_bits1()
        } else {
            0 // infer
        };
        let (tg_start, tg_end): (u32, u32);
        if num_tiles == 1 || tile_start_and_end_present_flag == 0 {
            tg_start = 0;
            tg_end = (num_tiles - 1) as u32;
        } else {
            let tile_bits = tile_log2(1, i32::from(self.cbc.tile_cols))
                + tile_log2(1, i32::from(self.cbc.tile_rows));
            tg_start = read_range(
                gb,
                tile_bits,
                u32::from(self.cbc.tile_num),
                (num_tiles - 1) as u32,
            )?;
            tg_end = read_range(gb, tile_bits, tg_start, (num_tiles - 1) as u32)?;
        }

        self.cbc.tile_num = (tg_end + 1) as u16;

        byte_alignment(gb)?;

        // Reset header for next frame.
        if tg_end == (num_tiles - 1) as u32 {
            self.cbc.seen_frame_header = false;
        }

        // C stores tg_start in AV1RawTileGroup (used by the writer); this
        // reader keeps no tile group payload, so the value is otherwise
        // unread.
        let _ = tg_start;

        // cbs_av1_ref_tile_data (second call).
        let pos = gb.get_bits_count();
        if pos >= data_len as i32 * 8 {
            return Err(AVERROR_INVALIDDATA);
        }
        if pos % 8 != 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        Ok(())
    }

    /// The format/profile/level/color/framerate block after the unit loop.
    fn set_format_fields(&self, ctx: &mut AVCodecParserContext, avctx: &mut AVCodecContext) {
        let seq = self
            .sequence_header
            .as_ref()
            .expect("sequence header checked by caller");
        let color = &seq.color_config;

        // switch (av1->bit_depth)
        ctx.format = match self.cbc.bit_depth {
            8 => {
                if color.mono_chrome != 0 {
                    AV_PIX_FMT_GRAY8
                } else {
                    PIX_FMTS_8BIT[color.subsampling_x as usize][color.subsampling_y as usize]
                }
            }
            10 => {
                if color.mono_chrome != 0 {
                    AV_PIX_FMT_GRAY10
                } else {
                    PIX_FMTS_10BIT[color.subsampling_x as usize][color.subsampling_y as usize]
                }
            }
            12 => {
                if color.mono_chrome != 0 {
                    AV_PIX_FMT_GRAY12
                } else {
                    PIX_FMTS_12BIT[color.subsampling_x as usize][color.subsampling_y as usize]
                }
            }
            _ => ctx.format,
        };
        // av_assert2(ctx->format != AV_PIX_FMT_NONE)
        debug_assert_ne!(ctx.format, AV_PIX_FMT_NONE);

        if color.subsampling_x == 0
            && color.subsampling_y == 0
            && i32::from(color.matrix_coefficients) == AVCOL_SPC_RGB
            && i32::from(color.color_primaries) == AVCOL_PRI_BT709
            && i32::from(color.transfer_characteristics) == AVCOL_TRC_IEC61966_2_1
        {
            ctx.format = PIX_FMTS_RGB[color.high_bitdepth as usize + color.twelve_bit as usize];
        }

        avctx.set_option_int("profile", i64::from(seq.seq_profile));
        avctx.set_option_int("level", i64::from(seq.seq_level_idx[0]));

        avctx.set_option_int("colorspace", i64::from(color.matrix_coefficients));
        avctx.set_option_int("color_primaries", i64::from(color.color_primaries));
        avctx.set_option_int("color_trc", i64::from(color.transfer_characteristics));
        avctx.set_option_int(
            "color_range",
            i64::from(if color.color_range != 0 {
                AVCOL_RANGE_JPEG
            } else {
                AVCOL_RANGE_MPEG
            }),
        );

        if seq.timing_info_present_flag != 0 {
            avctx.set_framerate(Av1Parser::framerate(
                1 + i64::from(seq.timing_info.num_ticks_per_picture_minus_1),
                i64::from(seq.timing_info.num_units_in_display_tick),
                i64::from(seq.timing_info.time_scale),
            ));
        }
    }
}

impl Default for Av1Parser {
    fn default() -> Self {
        Self::new()
    }
}

impl ParserImpl for Av1Parser {
    fn parse(
        &mut self,
        s: &mut AVCodecParserContext,
        avctx: &mut AVCodecContext,
        buf: &[u8],
    ) -> Result<(i32, Option<AVPacket>), i32> {
        let size = self.av1_parser_parse(s, avctx, buf);
        // C always sets *out_data = data; *out_size = size; the framework
        // drops zero-size packets.
        let pkt = if buf.is_empty() {
            None
        } else {
            Some(AVPacket::new(buf))
        };
        Ok((size, pkt))
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_AV1
    }
}

/// The `ff_av1_parser` descriptor (`libavcodec/av1_parser.c`):
/// `PARSER_CODEC_LIST(AV_CODEC_ID_AV1)`, name `av1`, init creating an
/// [`Av1Parser`].
#[must_use]
pub fn av1_parser_descriptor() -> AVCodecParser {
    fn create() -> Box<dyn ParserImpl + Send> {
        Box::new(Av1Parser::new())
    }
    AVCodecParser::new(&[AV_CODEC_ID_AV1], "av1", create)
}

/// A [`ParserRegistry`] containing only `ff_av1_parser`, in the place of
/// C's global `parser_list[]` for `av_parser_init(AV_CODEC_ID_AV1)`.
#[must_use]
pub fn av1_parser_registry() -> ParserRegistry {
    let mut registry = ParserRegistry::new();
    registry.register(av1_parser_descriptor());
    registry
}

/// `av_parser_init(AV_CODEC_ID_AV1)` against the AV1 parser registry.
#[must_use]
pub fn av1_parser_init() -> Option<AVCodecParserContext> {
    let registry = av1_parser_registry();
    av_parser_init(&registry, AV_CODEC_ID_AV1)
}

// ============================================================================
// OBU splitting (cbs_av1.c) and bit reader helpers (cbs.c / get_bits.h)
// ============================================================================

/// The `end:` label of `av1_parser_parse`: `ff_cbs_fragment_reset(td);
/// s->cbc->log_ctx = NULL;` (both no-ops in this model) and `return size`.
fn parse_end(size: i32) -> i32 {
    size
}

/// `cbs_av1_split_fragment` (`cbs_av1.c`), `header` = 0 (packet) or 1
/// (extradata, enabling the `AV1CodecConfigurationRecord` path).
fn split_fragment(data: &[u8], header: bool) -> Result<Vec<CbsUnit<'_>>, i32> {
    let mut data = data;

    if header && !data.is_empty() && data[0] & 0x80 != 0 {
        // first bit is nonzero, the extradata does not consist purely of
        // OBUs. Expect MP4/Matroska AV1CodecConfigurationRecord.
        let config_record_version = data[0] & 0x7f;

        if config_record_version != 1 {
            // av_log(AV_LOG_ERROR, "Unknown version %d of AV1CodecConfigurationRecord found!\n")
            return Err(AVERROR_INVALIDDATA);
        }

        if data.len() <= 4 {
            if data.len() < 4 {
                // av_log(AV_LOG_WARNING, "Undersized AV1CodecConfigurationRecord v%d found!\n")
                return Err(AVERROR_INVALIDDATA);
            }
            return Ok(Vec::new());
        }

        // In AV1CodecConfigurationRecord v1, actual OBUs start after four bytes.
        data = &data[4..];
    }

    let mut units = Vec::new();
    let mut pos = 0usize;
    while pos < data.len() {
        let remaining = &data[pos..];

        // init_get_bits(&gbc, data, 8 * size); cbs_av1_read_obu_header +
        // optional cbs_av1_read_leb128.
        let mut gb = GetBitContext::init_get_bits(remaining);
        let (header, obu_size, start_pos) = read_obu_header_and_size(&mut gb, remaining.len())?;
        // av_assert0(pos % 8 == 0 && pos / 8 <= size)
        debug_assert_eq!(start_pos % 8, 0);

        let obu_length = (start_pos / 8) as u64 + obu_size;
        if obu_length > remaining.len() as u64 {
            // av_log(AV_LOG_ERROR, "Invalid OBU length: %"PRIu64", but only %zu bytes remaining in fragment.\n")
            return Err(AVERROR_INVALIDDATA);
        }

        if units.len() >= MAX_FRAGMENT_OBUS {
            // av_log(AV_LOG_ERROR, "Too many OBUs in a fragment.\n")
            return Err(AVERROR_INVALIDDATA);
        }

        // CBS_FUNC(append_unit_data)(frag, obu_header.obu_type, data, obu_length, ...)
        units.push(CbsUnit {
            obu_type: header.obu_type,
            data: &remaining[..obu_length as usize],
            header: None,
            frame: None,
        });

        pos += obu_length as usize;
    }

    Ok(units)
}

/// `cbs_av1_read_obu_header` (`cbs_av1_syntax_template.c`) followed by the
/// optional `cbs_av1_read_leb128` size field. Parses from `gb` (which must
/// be positioned at the OBU start) and advances it, exactly like C's
/// `cbs_av1_read_obu_header(ctx, &gbc, ...)`. `buf_size` is the size of the
/// buffer `gb` was initialized over: the remaining fragment size in
/// `cbs_av1_split_fragment`, the unit size in `cbs_av1_read_unit`.
/// Returns `(header, obu_size, start_pos_bits)`.
#[allow(clippy::field_reassign_with_default)]
fn read_obu_header_and_size(
    gb: &mut GetBitContext,
    buf_size: usize,
) -> Result<(ObuHeader, u64, i32), i32> {
    let mut header = ObuHeader::default();

    header.obu_forbidden_bit = read_range(gb, 1, 0, 0)? as u8;
    header.obu_type = read_range(gb, 4, 0, u32::from(AV1_OBU_PADDING))? as u8;
    header.obu_extension_flag = read_unsigned(gb, 1)? as u8;
    header.obu_has_size_field = read_unsigned(gb, 1)? as u8;
    header.obu_reserved_1bit = read_range(gb, 1, 0, 0)? as u8;

    if header.obu_extension_flag != 0 {
        header.temporal_id = read_unsigned(gb, 3)? as u8;
        header.spatial_id = read_unsigned(gb, 2)? as u8;
        header.extension_header_reserved_3bits = read_range(gb, 3, 0, 0)? as u8;
    }

    let obu_size = if header.obu_has_size_field != 0 {
        read_leb128(gb)?
    } else {
        // obu_size = size - 1 - obu_extension_flag (size_t in C).
        match (buf_size as u64).checked_sub(1 + u64::from(header.obu_extension_flag)) {
            Some(v) => v,
            None => return Err(AVERROR_INVALIDDATA),
        }
    };

    let start_pos = gb.get_bits_count();
    Ok((header, obu_size, start_pos))
}

/// `cbs_av1_tile_log2` (`cbs_av1.c`).
fn tile_log2(blksize: i32, target: i32) -> i32 {
    let mut k = 0;
    while (blksize << k) < target {
        k += 1;
    }
    k
}

/// `cbs_av1_read_trailing_bits` (`cbs_av1_syntax_template.c`): a 1 bit
/// followed by `nb_bits - 1` zero bits.
fn read_trailing_bits(gb: &mut GetBitContext, nb_bits: i32) -> Result<(), i32> {
    // av_assert0(nb_bits > 0)
    debug_assert!(nb_bits > 0);

    // fixed(1, trailing_one_bit, 1)
    if gb.bits_left() < 1 {
        return Err(AVERROR_INVALIDDATA);
    }
    if gb.get_bits1() != 1 {
        return Err(AVERROR_INVALIDDATA);
    }
    let mut nb_bits = nb_bits - 1;

    while nb_bits > 0 {
        // fixed(1, trailing_zero_bit, 0)
        if gb.bits_left() < 1 {
            return Err(AVERROR_INVALIDDATA);
        }
        if gb.get_bits1() != 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        nb_bits -= 1;
    }

    Ok(())
}

/// `cbs_av1_byte_alignment` (`cbs_av1_syntax_template.c`): zero bits up to
/// the next byte boundary.
fn byte_alignment(gb: &mut GetBitContext) -> Result<(), i32> {
    while gb.get_bits_count() % 8 != 0 {
        // fixed(1, zero_bit, 0)
        if gb.bits_left() < 1 {
            return Err(AVERROR_INVALIDDATA);
        }
        if gb.get_bits1() != 0 {
            return Err(AVERROR_INVALIDDATA);
        }
    }
    Ok(())
}

/// `get_bits_left(gbc) < n` check (`CBS` `read_unsigned` /
/// `read_simple_unsigned`).
fn need(gb: &GetBitContext, n: i32) -> Result<(), i32> {
    if gb.bits_left() < n {
        Err(AVERROR_INVALIDDATA)
    } else {
        Ok(())
    }
}

/// `cbs_read_unsigned` (`cbs.c`).
fn read_unsigned(gb: &mut GetBitContext, n: i32) -> Result<u32, i32> {
    need(gb, n)?;
    Ok(gb.get_bits(n))
}

/// `cbs_read_unsigned` with the CBS range check.
fn read_range(gb: &mut GetBitContext, n: i32, min: u32, max: u32) -> Result<u32, i32> {
    let v = read_unsigned(gb, n)?;
    if v < min || v > max {
        Err(AVERROR_INVALIDDATA)
    } else {
        Ok(v)
    }
}

/// `cbs_av1_read_leb128` (`cbs_av1.c`): up to 8 bytes, value <= `UINT32_MAX`.
fn read_leb128(gb: &mut GetBitContext) -> Result<u64, i32> {
    let mut value: u64 = 0;
    for i in 0..8 {
        if gb.bits_left() < 8 {
            return Err(AVERROR_INVALIDDATA);
        }
        let byte = gb.get_bits(8);
        value |= u64::from(byte & 0x7f) << (i * 7);
        if byte & 0x80 == 0 {
            break;
        }
    }
    if value > u64::from(u32::MAX) {
        return Err(AVERROR_INVALIDDATA);
    }
    Ok(value)
}

/// `ff_av1_framerate` (`libavcodec/av1_parse.c`).
///
/// `av_reduce(&fr.den, &fr.num, units_per_tick * ticks_per_frame, time_scale,
/// INT_MAX)` — note the swapped outputs: the reduced numerator lands in
/// `fr.den` and the reduced denominator in `fr.num`.
#[must_use]
pub fn ff_av1_framerate(ticks_per_frame: i64, units_per_tick: i64, time_scale: i64) -> AVRational {
    if ticks_per_frame != 0
        && units_per_tick != 0
        && time_scale != 0
        && ticks_per_frame < i64::MAX / units_per_tick
    {
        let (fr_den, fr_num, exact) = av_reduce(
            units_per_tick * ticks_per_frame,
            time_scale,
            i64::from(i32::MAX),
        );
        if exact != 0 {
            return AVRational::new(fr_num, fr_den);
        }
    }
    AVRational::new(0, 1)
}

/// The per-unit loop of `av1_parser_parse` (`for (int i = 0; i < td->nb_units; i++)`).
fn parse_units(ctx: &mut AVCodecParserContext, avctx: &mut AVCodecContext, units: &[CbsUnit<'_>]) {
    for unit in units {
        // const AV1RawOBU *obu = unit->content;
        let (Some(header), Some(frame)) = (unit.header, unit.frame.as_ref()) else {
            continue;
        };

        // C: unit->type == AV1_OBU_FRAME -> obu->obu.frame.header;
        //    unit->type == AV1_OBU_FRAME_HEADER -> obu->obu.frame_header;
        //    else continue. Both payloads are unit.frame here.
        if unit.obu_type != AV1_OBU_FRAME && unit.obu_type != AV1_OBU_FRAME_HEADER {
            continue;
        }

        if header.spatial_id > 0 {
            continue;
        }

        if frame.show_frame == 0 && frame.show_existing_frame == 0 {
            continue;
        }

        ctx.width = i32::from(frame.frame_width_minus_1) + 1;
        ctx.height = i32::from(frame.frame_height_minus_1) + 1;

        ctx.key_frame = i32::from(frame.frame_type == AV1_FRAME_KEY && frame.show_existing_frame == 0);

        ctx.pict_type = match frame.frame_type {
            AV1_FRAME_KEY | AV1_FRAME_INTRA_ONLY => picture_type::I,
            AV1_FRAME_INTER => picture_type::P,
            AV1_FRAME_SWITCH => picture_type::SP,
            _ => ctx.pict_type,
        };
        ctx.picture_structure = AV_PICTURE_STRUCTURE_FRAME;

        /* Extract SAR from render_height_minus_1 & render_width_minus_1 */
        let (num, den, _) = av_reduce(
            i64::from(ctx.height) * (i64::from(frame.render_width_minus_1) + 1),
            i64::from(ctx.width) * (i64::from(frame.render_height_minus_1) + 1),
            i64::from(i32::MAX),
        );
        avctx.set_sample_aspect_ratio(AVRational::new(num, den));
    }
}

// ============================================================================
// Unit tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_codec_core::avcodec::avcodec_alloc_context3;
    use rustmpeg_codec_core::codec_id::AVMEDIA_TYPE_VIDEO;
    use rustmpeg_codec_core::parser::{av_parser_parse2, PARSER_FLAG_COMPLETE_FRAMES};
    use rustmpeg_util::pixfmt::{
        AV_PIX_FMT_YUV420P10LE, AV_PIX_FMT_YUV444P, AV_PIX_FMT_YUV444P10LE, AV_PIX_FMT_YUV422P,
    };

    fn records(text: &str) -> Vec<Vec<u8>> {
        text.lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .map(|l| {
                let b = l.as_bytes();
                let mut out = Vec::with_capacity(b.len() / 2);
                let mut i = 0;
                while i + 1 < b.len() {
                    let hi = (b[i] as char).to_digit(16).unwrap() as u8;
                    let lo = (b[i + 1] as char).to_digit(16).unwrap() as u8;
                    out.push((hi << 4) | lo);
                    i += 2;
                }
                out
            })
            .collect()
    }

    /// One `av_parser_parse2` call result snapshot.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    struct Snap {
        key_frame: i32,
        pict_type: i32,
        width: i32,
        height: i32,
        format: i32,
        picture_structure: i32,
        sar_num: i32,
        sar_den: i32,
        profile: i32,
        level: i32,
        colorspace: i32,
        color_primaries: i32,
        color_trc: i32,
        color_range: i32,
        framerate_num: i32,
        framerate_den: i32,
    }

    fn snap(ctx: &AVCodecParserContext, avctx: &AVCodecContext) -> Snap {
        Snap {
            key_frame: ctx.key_frame,
            pict_type: ctx.pict_type,
            width: ctx.width,
            height: ctx.height,
            format: ctx.format,
            picture_structure: ctx.picture_structure,
            sar_num: avctx.sample_aspect_ratio().num,
            sar_den: avctx.sample_aspect_ratio().den,
            profile: avctx.profile(),
            level: avctx.level(),
            colorspace: avctx.option_int("colorspace") as i32,
            color_primaries: avctx.option_int("color_primaries") as i32,
            color_trc: avctx.option_int("color_trc") as i32,
            color_range: avctx.option_int("color_range") as i32,
            framerate_num: avctx.framerate().num,
            framerate_den: avctx.framerate().den,
        }
    }

    /// Drive the full `av_parser_parse2` framework over the packets (one
    /// packet per call, like the IVF demuxer's `AVSTREAM_PARSE_HEADERS` path).
    fn run(packets: &[Vec<u8>]) -> (Vec<Snap>, Vec<usize>) {
        let mut s = av1_parser_init().expect("av1 parser init");
        let mut avctx = avcodec_alloc_context3(None);
        avctx.codec_id = AV_CODEC_ID_AV1;
        avctx.codec_type = AVMEDIA_TYPE_VIDEO;
        s.flags |= PARSER_FLAG_COMPLETE_FRAMES;

        let mut snaps = Vec::new();
        let mut sizes = Vec::new();
        for p in packets {
            let (index, pkt) = av_parser_parse2(&mut s, &mut avctx, p, 0, 0, 0).expect("parse");
            assert_eq!(index, p.len() as i32, "parser must consume the whole packet");
            if let Some(pkt) = pkt {
                assert_eq!(pkt.data(), p.as_slice(), "packet passthrough");
            }
            sizes.push(s.frame_offset as usize);
            snaps.push(snap(&s, &avctx));
        }
        (snaps, sizes)
    }

    #[test]
    fn obu_header_and_split() {
        fn hdr(buf: &[u8]) -> Result<(ObuHeader, u64, i32), i32> {
            let mut gb = GetBitContext::init_get_bits(buf);
            read_obu_header_and_size(&mut gb, buf.len())
        }

        // 0x12 0x00: temporal delimiter, has_size, size 0.
        let (h, sz, start) = hdr(&[0x12, 0x00]).unwrap();
        assert_eq!(h.obu_type, AV1_OBU_TEMPORAL_DELIMITER);
        assert_eq!(h.obu_has_size_field, 1);
        assert_eq!(sz, 0);
        assert_eq!(start, 16);

        // 0x0a 0x0a + 10 bytes: sequence header OBU.
        let mut buf = vec![0x0a, 0x0a];
        buf.extend_from_slice(&[0u8; 10]);
        let (h, sz, start) = hdr(&buf).unwrap();
        assert_eq!(h.obu_type, AV1_OBU_SEQUENCE_HEADER);
        assert_eq!(sz, 10);
        assert_eq!(start, 16);

        // No size field: 0x08 0xaa 0xbb -> type 1, has_size 0, payload = rest.
        let (h, sz, start) = hdr(&[0x08, 0xaa, 0xbb]).unwrap();
        assert_eq!(h.obu_type, AV1_OBU_SEQUENCE_HEADER);
        assert_eq!(h.obu_has_size_field, 0);
        assert_eq!(sz, 2);
        assert_eq!(start, 8);

        // Extension header: 0x1e 0x08 (type 3, ext=1, has_size=1,
        // temporal_id=0, spatial_id=1, reserved=0).
        let (h, _sz, _start) = hdr(&[0x1e, 0x08, 0x00]).unwrap();
        assert_eq!(h.obu_type, AV1_OBU_FRAME_HEADER);
        assert_eq!(h.obu_extension_flag, 1);
        assert_eq!(h.temporal_id, 0);
        assert_eq!(h.spatial_id, 1);

        // forbidden bit set -> error.
        assert!(hdr(&[0x80, 0x00]).is_err());
        // reserved bit set -> error.
        assert!(hdr(&[0x13, 0x00]).is_err());
        // truncated header -> error.
        assert!(hdr(&[0x1a]).is_err());
        // leb128 > 8 bytes -> error.
        let mut big = vec![0x0a, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff];
        big.extend_from_slice(&[0x7f]);
        assert!(hdr(&big).is_err());
    }

    #[test]
    fn split_fragment_config_record() {
        // AV1CodecConfigurationRecord v1: 0x81 + 3 bytes + OBUs.
        let mut extra = vec![0x81, 0x00, 0x00, 0x00];
        extra.extend_from_slice(&[0x12, 0x00]); // temporal delimiter
        let units = split_fragment(&extra, true).unwrap();
        assert_eq!(units.len(), 1);
        assert_eq!(units[0].obu_type, AV1_OBU_TEMPORAL_DELIMITER);

        // Unknown version -> error.
        assert!(split_fragment(&[0x82, 0, 0, 0], true).is_err());
        // Undersized (< 4) -> error.
        assert!(split_fragment(&[0x81, 0, 0], true).is_err());
        // Exactly 4 bytes -> empty fragment, no error.
        assert!(split_fragment(&[0x81, 0, 0, 0], true).unwrap().is_empty());
        // header = 0: the same bytes are parsed as OBUs (0x81 -> forbidden bit).
        assert!(split_fragment(&[0x81, 0, 0, 0], false).is_err());
    }

    #[test]
    fn framerate_cases() {
        let f = ff_av1_framerate;
        assert_eq!(f(1, 1, 30), AVRational::new(30, 1));
        assert_eq!(f(2, 1, 30), AVRational::new(15, 1));
        assert_eq!(f(1, 1001, 30000), AVRational::new(30000, 1001));
        assert_eq!(f(1, 1, 1), AVRational::new(1, 1));
        // zero inputs -> {0, 1}
        assert_eq!(f(0, 1, 30), AVRational::new(0, 1));
        assert_eq!(f(1, 0, 30), AVRational::new(0, 1));
        assert_eq!(f(1, 1, 0), AVRational::new(0, 1));
        // overflow guard: ticks_per_frame < INT64_MAX / units_per_tick
        assert_eq!(f(i64::MAX / 2, 2, 30), AVRational::new(0, 1));
        // passes the guard, but the reduction of (INT64_MAX-3)/30 is not
        // exact within INT_MAX -> {0, 1}
        assert_eq!(f(i64::MAX / 2 - 1, 2, 30), AVRational::new(0, 1));
        // non-exact reduction (den > INT_MAX) -> {0, 1}
        assert_eq!(f(1, 1, 1 << 32), AVRational::new(0, 1));
        // exact reduction with big values
        assert_eq!(f(1, 1, i64::from(i32::MAX)), AVRational::new(i32::MAX, 1));
    }

    #[test]
    fn parse_keyframe_fixture() {
        let pkts = records(include_str!("../tests/av1/av1_kf_pkts.hex"));
        let (snaps, sizes) = run(&pkts);
        assert_eq!(snaps.len(), 5);
        assert_eq!(sizes, vec![0, 352, 704, 1056, 1400]);
        for s in &snaps {
            assert_eq!(s.key_frame, 1, "{s:?}");
            assert_eq!(s.pict_type, picture_type::I);
            assert_eq!(s.width, 64);
            assert_eq!(s.height, 48);
            assert_eq!(s.format, AV_PIX_FMT_YUV420P);
            assert_eq!(s.picture_structure, AV_PICTURE_STRUCTURE_FRAME);
            assert_eq!((s.sar_num, s.sar_den), (1, 1));
            assert_eq!(s.profile, 0);
            assert_eq!(s.level, 0);
            assert_eq!(s.colorspace, 2); // AVCOL_SPC_UNSPECIFIED
            assert_eq!(s.color_primaries, 2);
            assert_eq!(s.color_trc, 2);
            assert_eq!(s.color_range, AVCOL_RANGE_MPEG);
            assert_eq!((s.framerate_num, s.framerate_den), (0, 1));
        }
    }

    #[test]
    fn parse_inter_fixture() {
        let pkts = records(include_str!("../tests/av1/av1_g5_pkts.hex"));
        let (snaps, _sizes) = run(&pkts);
        assert_eq!(snaps.len(), 5);
        assert_eq!(snaps[0].key_frame, 1);
        assert_eq!(snaps[0].pict_type, picture_type::I);
        for s in &snaps[1..] {
            assert_eq!(s.key_frame, 0, "{s:?}");
            assert_eq!(s.pict_type, picture_type::P);
            assert_eq!(s.width, 64);
            assert_eq!(s.height, 48);
            assert_eq!(s.format, AV_PIX_FMT_YUV420P);
        }
    }

    #[test]
    fn parse_odd_fixture() {
        let pkts = records(include_str!("../tests/av1/av1_odd_pkts.hex"));
        let (snaps, _sizes) = run(&pkts);
        assert_eq!(snaps.len(), 5);
        assert_eq!(snaps[0].width, 66);
        assert_eq!(snaps[0].height, 50);
        for s in &snaps {
            assert_eq!(s.width, 66);
            assert_eq!(s.height, 50);
        }
    }

    #[test]
    fn parse_10bit_fixture() {
        let pkts = records(include_str!("../tests/av1/av1_10bit_pkts.hex"));
        let (snaps, _sizes) = run(&pkts);
        assert_eq!(snaps.len(), 5);
        for s in &snaps {
            assert_eq!(s.format, AV_PIX_FMT_YUV420P10LE, "{s:?}");
            assert_eq!(s.width, 64);
            assert_eq!(s.height, 48);
        }
    }

    #[test]
    fn empty_and_garbage_are_safe() {
        let mut s = av1_parser_init().expect("init");
        let mut avctx = avcodec_alloc_context3(None);
        avctx.codec_id = AV_CODEC_ID_AV1;

        // Empty input: returns 0, no packet, resets the per-frame fields.
        let (index, pkt) = av_parser_parse2(&mut s, &mut avctx, &[], 0, 0, 0).unwrap();
        assert_eq!(index, 0);
        assert!(pkt.is_none());
        assert_eq!(s.key_frame, -1);
        assert_eq!(s.pict_type, picture_type::NONE);
        assert_eq!(s.picture_structure, AV_PICTURE_STRUCTURE_UNKNOWN);

        // Garbage must never panic.
        let mut seed = 0x1234_5678u32;
        for len in [1usize, 2, 3, 5, 9, 17, 64, 257, 1024] {
            let mut data = vec![0u8; len];
            for b in &mut data {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                *b = (seed >> 16) as u8;
            }
            let _ = av_parser_parse2(&mut s, &mut avctx, &data, 0, 0, 0);
        }
        // Truncations of a real keyframe packet.
        let kf = records(include_str!("../tests/av1/av1_kf_pkts.hex"));
        for cut in 0..kf[0].len() {
            let _ = av_parser_parse2(&mut s, &mut avctx, &kf[0][..cut], 0, 0, 0);
        }
    }

    #[test]
    fn extradata_config_record_and_timing() {
        // Build an AV1CodecConfigurationRecord v1 wrapping the keyframe
        // stream's sequence header OBU (first 12 bytes of packet 0:
        // 12 00 0a 0a + 10-byte seq header).
        let kf = records(include_str!("../tests/av1/av1_kf_pkts.hex"));
        let seq_obu = &kf[0][2..14]; // 0a 0a + 10 bytes
        let mut extra = vec![0x81, 0x00, 0x00, 0x00];
        extra.extend_from_slice(seq_obu);

        let mut s = av1_parser_init().expect("init");
        let mut avctx = avcodec_alloc_context3(None);
        avctx.codec_id = AV_CODEC_ID_AV1;
        avctx.extradata = extra.clone();
        avctx.extradata_size = extra.len() as i32;

        // First parse call consumes the extradata; the packet itself is the
        // first keyframe packet.
        let (index, pkt) = av_parser_parse2(&mut s, &mut avctx, &kf[0], 0, 0, 0).unwrap();
        assert_eq!(index, kf[0].len() as i32);
        assert!(pkt.is_some());
        assert_eq!(s.width, 64);
        assert_eq!(s.height, 48);
        assert_eq!(s.key_frame, 1);

        // A sequence-header-only packet still fills the format block.
        let mut s2 = Av1Parser::new();
        let mut ctx2 = AVCodecParserContext::new(av1_parser_descriptor());
        let mut avctx2 = avcodec_alloc_context3(None);
        avctx2.codec_id = AV_CODEC_ID_AV1;
        let (index2, _pkt2) = ParserImpl::parse(&mut s2, &mut ctx2, &mut avctx2, seq_obu).unwrap();
        assert_eq!(index2, seq_obu.len() as i32);
        assert_eq!(ctx2.format, AV_PIX_FMT_YUV420P);
        assert_eq!(avctx2.profile(), 0);
        assert_eq!(avctx2.level(), 0);
        // No frame -> width/height stay 0, key_frame stays -1.
        assert_eq!(ctx2.width, 0);
        assert_eq!(ctx2.height, 0);
        assert_eq!(ctx2.key_frame, -1);
    }

    #[test]
    fn synthetic_timing_info_framerate() {
        // A sequence header OBU with timing_info_present_flag = 1:
        // profile 0, 64x48, 30/1 fps (num_units_in_display_tick 1,
        // time_scale 30, equal_picture_interval 1, ticks 1).
        let seq = synthetic_seq_header_timing();
        let mut s = Av1Parser::new();
        let mut ctx = AVCodecParserContext::new(av1_parser_descriptor());
        let mut avctx = avcodec_alloc_context3(None);
        avctx.codec_id = AV_CODEC_ID_AV1;
        let (index, _pkt) = ParserImpl::parse(&mut s, &mut ctx, &mut avctx, &seq).unwrap();
        assert_eq!(index, seq.len() as i32);
        assert_eq!(avctx.framerate(), AVRational::new(30, 1));
        assert_eq!(ctx.format, AV_PIX_FMT_YUV420P);
        // SAR not touched (no frame): stays 0/1.
        assert_eq!(avctx.sample_aspect_ratio(), AVRational::new(0, 1));
    }

    /// Build a `sequence_header_obu` payload (with timing info) + OBU header.
    fn synthetic_seq_header_timing() -> Vec<u8> {
        fn put(bits: &mut Vec<bool>, v: u32, n: u32) {
            for i in (0..n).rev() {
                bits.push((v >> i) & 1 != 0);
            }
        }
        let mut bits: Vec<bool> = Vec::new();
        put(&mut bits, 0, 3); // seq_profile
        put(&mut bits, 0, 1); // still_picture
        put(&mut bits, 0, 1); // reduced_still_picture_header
        put(&mut bits, 1, 1); // timing_info_present_flag
        put(&mut bits, 1, 32); // num_units_in_display_tick
        put(&mut bits, 30, 32); // time_scale
        put(&mut bits, 1, 1); // equal_picture_interval
        put(&mut bits, 1, 1); // num_ticks_per_picture_minus_1 = uvlc(0) = "1"
        put(&mut bits, 0, 1); // decoder_model_info_present_flag
        put(&mut bits, 0, 1); // initial_display_delay_present_flag
        put(&mut bits, 0, 5); // operating_points_cnt_minus_1
        put(&mut bits, 0, 12); // operating_point_idc[0]
        put(&mut bits, 0, 5); // seq_level_idx[0]
        put(&mut bits, 5, 4); // frame_width_bits_minus_1 (6 bits)
        put(&mut bits, 5, 4); // frame_height_bits_minus_1
        put(&mut bits, 63, 6); // max_frame_width_minus_1 (64)
        put(&mut bits, 47, 6); // max_frame_height_minus_1 (48)
        put(&mut bits, 0, 1); // frame_id_numbers_present_flag
        put(&mut bits, 0, 1); // use_128x128_superblock
        put(&mut bits, 0, 1); // enable_filter_intra
        put(&mut bits, 0, 1); // enable_intra_edge_filter
        put(&mut bits, 0, 1); // enable_interintra_compound
        put(&mut bits, 0, 1); // enable_masked_compound
        put(&mut bits, 0, 1); // enable_warped_motion
        put(&mut bits, 0, 1); // enable_dual_filter
        put(&mut bits, 0, 1); // enable_order_hint
        put(&mut bits, 0, 1); // seq_choose_screen_content_tools
        put(&mut bits, 0, 1); // seq_force_screen_content_tools
        put(&mut bits, 0, 1); // enable_superres
        put(&mut bits, 0, 1); // enable_cdef
        put(&mut bits, 0, 1); // enable_restoration
        put(&mut bits, 0, 1); // high_bitdepth
        put(&mut bits, 0, 1); // mono_chrome
        put(&mut bits, 0, 1); // color_description_present_flag
        put(&mut bits, 0, 1); // color_range
        put(&mut bits, 0, 2); // chroma_sample_position
        put(&mut bits, 0, 1); // separate_uv_delta_q
        put(&mut bits, 0, 1); // film_grain_params_present
        put(&mut bits, 1, 1); // trailing_one_bit
        let pad = (8 - bits.len() % 8) % 8;
        bits.resize(bits.len() + pad, false);
        let mut payload = Vec::new();
        for chunk in bits.chunks(8) {
            let mut b = 0u8;
            for (i, bit) in chunk.iter().enumerate() {
                if *bit {
                    b |= 1 << (7 - i);
                }
            }
            payload.push(b);
        }
        // OBU header: type 1 (sequence header), has_size, leb128 size.
        let mut obu = vec![0x0a, payload.len() as u8];
        obu.extend_from_slice(&payload);
        obu
    }

    #[test]
    fn redundant_frame_header_validation() {
        // Parse a real frame header, then feed the same bits back through
        // the redundant-header path (which validates against the stored
        // frame header bytes) and a corrupted variant.
        let kf = records(include_str!("../tests/av1/av1_kf_pkts.hex"));
        let units = split_fragment(&kf[0], false).unwrap();
        let mut seq_obu: Vec<u8> = Vec::new();
        let mut frame_payload: Vec<u8> = Vec::new();
        for u in &units {
            match u.obu_type {
                AV1_OBU_SEQUENCE_HEADER => seq_obu.extend_from_slice(u.data),
                AV1_OBU_FRAME => {
                    let mut gb = GetBitContext::init_get_bits(u.data);
                    let (_h, _sz, start) = read_obu_header_and_size(&mut gb, u.data.len()).unwrap();
                    frame_payload.extend_from_slice(&u.data[start as usize / 8..]);
                }
                _ => {}
            }
        }

        // Parse the sequence header + frame header once to populate the CBS state.
        let mut s = Av1Parser::new();
        let mut gb = GetBitContext::init_get_bits(&seq_obu[2..]);
        let mut seq = SequenceHeader::default();
        s.cbc.read_sequence_header(&mut gb, &mut seq).unwrap();
        s.sequence_header = Some(seq.clone());

        let mut gb = GetBitContext::init_get_bits(&frame_payload);
        let mut fh = FrameHeader::default();
        s.read_frame_header_obu(&mut gb, &seq, &mut fh, false).unwrap();
        assert!(s.cbc.seen_frame_header);
        assert!(s.cbc.frame_header_size > 0);
        assert_eq!(s.cbc.frame_header.len(), s.cbc.frame_header_size.div_ceil(8));

        // Redundant header with the same bits: validates.
        let mut gb2 = GetBitContext::init_get_bits(&frame_payload);
        let mut fh2 = FrameHeader::default();
        s.read_frame_header_obu(&mut gb2, &seq, &mut fh2, true).unwrap();

        // Corrupt the first bit of the redundant header: fails.
        let mut bad = frame_payload.clone();
        bad[0] ^= 0x80;
        let mut gb3 = GetBitContext::init_get_bits(&bad);
        let mut fh3 = FrameHeader::default();
        assert!(s.read_frame_header_obu(&mut gb3, &seq, &mut fh3, true).is_err());

        let _ = (fh, fh2, fh3);
    }

    /// Extract the sequence header OBU and the frame OBU payload from the
    /// first keyframe packet.
    fn kf_seq_and_frame() -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let kf = records(include_str!("../tests/av1/av1_kf_pkts.hex"));
        let units = split_fragment(&kf[0], false).unwrap();
        let mut seq_obu = Vec::new();
        let mut frame_size_field = Vec::new();
        let mut frame_payload = Vec::new();
        for u in &units {
            match u.obu_type {
                AV1_OBU_SEQUENCE_HEADER => seq_obu.extend_from_slice(u.data),
                AV1_OBU_FRAME => {
                    let mut gb = GetBitContext::init_get_bits(u.data);
                    let (h, sz, start) = read_obu_header_and_size(&mut gb, u.data.len()).unwrap();
                    let _ = (h, sz);
                    let hdr_bytes = start as usize / 8;
                    // Base header is 1 byte (no extension); the rest before
                    // the payload is the leb128 size field.
                    frame_size_field.extend_from_slice(&u.data[1..hdr_bytes]);
                    frame_payload.extend_from_slice(&u.data[hdr_bytes..]);
                }
                _ => {}
            }
        }
        (seq_obu, frame_size_field, frame_payload)
    }

    /// Build a `FRAME_HEADER` OBU (type 3) from raw frame-header bytes and
    /// their bit length: header bits + `trailing_one_bit` + zero padding.
    fn frame_header_obu(fh: &[u8], fh_bits: usize) -> Vec<u8> {
        let mut bits: Vec<bool> = Vec::new();
        for (i, byte) in fh.iter().enumerate() {
            let n = if i + 1 == fh.len() { fh_bits - i * 8 } else { 8 };
            for b in (0..n).rev() {
                bits.push((byte >> b) & 1 != 0);
            }
        }
        bits.push(true); // trailing_one_bit
        let pad = (8 - bits.len() % 8) % 8;
        bits.resize(bits.len() + pad, false);
        let payload: Vec<u8> = bits
            .chunks(8)
            .map(|c| {
                c.iter()
                    .enumerate()
                    .fold(0u8, |acc, (i, b)| if *b { acc | (1 << (7 - i)) } else { acc })
            })
            .collect();
        let mut obu = vec![0x1a, payload.len() as u8];
        obu.extend_from_slice(&payload);
        obu
    }

    #[test]
    fn spatial_id_frame_is_skipped() {
        // A FRAME OBU with an extension header carrying spatial_id = 1 is
        // parsed but skipped by the parser's unit loop.
        let (seq_obu, size_field, payload) = kf_seq_and_frame();
        let mut ext_frame = vec![0x36, 0x08]; // type 6, ext=1, has_size=1; temporal 0, spatial 1
        ext_frame.extend_from_slice(&size_field);
        ext_frame.extend_from_slice(&payload);

        let mut pkt = Vec::new();
        pkt.extend_from_slice(&[0x12, 0x00]); // TD
        pkt.extend_from_slice(&seq_obu);
        pkt.extend_from_slice(&ext_frame);

        let mut s = Av1Parser::new();
        let mut ctx = AVCodecParserContext::new(av1_parser_descriptor());
        let mut avctx = avcodec_alloc_context3(None);
        avctx.codec_id = AV_CODEC_ID_AV1;
        let (index, _pkt) = ParserImpl::parse(&mut s, &mut ctx, &mut avctx, &pkt).unwrap();
        assert_eq!(index, pkt.len() as i32);
        // Parsed but spatial_id > 0 -> the unit loop skips it.
        assert_eq!(ctx.width, 0);
        assert_eq!(ctx.height, 0);
        assert_eq!(ctx.key_frame, -1);
        // The format block still runs (sequence header present).
        assert_eq!(ctx.format, AV_PIX_FMT_YUV420P);
        assert_eq!(avctx.profile(), 0);
    }

    #[test]
    fn repeated_frame_header_is_invalid() {
        // Two non-redundant FRAME_HEADER OBUs: the second triggers
        // "Invalid repeated frame header OBU" and the whole read fails.
        let (seq_obu, _size_field, payload) = kf_seq_and_frame();

        // Parse the real frame header once to obtain its bytes.
        let mut s = Av1Parser::new();
        let mut gb = GetBitContext::init_get_bits(&seq_obu[2..]);
        let mut seq = SequenceHeader::default();
        s.cbc.read_sequence_header(&mut gb, &mut seq).unwrap();
        s.sequence_header = Some(seq.clone());
        let mut gb = GetBitContext::init_get_bits(&payload);
        let mut fh = FrameHeader::default();
        s.read_frame_header_obu(&mut gb, &seq, &mut fh, false).unwrap();
        let fh_bytes = s.cbc.frame_header.clone();
        let fh_bits = s.cbc.frame_header_size;

        let fh_obu = frame_header_obu(&fh_bytes, fh_bits);
        let mut pkt = Vec::new();
        pkt.extend_from_slice(&[0x12, 0x00]); // TD
        pkt.extend_from_slice(&seq_obu);
        pkt.extend_from_slice(&fh_obu);
        pkt.extend_from_slice(&fh_obu); // repeated, non-redundant

        let mut s2 = Av1Parser::new();
        let mut ctx = AVCodecParserContext::new(av1_parser_descriptor());
        let mut avctx = avcodec_alloc_context3(None);
        avctx.codec_id = AV_CODEC_ID_AV1;
        let (index, _pkt) = ParserImpl::parse(&mut s2, &mut ctx, &mut avctx, &pkt).unwrap();
        assert_eq!(index, pkt.len() as i32);
        // The read failed before the unit loop: dimensions stay 0.
        assert_eq!(ctx.width, 0);
        assert_eq!(ctx.height, 0);
    }

    #[test]
    fn no_sequence_header_frame_header_is_safe() {
        // A FRAME_HEADER OBU without any sequence header: C crashes (NULL
        // deref); this port must return size with the reset fields.
        let mut pkt = vec![0x1a, 0x02, 0x00, 0x00]; // type 3, size 2
        pkt.extend_from_slice(&[0x00, 0x00]);
        let mut s = Av1Parser::new();
        let mut ctx = AVCodecParserContext::new(av1_parser_descriptor());
        let mut avctx = avcodec_alloc_context3(None);
        avctx.codec_id = AV_CODEC_ID_AV1;
        let (index, _pkt) = ParserImpl::parse(&mut s, &mut ctx, &mut avctx, &pkt).unwrap();
        assert_eq!(index, pkt.len() as i32);
        assert!(s.sequence_header().is_none());
        assert_eq!(ctx.key_frame, -1);
    }

    #[test]
    fn pix_fmt_tables() {
        // The tables mirror av1_parser.c exactly.
        assert_eq!(PIX_FMTS_8BIT[0], [AV_PIX_FMT_YUV444P, AV_PIX_FMT_NONE]);
        assert_eq!(PIX_FMTS_8BIT[1], [AV_PIX_FMT_YUV422P, AV_PIX_FMT_YUV420P]);
        assert_eq!(PIX_FMTS_10BIT[0], [AV_PIX_FMT_YUV444P10, AV_PIX_FMT_NONE]);
        assert_eq!(PIX_FMTS_10BIT[1], [AV_PIX_FMT_YUV422P10, AV_PIX_FMT_YUV420P10]);
        assert_eq!(PIX_FMTS_12BIT[0], [AV_PIX_FMT_YUV444P12, AV_PIX_FMT_NONE]);
        assert_eq!(PIX_FMTS_12BIT[1], [AV_PIX_FMT_YUV422P12, AV_PIX_FMT_YUV420P12]);
        assert_eq!(PIX_FMTS_RGB, [AV_PIX_FMT_GBRP, AV_PIX_FMT_GBRP10, AV_PIX_FMT_GBRP12]);
        // Native-endian alias values (LE host).
        assert_eq!(AV_PIX_FMT_YUV444P10, AV_PIX_FMT_YUV444P10LE);
        assert_eq!(AV_PIX_FMT_YUV422P10, 64);
        assert_eq!(AV_PIX_FMT_YUV420P10, 62);
    }
}
