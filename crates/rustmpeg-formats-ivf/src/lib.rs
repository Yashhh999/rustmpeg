//! On2 IVF demuxer & muxer - port of `libavformat/ivfdec.c` and
//! `libavformat/ivfenc.c` (FFmpeg release/9.1).
//!
//! Scope notes:
//! - The demuxer resolves the header fourcc against the full
//!   `ff_codec_bmp_tags` table ([`FF_CODEC_BMP_TAGS`], ported literally in
//!   `codec_tags.rs`), exactly like `ivfdec.c`'s `codec_tag` declaration.
//!   The muxer keeps its own three-entry `codec_ivf_tags` table.
//! - `read_header` sets `need_parsing = AVSTREAM_PARSE_HEADERS`, so
//!   libavformat runs the libavcodec parser over every packet. This crate
//!   has no separate parser stage, so the parser-derived
//!   `AV_PKT_FLAG_KEY` is reproduced from the codec headers for
//!   VP8/VP9/AV1 (`vp8_parser.c`, `vp9_parser.c`, `av1_parser.c`). The
//!   payload itself is never modified: with `PARSER_FLAG_COMPLETE_FRAMES`
//!   all three parsers hand the input buffer through unchanged.
//! - `compute_pkt_fields` fills `dts = pts` (one-in-one-out, no
//!   reordering) and the packet duration from the frame rate; both are
//!   mirrored here. `st->start_time`, `r_frame_rate` and `s->duration`
//!   are left unset because upstream fills them in
//!   `avformat_find_stream_info`, outside the demuxer.
//! - Muxer: `ivf_init`'s bitstream-filter wiring (`vp9_superframe`,
//!   `av1_metadata td=insert`) has no equivalent here; callers must feed
//!   packets that are already in their final muxed form. The IVF muxer
//!   declares no AVOptions.
//! - `ivf_write_trailer` patches the frame count by seeking back; because
//!   `AvioWrite` is write-only this is exposed as
//!   [`IvfMuxer::patch_frame_count`] on the finished buffer, following the
//!   other write-only muxers in this workspace.
//!
//! ## Upstream audit (release/9.1)
//!
//! Line-by-line audit of `libavformat/ivfdec.c` and `libavformat/ivfenc.c`.
//! "ported" means the upstream behaviour is implemented (the right column
//! names the Rust item); "n/a" means a declaration field that the workspace
//! traits ([`InputFormat`] / [`OutputFormat`]) do not carry.
//!
//! ### `ivfdec.c`
//!
//! | upstream | status | this crate |
//! |---|---|---|
//! | `probe` | ported | [`IvfDemuxer::probe_bytes`] (`InputFormat::probe`) |
//! | `read_header` | ported | [`IvfDemuxer::read_header`] + `set_pts_info` (`avpriv_set_pts_info`: `av_reduce` + `pts_wrap_bits = 64`) |
//! | `read_packet` | ported | [`IvfDemuxer::read_packet`] + `read_payload` (`av_get_packet`/`append_packet_chunked`) + `ParserState` (parser-derived flags) |
//! | `ff_ivf_demuxer` | ported | `impl InputFormat for IvfDemuxer`; `codec_tag` list = [`FF_CODEC_BMP_TAGS`] in `codec_tags.rs` |
//! | `ff_ivf_demuxer.p.flags = AVFMT_GENERIC_INDEX` | n/a | no flags slot on [`InputFormat`]; the index entries are added by demux.c, outside this crate |
//!
//! ### `ivfenc.c`
//!
//! | upstream | status | this crate |
//! |---|---|---|
//! | `IVFEncContext` | ported | [`IvfMuxer`] (`frame_cnt`, `last_pts`, `last_pkt_duration`) |
//! | `ivf_init` | ported (codec validation) | [`IvfMuxer::write_header`] rejects anything but VP8/VP9/AV1 with `EINVAL`; the `vp9_superframe` / `av1_metadata` bitstream-filter insertion is a generic pipeline stage (rustmpeg-bsf provides both), see the scope note above |
//! | `ivf_write_header` | ported | [`IvfMuxer::write_header`] |
//! | `ivf_write_packet` | ported | [`IvfMuxer::write_packet`] |
//! | `ivf_write_trailer` | ported | [`IvfMuxer::write_trailer`] + [`IvfMuxer::patch_frame_count`] (seek-back needs a seekable writer) |
//! | `codec_ivf_tags` | ported | [`ivf_codec_get_tag`] |
//! | `ff_ivf_muxer` | ported | `impl OutputFormat for IvfMuxer` |
//! | `ff_ivf_muxer` extensions / audio / video / subtitle hints / `FF_OFMT_FLAG_MAX_ONE_OF_EACH` | n/a | no fields on [`OutputFormat`] |
//!
//! ### Generic helpers relied upon
//!
//! | upstream | status | this crate |
//! |---|---|---|
//! | `ff_codec_get_id` | ported | [`ivf_codec_get_id`] (exact pass, then case-insensitive) |
//! | `avio_rl16/32/64` | ported | `read_rl16` / `read_rl32` / `read_lenient` (short read = zero fill) |
//! | `avio_skip` | ported | `skip_lenient` (seek, else consume bytes) |
//! | `avpriv_set_pts_info` | ported | `set_pts_info` |
//! | `av_get_packet` / `append_packet_chunked` | ported | `read_payload` (`AV_PKT_FLAG_CORRUPT` on short reads) |
//! | `ff_read_packet` / `read_frame_internal` / `parse_packet` | emulated | `ParserState` for VP8/VP9/AV1 (`PARSER_FLAG_COMPLETE_FRAMES`: payload unchanged, only `AV_PKT_FLAG_KEY`) |
//! | `compute_pkt_fields` | partial | `dts = pts` and the packet duration from the time base; see limits |
//! | `compute_frame_duration` | partial | `frame_duration` (assumes `r_frame_rate = 1/time_base`) |
//! | `update_initial_timestamps` | not modelled | see limits |
//!
//! ### Documented limits
//!
//! - Only VP8/VP9/AV1 parsers are emulated. Other codecs get no parser-derived
//!   `AV_PKT_FLAG_KEY` and no parser side data.
//! - The AV1 emulation covers the sequence-header fields up to
//!   `frame_id_numbers_present_flag` and the frame-header prefix deciding
//!   keyframe status (`show_existing_frame`, `display_frame_id`, `frame_type`,
//!   `show_frame`), including `reduced_still_picture_header`,
//!   `frame_presentation_time` skipping and `spatial_id > 0` units. It does not
//!   emulate the full CBS validation (reference-frame validity, tile data,
//!   later sequence-header fields).
//! - `compute_pkt_fields` state (cur_dts interpolation for `AV_NOPTS_VALUE`
//!   timestamps, `start_time`, `RELATIVE_TS_BASE` stripping) is not modelled;
//!   a NOPTS timestamp stays NOPTS (ffmpeg would fill it from `cur_dts`).
//! - Zero-size frames are always skipped. Upstream skips them only when a
//!   parser exists; for a parserless codec it returns an empty packet with
//!   `pos = -13`.
//! - Packet duration mirrors `compute_frame_duration` with
//!   `r_frame_rate = 1/time_base`. For a time-base denominator >= 1000 the
//!   probe-window packets are reported by ffprobe with duration 0 (the frame
//!   rate is not known yet during `avformat_find_stream_info`).
//! - `pkt.time_base` is filled from the stream as a workspace convenience;
//!   `ivfdec.c` does not set it. `ctx.format_name` / `format_long_name` are
//!   likewise set here although upstream fills them in the framework.
//!
//! ### Traps
//!
//! - The header stores the time base den first, then num; the muxer writes it
//!   the same way.
//! - `read_header` never validates magic/version/header size (only `probe`
//!   does), and the 4-byte "unused" field is skipped without seeking back.
//! - The frame count in the header is written as `0xFFFFFFFF` and patched at
//!   offset 24 after muxing.
//! - The frame size is read as `u32` and used as `int`: values >= 2^31 are
//!   `EINVAL` from `av_grow_packet`.
//! - `pkt.pos` is the position of the 12-byte frame header
//!   (`av_get_packet`'s tell minus 12).
//! - The demuxer fourcc is resolved against the whole RIFF BMP tag table,
//!   not just the three IVF tags.

#![forbid(unsafe_code)]

mod codec_tags;

use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_AV1, AV_CODEC_ID_NONE, AV_CODEC_ID_VP8, AV_CODEC_ID_VP9, AVMEDIA_TYPE_VIDEO,
};
use rustmpeg_format_core::avio::{AvioRead, AvioWrite};
use rustmpeg_format_core::context::{AVFormatContext, AVStream, InputFormat, OutputFormat};
use rustmpeg_util::intreadwrite::{av_rl16, av_rl32, av_rl64, av_wl16, av_wl32, av_wl64};
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational, av_reduce, pkt_flag};

pub use codec_tags::FF_CODEC_BMP_TAGS;

/// `AVPROBE_SCORE_MAX` (libavformat/avformat.h).
pub const AVPROBE_SCORE_MAX: i32 = 100;

/// IVF file header length (`header length` field written by ivfenc).
pub const IVF_HEADER_SIZE: u32 = 32;

/// Length of the per-frame header: `size` (u32le) + `pts` (u64le).
pub const IVF_FRAME_HEADER_SIZE: i64 = 12;

/// `MKTAG('D','K','I','F')` as read by `AV_RL32`.
pub const DKIF_TAG: u32 = u32::from_le_bytes(*b"DKIF");

/// Historical name for [`FF_CODEC_BMP_TAGS`] (the demuxer's codec-tag list).
pub const IVF_CODEC_TAGS: &[(i32, u32)] = FF_CODEC_BMP_TAGS;

/// `avpriv_toupper4`: uppercase each of the four tag bytes.
fn toupper4(tag: u32) -> u32 {
    let mut out = 0u32;
    for i in 0..4 {
        let c = ((tag >> (8 * i)) & 0xFF) as u8;
        out |= u32::from(c.to_ascii_uppercase()) << (8 * i);
    }
    out
}

/// `ff_codec_get_id(ff_codec_bmp_tags, tag)`: exact match first, then the
/// case-insensitive pass.
#[must_use]
pub fn ivf_codec_get_id(tag: u32) -> i32 {
    for &(id, t) in FF_CODEC_BMP_TAGS {
        if id == AV_CODEC_ID_NONE {
            break;
        }
        if t == tag {
            return id;
        }
    }
    let upper = toupper4(tag);
    for &(id, t) in FF_CODEC_BMP_TAGS {
        if id == AV_CODEC_ID_NONE {
            break;
        }
        if toupper4(t) == upper {
            return id;
        }
    }
    AV_CODEC_ID_NONE
}

/// `ff_codec_get_tag(codec_ivf_tags, codec_id)` (the muxer's own table; only
/// informational in upstream - `ivf_write_header` switches on the id).
#[must_use]
pub fn ivf_codec_get_tag(codec_id: i32) -> u32 {
    match codec_id {
        AV_CODEC_ID_VP8 => u32::from_le_bytes(*b"VP80"),
        AV_CODEC_ID_VP9 => u32::from_le_bytes(*b"VP90"),
        AV_CODEC_ID_AV1 => u32::from_le_bytes(*b"AV01"),
        _ => 0,
    }
}

/// `avio_rl*` semantics: a short read is zero-filled and never an error
/// (`avio_r8` returns 0 at EOF). Returns the number of bytes obtained.
fn read_lenient(io: &mut dyn AvioRead, buf: &mut [u8]) -> usize {
    let mut off = 0usize;
    while off < buf.len() {
        match io.avio_read(&mut buf[off..]) {
            Ok(0) | Err(_) => break,
            Ok(n) => off += n,
        }
    }
    off
}

fn read_rl16(io: &mut dyn AvioRead) -> u16 {
    let mut b = [0u8; 2];
    read_lenient(io, &mut b);
    av_rl16(&b)
}

fn read_rl32(io: &mut dyn AvioRead) -> u32 {
    let mut b = [0u8; 4];
    read_lenient(io, &mut b);
    av_rl32(&b)
}

/// `avio_skip(io, n)` = `avio_seek(io, n, SEEK_CUR)`, return value ignored.
/// A buffered `AVIOContext` satisfies a small forward skip from its buffer
/// even when the underlying IO is not seekable, so fall back to consuming
/// bytes when the seek callback refuses.
fn skip_lenient(io: &mut dyn AvioRead, n: usize) {
    if io.avio_seek(n as i64, 1 /* SEEK_CUR */).is_err() {
        let mut b = [0u8; 4];
        let _ = read_lenient(io, &mut b[..n]);
    }
}

/// `AV_PICTURE_TYPE_*` values used by the parser state machine.
const PICT_TYPE_I: i32 = 1;
const PICT_TYPE_P: i32 = 2;

/// MSB-first bit reader. `strict` = checked reads (the AV1 coded-bitstream
/// reader fails on overread); non-strict zero-fills like `get_bits`
/// (libavcodec's checked reader returns 0 past the end).
struct BitReader<'a> {
    data: &'a [u8],
    bit: usize,
    strict: bool,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8], strict: bool) -> Self {
        Self {
            data,
            bit: 0,
            strict,
        }
    }

    /// `f(n)`: read `n` bits, MSB first.
    fn f(&mut self, n: u32) -> Option<u32> {
        let mut v = 0u32;
        for _ in 0..n {
            let byte = self.bit >> 3;
            let bit = if byte < self.data.len() {
                (self.data[byte] >> (7 - (self.bit & 7))) & 1
            } else if self.strict {
                return None;
            } else {
                0
            };
            v = (v << 1) | u32::from(bit);
            self.bit += 1;
        }
        Some(v)
    }

    /// AV1 `uvlc()`: leading-zero count `n`, then `(1<<n)-1 + f(n)`.
    fn uvlc(&mut self) -> Option<u32> {
        let mut leading = 0u32;
        loop {
            if self.f(1)? != 0 {
                break;
            }
            leading += 1;
            if leading >= 32 {
                return Some(u32::MAX);
            }
        }
        if leading == 0 {
            return Some(0);
        }
        let suffix = self.f(leading)?;
        Some((((1u64 << leading) - 1) + u64::from(suffix)) as u32)
    }
}

/// AV1 sequence-header state needed by the frame header prefix.
#[derive(Debug, Clone, Copy)]
struct Av1Seq {
    reduced_still_picture_header: bool,
    frame_id_numbers_present: bool,
    id_len: u32,
    /// Bits of `frame_presentation_time` read before `display_frame_id` on a
    /// show-existing frame (`decoder_model_info_present_flag &&
    /// !timing_info.equal_picture_interval`); 0 when absent.
    frame_presentation_time_len: u32,
}

/// Parse the AV1 sequence header up to `frame_id_numbers_present_flag`
/// (`av1_parser.c` reaches it through `ff_cbs_read`).
fn parse_av1_seq_header(payload: &[u8]) -> Option<Av1Seq> {
    let mut br = BitReader::new(payload, true);
    br.f(3)?; // seq_profile
    br.f(1)?; // still_picture
    let reduced = br.f(1)? != 0;
    let mut decoder_model_info_present = 0u32;
    let mut buffer_delay_length_minus_1 = 0u32;
    let mut frame_presentation_time_length_minus_1 = 0u32;
    let mut equal_picture_interval = false;
    if reduced {
        // timing_info_present = decoder_model_info_present =
        // initial_display_delay_present = 0, operating_points_cnt_minus_1 = 0,
        // operating_point_idc[0] = 0; frame_id_numbers_present_flag is
        // inferred 0.
        br.f(5)?; // seq_level_idx[0]
        return Some(Av1Seq {
            reduced_still_picture_header: true,
            frame_id_numbers_present: false,
            id_len: 0,
            frame_presentation_time_len: 0,
        });
    }
    let timing_info_present = br.f(1)?;
    if timing_info_present != 0 {
        br.f(32)?; // num_units_in_display_tick
        br.f(32)?; // time_scale
        if br.f(1)? != 0 {
            equal_picture_interval = true;
            br.uvlc()?; // num_ticks_per_picture_minus_1
        }
        decoder_model_info_present = br.f(1)?;
        if decoder_model_info_present != 0 {
            buffer_delay_length_minus_1 = br.f(5)?;
            br.f(32)?; // num_units_in_decoding_tick
            br.f(5)?; // buffer_removal_time_length_minus_1
            frame_presentation_time_length_minus_1 = br.f(5)?;
        }
    }
    let initial_display_delay_present = br.f(1)?;
    let operating_points_cnt_minus_1 = br.f(5)?;
    for _ in 0..=operating_points_cnt_minus_1 {
        br.f(12)?; // operating_point_idc
        let seq_level_idx = br.f(5)?;
        if seq_level_idx > 7 {
            br.f(1)?; // seq_tier
        }
        if decoder_model_info_present != 0 && br.f(1)? != 0 {
            let n = buffer_delay_length_minus_1 + 1;
            br.f(n)?; // decoder_buffer_delay
            br.f(n)?; // encoder_buffer_delay
            br.f(1)?; // low_delay_mode_flag
        }
        if initial_display_delay_present != 0 && br.f(1)? != 0 {
            br.f(4)?; // initial_display_delay_minus_1
        }
    }
    let width_bits = br.f(4)? + 1;
    let height_bits = br.f(4)? + 1;
    br.f(width_bits)?; // max_frame_width_minus_1
    br.f(height_bits)?; // max_frame_height_minus_1
    let frame_presentation_time_len = if decoder_model_info_present != 0 && !equal_picture_interval
    {
        frame_presentation_time_length_minus_1 + 1
    } else {
        0
    };
    if br.f(1)? != 0 {
        // frame_id_numbers_present_flag
        let delta_frame_id_length_minus_2 = br.f(4)?;
        let additional_frame_id_length_minus_1 = br.f(3)?;
        return Some(Av1Seq {
            reduced_still_picture_header: false,
            frame_id_numbers_present: true,
            id_len: delta_frame_id_length_minus_2 + additional_frame_id_length_minus_1 + 3,
            frame_presentation_time_len,
        });
    }
    Some(Av1Seq {
        reduced_still_picture_header: false,
        frame_id_numbers_present: false,
        id_len: 0,
        frame_presentation_time_len,
    })
}

/// Parse the AV1 uncompressed-header prefix that decides keyframe status.
/// `None` = the parser would not have produced a shown frame here.
fn parse_av1_frame_key(payload: &[u8], seq: Av1Seq) -> Option<bool> {
    let mut br = BitReader::new(payload, true);
    if seq.reduced_still_picture_header {
        // show_existing_frame = 0, frame_type = KEY and show_frame = 1 are
        // inferred in reduced still picture mode.
        return Some(true);
    }
    let show_existing = br.f(1)?;
    if show_existing != 0 {
        br.f(3)?; // frame_to_show_map_idx
        if seq.frame_presentation_time_len > 0 {
            br.f(seq.frame_presentation_time_len)?; // frame_presentation_time
        }
        if seq.frame_id_numbers_present {
            br.f(seq.id_len)?; // display_frame_id
        }
        return Some(false);
    }
    if seq.frame_id_numbers_present {
        br.f(seq.id_len)?; // display_frame_id
    }
    let frame_type = br.f(2)?;
    let show_frame = br.f(1)?;
    if show_frame == 0 {
        // `if (!frame->show_frame && !frame->show_existing_frame) continue;`
        return None;
    }
    Some(frame_type == 0) // AV1_FRAME_KEY
}

/// Parser-state emulation (`AVCodecParserContext` fields that survive
/// between packets).
#[derive(Debug)]
struct ParserState {
    vp8_key_frame: i32,
    vp8_pict_type: i32,
    vp9_key_frame: i32,
    vp9_pict_type: i32,
    av1_seq: Option<Av1Seq>,
}

impl Default for ParserState {
    fn default() -> Self {
        // av_parser_init(): key_frame = -1, pict_type = AV_PICTURE_TYPE_I.
        Self {
            vp8_key_frame: -1,
            vp8_pict_type: PICT_TYPE_I,
            vp9_key_frame: -1,
            vp9_pict_type: PICT_TYPE_I,
            av1_seq: None,
        }
    }
}

impl ParserState {
    /// `vp8_parser.c`: sets key_frame/pict_type only for a 3+-byte packet
    /// with a valid profile; key_frame persists across calls.
    fn vp8_key(&mut self, data: &[u8]) -> bool {
        if data.len() >= 3 {
            let frame_type = data[0] & 1;
            let profile = (data[0] >> 1) & 7;
            if profile <= 3 {
                self.vp8_key_frame = i32::from(frame_type == 0);
                self.vp8_pict_type = if frame_type != 0 {
                    PICT_TYPE_P
                } else {
                    PICT_TYPE_I
                };
            }
        }
        self.vp8_key_frame == 1 || (self.vp8_key_frame == -1 && self.vp8_pict_type == PICT_TYPE_I)
    }

    /// `vp9_parser.c`: zero-filling bit reads (`get_bits`), profile guard.
    fn vp9_key(&mut self, data: &[u8]) -> bool {
        if let Some(key) = vp9_parse_key(data) {
            self.vp9_key_frame = i32::from(key);
            self.vp9_pict_type = if key { PICT_TYPE_I } else { PICT_TYPE_P };
        }
        self.vp9_key_frame == 1 || (self.vp9_key_frame == -1 && self.vp9_pict_type == PICT_TYPE_I)
    }

    /// `av1_parser.c` via the OBU walk: sequence header state is kept
    /// across packets; key_frame/pict_type are reset every call.
    fn av1_key(&mut self, data: &[u8]) -> bool {
        let mut key_frame: i32 = -1;
        let mut pos = 0usize;
        while pos < data.len() {
            let hdr = data[pos];
            pos += 1;
            if hdr & 0x80 != 0 {
                break; // obu_forbidden_bit
            }
            if hdr & 0x01 != 0 {
                break; // obu_reserved_1bit must be 0
            }
            let obu_type = (hdr >> 3) & 0x0F;
            let extension = hdr & 0x04 != 0;
            let has_size = hdr & 0x02 != 0;
            let mut spatial_id = 0u32;
            if extension {
                if pos >= data.len() {
                    break;
                }
                spatial_id = u32::from((data[pos] >> 3) & 0x03);
                pos += 1; // temporal_id/spatial_id/reserved
            }
            let size = if has_size {
                let Some((v, n)) = read_leb128(&data[pos..]) else {
                    break;
                };
                pos += n;
                v as usize
            } else {
                data.len() - pos
            };
            if size > data.len() - pos {
                break;
            }
            let payload = &data[pos..pos + size];
            pos += size;
            match obu_type {
                1 => {
                    // OBU_SEQUENCE_HEADER
                    if let Some(seq) = parse_av1_seq_header(payload) {
                        self.av1_seq = Some(seq);
                    }
                }
                3 | 6 => {
                    // OBU_FRAME_HEADER / OBU_FRAME
                    // `if (obu->header.spatial_id > 0) continue;`
                    if spatial_id > 0 {
                        continue;
                    }
                    if let Some(seq) = self.av1_seq {
                        if let Some(key) = parse_av1_frame_key(payload, seq) {
                            key_frame = i32::from(key);
                        }
                    }
                }
                _ => {}
            }
        }
        key_frame == 1
    }

    /// `parse_packet`: `AV_PKT_FLAG_KEY` from the parser result.
    fn key_flag(&mut self, codec_id: i32, data: &[u8]) -> bool {
        match codec_id {
            AV_CODEC_ID_VP8 => self.vp8_key(data),
            AV_CODEC_ID_VP9 => self.vp9_key(data),
            AV_CODEC_ID_AV1 => self.av1_key(data),
            _ => false,
        }
    }
}

/// `vp9_parser.c` bit reads (non-strict: past-the-end bits read as 0).
fn vp9_parse_key(data: &[u8]) -> Option<bool> {
    if data.is_empty() {
        return None;
    }
    let mut br = BitReader::new(data, false);
    br.f(2)?; // frame marker
    let mut profile = br.f(1)?;
    profile |= br.f(1)? << 1;
    if profile == 3 {
        profile += br.f(1)?;
    }
    if profile > 3 {
        return None;
    }
    if br.f(1)? != 0 {
        // show_existing_frame
        Some(false)
    } else {
        Some(br.f(1)? == 0)
    }
}

/// LEB128 (OBU size field).
fn read_leb128(data: &[u8]) -> Option<(u64, usize)> {
    let mut val = 0u64;
    for (i, &b) in data.iter().enumerate().take(8) {
        val |= u64::from(b & 0x7F) << (i * 7);
        if b & 0x80 == 0 {
            return Some((val, i + 1));
        }
    }
    None
}

/// `compute_frame_duration` for a video stream whose `r_frame_rate` was
/// derived by `avformat_find_stream_info` as `1/time_base`:
/// `pkt->duration = av_rescale_rnd(1, pnum*tb.den, pden*tb.num, DOWN)` with
/// `pnum/pden = tb.num/tb.den`, i.e. numerator == denominator: exactly 1.
fn frame_duration(ctx: &AVFormatContext) -> i64 {
    let tb = ctx
        .streams
        .first()
        .map_or(AVRational::new(0, 1), |s| s.time_base);
    if tb.num > 0 && tb.den > 0 { 1 } else { 0 }
}

/// `avpriv_set_pts_info(st, pts_wrap_bits, pts_num, pts_den)`
/// (libavformat/avformat.c): reduce the time base with `av_reduce` bounded by
/// `INT_MAX`, ignore it when the result is invalid, otherwise set
/// `AVStream.time_base` and `AVStream.pts_wrap_bits`
/// (`AVCodecContext.pkt_timebase` has no local analogue here).
fn set_pts_info(st: &mut AVStream, pts_wrap_bits: i32, pts_num: u32, pts_den: u32) {
    let (num, den, _) = av_reduce(i64::from(pts_num), i64::from(pts_den), i64::from(i32::MAX));
    if num <= 0 || den <= 0 {
        return;
    }
    st.time_base = AVRational::new(num, den);
    st.pts_wrap_bits = pts_wrap_bits;
}

/// IVF demuxer (`ff_ivf_demuxer`).
#[derive(Debug, Default)]
pub struct IvfDemuxer {
    parser: ParserState,
}

impl IvfDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `probe`: "DKIF", version 0, header length 32 -> score 98.
    /// Missing bytes read as zero, like AVProbeData's zero padding.
    #[must_use]
    pub fn probe_bytes(data: &[u8]) -> i32 {
        let mut hdr = [0u8; 8];
        let n = data.len().min(8);
        hdr[..n].copy_from_slice(&data[..n]);
        if av_rl32(&hdr[0..4]) == DKIF_TAG && av_rl16(&hdr[4..6]) == 0 && av_rl16(&hdr[6..8]) == 32
        {
            AVPROBE_SCORE_MAX - 2
        } else {
            0
        }
    }
}

impl InputFormat for IvfDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        Self::probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "ivf"
    }

    fn long_name(&self) -> &'static str {
        "On2 IVF"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        // avio_rl32/avio_rl16: values are read and discarded; short reads
        // yield 0 and are not errors.
        let _magic = read_rl32(io); // DKIF
        let _version = read_rl16(io);
        let _header_size = read_rl16(io);

        ctx.new_stream();

        let codec_tag = read_rl32(io);
        let codec_id = ivf_codec_get_id(codec_tag);
        let width = read_rl16(io) as i32;
        let height = read_rl16(io) as i32;
        let time_base_den = read_rl32(io);
        let time_base_num = read_rl32(io);
        let nb_frames = read_rl32(io) as i64;
        // avio_skip(s->pb, 4): return value ignored.
        skip_lenient(io, 4);

        let st = &mut ctx.streams[0];
        st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        st.codecpar.codec_tag = codec_tag;
        st.codecpar.codec_id = codec_id;
        st.codecpar.width = width;
        st.codecpar.height = height;
        st.nb_frames = nb_frames;
        // Backward-compatibility duration: one time_base unit per frame.
        st.duration = nb_frames;

        if time_base_den == 0 || time_base_num == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        // avpriv_set_pts_info(st, 64, time_base.num, time_base.den).
        set_pts_info(st, 64, time_base_num, time_base_den);

        ctx.format_name = "ivf".to_string();
        ctx.format_long_name = "On2 IVF".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        loop {
            let pos = io.avio_tell();
            let mut hdr = [0u8; IVF_FRAME_HEADER_SIZE as usize];
            let got = read_lenient(io, &mut hdr);
            if got == 0 {
                return Err(AVERROR_EOF);
            }
            let size = av_rl32(&hdr[0..4]) as i32;
            let pts = av_rl64(&hdr[4..12]) as i64;

            if size < 0 {
                // av_get_packet -> av_grow_packet: negative size is EINVAL.
                return Err(-22);
            }
            if size == 0 {
                // av_get_packet() hands back an empty packet; read_frame_internal
                // discards it while a parser is attached. At EOF avio_read(0)
                // reports EOF instead.
                if got < hdr.len() {
                    return Err(AVERROR_EOF);
                }
                continue;
            }

            let (data, truncated) = read_payload(io, size as u64)?;
            if data.is_empty() {
                // avio_read at EOF -> AVERROR_EOF from av_get_packet.
                return Err(AVERROR_EOF);
            }

            let mut pkt = AVPacket::new(&data);
            pkt.stream_index = 0;
            pkt.pts = pts;
            // compute_pkt_fields: one-in-one-out, no reordering -> dts = pts.
            pkt.dts = pts;
            // av_get_packet() sets pos after the 12-byte header; ivfdec does
            // pkt->pos -= 12, i.e. the position of the frame header.
            pkt.pos = pos;
            pkt.duration = frame_duration(ctx);
            if truncated {
                // append_packet_chunked: short read -> AV_PKT_FLAG_CORRUPT.
                pkt.flags |= pkt_flag::CORRUPT;
            }
            let codec_id = ctx
                .streams
                .first()
                .map_or(AV_CODEC_ID_NONE, |s| s.codecpar.codec_id);
            if self.parser.key_flag(codec_id, &data) {
                pkt.flags |= pkt_flag::KEY;
            }
            if let Some(st) = ctx.streams.first() {
                pkt.time_base = st.time_base;
            }
            return Ok(pkt);
        }
    }
}

/// `av_get_packet` payload read: reads up to `size` bytes in bounded chunks
/// (upstream grows the packet in `SANE_CHUNK_SIZE/10` slices), returning the
/// bytes obtained plus whether the read was short (`AV_PKT_FLAG_CORRUPT`).
fn read_payload(io: &mut dyn AvioRead, size: u64) -> Result<(Vec<u8>, bool), i32> {
    const CHUNK: u64 = 1 << 20;
    let mut out: Vec<u8> = Vec::new();
    let mut remaining = size;
    while remaining > 0 {
        let want = remaining.min(CHUNK) as usize;
        let old = out.len();
        out.resize(old + want, 0);
        match io.avio_read(&mut out[old..]) {
            Ok(0) => {
                out.truncate(old);
                return Ok((out, true));
            }
            Ok(n) => {
                out.truncate(old + n);
                remaining -= n as u64;
            }
            Err(e) => {
                out.truncate(old);
                if out.is_empty() {
                    return Err(e);
                }
                return Ok((out, true));
            }
        }
    }
    Ok((out, false))
}

/// IVF muxer (`ff_ivf_muxer`, `IVFEncContext`).
#[derive(Debug, Default)]
pub struct IvfMuxer {
    pub frame_cnt: u32,
    pub last_pts: i64,
    pub last_pkt_duration: i64,
}

impl IvfMuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `ivf_write_trailer` seek-back patch: overwrite the frame count at
    /// offset 24. The caller is the seekable-IO branch of the C code.
    pub fn patch_frame_count(&self, buf: &mut [u8]) {
        if buf.len() >= 28 {
            let mut b = [0u8; 4];
            av_wl32(&mut b, self.frame_cnt);
            buf[24..28].copy_from_slice(&b);
        }
    }
}

impl OutputFormat for IvfMuxer {
    fn name(&self) -> &'static str {
        "ivf"
    }

    fn long_name(&self) -> &'static str {
        "On2 IVF"
    }

    fn write_header(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        let Some(st) = ctx.streams.first() else {
            // Upstream dereferences streams[0]; the workspace convention is
            // to report EINVAL instead.
            return Err(-22);
        };
        // ivf_init: only VP8, VP9 and AV1 are accepted (EINVAL otherwise).
        let codec_id = st.codecpar.codec_id;
        if codec_id != AV_CODEC_ID_VP8 && codec_id != AV_CODEC_ID_VP9 && codec_id != AV_CODEC_ID_AV1
        {
            return Err(-22);
        }
        let width = st.codecpar.width;
        let height = st.codecpar.height;
        let time_base = st.time_base;

        let wl16 = |io: &mut dyn AvioWrite, v: u16| -> Result<(), i32> {
            let mut b = [0u8; 2];
            av_wl16(&mut b, v);
            io.avio_write(&b).map(|_| ())
        };
        let wl32 = |io: &mut dyn AvioWrite, v: u32| -> Result<(), i32> {
            let mut b = [0u8; 4];
            av_wl32(&mut b, v);
            io.avio_write(&b).map(|_| ())
        };

        io.avio_write(b"DKIF")?;
        wl16(io, 0)?; // version
        wl16(io, IVF_HEADER_SIZE as u16)?; // header length
        wl32(io, ivf_codec_get_tag(codec_id))?;
        wl16(io, width as u16)?;
        wl16(io, height as u16)?;
        wl32(io, time_base.den as u32)?;
        wl32(io, time_base.num as u32)?;
        wl32(io, u32::MAX)?; // "number of frames", overwritten by patch_frame_count
        wl32(io, 0)?; // unused
        Ok(())
    }

    fn write_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        let mut b = [0u8; 4];
        av_wl32(&mut b, pkt.size() as u32);
        io.avio_write(&b)?;
        let mut b = [0u8; 8];
        av_wl64(&mut b, pkt.pts as u64);
        io.avio_write(&b)?;
        io.avio_write(pkt.data())?;
        self.last_pkt_duration = pkt.duration;
        self.frame_cnt = self.frame_cnt.wrapping_add(1);
        self.last_pts = pkt.pts;
        Ok(())
    }

    fn write_trailer(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        // The C trailer only patches the frame count when the IO is
        // seekable; that is patch_frame_count here.
        io.avio_flush()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_format_core::avio::MemoryIo;

    fn mk_header(fourcc: &[u8; 4], w: u16, h: u16, den: u32, num: u32, frames: u32) -> Vec<u8> {
        let mut v = Vec::new();
        v.extend_from_slice(b"DKIF");
        v.extend_from_slice(&0u16.to_le_bytes());
        v.extend_from_slice(&32u16.to_le_bytes());
        v.extend_from_slice(fourcc);
        v.extend_from_slice(&w.to_le_bytes());
        v.extend_from_slice(&h.to_le_bytes());
        v.extend_from_slice(&den.to_le_bytes());
        v.extend_from_slice(&num.to_le_bytes());
        v.extend_from_slice(&frames.to_le_bytes());
        v.extend_from_slice(&0u32.to_le_bytes());
        v
    }

    fn mk_frame(data: &[u8], pts: u64) -> Vec<u8> {
        let mut v = Vec::new();
        v.extend_from_slice(&(data.len() as u32).to_le_bytes());
        v.extend_from_slice(&pts.to_le_bytes());
        v.extend_from_slice(data);
        v
    }

    #[test]
    fn probe_scores() {
        let h = mk_header(b"VP80", 64, 48, 25, 1, 0);
        assert_eq!(IvfDemuxer::probe_bytes(&h), 98);
        // Version must be 0 and header length 32.
        let mut bad = h.clone();
        bad[4] = 1;
        assert_eq!(IvfDemuxer::probe_bytes(&bad), 0);
        let mut bad = h.clone();
        bad[6] = 31;
        assert_eq!(IvfDemuxer::probe_bytes(&bad), 0);
        // Wrong magic.
        assert_eq!(IvfDemuxer::probe_bytes(b"DKIE\0\0\0\x20"), 0);
        // Short input is zero padded, never panics.
        assert_eq!(IvfDemuxer::probe_bytes(b"DKIF"), 0);
        assert_eq!(IvfDemuxer::probe_bytes(b"DKIF\0\0\0"), 0);
        assert_eq!(IvfDemuxer::probe_bytes(b""), 0);
    }

    #[test]
    fn codec_tags() {
        assert_eq!(
            ivf_codec_get_id(u32::from_le_bytes(*b"VP80")),
            AV_CODEC_ID_VP8
        );
        assert_eq!(
            ivf_codec_get_id(u32::from_le_bytes(*b"VP90")),
            AV_CODEC_ID_VP9
        );
        assert_eq!(
            ivf_codec_get_id(u32::from_le_bytes(*b"AV01")),
            AV_CODEC_ID_AV1
        );
        // ff_codec_get_id's second, case-insensitive pass.
        assert_eq!(
            ivf_codec_get_id(u32::from_le_bytes(*b"vp80")),
            AV_CODEC_ID_VP8
        );
        assert_eq!(
            ivf_codec_get_id(u32::from_le_bytes(*b"AVO1")),
            AV_CODEC_ID_NONE
        );
        // The full ff_codec_bmp_tags table: non-IFV fourccs resolve too.
        use rustmpeg_codec_core::codec_id::{
            AV_CODEC_ID_H264, AV_CODEC_ID_MPEG4, AV_CODEC_ID_RAWVIDEO,
        };
        assert_eq!(
            ivf_codec_get_id(u32::from_le_bytes(*b"H264")),
            AV_CODEC_ID_H264
        );
        // Case-insensitive second pass.
        assert_eq!(
            ivf_codec_get_id(u32::from_le_bytes(*b"h264")),
            AV_CODEC_ID_H264
        );
        assert_eq!(
            ivf_codec_get_id(u32::from_le_bytes(*b"XVID")),
            AV_CODEC_ID_MPEG4
        );
        // MKTAG(0,0,0,0) hits the rawvideo entry before the NONE terminator.
        assert_eq!(ivf_codec_get_id(0), AV_CODEC_ID_RAWVIDEO);
    }

    #[test]
    fn header_fields() {
        let data = mk_header(b"VP90", 320, 240, 30, 1, 7);
        let mut d = IvfDemuxer::new();
        let mut ctx = AVFormatContext::new("t.ivf");
        let mut io = MemoryIo::from_slice(&data);
        d.read_header(&mut ctx, &mut io).unwrap();
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_VIDEO);
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_VP9);
        assert_eq!(st.codecpar.codec_tag, u32::from_le_bytes(*b"VP90"));
        assert_eq!((st.codecpar.width, st.codecpar.height), (320, 240));
        assert_eq!(st.time_base, AVRational::new(1, 30));
        assert_eq!(st.nb_frames, 7);
        assert_eq!(st.duration, 7);
        assert_eq!(ctx.format_name, "ivf");
        assert_eq!(ctx.format_long_name, "On2 IVF");
    }

    #[test]
    fn header_ignores_header_size_field() {
        // probe requires 32, but read_header (when forced with -f ivf) never
        // looks at the field, exactly like ivfdec.c.
        let mut data = mk_header(b"VP80", 64, 48, 25, 1, 1);
        data[6..8].copy_from_slice(&99u16.to_le_bytes());
        assert_eq!(IvfDemuxer::probe_bytes(&data), 0);
        let mut d = IvfDemuxer::new();
        let mut ctx = AVFormatContext::new("t.ivf");
        let mut io = MemoryIo::from_slice(&data);
        d.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(ctx.streams[0].time_base, AVRational::new(1, 25));
    }

    #[test]
    fn header_invalid_frame_rate() {
        for (den, num) in [(0u32, 1u32), (25, 0)] {
            let data = mk_header(b"VP80", 2, 2, den, num, 0);
            let mut d = IvfDemuxer::new();
            let mut ctx = AVFormatContext::new("t.ivf");
            let mut io = MemoryIo::from_slice(&data);
            assert_eq!(
                d.read_header(&mut ctx, &mut io).unwrap_err(),
                AVERROR_INVALIDDATA
            );
        }
    }

    #[test]
    fn header_truncated_is_lenient_until_rate_check() {
        // 20 bytes: fourcc + width/height but no rate -> rate 0 -> INVALIDDATA.
        let data = mk_header(b"VP80", 2, 2, 25, 1, 0);
        let mut d = IvfDemuxer::new();
        let mut ctx = AVFormatContext::new("t.ivf");
        let mut io = MemoryIo::from_slice(&data[..20]);
        assert_eq!(
            d.read_header(&mut ctx, &mut io).unwrap_err(),
            AVERROR_INVALIDDATA
        );
    }

    #[test]
    fn packets_pts_pos_and_eof() {
        let mut data = mk_header(b"VP80", 64, 48, 25, 1, 2);
        data.extend_from_slice(&mk_frame(&[0x10, 0x02, 0x00, 0xAA], 0));
        let second_pos = data.len() as i64;
        data.extend_from_slice(&mk_frame(&[0x11, 0x02, 0x00], 1));
        let mut d = IvfDemuxer::new();
        let mut ctx = AVFormatContext::new("t.ivf");
        let mut io = MemoryIo::from_slice(&data);
        d.read_header(&mut ctx, &mut io).unwrap();
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.data(), &[0x10, 0x02, 0x00, 0xAA]);
        assert_eq!(p.pts, 0);
        assert_eq!(p.dts, 0);
        assert_eq!(p.pos, 32);
        assert_eq!(p.duration, 1);
        assert_eq!(p.stream_index, 0);
        assert_eq!(p.flags & pkt_flag::KEY, pkt_flag::KEY); // VP8 keyframe
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.pts, 1);
        assert_eq!(p.pos, second_pos);
        assert_eq!(p.flags & pkt_flag::KEY, 0); // VP8 inter frame
        assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap_err(), AVERROR_EOF);
    }

    #[test]
    fn packet_pts_nopts_is_preserved() {
        let mut data = mk_header(b"VP80", 2, 2, 25, 1, 1);
        data.extend_from_slice(&mk_frame(&[0x10, 0x02, 0x00], u64::MAX));
        let mut d = IvfDemuxer::new();
        let mut ctx = AVFormatContext::new("t.ivf");
        let mut io = MemoryIo::from_slice(&data);
        d.read_header(&mut ctx, &mut io).unwrap();
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.pts, -1);
        // A pts field of 0x8000000000000000 is AV_NOPTS_VALUE.
        let mut data = mk_header(b"VP80", 2, 2, 25, 1, 1);
        data.extend_from_slice(&mk_frame(&[0x10, 0x02, 0x00], 1u64 << 63));
        let mut d = IvfDemuxer::new();
        let mut ctx = AVFormatContext::new("t.ivf");
        let mut io = MemoryIo::from_slice(&data);
        d.read_header(&mut ctx, &mut io).unwrap();
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.pts, rustmpeg_util::AV_NOPTS_VALUE);
    }

    #[test]
    fn packet_truncated_payload_is_corrupt() {
        let mut data = mk_header(b"VP80", 2, 2, 25, 1, 1);
        data.extend_from_slice(&100u32.to_le_bytes());
        data.extend_from_slice(&7u64.to_le_bytes());
        data.extend_from_slice(&[1, 2, 3, 4]);
        let mut d = IvfDemuxer::new();
        let mut ctx = AVFormatContext::new("t.ivf");
        let mut io = MemoryIo::from_slice(&data);
        d.read_header(&mut ctx, &mut io).unwrap();
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.data(), &[1, 2, 3, 4]);
        assert_eq!(p.pts, 7);
        assert_eq!(p.pos, 32);
        assert_eq!(p.flags & pkt_flag::CORRUPT, pkt_flag::CORRUPT);
        assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap_err(), AVERROR_EOF);
    }

    #[test]
    fn packet_truncated_header_is_eof() {
        let mut data = mk_header(b"VP80", 2, 2, 25, 1, 1);
        data.extend_from_slice(&[4, 0, 0, 0, 0, 0]); // 6 of 12 header bytes
        let mut d = IvfDemuxer::new();
        let mut ctx = AVFormatContext::new("t.ivf");
        let mut io = MemoryIo::from_slice(&data);
        d.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap_err(), AVERROR_EOF);
    }

    #[test]
    fn packet_zero_size_is_skipped() {
        let mut data = mk_header(b"VP80", 2, 2, 25, 1, 2);
        data.extend_from_slice(&mk_frame(&[], 0));
        data.extend_from_slice(&mk_frame(&[0x10, 0x02, 0x00], 9));
        let mut d = IvfDemuxer::new();
        let mut ctx = AVFormatContext::new("t.ivf");
        let mut io = MemoryIo::from_slice(&data);
        d.read_header(&mut ctx, &mut io).unwrap();
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.pts, 9);
        assert_eq!(p.data(), &[0x10, 0x02, 0x00]);
        assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap_err(), AVERROR_EOF);
    }

    #[test]
    fn packet_negative_size_is_einval() {
        let mut data = mk_header(b"VP80", 2, 2, 25, 1, 1);
        data.extend_from_slice(&u32::MAX.to_le_bytes());
        data.extend_from_slice(&3u64.to_le_bytes());
        data.extend_from_slice(&[9, 9, 9, 9]);
        let mut d = IvfDemuxer::new();
        let mut ctx = AVFormatContext::new("t.ivf");
        let mut io = MemoryIo::from_slice(&data);
        d.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap_err(), -22);
    }

    #[test]
    fn header_time_base_reduced_and_pts_wrap_bits() {
        // avpriv_set_pts_info reduces 2/50 to 1/25 (av_reduce, INT_MAX bound)
        // and sets pts_wrap_bits = 64.
        let data = mk_header(b"VP90", 320, 240, 50, 2, 5);
        let mut d = IvfDemuxer::new();
        let mut ctx = AVFormatContext::new("t.ivf");
        let mut io = MemoryIo::from_slice(&data);
        d.read_header(&mut ctx, &mut io).unwrap();
        let st = &ctx.streams[0];
        assert_eq!(st.time_base, AVRational::new(1, 25));
        assert_eq!(st.pts_wrap_bits, 64);
    }

    /// `AvioRead` without a seek callback (`AVIOContext.seek == NULL`).
    struct NonSeekableIo {
        inner: MemoryIo,
    }

    impl AvioRead for NonSeekableIo {
        fn avio_read(&mut self, buf: &mut [u8]) -> Result<usize, i32> {
            self.inner.avio_read(buf)
        }
        fn avio_read_line(&mut self, buf: &mut [u8]) -> Result<usize, i32> {
            self.inner.avio_read_line(buf)
        }
        fn avio_seek(&mut self, _offset: i64, _whence: i32) -> Result<i64, i32> {
            Err(-32) // AVERROR(EPIPE)
        }
        fn avio_tell(&mut self) -> i64 {
            AvioRead::avio_tell(&mut self.inner)
        }
        fn avio_size(&self) -> i64 {
            self.inner.avio_size()
        }
        fn avio_eof(&self) -> bool {
            self.inner.avio_eof()
        }
    }

    #[test]
    fn header_skip_falls_back_to_reading_without_seek() {
        // avio_skip(pb, 4) must consume the unused field even when the IO
        // cannot seek: a non-seekable AVIOContext satisfies the skip from its
        // read buffer.
        let mut data = mk_header(b"VP80", 64, 48, 25, 1, 1);
        data.extend_from_slice(&mk_frame(&[0x10, 0x02, 0x00, 0xAA], 0));
        let mut d = IvfDemuxer::new();
        let mut ctx = AVFormatContext::new("t.ivf");
        let mut io = NonSeekableIo {
            inner: MemoryIo::from_slice(&data),
        };
        d.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(ctx.streams[0].time_base, AVRational::new(1, 25));
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.data(), &[0x10, 0x02, 0x00, 0xAA]);
        assert_eq!(p.pts, 0);
        assert_eq!(p.pos, 32);
        assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap_err(), AVERROR_EOF);
    }

    #[test]
    fn av1_reduced_still_picture_header_is_key() {
        // Sequence header: seq_profile 0, still_picture 1,
        // reduced_still_picture_header 1, seq_level_idx[0] 0.
        // Frame OBU payload 0x40: in reduced mode show_existing_frame and
        // show_frame are inferred, so the frame is a shown KEY frame.
        let data = [0x0A, 0x02, 0x18, 0x00, 0x32, 0x01, 0x40];
        let mut st = ParserState::default();
        assert!(st.av1_key(&data));
    }

    #[test]
    fn av1_spatial_layer_obus_are_ignored() {
        // Same reduced sequence header, then a FRAME OBU with
        // obu_extension_flag set and spatial_id = 1 (extension byte 0x08).
        // The parser skips units with spatial_id > 0.
        let data = [0x0A, 0x02, 0x18, 0x00, 0x36, 0x08, 0x01, 0x20];
        let mut st = ParserState::default();
        assert!(!st.av1_key(&data));
    }

    #[test]
    fn av1_reserved_obu_bit_stops_parsing() {
        // 0x0B = SEQUENCE_HEADER OBU with obu_reserved_1bit set: the CBS
        // parse fails, so no sequence header is stored and the frame cannot
        // be classified.
        let data = [0x0B, 0x02, 0x18, 0x00, 0x32, 0x01, 0x20];
        let mut st = ParserState::default();
        assert!(!st.av1_key(&data));
    }

    #[test]
    fn mux_header_and_patch() {
        let mut ctx = AVFormatContext::new("o.ivf");
        {
            let st = ctx.new_stream();
            st.codecpar.codec_id = AV_CODEC_ID_VP8;
            st.codecpar.width = 64;
            st.codecpar.height = 48;
            st.time_base = AVRational::new(1, 25);
        }
        let mut mux = IvfMuxer::new();
        let mut io = MemoryIo::new_writable();
        mux.write_header(&mut ctx, &mut io).unwrap();
        let mut pkt = AVPacket::new(&[1, 2, 3]);
        pkt.pts = 0;
        mux.write_packet(&mut ctx, &mut io, &pkt).unwrap();
        let mut pkt = AVPacket::new(&[4, 5]);
        pkt.pts = 1;
        mux.write_packet(&mut ctx, &mut io, &pkt).unwrap();
        mux.write_trailer(&mut ctx, &mut io).unwrap();
        let mut bytes = io.into_bytes();
        assert_eq!(&bytes[0..4], b"DKIF");
        assert_eq!(u16::from_le_bytes([bytes[4], bytes[5]]), 0);
        assert_eq!(u16::from_le_bytes([bytes[6], bytes[7]]), 32);
        assert_eq!(&bytes[8..12], b"VP80");
        assert_eq!(u16::from_le_bytes([bytes[12], bytes[13]]), 64);
        assert_eq!(u16::from_le_bytes([bytes[14], bytes[15]]), 48);
        assert_eq!(u32::from_le_bytes(bytes[16..20].try_into().unwrap()), 25);
        assert_eq!(u32::from_le_bytes(bytes[20..24].try_into().unwrap()), 1);
        assert_eq!(
            u32::from_le_bytes(bytes[24..28].try_into().unwrap()),
            u32::MAX
        );
        assert_eq!(u32::from_le_bytes(bytes[28..32].try_into().unwrap()), 0);
        assert_eq!(bytes.len(), 32 + 12 + 3 + 12 + 2);
        mux.patch_frame_count(&mut bytes);
        assert_eq!(u32::from_le_bytes(bytes[24..28].try_into().unwrap()), 2);
        assert_eq!(mux.frame_cnt, 2);
        assert_eq!(mux.last_pts, 1);
    }

    #[test]
    fn mux_rejects_other_codecs() {
        let mut ctx = AVFormatContext::new("o.ivf");
        {
            let st = ctx.new_stream();
            st.codecpar.codec_id = rustmpeg_codec_core::codec_id::AV_CODEC_ID_H264;
            st.time_base = AVRational::new(1, 25);
        }
        let mut mux = IvfMuxer::new();
        let mut io = MemoryIo::new_writable();
        assert_eq!(mux.write_header(&mut ctx, &mut io).unwrap_err(), -22);
        let mut ctx = AVFormatContext::new("o.ivf");
        let mut io = MemoryIo::new_writable();
        assert_eq!(mux.write_header(&mut ctx, &mut io).unwrap_err(), -22);
    }

    #[test]
    fn mux_writes_nopts_sentinel() {
        let mut ctx = AVFormatContext::new("o.ivf");
        {
            let st = ctx.new_stream();
            st.codecpar.codec_id = AV_CODEC_ID_AV1;
            st.time_base = AVRational::new(1, 30);
        }
        let mut mux = IvfMuxer::new();
        let mut io = MemoryIo::new_writable();
        mux.write_header(&mut ctx, &mut io).unwrap();
        let pkt = AVPacket::new(&[0xAA]);
        assert_eq!(pkt.pts, rustmpeg_util::AV_NOPTS_VALUE);
        mux.write_packet(&mut ctx, &mut io, &pkt).unwrap();
        let bytes = io.into_bytes();
        assert_eq!(&bytes[8..12], b"AV01");
        assert_eq!(
            u64::from_le_bytes(bytes[36..44].try_into().unwrap()),
            1u64 << 63
        );
    }

    #[test]
    fn mux_stream_codecpar_roundtrip() {
        // A muxed header must probe and demux back to the same parameters.
        let mut ctx = AVFormatContext::new("o.ivf");
        {
            let st = ctx.new_stream();
            st.codecpar.codec_id = AV_CODEC_ID_VP9;
            st.codecpar.width = 320;
            st.codecpar.height = 240;
            st.time_base = AVRational::new(1001, 30000);
        }
        let mut mux = IvfMuxer::new();
        let mut io = MemoryIo::new_writable();
        mux.write_header(&mut ctx, &mut io).unwrap();
        let mut bytes = io.into_bytes();
        mux.patch_frame_count(&mut bytes);
        assert_eq!(IvfDemuxer::probe_bytes(&bytes), 98);
        let mut d = IvfDemuxer::new();
        let mut dctx = AVFormatContext::new("t.ivf");
        let mut dio = MemoryIo::from_slice(&bytes);
        d.read_header(&mut dctx, &mut dio).unwrap();
        assert_eq!(dctx.streams[0].codecpar.codec_id, AV_CODEC_ID_VP9);
        assert_eq!(dctx.streams[0].time_base, AVRational::new(1001, 30000));
        assert_eq!(
            (
                dctx.streams[0].codecpar.width,
                dctx.streams[0].codecpar.height
            ),
            (320, 240)
        );
    }
}
