//! `libavformat/framecrcenc.c` — the `framecrc` testing muxer
//! (FFmpeg release/9.1).
//!
//! Ported literally:
//! - `framecrc_write_header` -> [`framecrc_write_header`]
//! - `framecrc_write_packet` -> [`framecrc_write_packet`]
//! - `ff_framecrc_muxer` -> [`FrameCrcMuxer`]
//!
//! The shared header printer `ff_framehash_write_header` comes from
//! `libavformat/framehash.c` and is imported from
//! [`rustmpeg_format_core::framehash`].
//!
//! # Rust model
//!
//! * `AVFormatContext *s` is `&AVFormatContext` / `&mut AVFormatContext` and
//!   `AVIOContext *pb` is `&mut dyn AvioWrite`, the crate's muxer IO trait.
//! * The C muxer has no private data (`priv_data_size == 0`), so
//!   [`FrameCrcMuxer`] is a unit struct.
//! * `AVPacket.side_data` (the crate's `Vec<(i32, Vec<u8>)>`) models
//!   `pkt->side_data` / `pkt->side_data_elems`.
//! * `AVCodecParameters.extradata` is a `Vec<u8>`; an empty vector models the
//!   C NULL pointer (the C check is `if (par->extradata)`, i.e. pointer
//!   non-NULL, not size non-zero).
//! * The C `avio_printf` / `avio_write` return values are ignored upstream
//!   (`framecrc_write_packet` returns 0 unconditionally); here write errors
//!   are propagated as `Err`, the crate-wide muxer convention.
//!
//! # Documented skips
//!
//! * The `#if HAVE_BIGENDIAN` block of `framecrc_write_packet` (byte-swapped
//!   CRCs for PALETTE / REPLAYGAIN / DISPLAYMATRIX / STEREO3D /
//!   AUDIO_SERVICE_TYPE / FALLBACK_TRACK / MASTERING_DISPLAY_METADATA /
//!   SPHERICAL / CONTENT_LIGHT_LEVEL / S12M_TIMECODE / CPB_PROPERTIES /
//!   PRFT / DYNAMIC_HDR10_PLUS) is preprocessed out on little-endian targets,
//!   which is what the reference build (x86-64) compiles: every side-data
//!   type except the three IAMF ones is Adler-32 hashed verbatim.  The
//!   big-endian struct-swap path is therefore not modelled.
//! * `AVClass` / `AVOption` tables, `priv_data_size` and the
//!   `audio_codec` / `video_codec` defaults are not part of the local
//!   [`OutputFormat`] trait; the muxer flags are exposed as
//!   [`FRAMECRC_MUXER_FLAGS`].
//! * `av_log` does not exist in this file.
//!
//! # Traps
//!
//! * The whole line (base fields + `, F=0x%X` + `, S=%d` + per-side-data
//!   entries + `"\n"`) is built in C's `char buf[256]` with `snprintf` /
//!   `av_strlcatf`, so it is truncated to the first 255 bytes; the
//!   truncation can cut a side-data entry or even the trailing newline.
//! * `pkt->flags != AV_PKT_FLAG_KEY` is an exact comparison against 0x1:
//!   flags 0, 2, 3, 0x10, ... all get the `, F=0x%X` suffix (uppercase hex,
//!   no zero padding); only exactly 0x1 does not.
//! * The three IAMF side-data types hash as 0 (`side_data_crc = 0`), not as
//!   the Adler-32 of their payload.
//! * Unknown side-data types print the C `%s` NULL rendering `(null)`.
//! * `pkt->size` is an `int` upstream; the Rust `usize` is narrowed with
//!   `as i32` for the `%8d` field.
//! * `av_adler32_update(0, ..., 0)` (empty payload) is 0, not 1.
//! * `#software: Lavf63.16.100` is only emitted when there is at least one
//!   stream and `AVFMT_FLAG_BITEXACT` is clear (handled by
//!   `ff_framehash_write_header`).

#![allow(
    clippy::cast_possible_truncation,
    clippy::doc_markdown,
    clippy::must_use_candidate,
    clippy::new_without_default
)]

use rustmpeg_format_core::avio::AvioWrite;
use rustmpeg_format_core::context::{AVFormatContext, OutputFormat};
use rustmpeg_format_core::format::{
    AVFMT_NODIMENSIONS, AVFMT_TS_NEGATIVE, AVFMT_TS_NONSTRICT, AVFMT_VARIABLE_FPS,
};
use rustmpeg_format_core::framehash::ff_framehash_write_header;
use rustmpeg_util::codec_par::{
    av_packet_side_data_name, AV_PKT_DATA_IAMF_DEMIXING_INFO_PARAM,
    AV_PKT_DATA_IAMF_MIX_GAIN_PARAM, AV_PKT_DATA_IAMF_RECON_GAIN_INFO_PARAM,
};
use rustmpeg_util::{av_adler32_update, AVPacket};

/// `AVFMT_VARIABLE_FPS | AVFMT_TS_NONSTRICT | AVFMT_TS_NEGATIVE |
/// AVFMT_NODIMENSIONS` (`.p.flags` of `ff_framecrc_muxer`).
pub const FRAMECRC_MUXER_FLAGS: i32 = AVFMT_VARIABLE_FPS
    | AVFMT_TS_NONSTRICT
    | AVFMT_TS_NEGATIVE
    | AVFMT_NODIMENSIONS;

/// `char buf[256]` in `framecrc_write_packet`: the line is capped at
/// `sizeof(buf) - 1` bytes (C `snprintf` / `av_strlcatf` semantics).
const LINE_BUF_SIZE: usize = 256;

/// `AV_PKT_FLAG_KEY` (`libavcodec/packet.h`).
const AV_PKT_FLAG_KEY: i32 = 0x0001;

fn write_str(pb: &mut dyn AvioWrite, s: &str) -> Result<(), i32> {
    pb.avio_write(s.as_bytes()).map(|_| ())
}

/// `framecrc_write_header(struct AVFormatContext *s)` (`framecrcenc.c`).
///
/// Writes one `#extradata %d: %8d, 0x%08x` line per stream with extradata,
/// then the shared `ff_framehash_write_header` block.
pub fn framecrc_write_header(
    s: &AVFormatContext,
    pb: &mut dyn AvioWrite,
) -> Result<(), i32> {
    for (i, st) in s.streams.iter().enumerate() {
        let par = &st.codecpar;
        if !par.extradata.is_empty() {
            let crc = av_adler32_update(0, &par.extradata);
            write_str(
                pb,
                &format!(
                    "#extradata {i}: {:>8}, 0x{crc:08x}\n",
                    par.extradata.len() as i32
                ),
            )?;
        }
    }

    ff_framehash_write_header(s, pb)
}

/// `framecrc_write_packet(struct AVFormatContext *s, AVPacket *pkt)`
/// (`framecrcenc.c`).
///
/// Builds the whole `framecrc` line in a 256-byte buffer (truncating to 255
/// bytes exactly like `snprintf` + `av_strlcatf`) and writes it with a
/// single `avio_write`.
pub fn framecrc_write_packet(
    s: &AVFormatContext,
    pb: &mut dyn AvioWrite,
    pkt: &AVPacket,
) -> Result<(), i32> {
    let _ = s; // only used for s->pb in C
    let crc = av_adler32_update(0, pkt.data());
    let mut line = Vec::new();

    // snprintf(buf, sizeof(buf), "%d, %10"PRId64", %10"PRId64",
    //          %8"PRId64", %8d, 0x%08"PRIx32,
    //          pkt->stream_index, pkt->dts, pkt->pts, pkt->duration,
    //          pkt->size, crc);
    line.extend_from_slice(
        format!(
            "{}, {:>10}, {:>10}, {:>8}, {:>8}, 0x{crc:08x}",
            pkt.stream_index,
            pkt.dts,
            pkt.pts,
            pkt.duration,
            pkt.size() as i32,
        )
        .as_bytes(),
    );

    // if (pkt->flags != AV_PKT_FLAG_KEY)
    //     av_strlcatf(buf, sizeof(buf), ", F=0x%0X", pkt->flags);
    if pkt.flags != AV_PKT_FLAG_KEY {
        line.extend_from_slice(format!(", F=0x{:X}", pkt.flags).as_bytes());
    }

    // if (pkt->side_data_elems) {
    //     av_strlcatf(buf, sizeof(buf), ", S=%d", pkt->side_data_elems);
    //     for (int i = 0; i < pkt->side_data_elems; i++) {
    //         ...
    //         av_strlcatf(buf, sizeof(buf), ", %s, %8zu, 0x%08"PRIx32,
    //                     av_packet_side_data_name(sd->type), sd->size,
    //                     side_data_crc);
    //     }
    // }
    if !pkt.side_data.is_empty() {
        line.extend_from_slice(format!(", S={}", pkt.side_data.len()).as_bytes());
        for (type_, data) in &pkt.side_data {
            // Little-endian switch: every type is Adler-32 hashed verbatim
            // except the three IAMF types, which hash as 0.
            let side_data_crc = if *type_ == AV_PKT_DATA_IAMF_MIX_GAIN_PARAM
                || *type_ == AV_PKT_DATA_IAMF_DEMIXING_INFO_PARAM
                || *type_ == AV_PKT_DATA_IAMF_RECON_GAIN_INFO_PARAM
            {
                0
            } else {
                av_adler32_update(0, data)
            };
            let name = av_packet_side_data_name(*type_).unwrap_or("(null)");
            line.extend_from_slice(
                format!(", {name}, {:>8}, 0x{side_data_crc:08x}", data.len()).as_bytes(),
            );
        }
    }

    // av_strlcatf(buf, sizeof(buf), "\n");
    line.push(b'\n');
    // snprintf/av_strlcatf never write more than sizeof(buf) - 1 bytes.
    line.truncate(LINE_BUF_SIZE - 1);
    pb.avio_write(&line)?;
    Ok(())
}

/// The `framecrc` testing muxer (`ff_framecrc_muxer`).
#[derive(Debug, Clone, Copy, Default)]
pub struct FrameCrcMuxer;

impl FrameCrcMuxer {
    #[must_use]
    pub fn new() -> Self {
        Self
    }
}

impl OutputFormat for FrameCrcMuxer {
    fn name(&self) -> &'static str {
        "framecrc"
    }

    fn long_name(&self) -> &'static str {
        "framecrc testing"
    }

    fn write_header(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        framecrc_write_header(ctx, io)
    }

    fn write_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        framecrc_write_packet(ctx, io, pkt)
    }

    fn write_trailer(
        &mut self,
        _ctx: &mut AVFormatContext,
        _io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        // ff_framecrc_muxer has no write_trailer.
        Ok(())
    }
}
