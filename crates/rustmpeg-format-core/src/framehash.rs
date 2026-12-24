//! `libavformat/framehash.c` -- common functions for the frame{crc,md5}
//! muxers (FFmpeg release/9.1).
//!
//! Ported literally:
//! - [`ff_framehash_write_header`] (`ff_framehash_write_header`)
//! - the static helper `describe_channel_layout`, which models the
//!   `av_channel_layout_describe(&avctx->ch_layout, buf, sizeof(buf))` call
//!   for the crate's mask-view [`rustmpeg_codec_core::codec_par::ChannelLayout`]
//! - the libavformat version constants referenced by the `#software:` line
//!   (from `libavformat/version.h` / `version_major.h`; `version.c` itself is
//!   outside this module)
//!
//! # Rust model
//!
//! * `AVIOContext *pb` is `&mut dyn AvioWrite`; the C `avio_printf` return
//!   values are ignored upstream, here write errors are propagated as `Err`.
//! * `AVCodecParameters.ch_layout` is the local mask+count pair; a non-zero
//!   mask is described through [`rustmpeg_util::AVChannelLayout`], a zero mask
//!   is the `AV_CHANNEL_ORDER_UNSPEC` case (`"<nb_channels> channels"`).
//!
//! # Documented skips
//!
//! * `AVCodecParameters` has no `coded_side_data`; `hashenc.c`'s per-stream
//!   coded-side-data printer is therefore never called (same limit as
//!   `codec_par.rs`).
//! * `av_log` calls do not exist in this file.
//!
//! # Traps
//!
//! * The `#software:` line is only emitted when there is at least one stream
//!   AND `AVFMT_FLAG_BITEXACT` is clear.
//! * `#sar` prints `AVStream.sample_aspect_ratio`, NOT
//!   `codecpar.sample_aspect_ratio`.
//! * For audio streams the channel layout is described BEFORE the sample-rate
//!   lines are written; a describe error aborts the header without those
//!   lines, exactly like the C `return ret`.

#![allow(clippy::cast_possible_truncation, clippy::doc_markdown)]

use rustmpeg_codec_core::codec_desc::avcodec_get_name;
use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_VIDEO};
use rustmpeg_codec_core::codec_par::ChannelLayout;
use rustmpeg_util::av_get_media_type_string;
use rustmpeg_util::frame::AVChannelLayout;

use crate::avio::AvioWrite;
use crate::context::AVFormatContext;

/// `LIBAVFORMAT_VERSION_MAJOR` (libavformat/version_major.h, release/9.1).
pub const LIBAVFORMAT_VERSION_MAJOR: u32 = 63;
/// `LIBAVFORMAT_VERSION_MINOR` (libavformat/version.h, release/9.1).
pub const LIBAVFORMAT_VERSION_MINOR: u32 = 16;
/// `LIBAVFORMAT_VERSION_MICRO` (libavformat/version.h, release/9.1).
pub const LIBAVFORMAT_VERSION_MICRO: u32 = 100;
/// `LIBAVFORMAT_VERSION_INT` (`AV_VERSION_INT(major, minor, micro)`).
pub const LIBAVFORMAT_VERSION_INT: i32 =
    ((LIBAVFORMAT_VERSION_MAJOR << 16) | (LIBAVFORMAT_VERSION_MINOR << 8) | LIBAVFORMAT_VERSION_MICRO)
        as i32;
/// `LIBAVFORMAT_IDENT` (`"Lavf" AV_STRINGIFY(LIBAVFORMAT_VERSION)`), used
/// verbatim by the `#software:` line.
pub const LIBAVFORMAT_IDENT: &str = "Lavf63.16.100";

/// `AVFMT_FLAG_BITEXACT` test used by `ff_framehash_write_header` (kept local
/// so the function reads like the C source).
fn is_bitexact(s: &AVFormatContext) -> bool {
    s.flags & crate::context::flags::BITEXACT != 0
}

fn write_str(pb: &mut dyn AvioWrite, s: &str) -> Result<(), i32> {
    pb.avio_write(s.as_bytes()).map(|_| ())
}

/// `av_channel_layout_describe(&avctx->ch_layout, buf, sizeof(buf))`
/// (sizeof(buf) == 256 in `ff_framehash_write_header`).
///
/// The local `AVCodecParameters.ch_layout` only carries the native mask view.
/// A zero mask corresponds to `AV_CHANNEL_ORDER_UNSPEC` whose description is
/// `"%d channels"`; a non-zero mask is turned into a native layout and
/// described with the full upstream implementation.
pub fn describe_channel_layout(layout: &ChannelLayout) -> Result<String, i32> {
    if layout.mask == 0 {
        // AV_CHANNEL_ORDER_UNSPEC
        return Ok(format!("{} channels", layout.nb_channels));
    }
    let native = AVChannelLayout::from_mask(layout.mask)?;
    let mut buf = [0u8; 256];
    let ret = native.describe_into(Some(&mut buf));
    if ret < 0 {
        return Err(ret);
    }
    let len = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    Ok(String::from_utf8_lossy(&buf[..len]).into_owned())
}

/// `ff_framehash_write_header(AVFormatContext *s)` (`framehash.c`).
pub fn ff_framehash_write_header(
    s: &AVFormatContext,
    pb: &mut dyn AvioWrite,
) -> Result<(), i32> {
    if !s.streams.is_empty() && !is_bitexact(s) {
        write_str(
            pb,
            &format!("#software: {LIBAVFORMAT_IDENT}\n"),
        )?;
    }
    for (i, st) in s.streams.iter().enumerate() {
        let avctx = &st.codecpar;
        write_str(
            pb,
            &format!("#tb {i}: {}/{}\n", st.time_base.num, st.time_base.den),
        )?;
        let media_type = av_get_media_type_string(avctx.codec_type);
        write_str(
            pb,
            &format!(
                "#media_type {i}: {}\n",
                media_type.unwrap_or("(null)")
            ),
        )?;
        write_str(
            pb,
            &format!("#codec_id {i}: {}\n", avcodec_get_name(avctx.codec_id)),
        )?;
        match avctx.codec_type {
            AVMEDIA_TYPE_AUDIO => {
                let buf = describe_channel_layout(&avctx.ch_layout)?;
                write_str(
                    pb,
                    &format!("#sample_rate {i}: {}\n", avctx.sample_rate),
                )?;
                write_str(
                    pb,
                    &format!("#channel_layout_name {i}: {buf}\n"),
                )?;
            }
            AVMEDIA_TYPE_VIDEO => {
                write_str(
                    pb,
                    &format!("#dimensions {i}: {}x{}\n", avctx.width, avctx.height),
                )?;
                write_str(
                    pb,
                    &format!(
                        "#sar {i}: {}/{}\n",
                        st.sample_aspect_ratio.num, st.sample_aspect_ratio.den
                    ),
                )?;
            }
            _ => {}
        }
    }
    Ok(())
}
