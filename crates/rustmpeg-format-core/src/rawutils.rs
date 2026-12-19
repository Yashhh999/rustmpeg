//! `libavformat/rawutils.c` -- raw video packet helpers (FFmpeg
//! release/9.1).
//!
//! Ported literally:
//! - [`ff_reshuffle_raw_rgb`]
//! - [`ff_get_packet_palette`]
//!
//! # Documented limits
//!
//! * `AVPALETTE_SIZE`/`AVPALETTE_COUNT` live in libavutil/pixfmt.h, which is
//!   not part of this workspace; they are defined here with their upstream
//!   values (1024 / 256).
//! * `AV_RL32` is `u32::from_le_bytes` (same value, explicit endianness);
//!   the palette side-data `memcpy` is `u32::from_ne_bytes` (native byte
//!   order, exactly like the C byte copy into `uint32_t *`).
//! * `AVFormatContext *s` is only used as an `av_log` context in
//!   [`ff_get_packet_palette`]; the Rust log sink has no per-context object,
//!   so the message text is kept but the context prefix is lost.
//! * `pkt->size` is an `int` in C; the port keeps the `i32` arithmetic
//!   (`size()` is a `usize` cast to `i32`, as the C caller's field is).
//! * On success `*ppkt` is replaced by the new packet. In C the caller still
//!   owns (and must free) the old packet; the Rust assignment releases it.
//! * When `ret == CONTAINS_PAL` but the packet is smaller than a palette the
//!   C code reads out of bounds (undefined behavior); the port's slice index
//!   panics instead. Callers get `CONTAINS_PAL` only from
//!   [`ff_reshuffle_raw_rgb`], which guarantees the size.

use crate::aviobuf::AV_INPUT_BUFFER_PADDING_SIZE;
use crate::context::AVFormatContext;
use crate::errno::EINVAL;
use rustmpeg_codec_core::avcodec::AV_PKT_DATA_PALETTE;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::packet::{
    av_new_packet, av_packet_alloc, av_packet_copy_props, av_packet_get_side_data,
};
use rustmpeg_util::AVPacket;
use rustmpeg_util::error::{AVERROR_INVALIDDATA, averror};
use rustmpeg_util::log::{AV_LOG_ERROR, av_log};

/// `AVPALETTE_SIZE` (libavutil/pixfmt.h).
pub const AVPALETTE_SIZE: usize = 1024;
/// `AVPALETTE_COUNT` (libavutil/pixfmt.h).
pub const AVPALETTE_COUNT: usize = 256;

/// `CONTAINS_PAL` (rawutils.h).
pub const CONTAINS_PAL: i32 = 2;

/// `ff_reshuffle_raw_rgb()`: re-layout the rows of a raw RGB packet to
/// `expected_stride`.
///
/// Returns a negative error code on failure, 0 when no new packet was
/// allocated, 1 when `ppkt` was replaced by a new packet, and
/// `1 + contains_pal` (i.e. [`CONTAINS_PAL`]) when in addition the old
/// packet contained a palette.
pub fn ff_reshuffle_raw_rgb(
    _s: &mut AVFormatContext,
    ppkt: &mut AVPacket,
    par: &AVCodecParameters,
    expected_stride: i32,
) -> i32 {
    let pkt_size = ppkt.size() as i32;
    let bpc: i64 = if par.bits_per_coded_sample != 15 {
        i64::from(par.bits_per_coded_sample)
    } else {
        16
    };
    let min_stride: i64 = (i64::from(par.width) * bpc + 7) >> 3;

    if par.height <= 0
        || min_stride <= 0
        || expected_stride <= 0
        || min_stride > (i64::from(i32::MAX) - 1024) / i64::from(par.height)
        || i64::from(expected_stride)
            > (i64::from(i32::MAX) - AV_INPUT_BUFFER_PADDING_SIZE as i64) / i64::from(par.height)
    {
        return averror(EINVAL);
    }

    let with_pal_size = (min_stride * i64::from(par.height) + 1024) as i32;
    let contains_pal = bpc == 8 && pkt_size == with_pal_size;
    let size = if contains_pal {
        (min_stride * i64::from(par.height)) as i32
    } else {
        pkt_size
    };
    let stride: i32 = size / par.height;
    let padding = expected_stride - expected_stride.min(stride);

    if pkt_size == expected_stride * par.height {
        return 0;
    }
    if size != stride * par.height {
        return 0;
    }

    let mut new_pkt = av_packet_alloc();
    let ret = av_new_packet(&mut new_pkt, expected_stride * par.height);
    if ret < 0 {
        return ret;
    }

    let ret = av_packet_copy_props(&mut new_pkt, ppkt);
    if ret < 0 {
        return ret;
    }

    for y in 0..par.height as usize {
        let n = expected_stride.min(stride) as usize;
        let src_off = y * stride as usize;
        let dst_off = y * expected_stride as usize;
        let dst = new_pkt.make_writable();
        dst[dst_off..dst_off + n].copy_from_slice(&ppkt.data()[src_off..src_off + n]);
        let pad_off = dst_off + expected_stride as usize - padding as usize;
        dst[pad_off..pad_off + padding as usize].fill(0);
    }

    *ppkt = new_pkt;
    1 + i32::from(contains_pal)
}

/// `ff_get_packet_palette()`: retrieve the palette from packet side data or,
/// for raw video (`ret == CONTAINS_PAL`), from the end of the packet data.
///
/// Returns a negative error code, 1 when a palette was found, else 0.
pub fn ff_get_packet_palette(
    _s: &mut AVFormatContext,
    pkt: &AVPacket,
    ret: i32,
    palette: &mut [u32; AVPALETTE_COUNT],
) -> i32 {
    if let Some(side_data) = av_packet_get_side_data(pkt, AV_PKT_DATA_PALETTE as i32) {
        if side_data.len() != AVPALETTE_SIZE {
            av_log(None, AV_LOG_ERROR, "Invalid palette side data\n");
            return AVERROR_INVALIDDATA;
        }
        for (i, slot) in palette.iter_mut().enumerate() {
            *slot = u32::from_ne_bytes(side_data[i * 4..i * 4 + 4].try_into().unwrap());
        }
        return 1;
    }

    if ret == CONTAINS_PAL {
        let data = pkt.data();
        let base = data.len() - AVPALETTE_SIZE;
        for (i, slot) in palette.iter_mut().enumerate() {
            let off = base + i * 4;
            *slot = u32::from_le_bytes(data[off..off + 4].try_into().unwrap());
        }
        return 1;
    }

    0
}
