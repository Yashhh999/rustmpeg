/*
 * Copyright (c) 2014 Tim Walker <tdskywalker@gmail.com>
 *
 * This file is part of FFmpeg.
 *
 * FFmpeg is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * FFmpeg is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with FFmpeg; if not, write to the Free Software
 * Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA
 */

//! `libavformat/hevc.c` -- HEVC muxer helpers (FFmpeg release/9.1).
//!
//! Ported literally:
//! - [`ff_hevc_annexb2mp4`], [`ff_hevc_annexb2mp4_buf`]
//!
//! # Rust model
//!
//! * `AVIOContext *pb` is `&mut AVIOContext<O>`; the C `avio_open_dyn_buf` /
//!   `avio_close_dyn_buf` pair is [`crate::aviobuf::avio_open_dyn_buf`] /
//!   [`crate::aviobuf::avio_close_dyn_buf`].
//! * `ff_hevc_annexb2mp4_buf(buf_in, &buf_out, &size, filter_ps, ps_count)`
//!   keeps the C out-parameters: `buf_out` is `&mut Option<Vec<u8>>` and
//!   `size` is the in/out `int *`.
//! * `logctx`-taking hvcc APIs are not ported (see limits).
//!
//! # Documented skips / limits
//!
//! * `ff_isom_write_hvcc` / `ff_isom_write_lhvc` and the HVCC/LHVCC
//!   configuration-record parser/writer (`hvcc_*`, `write_configuration_record`)
//!   are not ported in this pass: they require the full VPS/SPS/PPS/SEI parse
//!   and are large; the annexb2mp4 helpers are the self-contained subset.
//! * `av_log` messages.
//! * `ffio_free_dyn_buf` on the failure path is Rust drop (the dyn buffer is
//!   dropped).
//! * `av_malloc` failure (`AVERROR(ENOMEM)`) is not modellable (`Vec` aborts
//!   on OOM).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::similar_names
)]

use rustmpeg_util::intreadwrite::av_rb32;

use crate::aviobuf::{AVIOContext, avio_close_dyn_buf, avio_open_dyn_buf};
use crate::nal::{ff_nal_parse_units, ff_nal_parse_units_buf};

// HEVC NAL unit types used by annexb2mp4 (libavcodec/hevc/hevc.h).
pub const HEVC_NAL_VPS: u8 = 32;
pub const HEVC_NAL_SPS: u8 = 33;
pub const HEVC_NAL_PPS: u8 = 34;

/// `ff_hevc_annexb2mp4()`: write Annex B HEVC NAL units as MP4
/// length-prefixed NAL units.
///
/// Returns the number of bytes written (>=0) or a negative AVERROR.
pub fn ff_hevc_annexb2mp4<O>(
    pb: &mut AVIOContext<O>,
    buf_in: &[u8],
    mut size: i32,
    filter_ps: bool,
    ps_count: Option<&mut i32>,
) -> i32 {
    let mut num_ps: i32 = 0;
    let mut ret: i32 = 0;

    if !filter_ps {
        ret = ff_nal_parse_units(pb, &buf_in[..(size as usize).min(buf_in.len())]);
        if let Some(ps_count) = ps_count {
            *ps_count = num_ps;
        }
        return ret;
    }

    let (out_size, start) = ff_nal_parse_units_buf(&buf_in[..(size as usize).min(buf_in.len())]);
    if out_size < 0 {
        if let Some(ps_count) = ps_count {
            *ps_count = num_ps;
        }
        return out_size;
    }
    size = out_size;

    let mut pos: usize = 0;
    let end = size as usize;
    while end.saturating_sub(pos) > 4 {
        let len = (i64::from(av_rb32(&start[pos..]))).min((end - pos - 4) as i64) as u32;
        let nal_type = (start[pos + 4] >> 1) & 0x3f;

        pos += 4;

        match nal_type {
            HEVC_NAL_VPS | HEVC_NAL_SPS | HEVC_NAL_PPS => {
                num_ps += 1;
            }
            _ => {
                ret += 4 + len as i32;
                pb.avio_wb32(len);
                pb.avio_write(&start[pos..pos + len as usize]);
            }
        }

        pos += len as usize;
    }

    if let Some(ps_count) = ps_count {
        *ps_count = num_ps;
    }
    ret
}

/// `ff_hevc_annexb2mp4_buf()`: convert Annex B HEVC to MP4 format into a new
/// buffer.
///
/// On success returns 0, sets `*buf_out` and updates `*size` to the output
/// size. On failure returns a negative AVERROR.
pub fn ff_hevc_annexb2mp4_buf(
    buf_in: &[u8],
    buf_out: &mut Option<Vec<u8>>,
    size: &mut i32,
    filter_ps: bool,
    ps_count: Option<&mut i32>,
) -> i32 {
    let mut pb = avio_open_dyn_buf();
    let ret = ff_hevc_annexb2mp4(&mut pb, buf_in, *size, filter_ps, ps_count);
    if ret < 0 {
        // ffio_free_dyn_buf(&pb) in C; drop in Rust.
        let _ = avio_close_dyn_buf(pb);
        return ret;
    }
    let (out_size, out) = avio_close_dyn_buf(pb);
    *size = out_size;
    *buf_out = Some(out);
    0
}
