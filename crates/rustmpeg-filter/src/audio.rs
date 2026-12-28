//! `libavfilter/audio.c` (FFmpeg release/9.1) — audio buffer allocation
//! helpers and the sample-rate / channel-layout parsers.
//!
//! # Rust model
//!
//! Upstream `AVFilterLink` is a graph-internal object: `audio.c` reaches the
//! per-link frame pool through `ff_link_internal(link)->frame_pool`, the
//! destination pad's `get_buffer.audio` callback through `link->dstpad`, and
//! the channel layout through `link->ch_layout`.  The crate's
//! [`graph::Link`] is a simplified negotiation record (format, sample rate,
//! legacy channel mask) with no graph back-pointers, so this port bundles
//! the audio-relevant link state in [`FilterLinkInternal`]:
//!
//! * `link`       — the crate's negotiated link (`format`, `sample_rate`, ...),
//! * `ch_layout`  — C `AVFilterLink.ch_layout` (the simplified link only
//!                  carries the legacy mask/count),
//! * `frame_pool` — C `FilterLinkInternal.frame_pool`,
//! * `get_buffer_audio` — C `link->dstpad->get_buffer.audio`.
//!
//! The C functions keep their names and argument order; `AVFilterLink *`
//! becomes `&mut FilterLinkInternal` and `void *log_ctx` becomes
//! `Option<&OptObject>` (the crate's `av_log` context).
//!
//! Documented limits:
//! * `av_channel_layout_copy()` cannot fail in Rust (it is a clone); the C
//!   `ENOMEM` path (`av_frame_free()` + `NULL`) is unreachable.
//! * `ff_null_get_audio_buffer()` follows `link->dst->outputs[0]` upstream;
//!   the simplified graph has no back-pointers, so the null filter is
//!   modeled as a pass-through on the same link (a null filter's output link
//!   carries the same negotiated parameters).
//! * `ff_get_audio_buffer()` dispatches to `get_buffer_audio` when set and
//!   falls back to the default handler on `None`, exactly like C.  The
//!   crate's `graph::FilterPad` has no callback field, hence the callback
//!   lives on the link-internal bundle.
//! * Pool buffers are zero-initialized in this crate (C's
//!   `av_buffer_pool_get()` returns uninitialized memory);
//!   `av_samples_set_silence()` writes the used portion of every plane, so
//!   frame contents are identical and only the alignment padding differs.
//! * `av_cpu_max_align()` is CPU-dependent; it only sizes the pool buffers,
//!   never the frame's `linesize` (the pool asks
//!   `av_samples_get_buffer_size()` with `align = 0`).

use crate::graph::{FilterPad, Link, MEDIA_AUDIO};
use rustmpeg_util::framepool::{ff_frame_pool_audio_reinit, ff_frame_pool_get, FFFramePool};
use rustmpeg_util::log::{av_log, AV_LOG_ERROR};
use rustmpeg_util::samplefmt::{
    av_get_bytes_per_sample, av_sample_fmt_is_planar, av_samples_silence_fill,
};
use rustmpeg_util::{
    av_cpu_max_align, av_strtod, AVChannelLayout, AVFrame, AV_CHANNEL_ORDER_NATIVE,
    AV_CHANNEL_ORDER_UNSPEC, OptObject,
};

/// `AVERROR(EINVAL)`.
const EINVAL: i32 = -22;

/// C `AVFrame *(*)(AVFilterLink *link, int nb_samples)`: the destination
/// pad's `get_buffer.audio` callback.
pub type AudioGetBufferFn = fn(&mut FilterLinkInternal, i32) -> Option<AVFrame>;

/// Audio-relevant subset of C `FilterLinkInternal` (avfilter_internal.h).
///
/// C embeds the public `FilterLink l` as the first member and casts
/// `AVFilterLink *` to `FilterLinkInternal *`; Rust keeps the crate's
/// simplified [`Link`] alongside the C link's `ch_layout` and the per-link
/// frame pool.
#[derive(Debug)]
pub struct FilterLinkInternal {
    /// The crate's negotiated link (`format`, `sample_rate`, legacy channel
    /// mask/count, ...).
    pub link: Link,
    /// C `AVFilterLink.ch_layout`.
    pub ch_layout: AVChannelLayout,
    /// C `FilterLinkInternal.frame_pool`.
    pub frame_pool: FFFramePool,
    /// C `link->dstpad->get_buffer.audio` (`None` = default handler).
    pub get_buffer_audio: Option<AudioGetBufferFn>,
}

impl FilterLinkInternal {
    /// Build from a crate link, deriving `ch_layout` from the legacy
    /// `channels`/`channel_layout` fields: a non-zero mask means
    /// `AV_CHANNEL_ORDER_NATIVE`, otherwise `AV_CHANNEL_ORDER_UNSPEC`.
    #[must_use]
    pub fn new(link: Link) -> Self {
        let ch_layout = AVChannelLayout {
            order: if link.channel_layout != 0 {
                AV_CHANNEL_ORDER_NATIVE
            } else {
                AV_CHANNEL_ORDER_UNSPEC
            },
            nb_channels: link.channels,
            mask: link.channel_layout,
            map: Vec::new(),
        };
        Self::with_layout(link, ch_layout)
    }

    /// Build with an explicit C `AVFilterLink.ch_layout`.
    #[must_use]
    pub fn with_layout(link: Link, ch_layout: AVChannelLayout) -> Self {
        Self {
            link,
            ch_layout,
            frame_pool: FFFramePool::default(),
            get_buffer_audio: None,
        }
    }
}

/// `ff_audio_default_filterpad`: a one-entry `AVFilterPad` array whose only
/// entry is named `"default"` and has type `AVMEDIA_TYPE_AUDIO`.
///
/// C exposes the array (`extern const AVFilterPad ff_audio_default_filterpad[1]`);
/// Rust returns the single pad (the crate's `FilterPad` owns its name).
#[must_use]
pub fn ff_audio_default_filterpad() -> FilterPad {
    FilterPad::new("default", MEDIA_AUDIO)
}

/// `ff_null_get_audio_buffer`: get_audio_buffer() handler for filters which
/// simply pass audio along.
///
/// C: `return ff_get_audio_buffer(link->dst->outputs[0], nb_samples);`.
/// The simplified graph has no `dst`/`outputs` back-pointers; a null filter
/// is a pure pass-through, so the output link carries the same parameters
/// and the dispatch happens on this link.
pub fn ff_null_get_audio_buffer(
    li: &mut FilterLinkInternal,
    nb_samples: i32,
) -> Option<AVFrame> {
    ff_get_audio_buffer(li, nb_samples)
}

/// `ff_default_get_audio_buffer`: default handler for get_audio_buffer() for
/// audio inputs.
pub fn ff_default_get_audio_buffer(
    li: &mut FilterLinkInternal,
    nb_samples: i32,
) -> Option<AVFrame> {
    let channels = li.ch_layout.nb_channels;
    let align = av_cpu_max_align() as i32;

    if ff_frame_pool_audio_reinit(
        &mut li.frame_pool,
        channels,
        nb_samples,
        li.link.format,
        align,
    ) < 0
    {
        return None;
    }

    let mut frame = ff_frame_pool_get(&li.frame_pool)?;

    frame.nb_samples = nb_samples;
    if li.ch_layout.order != AV_CHANNEL_ORDER_UNSPEC {
        // C: av_channel_layout_copy(&frame->ch_layout, &link->ch_layout) < 0
        // -> av_frame_free(&frame); return NULL.  Rust's clone cannot fail.
        frame.ch_layout = li.ch_layout.copy();
    }
    frame.sample_rate = li.link.sample_rate;

    av_samples_set_silence(
        &mut frame,
        0,
        nb_samples,
        channels,
        li.link.format,
    );

    Some(frame)
}

/// `ff_get_audio_buffer`: request an audio samples buffer with a specific
/// set of permissions.
pub fn ff_get_audio_buffer(
    li: &mut FilterLinkInternal,
    nb_samples: i32,
) -> Option<AVFrame> {
    let mut ret = None;

    if let Some(get_buffer) = li.get_buffer_audio {
        ret = get_buffer(li, nb_samples);
    }

    if ret.is_none() {
        ret = ff_default_get_audio_buffer(li, nb_samples);
    }

    ret
}

/// `ff_parse_sample_rate`: parse a sample rate.
///
/// C: `av_strtod(arg, &tail)`, then reject when `*tail` is non-NUL,
/// `srate < 1`, `(int)srate != srate` or `srate > INT_MAX`.
pub fn ff_parse_sample_rate(ret: &mut i32, arg: &str, log_ctx: Option<&OptObject>) -> i32 {
    // C strings are NUL-terminated; `av_strtod` stops at the first NUL.
    let arg = arg.split('\0').next().unwrap_or("");
    let mut tail = 0usize;
    let srate = av_strtod(arg, Some(&mut tail));
    if tail != arg.len()
        || srate < 1.0
        || (srate as i32) as f64 != srate
        || srate > i32::MAX as f64
    {
        av_log(
            log_ctx,
            AV_LOG_ERROR,
            &format!("Invalid sample rate '{arg}'\n"),
        );
        return EINVAL;
    }
    *ret = srate as i32;
    0
}

/// `ff_parse_channel_layout`: parse a channel layout or a corresponding
/// integer representation.
///
/// `nret == None` rejects unknown (`AV_CHANNEL_ORDER_UNSPEC`) layouts, like
/// the C `!nret` check.
pub fn ff_parse_channel_layout(
    ret: &mut AVChannelLayout,
    nret: Option<&mut i32>,
    arg: &str,
    log_ctx: Option<&OptObject>,
) -> i32 {
    // C strings are NUL-terminated; `av_channel_layout_from_string` stops at
    // the first NUL.
    let arg = arg.split('\0').next().unwrap_or("");
    let chlayout = match AVChannelLayout::from_string(arg) {
        Ok(l) => l,
        Err(_) => {
            av_log(
                log_ctx,
                AV_LOG_ERROR,
                &format!("Invalid channel layout '{arg}'\n"),
            );
            return EINVAL;
        }
    };

    if chlayout.order == AV_CHANNEL_ORDER_UNSPEC && nret.is_none() {
        av_log(
            log_ctx,
            AV_LOG_ERROR,
            &format!("Unknown channel layout '{arg}' is not supported.\n"),
        );
        return EINVAL;
    }
    *ret = chlayout;
    if let Some(n) = nret {
        *n = ret.nb_channels;
    }

    0
}

/// `av_samples_set_silence(uint8_t * const *audio_data, int offset,
/// int nb_samples, int nb_channels, enum AVSampleFormat sample_fmt)`.
///
/// `audio_data` is the frame's `extended_data`: the first `planes` entries
/// of `data[]` (or the extended array).  The C `memset` writes exactly
/// `nb_samples * block_align` bytes per plane; the alignment padding is
/// left untouched.
fn av_samples_set_silence(
    frame: &mut AVFrame,
    offset: i32,
    nb_samples: i32,
    nb_channels: i32,
    sample_fmt: i32,
) {
    let planar = av_sample_fmt_is_planar(sample_fmt);
    let planes = if planar { nb_channels } else { 1 };
    let block_align = av_get_bytes_per_sample(sample_fmt)
        .wrapping_mul(if planar { 1 } else { nb_channels });
    let data_size = nb_samples.wrapping_mul(block_align);
    let fill_char = av_samples_silence_fill(sample_fmt);
    let offset = offset.wrapping_mul(block_align);

    // C `memset(ptr, c, 0)` is a no-op; avoid borrowing absent planes.
    if data_size == 0 {
        return;
    }

    for i in 0..planes {
        let d = frame.plane_mut(i as usize);
        let start = offset as usize;
        let end = start.wrapping_add(data_size as usize);
        if end <= d.len() {
            for b in &mut d[start..end] {
                *b = fill_char;
            }
        }
    }
}
