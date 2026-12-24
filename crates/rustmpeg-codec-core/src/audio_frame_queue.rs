//! `libavcodec/audio_frame_queue.c` + `audio_frame_queue.h` - literal port of
//! FFmpeg release/9.1.
//!
//! The queue keeps track of pending audio frames for audio encoders: it maps
//! frame sample counts to packet durations, shifts PTS by the encoder delay
//! and attaches the `AV_PKT_DATA_SKIP_SAMPLES` side data carrying the
//! encoder delay and the trailing discard padding.
//!
//! # Mapping onto the local model
//!
//! * `AVCodecContext *avctx` is a shared reference (`&'a AVCodecContext`),
//!   so the queue reads `sample_rate` and `time_base` from the context like
//!   the C pointer does.
//! * `AudioFrame *frames` plus `unsigned frame_alloc` are modelled as a
//!   `Vec<AudioFrame>` whose length is the allocated element count and a byte
//!   `frame_alloc` with the upstream `av_fast_realloc` growth rule
//!   (`min_size + min_size/16 + 32`, clamped to `av_max_alloc_get()`).
//!   Elements past `frame_count` are retained exactly like the C array, which
//!   matters for the empty-queue stale-PTS path of `ff_af_queue_remove()`.
//! * `av_log()` calls are omitted (the port has no log context); return values
//!   are unchanged.
//!
//! # Documented limits
//!
//! * `ff_af_queue_close()` frees the frame storage and zeroes every integer
//!   field, but the Rust struct must keep a non-null `avctx` reference (C's
//!   `memset(afq, 0, ...)` also clears the pointer).
//! * The C `av_assert0(!afq->frame_count)` and
//!   `av_assert0(afq->remaining_samples == afq->remaining_delay)` aborts are
//!   Rust `assert!`s (panic instead of process abort).
//!
//! # Traps
//!
//! * `ff_af_queue_remove()` reads `frames[0].pts` whenever
//!   `frame_count || frame_alloc` - even with `frame_count == 0` - so after
//!   draining a queue the stale PTS of the old first slot is still used for
//!   the next packet, and the empty-queue path advances that stale PTS by the
//!   requested sample count.
//! * When the last frame is partially consumed, the packet duration is the
//!   number of samples actually removed, and the shortfall becomes the
//!   second word (`discard_padding`) of `AV_PKT_DATA_SKIP_SAMPLES` (size 10
//!   bytes); the first word is `min(output_delay, removed_samples)`.
//! * A frame's `AV_FRAME_DATA_SKIP_SAMPLES` entry with `size >= 10` is
//!   honoured only when `0 < discard_padding < nb_samples` (strictly less).
//! * PTS are rescaled with `av_rescale_q(f->pts, avctx->time_base,
//!   {1, sample_rate})` and then shifted by `remaining_delay`; the packet PTS
//!   is `ff_samples_to_time_base()` of the queue's head PTS.

use rustmpeg_util::error::averror;
use rustmpeg_util::frame::{AVFrame, AVPacket};
use rustmpeg_util::intreadwrite::{av_rl32, av_wl32};
use rustmpeg_util::{AV_NOPTS_VALUE, AVRational, av_rescale_q};

use crate::avcodec::AVCodecContext;
use crate::encode::ff_samples_to_time_base;
use crate::packet::av_packet_new_side_data;

/// POSIX `ENOMEM` used by `AVERROR(ENOMEM)`.
const ENOMEM: i32 = 12;

/// `AudioFrame` (`audio_frame_queue.h`): one queued frame's PTS and duration
/// in samples.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AudioFrame {
    /// Presentation timestamp in sample units (or `AV_NOPTS_VALUE`).
    pub pts: i64,
    /// Number of samples represented by this frame.
    pub duration: i32,
}

/// `AudioFrameQueue` (`audio_frame_queue.h`).
pub struct AudioFrameQueue<'a> {
    /// Codec context supplying `sample_rate` and `time_base`.
    pub avctx: &'a AVCodecContext,
    /// Number of leading samples still to be signalled as encoder delay.
    pub output_delay: i32,
    /// Encoder delay to add to the next added frame's duration.
    pub remaining_delay: i32,
    /// Samples represented by the queued frames plus the remaining delay.
    pub remaining_samples: i32,
    /// Backing storage (length = allocated element count, not live count).
    pub frames: Vec<AudioFrame>,
    /// Number of live frames at the front of [`Self::frames`].
    pub frame_count: u32,
    /// Allocated size in bytes, matching C's `unsigned frame_alloc`.
    pub frame_alloc: u32,
}

impl<'a> AudioFrameQueue<'a> {
    /// Zero-initializes the queue and binds it to `avctx` (the C
    /// `AudioFrameQueue afq = { 0 };` before [`ff_af_queue_init`]).
    #[must_use]
    pub fn new(avctx: &'a AVCodecContext) -> Self {
        Self {
            avctx,
            output_delay: 0,
            remaining_delay: 0,
            remaining_samples: 0,
            frames: Vec::new(),
            frame_count: 0,
            frame_alloc: 0,
        }
    }
}

/// `av_fast_realloc()` growth for the `AudioFrame` array.
///
/// Returns `false` when the requested size exceeds the configured
/// `max_alloc_size` (the C code then returns `AVERROR(ENOMEM)`).
fn ensure_capacity(afq: &mut AudioFrameQueue<'_>, min_size: usize) -> bool {
    if min_size <= afq.frame_alloc as usize {
        return true;
    }
    let max_size = rustmpeg_util::av_max_alloc_get().min(u32::MAX as usize);
    if min_size > max_size {
        afq.frame_alloc = 0;
        return false;
    }
    let new_size = max_size.min(
        min_size
            .wrapping_add(min_size / 16)
            .wrapping_add(32)
            .max(min_size),
    );
    let elem_size = std::mem::size_of::<AudioFrame>();
    let elems = new_size / elem_size;
    if elems > afq.frames.len() {
        afq.frames.resize(elems, AudioFrame::default());
    }
    afq.frame_alloc = new_size as u32;
    true
}

/// `ff_af_queue_init()`: record the encoder delay and reset the queue heads.
pub fn ff_af_queue_init<'a>(avctx: &'a AVCodecContext, afq: &mut AudioFrameQueue<'a>) {
    afq.avctx = avctx;
    afq.remaining_delay = avctx.initial_padding;
    afq.remaining_samples = avctx.initial_padding;
    afq.output_delay = avctx.initial_padding;
    afq.frame_count = 0;
}

/// `ff_af_queue_close()`: drop the queued frames and reset the queue.
///
/// The C code logs `"%d frames left in the queue on closing"` at warning
/// level when frames remain; the log is omitted here.
pub fn ff_af_queue_close(afq: &mut AudioFrameQueue<'_>) {
    // if (afq->frame_count) av_log(avctx, AV_LOG_WARNING, ...);
    afq.frames.clear();
    afq.frames.shrink_to_fit();
    afq.output_delay = 0;
    afq.remaining_delay = 0;
    afq.remaining_samples = 0;
    afq.frame_count = 0;
    afq.frame_alloc = 0;
}

/// `ff_af_queue_add()`: append a frame (honouring its `SKIP_SAMPLES` side
/// data) and return `0`, or `AVERROR(ENOMEM)` when the backing array cannot
/// grow.
pub fn ff_af_queue_add(afq: &mut AudioFrameQueue<'_>, f: &AVFrame) -> i32 {
    let elem_size = std::mem::size_of::<AudioFrame>();
    let min_size = elem_size * (afq.frame_count as usize + 1);
    if !ensure_capacity(afq, min_size) {
        return averror(ENOMEM);
    }
    let idx = afq.frame_count as usize;
    let mut nb_samples = f.nb_samples;

    if let Some(sd) = rustmpeg_util::av_frame_get_side_data(
        f,
        rustmpeg_util::frame::frame_side_data::SKIP_SAMPLES,
    ) {
        if sd.size() >= 10 {
            let discard_padding = av_rl32(&sd.data()[4..]) as i32;
            if discard_padding > 0 && discard_padding < nb_samples {
                nb_samples -= discard_padding;
            }
        }
    }

    /* get frame parameters */
    let mut new = AudioFrame {
        pts: AV_NOPTS_VALUE,
        duration: nb_samples,
    };
    new.duration += afq.remaining_delay;
    if f.pts != AV_NOPTS_VALUE {
        new.pts = av_rescale_q(
            f.pts,
            afq.avctx.time_base(),
            AVRational::new(1, afq.avctx.sample_rate()),
        );
        new.pts -= i64::from(afq.remaining_delay);
        if afq.frame_count != 0 && afq.frames[idx - 1].pts >= new.pts {
            // av_log(avctx, AV_LOG_WARNING, "Queue input is backward in time");
        }
    } else {
        new.pts = AV_NOPTS_VALUE;
    }
    afq.frames[idx] = new;
    afq.remaining_delay = 0;

    /* add frame sample count */
    afq.remaining_samples += nb_samples;

    afq.frame_count += 1;

    0
}

/// `ff_af_queue_remove()`: consume `nb_samples` from the queue, writing the
/// packet PTS, duration and `AV_PKT_DATA_SKIP_SAMPLES` side data.
///
/// `pkt` is optional to model the C `AVPacket *pkt == NULL` case.
pub fn ff_af_queue_remove(
    afq: &mut AudioFrameQueue<'_>,
    mut nb_samples: i32,
    mut pkt: Option<&mut AVPacket>,
) -> i32 {
    let mut out_pts = AV_NOPTS_VALUE;
    let frame_size = nb_samples;
    let mut removed_samples = 0;
    let mut i: i32;

    if afq.frame_count != 0 || afq.frame_alloc != 0 {
        if afq.frames[0].pts != AV_NOPTS_VALUE {
            out_pts = afq.frames[0].pts;
        }
    }
    if afq.frame_count == 0 {
        // av_log(avctx, AV_LOG_WARNING, "Trying to remove %d samples, but the queue is empty");
    }
    if let Some(pkt) = pkt.as_deref_mut() {
        pkt.pts = ff_samples_to_time_base(afq.avctx, out_pts);
    }

    i = 0;
    while nb_samples != 0 && (i as u32) < afq.frame_count {
        let idx = i as usize;
        let n = afq.frames[idx].duration.min(nb_samples);
        afq.frames[idx].duration -= n;
        nb_samples -= n;
        removed_samples += n;
        if afq.frames[idx].pts != AV_NOPTS_VALUE {
            afq.frames[idx].pts += i64::from(n);
        }
        i += 1;
    }
    if i != 0 && afq.frames[(i - 1) as usize].duration != 0 {
        i -= 1;
    }
    afq.remaining_samples -= removed_samples;
    let live_after = afq.frame_count as i32 - i;
    for k in 0..live_after.max(0) as usize {
        afq.frames[k] = afq.frames[k + i as usize];
    }
    afq.frame_count -= i as u32;

    if nb_samples != 0 {
        assert!(
            afq.frame_count == 0,
            "ff_af_queue_remove: leftover samples with queued frames"
        );
        assert!(
            afq.remaining_samples == afq.remaining_delay,
            "ff_af_queue_remove: remaining_samples {} != remaining_delay {}",
            afq.remaining_samples,
            afq.remaining_delay
        );
        if !afq.frames.is_empty() && afq.frames[0].pts != AV_NOPTS_VALUE {
            afq.frames[0].pts += i64::from(nb_samples);
        }
        // av_log(avctx, AV_LOG_DEBUG, "Trying to remove %d more samples than there are in the queue");
    }
    if let Some(pkt) = pkt {
        let discard_padding = frame_size - removed_samples;
        pkt.duration = ff_samples_to_time_base(afq.avctx, i64::from(removed_samples));
        if afq.output_delay > 0 || discard_padding > 0 {
            let Some(side_data) =
                av_packet_new_side_data(pkt, crate::avcodec::AV_PKT_DATA_SKIP_SAMPLES as i32, 10)
            else {
                return averror(ENOMEM);
            };
            if afq.output_delay != 0 {
                av_wl32(
                    &mut side_data[0..],
                    afq.output_delay.min(removed_samples) as u32,
                );
                afq.output_delay -= removed_samples;
                afq.output_delay = afq.output_delay.max(0);
            }
            av_wl32(&mut side_data[4..], discard_padding as u32);
        }
    }

    0
}
