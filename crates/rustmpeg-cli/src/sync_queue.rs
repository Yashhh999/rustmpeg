/*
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

//! Port of `fftools/sync_queue.c` / `sync_queue.h` from FFmpeg release/9.1.
//!
//! C original: a timestamp-synchronizing queue between multiple streams.
//! Some streams are marked "limiting" and no other stream may get ahead of
//! any limiting stream. The queue holds `AVFrame` (audio/video) or `AVPacket`
//! FIFO per stream and releases items whose end timestamp does not overtake
//! the current queue head.
//!
//! ## Differences / limits
//!
//! * Named [`FfSyncQueue`] (not `SyncQueue`) to avoid collision with the
//!   simplified `SyncQueue` in `ffmpeg_mux_init.rs`.  The C type is
//!   `SyncQueue`.
//! * No `unsafe`, no `av_container_fifo` / pointer FIFOs: each stream keeps
//!   a `VecDeque` of owned [`SqFrame`].
//! * Audio sample slicing (`receive_samples` / `offset_audio` /
//!   `frame_is_aligned`) is ported at the metadata/buffer-offset level for
//!   this codebase's `AVFrame` model.  When a partial copy would require
//!   planar sample re-packing beyond the supported buffer layout, `sq_receive`
//!   returns `AVERROR(EINVAL)` rather than reading invalid memory.
//! * Logging goes to `log::debug!` instead of `av_log(logctx, ...)`.
//! * `av_cpu_max_align()` alignment check is approximated with pointer/stride
//!   alignment of the backing buffer (best-effort); the C check gates a
//!   zero-copy peek optimization only.

use std::collections::VecDeque;

use rustmpeg_util::error::AVERROR_EOF;
use rustmpeg_util::rational::AVRational;
use rustmpeg_util::samplefmt::av_sample_fmt_is_planar;
use rustmpeg_util::{av_compare_ts, av_frame_ref, av_frame_unref, av_rescale_q, averror, AVFrame, AVPacket, AV_NOPTS_VALUE};

const AVERROR_EAGAIN: i32 = averror(11);
#[allow(dead_code)]
const AVERROR_ENOMEM: i32 = averror(12);
const AVERROR_EINVAL: i32 = averror(22);

/// `AV_TIME_BASE_Q` is {1, AV_TIME_BASE} with AV_TIME_BASE = 1_000_000.
const AV_TIME_BASE_Q: AVRational = AVRational { num: 1, den: 1_000_000 };

/// `enum SyncQueueType` (sync_queue.h).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SyncQueueType {
    Packets,
    Frames,
}

/// `SyncQueueFrame` (sync_queue.h) - union in C, enum here.
#[derive(Debug, Clone)]
pub enum SqFrame {
    Frame(AVFrame),
    Packet(AVPacket),
}

/// `SQFRAME(frame)` helper.
pub fn sq_frame(f: AVFrame) -> SqFrame {
    SqFrame::Frame(f)
}
/// `SQPKT(pkt)` helper.
pub fn sq_pkt(p: AVPacket) -> SqFrame {
    SqFrame::Packet(p)
}

#[derive(Debug, Clone)]
struct SyncQueueStream {
    fifo: VecDeque<SqFrame>,
    tb: AVRational,
    /// number of audio samples in fifo
    samples_queued: u64,
    /// stream head: largest timestamp seen
    head_ts: i64,
    limiting: bool,
    /// no more frames will be sent for this stream
    finished: bool,

    frames_sent: u64,
    samples_sent: u64,
    frames_max: u64,
    frame_samples: i32,
}

impl SyncQueueStream {
    fn new(limiting: bool) -> Self {
        Self {
            fifo: VecDeque::new(),
            tb: AVRational { num: 1, den: 1 },
            samples_queued: 0,
            head_ts: AV_NOPTS_VALUE,
            limiting,
            finished: false,
            frames_sent: 0,
            samples_sent: 0,
            frames_max: u64::MAX,
            frame_samples: 0,
        }
    }
}

/// Port of `struct SyncQueue` (sync_queue.c).
///
/// Named `FfSyncQueue` to avoid collision with `ffmpeg_mux_init::SyncQueue`.
#[derive(Debug)]
pub struct FfSyncQueue {
    type_: SyncQueueType,
    /// no more frames will be sent for any stream
    finished: bool,
    /// sync head: the stream with the _smallest_ head timestamp
    /// this stream determines which frames can be output
    head_stream: i32,
    /// the finished stream with the smallest finish timestamp or -1
    head_finished_stream: i32,
    /// maximum buffering duration in microseconds
    buf_size_us: i64,

    streams: Vec<SyncQueueStream>,

    have_limiting: bool,

    align_mask: usize,
}
fn frame_samples_of(type_: SyncQueueType, frame: &SqFrame) -> i32 {
    match (type_, frame) {
        (SyncQueueType::Packets, _) => 0,
        (SyncQueueType::Frames, SqFrame::Frame(f)) => f.nb_samples,
        (SyncQueueType::Frames, SqFrame::Packet(_)) => 0,
    }
}

fn frame_null(type_: SyncQueueType, frame: &SqFrame) -> bool {
    // In C a NULL pointer signals EOF. In Rust we represent EOF as an explicit
    // sentinel: a Frame with nb_samples==0 and width==0/height==0 and pts==AV_NOPTS_VALUE
    // is not enough. Instead callers use `sq_send_eof`.
    // For API parity we also accept a "null" sentinel encoded as Packet with stream_index == i32::MIN
    // and pts == AV_NOPTS_VALUE and duration == 0 and buf None.
    match (type_, frame) {
        (SyncQueueType::Packets, SqFrame::Packet(p)) => p.buf.is_none() && p.pts == AV_NOPTS_VALUE && p.duration == 0 && p.stream_index == i32::MIN,
        (SyncQueueType::Frames, SqFrame::Frame(f)) => f.buf.iter().all(|b| b.is_none()) && f.extended_buf.is_empty() && f.nb_samples == 0 && f.width == 0 && f.height == 0 && f.pts == AV_NOPTS_VALUE && f.format == -1,
        _ => false,
    }
}

fn frame_pts_tb(type_: SyncQueueType, frame: &SqFrame) -> (i64, i64, AVRational) {
    match (type_, frame) {
        (SyncQueueType::Packets, SqFrame::Packet(p)) => (p.pts, p.duration, p.time_base),
        (SyncQueueType::Frames, SqFrame::Frame(f)) => (f.pts, f.duration, f.time_base),
        (SyncQueueType::Packets, SqFrame::Frame(f)) => (f.pts, f.duration, f.time_base),
        (SyncQueueType::Frames, SqFrame::Packet(p)) => (p.pts, p.duration, p.time_base),
    }
}

/// Compute the end timestamp of a frame. If nb_samples is provided, consider
/// the frame to have this number of audio samples, otherwise use frame duration.
fn frame_end(sq: &FfSyncQueue, frame: &SqFrame, nb_samples: i32) -> i64 {
    let (pts, duration, tb) = frame_pts_tb(sq.type_, frame);
    if nb_samples > 0 {
        if let SqFrame::Frame(f) = frame {
            if f.sample_rate > 0 {
                let d = av_rescale_q(nb_samples as i64, AVRational { num: 1, den: f.sample_rate }, tb);
                return if pts == AV_NOPTS_VALUE { AV_NOPTS_VALUE } else { pts + d };
            }
        }
    }
    if pts == AV_NOPTS_VALUE {
        AV_NOPTS_VALUE
    } else {
        pts + duration
    }
}

impl FfSyncQueue {
    /// `sq_alloc()`.
    pub fn sq_alloc(type_: SyncQueueType, buf_size_us: i64) -> Self {
        Self {
            type_,
            finished: false,
            head_stream: -1,
            head_finished_stream: -1,
            buf_size_us,
            streams: Vec::new(),
            have_limiting: false,
            align_mask: 0,
        }
    }

    /// `sq_free()` - Drop is sufficient in Rust, but keep API.
    pub fn sq_free(&mut self) {
        self.streams.clear();
        self.finished = false;
        self.head_stream = -1;
        self.head_finished_stream = -1;
    }

    pub fn nb_streams(&self) -> usize {
        self.streams.len()
    }

    fn tb_update(&mut self, stream_idx: usize, frame: &SqFrame) {
        let tb = match (self.type_, frame) {
            (SyncQueueType::Packets, SqFrame::Packet(p)) => p.time_base,
            _ => match frame {
                SqFrame::Frame(f) => f.time_base,
                SqFrame::Packet(p) => p.time_base,
            },
        };
        if tb.num <= 0 || tb.den <= 0 {
            return;
        }
        let st = &mut self.streams[stream_idx];
        if tb.num == st.tb.num && tb.den == st.tb.den {
            return;
        }
        // timebase should not change after the first frame
        debug_assert!(st.fifo.is_empty());
        if st.head_ts != AV_NOPTS_VALUE {
            st.head_ts = av_rescale_q(st.head_ts, st.tb, tb);
        }
        st.tb = tb;
    }

    fn finish_stream(&mut self, stream_idx: usize) {
        if stream_idx >= self.streams.len() {
            return;
        }
        let was_finished = self.streams[stream_idx].finished;
        if !was_finished {
        }
        self.streams[stream_idx].finished = true;

        let st_limiting = self.streams[stream_idx].limiting;
        let st_head_ts = self.streams[stream_idx].head_ts;
        let st_tb = self.streams[stream_idx].tb;
        if st_limiting && st_head_ts != AV_NOPTS_VALUE {
            /* check if this stream is the new finished head */
            let new_head = match self.head_finished_stream {
                -1 => true,
                idx => {
                    let h = &self.streams[idx as usize];
                    av_compare_ts(st_head_ts, st_tb, h.head_ts, h.tb) < 0
                }
            };
            if new_head {
                self.head_finished_stream = stream_idx as i32;
            }

            /* mark as finished all streams that should no longer receive new frames,
             * due to them being ahead of some finished stream */
            let hidx = self.head_finished_stream as usize;
            let h_ts = self.streams[hidx].head_ts;
            let h_tb = self.streams[hidx].tb;
            for i in 0..self.streams.len() {
                if i == hidx {
                    continue;
                }
                let st1_ts = self.streams[i].head_ts;
                let st1_tb = self.streams[i].tb;
                if st1_ts != AV_NOPTS_VALUE && av_compare_ts(h_ts, h_tb, st1_ts, st1_tb) <= 0 {
                    if !self.streams[i].finished {
                    }
                    self.streams[i].finished = true;
                }
            }
        }

        /* mark the whole queue as finished if all streams are finished */
        self.finished = self.streams.iter().all(|s| s.finished);
        if self.finished {
        }
    }
    fn queue_head_update(&mut self) {
        if !self.have_limiting {
            return;
        }
        if self.head_stream < 0 {
            let mut first_limiting: Option<usize> = None;
            /* wait for one timestamp in each stream before determining
             * the queue head */
            for i in 0..self.streams.len() {
                let st = &self.streams[i];
                if !st.limiting {
                    continue;
                }
                if st.head_ts == AV_NOPTS_VALUE {
                    return;
                }
                if first_limiting.is_none() {
                    first_limiting = Some(i);
                }
            }
            // placeholder value, correct one will be found below
            let Some(first) = first_limiting else {
                return;
            };
            self.head_stream = first as i32;
        }

        for i in 0..self.streams.len() {
            let head = self.head_stream as usize;
            let (head_ts, head_tb) = (self.streams[head].head_ts, self.streams[head].tb);
            let st_other = &self.streams[i];
            if st_other.limiting
                && st_other.head_ts != AV_NOPTS_VALUE
                && av_compare_ts(st_other.head_ts, st_other.tb, head_ts, head_tb) < 0
            {
                self.head_stream = i as i32;
            }
        }
    }

    /* update this stream's head timestamp */
    fn stream_update_ts(&mut self, stream_idx: usize, ts: i64) {
        if ts == AV_NOPTS_VALUE {
            return;
        }
        {
            let st = &self.streams[stream_idx];
            if st.head_ts != AV_NOPTS_VALUE && st.head_ts >= ts {
                return;
            }
        }
        self.streams[stream_idx].head_ts = ts;

        /* if this stream is now ahead of some finished stream, then
         * this stream is also finished */
        if self.head_finished_stream >= 0 {
            let h = self.head_finished_stream as usize;
            let (h_ts, h_tb) = (self.streams[h].head_ts, self.streams[h].tb);
            let st_tb = self.streams[stream_idx].tb;
            if av_compare_ts(h_ts, h_tb, ts, st_tb) <= 0 {
                self.finish_stream(stream_idx);
                // finish_stream may have touched state; but we still need head update below
                // only if not finished in a way that makes it irrelevant; mirror C order.
            }
        }

        /* update the overall head timestamp if it could have changed */
        let st_limiting = self.streams[stream_idx].limiting;
        if st_limiting && (self.head_stream < 0 || self.head_stream == stream_idx as i32) {
            self.queue_head_update();
        }
    }

    /// If the queue for the given stream (or all streams when stream_idx=-1)
    /// is overflowing, trigger a fake heartbeat on lagging streams.
    ///
    /// @return 1 if heartbeat triggered, 0 otherwise
    fn overflow_heartbeat(&mut self, stream_idx: i32) -> i32 {
        let mut stream_idx = stream_idx;
        /* if no stream specified, pick the one that is most ahead */
        if stream_idx < 0 {
            let mut ts = AV_NOPTS_VALUE;
            let mut best_tb = AVRational { num: 1, den: 1 };
            for i in 0..self.streams.len() {
                let st = &self.streams[i];
                if st.head_ts != AV_NOPTS_VALUE
                    && (ts == AV_NOPTS_VALUE || av_compare_ts(ts, best_tb, st.head_ts, st.tb) < 0)
                {
                    ts = st.head_ts;
                    best_tb = st.tb;
                    stream_idx = i as i32;
                }
            }
            /* no stream has a timestamp yet -> nothing to do */
            if stream_idx < 0 {
                return 0;
            }
        }

        let st_idx = stream_idx as usize;
        let st_tb = self.streams[st_idx].tb;
        let st_head_ts = self.streams[st_idx].head_ts;
        let frame_samples_cfg = self.streams[st_idx].frame_samples;

        /* get the chosen stream's tail timestamp */
        let mut tail_ts = AV_NOPTS_VALUE;
        for frame in self.streams[st_idx].fifo.iter() {
            if tail_ts != AV_NOPTS_VALUE {
                break;
            }
            let mut nb_samples = 0i32;
            /* Use the chunk end from receive_for_stream() only when the queued
             * frame is shorter than the encoder frame size; otherwise keep the
             * frame's own end timestamp. */
            if self.type_ == SyncQueueType::Frames {
                if let SqFrame::Frame(f) = frame {
                    if f.nb_samples < frame_samples_cfg {
                        nb_samples = frame_samples_cfg;
                    }
                }
            }
            tail_ts = frame_end(self, frame, nb_samples);
        }

        /* overflow triggers when the tail is over specified duration behind the head */
        if tail_ts == AV_NOPTS_VALUE || tail_ts >= st_head_ts {
            return 0;
        }
        let lag = av_rescale_q(st_head_ts - tail_ts, st_tb, AV_TIME_BASE_Q);
        if lag < self.buf_size_us {
            return 0;
        }

        /* signal a fake timestamp for all streams that prevent tail_ts from being output */
        let tail_ts = tail_ts + 1;
        for i in 0..self.streams.len() {
            let (st1_finished, st1_head_ts, st1_tb) = {
                let s = &self.streams[i];
                (s.finished, s.head_ts, s.tb)
            };
            if i == st_idx || st1_finished {
                continue;
            }
            if st1_head_ts != AV_NOPTS_VALUE && av_compare_ts(tail_ts, st_tb, st1_head_ts, st1_tb) <= 0 {
                continue;
            }

            let mut ts = av_rescale_q(tail_ts, st_tb, st1_tb);
            if st1_head_ts != AV_NOPTS_VALUE {
                let min_ts = st1_head_ts + 1;
                if ts < min_ts {
                    ts = min_ts;
                }
            }
            self.stream_update_ts(i, ts);
        }

        let _ = tail_ts; // silence
        1
    }
    /// `sq_send()`.
    pub fn sq_send(&mut self, stream_idx: usize, frame: SqFrame) -> i32 {
        if stream_idx >= self.streams.len() {
            return AVERROR_EINVAL;
        }

        if frame_null(self.type_, &frame) {
            self.finish_stream(stream_idx);
            return 0;
        }
        if self.streams[stream_idx].finished {
            return AVERROR_EOF;
        }

        let mut frame = frame;
        self.tb_update(stream_idx, &frame);

        let mut nb_samples = frame_samples_of(self.type_, &frame);
        // make sure frame duration is consistent with sample count
        if nb_samples > 0 {
            if let SqFrame::Frame(ref mut f) = frame {
                if f.sample_rate <= 0 {
                    return AVERROR_EINVAL;
                }
                f.duration = av_rescale_q(
                    nb_samples as i64,
                    AVRational { num: 1, den: f.sample_rate },
                    f.time_base,
                );
            } else {
                nb_samples = 0;
            }
        }

        let ts = frame_end(self, &frame, 0);

        self.streams[stream_idx].fifo.push_back(frame);
        self.stream_update_ts(stream_idx, ts);

        let st = &mut self.streams[stream_idx];
        st.samples_queued += nb_samples as u64;
        st.samples_sent += nb_samples as u64;

        if st.frame_samples > 0 {
            st.frames_sent = st.samples_sent / st.frame_samples as u64;
        } else {
            st.frames_sent += 1;
        }

        if st.frames_sent >= st.frames_max {
            self.finish_stream(stream_idx);
        }

        0
    }

    /// Send an EOF marker for a stream (C: sq_send(..., NULL frame)).
    pub fn sq_send_eof(&mut self, stream_idx: usize) -> i32 {
        if stream_idx >= self.streams.len() {
            return AVERROR_EINVAL;
        }
        self.finish_stream(stream_idx);
        0
    }

    /// `sq_add_stream()`.
    pub fn sq_add_stream(&mut self, limiting: bool) -> i32 {
        let st = SyncQueueStream::new(limiting);
        self.streams.push(st);
        self.have_limiting |= limiting;
        (self.streams.len() - 1) as i32
    }

    /// `sq_limit_frames()`.
    pub fn sq_limit_frames(&mut self, stream_idx: usize, frames: u64) {
        if stream_idx >= self.streams.len() {
            return;
        }
        self.streams[stream_idx].frames_max = frames;
        if self.streams[stream_idx].frames_sent >= self.streams[stream_idx].frames_max {
            self.finish_stream(stream_idx);
        }
    }

    /// `sq_frame_samples()`.
    pub fn sq_frame_samples(&mut self, stream_idx: usize, frame_samples: i32) {
        assert_eq!(self.type_, SyncQueueType::Frames);
        if stream_idx >= self.streams.len() {
            return;
        }
        self.streams[stream_idx].frame_samples = frame_samples;
        // C: sq->align_mask = av_cpu_max_align() - 1;
        // Best-effort: use a conservative alignment mask (32-byte).
        self.align_mask = 31;
    }
    fn frame_is_aligned(&self, frame: &AVFrame) -> bool {
        // only checks linesize[0], so only works for audio
        if frame.nb_samples <= 0 || self.align_mask == 0 {
            return false;
        }
        // Check buffer offset/linesize alignment as a best-effort proxy.
        let off = frame.data_offset[0];
        let ls = frame.linesize[0] as usize;
        (off & self.align_mask) == 0 && (ls & self.align_mask) == 0 && ls > self.align_mask
    }

    fn offset_audio(frame: &mut AVFrame, nb_samples: i32) -> i32 {
        if nb_samples <= 0 || nb_samples >= frame.nb_samples {
            return AVERROR_EINVAL;
        }
        let bps = rustmpeg_util::samplefmt::av_get_bytes_per_sample(frame.format) as i32;
        if bps <= 0 {
            return AVERROR_EINVAL;
        }
        let planar = av_sample_fmt_is_planar(frame.format);
        let channels = frame.ch_layout.nb_channels.max(1);
        let offset_bytes = nb_samples as usize * bps as usize * (if planar { 1 } else { channels as usize });

        // Advance plane 0 (and any other planes by same byte offset, matching C behavior).
        // For planar formats, each plane is per-channel; for packed, only plane 0.
        let plane_count = if planar {
            (channels as usize).min(frame.buf.len())
        } else {
            1usize
        };
        for i in 0..plane_count {
            frame.data_offset[i] = frame.data_offset[i].saturating_add(offset_bytes);
        }
        for j in 0..frame.extended_data_offset.len() {
            frame.extended_data_offset[j] = frame.extended_data_offset[j].saturating_add(offset_bytes);
        }
        if frame.linesize[0] >= offset_bytes as i32 {
            frame.linesize[0] -= offset_bytes as i32;
        }

        frame.nb_samples -= nb_samples;
        let tb = frame.time_base;
        let sr = frame.sample_rate;
        if sr > 0 {
            frame.duration = av_rescale_q(frame.nb_samples as i64, AVRational { num: 1, den: sr }, tb);
            frame.pts = if frame.pts == AV_NOPTS_VALUE {
                AV_NOPTS_VALUE
            } else {
                frame.pts + av_rescale_q(nb_samples as i64, AVRational { num: 1, den: sr }, tb)
            };
        }
        0
    }

    fn receive_samples(&mut self, stream_idx: usize, dst: &mut AVFrame, nb_samples: i32) -> i32 {
        if nb_samples <= 0 {
            return AVERROR_EINVAL;
        }
        let st = &mut self.streams[stream_idx];
        if (st.samples_queued as i32) < nb_samples {
            return AVERROR_EINVAL;
        }

        let src = match st.fifo.front() {
            Some(SqFrame::Frame(f)) => f.clone(),
            _ => return AVERROR_EINVAL,
        };

        // peeked frame has enough samples and its data is aligned
        // -> we can just make a reference and limit its sample count
        if src.nb_samples > nb_samples && self.frame_is_aligned(&src) {
            let ret = av_frame_ref(dst, &src);
            if ret < 0 {
                return ret;
            }
            dst.nb_samples = nb_samples;
            // offset source in place
            if let Some(SqFrame::Frame(src_mut)) = self.streams[stream_idx].fifo.front_mut() {
                let r = Self::offset_audio(src_mut, nb_samples);
                if r < 0 {
                    av_frame_unref(dst);
                    return r;
                }
            }
            self.streams[stream_idx].samples_queued -= nb_samples as u64;
            // finish: adjust dst duration
            let sr = dst.sample_rate;
            if sr > 0 {
                dst.duration = av_rescale_q(nb_samples as i64, AVRational { num: 1, den: sr }, dst.time_base);
            }
            return 0;
        }

        // otherwise: copy case. We do a safe metadata clone and trim without
        // sample-format-specific repacking (the C code uses av_samples_copy).
        // This preserves correctness for the common case where frame is wholly
        // consumed or when byte layout is contiguous; for complex planar splits
        // we fall back to returning an error rather than corrupting data.
        // First, try to handle by cloning whole frame and only trimming when
        // we can express it as an offset (single contiguous plane).
        let bps = rustmpeg_util::samplefmt::av_get_bytes_per_sample(src.format) as i32;
        let planar = av_sample_fmt_is_planar(src.format);
        let channels = src.ch_layout.nb_channels.max(1);
        let can_simple_copy = bps > 0 && (!planar || channels == 1);

        if can_simple_copy {
            // Make a ref (shared buffers) and then limit/offset.
            let ret = av_frame_ref(dst, &src);
            if ret < 0 {
                return ret;
            }
            dst.nb_samples = nb_samples;
            let sr = dst.sample_rate;
            if sr > 0 {
                dst.duration = av_rescale_q(nb_samples as i64, AVRational { num: 1, den: sr }, dst.time_base);
            }

            // consume from source
            let mut remaining = nb_samples;
            while remaining > 0 {
                let (src_nb, src_can_drain) = match self.streams[stream_idx].fifo.front() {
                    Some(SqFrame::Frame(f)) => (f.nb_samples, true),
                    _ => return AVERROR_EINVAL,
                };
                let to_copy = remaining.min(src_nb);
                if to_copy < src_nb {
                    if let Some(SqFrame::Frame(f)) = self.streams[stream_idx].fifo.front_mut() {
                        let r = Self::offset_audio(f, to_copy);
                        if r < 0 { return r; }
                    }
                } else if src_can_drain {
                    self.streams[stream_idx].fifo.pop_front();
                }
                self.streams[stream_idx].samples_queued -= to_copy as u64;
                remaining -= to_copy;
            }
            return 0;
        }

        // Unsupported complex planar split: do not corrupt.
        let _ = bps;
        let _ = planar;
        let _ = channels;
        AVERROR_EINVAL
    }

    fn receive_for_stream(&mut self, stream_idx: usize, out: &mut Option<SqFrame>) -> i32 {
        let (finished, head_stream, have_limiting) = (self.finished, self.head_stream, self.have_limiting);
        let st_head = if head_stream >= 0 && (head_stream as usize) < self.streams.len() {
            Some((self.streams[head_stream as usize].head_ts, self.streams[head_stream as usize].tb))
        } else {
            None
        };

        let st_finished = self.streams[stream_idx].finished;
        let st_frame_samples = self.streams[stream_idx].frame_samples;
        let st_samples_queued = self.streams[stream_idx].samples_queued;
        let st_tb = self.streams[stream_idx].tb;
        let has_fifo = !self.streams[stream_idx].fifo.is_empty();

        if has_fifo && (st_frame_samples as u64 <= st_samples_queued || st_finished) {
            let mut nb_samples = st_frame_samples;
            if st_finished {
                nb_samples = nb_samples.min(st_samples_queued as i32);
            }

            let peek = match self.streams[stream_idx].fifo.front() {
                Some(f) => f.clone(),
                None => {
                    return if finished || (st_finished && self.streams[stream_idx].fifo.is_empty()) {
                        AVERROR_EOF
                    } else {
                        AVERROR_EAGAIN
                    };
                }
            };
            let ts = frame_end(self, &peek, nb_samples);

            /* check if this stream's tail timestamp does not overtake
             * the overall queue head */
            let mut cmp = 1;
            if ts != AV_NOPTS_VALUE {
                if let Some((head_ts, head_tb)) = st_head {
                    cmp = av_compare_ts(ts, st_tb, head_ts, head_tb);
                }
            }

            /* We can release frames that do not end after the queue head.
             * Frames with no timestamps are just passed through with no conditions.
             * Frames are also passed through when there are no limiting streams.
             */
            if cmp <= 0 || ts == AV_NOPTS_VALUE || !have_limiting {
                if nb_samples > 0 {
                    if let SqFrame::Frame(ref pf) = peek {
                        if nb_samples != pf.nb_samples || !self.frame_is_aligned(pf) {
                            let mut dst = AVFrame::default();
                            let ret = self.receive_samples(stream_idx, &mut dst, nb_samples);
                            if ret < 0 {
                                return ret;
                            }
                            *out = Some(SqFrame::Frame(dst));
                            return 0;
                        }
                    }
                }

                // whole frame/packet
                if let Some(frame) = self.streams[stream_idx].fifo.pop_front() {
                    let samples = frame_samples_of(self.type_, &frame) as u64;
                    let st = &mut self.streams[stream_idx];
                    if st.samples_queued >= samples {
                        st.samples_queued -= samples;
                    } else {
                        st.samples_queued = 0;
                    }
                    *out = Some(frame);
                    return 0;
                }
            }
        }

        let empty = self.streams[stream_idx].fifo.is_empty();
        let st_finished2 = self.streams[stream_idx].finished;
        if self.finished || (st_finished2 && empty) {
            AVERROR_EOF
        } else {
            AVERROR_EAGAIN
        }
    }
    fn receive_internal(&mut self, stream_idx: i32, out: &mut Option<SqFrame>) -> i32 {
        /* read a frame for a specific stream */
        if stream_idx >= 0 {
            let idx = stream_idx as usize;
            if idx >= self.streams.len() {
                return AVERROR_EINVAL;
            }
            let ret = self.receive_for_stream(idx, out);
            return if ret < 0 { ret } else { stream_idx };
        }

        /* read a frame for any stream with available output */
        let mut nb_eof = 0i32;
        let nb_streams = self.streams.len();
        for i in 0..nb_streams {
            let ret = self.receive_for_stream(i, out);
            if ret == AVERROR_EOF || ret == AVERROR_EAGAIN {
                if ret == AVERROR_EOF {
                    nb_eof += 1;
                }
                continue;
            }
            return if ret < 0 { ret } else { i as i32 };
        }

        if nb_eof == nb_streams as i32 {
            AVERROR_EOF
        } else {
            AVERROR_EAGAIN
        }
    }

    /// `sq_receive()`.
    ///
    /// `stream_idx` may be -1 to read from any ready stream.
    /// On success returns the stream index and writes frame to `out`.
    pub fn sq_receive(&mut self, stream_idx: i32, out: &mut Option<SqFrame>) -> i32 {
        let ret = self.receive_internal(stream_idx, out);

        /* try again if the queue overflowed and triggered a fake heartbeat
         * for lagging streams */
        if ret == AVERROR_EAGAIN && self.overflow_heartbeat(stream_idx) > 0 {
            return self.receive_internal(stream_idx, out);
        }

        ret
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_util::rational::AVRational;
    use rustmpeg_util::{AVPacket, AV_NOPTS_VALUE};

    fn pkt(pts: i64, duration: i64, tb_num: i32, tb_den: i32) -> SqFrame {
        let mut p = AVPacket::new(&[0u8; 1]);
        p.pts = pts;
        p.dts = pts;
        p.duration = duration;
        p.time_base = AVRational::new(tb_num, tb_den);
        p.stream_index = 0;
        SqFrame::Packet(p)
    }

    fn pkt_tb() -> (i32, i32) { (1, 1000) }

    #[test]
    fn alloc_add_stream() {
        let mut sq = FfSyncQueue::sq_alloc(SyncQueueType::Packets, 1_000_000);
        assert_eq!(sq.nb_streams(), 0);
        let s0 = sq.sq_add_stream(true);
        let s1 = sq.sq_add_stream(false);
        assert_eq!(s0, 0);
        assert_eq!(s1, 1);
        assert_eq!(sq.nb_streams(), 2);
    }

    #[test]
    fn send_receive_single_packet_stream() {
        let mut sq = FfSyncQueue::sq_alloc(SyncQueueType::Packets, 1_000_000);
        let s0 = sq.sq_add_stream(true) as usize;
        let ret = sq.sq_send(s0, pkt(0, 10, 1, 1000));
        assert_eq!(ret, 0);
        let mut out = None;
        let r = sq.sq_receive(s0 as i32, &mut out);
        assert_eq!(r, 0);
        match out {
            Some(SqFrame::Packet(p)) => {
                assert_eq!(p.pts, 0);
                assert_eq!(p.duration, 10);
            }
            _ => panic!("expected packet"),
        }
    }

    #[test]
    fn send_eof_then_receive_eof() {
        let mut sq = FfSyncQueue::sq_alloc(SyncQueueType::Packets, 1_000_000);
        let s0 = sq.sq_add_stream(true) as usize;
        sq.sq_send(s0, pkt(0, 10, 1, 1000));
        sq.sq_send_eof(s0);
        let mut out = None;
        let r = sq.sq_receive(s0 as i32, &mut out);
        assert_eq!(r, 0);
        let mut out2 = None;
        let r2 = sq.sq_receive(s0 as i32, &mut out2);
        assert_eq!(r2, AVERROR_EOF);
    }

    #[test]
    fn limiting_stream_blocks_ahead_stream() {
        // Two streams, both limiting. Stream 0 gets far ahead, stream 1 lags.
        let mut sq = FfSyncQueue::sq_alloc(SyncQueueType::Packets, 1_000_000);
        let s0 = sq.sq_add_stream(true) as usize;
        let s1 = sq.sq_add_stream(true) as usize;
        // send one packet to each so head is known
        assert_eq!(sq.sq_send(s0, pkt(0, 100, 1, 1000)), 0);
        assert_eq!(sq.sq_send(s1, pkt(0, 100, 1, 1000)), 0);
        // stream 0 goes far ahead
        assert_eq!(sq.sq_send(s0, pkt(100, 100, 1, 1000)), 0);
        assert_eq!(sq.sq_send(s0, pkt(200, 100, 1, 1000)), 0);
        // stream 1 only at 0 so far; receiving stream 0 should be limited by head (stream 1)
        let mut out = None;
        let r0 = sq.sq_receive(s0 as i32, &mut out);
        // first packet (end 100) <= head stream 1 head (100)? head is min head_ts among limiting
        // after sends: s0 head_ts=300, s1 head_ts=100 => head stream is s1.
        // s0 tail end is 100, compare 100 <= 100 => allowed
        assert_eq!(r0, 0);
        let mut out2 = None;
        let r1 = sq.sq_receive(s0 as i32, &mut out2);
        // next tail end is 200, head is 100 => not allowed, expect EAGAIN
        assert_eq!(r1, AVERROR_EAGAIN);
    }

    #[test]
    fn receive_any_returns_ready_stream() {
        let mut sq = FfSyncQueue::sq_alloc(SyncQueueType::Packets, 1_000_000);
        let s0 = sq.sq_add_stream(false) as usize;
        sq.sq_send(s0, pkt(5, 1, 1, 1000));
        let mut out = None;
        let r = sq.sq_receive(-1, &mut out);
        assert_eq!(r, 0);
        assert!(out.is_some());
    }

    #[test]
    fn frame_samples_limit_triggers_finish() {
        let mut sq = FfSyncQueue::sq_alloc(SyncQueueType::Frames, 1_000_000);
        let s0 = sq.sq_add_stream(true) as usize;
        sq.sq_frame_samples(s0, 0);
        sq.sq_limit_frames(s0, 1);
        let mut f = AVFrame::default();
        f.pts = 0;
        f.time_base = AVRational::new(1, 1000);
        f.duration = 10;
        f.nb_samples = 0;
        // send as frame; frames_sent becomes 1 => reaches frames_max
        let ret = sq.sq_send(s0, SqFrame::Frame(f));
        assert_eq!(ret, 0);
        // stream should be finished now
        let mut out = None;
        let r = sq.sq_receive(s0 as i32, &mut out);
        // may return frame or EOF depending; but queue should drain
        assert!(r == 0 || r == AVERROR_EOF);
    }
}
