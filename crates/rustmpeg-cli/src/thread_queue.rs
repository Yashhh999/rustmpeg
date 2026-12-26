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

//! Port of `fftools/thread_queue.c` from FFmpeg release/9.1.
//!
//! The C original multiplexes per-stream frame/packet objects between
//! threads using a mutex, a read condvar and one write condvar per
//! stream over an `AVContainerFifo` + index `AVFifo`.  This clean-room
//! port preserves the observable state machine and API shape:
//!
//! | C                                      | Rust                                      |
//! |----------------------------------------|-------------------------------------------|
//! | `pthread_mutex_t lock`                 | `Mutex<ThreadQueueState<T>>`              |
//! | `pthread_cond_t cond_read/cond_write`  | `Condvar` / `Vec<Condvar>`                |
//! | `AVContainerFifo *fifo` + index fifo   | `VecDeque<(u32, T)>`                      |
//! | `av_frame_unref`/`av_packet_unref`     | drop on overwrite/finish                  |
//! | `AVERROR(EAGAIN/EOF/EINVAL)`           | same negative `i32` codes                 |
//!
//! ## Differences / limits
//!
//! * No `unsafe` and no pthread FFI; Rust `std::sync` primitives are used.
//! * The payload is generic (`T: Send`) rather than `AVFrame*`/`AVPacket*`
//!   void pointers; the two C modes (`THREAD_QUEUE_FRAMES` /
//!   `THREAD_QUEUE_PACKETS`) are represented by [`ThreadQueueType`] and
//!   affect only construction bookkeeping, matching the C field.
//! * Memory allocation failures are reported as `AVERROR(ENOMEM)` where the
//!   C API reports them; Rust OOM aborts are not modelled.

use std::collections::VecDeque;
use std::sync::{Condvar, Mutex};

use rustmpeg_util::{averror, AVERROR_EOF};

pub const AVERROR_EAGAIN: i32 = averror(11);
pub const AVERROR_EINVAL: i32 = averror(22);
pub const AVERROR_ENOMEM: i32 = averror(12);

/// `FINISHED_SEND` / `FINISHED_RECV` (thread_queue.c).
const FINISHED_SEND: i32 = 1 << 0;
const FINISHED_RECV: i32 = 1 << 1;

/// `enum ThreadQueueType` (thread_queue.h).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThreadQueueType {
    Frames,
    Packets,
}

/// `enum ThreadQueueFlags` (thread_queue.h).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThreadQueueFlags {
    /// `THREAD_QUEUE_FLAG_NO_BLOCK`.
    NoBlock = 1 << 0,
}

pub const THREAD_QUEUE_FLAG_NO_BLOCK: i32 = ThreadQueueFlags::NoBlock as i32;

#[derive(Debug)]
struct ThreadQueueState<T> {
    /// `fifo` + `fifo_stream_index`: queued (stream_idx, payload).
    fifo: VecDeque<(u32, T)>,
    /// Per-stream queued element count.
    stream_count: Vec<u32>,
    /// Per-stream finished flags.
    finished: Vec<i32>,
    /// Queue is choked: receivers block/return EAGAIN.
    choked: bool,
}

/// Port of `struct ThreadQueue` / `ThreadQueue` (thread_queue.h).
///
/// Generic over the queued payload `T`.  The C original stores `void*`
/// frame/packet objects moved through AVContainerFifo; here ownership of
/// `T` moves through the queue.
#[derive(Debug)]
pub struct ThreadQueue<T: Send> {
    queue_size: usize,
    nb_streams: usize,
    #[allow(dead_code)]
    kind: ThreadQueueType,
    state: Mutex<ThreadQueueState<T>>,
    cond_read: Condvar,
    cond_write: Vec<Condvar>,
}

impl<T: Send> ThreadQueue<T> {
    /// `tq_alloc()`.
    pub fn alloc(
        nb_streams: u32,
        queue_size: usize,
        kind: ThreadQueueType,
    ) -> Result<Self, i32> {
        if queue_size == 0 {
            return Err(AVERROR_EINVAL);
        }
        let nb = nb_streams as usize;
        // C: av_assert0(queue_size); and guards against size overflow.
        let cap = queue_size.checked_mul(nb).ok_or(AVERROR_ENOMEM)?;
        let mut cond_write = Vec::with_capacity(nb);
        for _ in 0..nb {
            cond_write.push(Condvar::new());
        }
        Ok(Self {
            queue_size,
            nb_streams: nb,
            kind,
            state: Mutex::new(ThreadQueueState {
                fifo: VecDeque::with_capacity(cap),
                stream_count: vec![0u32; nb],
                finished: vec![0i32; nb],
                choked: false,
            }),
            cond_read: Condvar::new(),
            cond_write,
        })
    }

    fn can_write_locked(st: &ThreadQueueState<T>, stream_idx: usize, queue_size: usize) -> bool {
        (st.stream_count[stream_idx] as usize) < queue_size
    }

    /// `tq_send()`.
    pub fn send(&self, stream_idx: u32, data: T) -> Result<(), (i32, T)> {
        let idx = stream_idx as usize;
        if idx >= self.nb_streams {
            return Err((AVERROR_EINVAL, data));
        }
        let mut st = match self.state.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };

        if (st.finished[idx] & FINISHED_SEND) != 0 {
            return Err((AVERROR_EINVAL, data));
        }

        while (st.finished[idx] & FINISHED_RECV) == 0
            && !Self::can_write_locked(&st, idx, self.queue_size)
        {
            st = match self.cond_write[idx].wait(st) {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
        }

        if (st.finished[idx] & FINISHED_RECV) != 0 {
            st.finished[idx] |= FINISHED_SEND;
            return Err((AVERROR_EOF, data));
        }

        st.fifo.push_back((stream_idx, data));
        st.stream_count[idx] += 1;
        self.cond_read.notify_all();
        Ok(())
    }

    fn receive_locked(
        &self,
        st: &mut ThreadQueueState<T>,
        stream_idx_out: &mut i32,
    ) -> Result<T, i32> {
        let mut nb_finished: usize = 0;

        if st.choked {
            return Err(AVERROR_EAGAIN);
        }

        while let Some((idx, data)) = st.fifo.pop_front() {
            let i = idx as usize;
            // signal upstream if the fifo is no longer full
            if st.stream_count[i] == self.queue_size as u32 {
                self.cond_write[i].notify_all();
            }
            st.stream_count[i] -= 1;

            if (st.finished[i] & FINISHED_RECV) != 0 {
                // (tq->type == THREAD_QUEUE_FRAMES) ? av_frame_unref : av_packet_unref
                drop(data);
                continue;
            }

            *stream_idx_out = idx as i32;
            return Ok(data);
        }

        for i in 0..self.nb_streams {
            if st.finished[i] == 0 {
                continue;
            }

            /* return EOF to the consumer at most once for each stream */
            if (st.finished[i] & FINISHED_RECV) == 0 {
                st.finished[i] |= FINISHED_RECV;
                *stream_idx_out = i as i32;
                return Err(AVERROR_EOF);
            }

            nb_finished += 1;
        }

        if nb_finished == self.nb_streams {
            Err(AVERROR_EOF)
        } else {
            Err(AVERROR_EAGAIN)
        }
    }

    /// `tq_receive()`.
    ///
    /// On success returns `(stream_idx, data)`. On error returns
    /// `(err, stream_idx)` where `stream_idx` is `-1` for queue-level EOF /
    /// EAGAIN and a stream index for per-stream EOF, matching the C API.
    pub fn receive(&self, flags: i32) -> (Result<T, i32>, i32) {
        let mut stream_idx: i32 = -1;
        let mut st = match self.state.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };

        loop {
            let ret = self.receive_locked(&mut st, &mut stream_idx);

            match ret {
                Err(e) if e == AVERROR_EAGAIN && (flags & THREAD_QUEUE_FLAG_NO_BLOCK) == 0 => {
                    st = match self.cond_read.wait(st) {
                        Ok(g) => g,
                        Err(p) => p.into_inner(),
                    };
                    continue;
                }
                other => return (other, stream_idx),
            }
        }
    }

    /// `tq_send_finish()`.
    pub fn send_finish(&self, stream_idx: u32) {
        let idx = stream_idx as usize;
        assert!(idx < self.nb_streams);
        let mut st = match self.state.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };

        /* mark the stream as send-finished;
         * next time the consumer thread tries to read this stream it will get
         * an EOF and recv-finished flag will be set */
        st.finished[idx] |= FINISHED_SEND;
        st.choked = false;
        self.cond_read.notify_all();
    }

    /// `tq_receive_finish()`.
    pub fn receive_finish(&self, stream_idx: u32) {
        let idx = stream_idx as usize;
        assert!(idx < self.nb_streams);
        let mut st = match self.state.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };

        /* mark the stream as recv-finished;
         * next time the producer thread tries to send for this stream, it will
         * get an EOF and send-finished flag will be set */
        st.finished[idx] |= FINISHED_RECV;
        self.cond_write[idx].notify_all();
    }

    /// `tq_choke()`.
    pub fn choke(&self, choked: bool) {
        let mut st = match self.state.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };

        let prev_choked = st.choked;
        st.choked = choked;
        if choked != prev_choked {
            self.cond_read.notify_all();
        }
    }
}

/// Convenience free helper mirroring `tq_free(ThreadQueue **tq)`.
pub fn tq_free<T: Send>(tq: &mut Option<ThreadQueue<T>>) {
    *tq = None;
}
