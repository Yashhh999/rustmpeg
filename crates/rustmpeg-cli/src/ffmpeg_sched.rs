/*
 * Inter-thread scheduling/synchronization.
 * Copyright (c) 2023 Anton Khirnov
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

//! Port of `fftools/ffmpeg_sched.h` / `ffmpeg_sched.c` from FFmpeg release/9.1.
//!
//! C original: master scheduler that owns the transcoding DAG (demuxers,
//! decoders, filtergraphs, encoders, muxers) and mediates inter-component
//! packet/frame flow with per-node thread queues and sync queues.
//!
//! ## Differences / limits
//!
//! * No `unsafe`, no pthreads, no atomics, no `AVThreadMessageQueue`.
//!   The Rust port is a single-threaded cooperative scheduler/state machine
//!   that preserves the public node graph, the add/connect/send/receive API
//!   shape, EOF propagation, and basic queueing semantics.
//! * `SchThreadFunc` callbacks and thread startup (`sch_start`/`sch_stop`/
//!   `sch_wait`) are represented as state transitions; actual component
//!   threads are not spawned here.
//! * The pre-mux buffering, sync-queue integration, and heartbeat logic are
//!   modeled as data/state but not driven by background threads.
//! * This is a structural/literal API port meant to make the scheduler's
//!   contracts explicit in Rust; full runtime parity with ffmpeg_sched.c's
//!   multi-threaded orchestration remains a follow-up.

use std::collections::VecDeque;

use rustmpeg_util::error::AVERROR_EOF;

const AVERROR_EAGAIN: i32 = averror(11);
use rustmpeg_util::{averror, AVFrame, AVPacket, AV_NOPTS_VALUE, AVRational};

pub const AVERROR_EINVAL: i32 = averror(22);
pub const AVERROR_ENOMEM: i32 = averror(12);

/// `SCHEDULE_TOLERANCE` (100 ms).
pub const SCHEDULE_TOLERANCE: i64 = 100 * 1000;

/// `enum QueueType` (ffmpeg_sched.c).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QueueType {
    Packets,
    Frames,
}

/// `enum SchedulerNodeType` (ffmpeg_sched.h).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SchedulerNodeType {
    #[default]
    None = 0,
    Demux,
    Mux,
    Dec,
    Enc,
    FilterIn,
    FilterOut,
}

/// `SchedulerNode` (ffmpeg_sched.h).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SchedulerNode {
    pub type_: SchedulerNodeType,
    pub idx: usize,
    pub idx_stream: usize,
}

pub fn sch_dstream(file: usize, stream: usize) -> SchedulerNode {
    SchedulerNode { type_: SchedulerNodeType::Demux, idx: file, idx_stream: stream }
}
pub fn sch_mstream(file: usize, stream: usize) -> SchedulerNode {
    SchedulerNode { type_: SchedulerNodeType::Mux, idx: file, idx_stream: stream }
}
pub fn sch_dec_in(decoder: usize) -> SchedulerNode {
    SchedulerNode { type_: SchedulerNodeType::Dec, idx: decoder, idx_stream: 0 }
}
pub fn sch_dec_out(decoder: usize, out_idx: usize) -> SchedulerNode {
    SchedulerNode { type_: SchedulerNodeType::Dec, idx: decoder, idx_stream: out_idx }
}
pub fn sch_enc(encoder: usize) -> SchedulerNode {
    SchedulerNode { type_: SchedulerNodeType::Enc, idx: encoder, idx_stream: 0 }
}
pub fn sch_filter_in(filter: usize, input: usize) -> SchedulerNode {
    SchedulerNode { type_: SchedulerNodeType::FilterIn, idx: filter, idx_stream: input }
}
pub fn sch_filter_out(filter: usize, output: usize) -> SchedulerNode {
    SchedulerNode { type_: SchedulerNodeType::FilterOut, idx: filter, idx_stream: output }
}

/// `DEFAULT_PACKET_THREAD_QUEUE_SIZE`.
pub const DEFAULT_PACKET_THREAD_QUEUE_SIZE: usize = 2;
/// `DEFAULT_FRAME_THREAD_QUEUE_SIZE`.
pub const DEFAULT_FRAME_THREAD_QUEUE_SIZE: usize = 2;

/// `enum DemuxSendFlags`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DemuxSendFlags {
    StreamcopyEof = 1 << 0,
}

#[derive(Debug, Clone, Default)]
pub struct SchDemuxStream {
    pub dst: Vec<SchedulerNode>,
    pub dst_finished: Vec<bool>,
}

#[derive(Debug, Clone, Default)]
pub struct SchDemux {
    pub streams: Vec<SchDemuxStream>,
    pub task_exited: bool,
    pub send_pkt: Option<AVPacket>,
}

#[derive(Debug, Clone, Default)]
pub struct SchDecOutput {
    pub dst: Vec<SchedulerNode>,
    pub dst_finished: Vec<bool>,
}

#[derive(Debug, Clone, Default)]
pub struct SchDec {
    pub src: SchedulerNode,
    pub outputs: Vec<SchDecOutput>,
    pub queue: VecDeque<AVPacket>,
    pub expect_end_ts: bool,
    pub send_frame: Option<AVFrame>,
    pub in_finished: bool,
}

#[derive(Debug, Clone, Default)]
pub struct SchEnc {
    pub src: SchedulerNode,
    pub dst: Vec<SchedulerNode>,
    pub dst_finished: Vec<bool>,
    /// [sq_idx, enc_idx_in_sq]
    pub sq_idx: [i32; 2],
    pub opened: bool,
    pub queue: VecDeque<AVFrame>,
    pub in_finished: bool,
    pub send_pkt: Option<AVPacket>,
}

#[derive(Debug, Clone, Default)]
pub struct PreMuxQueue {
    pub fifo: VecDeque<AVPacket>,
    pub max_packets: i32,
    pub data_size: usize,
    pub data_threshold: usize,
}

#[derive(Debug, Clone, Default)]
pub struct SchMuxStream {
    pub src: SchedulerNode,
    pub sub_heartbeat_dst: Vec<usize>,
    pub pre_mux_queue: PreMuxQueue,
    pub init_eof: bool,
    pub last_dts: i64,
    pub source_finished: bool,
}

#[derive(Debug, Clone, Default)]
pub struct SchMux {
    pub streams: Vec<SchMuxStream>,
    pub nb_streams_ready: usize,
    pub sdp_auto: bool,
    pub thread_queue_size: usize,
}

#[derive(Debug, Clone, Default)]
pub struct SchFilterIn {
    pub src: SchedulerNode,
    pub queue: VecDeque<AVFrame>,
    pub eof: bool,
    pub choked: bool,
}

#[derive(Debug, Clone, Default)]
pub struct SchFilterOut {
    pub dst: SchedulerNode,
    pub dst_finished: bool,
}

#[derive(Debug, Clone, Default)]
pub struct SchFilterGraph {
    pub inputs: Vec<SchFilterIn>,
    pub outputs: Vec<SchFilterOut>,
}

/// `Scheduler` (ffmpeg_sched.c) - simplified safe state model.
#[derive(Debug, Default)]
pub struct Scheduler {
    pub demux: Vec<SchDemux>,
    pub dec: Vec<SchDec>,
    pub enc: Vec<SchEnc>,
    pub mux: Vec<SchMux>,
    pub filters: Vec<Option<SchFilterGraph>>,
    pub sdp_filename: Option<String>,
    pub started: bool,
    pub stop_requested: bool,
}

impl Scheduler {
    /// `sch_alloc()`.
    pub fn sch_alloc() -> Self {
        Self::default()
    }

    /// `sch_free()`.
    pub fn sch_free(&mut self) {
        *self = Self::default();
    }

    /// `sch_start()`.
    pub fn sch_start(&mut self) -> i32 {
        self.started = true;
        0
    }

    /// `sch_stop()`.
    pub fn sch_stop(&mut self, _finish_ts: &mut i64) -> i32 {
        self.stop_requested = true;
        0
    }

    /// `sch_wait()`.
    pub fn sch_wait(&mut self, _timeout_us: u64, _transcode_ts: &mut i64) -> i32 {
        // Single-threaded port: report finished when stop requested.
        if self.stop_requested { 1 } else { 0 }
    }

    /// `sch_add_demux()`.
    pub fn sch_add_demux(&mut self) -> i32 {
        let idx = self.demux.len();
        self.demux.push(SchDemux::default());
        idx as i32
    }

    /// `sch_add_demux_stream()`.
    pub fn sch_add_demux_stream(&mut self, demux_idx: usize) -> i32 {
        let Some(d) = self.demux.get_mut(demux_idx) else { return AVERROR_EINVAL; };
        let idx = d.streams.len();
        d.streams.push(SchDemuxStream::default());
        idx as i32
    }

    /// `sch_add_dec()`.
    pub fn sch_add_dec(&mut self, send_end_ts: bool) -> i32 {
        let idx = self.dec.len();
        self.dec.push(SchDec {
            expect_end_ts: send_end_ts,
            outputs: vec![SchDecOutput::default()],
            ..Default::default()
        });
        idx as i32
    }

    /// `sch_add_dec_output()`.
    pub fn sch_add_dec_output(&mut self, dec_idx: usize) -> i32 {
        let Some(d) = self.dec.get_mut(dec_idx) else { return AVERROR_EINVAL; };
        let idx = d.outputs.len();
        d.outputs.push(SchDecOutput::default());
        idx as i32
    }

    /// `sch_add_filtergraph()`.
    pub fn sch_add_filtergraph(&mut self, nb_inputs: usize, nb_outputs: usize) -> i32 {
        let idx = self.filters.len();
        let mut fg = SchFilterGraph::default();
        fg.inputs.resize_with(nb_inputs, SchFilterIn::default);
        fg.outputs.resize_with(nb_outputs, SchFilterOut::default);
        self.filters.push(Some(fg));
        idx as i32
    }

    /// `sch_remove_filtergraph()`.
    pub fn sch_remove_filtergraph(&mut self, idx: usize) {
        if let Some(slot) = self.filters.get_mut(idx) {
            *slot = None;
        }
    }

    /// `sch_add_mux()`.
    pub fn sch_add_mux(&mut self, sdp_auto: bool, thread_queue_size: usize) -> i32 {
        let idx = self.mux.len();
        self.mux.push(SchMux {
            sdp_auto,
            thread_queue_size: if thread_queue_size == 0 { DEFAULT_PACKET_THREAD_QUEUE_SIZE } else { thread_queue_size },
            ..Default::default()
        });
        idx as i32
    }

    /// `sch_add_mux_stream()`.
    pub fn sch_add_mux_stream(&mut self, mux_idx: usize) -> i32 {
        let Some(m) = self.mux.get_mut(mux_idx) else { return AVERROR_EINVAL; };
        let idx = m.streams.len();
        m.streams.push(SchMuxStream {
            last_dts: AV_NOPTS_VALUE,
            ..Default::default()
        });
        idx as i32
    }

    /// `sch_mux_stream_buffering()`.
    pub fn sch_mux_stream_buffering(&mut self, mux_idx: usize, stream_idx: usize, data_threshold: usize, max_packets: i32) {
        if let Some(m) = self.mux.get_mut(mux_idx) {
            if let Some(s) = m.streams.get_mut(stream_idx) {
                s.pre_mux_queue.data_threshold = data_threshold;
                s.pre_mux_queue.max_packets = max_packets;
            }
        }
    }

    /// `sch_mux_stream_ready()`.
    pub fn sch_mux_stream_ready(&mut self, mux_idx: usize, _stream_idx: usize) -> i32 {
        let Some(m) = self.mux.get_mut(mux_idx) else { return AVERROR_EINVAL; };
        m.nb_streams_ready += 1;
        0
    }

    /// `sch_sdp_filename()`.
    pub fn sch_sdp_filename(&mut self, sdp_filename: &str) -> i32 {
        self.sdp_filename = Some(sdp_filename.to_string());
        0
    }

    /// `sch_add_enc()`.
    pub fn sch_add_enc(&mut self) -> i32 {
        let idx = self.enc.len();
        self.enc.push(SchEnc {
            sq_idx: [-1, -1],
            ..Default::default()
        });
        idx as i32
    }

    /// `sch_add_sq_enc()` (simplified: returns index, no real SyncQueue object here).
    pub fn sch_add_sq_enc(&mut self, _buf_size_us: u64) -> i32 {
        // In full C this creates a SchSyncQueue; here we just return a synthetic index.
        0
    }

    pub fn sch_sq_add_enc(&mut self, _sq_idx: usize, _enc_idx: usize, _limiting: bool, _max_frames: u64) -> i32 {
        0
    }

    /// `sch_connect()`.
    pub fn sch_connect(&mut self, src: SchedulerNode, dst: SchedulerNode) -> i32 {
        match (src.type_, dst.type_) {
            (SchedulerNodeType::Demux, SchedulerNodeType::Dec) => {
                let Some(d) = self.demux.get_mut(src.idx) else { return AVERROR_EINVAL; };
                let Some(st) = d.streams.get_mut(src.idx_stream) else { return AVERROR_EINVAL; };
                st.dst.push(dst);
                st.dst_finished.push(false);
                if let Some(dec) = self.dec.get_mut(dst.idx) {
                    dec.src = src;
                }
            }
            (SchedulerNodeType::Demux, SchedulerNodeType::Mux) => {
                let Some(d) = self.demux.get_mut(src.idx) else { return AVERROR_EINVAL; };
                let Some(st) = d.streams.get_mut(src.idx_stream) else { return AVERROR_EINVAL; };
                st.dst.push(dst);
                st.dst_finished.push(false);
                if let Some(m) = self.mux.get_mut(dst.idx) {
                    if let Some(ms) = m.streams.get_mut(dst.idx_stream) { ms.src = src; }
                }
            }
            (SchedulerNodeType::Dec, SchedulerNodeType::FilterIn) => {
                let Some(dec) = self.dec.get_mut(src.idx) else { return AVERROR_EINVAL; };
                let out = if src.idx_stream < dec.outputs.len() { src.idx_stream } else { 0 };
                dec.outputs[out].dst.push(dst);
                dec.outputs[out].dst_finished.push(false);
                if let Some(Some(fg)) = self.filters.get_mut(dst.idx) {
                    if let Some(inp) = fg.inputs.get_mut(dst.idx_stream) { inp.src = src; }
                }
            }
            (SchedulerNodeType::Dec, SchedulerNodeType::Enc) => {
                let Some(dec) = self.dec.get_mut(src.idx) else { return AVERROR_EINVAL; };
                let out = if src.idx_stream < dec.outputs.len() { src.idx_stream } else { 0 };
                dec.outputs[out].dst.push(dst);
                dec.outputs[out].dst_finished.push(false);
                if let Some(enc) = self.enc.get_mut(dst.idx) { enc.src = src; }
            }
            (SchedulerNodeType::FilterOut, SchedulerNodeType::Enc) => {
                let Some(Some(fg)) = self.filters.get_mut(src.idx) else { return AVERROR_EINVAL; };
                let Some(out) = fg.outputs.get_mut(src.idx_stream) else { return AVERROR_EINVAL; };
                out.dst = dst;
                if let Some(enc) = self.enc.get_mut(dst.idx) { enc.src = src; }
            }
            (SchedulerNodeType::Enc, SchedulerNodeType::Mux) => {
                let Some(enc) = self.enc.get_mut(src.idx) else { return AVERROR_EINVAL; };
                enc.dst.push(dst);
                enc.dst_finished.push(false);
                if let Some(m) = self.mux.get_mut(dst.idx) {
                    if let Some(ms) = m.streams.get_mut(dst.idx_stream) { ms.src = src; }
                }
            }
            (SchedulerNodeType::Enc, SchedulerNodeType::Dec) => {
                let Some(enc) = self.enc.get_mut(src.idx) else { return AVERROR_EINVAL; };
                enc.dst.push(dst);
                enc.dst_finished.push(false);
                if let Some(dec) = self.dec.get_mut(dst.idx) { dec.src = src; }
            }
            _ => return AVERROR_EINVAL,
        }
        0
    }
}

impl Scheduler {
    /// `sch_demux_send()`.
    pub fn sch_demux_send(&mut self, demux_idx: usize, pkt: &mut AVPacket, flags: u32) -> i32 {
        let Some(d) = self.demux.get_mut(demux_idx) else { return AVERROR_EINVAL; };
        let stream_idx = pkt.stream_index;
        // flush/discontinuity marker
        if stream_idx < 0 {
            // propagate empty packet to all decoders
            for st in &mut d.streams {
                for (i, dst) in st.dst.iter().enumerate() {
                    if st.dst_finished.get(i).copied().unwrap_or(false) { continue; }
                    if dst.type_ == SchedulerNodeType::Dec {
                        if let Some(dec) = self.dec.get_mut(dst.idx) {
                            let mut flush = AVPacket::default();
                            flush.stream_index = -1;
                            dec.queue.push_back(flush);
                        }
                    }
                }
            }
            pkt.pts = AV_NOPTS_VALUE;
            pkt.time_base = AVRational::new(1, 1);
            return 0;
        }
        let si = stream_idx as usize;
        let Some(st) = d.streams.get_mut(si) else { return AVERROR_EINVAL; };
        let mut any_active = false;
        let mut all_eof = true;
        for i in 0..st.dst.len() {
            if st.dst_finished[i] { continue; }
            let dst = st.dst[i];
            let is_mux = dst.type_ == SchedulerNodeType::Mux;
            let is_eof = (flags & DemuxSendFlags::StreamcopyEof as u32) != 0 && is_mux;
            if is_eof {
                // mark only mux dst finished
                st.dst_finished[i] = true;
                if let Some(m) = self.mux.get_mut(dst.idx) {
                    if let Some(ms) = m.streams.get_mut(dst.idx_stream) { ms.source_finished = true; }
                }
                continue;
            }
            all_eof = false;
            any_active = true;
            match dst.type_ {
                SchedulerNodeType::Dec => {
                    if let Some(dec) = self.dec.get_mut(dst.idx) {
                        dec.queue.push_back(pkt.clone());
                    }
                }
                SchedulerNodeType::Mux => {
                    if let Some(m) = self.mux.get_mut(dst.idx) {
                        if let Some(ms) = m.streams.get_mut(dst.idx_stream) {
                            ms.pre_mux_queue.data_size += pkt.buf.as_ref().map(|b| b.len()).unwrap_or(0);
                            ms.pre_mux_queue.fifo.push_back(pkt.clone());
                        }
                    }
                }
                _ => {}
            }
        }
        if !any_active && all_eof {
            return AVERROR_EOF;
        }
        // packet consumed
        pkt.buf = None;
        pkt.side_data.clear();
        0
    }

    /// `sch_dec_receive()`.
    pub fn sch_dec_receive(&mut self, dec_idx: usize, pkt: &mut AVPacket) -> i32 {
        let Some(dec) = self.dec.get_mut(dec_idx) else { return AVERROR_EINVAL; };
        if let Some(p) = dec.queue.pop_front() {
            *pkt = p;
            return 0;
        }
        if dec.in_finished {
            return AVERROR_EOF;
        }
        // no packet available now
        AVERROR_EAGAIN
    }

    /// `sch_dec_send()`.
    pub fn sch_dec_send(&mut self, dec_idx: usize, out_idx: usize, frame: &mut AVFrame) -> i32 {
        let Some(dec) = self.dec.get_mut(dec_idx) else { return AVERROR_EINVAL; };
        if out_idx >= dec.outputs.len() { return AVERROR_EINVAL; }
        let mut all_done = true;
        for i in 0..dec.outputs[out_idx].dst.len() {
            if dec.outputs[out_idx].dst_finished[i] { continue; }
            let dst = dec.outputs[out_idx].dst[i];
            all_done = false;
            match dst.type_ {
                SchedulerNodeType::FilterIn => {
                    if let Some(Some(fg)) = self.filters.get_mut(dst.idx) {
                        if let Some(inp) = fg.inputs.get_mut(dst.idx_stream) {
                            inp.queue.push_back(frame.clone());
                        }
                    }
                }
                SchedulerNodeType::Enc => {
                    if let Some(enc) = self.enc.get_mut(dst.idx) {
                        enc.queue.push_back(frame.clone());
                    }
                }
                _ => {}
            }
        }
        *frame = AVFrame::default();
        if all_done { AVERROR_EOF } else { 0 }
    }

    /// `sch_filter_receive()`.
    pub fn sch_filter_receive(&mut self, fg_idx: usize, in_idx: &mut usize, frame: &mut AVFrame) -> i32 {
        let Some(Some(fg)) = self.filters.get_mut(fg_idx) else { return AVERROR_EINVAL; };
        let nb_inputs = fg.inputs.len();
        if *in_idx == nb_inputs {
            return AVERROR_EAGAIN;
        }
        if *in_idx >= nb_inputs { return AVERROR_EINVAL; }
        // prefer requested input, then others
        let mut order: Vec<usize> = Vec::with_capacity(nb_inputs);
        order.push(*in_idx);
        for i in 0..nb_inputs { if i != *in_idx { order.push(i); } }
        for i in order {
            if let Some(f) = fg.inputs[i].queue.pop_front() {
                *in_idx = i;
                *frame = f;
                return 0;
            }
        }
        // EOF if all inputs finished
        if fg.inputs.iter().all(|i| i.eof) {
            return AVERROR_EOF;
        }
        AVERROR_EAGAIN
    }

    /// `sch_filter_receive_finish()`.
    pub fn sch_filter_receive_finish(&mut self, fg_idx: usize, in_idx: usize) {
        if let Some(Some(fg)) = self.filters.get_mut(fg_idx) {
            if let Some(inp) = fg.inputs.get_mut(in_idx) {
                inp.eof = true;
            }
        }
    }

    /// `sch_filter_send()`.
    pub fn sch_filter_send(&mut self, fg_idx: usize, out_idx: usize, frame: Option<&mut AVFrame>) -> i32 {
        let Some(Some(fg)) = self.filters.get_mut(fg_idx) else { return AVERROR_EINVAL; };
        let Some(out) = fg.outputs.get_mut(out_idx) else { return AVERROR_EINVAL; };
        if out.dst_finished { return AVERROR_EOF; }
        let dst = out.dst;
        match frame {
            None => {
                out.dst_finished = true;
                if dst.type_ == SchedulerNodeType::Enc {
                    if let Some(enc) = self.enc.get_mut(dst.idx) { enc.in_finished = true; }
                }
                0
            }
            Some(f) => {
                match dst.type_ {
                    SchedulerNodeType::Enc => {
                        if let Some(enc) = self.enc.get_mut(dst.idx) {
                            enc.queue.push_back(f.clone());
                        }
                    }
                    _ => {}
                }
                *f = AVFrame::default();
                0
            }
        }
    }

    /// `sch_filter_command()`.
    pub fn sch_filter_command(&mut self, _fg_idx: usize, _frame: &mut AVFrame) -> i32 {
        0
    }

    /// `sch_enc_receive()`.
    pub fn sch_enc_receive(&mut self, enc_idx: usize, frame: &mut AVFrame) -> i32 {
        let Some(enc) = self.enc.get_mut(enc_idx) else { return AVERROR_EINVAL; };
        if let Some(f) = enc.queue.pop_front() {
            *frame = f;
            return 0;
        }
        if enc.in_finished {
            return AVERROR_EOF;
        }
        AVERROR_EAGAIN
    }

    /// `sch_enc_send()`.
    pub fn sch_enc_send(&mut self, enc_idx: usize, pkt: &mut AVPacket) -> i32 {
        let Some(enc) = self.enc.get_mut(enc_idx) else { return AVERROR_EINVAL; };
        let mut any = false;
        for i in 0..enc.dst.len() {
            if enc.dst_finished[i] { continue; }
            any = true;
            let dst = enc.dst[i];
            match dst.type_ {
                SchedulerNodeType::Mux => {
                    if let Some(m) = self.mux.get_mut(dst.idx) {
                        if let Some(ms) = m.streams.get_mut(dst.idx_stream) {
                            ms.pre_mux_queue.data_size += pkt.buf.as_ref().map(|b| b.len()).unwrap_or(0);
                            ms.pre_mux_queue.fifo.push_back(pkt.clone());
                        }
                    }
                }
                SchedulerNodeType::Dec => {
                    if let Some(dec) = self.dec.get_mut(dst.idx) {
                        dec.queue.push_back(pkt.clone());
                    }
                }
                _ => {}
            }
        }
        pkt.buf = None;
        pkt.side_data.clear();
        if !any { AVERROR_EOF } else { 0 }
    }

    /// `sch_mux_receive()` (common helper name in C; provide basic dequeue).
    pub fn sch_mux_receive(&mut self, mux_idx: usize, stream_idx: usize, pkt: &mut AVPacket) -> i32 {
        let Some(m) = self.mux.get_mut(mux_idx) else { return AVERROR_EINVAL; };
        let Some(ms) = m.streams.get_mut(stream_idx) else { return AVERROR_EINVAL; };
        if let Some(p) = ms.pre_mux_queue.fifo.pop_front() {
            let sz = p.buf.as_ref().map(|b| b.len()).unwrap_or(0);
            ms.pre_mux_queue.data_size = ms.pre_mux_queue.data_size.saturating_sub(sz);
            *pkt = p;
            return 0;
        }
        if ms.source_finished || ms.init_eof {
            return AVERROR_EOF;
        }
        AVERROR_EAGAIN
    }

    /// `sch_mux_receive_finish()`.
    pub fn sch_mux_receive_finish(&mut self, mux_idx: usize, stream_idx: usize) {
        if let Some(m) = self.mux.get_mut(mux_idx) {
            if let Some(ms) = m.streams.get_mut(stream_idx) {
                ms.source_finished = true;
            }
        }
    }
}
