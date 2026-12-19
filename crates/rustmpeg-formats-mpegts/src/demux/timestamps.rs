//! Timestamp wrap handling: `wrap_timestamp`, `update_wrap_reference` and
//! `update_timestamps` from `libavformat/demux.c`, plus
//! `av_find_program_from_stream` / `av_find_default_stream_index` from
//! `libavformat/avformat.c` (FFmpeg release/9.1).
//!
//! `mpegts.c` sets `AVStream.pts_wrap_bits` through `avpriv_set_pts_info`
//! (33 for PES timestamps, 60 for the raw PCR demuxer, or the MPEG-4 SL
//! timestamp length); the generic demux layer then unwraps the timestamps of
//! every packet. This port has no `libavformat/demux.c` layer, so the code runs
//! in the demuxer's packet loop exactly where `handle_new_packet` would call
//! `update_timestamps` (before the parser stage).

use rustmpeg_format_core::context::AVFormatContext;
use rustmpeg_util::{av_rescale, AVPacket, AV_NOPTS_VALUE};

use super::*;

/// `AV_PTS_WRAP_ADD_OFFSET` (libavutil/avutil.h).
pub const AV_PTS_WRAP_ADD_OFFSET: i32 = 1;
/// `AV_PTS_WRAP_SUB_OFFSET` (libavutil/avutil.h).
pub const AV_PTS_WRAP_SUB_OFFSET: i32 = 2;

/// `RELATIVE_TS_BASE` (avformat_internal.h).
const RELATIVE_TS_BASE: i64 = i64::MAX - (1 << 48);

/// `is_relative` (avformat_internal.h).
fn is_relative(ts: i64) -> bool {
    ts > RELATIVE_TS_BASE - (1 << 48)
}

impl MpegTsDemuxer {
    /// `wrap_timestamp`.
    fn wrap_timestamp(&self, st: i32, timestamp: i64) -> i64 {
        let si = st as usize;
        let Some(state) = self.stream_states.get(si) else {
            return timestamp;
        };
        let bits = state.pts_wrap_bits;
        if state.pts_wrap_behavior != AV_PTS_WRAP_IGNORE
            && bits < 64
            && state.pts_wrap_reference != AV_NOPTS_VALUE
            && timestamp != AV_NOPTS_VALUE
        {
            let wrap = (1u64 << bits) as i64;
            if state.pts_wrap_behavior == AV_PTS_WRAP_ADD_OFFSET
                && timestamp < state.pts_wrap_reference
            {
                return timestamp.wrapping_add(wrap);
            } else if state.pts_wrap_behavior == AV_PTS_WRAP_SUB_OFFSET
                && timestamp >= state.pts_wrap_reference
            {
                return timestamp.wrapping_sub(wrap);
            }
        }
        timestamp
    }

    /// `av_find_program_from_stream`: first program (in list order, starting
    /// after `last`) whose stream index list contains `s`.
    fn find_program_from_stream(&self, last: Option<usize>, s: i32) -> Option<usize> {
        let mut last = last;
        for i in 0..self.av_programs.len() {
            if Some(i) == last {
                last = None;
            } else if last.is_none() && self.av_programs[i].stream_indexes.contains(&s) {
                return Some(i);
            }
        }
        None
    }

    /// `av_find_default_stream_index`.
    fn find_default_stream_index(ctx: &AVFormatContext) -> i32 {
        if ctx.streams.is_empty() {
            return -1;
        }
        let mut best_stream = 0i32;
        let mut best_score = i32::MIN;
        for (i, st) in ctx.streams.iter().enumerate() {
            let mut score = 0i32;
            if st.codecpar.codec_type == AVMEDIA_TYPE_VIDEO {
                if st.disposition & rustmpeg_format_core::context::disposition::ATTACHED_PIC != 0 {
                    score -= 400;
                }
                if st.codecpar.width != 0 && st.codecpar.height != 0 {
                    score += 50;
                }
                score += 25;
            }
            if st.codecpar.codec_type == AVMEDIA_TYPE_AUDIO && st.codecpar.sample_rate != 0 {
                score += 50;
            }
            if st.codec_info_nb_frames != 0 {
                score += 12;
            }
            if st.discard != AVDISCARD_ALL {
                score += 200;
            }
            if score > best_score {
                best_score = score;
                best_stream = i as i32;
            }
        }
        best_stream
    }

    /// `update_wrap_reference`. Returns true when the reference was newly
    /// established (the C function returns 1 exactly in that case).
    fn update_wrap_reference(
        &mut self,
        ctx: &mut AVFormatContext,
        stream_index: i32,
        pkt: &AVPacket,
    ) -> bool {
        let si = stream_index as usize;
        if si >= self.stream_states.len() {
            return false;
        }
        let mut reference = pkt.dts;
        if reference == AV_NOPTS_VALUE {
            reference = pkt.pts;
        }
        if self.stream_states[si].pts_wrap_reference != AV_NOPTS_VALUE
            || self.stream_states[si].pts_wrap_bits >= 63
            || reference == AV_NOPTS_VALUE
            || !self.correct_ts_overflow
        {
            return false;
        }
        let wrap_bits = self.stream_states[si].pts_wrap_bits;
        reference &= (1i64 << wrap_bits) - 1;

        let tb = ctx.streams[si].time_base;
        let rescale_60s = av_rescale(60, i64::from(tb.den), i64::from(tb.num));
        // reference time stamp should be 60 s before first time stamp
        let mut pts_wrap_reference = reference.wrapping_sub(rescale_60s);
        // if first time stamp is not more than 1/8 and 60s before the wrap
        // point, subtract rather than add wrap offset.
        // `1LL << st->pts_wrap_bits-3` is a 64-bit shift: mask the count to
        // 0..63 like the generated x86 shift instruction (pts_wrap_bits == 0
        // is the avformat_new_stream default and reaches this path in C).
        let wrap = 1i64 << wrap_bits;
        let eighth = 1i64.wrapping_shl(((wrap_bits - 3) & 63) as u32);
        let mut pts_wrap_behavior = if reference < wrap.wrapping_sub(eighth)
            || reference < wrap.wrapping_sub(rescale_60s)
        {
            AV_PTS_WRAP_ADD_OFFSET
        } else {
            AV_PTS_WRAP_SUB_OFFSET
        };

        let first_program = self.find_program_from_stream(None, stream_index);
        if first_program.is_none() {
            let default_stream_index = Self::find_default_stream_index(ctx);
            if default_stream_index < 0 {
                return false;
            }
            let (default_reference, default_behavior) = {
                let default_sti = &self.stream_states[default_stream_index as usize];
                (default_sti.pts_wrap_reference, default_sti.pts_wrap_behavior)
            };
            if default_reference == AV_NOPTS_VALUE {
                for i in 0..ctx.streams.len() {
                    if self.find_program_from_stream(None, i as i32).is_some() {
                        continue;
                    }
                    let sti = &mut self.stream_states[i];
                    sti.pts_wrap_reference = pts_wrap_reference;
                    sti.pts_wrap_behavior = pts_wrap_behavior;
                }
            } else {
                let sti = &mut self.stream_states[si];
                sti.pts_wrap_reference = default_reference;
                sti.pts_wrap_behavior = default_behavior;
            }
        } else {
            let mut program = first_program;
            while let Some(pi) = program {
                if self.av_programs[pi].pts_wrap_reference != AV_NOPTS_VALUE {
                    pts_wrap_reference = self.av_programs[pi].pts_wrap_reference;
                    pts_wrap_behavior = self.av_programs[pi].pts_wrap_behavior;
                    break;
                }
                program = self.find_program_from_stream(program, stream_index);
            }

            // update every program with differing pts_wrap_reference
            let mut program = first_program;
            while let Some(pi) = program {
                if self.av_programs[pi].pts_wrap_reference != pts_wrap_reference {
                    let indexes = self.av_programs[pi].stream_indexes.clone();
                    for i in indexes {
                        if i >= 0 && (i as usize) < self.stream_states.len() {
                            let sti = &mut self.stream_states[i as usize];
                            sti.pts_wrap_reference = pts_wrap_reference;
                            sti.pts_wrap_behavior = pts_wrap_behavior;
                        }
                    }
                    self.av_programs[pi].pts_wrap_reference = pts_wrap_reference;
                    self.av_programs[pi].pts_wrap_behavior = pts_wrap_behavior;
                }
                program = self.find_program_from_stream(program, stream_index);
            }
        }
        true
    }

    /// `update_timestamps`: unwrap the packet timestamps once the stream's
    /// wrap reference is known.
    pub(super) fn update_timestamps(&mut self, ctx: &mut AVFormatContext, pkt: &mut AVPacket) {
        let st = pkt.stream_index;
        if st < 0 || st as usize >= self.stream_states.len() {
            return;
        }
        let changed = self.update_wrap_reference(ctx, st, pkt);
        if changed && self.stream_states[st as usize].pts_wrap_behavior == AV_PTS_WRAP_SUB_OFFSET {
            // correct first time stamps to negative values.
            // `first_dts`/`cur_dts` are demux.c bookkeeping that this port
            // does not track (they are AV_NOPTS_VALUE when the reference is
            // first established for a stream).
            let start_time = ctx.streams[st as usize].start_time;
            if !is_relative(start_time) {
                ctx.streams[st as usize].start_time = self.wrap_timestamp(st, start_time);
            }
        }
        pkt.dts = self.wrap_timestamp(st, pkt.dts);
        pkt.pts = self.wrap_timestamp(st, pkt.pts);
    }
}
