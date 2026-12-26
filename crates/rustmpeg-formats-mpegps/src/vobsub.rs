//! VobSub (`.idx`/`.sub`) subtitle demuxer — port of the `vobsub` half of
//! `libavformat/mpeg.c` (release/9.1) plus the `FFDemuxSubtitlesQueue` pieces
//! of `libavformat/subtitles.c` it uses.
//!
//! Ported:
//! - `vobsub_probe` (`# VobSub index file,` prefix → `AVPROBE_SCORE_MAX`)
//! - `vobsub_read_header`: `.IDX`→`.SUB` name derivation, the nested MPEG-PS
//!   input for the `.sub` file, the line parser (`id:`, `timestamp:`,
//!   `alt:`, `delay:`, `langidx:` and the extradata header accumulation),
//!   `langidx` default disposition and per-stream extradata
//! - `vobsub_read_packet`: next-queue selection by PTS, `psize` bound from
//!   the next packet position (or the file size), and reassembly of the
//!   matching PES payload chunks through `mpegps_read_pes_header`
//! - `vobsub_read_seek` (`read_seek2`), including the multi-stream
//!   `AV_TIME_BASE` rescaling path
//! - `FFDemuxSubtitlesQueue`: [`SubtitleQueue`] (`insert`, `finalize` with
//!   `SUB_SORT_TS_POS`/`SUB_SORT_POS_TS`, `drop_dups`, `read_packet`, `seek`,
//!   `clean`)
//!
//! # Documented limits
//!
//! * `AVOption sub_name` is [`VobSubDemuxer::sub_name`]; `avio_get_str` /
//!   `AVBPrint` map to `String`.
//! * `av_assert0()` aborts in C; Rust uses `debug_assert!` plus a defensive
//!   error, so malformed input never panics in release builds.
//! * `qsort()` is not stable; Rust's `sort_by` is. Keys compared by the
//!   vobsub comparators (pos, then pts) are distinct in valid indexes, so
//!   the orders agree there.
//! * `avio_read()` errors while growing the packet follow the C size math
//!   only for non-negative reads; a negative read is surfaced as an error.
//! * Logging (`av_log`) is not reproduced.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::{AvioRead, FileIo};
use rustmpeg_format_core::context::{AV_TIME_BASE_Q, AVFormatContext, InputFormat, disposition};
use rustmpeg_util::{
    AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational, AvRounding, av_rescale_q,
    av_rescale_rnd_raw, pkt_flag,
};

use crate::demux::MpegPsDemuxer;

/// `AVPROBE_SCORE_MAX`.
pub const AVPROBE_SCORE_MAX: i32 = 100;

/// `REF_STRING`.
pub const REF_STRING: &str = "# VobSub index file,";

/// `MAX_LINE_SIZE`.
pub const MAX_LINE_SIZE: usize = 2048;

/// Maximum number of subtitle streams (`FF_ARRAY_ELEMS(vobsub->q)`).
pub const MAX_SUBTITLE_STREAMS: usize = 32;

/// `AVERROR(ENOMEM)`.
const AVERROR_ENOMEM: i32 = -12;
/// `AVERROR(EINVAL)`.
const AVERROR_EINVAL: i32 = -22;
/// `AVERROR(ERANGE)`.
const AVERROR_ERANGE: i32 = -34;
/// `AVERROR(ENOSYS)`.
const AVERROR_ENOSYS: i32 = -38;

/// `AVSEEK_FLAG_BACKWARD` / `AVSEEK_FLAG_BYTE` / `AVSEEK_FLAG_FRAME`.
pub const AVSEEK_FLAG_BACKWARD: i32 = 1;
pub const AVSEEK_FLAG_BYTE: i32 = 2;
pub const AVSEEK_FLAG_FRAME: i32 = 8;

/// `enum sub_sort`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubSort {
    /// `SUB_SORT_TS_POS`: timestamps, then position.
    TsPos,
    /// `SUB_SORT_POS_TS`: position, then timestamps.
    PosTs,
}

/// `FFDIFFSIGN` (libavutil/macros.h).
fn ffdiffsign(a: i64, b: i64) -> i32 {
    i32::from(a > b) - i32::from(a < b)
}

/// Local port of `FFDemuxSubtitlesQueue` (one per subtitle stream).
#[derive(Debug, Clone, Default)]
pub struct SubtitleQueue {
    /// `AVPacket **subs` (`nb_subs == subs.len()`).
    pub subs: Vec<AVPacket>,
    /// Current position for the read packet callback.
    pub current_sub_idx: usize,
    /// Sort method used by [`Self::finalize`].
    pub sort: SubSort,
    /// Keep duplicated subtitle events.
    pub keep_duplicates: bool,
}

impl Default for SubSort {
    fn default() -> Self {
        Self::TsPos
    }
}

impl SubtitleQueue {
    #[must_use]
    pub fn new() -> Self {
        Self {
            subs: Vec::new(),
            current_sub_idx: 0,
            sort: SubSort::TsPos,
            keep_duplicates: false,
        }
    }

    /// `nb_subs`.
    #[must_use]
    pub fn nb_subs(&self) -> usize {
        self.subs.len()
    }

    /// `ff_subtitles_queue_insert`: insert a new event (or merge into the
    /// previous one). Returns the queue index of the packet.
    pub fn insert(&mut self, event: &[u8], merge: bool) -> Option<usize> {
        if merge && !self.subs.is_empty() {
            // merge with previous event
            let idx = self.subs.len() - 1;
            let sub = &mut self.subs[idx];
            let old_len = sub.size();
            let mut data = sub.data().to_vec();
            data.extend_from_slice(event);
            let mut merged = AVPacket::new(&data);
            merged.pts = sub.pts;
            merged.dts = sub.dts;
            merged.flags = sub.flags;
            merged.pos = sub.pos;
            merged.stream_index = sub.stream_index;
            merged.duration = sub.duration;
            merged.time_base = sub.time_base;
            let _ = old_len;
            *sub = merged;
            Some(idx)
        } else {
            // new event
            let mut sub = AVPacket::new(event);
            sub.flags |= pkt_flag::KEY;
            sub.pts = 0;
            sub.dts = 0;
            // av_packet_alloc() leaves pos = -1; vobsub assigns the filepos.
            sub.pos = -1;
            self.subs.push(sub);
            Some(self.subs.len() - 1)
        }
    }

    /// `cmp_pkt_sub_ts_pos`.
    fn cmp_ts_pos(a: &AVPacket, b: &AVPacket) -> std::cmp::Ordering {
        if a.pts == b.pts {
            ffdiffsign(a.pos, b.pos)
        } else {
            ffdiffsign(a.pts, b.pts)
        }
        .cmp(&0)
    }

    /// `cmp_pkt_sub_pos_ts`.
    fn cmp_pos_ts(a: &AVPacket, b: &AVPacket) -> std::cmp::Ordering {
        if a.pos == b.pos {
            if a.pts == b.pts {
                return std::cmp::Ordering::Equal;
            }
            return if a.pts > b.pts {
                std::cmp::Ordering::Greater
            } else {
                std::cmp::Ordering::Less
            };
        }
        if a.pos > b.pos {
            std::cmp::Ordering::Greater
        } else {
            std::cmp::Ordering::Less
        }
    }

    /// `strcmp()` on packet payloads (stops at the first NUL byte).
    fn c_str_eq(a: &[u8], b: &[u8]) -> bool {
        fn z(s: &[u8]) -> &[u8] {
            &s[..s.iter().position(|&c| c == 0).unwrap_or(s.len())]
        }
        z(a) == z(b)
    }

    /// `drop_dups`.
    fn drop_dups(&mut self) {
        let mut drop = 0usize;
        for i in 1..self.subs.len() {
            let last_id = i - 1 - drop;
            let (a, b) = (&self.subs[i], &self.subs[last_id]);
            if a.pts == b.pts
                && a.duration == b.duration
                && a.stream_index == b.stream_index
                && Self::c_str_eq(a.data(), b.data())
            {
                drop += 1;
            } else if drop > 0 {
                self.subs.swap(last_id + 1, i);
            }
        }
        if drop > 0 {
            self.subs.truncate(self.subs.len() - drop);
        }
    }

    /// `ff_subtitles_queue_finalize`: set missing durations, sort, drop
    /// duplicates.
    pub fn finalize(&mut self) {
        if self.subs.is_empty() {
            return;
        }

        match self.sort {
            SubSort::TsPos => self.subs.sort_by(Self::cmp_ts_pos),
            SubSort::PosTs => self.subs.sort_by(Self::cmp_pos_ts),
        }
        for i in 0..self.subs.len() {
            if self.subs[i].duration < 0
                && i < self.subs.len() - 1
                && (self.subs[i + 1].pts as u64).wrapping_sub(self.subs[i].pts as u64)
                    <= i64::MAX as u64
            {
                self.subs[i].duration = self.subs[i + 1].pts.wrapping_sub(self.subs[i].pts);
            }
        }

        if !self.keep_duplicates {
            self.drop_dups();
        }
    }

    /// `ff_subtitles_queue_read_packet`: return a reference to the current
    /// event and advance.
    pub fn read_packet(&mut self) -> Result<AVPacket, i32> {
        if self.current_sub_idx == self.subs.len() {
            return Err(AVERROR_EOF);
        }
        let mut pkt = self.subs[self.current_sub_idx].clone();
        pkt.dts = pkt.pts;
        self.current_sub_idx += 1;
        Ok(pkt)
    }

    /// `search_sub_ts`.
    fn search_sub_ts(&self, ts: i64) -> Result<usize, i32> {
        if self.subs.is_empty() {
            return Err(AVERROR_ERANGE);
        }
        let mut s1 = 0usize;
        let mut s2 = self.subs.len() - 1;
        loop {
            if s1 == s2 {
                return Ok(s1);
            }
            if s1 == s2 - 1 {
                return Ok(if self.subs[s1].pts <= self.subs[s2].pts {
                    s1
                } else {
                    s2
                });
            }
            let mid = (s1 + s2) / 2;
            if self.subs[mid].pts <= ts {
                s1 = mid;
            } else {
                s2 = mid;
            }
        }
    }

    /// `ff_subtitles_queue_seek`.
    pub fn seek(
        &mut self,
        stream_index: i32,
        min_ts: i64,
        ts: i64,
        max_ts: i64,
        flags: i32,
    ) -> Result<(), i32> {
        if flags & AVSEEK_FLAG_BYTE != 0 {
            return Err(AVERROR_ENOSYS);
        } else if flags & AVSEEK_FLAG_FRAME != 0 {
            if ts < 0 || ts >= self.subs.len() as i64 {
                return Err(AVERROR_ERANGE);
            }
            self.current_sub_idx = ts as usize;
        } else {
            let mut idx = self.search_sub_ts(ts)?;

            let mut i = idx;
            while i < self.subs.len() && self.subs[i].pts < min_ts {
                if stream_index == -1 || self.subs[i].stream_index == stream_index {
                    idx = i;
                }
                i += 1;
            }
            let mut i = idx;
            while i > 0 && self.subs[i].pts > max_ts {
                if stream_index == -1 || self.subs[i].stream_index == stream_index {
                    idx = i;
                }
                i -= 1;
            }

            let ts_selected = self.subs[idx].pts;
            if ts_selected < min_ts || ts_selected > max_ts {
                return Err(AVERROR_ERANGE);
            }

            // look back in the latest subtitles for overlapping subtitles
            let mut i = idx as i64 - 1;
            while i >= 0 {
                let pts = self.subs[i as usize].pts;
                if self.subs[i as usize].duration <= 0
                    || (stream_index != -1 && self.subs[i as usize].stream_index != stream_index)
                {
                    i -= 1;
                    continue;
                }
                if pts >= min_ts && pts > ts_selected - self.subs[i as usize].duration {
                    idx = i as usize;
                } else {
                    break;
                }
                i -= 1;
            }

            // Multiple subtitle streams (VobSub): for a same timestamp focus
            // on the smallest file position offset.
            if stream_index == -1 {
                while idx > 0 && self.subs[idx - 1].pts == self.subs[idx].pts {
                    idx -= 1;
                }
            }

            self.current_sub_idx = idx;
        }
        Ok(())
    }

    /// `ff_subtitles_queue_clean`.
    pub fn clean(&mut self) {
        self.subs.clear();
        self.current_sub_idx = 0;
    }
}

/// `ff_get_line` over the local `AvioRead` trait (avio_internal.h).
fn ff_get_line(io: &mut dyn AvioRead, buf: &mut [u8]) -> i32 {
    let maxlen = buf.len();
    let mut i = 0usize;
    let mut c = u8::try_from(read_byte(io)).unwrap_or(0);
    loop {
        if c != 0 && i + 1 < maxlen {
            buf[i] = c;
            i += 1;
        }
        if !(c != b'\n' && c != b'\r' && c != 0) {
            break;
        }
        c = u8::try_from(read_byte(io)).unwrap_or(0);
    }
    if c == b'\r' && read_byte(io) != i32::from(b'\n') && !io.avio_eof() {
        let _ = io.avio_seek(-1, 1);
    }
    if i < buf.len() {
        buf[i] = 0;
    }
    i as i32
}

/// `avio_r8`: one byte, 0 at EOF/error.
fn read_byte(io: &mut dyn AvioRead) -> i32 {
    let mut b = [0u8; 1];
    match io.avio_read(&mut b) {
        Ok(1) => i32::from(b[0]),
        _ => 0,
    }
}

/// VobSub demuxer (`ff_vobsub_demuxer`).
pub struct VobSubDemuxer {
    /// `AVOption sub_name`: URI for the .sub file.
    pub sub_name: Option<String>,
    /// `FFDemuxSubtitlesQueue q[32]`, indexed by subtitle stream index.
    pub q: Vec<SubtitleQueue>,
    /// Nested `.sub` MPEG-PS input (`VobSubDemuxContext.sub_ctx`).
    pub sub_ctx: Option<AVFormatContext>,
    sub_io: Option<FileIo>,
    sub_demux: MpegPsDemuxer,
}

impl Default for VobSubDemuxer {
    fn default() -> Self {
        Self::new()
    }
}

impl VobSubDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self {
            sub_name: None,
            q: (0..MAX_SUBTITLE_STREAMS)
                .map(|_| SubtitleQueue::new())
                .collect(),
            sub_ctx: None,
            sub_io: None,
            sub_demux: MpegPsDemuxer::new(),
        }
    }

    /// `vobsub_probe`.
    #[must_use]
    pub fn probe_bytes(data: &[u8]) -> i32 {
        if data.starts_with(REF_STRING.as_bytes()) {
            AVPROBE_SCORE_MAX
        } else {
            0
        }
    }

    /// `vobsub_read_close`.
    pub fn read_close(&mut self) {
        for q in &mut self.q {
            q.clean();
        }
        self.sub_ctx = None;
        self.sub_io = None;
    }

    /// `vobsub_read_header`.
    fn vobsub_read_header(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<(), i32> {
        let mut header_parsed = false;
        let mut langidx: i32 = 0;
        let mut delay: i64 = 0;
        let mut st_index: Option<usize> = None;
        let mut stream_id: Option<i64> = None;
        let mut id = String::new();
        let mut alt = String::new();
        let mut header = String::new();

        if self.sub_name.is_none() {
            let mut name = ctx.url.clone();
            let fname_len = name.len();
            if fname_len < 4 || name.as_bytes()[fname_len - 4] != b'.' {
                return Err(AVERROR_INVALIDDATA);
            }
            let ext = &name[fname_len - 3..];
            let new_ext = if ext == "IDX" { "SUB" } else { "sub" };
            name.replace_range(fname_len - 3.., new_ext);
            self.sub_name = Some(name);
        }
        let sub_name = self.sub_name.clone().unwrap();

        // av_find_input_format("mpeg") always succeeds in this crate.
        self.sub_ctx = Some(AVFormatContext::new(&sub_name));

        // ff_copy_whiteblacklists(vobsub->sub_ctx, s)
        {
            let sub_ctx = self.sub_ctx.as_mut().unwrap();
            sub_ctx.codec_whitelist = ctx.codec_whitelist.clone();
            sub_ctx.format_whitelist = ctx.format_whitelist.clone();
            sub_ctx.protocol_whitelist = ctx.protocol_whitelist.clone();
            sub_ctx.protocol_blacklist = ctx.protocol_blacklist.clone();
        }

        // avformat_open_input(&sub_ctx, sub_name, iformat, NULL)
        let mut sub_io = FileIo::open(&sub_name).map_err(|_| AVERROR_ENOENT)?;
        {
            let sub_ctx = self.sub_ctx.as_mut().unwrap();
            self.sub_demux.read_header(sub_ctx, &mut sub_io)?;
        }
        self.sub_io = Some(sub_io);

        while !io.avio_eof() {
            let mut line_buf = [0u8; MAX_LINE_SIZE];
            let len = ff_get_line(io, &mut line_buf);
            if len == 0 {
                break;
            }
            let line = String::from_utf8_lossy(&line_buf[..len as usize]).into_owned();
            let line = &line[..line.find(['\r', '\n']).unwrap_or(line.len())];

            if let Some(rest) = line.strip_prefix("id:") {
                match parse_id_line(rest) {
                    Some((parsed_id, parsed_stream_id)) => {
                        id = parsed_id;
                        stream_id = Some(i64::from(parsed_stream_id));
                    }
                    None => {
                        id = "und".to_string();
                        stream_id = Some(0);
                    }
                }
                let sid = stream_id.unwrap_or(0);
                if sid >= MAX_SUBTITLE_STREAMS as i64 {
                    return Err(AVERROR_EINVAL);
                }
                header_parsed = true;
                alt.clear();
            } else if let Some(rest) = line.strip_prefix("timestamp:") {
                let Some(sid) = stream_id else {
                    return Err(AVERROR_INVALIDDATA);
                };
                // Upstream tests `stream_id == -1` (the "no id parsed yet"
                // sentinel, also reachable through `index: -1`).
                if sid == -1 {
                    return Err(AVERROR_INVALIDDATA);
                }
                // find or create the stream for this id
                if st_index
                    .map(|i| ctx.streams[i].id as i64 != sid)
                    .unwrap_or(true)
                {
                    st_index = ctx.streams.iter().position(|st| i64::from(st.id) == sid);
                }
                let st_index = match st_index {
                    Some(i) => i,
                    None => {
                        if ctx.streams.len() >= MAX_SUBTITLE_STREAMS {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        let st = ctx.new_stream();
                        st.id = sid as i32;
                        st.codecpar.codec_type = rustmpeg_format_core::format::media_type::SUBTITLE;
                        st.codecpar.codec_id = AV_CODEC_ID_DVD_SUBTITLE;
                        st.time_base = AVRational::new(1, 1000);
                        st.pts_wrap_bits = 64;
                        st.metadata.push(("language".to_string(), id.clone()));
                        if !alt.is_empty() {
                            st.metadata.push(("title".to_string(), alt.clone()));
                        }
                        ctx.streams.len() - 1
                    }
                };

                let Some((hh, mm, ss, ms, pos)) = parse_timestamp_line(rest) else {
                    return Err(AVERROR_INVALIDDATA);
                };
                let timestamp = (i64::from(hh) * 3600 + i64::from(mm) * 60 + i64::from(ss)) * 1000
                    + i64::from(ms)
                    + delay;
                let timestamp = av_rescale_q(
                    timestamp,
                    AVRational::new(1, 1000),
                    ctx.streams[st_index].time_base,
                );

                let Some(qidx) = self.q[st_index].insert(&[], false) else {
                    return Err(AVERROR_ENOMEM);
                };
                let sub = &mut self.q[st_index].subs[qidx];
                sub.pos = pos as i64;
                sub.pts = timestamp;
                sub.stream_index = st_index as i32;
            } else if let Some(rest) = line.strip_prefix("alt:") {
                alt = rest.trim_start_matches(' ').to_string();
                header_parsed = true;
            } else if let Some(rest) = line.strip_prefix("delay:") {
                delay = parse_delay_line(rest);
            } else if let Some(rest) = line.strip_prefix("langidx:") {
                if let Some(v) = sscanf_int(rest) {
                    langidx = v;
                }
            } else if !header_parsed && !line.is_empty() && !line.starts_with('#') {
                header.push_str(line);
                header.push('\n');
            }
        }

        if langidx >= 0 && (langidx as usize) < ctx.streams.len() {
            ctx.streams[langidx as usize].disposition |= disposition::DEFAULT;
        }

        for i in 0..ctx.streams.len() {
            self.q[i].sort = SubSort::PosTs;
            self.q[i].keep_duplicates = true;
            self.q[i].finalize();
        }

        for i in 0..ctx.streams.len() {
            ctx.streams[i].codecpar.extradata = header.as_bytes().to_vec();
        }
        Ok(())
    }

    /// `vobsub_read_packet`.
    fn vobsub_read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let nb_streams = ctx.streams.len();
        let mut min_ts = i64::MAX;
        let mut sid = 0usize;
        for i in 0..nb_streams {
            let tmpq = &self.q[i];
            debug_assert!(!tmpq.subs.is_empty());
            if tmpq.subs.is_empty() {
                return Err(AVERROR_INVALIDDATA);
            }
            if tmpq.current_sub_idx >= tmpq.subs.len() {
                continue;
            }
            let ts = tmpq.subs[tmpq.current_sub_idx].pts;
            if ts < min_ts {
                min_ts = ts;
                sid = i;
            }
        }
        let mut pkt = self.q[sid].read_packet()?;

        // compute maximum packet size using the next packet position
        let psize: i64 = if self.q[sid].current_sub_idx < self.q[sid].subs.len() {
            self.q[sid].subs[self.q[sid].current_sub_idx].pos - pkt.pos
        } else {
            let fsize = self.sub_io.as_ref().map_or(-1, AvioRead::avio_size);
            if fsize < 0 { 0xffff } else { fsize - pkt.pos }
        };

        let io = self.sub_io.as_mut().ok_or(AVERROR_INVALIDDATA)?;
        io.avio_seek(pkt.pos, 0)?;

        // av_grow_packet() accumulation
        let mut payload: Vec<u8> = Vec::new();
        let mut total_read: i64 = 0;
        loop {
            let old_pos = io.avio_tell();
            let h = match self.sub_demux.read_pes_header(io) {
                Ok(h) => h,
                Err(e) => {
                    if !payload.is_empty() {
                        // raise packet even if incomplete
                        break;
                    }
                    return Err(e);
                }
            };
            let to_read = h.len & 0xffff;
            let new_pos = io.avio_tell();
            let pkt_size = i64::from(h.len) + (new_pos - old_pos);

            // this prevents reads above the current packet
            if total_read + pkt_size > psize {
                break;
            }
            total_read += pkt_size;

            // the current chunk doesn't match the stream index (unlikely)
            if (h.startcode & 0x1f) != ctx.streams[pkt.stream_index as usize].id {
                break;
            }

            let mut chunk = vec![0u8; to_read.max(0) as usize];
            let n = match io.avio_read(&mut chunk) {
                Ok(n) => n as i64,
                Err(e) => {
                    if payload.is_empty() {
                        return Err(e);
                    }
                    break;
                }
            };
            if n < i64::from(to_read) {
                chunk.truncate(n.max(0) as usize);
            }
            payload.extend_from_slice(&chunk);
            if total_read >= psize {
                break;
            }
        }

        let mut out = AVPacket::new(&payload);
        out.pts = pkt.pts;
        out.dts = pkt.dts;
        out.pos = pkt.pos;
        out.stream_index = pkt.stream_index;
        out.flags = pkt.flags;
        out.duration = pkt.duration;
        out.time_base = pkt.time_base;
        pkt = out;
        Ok(pkt)
    }

    /// `vsub_read_seek` (`read_seek2` prototype).
    pub fn read_seek2(
        &mut self,
        ctx: &AVFormatContext,
        stream_index: i32,
        min_ts: i64,
        ts: i64,
        max_ts: i64,
        flags: i32,
    ) -> Result<(), i32> {
        // Rescale requested timestamps based on the first stream (timebase is
        // the same for all subtitle streams within an .idx/.sub).
        if stream_index == -1 && ctx.streams.len() != 1 {
            // C: with zero streams the loop body never runs and ret stays 0.
            if ctx.streams.is_empty() {
                return Ok(());
            }
            let mut ret = Ok(());
            let time_base = ctx.streams[0].time_base;
            let ts = av_rescale_q(ts, AV_TIME_BASE_Q, time_base);
            let min_ts = av_rescale_rnd_raw(
                min_ts,
                i64::from(time_base.den),
                i64::from(time_base.num) * 1_000_000,
                AvRounding::Up as i32 | AvRounding::PASS_MINMAX,
            );
            let max_ts = av_rescale_rnd_raw(
                max_ts,
                i64::from(time_base.den),
                i64::from(time_base.num) * 1_000_000,
                AvRounding::Down as i32 | AvRounding::PASS_MINMAX,
            );
            for q in self.q.iter_mut().take(ctx.streams.len()) {
                if let Err(r) = q.seek(stream_index, min_ts, ts, max_ts, flags) {
                    ret = Err(r);
                }
            }
            return ret;
        }

        let stream_index = if stream_index == -1 { 0 } else { stream_index };
        // The C queue array is fixed at 32 entries; a negative index is the
        // only out-of-range case upstream can't index.
        if stream_index < 0 || stream_index as usize >= MAX_SUBTITLE_STREAMS {
            return Err(AVERROR_ERANGE);
        }
        self.q[stream_index as usize].seek(stream_index, min_ts, ts, max_ts, flags)
    }
}

/// `AVERROR(ENOENT)`.
const AVERROR_ENOENT: i32 = -2;

/// `sscanf(s, "%d", &v) == 1`.
fn sscanf_int(s: &str) -> Option<i32> {
    let s = s.trim_start_matches(|c: char| c.is_ascii_whitespace());
    let bytes = s.as_bytes();
    let mut i = 0usize;
    if i < bytes.len() && (bytes[i] == b'-' || bytes[i] == b'+') {
        i += 1;
    }
    let digits = i;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    if i == digits {
        return None;
    }
    s[..i].trim_start().parse::<i32>().ok()
}

/// `sscanf(s, "%u", &v)` (unsigned, stored through an `int`). C accepts a
/// sign and wraps, so `-1` becomes `UINT_MAX`.
fn sscanf_uint(s: &str) -> Option<u32> {
    let s = s.trim_start_matches(|c: char| c.is_ascii_whitespace());
    let bytes = s.as_bytes();
    let mut i = 0usize;
    let mut neg = false;
    if i < bytes.len() && (bytes[i] == b'-' || bytes[i] == b'+') {
        neg = bytes[i] == b'-';
        i += 1;
    }
    let digits = i;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    if i == digits {
        return None;
    }
    // strtoul: saturate on overflow, negate the magnitude for '-'.
    let mag: u64 = s[digits..i].parse().unwrap_or(u64::MAX);
    let v = if neg { mag.wrapping_neg() } else { mag };
    Some(v as u32)
}

/// `sscanf(line + 3, " %63[^,], index: %u", id, &stream_id) == 2`.
fn parse_id_line(rest: &str) -> Option<(String, i32)> {
    // `%63[^,]` works on bytes in C.
    let bytes = rest.as_bytes();
    let start = bytes
        .iter()
        .position(|b| !b.is_ascii_whitespace())
        .unwrap_or(bytes.len());
    let rest = &rest[start..];
    let bytes = rest.as_bytes();
    let take = bytes.iter().take(63).take_while(|&&b| b != b',').count();
    if bytes.get(take) != Some(&b',') {
        return None;
    }
    let id = String::from_utf8_lossy(&bytes[..take]).into_owned();
    let tail = &rest[take + 1..];
    let tail = tail.trim_start_matches(|c: char| c.is_ascii_whitespace());
    let tail = tail.strip_prefix("index:")?;
    let v = sscanf_uint(tail)?;
    // unsigned -> int assignment
    Some((id, v as i32))
}

/// `sscanf` conversion helper: skips leading ASCII whitespace (`%d` does).
fn skip_ws(s: &str) -> &str {
    s.trim_start_matches(|c: char| c.is_ascii_whitespace())
}

/// `%02d:%02d:%02d:%03d, filepos: %"SCNx64` (5 conversions required).
fn parse_timestamp_line(s: &str) -> Option<(i32, i32, i32, i32, u64)> {
    // sscanf conversions skip leading whitespace.
    let mut rest = skip_ws(s);
    let (hh, r) = scan_field(rest, 2)?;
    rest = r.strip_prefix(':')?;
    let (mm, r) = scan_field(skip_ws(rest), 2)?;
    rest = r.strip_prefix(':')?;
    let (ss, r) = scan_field(skip_ws(rest), 2)?;
    rest = r.strip_prefix(':')?;
    let (ms, r) = scan_field(skip_ws(rest), 3)?;
    // `, filepos: ` - sscanf literal spaces match any amount of whitespace.
    let rest = r.strip_prefix(',')?;
    let rest = skip_ws(rest);
    let rest = rest.strip_prefix("filepos:")?;
    let rest = skip_ws(rest);
    let pos = scan_hex_u64(rest)?;
    Some((hh, mm, ss, ms, pos))
}

/// `%x` / `%llx`: optional sign, optional `0x` prefix, then hex digits
/// (`strtoul` semantics, saturating on overflow).
fn scan_hex_u64(s: &str) -> Option<u64> {
    let bytes = s.as_bytes();
    let mut i = 0usize;
    let mut neg = false;
    if i < bytes.len() && (bytes[i] == b'-' || bytes[i] == b'+') {
        neg = bytes[i] == b'-';
        i += 1;
    }
    if i + 1 < bytes.len() && bytes[i] == b'0' && (bytes[i + 1] | 0x20) == b'x' {
        i += 2;
    }
    let start = i;
    while i < bytes.len() && bytes[i].is_ascii_hexdigit() {
        i += 1;
    }
    if i == start {
        return None;
    }
    let mag = u64::from_str_radix(&s[start..i], 16).unwrap_or(u64::MAX);
    Some(if neg { mag.wrapping_neg() } else { mag })
}

/// `%Nd`: optional sign + at most `width` field characters (the field width
/// includes the sign, like scanf).
fn scan_field(s: &str, width: usize) -> Option<(i32, &str)> {
    let bytes = s.as_bytes();
    let limit = width.min(bytes.len());
    let mut i = 0usize;
    if i < limit && (bytes[i] == b'-' || bytes[i] == b'+') {
        i += 1;
    }
    let digits = i;
    while i < limit && bytes[i].is_ascii_digit() {
        i += 1;
    }
    if i == digits {
        return None;
    }
    let v = s[..i].parse::<i32>().ok()?;
    Some((v, &s[i..]))
}

/// `delay:` line body: optional sign then `%d:%d:%d:%d` (missing fields 0).
fn parse_delay_line(s: &str) -> i64 {
    let s = s.trim_start_matches(' ');
    let (sign, s) = match s.as_bytes().first() {
        Some(b'-') => (-1i64, &s[1..]),
        Some(b'+') => (1i64, &s[1..]),
        _ => (1i64, s),
    };
    let mut vals = [0i64; 4];
    let mut rest = s;
    for (i, v) in vals.iter_mut().enumerate() {
        if let Some((n, r)) = scan_field(skip_ws(rest), usize::MAX) {
            *v = i64::from(n);
            rest = r;
            if i < 3 {
                match rest.strip_prefix(':') {
                    Some(r) => rest = r,
                    None => break,
                }
            }
        } else {
            break;
        }
    }
    ((vals[0] * 3600 + vals[1] * 60 + vals[2]) * 1000 + vals[3]) * sign
}

impl InputFormat for VobSubDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        Self::probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "vobsub"
    }

    fn long_name(&self) -> &'static str {
        "VobSub subtitle format"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        ctx.format_name = "vobsub".to_string();
        ctx.format_long_name = "VobSub subtitle format".to_string();
        self.vobsub_read_header(ctx, io)
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        self.vobsub_read_packet(ctx, io)
    }

    fn read_seek(
        &mut self,
        ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
        ts: i64,
        by_bytes: bool,
    ) -> Result<(), i32> {
        // The full-window seek ffprobe -read_intervals performs:
        // avformat_seek_file(s, -1, -INT64_MAX, ts, INT64_MAX, 0).
        let flags = if by_bytes { AVSEEK_FLAG_BYTE } else { 0 };
        self.read_seek2(ctx, -1, i64::MIN, ts, i64::MAX, flags)
    }

    fn read_trailer(
        &mut self,
        _ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
    ) -> Result<(), i32> {
        self.read_close();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_prefix() {
        assert_eq!(VobSubDemuxer::probe_bytes(b"# VobSub index file, v7"), 100);
        assert_eq!(VobSubDemuxer::probe_bytes(b"# not vobsub"), 0);
    }

    #[test]
    fn queue_insert_merge_and_read() {
        let mut q = SubtitleQueue::new();
        let i = q.insert(b"ab", false).unwrap();
        q.subs[i].pts = 10;
        let i = q.insert(b"cd", true).unwrap();
        assert_eq!(i, 0);
        q.subs[i].pts = 10;
        assert_eq!(q.nb_subs(), 1);
        assert_eq!(q.subs[0].data(), b"abcd");
        assert_eq!(q.subs[0].flags & pkt_flag::KEY, pkt_flag::KEY);
        let out = q.read_packet().unwrap();
        assert_eq!(out.data(), b"abcd");
        assert_eq!(out.dts, out.pts);
        assert_eq!(q.read_packet().unwrap_err(), AVERROR_EOF);
    }

    #[test]
    fn queue_finalize_durations_sort_and_dups() {
        let mut q = SubtitleQueue::new();
        for (pts, pos) in [(30, 300), (10, 100), (20, 200)] {
            let i = q.insert(b"e", false).unwrap();
            q.subs[i].pts = pts;
            q.subs[i].pos = pos;
            q.subs[i].duration = -1;
        }
        q.finalize();
        let pts: Vec<i64> = q.subs.iter().map(|p| p.pts).collect();
        assert_eq!(pts, [10, 20, 30]);
        assert_eq!(q.subs[0].duration, 10);
        assert_eq!(q.subs[1].duration, 10);
        // Last one stays -1 (no following packet).
        assert_eq!(q.subs[2].duration, -1);

        let mut q = SubtitleQueue::new();
        for _ in 0..2 {
            let i = q.insert(b"dup", false).unwrap();
            q.subs[i].pts = 5;
            q.subs[i].duration = 0;
        }
        q.finalize();
        assert_eq!(q.nb_subs(), 1);
    }

    #[test]
    fn queue_seek_ts_and_frame() {
        let mut q = SubtitleQueue::new();
        for (pts, pos) in [(10, 100), (20, 200), (30, 300)] {
            let i = q.insert(b"e", false).unwrap();
            q.subs[i].pts = pts;
            q.subs[i].pos = pos;
        }
        q.finalize();
        q.seek(-1, 0, 15, i64::MAX, 0).unwrap();
        assert_eq!(q.current_sub_idx, 0);
        q.seek(-1, 0, 25, i64::MAX, 0).unwrap();
        assert_eq!(q.current_sub_idx, 1);
        q.seek(-1, 0, 0, i64::MAX, AVSEEK_FLAG_FRAME).unwrap();
        assert_eq!(q.current_sub_idx, 0);
        assert_eq!(
            q.seek(-1, 0, 0, 0, AVSEEK_FLAG_BYTE).unwrap_err(),
            AVERROR_ENOSYS
        );
        assert_eq!(
            q.seek(-1, 0, 99, i64::MAX, AVSEEK_FLAG_FRAME).unwrap_err(),
            AVERROR_ERANGE
        );
    }

    #[test]
    fn queue_seek_multi_stream_prefers_earliest_pos() {
        let mut q = SubtitleQueue::new();
        for (pts, pos, sid) in [(10, 500, 1i32), (10, 100, 0), (20, 700, 1)] {
            let i = q.insert(b"e", false).unwrap();
            q.subs[i].pts = pts;
            q.subs[i].pos = pos;
            q.subs[i].stream_index = sid;
        }
        q.finalize();
        q.seek(-1, 0, 10, i64::MAX, 0).unwrap();
        assert_eq!(q.current_sub_idx, 0);
        assert_eq!(q.subs[q.current_sub_idx].pos, 100);
    }

    #[test]
    fn id_and_timestamp_line_parsing() {
        assert_eq!(parse_id_line(" en, index: 3"), Some(("en".to_string(), 3)));
        assert_eq!(parse_id_line(" en"), None);
        // %u wraps like strtoul: -1 -> UINT_MAX -> int -1.
        assert_eq!(sscanf_uint("-1"), Some(u32::MAX));
        assert_eq!(
            parse_id_line(" en, index: -1"),
            Some(("en".to_string(), -1))
        );
        assert_eq!(
            parse_timestamp_line("00:00:01:500, filepos: 00000abc"),
            Some((0, 0, 1, 500, 0xabc))
        );
        assert_eq!(parse_timestamp_line("00:00:01, filepos: 0"), None);
    }

    #[test]
    fn delay_line_parsing() {
        assert_eq!(
            parse_delay_line(" -1:02:03:004"),
            -((3600 + 2 * 60 + 3) * 1000 + 4)
        );
        assert_eq!(parse_delay_line(" 00:00:00:500"), 500);
        assert_eq!(parse_delay_line(" +0:1:0:0"), 60_000);
        // %d skips whitespace before every conversion.
        assert_eq!(parse_delay_line(" 01: 02:03:04"), (3600 + 2 * 60 + 3) * 1000 + 4);
    }

    #[test]
    fn sscanf_field_semantics() {
        // The field width of %Nd includes the sign.
        assert_eq!(scan_field("-12", 2), Some((-1, "2")));
        assert_eq!(scan_field("+7x", 2), Some((7, "x")));
        assert_eq!(scan_field("1234", 3), Some((123, "4")));
        assert_eq!(scan_field("-x", 2), None);
        // %x accepts a sign and a 0x prefix like strtoul.
        assert_eq!(scan_hex_u64("0x1f"), Some(0x1f));
        assert_eq!(scan_hex_u64("-1"), Some(u64::MAX));
        assert_eq!(scan_hex_u64("xyz"), None);
    }

    #[test]
    fn timestamp_line_scanf_whitespace() {
        assert_eq!(
            parse_timestamp_line(" 00: 00:01:500, filepos: 0xabc"),
            Some((0, 0, 1, 500, 0xabc))
        );
        assert_eq!(
            parse_timestamp_line("00:00:01:500, filepos: -1"),
            Some((0, 0, 1, 500, u64::MAX))
        );
    }

    #[test]
    fn timestamp_after_negative_index_id_errors() {
        // upstream: `if (stream_id == -1)` -> "Timestamp declared before any
        // stream" (reachable through `index: -1`).
        use rustmpeg_format_core::avio::MemoryIo;
        let dir = std::env::temp_dir();
        let idx = dir.join(format!("rustmpeg_vobsub_neg_{}.idx", std::process::id()));
        let sub = dir.join(format!("rustmpeg_vobsub_neg_{}.sub", std::process::id()));
        std::fs::write(&sub, [0u8; 16]).unwrap();
        let idx_data =
            b"# VobSub index file, v7\nid: en, index: -1\ntimestamp: 00:00:00:000, filepos: 0\n";
        std::fs::write(&idx, idx_data).unwrap();

        let mut d = VobSubDemuxer::new();
        let mut ctx = AVFormatContext::new(idx.to_str().unwrap());
        let mut io = MemoryIo::from_slice(idx_data);
        assert_eq!(
            d.read_header(&mut ctx, &mut io).unwrap_err(),
            AVERROR_INVALIDDATA
        );
        let _ = std::fs::remove_file(&idx);
        let _ = std::fs::remove_file(&sub);
    }

    #[test]
    fn packet_defaults_match_core() {
        // rustmpeg-util's AVPacket::default() zero-initializes pts/dts (the C
        // av_packet_alloc() leaves AV_NOPTS_VALUE). VobSub packets always go
        // through AVPacket::new() and get explicit pts/dts, so the difference
        // is not observable here; this test pins the core behavior.
        let p = AVPacket::default();
        assert_eq!(p.pts, 0);
        assert_eq!(p.pos, 0);
        assert_eq!(p.duration, 0);
    }
}
