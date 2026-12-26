//! MVR CCTV demuxer - port of `libavformat/mvrdec.c` (`ff_mvr_demuxer`,
//! `FFmpeg` release/9.1).
//!
//! Layout (little-endian):
//!
//! ```text
//! [0x000..0x200)  512-byte header
//!   [0..4)        magic (4)
//!   [4..8)        width
//!   [8..12)       height
//!   [0x28..0x30)  creation time in ms
//!   [0x30..0x34)  stream duration (stream time base 1/1000)
//!   [0x34..0x38)  index table size in bytes (capacity * 8)
//!   [0x38..0x3c)  index capacity
//!   [0x3c..0x40)  index count
//! [0x200..)       index: per entry (start ms, chunk offset), u32 pair
//! [data start..)  chunks: 16-byte local header + H.264 Annex-B NALs
//! ```
//!
//! Each chunk is one GOP; the packet for chunk `i` is the `size - 16` bytes
//! after its 16-byte header, with `pts = start_ms` and `pos = chunk offset`.
//! `dts` is left unset (demux.c fills it).
//!
//! There is no MVR muxer in `FFmpeg` 9.1: fixtures are crafted from the
//! header logic and checked against ffprobe 9.1.
//!
//! # Model notes
//!
//! * Upstream keeps the chunk index in `AVStream.index_entries`; the local
//!   `AVStream` has no index storage, so the entries live in the demuxer
//!   (`StreamIndex`, the literal `ff_add_index_entry` port from `idx.rs`).
//! * `mvr_read_packet` resyncs after a generic seek (`s->io_repositioned` +
//!   `av_index_search_timestamp`); the local context models no generic-seek
//!   state and the demuxer defines no `read_seek`, so that branch is dead.
//! * `ffstream(st)->need_parsing = AVSTREAM_PARSE_FULL` is demux.c's job,
//!   not the demuxer's.

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_H264, AVMEDIA_TYPE_VIDEO};
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, AVStream, InputFormat};
use rustmpeg_util::opt::{av_dict_set, AVDictionary};
use rustmpeg_util::{
    av_reduce, AV_NOPTS_VALUE, AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational,
};

use crate::avio_ext::{avio_rl32, avio_rl64, avio_skip};
use crate::idx::{AVINDEX_KEYFRAME, StreamIndex};
use crate::pcm::av_get_packet;

/// `MVR_HEADER_SIZE` (mvrdec.c).
const MVR_HEADER_SIZE: i64 = 512;
/// `MVR_ENTRY_SIZE` (mvrdec.c).
const MVR_ENTRY_SIZE: i32 = 8;
/// `MVR_CHUNK_HEADER` (mvrdec.c).
const MVR_CHUNK_HEADER: i64 = 16;
/// `AVPROBE_SCORE_EXTENSION` (avformat.h).
const AVPROBE_SCORE_EXTENSION: i32 = 50;

/// `avpriv_set_pts_info()` (avformat.c): reduce the rational, drop invalid
/// time bases, then set `time_base` and `pts_wrap_bits`. The `avctx`
/// `pkt_timebase` copy is not modelled (no decoder context here).
fn set_pts_info(st: &mut AVStream, pts_wrap_bits: i32, pts_num: u32, pts_den: u32) {
    let (num, den, _exact) =
        av_reduce(i64::from(pts_num), i64::from(pts_den), i64::from(i32::MAX));
    if num <= 0 || den <= 0 {
        return;
    }
    st.time_base = AVRational::new(num, den);
    st.pts_wrap_bits = pts_wrap_bits;
}

/// Howard Hinnant's `civil_from_days`: days since 1970-01-01 -> (y, m, d).
// The algorithm's u64 intermediates are non-negative by construction; the
// final casts mirror the C unsigned arithmetic.
#[allow(clippy::cast_sign_loss, clippy::cast_possible_wrap, clippy::cast_possible_truncation)]
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

/// `ff_dict_set_timestamp()` (utils.c): store `key` as UTC
/// `%Y-%m-%dT%H:%M:%S.%06dZ`, returning `av_dict_set()`'s result. The
/// `gmtime_r`/`strftime` failure paths are unreachable: the 32-byte strftime
/// buffer always fits an i64-microsecond timestamp.
fn dict_set_timestamp(dict: &mut Option<AVDictionary>, key: &str, timestamp: i64) -> i32 {
    let microsecs = (timestamp % 1_000_000) as i32;
    let seconds = timestamp / 1_000_000 - i64::from(microsecs < 0);
    let days = seconds.div_euclid(86_400);
    let sod = seconds.rem_euclid(86_400);
    let (y, mo, d) = civil_from_days(days);
    let (h, mi, s) = (sod / 3600, (sod % 3600) / 60, sod % 60);
    let micro = microsecs + i32::from(microsecs < 0) * 1_000_000;
    let buf = format!("{y:04}-{mo:02}-{d:02}T{h:02}:{mi:02}:{s:02}.{micro:06}Z");
    av_dict_set(dict, Some(key), Some(&buf), 0)
}

/// `mvr_probe`: magic 4, a sane frame size, and a consistent index table
/// description. Scores above the raw h264 demuxer.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    if data.len() < 0x40 {
        return 0;
    }
    let u32_at = |off: usize| {
        u32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]])
    };

    if u32_at(0) != 4 {
        return 0;
    }
    let width = u32_at(0x04);
    let height = u32_at(0x08);
    if width == 0 || width > 8192 || height == 0 || height > 8192 {
        return 0;
    }
    let index_table_size = u32_at(0x34);
    let index_capacity = u32_at(0x38);
    let index_count = u32_at(0x3c);

    // av_size_mult(index_capacity, MVR_ENTRY_SIZE, &index_size): size_t is
    // 64-bit, so the u32 capacity never overflows; the product is compared
    // against the u32 table size (which therefore never matches once
    // capacity >= 2^29).
    let index_size = u64::from(index_capacity) * u64::from(MVR_ENTRY_SIZE as u32);
    if index_capacity == 0
        || u64::from(index_table_size) != index_size
        || index_count > index_capacity
    {
        return 0;
    }

    // Must outrank h264.
    AVPROBE_SCORE_EXTENSION + 2
}

/// MVR CCTV demuxer (`ff_mvr_demuxer`).
#[derive(Debug, Default)]
pub struct MvrDemuxer {
    /// `MVRContext.next_chunk`: index of the chunk to read next.
    next_chunk: u32,
    /// `AVStream.index_entries` / `nb_index_entries` (see module docs).
    index: StreamIndex,
}

impl MvrDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// The `av_add_index_entry` loop of `mvr_read_header`: walk the index
    /// table at offset 512, deriving each chunk's size from the next entry's
    /// offset (the last chunk ends at EOF).
    // chunk_size is checked <= INT_MAX before the i32 cast; offset = next_offset
    // is the C int64_t -> uint32_t assignment (truncation).
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    fn load_index(
        &mut self,
        io: &mut dyn AvioRead,
        filesize: i64,
        data_start: i64,
        index_count: u32,
    ) -> Result<(), i32> {
        let mut start_ms = avio_rl32(io);
        let mut offset = avio_rl32(io);
        for i in 0..index_count {
            let (next_start_ms, next_offset) = if i + 1 < index_count {
                (avio_rl32(io), i64::from(avio_rl32(io)))
            } else {
                (0, filesize)
            };

            if i64::from(offset) < data_start || next_offset > filesize {
                return Err(AVERROR_INVALIDDATA);
            }

            let chunk_size = next_offset - i64::from(offset);
            if chunk_size <= MVR_CHUNK_HEADER || chunk_size > i64::from(i32::MAX) {
                return Err(AVERROR_INVALIDDATA);
            }

            let ret = self.index.add(
                i64::from(offset),
                i64::from(start_ms),
                chunk_size as i32,
                0,
                AVINDEX_KEYFRAME,
            );
            if ret < 0 {
                return Err(ret);
            }

            start_ms = next_start_ms;
            offset = next_offset as u32;
        }
        Ok(())
    }
}

impl InputFormat for MvrDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "mvr"
    }

    fn long_name(&self) -> &'static str {
        "MVR CCTV"
    }

    // width/height are C u32 -> int assignments; time_meta_ms * 1000 is the
    // C uint64_t multiplication wrapping into int64_t.
    #[allow(clippy::cast_possible_wrap)]
    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        ctx.format_name = "mvr".to_string();
        ctx.format_long_name = "MVR CCTV".to_string();

        let filesize = io.avio_size();
        if filesize < MVR_HEADER_SIZE + i64::from(MVR_ENTRY_SIZE) {
            return Err(AVERROR_INVALIDDATA);
        }

        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        st.codecpar.codec_id = AV_CODEC_ID_H264;
        // ffstream(st)->need_parsing = AVSTREAM_PARSE_FULL is demux.c's job.
        set_pts_info(st, 64, 1, 1000);

        avio_skip(io, 4);
        let width = avio_rl32(io);
        let height = avio_rl32(io);
        ctx.streams[0].codecpar.width = width as i32;
        ctx.streams[0].codecpar.height = height as i32;

        avio_skip(io, i64::from(0x28 - 0x0c));
        let time_meta_ms = avio_rl64(io);
        // uint64_t multiplication wraps, then converts to int64_t.
        let _ = dict_set_timestamp(
            &mut ctx.metadata,
            "creation_time",
            time_meta_ms.wrapping_mul(1000) as i64,
        );
        ctx.streams[0].duration = i64::from(avio_rl32(io));

        // Skip index_capacity; data starts after the full index table.
        let index_table_size = i64::from(avio_rl32(io));
        avio_skip(io, 4);
        let index_count = avio_rl32(io);

        if index_table_size == 0
            || index_table_size > i64::from(u32::MAX) - MVR_HEADER_SIZE
            || index_table_size % i64::from(MVR_ENTRY_SIZE) != 0
            || index_table_size / i64::from(MVR_ENTRY_SIZE) < i64::from(index_count)
        {
            return Err(AVERROR_INVALIDDATA);
        }

        if io.avio_seek(MVR_HEADER_SIZE, 0).is_err() {
            return Err(AVERROR_INVALIDDATA);
        }

        let data_start = MVR_HEADER_SIZE + index_table_size;
        if filesize < data_start {
            return Err(AVERROR_INVALIDDATA);
        }

        self.load_index(io, filesize, data_start, index_count)
    }

    // next_chunk (unsigned) indexes the i32-taking StreamIndex; the chunk
    // header constant is subtracted in C int arithmetic.
    #[allow(clippy::cast_possible_wrap, clippy::cast_possible_truncation)]
    fn read_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        // mvr_read_packet first resyncs after a generic seek (s->io_repositioned:
        // av_index_search_timestamp(st, sti->cur_dts, AVSEEK_FLAG_BACKWARD), then
        // next_chunk = idx). The local context models no generic-seek state and
        // the demuxer defines no read_seek, so that branch is dead here.

        if self.next_chunk as usize >= self.index.entries().len() {
            return Err(AVERROR_EOF);
        }
        let Some(entry) = self.index.get(self.next_chunk as i32) else {
            return Err(AVERROR_EOF);
        };
        let e = *entry;

        let h264_pos = e.pos + MVR_CHUNK_HEADER;
        let h264_size = e.size - MVR_CHUNK_HEADER as i32;

        if io.avio_seek(h264_pos, 0).is_err() {
            return Err(AVERROR_EOF);
        }

        let mut pkt = match av_get_packet(io, h264_size) {
            Ok(pkt) => pkt,
            // av_get_packet() returns 0 when the first read hits EOF; the
            // crate port reports that case as AVERROR_EOF. Upstream still
            // fills the fields below and returns 0 with an empty packet.
            Err(AVERROR_EOF) => AVPacket::new(&[]),
            Err(e) => return Err(e),
        };

        pkt.pts = e.timestamp;
        pkt.dts = AV_NOPTS_VALUE;
        pkt.pos = e.pos;
        self.next_chunk += 1;

        Ok(pkt)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_format_core::avio::MemoryIo;
    use rustmpeg_format_core::context::AVFormatContext;

    /// Annex-B NAL: 4-byte start code + one-byte nal header + `n` fill bytes.
    fn nal(header: u8, fill: u8, n: usize) -> Vec<u8> {
        let mut v = vec![0, 0, 0, 1, header];
        v.resize(5 + n, fill);
        v
    }

    /// Minimal MVR file builder (mirrors `tests/mvr/gen_fixtures.py`).
    #[allow(clippy::cast_possible_truncation)]
    fn build(
        chunks: &[&[u8]],
        entries: &[(u32, Option<u32>)],
        capacity: u32,
        time_meta_ms: u64,
        overrides: &[(usize, u32)],
        truncate: Option<usize>,
    ) -> Vec<u8> {
        let index_size = 8 * capacity;
        let data_start = 512 + index_size;
        let mut offsets = Vec::new();
        let mut off = data_start as usize;
        for c in chunks {
            offsets.push(off);
            off += 16 + c.len();
        }
        let mut h = vec![0u8; 512];
        h[0..4].copy_from_slice(&4u32.to_le_bytes());
        h[4..8].copy_from_slice(&640u32.to_le_bytes());
        h[8..12].copy_from_slice(&360u32.to_le_bytes());
        h[0x28..0x30].copy_from_slice(&time_meta_ms.to_le_bytes());
        h[0x30..0x34].copy_from_slice(&1234u32.to_le_bytes());
        h[0x34..0x38].copy_from_slice(&index_size.to_le_bytes());
        h[0x38..0x3c].copy_from_slice(&capacity.to_le_bytes());
        h[0x3c..0x40].copy_from_slice(&(entries.len() as u32).to_le_bytes());
        for (o, v) in overrides {
            h[*o..*o + 4].copy_from_slice(&v.to_le_bytes());
        }
        let mut idx = Vec::new();
        for (i, (start, o)) in entries.iter().enumerate() {
            let off_i = offsets.get(i).copied().unwrap_or(data_start as usize);
            idx.extend_from_slice(&start.to_le_bytes());
            idx.extend_from_slice(&o.unwrap_or(off_i as u32).to_le_bytes());
        }
        idx.resize(8 * capacity as usize, 0);
        let mut body = Vec::new();
        for (i, c) in chunks.iter().enumerate() {
            for j in 0..16 {
                body.push(((i * 16 + j) & 0xff) as u8);
            }
            body.extend_from_slice(c);
        }
        let mut out = h;
        out.extend_from_slice(&idx);
        out.extend_from_slice(&body);
        if let Some(t) = truncate {
            out.truncate(t);
        }
        out
    }

    fn header(
        width: u32,
        height: u32,
        index_table_size: u32,
        index_capacity: u32,
        index_count: u32,
    ) -> Vec<u8> {
        let mut h = vec![0u8; 512];
        h[0..4].copy_from_slice(&4u32.to_le_bytes());
        h[4..8].copy_from_slice(&width.to_le_bytes());
        h[8..12].copy_from_slice(&height.to_le_bytes());
        h[0x34..0x38].copy_from_slice(&index_table_size.to_le_bytes());
        h[0x38..0x3c].copy_from_slice(&index_capacity.to_le_bytes());
        h[0x3c..0x40].copy_from_slice(&index_count.to_le_bytes());
        h
    }

    fn demux(data: &[u8]) -> (AVFormatContext, Vec<AVPacket>, i32) {
        let mut demux = MvrDemuxer::new();
        let mut ctx = AVFormatContext::new("test.mvr");
        let mut io = MemoryIo::from_slice(data);
        demux.read_header(&mut ctx, &mut io).unwrap();
        let mut packets = Vec::new();
        let end = loop {
            match demux.read_packet(&mut ctx, &mut io) {
                Ok(p) => packets.push(p),
                Err(e) => break e,
            }
        };
        (ctx, packets, end)
    }

    #[test]
    fn probe_heuristics() {
        let probe = |data: &[u8]| probe_bytes(data);
        assert_eq!(probe(&[]), 0);
        assert_eq!(probe(&[0u8; 0x3f]), 0);
        assert_eq!(probe(&header(640, 360, 16, 2, 2)), 52);
        // magic must be 4
        let mut bad = header(640, 360, 16, 2, 2);
        bad[0] = 5;
        assert_eq!(probe(&bad), 0);
        // zero or oversized dimensions
        assert_eq!(probe(&header(0, 360, 16, 2, 2)), 0);
        assert_eq!(probe(&header(8193, 360, 16, 2, 2)), 0);
        assert_eq!(probe(&header(640, 0, 16, 2, 2)), 0);
        assert_eq!(probe(&header(640, 8193, 16, 2, 2)), 0);
        // capacity 0
        assert_eq!(probe(&header(640, 360, 0, 0, 0)), 0);
        // table size must be capacity * 8
        assert_eq!(probe(&header(640, 360, 17, 2, 2)), 0);
        // count must not exceed capacity
        assert_eq!(probe(&header(640, 360, 16, 2, 3)), 0);
        // capacity * 8 above u32: the u32 table size can never equal it
        assert_eq!(probe(&header(640, 360, 8, 0x2000_0000, 1)), 0);
    }

    #[test]
    fn header_rejects_short_file() {
        let mut demux = MvrDemuxer::new();
        let mut ctx = AVFormatContext::new("short.mvr");
        let mut io = MemoryIo::from_slice(&[0u8; 519]);
        assert_eq!(
            demux.read_header(&mut ctx, &mut io),
            Err(AVERROR_INVALIDDATA)
        );
        assert!(ctx.streams.is_empty());
    }

    #[test]
    fn header_rejects_bad_index_table_size() {
        // 9 is not a multiple of MVR_ENTRY_SIZE.
        let data = build(&[b"abc"], &[(0, None)], 1, 0, &[(0x34, 9)], None);
        let mut demux = MvrDemuxer::new();
        let mut ctx = AVFormatContext::new("bad.mvr");
        let mut io = MemoryIo::from_slice(&data);
        assert_eq!(
            demux.read_header(&mut ctx, &mut io),
            Err(AVERROR_INVALIDDATA)
        );
        // index_table_size > UINT32_MAX - MVR_HEADER_SIZE.
        let data = build(&[b"abc"], &[(0, None)], 1, 0, &[(0x34, u32::MAX - 511)], None);
        let mut io = MemoryIo::from_slice(&data);
        assert_eq!(
            demux.read_header(&mut ctx, &mut io),
            Err(AVERROR_INVALIDDATA)
        );
        // index_table_size == 0.
        let data = build(&[b"abc"], &[(0, None)], 1, 0, &[(0x34, 0)], None);
        let mut io = MemoryIo::from_slice(&data);
        assert_eq!(
            demux.read_header(&mut ctx, &mut io),
            Err(AVERROR_INVALIDDATA)
        );
    }

    #[test]
    fn header_rejects_bad_chunks() {
        // First chunk offset points into the header.
        let data = build(&[b"abc"], &[(0, Some(0))], 1, 0, &[], None);
        let mut demux = MvrDemuxer::new();
        let mut ctx = AVFormatContext::new("bad.mvr");
        let mut io = MemoryIo::from_slice(&data);
        assert_eq!(
            demux.read_header(&mut ctx, &mut io),
            Err(AVERROR_INVALIDDATA)
        );
        // Zero-sized chunk (offset == filesize).
        let data = build(&[], &[(0, None)], 1, 0, &[], None);
        let mut io = MemoryIo::from_slice(&data);
        assert_eq!(
            demux.read_header(&mut ctx, &mut io),
            Err(AVERROR_INVALIDDATA)
        );
        // File ends before the index table claims data starts.
        let data = build(&[b"abc"], &[(0, None)], 1, 0, &[], Some(520));
        let mut io = MemoryIo::from_slice(&data);
        assert_eq!(
            demux.read_header(&mut ctx, &mut io),
            Err(AVERROR_INVALIDDATA)
        );
    }

    #[test]
    fn header_fields_and_timestamp() {
        let chunk = nal(0x67, b'S', 5);
        let data = build(
            &[&chunk],
            &[(0, None)],
            1,
            1_700_000_000_123,
            &[],
            None,
        );
        let (ctx, packets, end) = demux(&data);
        assert_eq!(ctx.format_name, "mvr");
        assert_eq!(ctx.format_long_name, "MVR CCTV");
        assert_eq!(ctx.streams.len(), 1);
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_VIDEO);
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_H264);
        assert_eq!(st.time_base, AVRational::new(1, 1000));
        assert_eq!(st.pts_wrap_bits, 64);
        assert_eq!(st.codecpar.width, 640);
        assert_eq!(st.codecpar.height, 360);
        assert_eq!(st.duration, 1234);
        assert_eq!(st.start_time, AV_NOPTS_VALUE);
        assert_eq!(
            rustmpeg_util::opt::av_dict_get(ctx.metadata.as_ref(), "creation_time", None, 0)
                .and_then(|e| e.value.clone())
                .as_deref(),
            Some("2023-11-14T22:13:20.123000Z")
        );
        assert_eq!(end, AVERROR_EOF);
        assert_eq!(packets.len(), 1);
        assert_eq!(packets[0].pts, 0);
        assert_eq!(packets[0].pos, 520);
        assert_eq!(packets[0].size(), 10);
    }

    #[test]
    fn header_wrapping_semantics() {
        // uint64_t ms * 1000 wraps, then converts to int64_t: u64::MAX ms is
        // -1000 us, i.e. 1969-12-31T23:59:59.999000Z.
        let data = build(&[b"Z"], &[(0, None)], 1, u64::MAX, &[], None);
        let (ctx, _, _) = demux(&data);
        let creation = rustmpeg_util::opt::av_dict_get(
            ctx.metadata.as_ref(),
            "creation_time",
            None,
            0,
        )
        .and_then(|e| e.value.clone());
        assert_eq!(
            creation.as_deref(),
            Some("1969-12-31T23:59:59.999000Z")
        );

        // width/height are u32 -> int assignments (two's complement).
        let mut data = build(&[b"Z"], &[(0, None)], 1, 0, &[], None);
        data[4..8].copy_from_slice(&u32::MAX.to_le_bytes());
        data[8..12].copy_from_slice(&0x8000_0000u32.to_le_bytes());
        let (ctx, _, _) = demux(&data);
        assert_eq!(ctx.streams[0].codecpar.width, -1);
        assert_eq!(ctx.streams[0].codecpar.height, i32::MIN);
    }

    #[test]
    fn round_trip_packets() {
        let c0 = nal(0x67, b'S', 5);
        let c1 = nal(0x65, b'I', 11);
        let data = build(
            &[&c0, &c1],
            &[(0, None), (40, None)],
            2,
            1_700_000_000_123,
            &[],
            None,
        );
        let (_, packets, end) = demux(&data);
        assert_eq!(end, AVERROR_EOF);
        assert_eq!(packets.len(), 2);
        // chunk 0: 16-byte local header at 528, payload at 544
        assert_eq!(packets[0].pts, 0);
        assert_eq!(packets[0].dts, AV_NOPTS_VALUE);
        assert_eq!(packets[0].pos, 528);
        assert_eq!(packets[0].size(), 10);
        assert_eq!(packets[0].data(), &c0[..]);
        assert_eq!(packets[0].flags, 0);
        assert_eq!(packets[0].duration, 0);
        assert_eq!(packets[0].stream_index, 0);
        // chunk 1: 16-byte local header at 554, payload at 570
        assert_eq!(packets[1].pts, 40);
        assert_eq!(packets[1].pos, 554);
        assert_eq!(packets[1].size(), 16);
        assert_eq!(packets[1].data(), &c1[..]);
    }

    #[test]
    fn civil_from_days_sanity() {
        assert_eq!(civil_from_days(0), (1970, 1, 1));
        assert_eq!(civil_from_days(1), (1970, 1, 2));
        assert_eq!(civil_from_days(-1), (1969, 12, 31));
        assert_eq!(civil_from_days(10_957), (2000, 1, 1));
        assert_eq!(civil_from_days(20_454), (2026, 1, 1));
    }
}
