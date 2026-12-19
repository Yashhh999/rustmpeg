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

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::opt::av_dict_set;
use rustmpeg_util::{AV_NOPTS_VALUE, AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational};

use crate::avio_ext::{avio_rl32, avio_rl64, avio_skip};
use crate::idx::{AVINDEX_KEYFRAME, StreamIndex};
use crate::pcm::av_get_packet;

const MVR_HEADER_SIZE: i64 = 512;
const MVR_ENTRY_SIZE: i32 = 8;
const MVR_CHUNK_HEADER: i64 = 16;

/// `avpriv_set_pts_info(st, wrap, num, den)` for the valid rationals used
/// here: `av_reduce(1, 1000)` stays `1/1000`.
fn pts_info(num: i32, den: i32) -> AVRational {
    let (n, d, _exact) =
        rustmpeg_util::av_reduce(i64::from(num), i64::from(den), i64::from(i32::MAX));
    if n > 0 && d > 0 {
        AVRational::new(n, d)
    } else {
        AVRational::new(0, 1)
    }
}

/// `mvr_probe`: magic 4, a sane frame size, and a consistent index table
/// description. Scores above the raw h264 demuxer.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    if data.len() < 0x40 {
        return 0;
    }
    let rl32 = |off: usize| u32::from_le_bytes(data[off..off + 4].try_into().unwrap());

    if rl32(0) != 4 {
        return 0;
    }
    let width = rl32(0x04);
    let height = rl32(0x08);
    if width == 0 || width > 8192 || height == 0 || height > 8192 {
        return 0;
    }
    let index_table_size = rl32(0x34);
    let index_capacity = rl32(0x38);
    let index_count = rl32(0x3c);

    let Some(index_size) = index_capacity.checked_mul(MVR_ENTRY_SIZE as u32) else {
        return 0;
    };
    if index_capacity == 0 || index_table_size != index_size || index_count > index_capacity {
        return 0;
    }
    // AVPROBE_SCORE_EXTENSION + 2
    50 + 2
}

/// Days since the Unix epoch -> (year, month, day), Howard Hinnant's
/// `civil_from_days`.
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

/// `ff_dict_set_timestamp()` (utils.c): UTC `%Y-%m-%dT%H:%M:%S.%06dZ`.
fn dict_set_timestamp(
    dict: &mut Option<rustmpeg_util::opt::AVDictionary>,
    key: &str,
    timestamp: i64,
) {
    let microsecs = (timestamp % 1_000_000) as i32;
    let seconds = timestamp / 1_000_000 - i64::from(microsecs < 0);
    let days = seconds.div_euclid(86400);
    let sod = seconds.rem_euclid(86400);
    let (y, mo, d) = civil_from_days(days);
    let (h, mi, se) = (sod / 3600, (sod % 3600) / 60, sod % 60);
    let micro = microsecs + i32::from(microsecs < 0) * 1_000_000;
    let buf = format!("{y:04}-{mo:02}-{d:02}T{h:02}:{mi:02}:{se:02}.{micro:06}Z");
    av_dict_set(dict, Some(key), Some(&buf), 0);
}

/// MVR CCTV demuxer (`ff_mvr_demuxer`).
///
/// Upstream keeps the chunk index in `AVStream.index_entries`; the Rust
/// context has no index storage, so it lives in the demuxer (same entries,
/// same order, used only to read packets back).
#[derive(Debug, Default)]
pub struct MvrDemuxer {
    /// Index of the chunk to read next.
    next_chunk: i32,
    index: StreamIndex,
}

impl MvrDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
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
        // ffstream(st)->need_parsing = AVSTREAM_PARSE_FULL; parser setup is
        // demux.c's job and is not part of the demuxer port.
        st.time_base = pts_info(1, 1000);
        st.pts_wrap_bits = 64;

        avio_skip(io, 4);
        let width = avio_rl32(io);
        let height = avio_rl32(io);
        {
            let st = &mut ctx.streams[0];
            st.codecpar.width = width as i32;
            st.codecpar.height = height as i32;
        }

        avio_skip(io, 0x28 - 0x0c);
        let time_meta_ms = avio_rl64(io);
        // uint64_t multiplication wraps, then converts to int64_t.
        dict_set_timestamp(
            &mut ctx.metadata,
            "creation_time",
            time_meta_ms.wrapping_mul(1000) as i64,
        );
        let duration = avio_rl32(io) as i64;
        ctx.streams[0].duration = duration;

        // Skip index_capacity; data starts after the full index table.
        let index_table_size = avio_rl32(io) as i64;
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

    fn read_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        // Upstream first resyncs after a generic seek (s->io_repositioned);
        // the local context models no generic seek state, and the demuxer
        // defines no read_seek, so that branch is unreachable in the port.

        if self.next_chunk >= self.index.entries().len() as i32 {
            return Err(AVERROR_EOF);
        }

        let e = *self.index.get(self.next_chunk).unwrap();
        let h264_pos = e.pos + MVR_CHUNK_HEADER;
        let h264_size = e.size - MVR_CHUNK_HEADER as i32;

        if io.avio_seek(h264_pos, 0).is_err() {
            return Err(AVERROR_EOF);
        }

        let mut pkt = match av_get_packet(io, h264_size) {
            Ok(pkt) => pkt,
            // av_get_packet() returns 0 when nothing was read; upstream still
            // fills the fields below and returns 0.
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
