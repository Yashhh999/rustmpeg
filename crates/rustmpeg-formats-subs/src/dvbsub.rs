//! RAW dvbsub demuxer - port of `libavformat/dvbsub.c`
//! (FFmpeg release/9.1), registered upstream as
//! `FF_DEF_RAWSUB_DEMUXER(dvbsub, "raw dvbsub", dvbsub_probe, NULL,
//! AV_CODEC_ID_DVB_SUBTITLE, AVFMT_GENERIC_INDEX)`.
//!
//! The format is a raw stream of DVB subtitle `data_unit`s:
//!
//! ```text
//! 0x0f type page_id(be16) length(be16) payload[length]
//! ```
//!
//! [`dvbsub_probe`] scans every `0x0f` byte and accepts runs of more than 5
//! data units whose types are `0x80` or `0x10..=0x14`, where at least one
//! unit of each type `0x10..=0x13` is present (the `histogram` minimum),
//! scoring `AVPROBE_SCORE_EXTENSION` (50). The loop condition is
//! `6 < end - ptr`, so a unit that starts with exactly six bytes left is
//! never counted (a zero-length unit ending the buffer stops at `j = 5`).
//!
//! # Rust model
//!
//! * `ff_raw_subtitle_read_header` and `ff_raw_read_partial_packet`
//!   (`libavformat/rawdec.c`) are inlined like the `dvbtxt` port in
//!   `rustmpeg-format-core`: one subtitle stream with `start_time = 0`, and
//!   1024-byte packets (`raw_packet_size` AVOption) tagged with `pos`.
//! * `avformat_new_stream` starts every stream at `avpriv_set_pts_info(st,
//!   33, 1, 90000)` (`ff_stream_new`, libavformat/options.c). The local
//!   [`AVStream::new`](rustmpeg_format_core::context::AVStream) defaults to
//!   `0/1`, so `read_header` sets the MPEG-like default explicitly.
//! * `AVIO_SEEKABLE_NORMAL` / `AVFMT_GENERIC_INDEX` are registry/AVIO
//!   concerns that [`InputFormat`] does not model.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_DVB_SUBTITLE;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_format_core::format::{AVPROBE_SCORE_EXTENSION, media_type};
use rustmpeg_util::frame::pkt_flag;
use rustmpeg_util::{AVERROR_EOF, AVPacket, AVRational};

/// `RAW_PACKET_SIZE` (rawdec.c): default of the `raw_packet_size` option.
pub const RAW_PACKET_SIZE: i32 = 1024;

/// Byte of a zero-padded C string (AVProbeData buffers have
/// `AVPROBE_PADDING_SIZE` zero bytes after `buf_size`; the Rust probe slice
/// does not, so out-of-range reads are modelled as 0).
fn at(data: &[u8], i: usize) -> u8 {
    data.get(i).copied().unwrap_or(0)
}

/// `dvbsub_probe()`: score a raw DVB subtitle stream.
#[must_use]
pub fn dvbsub_probe(data: &[u8]) -> i32 {
    let end = data.len();
    let mut max_score = 0usize;

    for i in 0..end {
        if data[i] == 0x0f {
            let mut ptr = i;
            let mut histogram = [0u8; 6];
            let mut min = 255i32;
            let mut j = 0usize;
            while 6 < end - ptr {
                if data[ptr] != 0x0f {
                    break;
                }
                let type_ = at(data, ptr + 1);
                // page_id = AV_RB16(ptr + 2)
                let len = i32::from(u16::from_be_bytes([at(data, ptr + 4), at(data, ptr + 5)]));
                if type_ == 0x80 {
                    // end of display definition
                } else if (0x10..=0x14).contains(&type_) {
                    let slot = &mut histogram[usize::from(type_ - 0x10)];
                    *slot = slot.wrapping_add(1); // uint8_t wraps
                } else {
                    break;
                }
                if i64::from(6 + len) > (end - ptr) as i64 {
                    break;
                }
                ptr += 6 + len as usize;
                j += 1;
            }
            for &h in &histogram[..4] {
                min = min.min(i32::from(h));
            }
            if min != 0 && j > max_score {
                max_score = j;
            }
        }
    }

    if max_score > 5 {
        AVPROBE_SCORE_EXTENSION
    } else {
        0
    }
}

/// The raw `dvbsub` subtitle demuxer (`ff_dvbsub_demuxer`).
#[derive(Debug, Clone)]
pub struct DvbsubDemuxer {
    /// The `raw_packet_size` AVOption (rawdec.c, default 1024).
    pub raw_packet_size: i32,
}

impl DvbsubDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self {
            raw_packet_size: RAW_PACKET_SIZE,
        }
    }
}

impl Default for DvbsubDemuxer {
    fn default() -> Self {
        Self::new()
    }
}

impl InputFormat for DvbsubDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        dvbsub_probe(data)
    }

    fn name(&self) -> &'static str {
        "dvbsub"
    }

    fn long_name(&self) -> &'static str {
        "raw dvbsub"
    }

    fn read_header(
        &mut self,
        ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
    ) -> Result<(), i32> {
        // ff_raw_subtitle_read_header (rawdec.c).
        let st = ctx.new_stream();
        st.codecpar.codec_type = media_type::SUBTITLE;
        st.codecpar.codec_id = AV_CODEC_ID_DVB_SUBTITLE;
        st.start_time = 0;
        // ff_stream_new's default (libavformat/options.c):
        // avpriv_set_pts_info(st, 33, 1, 90000). The local AVStream
        // default is 0/1.
        st.time_base = AVRational::new(1, 90000);
        st.pts_wrap_bits = 33;
        ctx.format_name = "dvbsub".to_string();
        ctx.format_long_name = "raw dvbsub".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        // ff_raw_read_partial_packet (rawdec.c): av_new_packet(size),
        // pos = avio_tell(), stream_index = 0, avio_read_partial, shrink.
        let pos = io.avio_tell();
        let mut data = vec![0u8; self.raw_packet_size.max(0) as usize];
        let n = io.avio_read(&mut data)?;
        if n == 0 {
            // avio_read_partial reports EOF when no byte is left.
            return Err(AVERROR_EOF);
        }
        data.truncate(n);
        let mut pkt = AVPacket::new(&data);
        pkt.pos = pos;
        pkt.stream_index = 0;
        pkt.flags |= pkt_flag::KEY;
        Ok(pkt)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_format_core::avio::MemoryIo;
    use rustmpeg_util::AV_NOPTS_VALUE;

    /// One data unit with an 8-byte payload.
    fn unit(type_: u8, len: u16, payload: &[u8]) -> Vec<u8> {
        let mut u = vec![0x0f, type_, 0x00, 0x01];
        u.extend_from_slice(&len.to_be_bytes());
        u.extend_from_slice(payload);
        u
    }

    /// A run of the six valid unit types (one each of 0x10..0x14 + 0x80).
    fn valid_run() -> Vec<u8> {
        let payload = [0u8; 8];
        [0x10u8, 0x11, 0x12, 0x13, 0x14, 0x80]
            .iter()
            .flat_map(|&t| unit(t, 8, &payload))
            .collect()
    }

    #[test]
    fn probe_matches_c() {
        // Six consecutive units, histogram complete: score 50.
        assert_eq!(dvbsub_probe(&valid_run()), 50);
        // Leading garbage is skipped byte by byte.
        let mut data = vec![0xaa; 7];
        data.extend_from_slice(&valid_run());
        assert_eq!(dvbsub_probe(&data), 50);
        // Only five units: j must be > 5.
        let run = valid_run();
        assert_eq!(dvbsub_probe(&run[..5 * 14]), 0);
        // Missing type 0x13: histogram[3] == 0 -> min == 0.
        let mut partial = Vec::new();
        for t in [0x10u8, 0x11, 0x12, 0x14, 0x10, 0x11] {
            partial.extend_from_slice(&unit(t, 8, &[0; 8]));
        }
        assert_eq!(dvbsub_probe(&partial), 0);
        // Unknown type breaks the run.
        let mut bad = valid_run();
        bad.extend_from_slice(&unit(0x20, 8, &[0; 8]));
        assert_eq!(dvbsub_probe(&bad), 50);
        // A unit whose length overruns the buffer stops the run.
        let mut overrun = Vec::new();
        for t in [0x10u8, 0x11, 0x12, 0x13, 0x14, 0x80] {
            overrun.extend_from_slice(&unit(t, 8, &[0; 8]));
        }
        overrun.extend_from_slice(&[0x0f, 0x10, 0, 0, 0xff, 0xff]);
        assert_eq!(dvbsub_probe(&overrun), 50);
        assert_eq!(dvbsub_probe(&[]), 0);
        assert_eq!(dvbsub_probe(&[0x0f; 10]), 0);
    }

    #[test]
    fn probe_run_boundaries() {
        // Six units of type 0x80: j reaches 6 but the histogram is empty.
        let mut only_80 = Vec::new();
        for _ in 0..6 {
            only_80.extend_from_slice(&unit(0x80, 0, &[]));
        }
        assert_eq!(dvbsub_probe(&only_80), 0);

        // A run whose last unit claims more bytes than are left: the unit is
        // not counted, j stays 5, no score (no later start has more).
        let mut truncated = Vec::new();
        for t in [0x10u8, 0x11, 0x12, 0x13] {
            truncated.extend_from_slice(&unit(t, 0, &[]));
        }
        truncated.extend_from_slice(&[0x0f, 0x80, 0, 1, 0, 8, 1, 2, 3]);
        assert_eq!(dvbsub_probe(&truncated), 0);

        // A zero-length unit stream counts only while more than 6 bytes are
        // left: the sixth 6-byte unit starts with exactly 6 left, so j stops
        // at 5 and there is no score (a literal C quirk of `6 < end - ptr`).
        let mut zero_len = Vec::new();
        for t in [0x10u8, 0x11, 0x12, 0x13, 0x10, 0x11] {
            zero_len.extend_from_slice(&unit(t, 0, &[]));
        }
        assert_eq!(dvbsub_probe(&zero_len), 0);
        // One more byte lets the sixth unit be counted: score 50.
        zero_len.push(0);
        assert_eq!(dvbsub_probe(&zero_len), 50);
    }

    #[test]
    fn demuxer_reads_raw_packets() {
        let mut demux = DvbsubDemuxer::new();
        assert_eq!(demux.name(), "dvbsub");
        assert_eq!(demux.long_name(), "raw dvbsub");

        let data: Vec<u8> = (0..2500u32).map(|i| (i % 251) as u8).collect();
        let mut ctx = AVFormatContext::new("t.dvb");
        let mut io = MemoryIo::from_slice(&data);
        demux.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(ctx.streams.len(), 1);
        assert_eq!(ctx.streams[0].codecpar.codec_type, media_type::SUBTITLE);
        assert_eq!(ctx.streams[0].codecpar.codec_id, AV_CODEC_ID_DVB_SUBTITLE);
        assert_eq!(ctx.streams[0].start_time, 0);
        assert_eq!(ctx.streams[0].time_base, AVRational::new(1, 90000));
        assert_eq!(ctx.streams[0].pts_wrap_bits, 33);
        assert_eq!(ctx.format_name, "dvbsub");
        assert_eq!(ctx.format_long_name, "raw dvbsub");

        let p1 = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p1.data(), &data[..1024]);
        assert_eq!(p1.pos, 0);
        assert_eq!(p1.stream_index, 0);
        assert_eq!(p1.flags, pkt_flag::KEY);
        assert_eq!(p1.pts, AV_NOPTS_VALUE);
        assert_eq!(p1.dts, AV_NOPTS_VALUE);
        assert_eq!(p1.duration, 0);
        let p2 = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p2.data(), &data[1024..2048]);
        assert_eq!(p2.pos, 1024);
        let p3 = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p3.data(), &data[2048..]);
        assert_eq!(p3.pos, 2048);
        assert_eq!(
            demux.read_packet(&mut ctx, &mut io).unwrap_err(),
            AVERROR_EOF
        );

        // raw_packet_size is honoured.
        let mut demux = DvbsubDemuxer::new();
        demux.raw_packet_size = 100;
        let mut io = MemoryIo::from_slice(&data);
        let p = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.data().len(), 100);
    }
}
