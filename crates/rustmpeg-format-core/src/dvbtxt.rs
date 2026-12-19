//! `libavformat/dvbtxt.c` -- raw DVB teletext demuxer (FFmpeg release/9.1).
//!
//! Ported literally:
//! - `ff_data_identifier_is_teletext` / `ff_data_unit_id_is_teletext`
//!   (`libavcodec/dvbtxt.h`) as [`data_identifier_is_teletext`] /
//!   [`data_unit_id_is_teletext`]
//! - `dvbtxt_probe` as [`dvbtxt_probe`]
//! - the `FF_DEF_RAWSUB_DEMUXER(dvbtxt, "dvbtxt", dvbtxt_probe, NULL,
//!   AV_CODEC_ID_DVB_TELETEXT, 0)` registration as [`DvbtxtDemuxer`], with
//!   `ff_raw_subtitle_read_header` and `ff_raw_read_partial_packet`
//!   (`libavformat/rawdec.c`)
//!
//! # Rust model
//!
//! * `ff_raw_read_partial_packet` calls `avio_read_partial`; the local
//!   [`AvioRead`] trait only exposes a full `avio_read`. For file-backed input
//!   the AVIO buffer is far larger than the 1024-byte request, so both return
//!   the same 1024-byte chunks (shorter only at EOF); where the C demux loop
//!   sees a zero-size packet and stops, [`InputFormat::read_packet`] returns
//!   `AVERROR_EOF`.
//! * `raw_packet_size` is an AVOption of the raw demuxer (default
//!   [`RAW_PACKET_SIZE`]); it is a field of [`DvbtxtDemuxer`].
//! * The stream's `need_parsing` flag is a `demux.c` consumer concern and is
//!   not represented on [`AVStream`](crate::context::AVStream).

#![allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]

use crate::avio::AvioRead;
use crate::context::{AVFormatContext, InputFormat};
use crate::format::{AVPROBE_SCORE_MAX, media_type};
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_DVB_TELETEXT;
use rustmpeg_util::AVPacket;
use rustmpeg_util::error::AVERROR_EOF;

/// `RAW_PACKET_SIZE` (rawdec.c): default of the `raw_packet_size` option.
pub const RAW_PACKET_SIZE: i32 = 1024;

/// `ff_data_identifier_is_teletext()`: does the data identifier match a
/// teletext stream according to EN 301 775 section 4.4.2?
#[must_use]
pub fn data_identifier_is_teletext(data_identifier: i32) -> bool {
    (0x10..=0x1F).contains(&data_identifier) || (0x99..=0x9B).contains(&data_identifier)
}

/// `ff_data_unit_id_is_teletext()`: does the data unit id match EBU teletext
/// data according to EN 301 775 section 4.4.2?
#[must_use]
pub fn data_unit_id_is_teletext(data_unit_id: i32) -> bool {
    data_unit_id == 0x02 || data_unit_id == 0x03
}

/// `dvbtxt_probe()`: accept buffers whose size is 184n+139, start with a
/// teletext data identifier and contain 46-byte data units with a teletext
/// (or 0xff stuffing) unit id and length 0x2c. Score: `AVPROBE_SCORE_MAX / 2`.
#[must_use]
pub fn dvbtxt_probe(buf: &[u8]) -> i32 {
    let buf_size = buf.len();

    /* The purpose of this is demuxer is to detect DVB teletext streams in
     * mpegts, so we reject invalid buffer sizes */
    if (buf_size + 45) % 184 != 0 {
        return 0;
    }

    if !data_identifier_is_teletext(i32::from(buf[0])) {
        return 0;
    }

    let mut pos = 1;
    while pos < buf_size {
        if !data_unit_id_is_teletext(i32::from(buf[pos])) && buf[pos] != 0xff {
            return 0;
        }
        if buf[pos + 1] != 0x2c {
            // data_unit_length
            return 0;
        }
        pos += 46;
    }

    AVPROBE_SCORE_MAX / 2
}

/// The `dvbtxt` raw subtitle demuxer (`ff_dvbtxt_demuxer`).
#[derive(Debug, Clone)]
pub struct DvbtxtDemuxer {
    /// The `raw_packet_size` AVOption (rawdec.c, default 1024).
    pub raw_packet_size: i32,
}

impl DvbtxtDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self {
            raw_packet_size: RAW_PACKET_SIZE,
        }
    }
}

impl Default for DvbtxtDemuxer {
    fn default() -> Self {
        Self::new()
    }
}

impl InputFormat for DvbtxtDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        dvbtxt_probe(data)
    }

    fn name(&self) -> &'static str {
        "dvbtxt"
    }

    fn long_name(&self) -> &'static str {
        "dvbtxt"
    }

    fn read_header(
        &mut self,
        ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
    ) -> Result<(), i32> {
        // ff_raw_subtitle_read_header (rawdec.c).
        let st = ctx.new_stream();
        st.codecpar.codec_type = media_type::SUBTITLE;
        st.codecpar.codec_id = AV_CODEC_ID_DVB_TELETEXT;
        st.start_time = 0;
        ctx.format_name = "dvbtxt".to_string();
        ctx.format_long_name = "dvbtxt".to_string();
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
            // avio_read_partial reports EOF when no byte is left; the C demux
            // loop stops on the zero-size packet.
            return Err(AVERROR_EOF);
        }
        data.truncate(n);
        let mut pkt = AVPacket::new(&data);
        pkt.pos = pos;
        pkt.stream_index = 0;
        Ok(pkt)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One probe payload: identifier + `units` 46-byte data units.
    fn probe_buf(identifier: u8, unit_id: u8, length: u8, units: usize) -> Vec<u8> {
        let mut b = vec![identifier];
        for _ in 0..units {
            b.push(unit_id);
            b.push(length);
            b.extend_from_slice(&[0u8; 44]);
        }
        b
    }

    #[test]
    fn identifier_helpers_match_c() {
        for v in 0..=255i32 {
            let expected_id = (0x10..=0x1F).contains(&v) || (0x99..=0x9B).contains(&v);
            assert_eq!(data_identifier_is_teletext(v), expected_id, "id {v}");
            assert_eq!(data_unit_id_is_teletext(v), v == 2 || v == 3, "unit {v}");
        }
    }

    #[test]
    fn probe_matches_c() {
        let good = probe_buf(0x10, 0x02, 0x2c, 3);
        assert_eq!(good.len(), 139);
        assert_eq!(dvbtxt_probe(&good), AVPROBE_SCORE_MAX / 2);

        // Unit id 0xff (stuffing) and 0x03 are accepted too.
        assert_eq!(dvbtxt_probe(&probe_buf(0x10, 0xff, 0x2c, 3)), 50);
        assert_eq!(dvbtxt_probe(&probe_buf(0x9B, 0x03, 0x2c, 3)), 50);

        // Any teletext identifier range boundary (3 units = 139 bytes).
        assert_eq!(dvbtxt_probe(&probe_buf(0x1F, 0x02, 0x2c, 3)), 50);
        assert_eq!(dvbtxt_probe(&probe_buf(0x99, 0x02, 0x2c, 3)), 50);
        assert_eq!(dvbtxt_probe(&probe_buf(0x9A, 0x02, 0x2c, 3)), 50);

        // Wrong identifier.
        assert_eq!(dvbtxt_probe(&probe_buf(0x20, 0x02, 0x2c, 3)), 0);
        // Wrong unit id.
        assert_eq!(dvbtxt_probe(&probe_buf(0x10, 0x04, 0x2c, 3)), 0);
        // Wrong data unit length.
        assert_eq!(dvbtxt_probe(&probe_buf(0x10, 0x02, 0x2d, 3)), 0);
        // Invalid size: (size + 45) % 184 != 0.
        assert_eq!(dvbtxt_probe(&probe_buf(0x10, 0x02, 0x2c, 2)), 0);
        assert_eq!(dvbtxt_probe(&[]), 0);
    }

    #[test]
    fn demuxer_reads_raw_packets() {
        let mut demux = DvbtxtDemuxer::new();
        assert_eq!(demux.name(), "dvbtxt");
        assert_eq!(demux.long_name(), "dvbtxt");
        let data: Vec<u8> = (0..2500u32).map(|i| (i % 251) as u8).collect();
        let mut ctx = AVFormatContext::new("t");
        let mut io = crate::avio::MemoryIo::from_slice(&data);
        demux.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(ctx.streams.len(), 1);
        assert_eq!(ctx.streams[0].codecpar.codec_type, media_type::SUBTITLE);
        assert_eq!(ctx.streams[0].codecpar.codec_id, AV_CODEC_ID_DVB_TELETEXT);
        assert_eq!(ctx.streams[0].start_time, 0);
        assert_eq!(ctx.format_name, "dvbtxt");

        let p1 = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p1.data(), &data[..1024]);
        assert_eq!(p1.pos, 0);
        assert_eq!(p1.stream_index, 0);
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
        let mut demux = DvbtxtDemuxer::new();
        demux.raw_packet_size = 100;
        let mut io = crate::avio::MemoryIo::from_slice(&data);
        let p = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.data().len(), 100);
    }
}
