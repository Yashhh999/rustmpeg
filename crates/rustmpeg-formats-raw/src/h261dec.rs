//! Raw H.261 video demuxer — literal port of `libavformat/h261dec.c`
//! (`ff_h261_demuxer`), FFmpeg release/9.1.
//!
//! Upstream wires a raw-video demuxer (`FF_DEF_RAWVIDEO_DEMUXER`):
//! - probe: `h261_probe` scans for H.261 picture start codes (PSC) and
//!   validates the GOB-number sequence per source format (QCIF/CIF)
//! - read_header: `ff_raw_video_read_header` (video stream,
//!   `AV_CODEC_ID_H261`, `need_parsing = AVSTREAM_PARSE_FULL_RAW`, default
//!   framerate 25/1, `avpriv_set_pts_info(st, 64, 1, 1200000)`)
//! - read_packet: `ff_raw_read_partial_packet` (1024-byte chunks)
//!
//! # Traps
//!
//! * `h261_probe` reads past the end of the probe buffer: `AV_RB16(&buf[i])`
//!   for `i == buf_size - 1` and `AV_RB64(&buf[FFMAX(i-1,0)])` up to
//!   `buf[buf_size + 5]`. `AVProbeData.buf` is guaranteed
//!   `AVPROBE_PADDING_SIZE` (32) zero bytes, so the port zero-fills every
//!   out-of-range byte.
//! * `(AV_RB16(...) - 1) < 0xFFU` is *unsigned* arithmetic: the 16-bit value
//!   must be in `[1, 0xFF]`; `0` wraps to `UINT_MAX` and fails.
//! * `shift = av_log2_16bit(buf[i+1])` is `floor(log2(x))` with `0` for
//!   `x == 0` (`ff_log2_tab[0] == 0`), so the `AV_RB64 >> (24+shift)`
//!   truncation to `uint32_t` is well-defined for every byte value.
//! * `src_fmt` is only re-latched when `gn == 0` (the PSC itself, whose
//!   20-bit pattern is `0000 0000 0000 0001 0000`; FFmpeg masks with
//!   `0x000FFFFF`, the H.261 spec's 22-bit PSC); it is never reset, so a
//!   stream that switches QCIF->CIF mid-probe keeps the old format until the
//!   next PSC.
//! * `src_fmt = code & 8` latches the *freeze-picture-release* bit of PTYPE
//!   (bit 3 of the byte after the PSC), not the source-format bit — an
//!   upstream quirk. A key picture (freeze = 1) therefore selects the CIF
//!   LUT even for a QCIF stream, and a non-key picture selects QCIF.
//! * `next_gn` starts at 0. The CIF LUT maps `12 -> 0` and `13..15 -> 16`;
//!   the QCIF LUT maps `2,4,6..15 -> 16` (16 is a sentinel that can never
//!   equal a 4-bit `gn`, so every following PSC is counted invalid until a
//!   PSC with `gn == 0` re-latches `src_fmt`).
//! * The GOB number is the 4 bits after the 22-bit PSC; `gn == 0` marks the
//!   picture start code itself (the first GOB of a picture is GN=1).
//! * `ff_raw_read_partial_packet` returns the number of bytes read (0 at
//!   EOF) rather than `AVERROR_EOF`; the crate's `AvioRead` model returns
//!   `Ok(0)` at EOF, so 0 is mapped to `AVERROR_EOF`.
//! * The private context also carries the `raw_packet_size` option (default
//!   1024, min 1) and the `framerate` option (default 25).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::must_use_candidate,
    clippy::similar_names,
    clippy::module_name_repetitions,
    clippy::missing_panics_doc,
    clippy::missing_errors_doc
)]

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_H261, AVMEDIA_TYPE_VIDEO};
use rustmpeg_format_core::avformat::avpriv_set_pts_info;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::char::av_log2_16bit;
use rustmpeg_util::{AVERROR_EOF, AVPacket, AVRational};

/// `RAW_PACKET_SIZE` (libavformat/rawdec.c).
const RAW_PACKET_SIZE: i32 = 1024;
/// `AVPROBE_SCORE_EXTENSION` (avformat.h).
const AVPROBE_SCORE_EXTENSION: i32 = 50;
/// `AVPROBE_PADDING_SIZE` (avformat.h): zero bytes guaranteed after
/// `AVProbeData.buf`. The probe reads up to 6 bytes past `buf_size`.
#[allow(dead_code)]
const AVPROBE_PADDING_SIZE: usize = 32;

/// `AV_RB16(p)` with the `AVProbeData` zero padding modelled.
#[inline]
fn rb16(buf: &[u8], i: usize) -> u32 {
    (u32::from(buf.get(i).copied().unwrap_or(0)) << 8)
        | u32::from(buf.get(i + 1).copied().unwrap_or(0))
}

/// `AV_RB64(p)` with the `AVProbeData` zero padding modelled.
#[inline]
fn rb64(buf: &[u8], i: usize) -> u64 {
    let mut v = 0u64;
    for k in 0..8 {
        v = (v << 8) | u64::from(buf.get(i + k).copied().unwrap_or(0));
    }
    v
}

/// `h261_probe` (libavformat/h261dec.c).
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let mut valid_psc = 0i64;
    let mut invalid_psc = 0i64;
    let mut next_gn = 0i32;
    let mut src_fmt = 0i32;

    // CIF LUT (gn 0..15).
    const CIF_LUT: [i32; 16] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 0, 16, 16, 16];
    // QCIF LUT (gn 0..15).
    const QCIF_LUT: [i32; 16] = [1, 3, 16, 5, 16, 0, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16];

    for i in 0..data.len() {
        // (AV_RB16(&p->buf[i]) - 1) < 0xFFU  — unsigned wrap on 0.
        if rb16(data, i).wrapping_sub(1) < 0xFF {
            let shift = av_log2_16bit(u32::from(data.get(i + 1).copied().unwrap_or(0)));
            let code = (rb64(data, i.saturating_sub(1)) >> (24 + shift as u32)) as u32;
            if code & 0xffff_0000 == 0x0001_0000 {
                let gn = ((code >> 12) & 0xf) as usize;
                if gn == 0 {
                    src_fmt = (code & 8) as i32;
                }
                if i32::try_from(gn).unwrap() != next_gn {
                    invalid_psc += 1;
                } else {
                    valid_psc += 1;
                }

                let lut = if src_fmt != 0 { &CIF_LUT } else { &QCIF_LUT };
                next_gn = lut[gn];
            }
        }
    }
    // C compares signed ints; i64 avoids a debug-build overflow panic on
    // adversarial >1 GiB inputs (C would be UB there).
    if valid_psc > 2 * invalid_psc + 6 {
        AVPROBE_SCORE_EXTENSION
    } else if valid_psc > 2 * invalid_psc + 2 {
        AVPROBE_SCORE_EXTENSION / 2
    } else {
        0
    }
}

/// Raw H.261 video demuxer (`ff_h261_demuxer`).
///
/// Models `FFRawVideoDemuxerContext`: the `framerate` and `raw_packet_size`
/// private options.
#[derive(Debug)]
pub struct H261Demuxer {
    /// `framerate` private option (default `25/1`).
    pub framerate: AVRational,
    /// `raw_packet_size` private option (default 1024, min 1).
    pub raw_packet_size: i32,
}

impl Default for H261Demuxer {
    fn default() -> Self {
        Self {
            framerate: AVRational::new(25, 1),
            raw_packet_size: RAW_PACKET_SIZE,
        }
    }
}

impl H261Demuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl InputFormat for H261Demuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "h261"
    }

    fn long_name(&self) -> &'static str {
        "raw H.261"
    }

    fn read_header(
        &mut self,
        ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
    ) -> Result<(), i32> {
        // ff_raw_video_read_header (libavformat/rawdec.c).
        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        st.codecpar.codec_id = AV_CODEC_ID_H261;
        // need_parsing = AVSTREAM_PARSE_FULL_RAW is a demux.c consumer
        // concern (the H.261 parser lives in libavcodec).
        st.avg_frame_rate = self.framerate;
        avpriv_set_pts_info(st, 64, 1, 1_200_000);
        ctx.format_name = "h261".to_string();
        ctx.format_long_name = "raw H.261".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        // ff_raw_read_partial_packet (libavformat/rawdec.c).
        let size = self.raw_packet_size;
        if size < 0 {
            // av_new_packet() / avio_read_partial() reject negative sizes.
            return Err(-22);
        }
        let pos = io.avio_tell();
        let mut data = vec![0u8; size as usize];
        let n = io.avio_read(&mut data)?;
        if n == 0 {
            // avio_read_partial() returns AVERROR_EOF when nothing is left.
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
    use rustmpeg_format_core::avio::MemoryIo;

    /// One picture: 20-bit PSC `00 01 00` + 5-bit TR + PTYPE, then one
    /// 16-bit GOB start code `00 01` + GN (high nibble) + GQUANT + GEI per
    /// GOB.  The PTYPE byte is `0x00` (freeze = 0), which latches the
    /// QCIF LUT.
    fn picture(gn_values: &[u8]) -> Vec<u8> {
        let mut v = vec![0x00, 0x01, 0x00, 0x00];
        for &gn in gn_values {
            v.extend_from_slice(&[0x00, 0x01, gn << 4, 0x00]);
        }
        v
    }

    /// Same as [`picture`] but with the PTYPE byte `0x08`: the probe
    /// latches CIF from `code & 8`, which is the *freeze-picture-release*
    /// bit (not the source-format bit) of PTYPE.
    fn cif_picture(gn_values: &[u8]) -> Vec<u8> {
        let mut v = vec![0x00, 0x01, 0x00, 0x08];
        for &gn in gn_values {
            v.extend_from_slice(&[0x00, 0x01, gn << 4, 0x00]);
        }
        v
    }

    /// A stream of pictures.  The leading `0xFF` is deliberate: the probe's
    /// `FFMAX(i-1, 0)` makes a PSC at byte offset 0 read one byte shifted,
    /// so a filler byte is what lets the first PSC be observed.
    fn psc_stream(pictures: &[&[u8]]) -> Vec<u8> {
        let mut v = vec![0xFF];
        for p in pictures {
            v.extend_from_slice(p);
        }
        v
    }

    #[test]
    fn probe_rejects_empty_and_zero() {
        assert_eq!(probe_bytes(&[]), 0);
        assert_eq!(probe_bytes(&[0u8; 64]), 0);
    }

    #[test]
    fn probe_single_psc_is_not_enough() {
        let data = psc_stream(&[&picture(&[1])]);
        assert_eq!(probe_bytes(&data), 0);
    }

    #[test]
    fn probe_qcif_sequence_scores() {
        // QCIF GOB numbers are 1,3,5; a PSC (gn 0) precedes each picture.
        let pics: Vec<Vec<u8>> = (0..10).map(|_| picture(&[1, 3, 5])).collect();
        let refs: Vec<&[u8]> = pics.iter().map(Vec::as_slice).collect();
        assert_eq!(
            probe_bytes(&psc_stream(&refs)),
            AVPROBE_SCORE_EXTENSION
        );
    }

    #[test]
    fn probe_cif_sequence_scores() {
        // CIF GOB numbers are 1..12; the freeze bit latches the CIF LUT.
        let gns: Vec<u8> = (1..=12).collect();
        let pics: Vec<Vec<u8>> = (0..10).map(|_| cif_picture(&gns)).collect();
        let refs: Vec<&[u8]> = pics.iter().map(Vec::as_slice).collect();
        assert_eq!(
            probe_bytes(&psc_stream(&refs)),
            AVPROBE_SCORE_EXTENSION
        );
    }

    #[test]
    fn probe_wrong_gob_order_demotes() {
        // QCIF: 1,3,5 expected; 2 is invalid.
        let pics: Vec<Vec<u8>> = (0..10).map(|_| picture(&[1, 2, 3, 5])).collect();
        let refs: Vec<&[u8]> = pics.iter().map(Vec::as_slice).collect();
        assert_eq!(probe_bytes(&psc_stream(&refs)), 0);
    }

    #[test]
    fn probe_padding_bytes_are_zero() {
        // A trailing 0x00 must not make the probe read uninitialised memory:
        // the zero-filled tail simply never forms a PSC.
        let pics: Vec<Vec<u8>> = (0..3).map(|_| picture(&[1, 3, 5])).collect();
        let refs: Vec<&[u8]> = pics.iter().map(Vec::as_slice).collect();
        let mut data = psc_stream(&refs);
        let expected = probe_bytes(&data);
        data.push(0);
        assert_eq!(probe_bytes(&data), expected);
    }

    #[test]
    fn header_and_packets() {
        let pics: Vec<Vec<u8>> = (0..3).map(|_| picture(&[1, 3, 5])).collect();
        let refs: Vec<&[u8]> = pics.iter().map(Vec::as_slice).collect();
        let file = psc_stream(&refs);
        let mut demux = H261Demuxer::new();
        assert_eq!(demux.probe(&file), AVPROBE_SCORE_EXTENSION);
        let mut ctx = AVFormatContext::new("x.h261");
        let mut io = MemoryIo::from_slice(&file);
        demux.read_header(&mut ctx, &mut io).unwrap();
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_VIDEO);
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_H261);
        assert_eq!(st.time_base, AVRational::new(1, 1_200_000));
        assert_eq!(st.pts_wrap_bits, 64);
        assert_eq!(st.avg_frame_rate, AVRational::new(25, 1));
        assert_eq!(ctx.format_name, "h261");
        assert_eq!(ctx.format_long_name, "raw H.261");

        let mut off = 0usize;
        let mut chunks = 0usize;
        loop {
            match demux.read_packet(&mut ctx, &mut io) {
                Ok(pkt) => {
                    assert_eq!(pkt.pos, off as i64);
                    assert_eq!(pkt.stream_index, 0);
                    assert_eq!(pkt.size(), 1024.min(file.len() - off));
                    assert_eq!(pkt.data(), &file[off..off + pkt.size()]);
                    off += pkt.size();
                    chunks += 1;
                }
                Err(e) => {
                    assert_eq!(e, AVERROR_EOF);
                    break;
                }
            }
        }
        assert_eq!(off, file.len());
        assert_eq!(chunks, (file.len() + 1023) / 1024);
    }

    #[test]
    fn custom_raw_packet_size() {
        let pics: Vec<Vec<u8>> = (0..3).map(|_| picture(&[1, 3, 5])).collect();
        let refs: Vec<&[u8]> = pics.iter().map(Vec::as_slice).collect();
        let file = psc_stream(&refs);
        let mut demux = H261Demuxer {
            framerate: AVRational::new(30_000, 1001),
            raw_packet_size: 7,
        };
        let mut ctx = AVFormatContext::new("x.h261");
        let mut io = MemoryIo::from_slice(&file);
        demux.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(ctx.streams[0].avg_frame_rate, AVRational::new(30_000, 1001));
        let mut off = 0usize;
        loop {
            match demux.read_packet(&mut ctx, &mut io) {
                Ok(pkt) => {
                    assert_eq!(pkt.pos, off as i64);
                    assert_eq!(pkt.size(), 7.min(file.len() - off));
                    off += pkt.size();
                }
                Err(e) => {
                    assert_eq!(e, AVERROR_EOF);
                    break;
                }
            }
        }
        assert_eq!(off, file.len());
    }

    #[test]
    fn empty_input_eof() {
        let mut demux = H261Demuxer::new();
        let mut ctx = AVFormatContext::new("x.h261");
        let mut io = MemoryIo::from_slice(&[]);
        demux.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(
            demux.read_packet(&mut ctx, &mut io).unwrap_err(),
            AVERROR_EOF
        );
    }
}
