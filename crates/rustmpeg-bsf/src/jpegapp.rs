//! jpegapp bitstream filter (libavcodec/bsf/jpegapp.c, release/9.1).
//!
//! Injects per-frame JPEG APP segments from a length-prefixed sidecar.
//!
//! Sidecar format (big-endian), one record per encoded JPEG packet:
//!
//!   u32be length
//!   u8    payload[length]
//!
//! Payload is zero or more complete JPEG APP segments (APP0..APP15),
//! each FF En + 16-bit length (length includes those two bytes).
//! A zero length leaves the packet unchanged.
//!
//! After SOI the payload is inserted. If it starts with APP0 and the
//! two bytes immediately after SOI are an APP0 marker, that segment is
//! dropped so the sidecar can replace it. An APP0 preceded by fill
//! bytes or another segment is retained. An APP1-only payload keeps
//! the encoder APP0: SOI, APP1, APP0, DQT, ...
//!
//! A sidecar read or validation error stops further record consumption
//! for this filter context. Flushing does not clear that error.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_MJPEG;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::BitstreamFilter;
use rustmpeg_util::error::{averror, AVERROR_INVALIDDATA};
use rustmpeg_util::AVPacket;

use crate::{rb16, AV_INPUT_BUFFER_PADDING_SIZE};

/// JPEGAPP_MAX_RECORD (16 * 1024 * 1024).
const JPEGAPP_MAX_RECORD: u32 = 16 * 1024 * 1024;

/// JPEG APP0 marker code (low byte of 0xFFEn).
const APP0: u8 = 0xe0;
/// JPEG APP15 marker code.
const APP15: u8 = 0xef;

/// The jpegapp bitstream filter.
///
/// The sidecar is the raw bytes of the sidecar blob (the sidecar
/// AV_OPT_TYPE_BINARY option).  It is required and must not be empty,
/// mirroring upstream init.
#[derive(Debug, Clone)]
pub struct JpegAppBsf {
    sidecar: Vec<u8>,
    /// Read cursor into sidecar (like GetByteContext).
    pos: usize,
    /// Sticky read/validation error (s->read_error).
    read_error: i32,
    /// s->packet_index.
    packet_index: i64,
}

impl JpegAppBsf {
    /// Create a jpegapp BSF with the given sidecar payload.
    ///
    /// Mirrors the sidecar binary option; an empty sidecar is rejected at
    /// init, matching if (s->sidecar_len <= 0) return AVERROR(EINVAL).
    #[must_use]
    pub fn new(sidecar: Vec<u8>) -> Self {
        Self {
            sidecar,
            pos: 0,
            read_error: 0,
            packet_index: 0,
        }
    }

    fn bytes_left(&self) -> usize {
        self.sidecar.len().saturating_sub(self.pos)
    }

    fn get_be32(&mut self) -> Option<u32> {
        if self.bytes_left() < 4 {
            return None;
        }
        let b = u32::from_be_bytes([
            self.sidecar[self.pos],
            self.sidecar[self.pos + 1],
            self.sidecar[self.pos + 2],
            self.sidecar[self.pos + 3],
        ]);
        self.pos += 4;
        Some(b)
    }
}

/// jpeg_app_segment_len: validate one APP0..APP15 segment and return its
/// total length (2 marker + 2 length bytes + payload), or AVERROR_INVALIDDATA.
fn jpeg_app_segment_len(data: &[u8]) -> Result<usize, i32> {
    if data.len() < 4 || data[0] != 0xff || data[1] < APP0 || data[1] > APP15 {
        return Err(AVERROR_INVALIDDATA);
    }
    let len = rb16(&data[2..]) as usize;
    if len < 2 || len > data.len() - 2 {
        return Err(AVERROR_INVALIDDATA);
    }
    Ok(2 + len)
}

/// jpegapp_validate_payload: payload must be a sequence of complete
/// APP0..APP15 segments covering the whole record.
fn jpegapp_validate_payload(data: &[u8]) -> Result<(), i32> {
    let mut pos = 0usize;
    while pos < data.len() {
        let n = jpeg_app_segment_len(&data[pos..])?;
        pos += n;
    }
    Ok(())
}

impl BitstreamFilter for JpegAppBsf {
    fn init(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        // FFBitStreamFilter.p.codec_ids = { AV_CODEC_ID_MJPEG, AV_CODEC_ID_NONE }
        if par.codec_id != AV_CODEC_ID_MJPEG {
            return Err(averror(22));
        }
        if self.sidecar.is_empty() {
            // av_log(ctx, AV_LOG_ERROR, "Option sidecar is required\n");
            return Err(averror(22)); // AVERROR(EINVAL)
        }
        self.pos = 0;
        self.read_error = 0;
        self.packet_index = 0;
        Ok(())
    }

    fn filter(&mut self, packet: &AVPacket) -> Result<Option<AVPacket>, i32> {
        let mut ret = self.read_error;
        let mut rec_size: usize = 0;
        if ret == 0 {
            // jpegapp_read_record
            if self.bytes_left() == 0 {
                // av_log(ctx, AV_LOG_ERROR, "jpegapp: no sidecar record for packet %"PRId64"\n", s->packet_index);
                ret = AVERROR_INVALIDDATA;
            } else if self.bytes_left() < 4 {
                // av_log(ctx, AV_LOG_ERROR, "jpegapp: truncated length prefix\n");
                ret = AVERROR_INVALIDDATA;
            } else {
                let n = self.get_be32().unwrap();
                if n > JPEGAPP_MAX_RECORD {
                    // av_log(ctx, AV_LOG_ERROR, "jpegapp: record length %u too large\n", n);
                    ret = AVERROR_INVALIDDATA;
                } else if n != 0 {
                    let n_us = n as usize;
                    if n_us > self.bytes_left() {
                        // av_log(ctx, AV_LOG_ERROR, "jpegapp: truncated record payload\n");
                        ret = AVERROR_INVALIDDATA;
                    } else {
                        let payload = &self.sidecar[self.pos..self.pos + n_us];
                        if let Err(e) = jpegapp_validate_payload(payload) {
                            // av_log(ctx, AV_LOG_ERROR, "jpegapp: payload is not a sequence of APP0..APP15 segments\n");
                            ret = e;
                        } else {
                            rec_size = n_us;
                        }
                    }
                } else {
                    rec_size = 0;
                }
            }
        }
        self.packet_index += 1;
        if ret < 0 {
            self.read_error = ret;
            return Err(ret);
        }

        let data = packet.data();
        if data.len() < 2 || rb16(data) != 0xffd8 {
            // av_log(ctx, AV_LOG_ERROR, "jpegapp: packet is not JPEG (missing SOI)\n");
            // (do not set sticky read_error for this; C just returns error for this packet)
            return Err(AVERROR_INVALIDDATA);
        }

        let mut src_off: usize = 2;
        if rec_size >= 2
            && self.sidecar[self.pos] == 0xff
            && self.sidecar[self.pos + 1] == APP0
            && data.len() >= 4
            && data[2] == 0xff
            && data[3] == APP0
        {
            let skip = jpeg_app_segment_len(&data[2..]).map_err(|e| {
                // av_log(ctx, AV_LOG_ERROR, "jpegapp: existing APP0 is invalid or truncated\n");
                e
            })?;
            src_off = 2 + skip;
        }

        if rec_size == 0 {
            // av_packet_ref(out, in) - pass through unchanged
            return Ok(Some(packet.clone()));
        }

        // dst_size = 2 + rec_size + (in->size - src_off)
        let tail = data.len() - src_off;
        let dst_size = 2usize
            .checked_add(rec_size)
            .and_then(|v| v.checked_add(tail))
            .ok_or_else(|| averror(34))?;
        // C checks: if (in->size - src_off > INT_MAX - 2 - rec_size) return AVERROR(ERANGE)
        if tail > (i32::MAX as usize).saturating_sub(2).saturating_sub(rec_size) {
            return Err(averror(34));
        }

        let mut out = Vec::with_capacity(dst_size + AV_INPUT_BUFFER_PADDING_SIZE);
        out.extend_from_slice(&data[..2]);
        out.extend_from_slice(&self.sidecar[self.pos..self.pos + rec_size]);
        out.extend_from_slice(&data[src_off..]);

        // consume the record payload from the sidecar cursor
        self.pos += rec_size;

        debug_assert_eq!(out.len(), dst_size);
        Ok(Some(crate::packet_with_data(packet, out)))
    }

    fn name(&self) -> &'static str {
        "jpegapp"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_codec_core::codec_id::AV_CODEC_ID_MJPEG;

    fn mk_jpeg(app0: bool, tail: &[u8]) -> Vec<u8> {
        let mut v = vec![0xff, 0xd8];
        if app0 {
            // minimal APP0: ff e0 00 10 + 14 bytes payload
            v.extend_from_slice(&[0xff, 0xe0, 0x00, 0x10]);
            v.extend_from_slice(&[b'J', b'F', b'I', b'F', 0, 1, 1, 0, 0, 0, 0, 0, 0, 0]);
        }
        v.extend_from_slice(tail);
        v
    }

    fn sidecar_record(payload: &[u8]) -> Vec<u8> {
        let mut v = Vec::new();
        v.extend_from_slice(&(payload.len() as u32).to_be_bytes());
        v.extend_from_slice(payload);
        v
    }

    fn par() -> AVCodecParameters {
        AVCodecParameters::new(0, AV_CODEC_ID_MJPEG)
    }

    #[test]
    fn insert_app1_before_existing_app0() {
        // payload is APP1 (ff e1 00 04 00 00) - should be inserted and APP0 kept
        let app1 = [0xff, 0xe1, 0x00, 0x04, 0x00, 0x00];
        let mut bsf = JpegAppBsf::new(sidecar_record(&app1));
        bsf.init(&par()).unwrap();
        let pkt = AVPacket::new(&mk_jpeg(true, &[0xff, 0xd9]));
        let out = bsf.filter(&pkt).unwrap().unwrap();
        let d = out.data();
        assert_eq!(&d[..2], &[0xff, 0xd8]);
        assert_eq!(&d[2..8], &app1); // inserted APP1
        assert_eq!(&d[8..10], &[0xff, 0xe0]); // original APP0 follows
    }

    #[test]
    fn replace_app0_when_payload_starts_with_app0() {
        // payload starts with APP0 -> replace existing APP0
        let new_app0 = [0xff, 0xe0, 0x00, 0x04, 0x01, 0x02];
        let mut bsf = JpegAppBsf::new(sidecar_record(&new_app0));
        bsf.init(&par()).unwrap();
        let pkt = AVPacket::new(&mk_jpeg(true, &[0xff, 0xd9]));
        let out = bsf.filter(&pkt).unwrap().unwrap();
        let d = out.data();
        assert_eq!(&d[..2], &[0xff, 0xd8]);
        assert_eq!(&d[2..8], &new_app0);
        // old APP0 (len 0x10) should be gone, next is tail
        assert_eq!(&d[8..10], &[0xff, 0xd9]);
    }

    #[test]
    fn zero_length_passthrough() {
        let mut bsf = JpegAppBsf::new(sidecar_record(&[]));
        bsf.init(&par()).unwrap();
        let pkt = AVPacket::new(&mk_jpeg(true, &[0xff, 0xd9]));
        let out = bsf.filter(&pkt).unwrap().unwrap();
        assert_eq!(out.data(), pkt.data());
    }

    #[test]
    fn sticky_error_on_missing_record() {
        // Can't init with empty. Make a valid init with one record, consume it, then fail on second.
        let mut bsf = JpegAppBsf::new(sidecar_record(&[]));
        bsf.init(&par()).unwrap();
        let pkt = AVPacket::new(&mk_jpeg(false, &[0xff, 0xd9]));
        let _ = bsf.filter(&pkt).unwrap().unwrap(); // consumes record
        let err = bsf.filter(&pkt).unwrap_err();
        assert_eq!(err, AVERROR_INVALIDDATA);
        // sticky
        let err2 = bsf.filter(&pkt).unwrap_err();
        assert_eq!(err2, AVERROR_INVALIDDATA);
    }

    #[test]
    fn invalid_payload_rejected() {
        // truncated APP segment
        let mut bsf = JpegAppBsf::new(sidecar_record(&[0xff, 0xe1, 0x00]));
        bsf.init(&par()).unwrap();
        let pkt = AVPacket::new(&mk_jpeg(false, &[0xff, 0xd9]));
        let err = bsf.filter(&pkt).unwrap_err();
        assert_eq!(err, AVERROR_INVALIDDATA);
    }
}
