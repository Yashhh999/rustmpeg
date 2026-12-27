//! ASTC (Adaptive Scalable Texture Compression) demuxer - port of
//! `libavformat/astcdec.c` (`ff_astc_demuxer`), FFmpeg release/9.1.
//!
//! The `.astc` container is a single image: a 16-byte header (magic
//! `13 AB A1 5C`, block footprint `bx/by/bz`, 24-bit `w/h/dz`) followed by the
//! raw ASTC bitstream. The header becomes `codecpar.extradata`; the payload is
//! emitted as one keyframe packet sized
//! `ceil(w/bx) * ceil(h/by) * ceil(dz/bz) * 16`.
//!
//! A short payload is reported as `AVERROR_INVALIDDATA` (and latched in
//! `truncated`) rather than a clean EOF, matching upstream.

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_ASTC, AVMEDIA_TYPE_VIDEO};
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::pixfmt::AV_PIX_FMT_RGBA;
use rustmpeg_util::{av_reduce, AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational, pkt_flag};

use crate::pcm::av_get_packet;

/// `ASTC_HEADER_SIZE` (astcdec.c).
const ASTC_HEADER_SIZE: usize = 16;
/// `ASTC_BLOCK_BYTES` (astcdec.c).
const ASTC_BLOCK_BYTES: u64 = 16;
/// `AVPROBE_SCORE_MAX` (avformat.h).
const AVPROBE_SCORE_MAX: i32 = 100;

/// `astc_magic` (astcdec.c).
const ASTC_MAGIC: [u8; 4] = [0x13, 0xAB, 0xA1, 0x5C];

/// `AV_RL24` (intreadwrite.h).
fn rl24(b: &[u8], off: usize) -> u32 {
    u32::from(b[off]) | (u32::from(b[off + 1]) << 8) | (u32::from(b[off + 2]) << 16)
}

/// `ffio_read_size` (aviobuf.c): fill the buffer or fail.
fn read_exact(io: &mut dyn AvioRead, buf: &mut [u8]) -> Result<(), i32> {
    let mut filled = 0usize;
    while filled < buf.len() {
        match io.avio_read(&mut buf[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(e) => return Err(e),
        }
    }
    if filled == buf.len() {
        Ok(())
    } else {
        Err(AVERROR_INVALIDDATA)
    }
}

/// `avpriv_set_pts_info` reduced form.
fn set_pts_info(st: &mut rustmpeg_format_core::context::AVStream, num: u32, den: u32) {
    let (n, d, _exact) = av_reduce(i64::from(num), i64::from(den), i64::from(i32::MAX));
    if n > 0 && d > 0 {
        st.time_base = AVRational::new(n, d);
    }
}

/// `astc_probe` (libavformat/astcdec.c).
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    if data.len() >= ASTC_HEADER_SIZE && data[..4] == ASTC_MAGIC {
        AVPROBE_SCORE_MAX
    } else {
        0
    }
}

/// ASTC demuxer (`ff_astc_demuxer`).
#[derive(Debug, Default)]
pub struct AstcDemuxer {
    image_size: u64,
    truncated: bool,
}

impl AstcDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl InputFormat for AstcDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "astc"
    }

    fn long_name(&self) -> &'static str {
        "ASTC (Adaptive Scalable Texture Compression)"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let mut hdr = [0u8; ASTC_HEADER_SIZE];
        read_exact(io, &mut hdr)?;

        if hdr[..4] != ASTC_MAGIC {
            return Err(AVERROR_INVALIDDATA);
        }

        let bx = u64::from(hdr[4]);
        let by = u64::from(hdr[5]);
        let bz = u64::from(hdr[6]);
        let w = u64::from(rl24(&hdr, 7));
        let h = u64::from(rl24(&hdr, 10));
        let dz = u64::from(rl24(&hdr, 13));

        // The decoder only handles 2D images; a zero block size would divide
        // by zero when deriving the block count.
        if bx == 0 || by == 0 || bz == 0 || w == 0 || h == 0 || dz != 1 {
            return Err(AVERROR_INVALIDDATA);
        }

        // Multiply the block counts in 64 bits: the dimensions fit 24 bits but
        // their product overflows 32 bits for large images.
        let expected = ((w + bx - 1) / bx) * ((h + by - 1) / by) * ((dz + bz - 1) / bz) * ASTC_BLOCK_BYTES;
        if expected > i32::MAX as u64 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.image_size = expected;

        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        st.codecpar.codec_id = AV_CODEC_ID_ASTC;
        st.codecpar.width = w as i32;
        st.codecpar.height = h as i32;
        st.codecpar.format = AV_PIX_FMT_RGBA;
        st.codecpar.extradata = hdr.to_vec();

        // Single image container.
        st.duration = 1;
        set_pts_info(st, 1, 1);

        ctx.format_name = "astc".to_string();
        ctx.format_long_name = "ASTC (Adaptive Scalable Texture Compression)".to_string();
        Ok(())
    }

    fn read_packet(&mut self, _ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<AVPacket, i32> {
        // Keep reporting a detected truncation instead of falling through to
        // EOF: a caller that stops at the first error must not see the broken
        // image as a clean end of stream.
        if self.truncated {
            return Err(AVERROR_INVALIDDATA);
        }
        if self.image_size == 0 {
            return Err(AVERROR_EOF);
        }

        let size = self.image_size as i32;
        let mut pkt = match av_get_packet(io, size) {
            Ok(p) => p,
            // A payload that is missing entirely reads as EOF, which has to be
            // reported as the truncation it is rather than a valid end.
            Err(AVERROR_EOF) => {
                self.truncated = true;
                return Err(AVERROR_INVALIDDATA);
            }
            Err(e) => return Err(e),
        };

        if pkt.size() as u64 != self.image_size {
            // Short read: truncated image.
            self.truncated = true;
            return Err(AVERROR_INVALIDDATA);
        }

        self.image_size = 0;
        pkt.stream_index = 0;
        pkt.flags |= pkt_flag::KEY;
        Ok(pkt)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_rejects_short() {
        assert_eq!(probe_bytes(&[0x13, 0xAB, 0xA1]), 0);
        assert_eq!(probe_bytes(&[]), 0);
    }

    #[test]
    fn probe_accepts_magic() {
        let mut data = [0u8; 16];
        data[..4].copy_from_slice(&ASTC_MAGIC);
        assert_eq!(probe_bytes(&data), AVPROBE_SCORE_MAX);
    }

    #[test]
    fn header_sizes_payload() {
        // 4x4 image, 4x4 blocks -> 1 block -> 16 bytes.
        let mut hdr = [0u8; 16];
        hdr[..4].copy_from_slice(&ASTC_MAGIC);
        hdr[4] = 4;
        hdr[5] = 4;
        hdr[6] = 1;
        hdr[7] = 4; // w = 4
        hdr[10] = 4; // h = 4
        hdr[13] = 1; // dz = 1
        let mut data = hdr.to_vec();
        data.extend(std::iter::repeat(0x5Au8).take(16));

        let mut demux = AstcDemuxer::new();
        let mut ctx = AVFormatContext::new("x.astc");
        let mut io = rustmpeg_format_core::avio::MemoryIo::from_slice(&data);
        demux.read_header(&mut ctx, &mut io).unwrap();
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.width, 4);
        assert_eq!(st.codecpar.height, 4);
        assert_eq!(st.codecpar.extradata.len(), 16);
        assert_eq!(st.duration, 1);
        assert_eq!(st.time_base, AVRational::new(1, 1));

        let pkt = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(pkt.size(), 16);
        assert!(pkt.is_key());
        assert_eq!(demux.read_packet(&mut ctx, &mut io).unwrap_err(), AVERROR_EOF);
    }
}
