//! ASTC (Adaptive Scalable Texture Compression) demuxer - port of
//! `libavformat/astcdec.c` (`ff_astc_demuxer`), FFmpeg release/9.1.
//!
//! The `.astc` container is a single image: a 16-byte header (magic
//! `13 AB A1 5C`, block footprint `bx/by/bz`, 24-bit little-endian
//! `w/h/dz`) followed by the raw ASTC bitstream. The header is exposed as
//! `codecpar.extradata`; the payload is emitted as one keyframe packet sized
//! `ceil(w/bx) * ceil(h/by) * ceil(dz/bz) * 16` bytes.
//!
//! `astc_probe` scores `AVPROBE_SCORE_MAX` (100) for any buffer of at least
//! 16 bytes starting with the magic; the geometry is only validated in
//! `read_header`. A short payload is reported as `AVERROR_INVALIDDATA` (and
//! latched in `truncated`) rather than a clean EOF, matching upstream.
//!
//! `AVInputFormat` registration (astcdec.c):
//!
//! ```text
//! name            "astc"
//! long_name       "ASTC (Adaptive Scalable Texture Compression)"
//! mime_type       "image/astc"
//! extensions      "astc"
//! flags           AVFMT_NOTIMESTAMPS (0x0080)
//! priv_data_size  sizeof(ASTCDemuxerContext)  (u64 image_size + int truncated)
//! read_probe      astc_probe
//! read_header     astc_read_header
//! read_packet     astc_read_packet
//! ```
//!
//! Documented limits:
//! * The local [`InputFormat`] trait has no `mime_type`, `extensions`,
//!   `flags` or `priv_data_size` fields; the registration above is
//!   represented by the constants and the struct layout here.
//! * `av_log` diagnostics ("Not an ASTC file (bad magic).", "Invalid ASTC
//!   header: ...", "ASTC image is too large (...)", "Truncated ASTC image:
//!   ...") are not emitted: the local framework has no logging sink in the
//!   demuxer path. The exact error codes are preserved.
//! * `ff_alloc_extradata` zero-pads `AV_INPUT_BUFFER_PADDING_SIZE` (64) bytes
//!   past the extradata; the local `AVCodecParameters` contract leaves that
//!   padding to the reader (extradata is a plain `Vec<u8>` here).
//! * The C demuxer leaves `pkt->time_base` to the framework (which resets it
//!   before every `read_packet`). The local crate convention (see `ktx`,
//!   `hca`, ...) is for the demuxer to expose the stream time base on the
//!   packet, so `read_packet` sets it; every other packet field is the
//!   literal C value.
//! * `avformat_new_stream` upstream initialises `codecpar` via
//!   `avcodec_parameters_defaults` (profile/level = -99, format = -1); the
//!   local `AVStream::new` uses `AVCodecParameters::default()` (all zero).
//!   This port only touches the fields the C demuxer touches.

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_ASTC, AVMEDIA_TYPE_VIDEO};
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, AVStream, InputFormat};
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

/// `AV_RL24` (intreadwrite.h): little-endian 24-bit read.
fn rl24(b: &[u8], off: usize) -> u32 {
    u32::from(b[off]) | (u32::from(b[off + 1]) << 8) | (u32::from(b[off + 2]) << 16)
}

/// `ffio_read_size` (aviobuf.c): one `avio_read` call, then
///
/// ```text
/// if (ret == size) return ret;
/// if (ret < 0 && ret != AVERROR_EOF) return ret;
/// return AVERROR_INVALIDDATA;
/// ```
fn ffio_read_size(io: &mut dyn AvioRead, buf: &mut [u8]) -> Result<(), i32> {
    match io.avio_read(buf) {
        Ok(n) if n == buf.len() => Ok(()),
        Ok(_) => Err(AVERROR_INVALIDDATA),
        Err(e) if e != AVERROR_EOF => Err(e),
        Err(_) => Err(AVERROR_INVALIDDATA),
    }
}

/// `avpriv_set_pts_info(st, pts_wrap_bits, num, den)`: assigns the reduced
/// time base and the wrap bits when the reduction is a valid rational,
/// otherwise leaves the stream untouched.
fn set_pts_info(st: &mut AVStream, pts_wrap_bits: i32, num: u32, den: u32) {
    let (n, d, _exact) = av_reduce(i64::from(num), i64::from(den), i64::from(i32::MAX));
    if n > 0 && d > 0 {
        st.time_base = AVRational::new(n, d);
        st.pts_wrap_bits = pts_wrap_bits;
    }
}

/// `astc_probe` (astcdec.c): the magic alone scores `AVPROBE_SCORE_MAX`
/// once the buffer is at least `ASTC_HEADER_SIZE` bytes; the geometry is
/// not checked here.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    if data.len() >= ASTC_HEADER_SIZE && data[..4] == ASTC_MAGIC {
        AVPROBE_SCORE_MAX
    } else {
        0
    }
}

/// `ASTCDemuxerContext` (astcdec.c).
#[derive(Debug, Default)]
pub struct AstcDemuxer {
    /// `uint64_t image_size`: bytes of the single image still to read.
    image_size: u64,
    /// `int truncated`: latched once a short payload was detected.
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
        // if (ffio_read_size(pb, hdr, ASTC_HEADER_SIZE) < 0)
        //     return AVERROR_INVALIDDATA;
        ffio_read_size(io, &mut hdr).map_err(|_| AVERROR_INVALIDDATA)?;

        // if (memcmp(hdr, astc_magic, sizeof(astc_magic))) { ... }
        if hdr[..4] != ASTC_MAGIC {
            return Err(AVERROR_INVALIDDATA);
        }

        let bx = u32::from(hdr[4]);
        let by = u32::from(hdr[5]);
        let bz = u32::from(hdr[6]);
        let w = rl24(&hdr, 7);
        let h = rl24(&hdr, 10);
        let dz = rl24(&hdr, 13);

        // Validate the geometry before trusting it to size the packet: the
        // decoder only handles 2D images, and a zero block size would divide
        // by zero when deriving the block count.
        if bx == 0 || by == 0 || bz == 0 || w == 0 || h == 0 || dz != 1 {
            return Err(AVERROR_INVALIDDATA);
        }

        // Multiply the block counts in 64 bits: the dimensions fit 24 bits,
        // but their product overflows 32 bits for large images, and a wrapped
        // result would under-size the packet, or wrap to zero and look like
        // EOF. dz == 1 (enforced above) keeps the third factor at 1, so the
        // product is at most 0xFFFFFF * 0xFFFFFF * 16 and cannot overflow.
        let expected = ((u64::from(w) + u64::from(bx) - 1) / u64::from(bx))
            * ((u64::from(h) + u64::from(by) - 1) / u64::from(by))
            * ((u64::from(dz) + u64::from(bz) - 1) / u64::from(bz))
            * ASTC_BLOCK_BYTES;
        if expected > i32::MAX as u64 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.image_size = expected;

        // st = avformat_new_stream(s, NULL);
        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        st.codecpar.codec_id = AV_CODEC_ID_ASTC;
        st.codecpar.width = w as i32;
        st.codecpar.height = h as i32;
        st.codecpar.format = AV_PIX_FMT_RGBA;

        // ff_alloc_extradata(st->codecpar, ASTC_HEADER_SIZE) + memcpy.
        st.codecpar.extradata = hdr.to_vec();

        // Single image container.
        st.duration = 1;
        set_pts_info(st, 64, 1, 1);

        ctx.format_name = "astc".to_string();
        ctx.format_long_name = "ASTC (Adaptive Scalable Texture Compression)".to_string();
        Ok(())
    }

    fn read_packet(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<AVPacket, i32> {
        // Keep reporting a detected truncation instead of falling through to
        // EOF: a caller that stops at the first error must not see the broken
        // image as a clean end of stream.
        if self.truncated {
            return Err(AVERROR_INVALIDDATA);
        }

        if self.image_size == 0 {
            return Err(AVERROR_EOF);
        }

        // Read exactly one image worth of blocks; a short read means the input
        // is truncated, and any trailing data is not part of this image. A
        // payload that is missing entirely reads as EOF, which has to be
        // reported as the truncation it is rather than as the end of a valid
        // stream.
        //
        // C: ret = av_get_packet(s->pb, pkt, astc->image_size);
        //    if (ret == AVERROR_EOF) ret = 0;
        //    if (ret < 0) return ret;
        //    if (ret != astc->image_size) { ...truncated... }
        // The local av_get_packet reports an immediate EOF as
        // Err(AVERROR_EOF) and a short read as Ok(pkt) with pkt.size() <
        // image_size; both land in the truncation branch.
        let size = self.image_size as i32; // <= i32::MAX, checked in read_header
        let mut pkt = match av_get_packet(io, size) {
            Ok(p) => p,
            Err(AVERROR_EOF) => {
                self.truncated = true;
                return Err(AVERROR_INVALIDDATA);
            }
            Err(e) => return Err(e),
        };

        if pkt.size() as u64 != self.image_size {
            self.truncated = true;
            return Err(AVERROR_INVALIDDATA);
        }

        self.image_size = 0;
        pkt.stream_index = 0;
        pkt.flags |= pkt_flag::KEY;
        // Local convention: expose the stream time base on the packet (the C
        // demuxer leaves pkt->time_base to the framework).
        pkt.time_base = ctx
            .streams
            .first()
            .map_or(AVRational::new(0, 1), |st| st.time_base);
        Ok(pkt)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_format_core::avio::MemoryIo;
    use rustmpeg_util::AV_NOPTS_VALUE;

    /// A minimal `AvioRead` that fails with a chosen error.
    struct ErrIo(i32);
    impl AvioRead for ErrIo {
        fn avio_read(&mut self, _buf: &mut [u8]) -> Result<usize, i32> {
            Err(self.0)
        }
        fn avio_read_line(&mut self, _buf: &mut [u8]) -> Result<usize, i32> {
            Err(self.0)
        }
        fn avio_seek(&mut self, _offset: i64, _whence: i32) -> Result<i64, i32> {
            Err(self.0)
        }
        fn avio_tell(&mut self) -> i64 {
            0
        }
        fn avio_size(&self) -> i64 {
            0
        }
        fn avio_eof(&self) -> bool {
            false
        }
    }

    fn header(bx: u8, by: u8, bz: u8, w: u32, h: u32, dz: u32) -> Vec<u8> {
        let mut hdr = [0u8; ASTC_HEADER_SIZE];
        hdr[..4].copy_from_slice(&ASTC_MAGIC);
        hdr[4] = bx;
        hdr[5] = by;
        hdr[6] = bz;
        hdr[7..10].copy_from_slice(&w.to_le_bytes()[..3]);
        hdr[10..13].copy_from_slice(&h.to_le_bytes()[..3]);
        hdr[13..16].copy_from_slice(&dz.to_le_bytes()[..3]);
        hdr.to_vec()
    }

    #[test]
    fn probe_rejects_short() {
        assert_eq!(probe_bytes(&[0x13, 0xAB, 0xA1]), 0);
        assert_eq!(probe_bytes(&[]), 0);
        assert_eq!(probe_bytes(&[0x13, 0xAB, 0xA1, 0x5C]), 0);
    }

    #[test]
    fn probe_accepts_magic() {
        let mut data = [0u8; 16];
        data[..4].copy_from_slice(&ASTC_MAGIC);
        assert_eq!(probe_bytes(&data), AVPROBE_SCORE_MAX);
        // The geometry is irrelevant to the probe.
        assert_eq!(probe_bytes(&header(0, 0, 0, 0, 0, 0)), AVPROBE_SCORE_MAX);
    }

    #[test]
    fn rl24_little_endian() {
        let b = [0x01, 0x02, 0x03, 0x04];
        assert_eq!(rl24(&b, 0), 0x03_02_01);
        assert_eq!(rl24(&b, 1), 0x04_03_02);
    }

    #[test]
    fn ffio_read_size_semantics() {
        // Full read.
        let data = header(4, 4, 1, 4, 4, 1);
        let mut io = MemoryIo::from_slice(&data);
        let mut buf = [0u8; 16];
        assert_eq!(ffio_read_size(&mut io, &mut buf), Ok(()));
        assert_eq!(buf, data[..16]);

        // Short read (EOF) -> AVERROR_INVALIDDATA.
        let mut io = MemoryIo::from_slice(&data[..8]);
        let mut buf = [0u8; 16];
        assert_eq!(ffio_read_size(&mut io, &mut buf), Err(AVERROR_INVALIDDATA));

        // A hard error other than EOF propagates unchanged.
        let mut io = ErrIo(-5); // AVERROR(EIO)
        let mut buf = [0u8; 16];
        assert_eq!(ffio_read_size(&mut io, &mut buf), Err(-5));
    }

    #[test]
    fn header_sizes_payload() {
        // 4x4 image, 4x4 blocks -> 1 block -> 16 bytes.
        let mut data = header(4, 4, 1, 4, 4, 1);
        data.extend(std::iter::repeat_n(0x5Au8, 16));

        let mut demux = AstcDemuxer::new();
        let mut ctx = AVFormatContext::new("x.astc");
        let mut io = MemoryIo::from_slice(&data);
        demux.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(ctx.format_name, "astc");
        assert_eq!(
            ctx.format_long_name,
            "ASTC (Adaptive Scalable Texture Compression)"
        );
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_VIDEO);
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_ASTC);
        assert_eq!(st.codecpar.codec_tag, 0);
        assert_eq!(st.codecpar.width, 4);
        assert_eq!(st.codecpar.height, 4);
        assert_eq!(st.codecpar.format, AV_PIX_FMT_RGBA);
        assert_eq!(st.codecpar.extradata, data[..16]);
        assert_eq!(st.duration, 1);
        assert_eq!(st.time_base, AVRational::new(1, 1));
        assert_eq!(st.pts_wrap_bits, 64);

        let pkt = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(pkt.stream_index, 0);
        assert_eq!(pkt.size(), 16);
        assert_eq!(pkt.pos, 16);
        assert!(pkt.is_key());
        assert_eq!(pkt.pts, AV_NOPTS_VALUE);
        assert_eq!(pkt.dts, AV_NOPTS_VALUE);
        assert_eq!(pkt.duration, 0);
        assert_eq!(pkt.time_base, AVRational::new(1, 1));
        assert_eq!(pkt.data(), &data[16..]);
        // Single image: the next read is a clean EOF.
        assert_eq!(
            demux.read_packet(&mut ctx, &mut io).unwrap_err(),
            AVERROR_EOF
        );
    }

    #[test]
    fn header_rejects_bad_geometry() {
        for (bx, by, bz, w, h, dz) in [
            (0, 4, 1, 4, 4, 1),
            (4, 0, 1, 4, 4, 1),
            (4, 4, 0, 4, 4, 1),
            (4, 4, 1, 0, 4, 1),
            (4, 4, 1, 4, 0, 1),
            (4, 4, 1, 4, 4, 2),
        ] {
            let data = header(bx, by, bz, w, h, dz);
            let mut demux = AstcDemuxer::new();
            let mut ctx = AVFormatContext::new("x.astc");
            let mut io = MemoryIo::from_slice(&data);
            assert_eq!(
                demux.read_header(&mut ctx, &mut io),
                Err(AVERROR_INVALIDDATA),
                "bx={bx} by={by} bz={bz} w={w} h={h} dz={dz}"
            );
            assert!(ctx.streams.is_empty());
        }
    }

    #[test]
    fn header_rejects_bad_magic_and_short() {
        let mut bad = header(4, 4, 1, 4, 4, 1);
        bad[0] = 0;
        let mut demux = AstcDemuxer::new();
        let mut ctx = AVFormatContext::new("x.astc");
        let mut io = MemoryIo::from_slice(&bad);
        assert_eq!(
            demux.read_header(&mut ctx, &mut io),
            Err(AVERROR_INVALIDDATA)
        );

        let short = header(4, 4, 1, 4, 4, 1)[..8].to_vec();
        let mut demux = AstcDemuxer::new();
        let mut ctx = AVFormatContext::new("x.astc");
        let mut io = MemoryIo::from_slice(&short);
        assert_eq!(
            demux.read_header(&mut ctx, &mut io),
            Err(AVERROR_INVALIDDATA)
        );
    }

    #[test]
    fn header_rejects_oversized_image() {
        // 0xFFFFFF x 0xFFFFFF with 1x1 blocks overflows INT_MAX.
        let data = header(1, 1, 1, 0xFF_FF_FF, 0xFF_FF_FF, 1);
        let mut demux = AstcDemuxer::new();
        let mut ctx = AVFormatContext::new("x.astc");
        let mut io = MemoryIo::from_slice(&data);
        assert_eq!(
            demux.read_header(&mut ctx, &mut io),
            Err(AVERROR_INVALIDDATA)
        );
    }

    #[test]
    fn truncation_is_latched() {
        // Header promises 16 bytes, only 8 are present.
        let mut data = header(4, 4, 1, 4, 4, 1);
        data.extend(std::iter::repeat_n(0x5Au8, 8));
        let mut demux = AstcDemuxer::new();
        let mut ctx = AVFormatContext::new("x.astc");
        let mut io = MemoryIo::from_slice(&data);
        demux.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(
            demux.read_packet(&mut ctx, &mut io).unwrap_err(),
            AVERROR_INVALIDDATA
        );
        // The truncation is sticky: still INVALIDDATA, never EOF.
        assert_eq!(
            demux.read_packet(&mut ctx, &mut io).unwrap_err(),
            AVERROR_INVALIDDATA
        );
    }

    #[test]
    fn missing_payload_is_truncation() {
        // Header only: the payload read hits EOF immediately.
        let data = header(4, 4, 1, 4, 4, 1);
        let mut demux = AstcDemuxer::new();
        let mut ctx = AVFormatContext::new("x.astc");
        let mut io = MemoryIo::from_slice(&data);
        demux.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(
            demux.read_packet(&mut ctx, &mut io).unwrap_err(),
            AVERROR_INVALIDDATA
        );
    }

    #[test]
    fn trailing_data_is_ignored() {
        let mut data = header(4, 4, 1, 4, 4, 1);
        data.extend(std::iter::repeat_n(0x5Au8, 16));
        data.extend_from_slice(&[1, 2, 3, 4]);
        let mut demux = AstcDemuxer::new();
        let mut ctx = AVFormatContext::new("x.astc");
        let mut io = MemoryIo::from_slice(&data);
        demux.read_header(&mut ctx, &mut io).unwrap();
        let pkt = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(pkt.size(), 16);
        assert_eq!(
            demux.read_packet(&mut ctx, &mut io).unwrap_err(),
            AVERROR_EOF
        );
    }
}
