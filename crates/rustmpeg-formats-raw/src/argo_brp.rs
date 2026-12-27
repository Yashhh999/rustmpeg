//! Argonaut Games BRP demuxer - port of `libavformat/argo_brp.c`
//! (`ff_argo_brp_demuxer`, FFmpeg release/9.1).
//!
//! A BRP file is a sequence of blocks grouped into up to 32 streams. All
//! fields are little endian:
//!
//! ```text
//! file header (12 bytes)
//!   u32  'BRPP'
//!   u32  num_streams          (<= 32)
//!   u32  byte_rate
//! [stream header (20 bytes)] x num_streams
//!   u32  codec_id             'BVID' | 'BASF' | 'MASK' | other
//!   u32  id                   (must equal the stream index)
//!   u32  duration_ms
//!   u32  byte_rate
//!   u32  extradata_size
//!   [extradata]               16 (BVID) / 24 (BASF) / 12 (MASK) bytes,
//!                             or extradata_size bytes skipped for other codecs
//! [block] x ...
//!   i32  stream_id            (-1 terminates the file)
//!   u32  start_ms
//!   u32  size                 (payload bytes; BASF includes its 20-byte
//!                              ASF chunk header)
//!   [payload]
//! ```
//!
//! The BVID extradata is a 16-byte `ArgoBVIDHeader` (num_frames, width,
//! height, depth). The BASF extradata is a 24-byte `ArgoASFFileHeader`
//! (see [`crate::argo_asf`]); the first BASF block additionally carries a
//! 20-byte `ArgoASFChunkHeader`. The MASK extradata is a 12-byte
//! `ArgoMASKHeader` (num_frames, width, height).
//!
//! Timestamps are in milliseconds (`time_base` 1/1000), except for BASF
//! streams whose time base is rescaled to 1/sample_rate by
//! `ff_argo_asf_fill_stream()`. After the stream headers, the demuxer scans
//! up to `BRP_BASF_LOOKAHEAD` (10) block headers for the first BASF block so
//! it can fill in the audio stream parameters; it then seeks back. The
//! "Special Case Hack" bumps ASF v1.1 to v1.2 when the BASF block is not
//! first, so the chunk header's sample rate is used as-is.
//!
//! There is no BRP muxer in FFmpeg 9.1.

#![allow(clippy::cast_possible_truncation, clippy::cast_sign_loss, clippy::cast_possible_wrap)]

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{
    AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, AVPacket, AVRational, AvRounding,
    av_rescale_rnd, mktag,
};

use crate::argo_asf as asf;
use crate::argo_asf::{ArgoAsfChunkHeader, ArgoAsfFileHeader};
use crate::pcm::av_get_packet;

/// `BRP_TAG`: `MKTAG('B','R','P','P')`.
pub const BRP_TAG: u32 = mktag(b'B', b'R', b'P', b'P') as u32;
/// `BRP_FILE_HEADER_SIZE`.
pub const BRP_FILE_HEADER_SIZE: usize = 12;
/// `BRP_BLOCK_HEADER_SIZE`.
pub const BRP_BLOCK_HEADER_SIZE: usize = 12;
/// `BRP_STREAM_HEADER_SIZE`.
pub const BRP_STREAM_HEADER_SIZE: usize = 20;
/// `BRP_MAX_STREAMS`: soft cap, but even this is overkill.
pub const BRP_MAX_STREAMS: usize = 32;
/// `BRP_BASF_LOOKAHEAD`: how many blocks to search for the first BASF one.
pub const BRP_BASF_LOOKAHEAD: i32 = 10;
/// `BVID_HEADER_SIZE`.
pub const BVID_HEADER_SIZE: usize = 16;
/// `MASK_HEADER_SIZE`.
pub const MASK_HEADER_SIZE: usize = 12;
/// `BRP_MIN_BUFFER_SIZE`: `FFMAX3(FFMAX3(FILE, BLOCK, STREAM), BVID, MASK)`.
pub const BRP_MIN_BUFFER_SIZE: usize = 20;
/// `FFMAX(BRP_MIN_BUFFER_SIZE, ASF_MIN_BUFFER_SIZE)`: the `read_header` buffer.
const BRP_HEADER_BUF_SIZE: usize = 24;

/// `AVPROBE_SCORE_EXTENSION`.
const AVPROBE_SCORE_EXTENSION: i32 = 50;

/// `BRP_CODEC_ID_BVID`: `MKTAG('B','V','I','D')`.
pub const BRP_CODEC_ID_BVID: u32 = mktag(b'B', b'V', b'I', b'D') as u32;
/// `BRP_CODEC_ID_BASF`: `MKTAG('B','A','S','F')`.
pub const BRP_CODEC_ID_BASF: u32 = mktag(b'B', b'A', b'S', b'F') as u32;
/// `BRP_CODEC_ID_MASK`: `MKTAG('M','A','S','K')`.
pub const BRP_CODEC_ID_MASK: u32 = mktag(b'M', b'A', b'S', b'K') as u32;

/// `ArgoBRPFileHeader`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ArgoBrpFileHeader {
    pub magic: u32,
    pub num_streams: u32,
    pub byte_rate: u32,
}

/// `ArgoBRPBlockHeader`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ArgoBrpBlockHeader {
    pub stream_id: i32,
    pub start_ms: u32,
    pub size: u32,
}

/// `ArgoBVIDHeader`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ArgoBvidHeader {
    pub num_frames: u32,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
}

/// `ArgoMASKHeader`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ArgoMaskHeader {
    pub num_frames: u32,
    pub width: u32,
    pub height: u32,
}

/// The `extradata` union of `ArgoBRPStreamHeader`.
///
/// C declares a union of `ArgoBVIDHeader` / `ArgoASFFileHeader` /
/// `ArgoMASKHeader`; only the member matching `codec_id` is ever read, so
/// the three are modelled as independent fields.
#[derive(Debug, Clone, Default)]
pub struct ArgoBrpStreamExtradata {
    /// Used when `codec_id == BRP_CODEC_ID_BVID`.
    pub bvid: ArgoBvidHeader,
    /// Used when `codec_id == BRP_CODEC_ID_BASF`.
    pub basf: ArgoAsfFileHeader,
    /// Used when `codec_id == BRP_CODEC_ID_MASK`.
    pub mask: ArgoMaskHeader,
}

/// `ArgoBRPStreamHeader`.
#[derive(Debug, Clone, Default)]
pub struct ArgoBrpStreamHeader {
    pub codec_id: u32,
    pub id: u32,
    pub duration_ms: u32,
    pub byte_rate: u32,
    pub extradata_size: u32,
    pub extradata: ArgoBrpStreamExtradata,
}

/// Zero-padded little-endian `AV_RL32` (the probe buffer is NUL padded in C,
/// so short inputs read as zero).
#[inline]
fn rl32(buf: &[u8], off: usize) -> u32 {
    let b = |i: usize| buf.get(i).copied().unwrap_or(0);
    u32::from_le_bytes([b(off), b(off + 1), b(off + 2), b(off + 3)])
}

/// `ffio_read_size` (aviobuf.c, 9.1): read exactly `buf.len()` bytes or
/// return `AVERROR_INVALIDDATA` (a short read is invalid data, not EOF).
fn ffio_read_size(io: &mut dyn AvioRead, buf: &mut [u8]) -> Result<(), i32> {
    let size = buf.len();
    let mut filled = 0usize;
    while filled < size {
        match io.avio_read(&mut buf[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(e) if e == AVERROR_EOF => break,
            Err(e) => return Err(e),
        }
    }
    if filled == size {
        Ok(())
    } else {
        Err(AVERROR_INVALIDDATA)
    }
}

/// Parse a `ArgoBRPFileHeader` from a 12-byte buffer.
#[must_use]
pub fn parse_file_header(buf: &[u8]) -> ArgoBrpFileHeader {
    ArgoBrpFileHeader {
        magic: rl32(buf, 0),
        num_streams: rl32(buf, 4),
        byte_rate: rl32(buf, 8),
    }
}

/// Parse a `ArgoBRPStreamHeader` (the 5 header fields) from a 20-byte buffer.
#[must_use]
pub fn parse_stream_header(buf: &[u8]) -> ArgoBrpStreamHeader {
    ArgoBrpStreamHeader {
        codec_id: rl32(buf, 0),
        id: rl32(buf, 4),
        duration_ms: rl32(buf, 8),
        byte_rate: rl32(buf, 12),
        extradata_size: rl32(buf, 16),
        extradata: ArgoBrpStreamExtradata::default(),
    }
}

/// Parse an `ArgoBRPBlockHeader` from a 12-byte buffer.
#[must_use]
pub fn parse_block_header(buf: &[u8]) -> ArgoBrpBlockHeader {
    ArgoBrpBlockHeader {
        // uint32_t -> int32_t (two's complement wrap).
        stream_id: rl32(buf, 0) as i32,
        start_ms: rl32(buf, 4),
        size: rl32(buf, 8),
    }
}

/// Parse an `ArgoBVIDHeader` from a 16-byte buffer.
#[must_use]
pub fn parse_bvid_header(buf: &[u8]) -> ArgoBvidHeader {
    ArgoBvidHeader {
        num_frames: rl32(buf, 0),
        width: rl32(buf, 4),
        height: rl32(buf, 8),
        depth: rl32(buf, 12),
    }
}

/// Parse an `ArgoMASKHeader` from a 12-byte buffer.
#[must_use]
pub fn parse_mask_header(buf: &[u8]) -> ArgoMaskHeader {
    ArgoMaskHeader {
        num_frames: rl32(buf, 0),
        width: rl32(buf, 4),
        height: rl32(buf, 8),
    }
}

/// `argo_brp_probe`.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    if rl32(data, 0) != BRP_TAG {
        return 0;
    }
    AVPROBE_SCORE_EXTENSION + 1
}

/// `read_extradata` (argo_brp.c).
///
/// Reads the codec-specific extradata into `buf` (which must be at least
/// `BVID_HEADER_SIZE` / `ASF_FILE_HEADER_SIZE` / `MASK_HEADER_SIZE` bytes).
/// Returns `Ok(1)` for an unknown codec id (after skipping
/// `hdr.extradata_size` bytes), `Ok(0)` on success.
pub fn read_extradata(
    hdr: &ArgoBrpStreamHeader,
    io: &mut dyn AvioRead,
    buf: &mut [u8],
) -> Result<i32, i32> {
    let size: u32 = if hdr.codec_id == BRP_CODEC_ID_BVID {
        BVID_HEADER_SIZE as u32
    } else if hdr.codec_id == BRP_CODEC_ID_BASF {
        asf::ASF_FILE_HEADER_SIZE as u32
    } else if hdr.codec_id == BRP_CODEC_ID_MASK {
        MASK_HEADER_SIZE as u32
    } else {
        // avpriv_request_sample(s, "BRP codec id 0x%x", hdr->codec_id);
        // avio_skip: the int64_t result is truncated to the int return type.
        let ret = io.avio_seek(i64::from(hdr.extradata_size), 1)?;
        if ret < 0 {
            return Err(ret as i32);
        }
        return Ok(1);
    };

    if hdr.extradata_size != size {
        // av_log(s, AV_LOG_ERROR, "Invalid %s extradata size %u, expected %u\n", ...)
        return Err(AVERROR_INVALIDDATA);
    }

    debug_assert!(buf.len() >= size as usize); // av_assert0(bufsz >= size)

    ffio_read_size(io, &mut buf[..size as usize])?;
    Ok(0)
}

/// `ArgoBRPDemuxContext` (`ff_argo_brp_demuxer` private data).
#[derive(Debug, Default)]
pub struct ArgoBrpDemuxer {
    fhdr: ArgoBrpFileHeader,
    streams: [ArgoBrpStreamHeader; BRP_MAX_STREAMS],
    basf: BasfState,
}

/// The `basf` sub-struct of `ArgoBRPDemuxContext`.
#[derive(Debug, Default)]
struct BasfState {
    index: i32,
    ckhdr: ArgoAsfChunkHeader,
}

impl ArgoBrpDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl InputFormat for ArgoBrpDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "argo_brp"
    }

    fn long_name(&self) -> &'static str {
        "Argonaut Games BRP"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let mut buf = [0u8; BRP_HEADER_BUF_SIZE];

        ffio_read_size(io, &mut buf[..BRP_FILE_HEADER_SIZE])?;
        self.fhdr = parse_file_header(&buf);

        if self.fhdr.magic != BRP_TAG {
            return Err(AVERROR_INVALIDDATA);
        }

        if self.fhdr.num_streams > BRP_MAX_STREAMS as u32 {
            // avpriv_request_sample(s, ">%d streams", BRP_MAX_STREAMS);
            return Err(AVERROR_PATCHWELCOME);
        }

        // Build the stream info.
        self.basf.index = -1;
        for i in 0..self.fhdr.num_streams as usize {
            // avformat_new_stream(s, NULL)
            ctx.new_stream();

            ffio_read_size(io, &mut buf[..BRP_STREAM_HEADER_SIZE])?;
            let hdr = parse_stream_header(&buf);

            // This should always be the case.
            if hdr.id != i as u32 {
                return Err(AVERROR_INVALIDDATA);
            }

            let st = &mut ctx.streams[i];
            // avpriv_set_pts_info(st, 64, 1, 1000);
            st.time_base = AVRational::new(1, 1000);
            st.pts_wrap_bits = 64;
            // Timestamps are in milliseconds.
            st.duration = i64::from(hdr.duration_ms);
            // C: uint32_t * int wraps at 32 bits before the int64_t store.
            st.codecpar.bit_rate = i64::from(hdr.byte_rate.wrapping_mul(8));

            self.streams[i] = hdr;

            let ret = read_extradata(&self.streams[i], io, &mut buf)?;
            if ret > 0 {
                st.codecpar.codec_type = AVMEDIA_TYPE_UNKNOWN;
                continue;
            }

            if self.streams[i].codec_id == BRP_CODEC_ID_BVID {
                let bvid = parse_bvid_header(&buf);

                st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
                st.codecpar.codec_id = AV_CODEC_ID_ARGO;

                self.streams[i].extradata.bvid = bvid;

                if bvid.num_frames == 0 {
                    return Err(AVERROR_INVALIDDATA);
                }

                // These are from 1990's games, sanity check this.
                if bvid.width >= 65536
                    || bvid.height >= 65536
                    || bvid.depth > 24
                    || bvid.depth % 8 != 0
                {
                    return Err(AVERROR_INVALIDDATA);
                }

                st.codecpar.width = bvid.width as i32;
                st.codecpar.height = bvid.height as i32;
                st.nb_frames = i64::from(bvid.num_frames);
                st.codecpar.bits_per_coded_sample = bvid.depth as i32;
            } else if self.streams[i].codec_id == BRP_CODEC_ID_BASF {
                /*
                 * It would make the demuxer significantly more complicated
                 * to support multiple BASF streams. I've never seen a file
                 * with more than one.
                 */
                if self.basf.index >= 0 {
                    // avpriv_request_sample(s, "Multiple BASF streams");
                    return Err(AVERROR_PATCHWELCOME);
                }

                st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
                st.codecpar.codec_id = AV_CODEC_ID_ADPCM_ARGO;
                self.basf.index = i as i32;
                let fhdr = asf::parse_file_header(&buf);
                asf::validate_file_header(&fhdr)?;
                self.streams[i].extradata.basf = fhdr;
                st.nb_frames = i64::from(self.streams[i].extradata.basf.num_chunks);
            } else if self.streams[i].codec_id == BRP_CODEC_ID_MASK {
                let mask = parse_mask_header(&buf);

                st.codecpar.codec_type = AVMEDIA_TYPE_DATA;

                self.streams[i].extradata.mask = mask;
                st.nb_frames = i64::from(mask.num_frames);
            }
            // else: av_assert0(0) — read_extradata returned 1 above.
        }

        // Try to find the first BASF chunk.
        if self.basf.index >= 0 {
            let index = self.basf.index as usize;
            debug_assert_eq!(
                ctx.streams[index].codecpar.codec_id,
                AV_CODEC_ID_ADPCM_ARGO
            );
            debug_assert_eq!(
                self.streams[index].extradata_size,
                asf::ASF_FILE_HEADER_SIZE as u32
            );

            let offset = io.avio_tell();
            if offset < 0 {
                return Err(offset as i32);
            }

            // av_log(s, AV_LOG_TRACE, "Searching %d blocks for BASF...", BRP_BASF_LOOKAHEAD);
            let mut blk = ArgoBrpBlockHeader::default();
            let mut i = 0;
            while i < BRP_BASF_LOOKAHEAD {
                ffio_read_size(io, &mut buf[..BRP_BLOCK_HEADER_SIZE])?;
                blk = parse_block_header(&buf);

                if blk.stream_id == self.basf.index || blk.stream_id == -1 {
                    break;
                }

                let ret = io.avio_seek(i64::from(blk.size), 1)?;
                if ret < 0 {
                    return Err(ret as i32);
                }
                i += 1;
            }

            if i == BRP_BASF_LOOKAHEAD || blk.stream_id == -1 {
                // Don't error here, as there may still be a valid video stream.
                // av_log(s, AV_LOG_TRACE, "not found\n");
            } else {
                // av_log(s, AV_LOG_TRACE, "found at index %d\n", i);
                if blk.size < asf::ASF_CHUNK_HEADER_SIZE as u32 {
                    return Err(AVERROR_INVALIDDATA);
                }

                ffio_read_size(io, &mut buf[..asf::ASF_CHUNK_HEADER_SIZE as usize])?;
                self.basf.ckhdr = asf::parse_chunk_header(&buf);

                /*
                 * Special Case Hack. It seems that in files where the BASF block isn't first,
                 * v1.1 streams are allowed to be non-22050...
                 * Bump the version to 1.2 so ff_argo_asf_fill_stream() doesn't "correct" it.
                 *
                 * Found in Alien Odyssey games files in:
                 * ./GRAPHICS/COMMBUNK/{{COMADD1,COMM2_{1,2,3E},COMM3_{2,3,4,5,6}},FADE{1,2}}.BRP
                 *
                 * Either this format really inconsistent, or FX Fighter and Croc just ignored the
                 * sample rate field...
                 */
                if i != 0
                    && self.streams[index].extradata.basf.version_major == 1
                    && self.streams[index].extradata.basf.version_minor == 1
                {
                    self.streams[index].extradata.basf.version_minor = 2;
                }

                let hdr = &self.streams[index];
                let st = &mut ctx.streams[index];
                asf::fill_stream(st, &hdr.extradata.basf, &self.basf.ckhdr)?;

                // Convert ms to samples.
                let sample_rate = i64::from(st.codecpar.sample_rate);
                st.start_time =
                    av_rescale_rnd(i64::from(blk.start_ms), sample_rate, 1000, AvRounding::Up);
                st.duration =
                    av_rescale_rnd(i64::from(hdr.duration_ms), sample_rate, 1000, AvRounding::Up);
            }

            // done:
            let ret = io.avio_seek(offset, 0)?;
            if ret < 0 {
                return Err(ret as i32);
            }
        }

        ctx.format_name = "argo_brp".to_string();
        ctx.format_long_name = "Argonaut Games BRP".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let mut buf = [0u8; BRP_MIN_BUFFER_SIZE];

        ffio_read_size(io, &mut buf[..BRP_BLOCK_HEADER_SIZE])?;
        let mut blk = parse_block_header(&buf);

        if blk.stream_id == -1 {
            return Err(AVERROR_EOF);
        }

        if blk.stream_id < -1 || blk.stream_id >= ctx.streams.len() as i32 {
            return Err(AVERROR_INVALIDDATA);
        }

        let stream_index = blk.stream_id as usize;
        let st = &ctx.streams[stream_index];
        let shdr = &self.streams[stream_index];

        let mut ckhdr = ArgoAsfChunkHeader::default();
        if blk.stream_id == self.basf.index {
            if blk.size < asf::ASF_CHUNK_HEADER_SIZE as u32 {
                return Err(AVERROR_INVALIDDATA);
            }

            ffio_read_size(io, &mut buf[..asf::ASF_CHUNK_HEADER_SIZE as usize])?;
            ckhdr = asf::parse_chunk_header(&buf);

            // Ensure the chunk attributes are the same.
            if ckhdr.sample_rate != self.basf.ckhdr.sample_rate
                || ckhdr.flags != self.basf.ckhdr.flags
                || ckhdr.unk1 != self.basf.ckhdr.unk1
                || ckhdr.unk2 != self.basf.ckhdr.unk2
            {
                return Err(AVERROR_INVALIDDATA);
            }

            blk.size -= asf::ASF_CHUNK_HEADER_SIZE as u32;
        }

        let mut pkt = av_get_packet(io, blk.size as i32)?;
        if pkt.size() != blk.size as usize {
            return Err(AVERROR_INVALIDDATA);
        }

        if blk.stream_id == self.basf.index {
            // C: uint32_t * uint32_t wraps at 32 bits before the int64_t store.
            pkt.duration = i64::from(ckhdr.num_samples.wrapping_mul(ckhdr.num_blocks));
            pkt.pts = av_rescale_rnd(
                i64::from(blk.start_ms),
                i64::from(ckhdr.sample_rate),
                1000,
                AvRounding::Up,
            );
        } else if shdr.codec_id == BRP_CODEC_ID_BVID {
            pkt.duration = av_rescale_rnd(
                1,
                st.duration,
                i64::from(shdr.extradata.bvid.num_frames),
                AvRounding::Up,
            );
            pkt.pts = i64::from(blk.start_ms);
        } else {
            pkt.pts = i64::from(blk.start_ms);
        }

        pkt.stream_index = blk.stream_id;
        // Local harness convention: the packet carries the stream time base.
        pkt.time_base = st.time_base;
        Ok(pkt)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_format_core::avio::MemoryIo;
    use rustmpeg_util::AV_NOPTS_VALUE;

    fn bytes(hex: &str) -> Vec<u8> {
        let mut out = Vec::new();
        for tok in hex.split_whitespace() {
            out.push(u8::from_str_radix(tok, 16).unwrap());
        }
        out
    }

    #[test]
    fn probe_magic() {
        assert_eq!(probe_bytes(&bytes("42 52 50 50")), 51); // BRPP
        assert_eq!(probe_bytes(&bytes("42 52 50 58")), 0); // BRPX
        assert_eq!(probe_bytes(&[]), 0);
        assert_eq!(probe_bytes(&bytes("42")), 0);
        assert_eq!(probe_bytes(&bytes("42 52")), 0);
        assert_eq!(probe_bytes(&bytes("42 52 50")), 0);
    }

    #[test]
    fn parse_headers() {
        let fh = parse_file_header(&bytes("42 52 50 50 01 00 00 00 a0 86 01 00"));
        assert_eq!(fh.magic, BRP_TAG);
        assert_eq!(fh.num_streams, 1);
        assert_eq!(fh.byte_rate, 100000);

        let sh = parse_stream_header(&bytes(
            "42 56 49 44 00 00 00 00 e8 03 00 00 a0 86 01 00 10 00 00 00",
        ));
        assert_eq!(sh.codec_id, BRP_CODEC_ID_BVID);
        assert_eq!(sh.id, 0);
        assert_eq!(sh.duration_ms, 1000);
        assert_eq!(sh.byte_rate, 100000);
        assert_eq!(sh.extradata_size, 16);

        let blk = parse_block_header(&bytes("ff ff ff ff 00 00 00 00 04 00 00 00"));
        assert_eq!(blk.stream_id, -1);
        assert_eq!(blk.start_ms, 0);
        assert_eq!(blk.size, 4);

        let bvid = parse_bvid_header(&bytes("02 00 00 00 40 01 00 00 c8 00 00 00 08 00 00 00"));
        assert_eq!(bvid.num_frames, 2);
        assert_eq!(bvid.width, 320);
        assert_eq!(bvid.height, 200);
        assert_eq!(bvid.depth, 8);

        let mask = parse_mask_header(&bytes("03 00 00 00 10 00 00 00 10 00 00 00"));
        assert_eq!(mask.num_frames, 3);
        assert_eq!(mask.width, 16);
        assert_eq!(mask.height, 16);
    }

    #[test]
    fn extradata_sizes() {
        // BVID: 16 bytes.
        let mut hdr = ArgoBrpStreamHeader::default();
        hdr.codec_id = BRP_CODEC_ID_BVID;
        hdr.extradata_size = 16;
        let data = bytes("00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00");
        let mut io = MemoryIo::from_slice(&data);
        let mut buf = [0u8; BRP_HEADER_BUF_SIZE];
        assert_eq!(read_extradata(&hdr, &mut io, &mut buf), Ok(0));
        assert_eq!(io.avio_tell(), 16);

        // Wrong size.
        hdr.extradata_size = 15;
        let mut io = MemoryIo::from_slice(&data);
        assert_eq!(
            read_extradata(&hdr, &mut io, &mut buf),
            Err(AVERROR_INVALIDDATA)
        );

        // Unknown codec: skip extradata_size bytes, report 1.
        let mut hdr = ArgoBrpStreamHeader::default();
        hdr.codec_id = 0x5858_5858;
        hdr.extradata_size = 6;
        let data = bytes("aa aa aa aa aa aa bb bb");
        let mut io = MemoryIo::from_slice(&data);
        assert_eq!(read_extradata(&hdr, &mut io, &mut buf), Ok(1));
        assert_eq!(io.avio_tell(), 6);

        // BASF: 24 bytes; MASK: 12 bytes.
        let mut hdr = ArgoBrpStreamHeader::default();
        hdr.codec_id = BRP_CODEC_ID_BASF;
        hdr.extradata_size = 24;
        let data = bytes("41 53 46 00 02 00 01 00 01 00 00 00 18 00 00 00 74 65 73 74 00 00 00 00");
        let mut io = MemoryIo::from_slice(&data);
        assert_eq!(read_extradata(&hdr, &mut io, &mut buf), Ok(0));
        let mut hdr = ArgoBrpStreamHeader::default();
        hdr.codec_id = BRP_CODEC_ID_MASK;
        hdr.extradata_size = 12;
        let data = bytes("03 00 00 00 10 00 00 00 10 00 00 00");
        let mut io = MemoryIo::from_slice(&data);
        assert_eq!(read_extradata(&hdr, &mut io, &mut buf), Ok(0));
    }

    #[test]
    fn extradata_short_read() {
        let mut hdr = ArgoBrpStreamHeader::default();
        hdr.codec_id = BRP_CODEC_ID_BVID;
        hdr.extradata_size = 16;
        let data = bytes("00 00 00");
        let mut io = MemoryIo::from_slice(&data);
        let mut buf = [0u8; BRP_HEADER_BUF_SIZE];
        assert_eq!(
            read_extradata(&hdr, &mut io, &mut buf),
            Err(AVERROR_INVALIDDATA)
        );
    }

    #[test]
    fn ms_to_samples_rounding() {
        // The BASF start_time/duration conversion is av_rescale_rnd(ms, rate, 1000, UP).
        assert_eq!(
            av_rescale_rnd(0, 22050, 1000, AvRounding::Up),
            0
        );
        assert_eq!(
            av_rescale_rnd(1, 22050, 1000, AvRounding::Up),
            23
        );
        assert_eq!(
            av_rescale_rnd(1000, 22050, 1000, AvRounding::Up),
            22050
        );
        assert_eq!(
            av_rescale_rnd(1000, 44100, 1000, AvRounding::Up),
            44100
        );
    }

    #[test]
    fn demux_video_only() {
        // file header + 1 BVID stream + 2 blocks + EOF block.
        let data = bytes(
            "42 52 50 50 01 00 00 00 a0 86 01 00 \
             42 56 49 44 00 00 00 00 e8 03 00 00 a0 86 01 00 10 00 00 00 \
             02 00 00 00 40 01 00 00 c8 00 00 00 08 00 00 00 \
             00 00 00 00 00 00 00 00 04 00 00 00 aa bb cc dd \
             00 00 00 00 f4 01 00 00 04 00 00 00 11 22 33 44 \
             ff ff ff ff ff ff ff ff ff ff ff ff",
        );
        let mut demux = ArgoBrpDemuxer::new();
        assert_eq!(demux.probe(&data), 51);
        let mut ctx = AVFormatContext::new("test.brp");
        let mut io = MemoryIo::from_slice(&data);
        demux.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(ctx.format_name, "argo_brp");
        assert_eq!(ctx.format_long_name, "Argonaut Games BRP");
        assert_eq!(ctx.streams.len(), 1);
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_VIDEO);
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_ARGO);
        assert_eq!(st.codecpar.width, 320);
        assert_eq!(st.codecpar.height, 200);
        assert_eq!(st.codecpar.bits_per_coded_sample, 8);
        assert_eq!(st.nb_frames, 2);
        assert_eq!(st.duration, 1000);
        assert_eq!(st.time_base, AVRational::new(1, 1000));
        assert_eq!(st.pts_wrap_bits, 64);
        assert_eq!(st.codecpar.bit_rate, 800000);

        let p0 = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p0.stream_index, 0);
        assert_eq!(p0.size(), 4);
        assert_eq!(p0.pos, 60);
        assert_eq!(p0.pts, 0);
        assert_eq!(p0.dts, AV_NOPTS_VALUE);
        assert_eq!(p0.duration, 500);
        assert_eq!(p0.flags, 0);
        assert_eq!(p0.time_base, AVRational::new(1, 1000));
        assert_eq!(p0.data(), &data[60..64]);

        let p1 = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p1.pos, 76);
        assert_eq!(p1.pts, 500);
        assert_eq!(p1.duration, 500);

        assert!(
            matches!(
                demux.read_packet(&mut ctx, &mut io),
                Err(AVERROR_EOF)
            ),
            "expected AVERROR_EOF"
        );
    }

    #[test]
    fn demux_errors() {
        // bad magic
        let data = bytes("42 52 50 58 01 00 00 00 00 00 00 00");
        let mut demux = ArgoBrpDemuxer::new();
        let mut ctx = AVFormatContext::new("x.brp");
        let mut io = MemoryIo::from_slice(&data);
        assert_eq!(
            demux.read_header(&mut ctx, &mut io),
            Err(AVERROR_INVALIDDATA)
        );

        // too many streams
        let data = bytes("42 52 50 50 21 00 00 00 00 00 00 00");
        let mut demux = ArgoBrpDemuxer::new();
        let mut ctx = AVFormatContext::new("x.brp");
        let mut io = MemoryIo::from_slice(&data);
        assert_eq!(
            demux.read_header(&mut ctx, &mut io),
            Err(AVERROR_PATCHWELCOME)
        );

        // stream id mismatch
        let data = bytes(
            "42 52 50 50 01 00 00 00 00 00 00 00 \
             42 56 49 44 01 00 00 00 e8 03 00 00 00 00 00 00 10 00 00 00",
        );
        let mut demux = ArgoBrpDemuxer::new();
        let mut ctx = AVFormatContext::new("x.brp");
        let mut io = MemoryIo::from_slice(&data);
        assert_eq!(
            demux.read_header(&mut ctx, &mut io),
            Err(AVERROR_INVALIDDATA)
        );

        // truncated file header
        let data = bytes("42 52 50 50 01 00");
        let mut demux = ArgoBrpDemuxer::new();
        let mut ctx = AVFormatContext::new("x.brp");
        let mut io = MemoryIo::from_slice(&data);
        assert_eq!(
            demux.read_header(&mut ctx, &mut io),
            Err(AVERROR_INVALIDDATA)
        );
    }
}
