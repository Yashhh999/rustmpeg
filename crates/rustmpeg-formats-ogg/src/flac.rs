//! FLAC-in-Ogg parsing (`libavformat/oggparseflac.c`).
//!
//! Two mappings live here:
//!
//! * `ff_flac_codec` (`\177FLAC`, the current mapping): identification and
//!   Vorbis-comment headers, STREAMINFO extradata and the per-packet
//!   metadata block handling.
//! * `ff_old_flac_codec` (`fLaC`, the pre-1.1.1 native-FLAC encapsulation):
//!   `nb_header = 0`, no packet callback, and a header callback that runs the
//!   FLAC parser over the packet. The native stream header (`fLaC` + metadata
//!   blocks) is not a FLAC frame, so it is consumed as a header; the first
//!   audio frame is validated by [`frame_header_is_valid`] (the parser's
//!   `PARSER_FLAG_COMPLETE_FRAMES` path), which yields the stream sample rate
//!   and therefore the `1/samplerate` time base (`avpriv_set_pts_info`), and
//!   that frame is then returned as the first data packet.
//!
//! The demuxer-side FLAC parser (`AVSTREAM_PARSE_HEADERS` in the reference
//! CLI) is folded into [`flac_packet`]: frame-header block sizes give packet
//! durations, and a running sample counter fills the PTS the generic
//! timestamp layer would otherwise interpolate.
//!
//! # Old FLAC local model
//!
//! Upstream `old_flac_header` only calls `avpriv_set_pts_info(st, 64, 1,
//! avctx->sample_rate)`; the FLAC decoder opened later by
//! `avformat_find_stream_info` fills the remaining `codecpar` fields
//! (`sample_rate`, channel count, `bits_per_raw_sample`). The local model
//! has no `avformat_find_stream_info`, so [`old_flac_header`] copies those
//! decoder-derived values from the same parsed frame header into
//! `AVStream.codecpar` when it accepts the frame, and otherwise mirrors the C
//! returns literally (no `codecpar` changes before the parser check except
//! `codec_type`/`codec_id`, and no extradata, exactly like upstream).

use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_FLAC};
use rustmpeg_format_core::context::AVFormatContext;
use rustmpeg_util::crc::{av_crc_with, AvCrcId};
use rustmpeg_util::{AVRational, AVERROR_INVALIDDATA};

use crate::demux::OggDemuxer;
use crate::vorbis;

/// `OGG_FLAC_METADATA_TYPE_STREAMINFO`.
const OGG_FLAC_METADATA_TYPE_STREAMINFO: u8 = 0x7F;
/// `OGG_FLAC_MAGIC` (`"\177FLAC"`).
const OGG_FLAC_MAGIC: &[u8] = b"\x7fFLAC";
/// `FLAC_STREAMINFO_SIZE`.
const FLAC_STREAMINFO_SIZE: usize = 34;
/// `FLAC_METADATA_TYPE_VORBIS_COMMENT`.
const FLAC_METADATA_TYPE_VORBIS_COMMENT: u8 = 4;

fn read_be24(b: &[u8]) -> u32 {
    (u32::from(b[0]) << 16) | (u32::from(b[1]) << 8) | u32::from(b[2])
}

fn read_be32(b: &[u8]) -> u32 {
    u32::from_be_bytes([b[0], b[1], b[2], b[3]])
}

/// `FLAC_MAX_CHANNELS` (`libavcodec/flac.h`).
const FLAC_MAX_CHANNELS: u32 = 8;
/// `FLAC_CHMODE_MID_SIDE` (`libavcodec/flac.h`): the channel-mode values
/// `FLAC_MAX_CHANNELS..=FLAC_MAX_CHANNELS + FLAC_CHMODE_MID_SIDE` are the
/// decorrelated stereo modes.
const FLAC_CHMODE_MID_SIDE: u32 = 3;
/// `MAX_FRAME_HEADER_SIZE` (`libavcodec/flac_parser.c`).
const MAX_FRAME_HEADER_SIZE: usize = 16;
/// `MAX_FRAME_VERIFY_SIZE` (`libavcodec/flac_parser.c`): frame header plus
/// one byte of the first subframe.
const MAX_FRAME_VERIFY_SIZE: usize = MAX_FRAME_HEADER_SIZE + 1;

/// `sample_size_table[]` (`libavcodec/flac.c`).
const SAMPLE_SIZE_TABLE: [i32; 8] = [0, 8, 12, 0, 16, 20, 24, 32];
/// `ff_flac_sample_rate_table[]` (`libavcodec/flacdata.c`).
const SAMPLE_RATE_TABLE: [i32; 16] = [
    0, 88_200, 176_400, 192_000, 8_000, 16_000, 22_050, 24_000, 32_000, 44_100, 48_000, 96_000, 0,
    0, 0, 0,
];
/// `ff_flac_blocksize_table[]` (`libavcodec/flacdata.c`).
const BLOCKSIZE_TABLE: [i32; 16] = [
    0, 192, 576, 1152, 2304, 4608, 0, 0, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768,
];

/// `struct FLACFrameInfo` (`libavcodec/flac.h`), the fields the FLAC parser's
/// complete-frame path and the Ogg old-FLAC mapping read.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FlacFrameInfo {
    /// Frame block size in samples.
    pub blocksize: i32,
    /// Sample rate coded in the frame header (0 when the header defers to
    /// STREAMINFO, `sr_code == 0`).
    pub sample_rate: i32,
    /// Channel count (1..=8).
    pub channels: i32,
    /// Bits per sample (0 when the header defers to STREAMINFO).
    pub bps: i32,
    /// Variable block size stream flag (the last bit of the sync code).
    pub is_var_size: bool,
    /// Sample number (variable block size) or frame number.
    pub frame_or_sample_num: i64,
}

/// `GET_UTF8` of `libavutil/common.h` over the bit reader: returns `None`
/// where the macro runs its `ERROR` action.
fn get_utf8(b: &mut Bits<'_>) -> Option<i64> {
    let mut val = u64::from(b.bits(8));
    let mut top: u32 = ((val & 128) >> 1) as u32;
    if (val & 0xc0) == 0x80 || val >= 0xFE {
        return None;
    }
    while (val as u32) & top != 0 {
        let tmp = b.bits(8).wrapping_sub(128);
        if tmp >> 6 != 0 {
            return None;
        }
        val = val.wrapping_shl(6).wrapping_add(u64::from(tmp));
        top = top.wrapping_shl(5);
    }
    val &= u64::from(top.wrapping_shl(1).wrapping_sub(1));
    Some(val as i64)
}

/// `ff_flac_decode_frame_header()` (`libavcodec/flac.c`) over the 17-byte
/// verification window.
///
/// Mirrors the success/failure outcomes of the C function: sync code
/// `0x7FFC` in the top 15 bits, reserved bit, valid channel mode, sample size
/// code, reserved padding bit, UTF-8 sample/frame number, non-zero block size
/// code, sample rate code and the CRC-8 over the header (including the CRC
/// byte).
#[allow(clippy::similar_names)] // upstream bs_code / bps_code
fn decode_frame_header(b: &mut Bits<'_>) -> Option<FlacFrameInfo> {
    let mut fi = FlacFrameInfo::default();

    /* frame sync code */
    if (b.bits(15) & 0x7FFF) != 0x7FFC {
        return None;
    }

    /* variable block size stream code */
    fi.is_var_size = b.bit() != 0;

    /* block size and sample rate codes */
    let bs_code = b.bits(4);
    let sr_code = b.bits(4);

    /* channels and decorrelation */
    let ch_mode = b.bits(4);
    if ch_mode < FLAC_MAX_CHANNELS {
        fi.channels = (ch_mode + 1) as i32;
    } else if ch_mode < FLAC_MAX_CHANNELS + FLAC_CHMODE_MID_SIDE {
        fi.channels = 2;
    } else {
        return None;
    }

    /* bits per sample */
    let bps_code = b.bits(3);
    if bps_code == 3 {
        return None;
    }
    fi.bps = SAMPLE_SIZE_TABLE[bps_code as usize];

    /* reserved bit */
    if b.bit() != 0 {
        return None;
    }

    /* sample or frame count */
    fi.frame_or_sample_num = get_utf8(b)?;

    /* blocksize */
    fi.blocksize = match bs_code {
        0 => return None,
        6 => b.bits(8) as i32 + 1,
        7 => b.bits(16) as i32 + 1,
        _ => BLOCKSIZE_TABLE[bs_code as usize],
    };

    /* sample rate */
    fi.sample_rate = match sr_code {
        12 => (b.bits(8) * 1000) as i32,
        13 => b.bits(16) as i32,
        14 => (b.bits(16) * 10) as i32,
        15 => return None,
        _ => SAMPLE_RATE_TABLE[sr_code as usize],
    };

    /* header CRC-8 check */
    b.bits(8);
    let header_bytes = b.pos / 8;
    if header_bytes > b.data.len() {
        return None;
    }
    if av_crc_with(AvCrcId::Crc8Atm, 0, &b.data[..header_bytes]) != 0 {
        return None;
    }

    Some(fi)
}

/// `frame_header_is_valid()` (`libavcodec/flac_parser.c`) on a buffer read
/// with the `PARSER_FLAG_COMPLETE_FRAMES` limit of [`MAX_FRAME_VERIFY_SIZE`]
/// bytes (zero-filled past the packet end, like FFmpeg's input padding).
///
/// Returns `None` for invalid headers; the C function also logs the reason.
///
/// Limit: for a packet shorter than 17 bytes the C parser reads beyond the
/// packet into `os->buf` (which is zero padding only after the whole buffered
/// page); this reader zero-fills past the packet end instead. Valid FLAC
/// frames are always longer.
#[must_use]
pub fn frame_header_is_valid(frame: &[u8]) -> Option<FlacFrameInfo> {
    let mut buf = [0u8; MAX_FRAME_VERIFY_SIZE];
    let n = frame.len().min(MAX_FRAME_VERIFY_SIZE);
    buf[..n].copy_from_slice(&frame[..n]);
    let mut b = Bits { data: &buf, pos: 0 };
    let fi = decode_frame_header(&mut b)?;

    // subframe zero bit
    if b.bit() != 0 {
        return None;
    }
    // subframe type: CONSTANT, VERBATIM, FIXED (order <= 4) or LPC
    let subframe_type = b.bits(6);
    if !(subframe_type == 0
        || subframe_type == 1
        || (8..=12).contains(&subframe_type)
        || subframe_type >= 32)
    {
        return None;
    }
    Some(fi)
}

/// `old_flac_header()` (`libavformat/oggparseflac.c`, `ff_old_flac_codec`).
///
/// Upstream runs the FLAC parser with `PARSER_FLAG_COMPLETE_FRAMES` over the
/// packet. The parser's complete-frame path calls `frame_header_is_valid()`
/// and, on success, sets `avctx->sample_rate` from the frame header; the Ogg
/// callback then sets the stream time base to `1/sample_rate` and returns 0
/// so the packet is treated as the first data packet. Any other packet (the
/// native `fLaC` stream header included) returns 1 and is consumed as a
/// header packet, since `nb_header` is 0.
///
/// # Errors
///
/// Never fails in the local model: the C function only fails on
/// `av_parser_init`/allocation errors.
pub fn old_flac_header(
    d: &mut OggDemuxer,
    ctx: &mut AVFormatContext,
    idx: usize,
) -> Result<i32, i32> {
    let os = &d.streams[idx];
    let pkt = &os.buf[os.pstart..os.pstart + os.psize];

    // st->codecpar->codec_type / codec_id are assigned before parsing.
    let st = &mut ctx.streams[idx];
    st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
    st.codecpar.codec_id = AV_CODEC_ID_FLAC;

    if let Some(fi) = frame_header_is_valid(pkt) {
        if fi.sample_rate != 0 {
            // avpriv_set_pts_info(st, 64, 1, avctx->sample_rate)
            st.time_base = AVRational::new(1, fi.sample_rate);
            // The local model of avformat_find_stream_info's decoder probe:
            // the FLAC decoder copies the frame header fields into codecpar.
            st.codecpar.sample_rate = fi.sample_rate;
            st.codecpar.ch_layout.nb_channels = fi.channels;
            st.codecpar.bits_per_raw_sample = fi.bps;
            return Ok(0);
        }
    }
    Ok(1)
}

/// `flac_header` (`ogg_codec.header`).
pub fn flac_header(
    d: &mut OggDemuxer,
    ctx: &mut AVFormatContext,
    idx: usize,
) -> Result<i32, i32> {
    let os = &mut d.streams[idx];
    let st = &mut ctx.streams[idx];
    let pkt = os.buf[os.pstart..os.pstart + os.psize].to_vec();

    if pkt.is_empty() {
        return Ok(0);
    }
    if pkt[0] == 0xff {
        return Ok(0);
    }
    let mdt = pkt[0] & 0x7F;
    if mdt == OGG_FLAC_METADATA_TYPE_STREAMINFO {
        if pkt.len() < 1 + 4 + 1 + 1 + 2 + 4 + 4 + FLAC_STREAMINFO_SIZE {
            return Err(AVERROR_INVALIDDATA);
        }
        // 4 "FLAC", major version, minor version + header count, 4 "fLaC"
        if pkt[5] != 1 {
            return Err(-1); // unsupported major version
        }
        if &pkt[9..13] != b"fLaC" {
            return Err(-1);
        }
        if read_be32(&pkt[13..]) != FLAC_STREAMINFO_SIZE as u32 {
            return Err(-1);
        }
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.codec_id = AV_CODEC_ID_FLAC;
        let extra = &pkt[17..17 + FLAC_STREAMINFO_SIZE];
        let samplerate = read_be24(&extra[10..]) >> 4;
        if samplerate == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        // The reference CLI takes these from the FLAC parser (frame headers);
        // STREAMINFO carries the same values up front.
        st.codecpar.sample_rate = samplerate as i32;
        st.codecpar.ch_layout.nb_channels = i32::from(((extra[12] >> 1) & 0x7) + 1);
        st.codecpar.extradata = extra.to_vec();
        st.time_base = AVRational::new(1, samplerate as i32);
    } else if mdt == FLAC_METADATA_TYPE_VORBIS_COMMENT {
        let comments = pkt[4..].to_vec();
        vorbis::stream_comment(ctx, idx, &comments);
    }
    Ok(1)
}

/// `flac_packet` (`ogg_codec.packet`) plus the FLAC parser's frame-header
/// block-size scan.
pub fn flac_packet(
    d: &mut OggDemuxer,
    ctx: &mut AVFormatContext,
    idx: usize,
) -> Result<i32, i32> {
    let os = &mut d.streams[idx];
    if os.psize > OGG_FLAC_MAGIC.len()
        && &os.buf[os.pstart..os.pstart + OGG_FLAC_MAGIC.len()] == OGG_FLAC_MAGIC
    {
        return Ok(1);
    }
    if os.psize > 0 && (os.buf[os.pstart] & 0x7F) == FLAC_METADATA_TYPE_VORBIS_COMMENT {
        // Metadata update; the comment payload starts after the block header.
        let (start, size) = (os.pstart + 4, os.psize - 4);
        let ret = vorbis::update_metadata_range(ctx, idx, os, start, size);
        if ret < 0 {
            return Err(ret);
        }
        return Ok(1);
    }

    // FLAC frame: derive duration from the frame header block size (what the
    // AVSTREAM_PARSE_HEADERS FLAC parser contributes in the reference CLI).
    let frame = &os.buf[os.pstart..os.pstart + os.psize];
    let blocksize = parse_frame_blocksize(frame).unwrap_or(0);
    if blocksize > 0 {
        os.pduration = blocksize;
    }
    Ok(0)
}

/// MSB-first bit reader over a byte slice.
struct Bits<'a> {
    data: &'a [u8],
    pos: usize,
}

impl Bits<'_> {
    fn bit(&mut self) -> u32 {
        let v = if self.pos < self.data.len() * 8 {
            u32::from((self.data[self.pos >> 3] >> (7 - (self.pos & 7))) & 1)
        } else {
            0
        };
        self.pos += 1;
        v
    }

    fn bits(&mut self, n: u32) -> u32 {
        let mut v = 0;
        for _ in 0..n {
            v = (v << 1) | self.bit();
        }
        v
    }
}

/// Parse a FLAC frame header far enough to obtain the block size
/// (`ff_flac_decode_frame_header` in libavcodec/flac.c).
fn parse_frame_blocksize(frame: &[u8]) -> Option<i32> {
    if frame.len() < 5 {
        return None;
    }
    let mut b = Bits { data: frame, pos: 0 };
    if b.bits(14) != 0x3FFE {
        return None;
    }
    b.bit(); // reserved
    b.bit(); // blocking strategy
    let bs_code = b.bits(4);
    let sr_code = b.bits(4);
    b.bits(4); // channel assignment
    b.bits(3); // sample size
    b.bit(); // reserved
    // UTF-8 coded frame/sample number.
    let first = b.bits(8);
    let extra = if first & 0x80 == 0 {
        0
    } else if first & 0xE0 == 0xC0 {
        1
    } else if first & 0xF0 == 0xE0 {
        2
    } else if first & 0xF8 == 0xF0 {
        3
    } else if first & 0xFC == 0xF8 {
        4
    } else if first & 0xFE == 0xFC {
        5
    } else if first & 0xFF == 0xFE {
        6
    } else {
        return None;
    };
    for _ in 0..extra {
        b.bits(8);
    }
    let blocksize = match bs_code {
        0 => return None,
        1 => 192,
        2..=5 => 576 << (bs_code - 2),
        6 => b.bits(8) + 1,
        7 => b.bits(16) + 1,
        _ => 256 << (bs_code - 8),
    };
    match sr_code {
        12 => {
            b.bits(8);
        }
        13 | 14 => {
            b.bits(16);
        }
        _ => {}
    }
    Some(blocksize as i32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::demux::{OggDemuxer, OggStream};
    use rustmpeg_format_core::context::AVFormatContext;

    /// Build a FLAC frame header byte sequence:
    /// sync(14) = 0x3FFE, var_size, bs_code, sr_code, ch_mode, bps_code,
    /// reserved 0, frame/sample number byte, then the CRC-8.
    ///
    /// The CRC-8 is the byte that makes `av_crc(Crc8Atm, 0, header) == 0`.
    fn frame_header(
        block_size_code: u8,
        sample_rate_code: u8,
        channel_mode: u8,
        sample_size_code: u8,
    ) -> Vec<u8> {
        let mut h = vec![
            0xFF,
            0xF8, // sync 0x3FFE + is_var_size=0
            (block_size_code << 4) | sample_rate_code,
            (channel_mode << 4) | (sample_size_code << 1),
            0x00, // frame/sample number 0
        ];
        let crc = av_crc_with(AvCrcId::Crc8Atm, 0, &h);
        // Appending the remainder yields a zero CRC over the header.
        h.push(crc as u8);
        h
    }

    fn frame_packet(
        block_size_code: u8,
        sample_rate_code: u8,
        channel_mode: u8,
        sample_size_code: u8,
        subframe: u8,
    ) -> Vec<u8> {
        let mut p = frame_header(
            block_size_code,
            sample_rate_code,
            channel_mode,
            sample_size_code,
        );
        p.push(subframe);
        p.push(0);
        p
    }

    #[test]
    fn valid_frame_header_fields() {
        // bs_code 10 = 1024, sr_code 9 = 44100, mono, bps_code 4 = 16,
        // subframe CONSTANT (type 0, zero bit 0 -> byte 0x00).
        let p = frame_packet(10, 9, 0, 4, 0x00);
        let fi = frame_header_is_valid(&p).expect("valid header");
        assert_eq!(fi.blocksize, 1024);
        assert_eq!(fi.sample_rate, 44100);
        assert_eq!(fi.channels, 1);
        assert_eq!(fi.bps, 16);
        assert!(!fi.is_var_size);
        assert_eq!(fi.frame_or_sample_num, 0);

        // channels: 0..7 -> 1..8 channels; 8..10 -> stereo
        for ch in 0..=7u8 {
            let p = frame_packet(10, 9, ch, 4, 0x00);
            assert_eq!(
                frame_header_is_valid(&p).unwrap().channels,
                i32::from(ch) + 1
            );
        }
        for ch in 8..=10u8 {
            let p = frame_packet(10, 9, ch, 4, 0x00);
            assert_eq!(frame_header_is_valid(&p).unwrap().channels, 2);
        }

        // bps table: 0,8,12,0,16,20,24,32 (code 3 is invalid)
        let bps_expect = [0, 8, 12, 0, 16, 20, 24, 32];
        for code in 0..8u8 {
            let p = frame_packet(10, 9, 0, code, 0x00);
            if code == 3 {
                assert!(frame_header_is_valid(&p).is_none());
            } else {
                assert_eq!(
                    frame_header_is_valid(&p).unwrap().bps,
                    bps_expect[code as usize]
                );
            }
        }

        // sr_code 0 defers to STREAMINFO: sample_rate 0 (old_flac_header then
        // rejects it as a header).
        let p = frame_packet(10, 0, 0, 4, 0x00);
        assert_eq!(frame_header_is_valid(&p).unwrap().sample_rate, 0);

        // valid subframe types: 0, 1, 8..=12, >= 32; invalid: 2..=7, 13..=31
        for ty in 0..64u8 {
            let p = frame_packet(10, 9, 0, 4, ty << 1);
            let ok = ty == 0 || ty == 1 || (8..=12).contains(&ty) || ty >= 32;
            assert_eq!(frame_header_is_valid(&p).is_some(), ok, "subframe type {ty}");
        }
    }

    #[test]
    fn invalid_frame_headers_are_rejected() {
        let base = frame_packet(10, 9, 0, 4, 0x00);
        assert!(frame_header_is_valid(&base).is_some());

        // Bad sync.
        let mut p = base.clone();
        p[0] = 0xFE;
        assert!(frame_header_is_valid(&p).is_none());

        // is_var_size is bit 0 of byte 1 (0xFF 0xF9): valid, and reported.
        let mut p = base.clone();
        p[1] |= 0x01;
        let crc = av_crc_with(AvCrcId::Crc8Atm, 0, &p[..5]);
        p[5] = crc as u8;
        assert!(frame_header_is_valid(&p).unwrap().is_var_size);
        // Bit 1 of byte 1 is the reserved bit of the 15-bit sync code: 0xFF
        // 0xFA does not match 0x7FFC.
        let mut p = base.clone();
        p[1] = 0xFA;
        assert!(frame_header_is_valid(&p).is_none());

        // Reserved padding bit (bit 0 of the 4th byte) must be 0, even with
        // a valid CRC.
        let mut p = base.clone();
        p[3] |= 1;
        let crc = av_crc_with(AvCrcId::Crc8Atm, 0, &p[..5]);
        p[5] = crc as u8;
        assert!(frame_header_is_valid(&p).is_none());

        // Invalid bs_code 0.
        assert!(frame_header_is_valid(&frame_packet(0, 9, 0, 4, 0x00)).is_none());
        // Invalid sr_code 15.
        assert!(frame_header_is_valid(&frame_packet(10, 15, 0, 4, 0x00)).is_none());
        // Invalid channel mode 11..15.
        for ch in 11..=15u8 {
            assert!(frame_header_is_valid(&frame_packet(10, 9, ch, 4, 0x00)).is_none());
        }

        // Corrupted CRC-8 (byte 5 of the header).
        let mut p = base.clone();
        p[5] ^= 0x55;
        assert!(frame_header_is_valid(&p).is_none());

        // The native FLAC stream header ("fLaC"...) is not a frame.
        assert!(frame_header_is_valid(b"fLaC\x80\x00\x00\x22").is_none());
        // Truncated / empty packets never panic.
        assert!(frame_header_is_valid(&[]).is_none());
        assert!(frame_header_is_valid(&[0xFF]).is_none());
        assert!(frame_header_is_valid(&base[..3]).is_none());
    }

    fn demux_with_packet(pkt: &[u8]) -> (OggDemuxer, AVFormatContext) {
        let mut d = OggDemuxer::new();
        d.streams.push(OggStream::new(1));
        let mut ctx = AVFormatContext::new("old_flac.ogg");
        ctx.new_stream();
        d.streams[0].buf = pkt.to_vec();
        d.streams[0].bufpos = pkt.len();
        d.streams[0].psize = pkt.len();
        (d, ctx)
    }

    #[test]
    fn old_flac_header_consumes_native_header_and_accepts_first_frame() {
        // The native FLAC header starts with "fLaC": not a frame -> header 1
        // (consumed), codecpar type/id assigned, no time base change.
        let native = b"fLaC\x80\x00\x00\x22\x00\x00\x00\x00";
        let (mut d, mut ctx) = demux_with_packet(native);
        assert_eq!(old_flac_header(&mut d, &mut ctx, 0).unwrap(), 1);
        assert_eq!(ctx.streams[0].codecpar.codec_type, AVMEDIA_TYPE_AUDIO);
        assert_eq!(ctx.streams[0].codecpar.codec_id, AV_CODEC_ID_FLAC);
        assert_eq!(ctx.streams[0].codecpar.sample_rate, 0);
        assert_eq!(ctx.streams[0].time_base, AVRational::new(0, 1));
        assert!(ctx.streams[0].codecpar.extradata.is_empty());

        // The first audio frame is accepted: header 0 (the packet is then
        // returned as data), time base 1/sample_rate, codecpar fields filled.
        let frame = frame_packet(10, 9, 0, 4, 0x00);
        let (mut d, mut ctx) = demux_with_packet(&frame);
        assert_eq!(old_flac_header(&mut d, &mut ctx, 0).unwrap(), 0);
        let st = &ctx.streams[0];
        assert_eq!(st.time_base, AVRational::new(1, 44100));
        assert_eq!(st.codecpar.sample_rate, 44100);
        assert_eq!(st.codecpar.ch_layout.nb_channels, 1);
        assert_eq!(st.codecpar.bits_per_raw_sample, 16);
        assert!(st.codecpar.extradata.is_empty());

        // A frame whose sample rate code defers to STREAMINFO (0) cannot
        // establish the time base: consumed as a header.
        let frame = frame_packet(10, 0, 0, 4, 0x00);
        let (mut d, mut ctx) = demux_with_packet(&frame);
        assert_eq!(old_flac_header(&mut d, &mut ctx, 0).unwrap(), 1);
        assert_eq!(ctx.streams[0].time_base, AVRational::new(0, 1));

        // A frame with a corrupted header CRC is not recognised: it is
        // consumed as a header as well.
        let mut broken = frame_packet(10, 9, 0, 4, 0x00);
        broken[5] ^= 0x55;
        let (mut d, mut ctx) = demux_with_packet(&broken);
        assert_eq!(old_flac_header(&mut d, &mut ctx, 0).unwrap(), 1);
        assert_eq!(ctx.streams[0].time_base, AVRational::new(0, 1));

        // Garbage is consumed too, and never panics.
        let (mut d, mut ctx) = demux_with_packet(&[0u8; 3]);
        assert_eq!(old_flac_header(&mut d, &mut ctx, 0).unwrap(), 1);
        let (mut d, mut ctx) = demux_with_packet(&[]);
        assert_eq!(old_flac_header(&mut d, &mut ctx, 0).unwrap(), 1);
        assert_eq!(ctx.streams[0].codecpar.codec_id, AV_CODEC_ID_FLAC);
    }

    #[test]
    fn get_utf8_matches_the_c_macro() {
        let read = |bytes: &[u8]| {
            let mut b = Bits { data: bytes, pos: 0 };
            get_utf8(&mut b)
        };
        assert_eq!(read(&[0x00]), Some(0));
        assert_eq!(read(&[0x7F]), Some(0x7F));
        assert_eq!(read(&[0xC2, 0xA9]), Some(0xA9));
        assert_eq!(read(&[0xE0, 0xA0, 0x80]), Some(0x800));
        // Invalid starts and missing/invalid continuation bytes.
        assert_eq!(read(&[0x80]), None);
        assert_eq!(read(&[0xFE]), None);
        assert_eq!(read(&[0xFF]), None);
        assert_eq!(read(&[0xC2, 0x00]), None);
        // Overreads past the input yield zero bits (C get_bits behaviour).
        assert_eq!(read(&[]), Some(0));
    }
}
