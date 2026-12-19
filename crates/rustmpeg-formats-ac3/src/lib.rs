//! Raw AC-3/E-AC-3 container - port of `libavformat/ac3dec.c`:
//! probe by syncword + frame-size chain validation, packets are whole
//! syncframes split by the header `frame_size`.
//!
//! Stream parameters and duration follow `avformat_find_stream_info()`:
//! * `avctx->sample_rate` is updated by the AC-3 parser (`ff_aac_ac3_parse`)
//!   for every committed frame, so the last one wins;
//! * `avctx->ch_layout` likewise comes from the last committed frame for
//!   AC-3, while for E-AC-3 the parser skips it and the first decoded frame
//!   (the probe decoder stops once the parameters are complete) leaves it;
//! * the parser keeps a running average of the per-frame `hdr.bit_rate` for
//!   AC-3, while E-AC-3 deliberately skips it and the first decoded frame's
//!   rate stays;
//! * the raw demuxer reports no duration, so `estimate_timings_from_bit_rate()`
//!   derives it from the file size and that bit rate (then
//!   `update_stream_timings()` recomputes the format bit rate from the
//!   duration).
//!
//! The muxers are the literal `ff_ac3_muxer` / `ff_eac3_muxer` passthroughs
//! from `libavformat/rawenc.c`: [`Ac3Muxer`] accepts only AC-3 and
//! [`Eac3Muxer`] only E-AC-3 (`AVERROR(EINVAL)` otherwise, matching
//! `FF_OFMT_FLAG_ONLY_DEFAULT_CODECS`); raw AC-3 has no file header.
//!
//! This crate also hosts the two remaining AC-3 format-side ports from
//! release/9.1:
//! * [`AC3_CHANNEL_LAYOUT_TAB`] - `libavformat/ac3_channel_layout_tab.c`
//!   (the table itself lives in `libavcodec/ac3_channel_layout_tab.h`);
//! * [`Ac3RtpPayloadContext`] - `libavformat/rtpdec_ac3.c`, the RFC 4184
//!   AC-3 RTP payload depacketizer.

#![forbid(unsafe_code)]

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::{AvioRead, AvioWrite};
use rustmpeg_format_core::context::{AV_TIME_BASE_Q, AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_util::{
    AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, av_rescale, av_rescale_q, averror, pkt_flag,
};

/// `ff_ac3_frame_size_tab` (`ac3tab.c`) in 16-bit words, indexed by
/// `frame_size_code` then `sr_code`; the byte size is `entry * 2`.
const FRAME_SIZE_TAB: [[u16; 3]; 38] = [
    [64, 69, 96],
    [64, 70, 96],
    [80, 87, 120],
    [80, 88, 120],
    [96, 104, 144],
    [96, 105, 144],
    [112, 121, 168],
    [112, 122, 168],
    [128, 139, 192],
    [128, 140, 192],
    [160, 174, 240],
    [160, 175, 240],
    [192, 208, 288],
    [192, 209, 288],
    [224, 243, 336],
    [224, 244, 336],
    [256, 278, 384],
    [256, 279, 384],
    [320, 348, 480],
    [320, 349, 480],
    [384, 417, 576],
    [384, 418, 576],
    [448, 487, 672],
    [448, 488, 672],
    [512, 557, 768],
    [512, 558, 768],
    [640, 696, 960],
    [640, 697, 960],
    [768, 835, 1152],
    [768, 836, 1152],
    [896, 975, 1344],
    [896, 976, 1344],
    [1024, 1114, 1536],
    [1024, 1115, 1536],
    [1152, 1253, 1728],
    [1152, 1254, 1728],
    [1280, 1393, 1920],
    [1280, 1394, 1920],
];

/// `ff_ac3_channels_tab` (acmod -> channels without LFE).
const CHANNELS_TAB: [i32; 8] = [2, 1, 2, 3, 3, 4, 4, 5];

/// `ff_ac3_bitrate_tab` in kbit/s.
const BITRATE_TAB: [i32; 19] = [
    32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384, 448, 512, 576, 640,
];

/// `ff_ac3_sample_rate_tab` (0 terminates: sr_code 3 is invalid for plain AC-3).
const SAMPLE_RATE_TAB: [i32; 4] = [48000, 44100, 32000, 0];

/// `AV_CH_LOW_FREQUENCY` (`libavutil/channel_layout.h`).
const AV_CH_LOW_FREQUENCY: u16 = 1 << 3;

/// Channel mask bits by `AVChannel` position, and the `AV_CH_LAYOUT_*`
/// combinations used by `ff_ac3_channel_layout_tab`.
mod ch {
    pub const FL: u16 = 1 << 0;
    pub const FR: u16 = 1 << 1;
    pub const FC: u16 = 1 << 2;
    pub const BC: u16 = 1 << 8;
    pub const SL: u16 = 1 << 9;
    pub const SR: u16 = 1 << 10;

    pub const MONO: u16 = FC;
    pub const STEREO: u16 = FL | FR;
    pub const SURROUND: u16 = STEREO | FC;
    pub const TWO_ONE: u16 = STEREO | BC;
    pub const FOUR_POINT_ZERO: u16 = SURROUND | BC;
    pub const TWO_TWO: u16 = STEREO | SL | SR;
    pub const FIVE_POINT_ZERO: u16 = SURROUND | SL | SR;
}

/// Map audio coding mode (acmod) to channel layout mask.
///
/// Literal port of `ff_ac3_channel_layout_tab` from
/// `libavformat/ac3_channel_layout_tab.c` / `libavcodec/ac3_channel_layout_tab.h`
/// (release/9.1). The C table is `uint16_t`, so the 64-bit `AV_CH_LAYOUT_*`
/// constants are truncated here exactly as in C - every value used fits.
pub const AC3_CHANNEL_LAYOUT_TAB: [u16; 8] = [
    ch::STEREO,          // AC3_CHMODE_DUALMONO
    ch::MONO,            // AC3_CHMODE_MONO
    ch::STEREO,          // AC3_CHMODE_STEREO
    ch::SURROUND,        // AC3_CHMODE_3F
    ch::TWO_ONE,         // AC3_CHMODE_2F1R
    ch::FOUR_POINT_ZERO, // AC3_CHMODE_3F1R
    ch::TWO_TWO,         // AC3_CHMODE_2F2R
    ch::FIVE_POINT_ZERO, // AC3_CHMODE_3F2R
];

/// `eac3_blocks` (`ac3_parser.c`): numblkscod -> number of 256-sample blocks.
const EAC3_BLOCKS: [i32; 4] = [1, 2, 3, 6];

/// `EAC3_FRAME_TYPE_RESERVED` (ac3.h).
const EAC3_FRAME_TYPE_RESERVED: u32 = 3;

#[derive(Debug, Clone, Copy)]
struct HdrInfo {
    bsid: i32,
    frame_size: usize,
    sample_rate: i32,
    channels: i32,
    /// `AC3HeaderInfo.channel_layout`: `ff_ac3_channel_layout_tab[acmod]` |
    /// LFE. Same field the parser copies into `AVCodecContext.ch_layout`.
    channel_layout: u16,
    bit_rate: i32,
    /// 256-sample blocks in this frame (always 6 for AC-3).
    num_blocks: i32,
}

/// True when `data[off..]` starts with a (possibly byte-swapped) AC-3
/// syncword. Returns whether the 16-bit words are swapped.
fn sync_at(data: &[u8], off: usize) -> Option<bool> {
    let a = *data.get(off)?;
    let b = *data.get(off + 1)?;
    if a == 0x0B && b == 0x77 {
        Some(false)
    } else if a == 0x77 && b == 0x0B {
        Some(true)
    } else {
        None
    }
}

/// Minimal syncframe header parse sufficient for demuxing.
///
/// Mirrors `ff_ac3_parse_header()` (`ac3_parser.c` release/9.1): the plain
/// AC-3 path plus the E-AC-3 path including `eac3_parse_header()`'s frame
/// type/substream checks. The C function reads bsi fields past these; only
/// the fields this demuxer exposes are parsed.
fn parse_hdr(d: &[u8]) -> Option<HdrInfo> {
    let swapped = d.len() >= 2 && d[0] == 0x77 && d[1] == 0x0B;
    parse_hdr_inner(d, swapped)
}

/// [`parse_hdr`] with the 16-bit word order forced, like the probe's `buf3`
/// swap path which decides once from the chain start.
fn parse_hdr_inner(d: &[u8], swapped: bool) -> Option<HdrInfo> {
    if d.len() < 7 {
        return None;
    }
    let (b0, b1) = if swapped { (d[1], d[0]) } else { (d[0], d[1]) };
    if b0 != 0x0B || b1 != 0x77 {
        return None;
    }
    // Big-endian bit reader over the (word-swapped) bitstream. Bytes past
    // the end read as zero, like GetBitContext over a padded buffer.
    let get = |bitpos: usize, n: usize| -> u32 {
        let raw = |idx: usize| d.get(idx).copied().unwrap_or(0);
        let mut v = 0u32;
        for i in 0..n {
            let p = bitpos + i;
            let byte = if swapped {
                // byte-swapped stream: swap each 16-bit word first
                let bp = p >> 3;
                let w = bp & !1;
                if (bp & 1) == 0 { raw(w + 1) } else { raw(w) }
            } else {
                raw(p >> 3)
            };
            v = (v << 1) | u32::from((byte >> (7 - (p & 7))) & 1);
        }
        v
    };

    let bsid = get(40, 5) as i32;
    if bsid > 16 {
        return None;
    }

    if bsid > 10 {
        // Enhanced AC-3: frame_type(2) substreamid(3) framesize11 ...
        let frame_type = get(16, 2);
        if frame_type == EAC3_FRAME_TYPE_RESERVED {
            return None; // AC3_PARSE_ERROR_FRAME_TYPE
        }
        if get(18, 3) != 0 {
            return None; // eac3_parse_header rejects dependent substreams
        }
        let frame_size = ((get(21, 11) as usize) + 1) << 1;
        if frame_size < 7 {
            return None; // AC3_PARSE_ERROR_FRAME_SIZE
        }
        let sr_code = get(32, 2) as i32;
        let (sample_rate, num_blocks) = if sr_code == 3 {
            let sr_code2 = get(34, 2) as i32;
            if sr_code2 == 3 {
                return None; // AC3_PARSE_ERROR_SAMPLE_RATE
            }
            // Half of the indicated rate; num_blocks is not coded.
            (SAMPLE_RATE_TAB[sr_code2 as usize] / 2, 6)
        } else {
            (
                SAMPLE_RATE_TAB[sr_code as usize],
                EAC3_BLOCKS[get(34, 2) as usize],
            )
        };
        let channel_mode = get(36, 3) as i32;
        let lfe_on = get(39, 1) != 0;
        let channels = CHANNELS_TAB[channel_mode as usize] + i32::from(lfe_on);
        let bit_rate =
            (8 * frame_size as i64 * i64::from(sample_rate) / (i64::from(num_blocks) * 256)) as i32;
        return Some(HdrInfo {
            bsid,
            frame_size,
            sample_rate,
            channels,
            channel_layout: AC3_CHANNEL_LAYOUT_TAB[channel_mode as usize]
                | if lfe_on { AV_CH_LOW_FREQUENCY } else { 0 },
            bit_rate,
            num_blocks,
        });
    }

    // Normal AC-3.
    let sr_code = get(32, 2) as i32;
    if sr_code == 3 {
        return None;
    }
    let fsc = get(34, 6) as usize;
    if fsc > 37 {
        return None;
    }
    let frame_size = FRAME_SIZE_TAB[fsc][sr_code as usize] as usize * 2;
    let channel_mode = get(48, 3) as i32;
    let mut pos = 51;
    if channel_mode == 2 {
        pos += 2; // dsurmod
    } else {
        if (channel_mode & 1) != 0 && channel_mode != 1 {
            pos += 2; // cmixlev
        }
        if (channel_mode & 4) != 0 {
            pos += 2; // surmixlev
        }
    }
    let lfe_on = get(pos, 1) != 0;
    let sr_shift = bsid.max(8) - 8;
    let sample_rate = SAMPLE_RATE_TAB[sr_code as usize] >> sr_shift;
    let channels = CHANNELS_TAB[channel_mode as usize] + i32::from(lfe_on);

    Some(HdrInfo {
        bsid,
        frame_size,
        sample_rate,
        channels,
        channel_layout: AC3_CHANNEL_LAYOUT_TAB[channel_mode as usize]
            | if lfe_on { AV_CH_LOW_FREQUENCY } else { 0 },
        bit_rate: (BITRATE_TAB[fsc >> 1] * 1000) >> sr_shift,
        num_blocks: 6,
    })
}

/// One syncframe of the frame chain, as the AC-3 parser walks it.
#[derive(Debug, Clone, Copy)]
struct ChainFrame {
    hdr: HdrInfo,
    /// Offset of the syncword within the input.
    start: usize,
}

#[derive(Debug, Default)]
pub struct Ac3Demuxer {
    data: Vec<u8>,
    pos: usize,
    next_pts: i64,
    started: bool,
    /// Frames the AC-3 parser commits before EOF (every frame but the final
    /// flushed one).
    committed: usize,
    /// Index of the next packet in [`Self::read_packet`] order.
    packet_index: usize,
    /// `avctx->sample_rate` and `s1->duration` (in samples) left by the last
    /// committed frame: the values the parser still holds when it flushes the
    /// final frame.
    last_committed_rate: i32,
    last_committed_samples: i64,
}

impl Ac3Demuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Probe used by the single demuxer registered in this crate.
    ///
    /// Upstream registers two demuxers (`ac3` and `eac3`) that share
    /// `ac3_eac3_probe()` but pass different `expected_codec_id`s. This crate
    /// registers one demuxer for both, so the expected codec id is not
    /// filtered here; [`Self::probe_ac3_bytes`] / [`Self::probe_eac3_bytes`]
    /// expose the literal per-demuxer behaviour.
    #[must_use]
    pub fn probe_bytes(data: &[u8]) -> i32 {
        Self::ac3_eac3_probe(data, None)
    }

    /// Literal `ac3_probe()`: `ac3_eac3_probe(p, AV_CODEC_ID_AC3)`.
    #[must_use]
    pub fn probe_ac3_bytes(data: &[u8]) -> i32 {
        Self::ac3_eac3_probe(data, Some(AV_CODEC_ID_AC3))
    }

    /// Literal `eac3_probe()`: `ac3_eac3_probe(p, AV_CODEC_ID_EAC3)`.
    #[must_use]
    pub fn probe_eac3_bytes(data: &[u8]) -> i32 {
        Self::ac3_eac3_probe(data, Some(AV_CODEC_ID_EAC3))
    }

    /// Port of `ac3_eac3_probe()` (`ac3dec.c`): count CRC-valid frames chained
    /// from every syncword; score tiers match upstream
    /// (`AVPROBE_SCORE_EXTENSION` = 50). `expected_codec_id == None` is the
    /// single-demuxer extension described on [`Self::probe_bytes`].
    fn ac3_eac3_probe(data: &[u8], expected_codec_id: Option<i32>) -> i32 {
        // keep this in sync with mp3 probe, both need to avoid
        // issues with MPEG-files!
        const EXT: i32 = 50;

        /// CRC-16 ANSI over one frame, swapping 16-bit words first for a
        /// byte-swapped stream (`ac3dec.c` buf3 path).
        fn frame_crc_ok(data: &[u8], off: usize, frame_size: usize, swapped: bool) -> bool {
            let Some(tab) = rustmpeg_util::av_crc_get_table(rustmpeg_util::AvCrcId::Crc16Ansi)
            else {
                return false;
            };
            if swapped {
                let mut tmp: Vec<u8> = data[off..off + frame_size].to_vec();
                for pair in tmp.chunks_exact_mut(2) {
                    pair.swap(0, 1);
                }
                rustmpeg_util::av_crc(tab, 0, &tmp[2..]) == 0
            } else {
                rustmpeg_util::av_crc(tab, 0, &data[off + 2..off + frame_size]) == 0
            }
        }

        let end = data.len();
        let mut max_frames = 0i32;
        let mut first_frames = 0i32;
        // Declared outside the scan loop in C: once a chain sees E-AC-3 the
        // codec id stays E-AC-3 for every later chain.
        let mut codec_id = AV_CODEC_ID_AC3;

        for buf in 0..end {
            // Upstream only requires a syncword after the first byte.
            if buf > 0 && sync_at(data, buf).is_none() {
                continue;
            }
            // C decides the word order once from the chain start (`buf[0]`)
            // and reuses it for every frame parsed in this chain.
            let chain_swapped = sync_at(data, buf) == Some(true);
            let mut buf2 = buf;
            let mut frames = 0i32;
            while buf2 < end {
                // Skip an MPEG info block header if present ("\x1\x10").
                if data.get(buf2..buf2 + 2) == Some(&[0x1, 0x10]) {
                    if buf2 + 16 > end {
                        break;
                    }
                    buf2 += 16;
                }
                let Some(hdr) = parse_hdr_inner(&data[buf2..], chain_swapped) else {
                    break;
                };
                if buf2 + hdr.frame_size > end {
                    break;
                }
                if !frame_crc_ok(data, buf2, hdr.frame_size, chain_swapped) {
                    break;
                }
                if hdr.bsid > 10 {
                    codec_id = AV_CODEC_ID_EAC3;
                }
                buf2 += hdr.frame_size;
                frames += 1;
            }
            max_frames = max_frames.max(frames);
            if buf == 0 {
                first_frames = frames;
            }
        }

        if let Some(expected) = expected_codec_id {
            if codec_id != expected {
                return 0;
            }
        }
        // keep this in sync with mp3 probe, both need to avoid
        // issues with MPEG-files!
        if first_frames >= 7 {
            EXT + 2
        } else if max_frames > 200 {
            EXT
        } else if max_frames >= 4 {
            EXT / 2
        } else if max_frames >= 1 {
            1
        } else {
            0
        }
    }

    fn load_all(&mut self, io: &mut dyn AvioRead) -> Result<(), i32> {
        let mut buf = vec![0u8; 8192];
        loop {
            match io.avio_read(&mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    self.data.extend_from_slice(&buf[..n]);
                    if n < buf.len() {
                        break;
                    }
                }
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }

    /// Start offset of the first syncword, or `AVERROR_INVALIDDATA`.
    fn first_sync(&self) -> Result<usize, i32> {
        let mut start = 0usize;
        loop {
            if start + 1 >= self.data.len() {
                return Err(AVERROR_INVALIDDATA);
            }
            if sync_at(&self.data, start).is_some() {
                return Ok(start);
            }
            start += 1;
        }
    }

    /// Syncframes chained from `start`, mirroring the parser's
    /// resync-and-advance loop. A truncated final frame is included: the
    /// parser still flushes it at EOF (that is what its packet duration
    /// counts).
    fn scan_chain(&self, mut start: usize) -> Vec<ChainFrame> {
        let mut frames = Vec::new();
        loop {
            while start + 1 < self.data.len() && sync_at(&self.data, start).is_none() {
                start += 1;
            }
            if start + 1 >= self.data.len() {
                break;
            }
            let Some(hdr) = parse_hdr(&self.data[start..]) else {
                break;
            };
            frames.push(ChainFrame { hdr, start });
            if hdr.frame_size < 7 || start + hdr.frame_size > self.data.len() {
                break;
            }
            start += hdr.frame_size;
        }
        frames
    }

    /// `avctx->bit_rate` after `avformat_find_stream_info()` for the frames
    /// the AC-3 parser committed, i.e. the value `ff_aac_ac3_parse()` leaves in
    /// the codec context (later copied to `AVCodecParameters.bit_rate` and used
    /// to estimate the duration).
    ///
    /// AC-3 averages `avctx->bit_rate += (bit_rate - avctx->bit_rate) /
    /// frame_number` over the committed frames. Once `avctx->codec_id` has
    /// latched to E-AC-3 the average stops being updated (it is *not* reset to
    /// that frame's rate): `if (!CONFIG_EAC3_DECODER || avctx->codec_id !=
    /// AV_CODEC_ID_EAC3)`. The frame counter keeps advancing regardless.
    fn parser_bit_rate(committed: &[ChainFrame]) -> i64 {
        let mut rate = 0i64;
        let mut frame_number = 0i64;
        for f in committed {
            frame_number += 1;
            if f.hdr.bsid > 10 {
                continue;
            }
            rate += (i64::from(f.hdr.bit_rate) - rate) / frame_number;
        }
        rate
    }
}

impl InputFormat for Ac3Demuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        Self::probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "ac3"
    }

    fn long_name(&self) -> &'static str {
        "raw AC-3"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        self.load_all(io)?;
        if self.data.is_empty() {
            return Err(AVERROR_INVALIDDATA);
        }
        let start = self.first_sync()?;
        if parse_hdr(&self.data[start..]).is_none() {
            return Err(AVERROR_INVALIDDATA);
        }
        self.pos = start;

        let frames = self.scan_chain(start);

        // The stream codec id is the raw demuxer's: `ac3` unless the probe
        // latched E-AC-3 (then `eac3` wins). Upstream's probe only sees a
        // bounded prefix, but the whole input is loaded here, so the latch is
        // taken over the frame chain (the same decision for well-formed
        // streams); this crate exposes both demuxers through one type.
        let is_eac3 = frames.iter().any(|f| f.hdr.bsid > 10);
        let codec_id = if is_eac3 {
            AV_CODEC_ID_EAC3
        } else {
            AV_CODEC_ID_AC3
        };

        // The parser commits every frame but the final one, which is only
        // flushed at EOF (its `got_frame` block never runs). A lone frame
        // ending exactly at EOF is not committed either: the probe decoder
        // decodes it instead, leaving the same values as counting it.
        let committed = frames.len().saturating_sub(1);
        let effective =
            if frames.len() == 1 && frames[0].start + frames[0].hdr.frame_size == self.data.len() {
                1
            } else {
                committed
            };

        // avformat_find_stream_info(): the raw demuxer reports no duration,
        // so the bit rate drives estimate_timings_from_bit_rate().
        let bit_rate = if is_eac3 {
            // E-AC-3 skips the parser average; the probe decoder decodes the
            // first packet (it is what fills in the missing channel layout)
            // and leaves that frame's bit rate behind.
            if effective > 0 {
                i64::from(frames[0].hdr.bit_rate)
            } else {
                0
            }
        } else {
            Self::parser_bit_rate(&frames[..effective])
        };
        let filesize = self.data.len() as i64;
        // st->duration = av_rescale(filesize, 8 * tb.den, bit_rate * tb.num)
        let duration_ts = if bit_rate > 0 {
            av_rescale(filesize, 8 * 90_000, bit_rate)
        } else {
            rustmpeg_util::AV_NOPTS_VALUE
        };

        // State the parser leaves for the final flushed packet.
        self.committed = committed;
        self.packet_index = 0;
        if committed > 0 {
            let last = &frames[committed - 1].hdr;
            self.last_committed_rate = last.sample_rate;
            self.last_committed_samples = i64::from(last.num_blocks) * 256;
        } else {
            self.last_committed_rate = 0;
            self.last_committed_samples = 0;
        }

        // `avctx->sample_rate` follows the parser for every committed frame
        // (E-AC-3 included); with none committed it stays 0 (the probe
        // decoder only fills it on a full decode).
        let sample_rate = if effective > 0 {
            frames[effective - 1].hdr.sample_rate
        } else {
            0
        };
        // Channel layout: AC-3 gets it from the parser's last committed frame.
        // E-AC-3 skips it in the parser, so the probe decoder's first decoded
        // frame leaves it; with no committed frame even AC-3 keeps that
        // partial decode's layout (the decoder runs, then fails).
        let layout_idx = if is_eac3 {
            0
        } else {
            effective.saturating_sub(1)
        };
        let layout = frames.get(layout_idx).map(|f| f.hdr);

        let st = ctx.new_stream();
        st.codecpar.codec_id = codec_id;
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.sample_rate = sample_rate;
        if let Some(h) = layout {
            if h.channel_layout != 0 {
                // av_channel_layout_from_mask(): nb_channels is the popcount.
                st.codecpar.ch_layout.nb_channels =
                    i32::try_from(h.channel_layout.count_ones()).unwrap_or_default();
                st.codecpar.ch_layout.mask = u64::from(h.channel_layout);
            } else {
                // AV_CHANNEL_ORDER_UNSPEC keeps the coded channel count.
                st.codecpar.ch_layout.nb_channels = h.channels;
                st.codecpar.ch_layout.mask = 0;
            }
        }
        st.codecpar.format = rustmpeg_util::AV_SAMPLE_FMT_FLTP;
        st.codecpar.bit_rate = bit_rate;
        st.duration = duration_ts;
        st.time_base = rustmpeg_util::AVRational::new(1, 90000); // upstream raw-ac3 demuxer tb
        st.start_time = 0;

        ctx.start_time = 0;
        // ic->bit_rate starts as the sum of the stream bit rates.
        ctx.bit_rate = bit_rate;
        if duration_ts != rustmpeg_util::AV_NOPTS_VALUE {
            // update_stream_timings(): format duration, then bit rate back
            // from it as a double truncated to int64.
            ctx.duration = av_rescale_q(
                duration_ts,
                rustmpeg_util::AVRational::new(1, 90_000),
                AV_TIME_BASE_Q,
            );
            if ctx.duration > 0 {
                ctx.bit_rate = (filesize as f64 * 8.0 * 1_000_000.0 / ctx.duration as f64) as i64;
            }
        }

        ctx.format_name = if is_eac3 {
            "eac3".to_string()
        } else {
            "ac3".to_string()
        };
        ctx.format_long_name = if is_eac3 {
            "raw E-AC-3".to_string()
        } else {
            "raw AC-3".to_string()
        };
        self.started = true;
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        if !self.started {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut start = self.pos;
        loop {
            if start + 1 >= self.data.len() {
                return Err(AVERROR_EOF);
            }
            if sync_at(&self.data, start).is_some() {
                break;
            }
            start += 1;
        }
        let hdr = parse_hdr(&self.data[start..]).ok_or(AVERROR_INVALIDDATA)?;
        let len = hdr.frame_size.min(self.data.len() - start);
        if len < 7 {
            return Err(AVERROR_EOF);
        }
        let mut pkt = AVPacket::new(&self.data[start..start + len]);
        pkt.stream_index = 0;
        pkt.pts = self.next_pts;
        pkt.dts = self.next_pts;
        // Parser duration: num_blocks * 256 samples rescaled to the 1/90000
        // time base with the current frame's sample rate (AV_ROUND_DOWN). The
        // final frame is flushed with the parser's stale values: the previous
        // committed frame's duration and sample rate (0 when none committed).
        let (rate, samples) = if self.packet_index < self.committed {
            (hdr.sample_rate, i64::from(hdr.num_blocks) * 256)
        } else {
            (self.last_committed_rate, self.last_committed_samples)
        };
        pkt.duration = if rate > 0 {
            samples * 90_000 / i64::from(rate)
        } else {
            0
        };
        pkt.pos = start as i64;
        pkt.flags = pkt_flag::KEY;
        if let Some(st) = ctx.streams.first_mut() {
            pkt.time_base = st.time_base;
        }
        self.next_pts += pkt.duration;
        self.packet_index += 1;
        self.pos = start + len;
        Ok(pkt)
    }
}

/// `ff_ac3_muxer` (`libavformat/rawenc.c`): raw AC-3 passthrough.
///
/// `p.audio_codec = AV_CODEC_ID_AC3` with
/// `FF_OFMT_FLAG_ONLY_DEFAULT_CODECS` rejects E-AC-3 streams with
/// `AVERROR(EINVAL)`, exactly like `ffmpeg -f ac3` on an E-AC-3 input
/// ("ac3 muxer supports only codec ac3 for type audio").
#[derive(Debug, Default)]
pub struct Ac3Muxer {
    started: bool,
}

impl Ac3Muxer {
    /// `p.mime_type`.
    pub const MIME_TYPE: &'static str = "audio/x-ac3";
    /// `p.extensions`.
    pub const EXTENSIONS: &'static str = "ac3";

    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl OutputFormat for Ac3Muxer {
    fn name(&self) -> &'static str {
        "ac3"
    }

    fn long_name(&self) -> &'static str {
        "raw AC-3"
    }

    fn write_header(
        &mut self,
        ctx: &mut AVFormatContext,
        _io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        let st = ctx.streams.first().ok_or_else(|| averror(22))?;
        if st.codecpar.codec_id != AV_CODEC_ID_AC3 {
            return Err(averror(22));
        }
        self.started = true;
        ctx.format_name = "ac3".to_string();
        ctx.format_long_name = "raw AC-3".to_string();
        Ok(())
    }

    fn write_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        if !self.started {
            return Err(averror(22));
        }
        io.avio_write(pkt.data())?;
        Ok(())
    }

    fn write_trailer(
        &mut self,
        _ctx: &mut AVFormatContext,
        _io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        Ok(())
    }
}

/// `ff_eac3_muxer` (`libavformat/rawenc.c`): raw E-AC-3 passthrough.
///
/// Mirror of [`Ac3Muxer`] for `AV_CODEC_ID_EAC3`; AC-3 streams are rejected
/// with `AVERROR(EINVAL)` ("eac3 muxer supports only codec eac3 for type
/// audio").
#[derive(Debug, Default)]
pub struct Eac3Muxer {
    started: bool,
}

impl Eac3Muxer {
    /// `p.mime_type`.
    pub const MIME_TYPE: &'static str = "audio/x-eac3";
    /// `p.extensions`.
    pub const EXTENSIONS: &'static str = "eac3,ec3";

    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl OutputFormat for Eac3Muxer {
    fn name(&self) -> &'static str {
        "eac3"
    }

    fn long_name(&self) -> &'static str {
        "raw E-AC-3"
    }

    fn write_header(
        &mut self,
        ctx: &mut AVFormatContext,
        _io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        let st = ctx.streams.first().ok_or_else(|| averror(22))?;
        if st.codecpar.codec_id != AV_CODEC_ID_EAC3 {
            return Err(averror(22));
        }
        self.started = true;
        ctx.format_name = "eac3".to_string();
        ctx.format_long_name = "raw E-AC-3".to_string();
        Ok(())
    }

    fn write_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        if !self.started {
            return Err(averror(22));
        }
        io.avio_write(pkt.data())?;
        Ok(())
    }

    fn write_trailer(
        &mut self,
        _ctx: &mut AVFormatContext,
        _io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// RTP AC-3 payload (RFC 4184) - port of libavformat/rtpdec_ac3.c
// ---------------------------------------------------------------------------

/// `RTP_AC3_PAYLOAD_HEADER_SIZE` (`rtpdec_ac3.c`).
pub const RTP_AC3_PAYLOAD_HEADER_SIZE: usize = 2;

/// `RTP_FLAG_KEY` (rtpdec.h).
pub const RTP_FLAG_KEY: i32 = 0x1;
/// `RTP_FLAG_MARKER` (rtpdec.h).
pub const RTP_FLAG_MARKER: i32 = 0x2;

/// `AVERROR(EAGAIN)`: "more fragments needed", the C handler's return value.
pub const AVERROR_EAGAIN: i32 = averror(11);

/// Per-stream state of the RFC 4184 AC-3 depacketizer.
///
/// C `PayloadContext` fields are kept 1:1; `fragment` is `Option<Vec<u8>>`
/// because the C `AVIOContext *fragment` dynamic buffer is `NULL` when
/// closed. No stream/packet objects are needed: [`Self::handle_packet`]
/// returns the payload the C function would have written into `AVPacket`.
#[derive(Debug, Default)]
pub struct Ac3RtpPayloadContext {
    nr_frames: u32,
    last_frame: u32,
    timestamp: u32,
    fragment: Option<Vec<u8>>,
}

impl Ac3RtpPayloadContext {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Port of `ac3_handle_packet()` (`rtpdec_ac3.c`).
    ///
    /// `timestamp` is the RTP timestamp, in/out exactly like the C
    /// `uint32_t *timestamp` argument; `flags` carries `RTP_FLAG_*`.
    ///
    /// Returns:
    /// * `Ok(Some(payload))` - one complete AC-3 packet (the C `return 0`
    ///   after `ff_rtp_finalize_packet`, or the complete-frame case);
    /// * `Err(AVERROR_EAGAIN)` - fragment stored, more RTP packets needed;
    /// * `Err(AVERROR_INVALIDDATA)` - malformed payload, like C.
    ///
    /// # Errors
    /// [`AVERROR_EAGAIN`] while a fragmented frame set is incomplete, or
    /// [`AVERROR_INVALIDDATA`] for a payload the C handler rejects (short
    /// packet, zero frame count, timestamp/frame-count mismatch, missing
    /// fragments).
    pub fn handle_packet(
        &mut self,
        timestamp: &mut u32,
        buf: &[u8],
        flags: i32,
    ) -> Result<Option<Vec<u8>>, i32> {
        if buf.len() < RTP_AC3_PAYLOAD_HEADER_SIZE + 1 {
            return Err(AVERROR_INVALIDDATA);
        }
        let frame_type = u32::from(buf[0] & 0x3);
        let nr_frames = u32::from(buf[1]);
        let buf = &buf[RTP_AC3_PAYLOAD_HEADER_SIZE..];

        match frame_type {
            // One or more complete frames.
            0 => {
                if nr_frames == 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
                Ok(Some(buf.to_vec()))
            }
            // First fragment (1) or first fragment of a new frame set (2).
            1 | 2 => {
                self.fragment = None; // ffio_free_dyn_buf()
                self.last_frame = 1;
                self.nr_frames = nr_frames;
                self.fragment = Some(buf.to_vec()); // avio_open_dyn_buf + avio_write
                self.timestamp = *timestamp;
                Err(AVERROR_EAGAIN)
            }
            // Fragment other than first.
            _ => {
                let Some(fragment) = self.fragment.as_mut() else {
                    // "Received packet without a start fragment; dropping."
                    return Err(AVERROR_EAGAIN);
                };
                if nr_frames != self.nr_frames || self.timestamp != *timestamp {
                    self.fragment = None;
                    return Err(AVERROR_INVALIDDATA);
                }
                fragment.extend_from_slice(buf);
                self.last_frame += 1;

                if flags & RTP_FLAG_MARKER == 0 {
                    return Err(AVERROR_EAGAIN);
                }
                if self.last_frame != self.nr_frames {
                    self.fragment = None;
                    return Err(AVERROR_INVALIDDATA);
                }
                // ff_rtp_finalize_packet(): close the dyn buf into a packet.
                Ok(Some(self.fragment.take().unwrap_or_default()))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_rejects_garbage() {
        assert_eq!(Ac3Demuxer::probe_bytes(b"hello world, not ac3......."), 0);
    }

    #[test]
    fn channel_layout_table_matches_upstream() {
        // Literal ff_ac3_channel_layout_tab values (uint16_t truncation of
        // AV_CH_LAYOUT_*): stereo, mono, stereo, surround, 2.1, 4.0, 2/2, 5.0.
        assert_eq!(
            AC3_CHANNEL_LAYOUT_TAB,
            [0x3, 0x4, 0x3, 0x7, 0x103, 0x107, 0x603, 0x607]
        );
    }

    /// Big-endian bit writer for crafted headers.
    fn put_bits(buf: &mut [u8], mut pos: usize, n: usize, val: u32) {
        for i in (0..n).rev() {
            let bit = ((val >> i) & 1) as u8;
            buf[pos >> 3] |= bit << (7 - (pos & 7));
            pos += 1;
        }
    }

    fn eac3_hdr(
        frame_type: u32,
        substream: u32,
        frame_size_words: u32,
        sr_code: u32,
        sr_or_blocks: u32,
        acmod: u32,
        lfe: u32,
    ) -> Vec<u8> {
        let mut b = vec![0u8; 16];
        put_bits(&mut b, 0, 16, 0x0B77);
        put_bits(&mut b, 16, 2, frame_type);
        put_bits(&mut b, 18, 3, substream);
        put_bits(&mut b, 21, 11, frame_size_words);
        put_bits(&mut b, 32, 2, sr_code);
        put_bits(&mut b, 34, 2, sr_or_blocks);
        put_bits(&mut b, 36, 3, acmod);
        put_bits(&mut b, 39, 1, lfe);
        put_bits(&mut b, 40, 5, 16); // bsid
        b
    }

    #[test]
    fn eac3_header_fields() {
        // 6 blocks, 48 kHz, 5.1, 768-byte frame: CBR 192 kbit/s.
        let h = parse_hdr(&eac3_hdr(0, 0, 383, 0, 3, 7, 1)).unwrap();
        assert_eq!(h.frame_size, 768);
        assert_eq!(h.sample_rate, 48000);
        assert_eq!(h.num_blocks, 6);
        assert_eq!(h.channels, 6);
        assert_eq!(h.channel_layout, 0x60F);
        assert_eq!(h.bit_rate, 192_000);

        // numblkscod 0 -> one 256-sample block; bit rate accounts for it.
        let h = parse_hdr(&eac3_hdr(0, 0, 383, 0, 0, 2, 0)).unwrap();
        assert_eq!(h.num_blocks, 1);
        assert_eq!(h.bit_rate, 192_000 * 6);

        // sr_code 3: half of sr_code2's rate, num_blocks stays 6.
        let h = parse_hdr(&eac3_hdr(0, 0, 383, 3, 0, 2, 0)).unwrap();
        assert_eq!(h.sample_rate, 24000);
        assert_eq!(h.num_blocks, 6);
        assert_eq!(h.bit_rate, 96_000);

        // Rejections mirror `ac3_parser.c`.
        assert!(parse_hdr(&eac3_hdr(3, 0, 383, 0, 3, 2, 0)).is_none()); // reserved frame type
        assert!(parse_hdr(&eac3_hdr(0, 1, 383, 0, 3, 2, 0)).is_none()); // dependent substream
        assert!(parse_hdr(&eac3_hdr(0, 0, 2, 0, 3, 2, 0)).is_none()); // frame_size 6 < 7
        assert!(parse_hdr(&eac3_hdr(0, 0, 383, 3, 3, 2, 0)).is_none()); // sr_code2 3
    }

    fn ac3_hdr(fsc: u32, sr_code: u32, acmod: u32, lfe: u32) -> Vec<u8> {
        let mut b = vec![0u8; 16];
        put_bits(&mut b, 0, 16, 0x0B77);
        put_bits(&mut b, 16, 16, 0); // crc1
        put_bits(&mut b, 32, 2, sr_code);
        put_bits(&mut b, 34, 6, fsc);
        put_bits(&mut b, 40, 5, 8); // bsid
        put_bits(&mut b, 45, 3, 0); // bsmod
        put_bits(&mut b, 48, 3, acmod);
        let mut pos = 51;
        if acmod == 2 {
            pos += 2;
        } else {
            if acmod & 1 != 0 && acmod != 1 {
                pos += 2;
            }
            if acmod & 4 != 0 {
                pos += 2;
            }
        }
        put_bits(&mut b, pos, 1, lfe);
        b
    }

    #[test]
    fn ac3_header_channel_layout() {
        for acmod in 0..8u32 {
            let h = parse_hdr(&ac3_hdr(8, 0, acmod, 0)).unwrap();
            assert_eq!(h.channel_layout, AC3_CHANNEL_LAYOUT_TAB[acmod as usize]);
            assert_eq!(h.num_blocks, 6);
        }
        // 3/2 + LFE is 5.1(side) in FFmpeg's 5POINT0|LFE layout. fsc 20 is
        // 192 kbit/s at 48 kHz (768-byte frames).
        let h = parse_hdr(&ac3_hdr(20, 0, 7, 1)).unwrap();
        assert_eq!(h.channel_layout, 0x60F);
        assert_eq!(h.channels, 6);
        assert_eq!(h.bit_rate, 192_000);
        assert_eq!(h.frame_size, 768);

        // 44.1 kHz 192 kbit/s uses the second frame-size column.
        let h = parse_hdr(&ac3_hdr(20, 1, 2, 0)).unwrap();
        assert_eq!(h.sample_rate, 44100);
        assert_eq!(h.frame_size, 834);

        // bsid 9 shifts the sample rate and bit rate down by one (sr_shift 1).
        let mut b = ac3_hdr(20, 0, 2, 0);
        put_bits(&mut b, 40, 5, 9);
        let h = parse_hdr(&b).unwrap();
        assert_eq!(h.sample_rate, 24000);
        assert_eq!(h.bit_rate, 96_000);
        assert_eq!(h.frame_size, 768);
    }

    #[test]
    fn rtp_complete_frame() {
        let mut c = Ac3RtpPayloadContext::new();
        let mut ts = 1234;
        let out = c
            .handle_packet(&mut ts, &[0x00, 0x01, 0xAA, 0xBB], RTP_FLAG_MARKER)
            .unwrap();
        assert_eq!(out.as_deref(), Some(&[0xAA, 0xBB][..]));
        // frame_type 0 with nr_frames 0 is invalid.
        assert_eq!(
            c.handle_packet(&mut ts, &[0x00, 0x00, 0xAA], 0)
                .unwrap_err(),
            AVERROR_INVALIDDATA
        );
        // Too short.
        assert_eq!(
            c.handle_packet(&mut ts, &[0x00, 0x01], 0).unwrap_err(),
            AVERROR_INVALIDDATA
        );
    }

    #[test]
    fn rtp_fragmented_frame() {
        let mut c = Ac3RtpPayloadContext::new();
        let mut ts = 42;
        // 3 fragments: first (type 1), continuation, final with marker.
        assert_eq!(
            c.handle_packet(&mut ts, &[0x01, 0x03, 1, 2], 0)
                .unwrap_err(),
            AVERROR_EAGAIN
        );
        assert_eq!(
            c.handle_packet(&mut ts, &[0x03, 0x03, 3, 4], 0)
                .unwrap_err(),
            AVERROR_EAGAIN
        );
        let out = c
            .handle_packet(&mut ts, &[0x03, 0x03, 5], RTP_FLAG_MARKER)
            .unwrap();
        assert_eq!(out.as_deref(), Some(&[1u8, 2, 3, 4, 5][..]));
    }

    #[test]
    fn rtp_fragment_errors() {
        let mut c = Ac3RtpPayloadContext::new();
        let mut ts = 7;
        // Continuation without a start fragment.
        assert_eq!(
            c.handle_packet(&mut ts, &[0x03, 0x02, 9], RTP_FLAG_MARKER)
                .unwrap_err(),
            AVERROR_EAGAIN
        );
        // Start, then a mismatched timestamp.
        assert_eq!(
            c.handle_packet(&mut ts, &[0x01, 0x02, 1], 0).unwrap_err(),
            AVERROR_EAGAIN
        );
        assert_eq!(
            c.handle_packet(&mut 8, &[0x03, 0x02, 2], RTP_FLAG_MARKER)
                .unwrap_err(),
            AVERROR_INVALIDDATA
        );
        // Start, then a mismatched frame count.
        assert_eq!(
            c.handle_packet(&mut ts, &[0x01, 0x02, 1], 0).unwrap_err(),
            AVERROR_EAGAIN
        );
        assert_eq!(
            c.handle_packet(&mut ts, &[0x03, 0x03, 2], RTP_FLAG_MARKER)
                .unwrap_err(),
            AVERROR_INVALIDDATA
        );
        // Start, marker but fewer fragments than announced (last_frame counts
        // the start fragment, so one continuation is 2 of 3).
        assert_eq!(
            c.handle_packet(&mut ts, &[0x01, 0x03, 1], 0).unwrap_err(),
            AVERROR_EAGAIN
        );
        assert_eq!(
            c.handle_packet(&mut ts, &[0x03, 0x03, 2], RTP_FLAG_MARKER)
                .unwrap_err(),
            AVERROR_INVALIDDATA
        );
    }
}
