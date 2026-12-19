//! Raw AC-3/E-AC-3 container - port of `libavformat/ac3dec.c`:
//! probe by syncword + frame-size chain validation, packets come from the
//! AC-3 parser (`libavcodec/aac_ac3_parser.c` + `ac3_parser.c`): one packet
//! runs up to the next header the parser accepts, so dependent E-AC-3
//! substreams are folded into their independent frame's packet and trailing
//! bytes after the last frame end up in the final flushed packet.
//!
//! Stream parameters and duration follow `avformat_find_stream_info()`:
//! * `avctx->sample_rate` is updated by the parser for every committed
//!   packet (its header walk completed), so the last one wins; when nothing
//!   commits, the probe decoder's successful decode fills it in;
//! * `avctx->ch_layout` likewise comes from the last committed packet for
//!   AC-3, while for E-AC-3 the parser skips it and the probe decoder's first
//!   decoded frame (it stops once the parameters are complete) leaves it;
//! * the parser keeps a running average of the per-frame `hdr.bit_rate` for
//!   AC-3, while E-AC-3 deliberately skips it and the probe decoder's rate
//!   stays;
//! * packet durations are the parser duration rescaled with the sample rate
//!   in effect, or `av_get_audio_frame_duration()`'s fixed 1536 samples for
//!   AC-3 before the first commit; the final packet keeps the previous
//!   duration, and duration-less packets are back-filled from the first
//!   packet that has one (`update_initial_durations()`);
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
//!
//! # Port audit (`FFmpeg` release/9.1)
//!
//! Line-by-line audit of the AC-3 format-side sources and the libavcodec
//! parser files they drive. "Ported" means the full observable behaviour of
//! the C function is reproduced; "partial" lists exactly what is missing.
//!
//! ## `libavformat/ac3dec.c`
//!
//! | C | Rust | Status |
//! |---|---|---|
//! | `ac3_eac3_probe()` | `Ac3Demuxer::ac3_eac3_probe()` | ported: syncword scan from every byte, MPEG info-block skip, 8-byte swapped `buf3` window, CRC-16 chain, E-AC-3 codec latch, score tiers |
//! | `ac3_probe()` | `Ac3Demuxer::probe_ac3_bytes()` (and `probe_bytes()` without the codec filter) | ported |
//! | `eac3_probe()` | `Ac3Demuxer::probe_eac3_bytes()` | ported |
//! | `ff_ac3_demuxer` | `Ac3Demuxer` | name/long name/probe/read-header/read-packet ported; `AVFMT_GENERIC_INDEX`, `extensions`, `priv_class` (`raw_packet_size`) and `raw_codec_id` have no field in `InputFormat` |
//! | `ff_eac3_demuxer` | `Ac3Demuxer` + `probe_eac3_bytes()` | same; the separate registration and `extensions = "eac3,ec3"` are not modeled |
//!
//! ## `libavformat/eac3dec.c`
//!
//! Does not exist in release/9.1 (the E-AC-3 demuxer is `ff_eac3_demuxer` in
//! `ac3dec.c`); nothing to port.
//!
//! ## `libavformat/ac3_channel_layout_tab.c`
//!
//! | C | Rust | Status |
//! |---|---|---|
//! | file body (only `#include "libavcodec/ac3_channel_layout_tab.h"`) | [`AC3_CHANNEL_LAYOUT_TAB`] | ported; the table is the `uint16_t` truncation of the `AV_CH_LAYOUT_*` constants, identical to `libavcodec/ac3_channel_layout_tab.h` |
//!
//! ## `libavformat/rtpdec_ac3.c`
//!
//! | C | Rust | Status |
//! |---|---|---|
//! | `ac3_close_context()` | `Ac3RtpPayloadContext::close()` | ported |
//! | `ac3_handle_packet()` | `Ac3RtpPayloadContext::handle_packet()` | ported: payload header, complete-frame pass-through, first-fragment reset, continuation timestamp/frame-count checks, marker and last-frame checks, finalize |
//! | `ff_ac3_dynamic_handler` | `Ac3RtpPayloadContext` | `parse_packet`/`close` ported; `enc_name`, `codec_type`, `codec_id`, `need_parsing`, `priv_data_size` registration is not modeled (no RTP registry in this workspace) |
//!
//! ## `libavcodec/aac_ac3_parser.c`
//!
//! | C | Rust | Status |
//! |---|---|---|
//! | `ff_aac_ac3_parse()` | `Ac3Demuxer::parse_spans()`, `analyze_span()`, `find_stream_info_state()`, `assign_timestamps()` | ported for the raw AC-3/E-AC-3 path: the `get_next` loop with `ac3_sync()` and `ff_combine_frame()` assembly; the `got_frame` block (`avctx->sample_rate`, E-AC-3 codec latch, layout update skipped for E-AC-3, `s1->duration`, bit-rate average); `compute_pkt_fields()`/`update_initial_durations()` duration back-fill. Not modeled: the `PARSER_FLAG_COMPLETE_FRAMES` branch (the raw demuxer sets only `PARSER_FLAG_USE_CODEC_TS`), `s1->key_frame`, and `audio_service_type`/karaoke (`AVCodecParameters` has no such field) |
//! | `ff_ac3_parser` | parser simulation above | declaration metadata (codec list AC-3/E-AC-3, init/parse/close) modeled by the helpers |
//!
//! ## `libavcodec/ac3_parser.c`
//!
//! | C | Rust | Status |
//! |---|---|---|
//! | `ff_ac3_find_syncword()` | `Ac3Demuxer::find_syncword()` | ported |
//! | `ac3_parse_header()` | - | not modeled: it only fills `AC3HeaderInfo` bsi fields (dialog norm, compression, mix levels, timecodes, alternate syntax) the raw demuxer never reads, and has no error returns |
//! | `eac3_parse_header()` | `parse_hdr_inner()` | partial: reserved frame type / dependent substream rejection and the dependent channel-map popcount check are ported; the mixing and informational metadata (including `bitstream_mode`, which only feeds `audio_service_type`) are not modeled |
//! | `ff_ac3_parse_header()` | `parse_hdr_inner()` / `HdrInfo` | partial: every field the demuxer exposes (`bitstream_id`, frame size, sample rate, channels, channel layout, bit rate, `num_blocks`, `frame_type`) and every reject path are ported; `crc1`, `sr_shift`, `ac3_bit_rate_code`, mix levels, downmix flags and `channel_map` are not stored |
//! | `avpriv_ac3_parse_header()` | `parse_hdr_be()` | ported: errors map to `None`; the returned bit count is only checked for `< 0` by the parser |
//! | `av_ac3_parse_header()` | `parse_hdr_inner()` with the 32-byte cap / 8-byte swapped window | ported |
//! | `ac3_sync()` | `Ac3Demuxer::ac3_sync()` | ported, including the 54-bit `GetBitContext` window |
//! | `ac3_parse_init()` | `AC3_HEADER_SIZE`, CRC table lookup, `ac3_sync()` | modeled |
//!
//! The raw demuxer's `read_header`/`read_packet` entry points come from
//! `libavformat/rawdec.c` (`ff_raw_audio_read_header()`,
//! `ff_raw_read_partial_packet()`); their effects are modeled by
//! [`Ac3Demuxer::read_header`] / [`Ac3Demuxer::read_packet`].
//!
//! ## Known limits of the model
//!
//! * The probe sees the whole input, upstream only the probe buffer prefix;
//!   the codec latch for `probe_eac3_bytes()`/`probe_ac3_bytes()` is exact,
//!   the combined single-demuxer selection is the same for well-formed files.
//! * One demuxer type stands in for the separate `ac3`/`eac3` registrations.
//! * The probe-decoder simulation of `ac3_decode_frame()` only tracks
//!   header-level success (a complete frame or a tail of at most 16 bytes);
//!   error concealment, dependent-frame chaining and decoded sample values
//!   are out of scope.
//! * The dependent channel-map check is only reachable for `frame_type ==
//!   DEPENDENT` frames with `substreamid == 0`; ffmpeg's encoder writes
//!   dependent substreams with nonzero ids, so no oracle stream exists (unit
//!   tested instead).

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

/// `AC3_HEADER_SIZE` (`ac3_parser.c`).
const AC3_HEADER_SIZE: usize = 7;

/// `eac3_blocks` (`ac3_parser.c`): numblkscod -> number of 256-sample blocks.
const EAC3_BLOCKS: [i32; 4] = [1, 2, 3, 6];

/// `EAC3_MAX_CHANNELS` (`ac3.h`).
const EAC3_MAX_CHANNELS: u32 = 16;

/// `ff_eac3_custom_channel_map_locations[i][1]` (`ac3tab.c`): the channel
/// mask each dependent-substream channel-map bit adds. Values are the
/// `AV_CH_*` masks (`libavutil/channel_layout.h`); `eac3_parse_header()`
/// ORs them together and rejects a layout with more than
/// [`EAC3_MAX_CHANNELS`] channels.
const EAC3_CUSTOM_CHANNEL_MAP_LOCATIONS: [u64; 16] = [
    1 << 0,                // AV_CH_FRONT_LEFT
    1 << 2,                // AV_CH_FRONT_CENTER
    1 << 1,                // AV_CH_FRONT_RIGHT
    1 << 9,                // AV_CH_SIDE_LEFT
    1 << 10,               // AV_CH_SIDE_RIGHT
    (1 << 6) | (1 << 7),   // AV_CH_FRONT_LEFT_OF_CENTER | AV_CH_FRONT_RIGHT_OF_CENTER
    (1 << 4) | (1 << 5),   // AV_CH_BACK_LEFT | AV_CH_BACK_RIGHT
    1 << 8,                // AV_CH_BACK_CENTER
    1 << 11,               // AV_CH_TOP_CENTER
    (1 << 34) | (1 << 35), // AV_CH_SURROUND_DIRECT_LEFT | AV_CH_SURROUND_DIRECT_RIGHT
    (1 << 32) | (1 << 33), // AV_CH_WIDE_LEFT | AV_CH_WIDE_RIGHT
    (1 << 12) | (1 << 14), // AV_CH_TOP_FRONT_LEFT | AV_CH_TOP_FRONT_RIGHT
    1 << 13,               // AV_CH_TOP_FRONT_CENTER
    (1 << 15) | (1 << 17), // AV_CH_TOP_BACK_LEFT | AV_CH_TOP_BACK_RIGHT
    1 << 36,               // AV_CH_LOW_FREQUENCY_2
    1 << 3,                // AV_CH_LOW_FREQUENCY
];

/// `EAC3_FRAME_TYPE_DEPENDENT` (ac3.h).
const EAC3_FRAME_TYPE_DEPENDENT: u32 = 1;
/// `EAC3_FRAME_TYPE_AC3_CONVERT` (ac3.h); also what `ff_ac3_parse_header()`
/// reports for plain AC-3.
const EAC3_FRAME_TYPE_AC3_CONVERT: u32 = 2;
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
    /// `AC3HeaderInfo.frame_type`: 0 independent, 1 dependent, 2 AC-3
    /// converted (plain AC-3 always reports 2).
    frame_type: u32,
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
    parse_hdr_inner(d, swapped, usize::MAX)
}

/// [`parse_hdr`] with the 16-bit word order forced, like the probe's `buf3`
/// swap path which decides once from the chain start.
///
/// `bit_limit` caps how many bits may be read, mirroring the C callers whose
/// `GetBitContext` spans only part of the buffer: `ac3_sync()` reads 54 bits,
/// the probe's byte-swapped `buf3` header is 8 bytes and
/// `av_ac3_parse_header()` copies at most 32. Reads past the limit return
/// zero exactly like `get_bits()` over a zero-padded buffer.
fn parse_hdr_inner(d: &[u8], swapped: bool, bit_limit: usize) -> Option<HdrInfo> {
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
            let bit = if p >= bit_limit {
                0
            } else if swapped {
                // byte-swapped stream: swap each 16-bit word first
                let bp = p >> 3;
                let w = bp & !1;
                let byte = if (bp & 1) == 0 { raw(w + 1) } else { raw(w) };
                (byte >> (7 - (p & 7))) & 1
            } else {
                (raw(p >> 3) >> (7 - (p & 7))) & 1
            };
            v = (v << 1) | u32::from(bit);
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
        let substreamid = get(18, 3) as i32;
        if substreamid != 0 {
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

        // eac3_parse_header(): volume control params, then the dependent
        // stream channel map, whose combined layout must not exceed
        // EAC3_MAX_CHANNELS channels (AC3_PARSE_ERROR_CHANNEL_MAP).
        let mut p = 45;
        for _ in 0..if channel_mode != 0 { 1 } else { 2 } {
            p += 5; // dialog_normalization
            let compression_exists = get(p, 1) != 0;
            p += 1;
            if compression_exists {
                p += 8; // heavy_dynamic_range
            }
        }
        if frame_type == EAC3_FRAME_TYPE_DEPENDENT && get(p, 1) != 0 {
            let channel_map = get(p + 1, 16);
            let mut layout = 0u64;
            for (i, &mask) in EAC3_CUSTOM_CHANNEL_MAP_LOCATIONS.iter().enumerate() {
                if channel_map & (1 << (EAC3_MAX_CHANNELS - 1 - i as u32)) != 0 {
                    layout |= mask;
                }
            }
            if layout.count_ones() > EAC3_MAX_CHANNELS {
                return None;
            }
        }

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
            frame_type,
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
        frame_type: EAC3_FRAME_TYPE_AC3_CONVERT,
    })
}

/// `avpriv_ac3_parse_header()`: always big-endian, no byte-swap detection.
fn parse_hdr_be(d: &[u8]) -> Option<HdrInfo> {
    if d.len() < 7 {
        return None;
    }
    parse_hdr_inner(d, false, usize::MAX)
}

/// `av_crc(AV_CRC_16_ANSI, 0, frame + 2, frame_size - 2) == 0` over one frame.
fn frame_crc_ok(frame: &[u8]) -> bool {
    let Some(tab) = rustmpeg_util::av_crc_get_table(rustmpeg_util::AvCrcId::Crc16Ansi) else {
        return false;
    };
    rustmpeg_util::av_crc(tab, 0, &frame[2..]) == 0
}

/// One packet emitted by the AC-3 parser (`ff_aac_ac3_parse()` +
/// `ff_combine_frame()`), as a byte range of the input.
#[derive(Debug, Clone, Copy)]
struct PacketSpan {
    start: usize,
    end: usize,
}

/// What the parser and the probe decoder learn from one packet.
#[derive(Debug, Clone, Copy, Default)]
struct SpanAnalysis {
    /// First header of the packet (`ff_ac3_find_syncword()` then
    /// `ff_ac3_parse_header()`), when the probe decoder gets that far (the
    /// syncword must be within the first 10 bytes).
    first_hdr: Option<HdrInfo>,
    /// Header committed by the `got_frame` parameter block of
    /// `ff_aac_ac3_parse()`: the block walks every frame in the packet and
    /// only completes when the last one exactly fills it and its CRC is 0.
    commit: Option<HdrInfo>,
    /// The packet is exactly one complete frame, which the probe decoder
    /// decodes successfully (`ac3_decode_frame()` returns a frame).
    decoded: bool,
}

/// The `AVCodecContext` fields `avformat_find_stream_info()` leaves behind,
/// simulated packet by packet.
#[derive(Debug, Default)]
struct StreamState {
    /// `avctx->codec_id`, latched to E-AC-3 by the parser once a committed
    /// frame has `bsid > 10`.
    codec_id: i32,
    sample_rate: i32,
    /// `avctx->ch_layout` as a mask; 0 means `AV_CHANNEL_ORDER_UNSPEC` with
    /// [`Self::channels`] coded channels.
    layout_mask: u16,
    channels: i32,
    bit_rate: i64,
    /// `AACAC3ParseContext.frame_number`.
    frame_number: i64,
    /// `AVCodecParserContext.duration` in samples.
    parser_duration: i64,
}

impl StreamState {
    /// `has_codec_parameters()` for an opened audio decoder: `sample_fmt`
    /// comes from `ac3_decode_init()` and `frame_size` is not required for
    /// AC-3 (`determinable_frame_size()` only covers MPEG audio).
    fn has_codec_parameters(&self) -> bool {
        self.sample_rate > 0 && self.channels > 0
    }
}

/// One packet the demuxer returns, with the timestamps `av_read_frame()`
/// ends up reporting for it.
#[derive(Debug, Clone, Copy)]
struct DemuxPacket {
    pos: i64,
    size: usize,
    duration: i64,
    pts: i64,
}

#[derive(Debug, Default)]
pub struct Ac3Demuxer {
    data: Vec<u8>,
    started: bool,
    /// Packets in output order, timestamps already resolved.
    packets: Vec<DemuxPacket>,
    /// Index of the next packet in [`Self::read_packet`] order.
    packet_index: usize,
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
                let Some(hdr) = parse_hdr_inner(
                    &data[buf2..],
                    chain_swapped,
                    if chain_swapped {
                        // buf3 is filled from the first 8 bytes only before
                        // the header parse; av_ac3_parse_header() reads it as
                        // an 8-byte buffer.
                        64
                    } else {
                        // av_ac3_parse_header(): size = FFMIN(32, end - buf2).
                        (end - buf2).min(32) * 8
                    },
                ) else {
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

    /// Port of `ac3_sync()` (`ac3_parser.c`): the sliding-window header
    /// check. Returns the frame size plus the flags the parser's search loop
    /// uses. `state` is the last 8 bytes, big-endian.
    fn ac3_sync(state: u64) -> Option<(usize, bool, bool)> {
        let mut tmp = state.to_be_bytes();
        if tmp[1] == 0x77 && tmp[2] == 0x0B {
            // byte-swapped AC-3: swap the header words
            tmp.swap(1, 2);
            tmp.swap(3, 4);
            tmp.swap(5, 6);
        }
        let hdr = parse_hdr_inner(&tmp[1..], false, 54)?;
        let new_frame_start = hdr.frame_type != EAC3_FRAME_TYPE_DEPENDENT;
        let need_next_header = new_frame_start || hdr.frame_type != EAC3_FRAME_TYPE_AC3_CONVERT;
        Some((hdr.frame_size, new_frame_start, need_next_header))
    }

    /// Port of `ff_ac3_find_syncword()` (`ac3_parser.c`): find a (possibly
    /// byte-swapped) syncword. The C loop only looks at one parity and relies
    /// on input padding for `buf[i+1]`; an out-of-range byte reads as zero,
    /// which never matches, so it is simply skipped here.
    fn find_syncword(buf: &[u8]) -> Option<usize> {
        let mut i = 1usize;
        while i < buf.len() {
            if buf[i] == 0x77 || buf[i] == 0x0B {
                if (buf[i] ^ buf[i - 1]) == (0x77 ^ 0x0B) {
                    return Some(i - 1);
                }
                if i + 1 < buf.len() && (buf[i] ^ buf[i + 1]) == (0x77 ^ 0x0B) {
                    return Some(i);
                }
            }
            i += 2;
        }
        None
    }

    /// Emit the packets `ff_aac_ac3_parse()` produces when it is fed the
    /// whole input: the parser's sync search (`ac3_sync()` over a sliding
    /// window) decides where one packet ends and the next begins. A packet
    /// runs up to the next header the parser accepts, so dependent E-AC-3
    /// substreams (whose header `ff_ac3_parse_header()` rejects) are folded
    /// into the packet of their independent frame, and trailing bytes after
    /// the last frame end up in the final flushed packet.
    ///
    /// `start` is the first syncword (the demuxer resyncs there, discarding
    /// any leading junk). Feeding one big chunk is equivalent to the
    /// demuxer's 1024-byte reads: the search always continues at the same
    /// absolute offset and the sliding window only depends on position.
    fn parse_spans(&self, start: usize) -> Vec<PacketSpan> {
        let data = &self.data;
        let mut spans = Vec::new();
        let mut pos = start;
        let mut remaining = 0usize; // s->remaining_size
        let mut need_next = false; // s->need_next_header
        let mut state = 0u64;

        while pos < data.len() {
            // The `get_next` loop of ff_aac_ac3_parse().
            let emit = loop {
                if remaining != 0 && !need_next {
                    let n = remaining;
                    remaining = 0;
                    break n;
                }
                let mut found = None;
                let mut i = remaining;
                while pos + i < data.len() {
                    state = (state << 8) | u64::from(data[pos + i]);
                    if let Some(sync) = Self::ac3_sync(state) {
                        found = Some((i, sync));
                        break;
                    }
                    i += 1;
                }
                let Some((i, (frame_size, new_frame_start, need_next_header))) = found else {
                    // No further header: everything left is buffered and
                    // flushed at EOF (pc->index > 0).
                    spans.push(PacketSpan {
                        start: pos,
                        end: data.len(),
                    });
                    return spans;
                };
                state = 0;
                need_next = need_next_header;
                // i is the index of the last header byte; the header starts
                // AC3_HEADER_SIZE-1 bytes earlier.
                let hdr_start = i as isize - (AC3_HEADER_SIZE as isize - 1);
                remaining = frame_size;
                if !new_frame_start || hdr_start <= 0 {
                    // pc->index is 0 here, so `pc->index + i <= 0` is `i <= 0`.
                    remaining = (remaining as isize + hdr_start) as usize;
                    continue;
                }
                break hdr_start as usize;
            };
            spans.push(PacketSpan {
                start: pos,
                end: pos + emit,
            });
            pos += emit;
        }
        spans
    }

    /// Classify one parser packet the way the `got_frame` block of
    /// `ff_aac_ac3_parse()` and the probe decoder (`ac3_decode_frame()`) do.
    /// `is_flush` marks the final packet, which is emitted by the EOF flush
    /// call: its `got_frame` block never runs, so it never commits.
    fn analyze_span(data: &[u8], span: PacketSpan, is_flush: bool) -> SpanAnalysis {
        let buf = &data[span.start..span.end];
        let Some(off) = Self::find_syncword(buf) else {
            return SpanAnalysis::default();
        };
        // ac3_decode_frame() gives up when the syncword is not within the
        // first 10 bytes. It then byte-swaps a 0x770B stream before parsing,
        // which parse_hdr() detects from the syncword.
        let first_hdr = if off <= 10 {
            parse_hdr(&buf[off..])
        } else {
            None
        };

        // The parser's parameter walk: every frame in the packet must parse,
        // and the last one must exactly fill it with a valid CRC.
        let mut commit = None;
        if !is_flush {
            let mut b = off;
            let mut size = buf.len() - off;
            while size > 0 {
                let Some(h) = parse_hdr_be(&buf[b..]) else {
                    break;
                };
                if h.frame_size > size {
                    break;
                }
                if size > h.frame_size {
                    b += h.frame_size;
                    size -= h.frame_size;
                    continue;
                }
                if frame_crc_ok(&buf[b..b + h.frame_size]) {
                    commit = Some(h);
                }
                break;
            }
        }

        // The probe decoder succeeds when the packet is one complete frame
        // with at most 16 trailing bytes (ac3_decode_frame() treats a short
        // tail as padding and still outputs the frame).
        let decoded = first_hdr.is_some_and(|h| {
            off <= 10 && h.frame_size <= buf.len() - off && buf.len() - off - h.frame_size <= 16
        });
        SpanAnalysis {
            first_hdr,
            commit,
            decoded,
        }
    }

    /// Simulate `avformat_find_stream_info()`'s packet loop over the parser
    /// packets and return the final codec-context state plus the duration
    /// (1/90000 time base) assigned to each packet.
    ///
    /// Per packet: the parser's `got_frame` block updates the context first,
    /// then `try_decode_frame()` runs the probe decoder while the parameters
    /// are incomplete (or for the very first packet,
    /// `AV_CODEC_CAP_CHANNEL_CONF`). The parser duration is rescaled with the
    /// sample rate in effect *before* that decode.
    fn find_stream_info_state(analyses: &[SpanAnalysis], is_eac3: bool) -> (StreamState, Vec<i64>) {
        let mut st = StreamState {
            codec_id: if is_eac3 {
                AV_CODEC_ID_EAC3
            } else {
                AV_CODEC_ID_AC3
            },
            ..StreamState::default()
        };
        let mut durations = Vec::with_capacity(analyses.len());
        for (idx, a) in analyses.iter().enumerate() {
            if let Some(c) = a.commit {
                st.frame_number += 1;
                st.sample_rate = c.sample_rate;
                if c.bsid > 10 {
                    st.codec_id = AV_CODEC_ID_EAC3;
                }
                if st.codec_id != AV_CODEC_ID_EAC3 {
                    st.layout_mask = c.channel_layout;
                    st.channels = if c.channel_layout != 0 {
                        i32::try_from(c.channel_layout.count_ones()).unwrap_or_default()
                    } else {
                        c.channels
                    };
                    st.bit_rate += (i64::from(c.bit_rate) - st.bit_rate) / st.frame_number;
                }
                st.parser_duration = i64::from(c.num_blocks) * 256;
            }
            durations.push(if st.sample_rate > 0 {
                st.parser_duration * 90_000 / i64::from(st.sample_rate)
            } else {
                0
            });
            // compute_frame_duration() fallback when the parser has no
            // duration yet: av_get_audio_frame_duration() knows a fixed 1536
            // samples for AC-3 (not for E-AC-3).
            let last = durations.len() - 1;
            if durations[last] == 0 && st.sample_rate > 0 && st.codec_id == AV_CODEC_ID_AC3 {
                durations[last] = 1536 * 90_000 / i64::from(st.sample_rate);
            }
            // try_decode_frame() runs the probe decoder while the codec
            // parameters are incomplete, and for the first packet
            // (AV_CODEC_CAP_CHANNEL_CONF).
            let probe_hdr = if idx == 0 || !st.has_codec_parameters() {
                a.first_hdr
            } else {
                None
            };
            if let Some(h) = probe_hdr {
                st.layout_mask = h.channel_layout;
                st.channels = if h.channel_layout != 0 {
                    i32::try_from(h.channel_layout.count_ones()).unwrap_or_default()
                } else {
                    h.channels
                };
                if a.decoded {
                    st.sample_rate = h.sample_rate;
                    st.bit_rate = i64::from(h.bit_rate);
                }
            }
        }
        (st, durations)
    }

    /// `compute_pkt_fields()` for parsed audio: the first packet with a
    /// duration back-fills the earlier duration-less packets
    /// (`update_initial_durations()`, they were still queued while
    /// `avformat_find_stream_info()` buffered the stream), then timestamps
    /// are interpolated from the running duration. The relative timestamp
    /// base cancels out at output (`av_read_frame()`), so values start at 0.
    /// Returns the final packet durations and pts.
    fn assign_timestamps(durations: &[i64]) -> (Vec<i64>, Vec<i64>) {
        let mut durations = durations.to_vec();
        let mut pts = vec![rustmpeg_util::AV_NOPTS_VALUE; durations.len()];
        let mut cur_dts = 0i64; // RELATIVE_TS_BASE, relative form
        let mut queue: Vec<usize> = Vec::new();
        for k in 0..durations.len() {
            if durations[k] > 0 && !queue.is_empty() && cur_dts == 0 {
                let d = durations[k];
                let mut c = 0i64;
                let mut filled = 0;
                for &q in &queue {
                    if durations[q] == 0 && pts[q] == rustmpeg_util::AV_NOPTS_VALUE {
                        durations[q] = d;
                        pts[q] = c;
                        c += d;
                        filled += 1;
                    } else {
                        break;
                    }
                }
                if filled == queue.len() {
                    cur_dts = c;
                }
            }
            if durations[k] > 0 {
                pts[k] = cur_dts;
                cur_dts += durations[k];
            }
            queue.push(k);
        }
        (durations, pts)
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

        // Parser packets: dependent E-AC-3 substreams stay inside their
        // independent frame's packet, and trailing bytes after the last frame
        // end up in the final flushed packet.
        let spans = self.parse_spans(start);
        let last = spans.len().saturating_sub(1);
        let analyses: Vec<SpanAnalysis> = spans
            .iter()
            .enumerate()
            .map(|(i, &s)| Self::analyze_span(&self.data, s, i == last))
            .collect();

        // The stream codec id is the raw demuxer's: `ac3` unless the probe
        // latched E-AC-3 (then `eac3` wins). Upstream's probe only sees a
        // bounded prefix, but the whole input is loaded here, so the latch is
        // taken over the parsed headers (the same decision for well-formed
        // streams); this crate exposes both demuxers through one type.
        let is_eac3 = analyses
            .iter()
            .any(|a| a.first_hdr.is_some_and(|h| h.bsid > 10));
        let codec_id = if is_eac3 {
            AV_CODEC_ID_EAC3
        } else {
            AV_CODEC_ID_AC3
        };

        let (state, durations) = Self::find_stream_info_state(&analyses, is_eac3);
        let (durations, pts) = Self::assign_timestamps(&durations);

        // avformat_find_stream_info(): the raw demuxer reports no duration,
        // so the bit rate drives estimate_timings_from_bit_rate().
        let bit_rate = state.bit_rate;
        let filesize = self.data.len() as i64;
        // st->duration = av_rescale(filesize, 8 * tb.den, bit_rate * tb.num)
        let duration_ts = if bit_rate > 0 {
            av_rescale(filesize, 8 * 90_000, bit_rate)
        } else {
            rustmpeg_util::AV_NOPTS_VALUE
        };

        let st = ctx.new_stream();
        st.codecpar.codec_id = codec_id;
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.sample_rate = state.sample_rate;
        if state.layout_mask != 0 {
            // av_channel_layout_from_mask(): nb_channels is the popcount.
            st.codecpar.ch_layout.nb_channels =
                i32::try_from(state.layout_mask.count_ones()).unwrap_or_default();
            st.codecpar.ch_layout.mask = u64::from(state.layout_mask);
        } else {
            // AV_CHANNEL_ORDER_UNSPEC keeps the coded channel count.
            st.codecpar.ch_layout.nb_channels = state.channels;
            st.codecpar.ch_layout.mask = 0;
        }
        st.codecpar.format = rustmpeg_util::AV_SAMPLE_FMT_FLTP;
        st.codecpar.bit_rate = bit_rate;
        st.duration = duration_ts;
        st.time_base = rustmpeg_util::AVRational::new(1, 90000); // avformat_new_stream() input default
        st.start_time = 0;

        ctx.start_time = 0;
        // ic->bit_rate starts as the sum of the stream bit rates.
        ctx.bit_rate = bit_rate;
        // update_stream_timings(): duration is only taken over when positive
        // (`if (duration != INT64_MIN && duration > 0 && ic->duration ==
        // AV_NOPTS_VALUE)`), then the format bit rate is derived from it as a
        // double truncated to int64.
        if duration_ts > 0 {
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

        self.packets = spans
            .iter()
            .zip(durations)
            .zip(pts)
            .map(|((s, duration), pts)| DemuxPacket {
                pos: s.start as i64,
                size: s.end - s.start,
                duration,
                pts,
            })
            .collect();
        self.packet_index = 0;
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
        let Some(p) = self.packets.get(self.packet_index) else {
            return Err(AVERROR_EOF);
        };
        self.packet_index += 1;
        let mut pkt = AVPacket::new(&self.data[p.pos as usize..p.pos as usize + p.size]);
        pkt.stream_index = 0;
        pkt.pts = p.pts;
        pkt.dts = p.pts;
        pkt.duration = p.duration;
        pkt.pos = p.pos;
        pkt.flags = pkt_flag::KEY;
        if let Some(st) = ctx.streams.first_mut() {
            pkt.time_base = st.time_base;
        }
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

    /// `ac3_close_context()` (`rtpdec_ac3.c`): release the fragment buffer.
    /// Called when the RTP stream is closed; a later continuation packet then
    /// takes the "without a start fragment" path.
    pub fn close(&mut self) {
        self.fragment = None;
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

    /// `eac3_parse_header()` volume control params then the dependent
    /// channel map: the combined layout must not exceed `EAC3_MAX_CHANNELS`.
    #[test]
    fn eac3_dependent_channel_map_is_validated() {
        // 16 channels exactly: map bits for FL, FC, FR, SL (4 channels) and
        // the 2-channel entries 5, 6, 9, 10, 11, 13 (12 channels).
        let sixteen = 0xF674u32;
        let mut b = eac3_hdr(1, 0, 383, 0, 3, 7, 1);
        put_bits(&mut b, 45, 5, 0); // dialog normalization
        put_bits(&mut b, 50, 1, 0); // no compression
        put_bits(&mut b, 51, 1, 1); // channel map present
        put_bits(&mut b, 52, 16, sixteen);
        assert!(parse_hdr(&b).is_some());

        // One more channel: map bit 11 selects entry 4 (AV_CH_SIDE_RIGHT,
        // one channel) -> 17 channels.
        let mut b17 = b.clone();
        put_bits(&mut b17, 52, 16, sixteen | (1 << 11));
        assert!(parse_hdr(&b17).is_none());

        // The channel map sits after the volume params: with the compression
        // word present it moves 8 bits later and the same map is read
        // correctly there.
        let mut b = eac3_hdr(1, 0, 383, 0, 3, 7, 1);
        put_bits(&mut b, 45, 5, 0);
        put_bits(&mut b, 50, 1, 1); // compression exists
        put_bits(&mut b, 51, 8, 0); // heavy dynamic range
        put_bits(&mut b, 59, 1, 1); // channel map present
        put_bits(&mut b, 60, 16, sixteen | (1 << 11));
        assert!(parse_hdr(&b).is_none());

        // ac3_sync() only sees 54 bits: the channel map present bit is past
        // the limit and reads as zero, so nothing is rejected there.
        assert!(parse_hdr_inner(&b17, false, 52).is_some());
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
    fn back_fill_gives_early_packets_the_first_duration() {
        // [superframe (no duration), plain (2880), plain (2880)]: the first
        // duration back-fills the queued superframe, exactly like
        // update_initial_durations().
        let (durations, pts) = Ac3Demuxer::assign_timestamps(&[0, 2880, 2880]);
        assert_eq!(durations, [2880, 2880, 2880]);
        assert_eq!(pts, [0, 2880, 5760]);
        // Nothing ever has a duration: no timestamp is invented.
        let (durations, pts) = Ac3Demuxer::assign_timestamps(&[0, 0]);
        assert_eq!(durations, [0, 0]);
        assert_eq!(pts, [rustmpeg_util::AV_NOPTS_VALUE; 2]);
    }

    #[test]
    fn rtp_close_drops_fragment() {
        let mut c = Ac3RtpPayloadContext::new();
        let mut ts = 5;
        // Start a 2-fragment frame set.
        assert_eq!(
            c.handle_packet(&mut ts, &[0x01, 0x02, 1], 0).unwrap_err(),
            AVERROR_EAGAIN
        );
        // ac3_close_context(): a continuation afterwards is "without a
        // start fragment".
        c.close();
        assert_eq!(
            c.handle_packet(&mut ts, &[0x03, 0x02, 2], RTP_FLAG_MARKER)
                .unwrap_err(),
            AVERROR_EAGAIN
        );
        // The context is reusable.
        assert_eq!(
            c.handle_packet(&mut ts, &[0x01, 0x02, 3], 0).unwrap_err(),
            AVERROR_EAGAIN
        );
        let out = c
            .handle_packet(&mut ts, &[0x03, 0x02, 4], RTP_FLAG_MARKER)
            .unwrap();
        assert_eq!(out.as_deref(), Some(&[3u8, 4][..]));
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
