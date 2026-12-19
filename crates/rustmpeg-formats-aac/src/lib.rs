//! AAC ADTS/LOAS demuxers & muxers - clean-room port of `libavformat/aacdec.c`,
//! `libavformat/adtsenc.c`, `libavformat/loasdec.c` and
//! `libavformat/latmenc.c` (upstream `release/9.1`).
//!
//! The demuxer ports `adts_aac_probe`, `adts_aac_resync`,
//! `adts_aac_read_header`, `adts_aac_read_packet` plus the ADTS header parser
//! (`ff_adts_header_parse` from `libavcodec/adts_header.c`) and the parts of
//! the AAC parser/decoder pipeline that are observable on the packet stream
//! (`libavcodec/aac_parser.c` + `aac_ac3_parser.c`, `libavcodec/parser.c` and
//! `libavformat/demux.c`):
//!
//! - `read_header` sets `codec_id = AAC`, `codec_type = audio` and
//!   `time_base = 1/28224000` (the LCM of every ADTS sample rate,
//!   `avpriv_set_pts_info(st, 64, 1, 28224000)`), then resyncs on the first
//!   `0xFFF` syncword. Upstream leaves codecpar to `avformat_find_stream_info`;
//!   this port fills the fields the parser/decoder would fill (profile,
//!   sample rate, channel layout, sample format, average bit rate) in
//!   `read_header` because the port has no separate stream-info stage.
//! - Packets are complete ADTS frames *including* the 7/9-byte header (the
//!   AAC parser hands the whole frame through; verified against ffprobe).
//!   `pts`/`dts`/`duration` mirror the parser/`compute_pkt_fields` result
//!   (1024 samples per frame rescaled to the stream time base) and `pos` the
//!   parser's `frame_offset` accounting for `AVSTREAM_PARSE_FULL_RAW`.
//! - ID3v2 tags between frames are skipped (`handle_id3`); ID3v1/APE tag
//!   metadata is not read (no format-level metadata dictionary in this port).
//!
//! The muxer ports `adts_init`/`adts_decode_extradata`,
//! `adts_write_frame_header` and `adts_write_packet`: the 7-byte ADTS header
//! is built from the AudioSpecificConfig in `codecpar.extradata` (object
//! type, sampling index, channel configuration), buffer fullness is always
//! `0x7FF`, `number_of_raw_data_blocks_in_frame` is always 0 and
//! `protection_absent` is always 1 (adtsenc never writes a CRC header).
//! Without extradata the muxer is a passthrough (upstream `write_adts == 0`),
//! which is what makes an ADTS-to-ADTS stream copy byte-identical.
//!
//! The LOAS/LATM pair ports `loas_probe` / `loas_read_header` from
//! `libavformat/loasdec.c` and `latm_decode_extradata` / `copy_bits` /
//! `latm_write_frame_header` / `latm_write_packet` / `latm_check_bitstream`
//! from `libavformat/latmenc.c`. `loasdec`'s `read_packet` is
//! `ff_raw_read_partial_packet` (1024-byte `raw_packet_size` reads) followed by
//! the LATM parser in the generic demux loop, so [`LoasDemuxer`] keeps the
//! partial reads and folds the `libavcodec/latm_parser.c` framing (and the
//! `compute_pkt_fields` timing) into `read_packet`, exactly like [`AacDemuxer`]
//! folds the ADTS parser. [`LatmMuxer`] writes the LOAS headers and
//! `StreamMuxConfig` every `smc-interval` frames (default 20).

#![forbid(unsafe_code)]

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::{AvioRead, AvioWrite};
use rustmpeg_format_core::context::{AV_TIME_BASE_Q, AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_util::{
    AV_NOPTS_VALUE, AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational, AvRounding, av_rescale,
    av_rescale_q, av_rescale_rnd,
};

/// `AVPROBE_SCORE_EXTENSION` (libavformat/avformat.h).
pub const AVPROBE_SCORE_EXTENSION: i32 = 50;

/// `ADTS_HEADER_SIZE` (aacdec.c / adtsenc.c) and `AV_AAC_ADTS_HEADER_SIZE`
/// (libavcodec/adts_parser.h): the fixed ADTS header without CRC.
pub const ADTS_HEADER_SIZE: usize = 7;

/// `ID3v2_HEADER_SIZE` (libavformat/id3v2.h).
pub const ID3V2_HEADER_SIZE: usize = 10;

/// `MAX_PCE_SIZE` (libavcodec/mpeg4audio.h): maximum PCE size incl. ID_PCE.
pub const MAX_PCE_SIZE: usize = 320;

/// `ADTS_MAX_FRAME_BYTES` (adtsenc.c).
pub const ADTS_MAX_FRAME_BYTES: usize = (1 << 14) - 1;

/// `avpriv_set_pts_info(st, 64, 1, 28224000)`: LCM of all ADTS sample rates.
pub const ADTS_TIME_BASE: AVRational = AVRational {
    num: 1,
    den: 28_224_000,
};

/// `ff_mpeg4audio_sample_rates` (libavcodec/mpeg4audio_sample_rates.c).
pub const MPEG4AUDIO_SAMPLE_RATES: [i32; 16] = [
    96000, 88200, 64000, 48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000, 7350, 0, 0,
    0,
];

/// `ff_mpeg4audio_channels` (libavcodec/mpeg4audio.c): channel count per
/// `channelConfiguration` index.
pub const MPEG4AUDIO_CHANNELS: [i32; 15] = [0, 1, 2, 3, 4, 5, 6, 8, 0, 0, 0, 7, 8, 24, 8];

/// `AAC_PARSE_ERROR_*` (libavcodec/adts_header.h), exact upstream values.
pub const AAC_PARSE_ERROR_SYNC: i32 = -0x0103_0c0a;
pub const AAC_PARSE_ERROR_SAMPLE_RATE: i32 = -0x0303_0c0a;
pub const AAC_PARSE_ERROR_FRAME_SIZE: i32 = -0x0403_0c0a;

/// `AV_PKT_DATA_NEW_EXTRADATA` (libavcodec/packet.h enum value).
pub const AV_PKT_DATA_NEW_EXTRADATA: i32 = 1;

// ---------------------------------------------------------------------------
// Bit reader / writer (libavcodec/get_bits.h / put_bits.h, MSB-first subset)
// ---------------------------------------------------------------------------

/// MSB-first bit reader with the C reader's short-buffer behavior: reads
/// past the end return zero bits instead of failing (upstream relies on the
/// `AV_INPUT_BUFFER_PADDING_SIZE` zero padding).
#[derive(Debug, Clone)]
pub struct BitReader<'a> {
    data: &'a [u8],
    bit_pos: usize,
}

impl<'a> BitReader<'a> {
    #[must_use]
    pub fn new(data: &'a [u8]) -> Self {
        Self { data, bit_pos: 0 }
    }

    /// `get_bits_count` (in bits).
    #[must_use]
    pub fn bit_pos(&self) -> usize {
        self.bit_pos
    }

    /// `get_bits_left`.
    #[must_use]
    pub fn bits_left(&self) -> i64 {
        (self.data.len() * 8) as i64 - self.bit_pos as i64
    }

    /// `get_bits(gb, n)` for `n <= 32`.
    pub fn get(&mut self, n: u32) -> u32 {
        let mut v = 0u32;
        for _ in 0..n {
            let byte = self.bit_pos >> 3;
            let bit = 7 - (self.bit_pos & 7);
            let b = self.data.get(byte).copied().unwrap_or(0);
            v = (v << 1) | u32::from((b >> bit) & 1);
            self.bit_pos += 1;
        }
        v
    }

    /// `get_bits1`.
    pub fn get_bits1(&mut self) -> u32 {
        self.get(1)
    }

    /// `get_bits_long`: identical bit order, works for `n == 32`.
    pub fn get_long(&mut self, n: u32) -> u32 {
        if n <= 25 {
            self.get(n)
        } else {
            let high = self.get(n - 16);
            (high << 16) | self.get(16)
        }
    }

    /// `show_bits(gb, n)`: peek without consuming.
    #[must_use]
    pub fn show(&self, n: u32) -> u32 {
        let mut c = self.clone();
        c.get(n)
    }

    /// `skip_bits(gb, n)`.
    pub fn skip(&mut self, n: u32) {
        self.bit_pos = self.bit_pos.saturating_add(n as usize);
    }

    /// `skip_bits_long`.
    pub fn skip_long(&mut self, n: i64) {
        if n <= 0 {
            return;
        }
        if n <= 32 {
            self.skip(n as u32);
        } else {
            self.skip(32);
            self.skip_long(n - 32);
        }
    }

    /// `align_get_bits`.
    pub fn align(&mut self) {
        let pad = (8 - (self.bit_pos & 7)) & 7;
        self.skip(pad as u32);
    }
}

/// MSB-first bit writer (`init_put_bits` / `put_bits` / `flush_put_bits`),
/// zero-padding on flush.
#[derive(Debug, Default, Clone)]
pub struct BitWriter {
    data: Vec<u8>,
    bit_pos: usize,
}

impl BitWriter {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `put_bits(pb, n, value)` for `n <= 32`.
    pub fn put(&mut self, n: u32, value: u32) {
        for i in (0..n).rev() {
            let bit = ((value >> i) & 1) as u8;
            if self.bit_pos & 7 == 0 {
                self.data.push(0);
            }
            let idx = self.bit_pos >> 3;
            self.data[idx] |= bit << (7 - (self.bit_pos & 7));
            self.bit_pos += 1;
        }
    }

    /// `put_bits_count`.
    #[must_use]
    pub fn count(&self) -> usize {
        self.bit_pos
    }

    /// `align_put_bits`.
    pub fn align(&mut self) {
        let pad = (8 - (self.bit_pos & 7)) & 7;
        self.put(pad as u32, 0);
    }

    /// `flush_put_bits`: pad the last byte with zero bits.
    pub fn flush(&mut self) {
        self.align();
    }

    /// Finished bytes (valid after [`BitWriter::flush`]).
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        &self.data
    }

    /// Consume into finished bytes.
    #[must_use]
    pub fn into_bytes(self) -> Vec<u8> {
        self.data
    }
}

// ---------------------------------------------------------------------------
// ADTS header (libavcodec/adts_header.c)
// ---------------------------------------------------------------------------

/// `AACADTSHeaderInfo` (libavcodec/adts_header.h).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct AacAdtsHeaderInfo {
    pub sample_rate: u32,
    pub samples: u32,
    pub bit_rate: u32,
    pub crc_absent: u8,
    /// `aot + 1` (1 = Main, 2 = LC, 3 = SSR, 4 = LTP).
    pub object_type: u8,
    pub sampling_index: u8,
    pub chan_config: u8,
    pub num_aac_frames: u8,
    pub frame_length: u32,
}

/// Raw fields of the fixed ADTS header plus the variable header (the first
/// 7 bytes / 56 bits of a frame; upstream's comment says "54 bits").
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct AdtsFields {
    /// MPEG version bit (`ID`): 0 = MPEG-4, 1 = MPEG-2.
    pub id: u8,
    pub layer: u8,
    /// 1 = no CRC, 7-byte header; 0 = 16-bit CRC follows, 9-byte header.
    pub protection_absent: u8,
    /// `profile_objecttype` (2 bits): 0 Main, 1 LC, 2 SSR, 3 LTP.
    pub profile: u8,
    pub sample_rate_index: u8,
    pub channel_config: u8,
    pub frame_length: u32,
    pub buffer_fullness: u32,
    /// `number_of_raw_data_blocks_in_frame`.
    pub raw_data_blocks: u8,
}

impl AdtsFields {
    #[must_use]
    pub fn sample_rate(&self) -> i32 {
        MPEG4AUDIO_SAMPLE_RATES[self.sample_rate_index as usize & 0xF]
    }

    /// Channel count from `channelConfiguration` (`ff_mpeg4audio_channels`);
    /// 0 for index 0 (PCE in the raw data) or an invalid index.
    #[must_use]
    pub fn channels(&self) -> i32 {
        if (self.channel_config as usize) < MPEG4AUDIO_CHANNELS.len() {
            MPEG4AUDIO_CHANNELS[self.channel_config as usize]
        } else {
            0
        }
    }

    /// Total raw samples per frame: `(rdb + 1) * 1024`.
    #[must_use]
    pub fn samples(&self) -> u32 {
        (u32::from(self.raw_data_blocks) + 1) * 1024
    }
}

/// Parse the fixed+variable ADTS header (first 7 bytes of a frame).
/// Mirrors `ff_adts_header_parse`: only 7 bytes are needed; a CRC (when
/// `protection_absent == 0`) is part of `frame_length` but not read here.
pub fn adts_header_fields(buf: &[u8]) -> Result<AdtsFields, i32> {
    let mut br = BitReader::new(buf);
    if br.get(12) != 0xfff {
        return Err(AAC_PARSE_ERROR_SYNC);
    }
    let id = br.get(1) as u8;
    let layer = br.get(2) as u8;
    let protection_absent = br.get(1) as u8;
    let profile = br.get(2) as u8;
    let sample_rate_index = br.get(4) as u8;
    if MPEG4AUDIO_SAMPLE_RATES[sample_rate_index as usize & 0xF] == 0 {
        return Err(AAC_PARSE_ERROR_SAMPLE_RATE);
    }
    br.skip(1); // private_bit
    let channel_config = br.get(3) as u8;
    br.skip(1); // original/copy
    br.skip(1); // home
    br.skip(1); // copyright_identification_bit
    br.skip(1); // copyright_identification_start
    let frame_length = br.get(13);
    if frame_length < ADTS_HEADER_SIZE as u32 {
        return Err(AAC_PARSE_ERROR_FRAME_SIZE);
    }
    let buffer_fullness = br.get(11);
    let raw_data_blocks = br.get(2) as u8;
    Ok(AdtsFields {
        id,
        layer,
        protection_absent,
        profile,
        sample_rate_index,
        channel_config,
        frame_length,
        buffer_fullness,
        raw_data_blocks,
    })
}

/// `ff_adts_header_parse` (libavcodec/adts_header.c), returning the
/// `AACADTSHeaderInfo` the parser/decoder derive from a frame header.
pub fn adts_header_parse(buf: &[u8]) -> Result<AacAdtsHeaderInfo, i32> {
    let f = adts_header_fields(buf)?;
    let sample_rate = f.sample_rate() as u32;
    let samples = f.samples();
    // C: uint32_t fields, unsigned arithmetic; keep the same wrap-around
    // instead of panicking on pathological headers.
    let bit_rate = (f.frame_length).wrapping_mul(8).wrapping_mul(sample_rate) / samples;
    Ok(AacAdtsHeaderInfo {
        sample_rate,
        samples,
        bit_rate,
        crc_absent: f.protection_absent,
        object_type: f.profile + 1,
        sampling_index: f.sample_rate_index,
        chan_config: f.channel_config,
        num_aac_frames: f.raw_data_blocks + 1,
        frame_length: f.frame_length,
    })
}

/// `avpriv_adts_header_parse`: rejects buffers shorter than 7 bytes.
pub fn adts_header_parse_buf(buf: &[u8]) -> Result<AacAdtsHeaderInfo, i32> {
    if buf.len() < ADTS_HEADER_SIZE {
        return Err(AVERROR_INVALIDDATA);
    }
    adts_header_parse(buf)
}

// ---------------------------------------------------------------------------
// MPEG-4 AudioSpecificConfig (libavcodec/mpeg4audio.c)
// ---------------------------------------------------------------------------

// AudioObjectType values (libavcodec/mpeg4audio.h).
const AOT_NULL: i32 = 0;
const AOT_AAC_MAIN: i32 = 1;
const AOT_AAC_LC: i32 = 2;
const AOT_AAC_SSR: i32 = 3;
const AOT_AAC_LTP: i32 = 4;
const AOT_SBR: i32 = 5;
const AOT_ER_AAC_LC: i32 = 17;
const AOT_ER_BSAC: i32 = 22;
const AOT_ER_AAC_LD: i32 = 23;
const AOT_PS: i32 = 29;
const AOT_ALS: i32 = 36;
const AOT_ER_AAC_ELD: i32 = 39;
const AOT_USAC: i32 = 42;
const AOT_ESCAPE: i32 = 31;

/// `MPEG4AudioConfig` (libavcodec/mpeg4audio.h).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Mpeg4AudioConfig {
    pub object_type: i32,
    pub sampling_index: i32,
    pub sample_rate: i32,
    pub chan_config: i32,
    pub sbr: i32,
    pub ext_object_type: i32,
    pub ext_sampling_index: i32,
    pub ext_sample_rate: i32,
    pub ext_chan_config: i32,
    pub channels: i32,
    pub ps: i32,
    pub frame_length_short: i32,
    pub frame_length: i32,
}

fn get_object_type(gb: &mut BitReader<'_>) -> i32 {
    let object_type = gb.get(5) as i32;
    if object_type == AOT_ESCAPE {
        return 32 + gb.get(6) as i32;
    }
    object_type
}

fn get_sample_rate(gb: &mut BitReader<'_>, index: &mut i32) -> i32 {
    *index = gb.get(4) as i32;
    if *index == 0x0f {
        gb.get(24) as i32
    } else {
        MPEG4AUDIO_SAMPLE_RATES[*index as usize]
    }
}

/// `parse_config_ALS` (libavcodec/mpeg4audio.c).
fn parse_config_als(gb: &mut BitReader<'_>, c: &mut Mpeg4AudioConfig) -> Result<(), i32> {
    if gb.bits_left() < 112 {
        return Err(AVERROR_INVALIDDATA);
    }
    if gb.get_long(32) != 0x414C_5300 {
        // MKBETAG('A','L','S','\0')
        return Err(AVERROR_INVALIDDATA);
    }
    c.sample_rate = gb.get_long(32) as i32;
    if c.sample_rate <= 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    gb.skip(32); // number of samples
    c.chan_config = 0;
    c.channels = gb.get(16) as i32 + 1;
    Ok(())
}

/// `ff_mpeg4audio_get_config_gb`: parse an AudioSpecificConfig. Returns the
/// config and the bit offset (`specific_config_bitindex - start`) the ADTS
/// muxer needs to locate `GASpecificConfig` flags / PCE data.
pub fn mpeg4audio_get_config(
    buf: &[u8],
    sync_extension: bool,
) -> Result<(Mpeg4AudioConfig, i32), i32> {
    if buf.is_empty() {
        return Err(AVERROR_INVALIDDATA);
    }
    let mut gb = BitReader::new(buf);
    let mut c = Mpeg4AudioConfig::default();
    let start_bit_index = gb.bit_pos() as i32;

    c.object_type = get_object_type(&mut gb);
    c.sample_rate = get_sample_rate(&mut gb, &mut c.sampling_index);
    c.chan_config = gb.get(4) as i32;
    if c.chan_config < MPEG4AUDIO_CHANNELS.len() as i32 {
        c.channels = MPEG4AUDIO_CHANNELS[c.chan_config as usize];
    } else {
        return Err(AVERROR_INVALIDDATA);
    }
    c.sbr = -1;
    c.ps = -1;
    if c.object_type == AOT_SBR
        || (c.object_type == AOT_PS && !((gb.show(3) & 0x03) != 0 && !((gb.show(9) & 0x3F) != 0)))
    {
        if c.object_type == AOT_PS {
            c.ps = 1;
        }
        c.ext_object_type = AOT_SBR;
        c.sbr = 1;
        c.ext_sample_rate = get_sample_rate(&mut gb, &mut c.ext_sampling_index);
        c.object_type = get_object_type(&mut gb);
        if c.object_type == AOT_ER_BSAC {
            c.ext_chan_config = gb.get(4) as i32;
        }
    } else {
        c.ext_object_type = AOT_NULL;
        c.ext_sample_rate = 0;
    }
    let mut specific_config_bitindex = gb.bit_pos() as i32;

    if c.object_type == AOT_ALS {
        gb.skip(5);
        if gb.show(24) != 0x0041_4C53 {
            // MKBETAG('\0','A','L','S')
            gb.skip(24);
        }
        specific_config_bitindex = gb.bit_pos() as i32;
        parse_config_als(&mut gb, &mut c)?;
    }
    match c.object_type {
        AOT_AAC_MAIN | AOT_AAC_LC | AOT_AAC_SSR | AOT_AAC_LTP | AOT_ER_AAC_LC => {
            c.frame_length_short = gb.get_bits1() as i32;
            c.frame_length = if c.frame_length_short != 0 { 960 } else { 1024 };
        }
        AOT_ER_AAC_LD | AOT_ER_AAC_ELD => {
            c.frame_length_short = gb.get_bits1() as i32;
            c.frame_length = if c.frame_length_short != 0 { 480 } else { 512 };
        }
        AOT_USAC => {
            if gb.get(5) == 0x1f {
                gb.skip(24); // usacSamplingFrequency
            }
            let core_sbr_frame_len_idx = gb.get(3);
            c.frame_length_short =
                i32::from(core_sbr_frame_len_idx == 0 || core_sbr_frame_len_idx == 2);
            let sbr_ratio = match core_sbr_frame_len_idx {
                2 => 2,
                3 => 3,
                4 => 1,
                _ => 0,
            };
            let (ratio_mult, ratio_dec) = match sbr_ratio {
                2 => (8, 3),
                3 => (2, 1),
                4 => (4, 1),
                _ => (1, 1),
            };
            let frame_length = if c.frame_length_short != 0 { 768 } else { 1024 };
            c.frame_length = (frame_length * ratio_mult) / ratio_dec;
        }
        _ => {}
    }

    if c.ext_object_type != AOT_SBR && sync_extension {
        while gb.bits_left() > 15 {
            if gb.show(11) == 0x2b7 {
                gb.get(11);
                c.ext_object_type = get_object_type(&mut gb);
                if c.ext_object_type == AOT_SBR {
                    c.sbr = gb.get_bits1() as i32;
                    if c.sbr == 1 {
                        c.ext_sample_rate = get_sample_rate(&mut gb, &mut c.ext_sampling_index);
                        if c.ext_sample_rate == c.sample_rate {
                            c.sbr = -1;
                        }
                    }
                }
                if gb.bits_left() > 11 && gb.get(11) == 0x548 {
                    c.ps = gb.get_bits1() as i32;
                }
                break;
            } else {
                gb.get_bits1();
            }
        }
    }

    // PS requires SBR.
    if c.sbr == 0 {
        c.ps = 0;
    }
    // Limit implicit PS to the HE-AACv2 Profile.
    if (c.ps == -1 && c.object_type != AOT_AAC_LC) || (c.channels & !0x01) != 0 {
        c.ps = 0;
    }

    Ok((c, specific_config_bitindex - start_bit_index))
}

/// `ff_copy_pce_data` (libavcodec/mpeg4audio_copy_pce.h, static inline in
/// 9.1): copy a program_config_element from `gb` to `pb`, returning the
/// number of copied bits (excluding the 3-bit ID_PCE already written).
pub fn copy_pce_data(pb: &mut BitWriter, gb: &mut BitReader<'_>) -> u32 {
    fn copy_bits(pb: &mut BitWriter, gb: &mut BitReader<'_>, bits: u32) -> u32 {
        let el = gb.get(bits);
        pb.put(bits, el);
        el
    }
    let offset = pb.count();
    copy_bits(pb, gb, 10); // Tag, Object Type, Frequency
    let mut five_bit_ch = copy_bits(pb, gb, 4); // Front
    five_bit_ch += copy_bits(pb, gb, 4); // Side
    five_bit_ch += copy_bits(pb, gb, 4); // Back
    let mut four_bit_ch = copy_bits(pb, gb, 2); // LFE
    four_bit_ch += copy_bits(pb, gb, 3); // Data
    five_bit_ch += copy_bits(pb, gb, 4); // Coupling
    if copy_bits(pb, gb, 1) != 0 {
        // Mono Mixdown
        copy_bits(pb, gb, 4);
    }
    if copy_bits(pb, gb, 1) != 0 {
        // Stereo Mixdown
        copy_bits(pb, gb, 4);
    }
    if copy_bits(pb, gb, 1) != 0 {
        // Matrix Mixdown
        copy_bits(pb, gb, 3);
    }
    let mut bits = five_bit_ch * 5 + four_bit_ch * 4;
    while bits > 16 {
        copy_bits(pb, gb, 16);
        bits -= 16;
    }
    if bits > 0 {
        copy_bits(pb, gb, bits);
    }
    pb.align();
    gb.align();
    let mut comment_size = copy_bits(pb, gb, 8);
    while comment_size > 0 {
        copy_bits(pb, gb, 8);
        comment_size -= 1;
    }
    (pb.count() - offset) as u32
}

/// `av_channel_layout_default` (libavutil/channel_layout.c) restricted to the
/// mask view: first entry of `channel_layout_map` with a matching channel
/// count, else an unspecified layout (mask 0).
#[must_use]
pub fn channel_layout_default(nb_channels: i32) -> rustmpeg_codec_core::codec_par::ChannelLayout {
    use rustmpeg_codec_core::codec_par::ChannelLayout;
    // AV_CH_LAYOUT_* masks for the first matching entry (name order):
    // 1 mono 0x4, 2 stereo 0x3, 3 "2.1" 0xB, 4 "4.0" 0x107,
    // 5 "5.0" 0x37, 6 "5.1" 0x3F, 7 "6.1" 0x70F, 8 "7.1" 0x63F.
    let mask = match nb_channels {
        1 => 0x4,
        2 => 0x3,
        3 => 0xB,
        4 => 0x107,
        5 => 0x37,
        6 => 0x3F,
        7 => 0x70F,
        8 => 0x63F,
        _ => 0,
    };
    if mask != 0 {
        ChannelLayout::from_mask(mask)
    } else {
        ChannelLayout {
            mask: 0,
            nb_channels,
        }
    }
}

// ---------------------------------------------------------------------------
// Probe (aacdec.c adts_aac_probe)
// ---------------------------------------------------------------------------

fn rb16(d: &[u8], off: usize) -> u32 {
    u32::from(u16::from_be_bytes([d[off], d[off + 1]]))
}

fn rb32(d: &[u8], off: usize) -> u32 {
    u32::from_be_bytes([d[off], d[off + 1], d[off + 2], d[off + 3]])
}

/// `adts_aac_probe`: walk every possible start offset, count chained ADTS
/// frames (syncword `0xFFF`, layer 00, frame length >= 7) and apply the
/// upstream score tiers.
///
/// The demuxer declares `FF_INFMT_FLAG_ID3V2_AUTO`, so the framework strips
/// a leading ID3v2 tag before probing (`libavformat/demux.c`); mirror that.
#[must_use]
pub fn adts_aac_probe(data: &[u8]) -> i32 {
    let data = if id3v2_match(data) {
        let len = (id3v2_tag_len(data).max(0) as usize).min(data.len());
        &data[len..]
    } else {
        data
    };
    let mut max_frames = 0i32;
    let mut first_frames = 0i32;
    let Some(end) = data.len().checked_sub(7) else {
        return 0;
    };
    let mut buf = 0usize;
    while buf < end {
        let mut buf2 = buf;
        let mut frames = 0i32;
        while buf2 < end {
            let header = rb16(data, buf2);
            if (header & 0xFFF6) != 0xFFF0 {
                if buf != 0 {
                    // A non-ADTS header away from the probe start: the count
                    // so far is probably a false positive, discard it.
                    frames = 0;
                }
                break;
            }
            let mut fsize = ((rb32(data, buf2 + 3) >> 13) & 0x1FFF) as usize;
            if fsize < ADTS_HEADER_SIZE {
                break;
            }
            fsize = fsize.min(end - buf2);
            buf2 += fsize;
            frames += 1;
        }
        max_frames = max_frames.max(frames);
        if buf == 0 {
            first_frames = frames;
        }
        buf = buf2 + 1;
    }

    if first_frames >= 3 {
        AVPROBE_SCORE_EXTENSION + 1
    } else if max_frames > 100 {
        AVPROBE_SCORE_EXTENSION
    } else if max_frames >= 3 {
        AVPROBE_SCORE_EXTENSION / 2
    } else if first_frames >= 1 {
        1
    } else {
        0
    }
}

// ---------------------------------------------------------------------------
// ID3v2 helpers (libavformat/id3v2.c, subset used by aacdec.c)
// ---------------------------------------------------------------------------

/// `ff_id3v2_match` with `ID3v2_DEFAULT_MAGIC` ("ID3"): magic plus a sanity
/// check of version/flags/syncsafe size bytes.
#[must_use]
pub fn id3v2_match(buf: &[u8]) -> bool {
    buf.len() >= ID3V2_HEADER_SIZE
        && &buf[0..3] == b"ID3"
        && buf[3] != 0xff
        && buf[4] != 0xff
        && buf[6] < 0x80
        && buf[7] < 0x80
        && buf[8] < 0x80
        && buf[9] < 0x80
}

/// `ff_id3v2_tag_len`: 10-byte header + syncsafe size (+ 10-byte footer when
/// the footer flag is set).
#[must_use]
pub fn id3v2_tag_len(buf: &[u8]) -> i32 {
    if buf.len() < ID3V2_HEADER_SIZE {
        return 0;
    }
    let mut len = (((buf[6] & 0x7f) as i32) << 21)
        + (((buf[7] & 0x7f) as i32) << 14)
        + (((buf[8] & 0x7f) as i32) << 7)
        + ((buf[9] & 0x7f) as i32)
        + ID3V2_HEADER_SIZE as i32;
    if buf[5] & 0x10 != 0 {
        len += ID3V2_HEADER_SIZE as i32; // footer
    }
    len
}

// ---------------------------------------------------------------------------
// Demuxer (aacdec.c)
// ---------------------------------------------------------------------------

/// ADTS AAC demuxer state.
#[derive(Debug, Default)]
pub struct AacDemuxer {
    data: Vec<u8>,
    /// Next unread byte (`AVIOContext` position).
    pos: usize,
    /// Parser `cur_offset` accounting: starts at the first frame offset and
    /// advances only by bytes handed to the parser (frames). ID3 tags and
    /// resynced junk never reach the parser, so they do not shift packet
    /// `pos` (verified with ffprobe on an ID3 tag spliced mid-stream).
    parser_offset: i64,
    /// `AVFormatContext.data_offset`: stream position after `read_header`.
    data_offset: i64,
    /// Presentation timestamp of the next packet.
    next_pts: i64,
    /// Per-frame duration in stream time base (1024 samples).
    duration: i64,
    /// Last valid sample rate (for duration/bit-rate math).
    sample_rate: i32,
    started: bool,
    /// Packets returned so far (for the single-packet ffprobe quirk).
    emitted: u64,
}

impl AacDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Probe entry point, see [`adts_aac_probe`].
    #[must_use]
    pub fn probe_bytes(data: &[u8]) -> i32 {
        adts_aac_probe(data)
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

    /// `adts_aac_resync`: scan from `from` for a `0xFFF` syncword, returning
    /// the offset of its first byte. Reads one byte first, then shifts bytes
    /// into a 16-bit state and rewinds two bytes when the sync matches.
    fn resync(data: &[u8], from: usize) -> Result<usize, i32> {
        // avio_r8 at EOF: zero byte with eof_reached set.
        if from >= data.len() {
            return Err(AVERROR_EOF);
        }
        let mut state = u16::from(data[from]);
        let mut p = from + 1;
        while p < data.len() {
            state = (state << 8) | u16::from(data[p]);
            p += 1;
            if (state >> 4) != 0xFFF {
                continue;
            }
            // avio_seek(s->pb, -2, SEEK_CUR)
            return Ok(p - 2);
        }
        // eof_reached without a match.
        Err(AVERROR_EOF)
    }

    /// First offset >= `from` whose ADTS header fully parses.
    fn find_header(data: &[u8], from: usize) -> Option<(usize, AacAdtsHeaderInfo)> {
        let mut p = from;
        while p + ADTS_HEADER_SIZE <= data.len() {
            if let Ok(h) = adts_header_parse(&data[p..p + ADTS_HEADER_SIZE]) {
                return Some((p, h));
            }
            p += 1;
        }
        None
    }

    /// Would the parser recognize another frame starting at/after `from`?
    /// The sync state machine needs 8 bytes from the frame start, so a
    /// trailing 7-byte fragment is never delivered (verified: 1 frame + 7
    /// header bytes yields a single packet, while 1 frame + 8 bytes yields 2).
    fn has_frame_at(data: &[u8], from: usize) -> bool {
        let mut p = from;
        while p + 8 <= data.len() {
            if adts_header_parse(&data[p..p + ADTS_HEADER_SIZE]).is_ok() {
                return true;
            }
            p += 1;
        }
        false
    }

    /// The AAC parser's running average bit rate
    /// (`avctx->bit_rate += (bit_rate - avctx->bit_rate) / frame_number`),
    /// walking frames the same way the parser sees them.
    fn average_bit_rate(data: &[u8], from: usize) -> i64 {
        let mut bit_rate: i64 = 0;
        let mut frame_number: i64 = 0;
        let mut p = from;
        while p + ADTS_HEADER_SIZE <= data.len() {
            match adts_header_parse(&data[p..p + ADTS_HEADER_SIZE]) {
                Ok(h) => {
                    frame_number += 1;
                    bit_rate += (i64::from(h.bit_rate) - bit_rate) / frame_number;
                    p += h.frame_length as usize;
                }
                Err(_) => p += 1,
            }
        }
        bit_rate
    }

    /// Per-frame packet duration: `av_rescale_rnd(1, 1024 * tb.den,
    /// sample_rate * tb.num, AV_ROUND_DOWN)` (demux.c compute_pkt_fields with
    /// the AAC decoder's `frame_size = 1024`).
    fn frame_duration(sample_rate: i32) -> i64 {
        if sample_rate <= 0 {
            return 0;
        }
        av_rescale_rnd(
            1,
            1024 * i64::from(ADTS_TIME_BASE.den),
            i64::from(sample_rate) * i64::from(ADTS_TIME_BASE.num),
            AvRounding::Down,
        )
    }

    /// Position after `read_header` (`AVFormatContext.data_offset`): the first
    /// sync offset; the bit-rate duration estimate uses `filesize - it`.
    #[must_use]
    pub fn data_offset(&self) -> i64 {
        self.data_offset
    }
}

impl InputFormat for AacDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        adts_aac_probe(data)
    }

    fn name(&self) -> &'static str {
        "aac"
    }

    fn long_name(&self) -> &'static str {
        "raw ADTS AAC (Advanced Audio Coding)"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        self.load_all(io)?;
        // FF_INFMT_FLAG_ID3V2_AUTO: a leading ID3v2 tag is consumed before
        // read_header, so resync starts after it (its metadata would land in
        // the format-level dictionary, which this port does not carry).
        let start = if id3v2_match(&self.data) {
            (id3v2_tag_len(&self.data).max(0) as usize).min(self.data.len())
        } else {
            0
        };
        // adts_aac_resync from there.
        let off = Self::resync(&self.data, start)?;
        self.pos = off;
        self.parser_offset = off as i64;
        self.data_offset = off as i64;

        {
            let st = ctx.new_stream();
            st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
            st.codecpar.codec_id = AV_CODEC_ID_AAC;
            // LCM of all possible ADTS sample rates.
            st.time_base = ADTS_TIME_BASE;
        }

        // Upstream fills these through the AAC parser/decoder during
        // avformat_find_stream_info; this port has no second stage.
        let first = Self::find_header(&self.data, off);
        if let Some((_, h)) = first {
            self.sample_rate = h.sample_rate as i32;
            self.duration = Self::frame_duration(self.sample_rate);
            let st = &mut ctx.streams[0];
            st.codecpar.sample_rate = self.sample_rate;
            // aac_ac3_parser.c: avctx->profile = hdr.object_type - 1
            st.codecpar.profile = i32::from(h.object_type) - 1;
            st.codecpar.ch_layout =
                channel_layout_default(MPEG4AUDIO_CHANNELS[h.chan_config as usize]);
            // Native AAC decoder output format.
            st.codecpar.format = rustmpeg_util::AV_SAMPLE_FMT_FLTP;
            st.codecpar.frame_size = 1024;
        }

        let bit_rate = Self::average_bit_rate(&self.data, off);
        let filesize = self.data.len() as i64;
        {
            let st = &mut ctx.streams[0];
            st.codecpar.bit_rate = bit_rate;
            // demux.c estimate_timings_from_bit_rate:
            // st->duration = av_rescale(filesize - data_offset, 8*tb.den,
            //                           bit_rate*tb.num)
            if bit_rate > 0 && filesize > self.data_offset {
                st.duration = av_rescale(
                    filesize - self.data_offset,
                    8 * i64::from(ADTS_TIME_BASE.den),
                    bit_rate * i64::from(ADTS_TIME_BASE.num),
                );
            }
        }
        // demux.c update_stream_timings: ic->duration = av_rescale_q(
        // st->duration, st->time_base, AV_TIME_BASE_Q) and the overall
        // bitrate from the file size.
        if ctx.streams[0].duration != AV_NOPTS_VALUE {
            ctx.duration = av_rescale_q(ctx.streams[0].duration, ADTS_TIME_BASE, AV_TIME_BASE_Q);
            if ctx.duration > 0 {
                ctx.bit_rate = (filesize as f64 * 8.0 * 1_000_000.0 / ctx.duration as f64) as i64;
            }
        }
        ctx.format_name = "aac".to_string();
        ctx.format_long_name = "raw ADTS AAC (Advanced Audio Coding)".to_string();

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
        loop {
            let len = self.data.len();
            if self.pos >= len {
                return Err(AVERROR_EOF);
            }
            let rem = len - self.pos;
            if rem < ADTS_HEADER_SIZE {
                // av_get_packet returns a short packet, then read_packet
                // returns AVERROR_INVALIDDATA.
                self.pos = len;
                return Err(AVERROR_INVALIDDATA);
            }
            if (rb16(&self.data, self.pos) >> 4) != 0xfff {
                if rem < ID3V2_HEADER_SIZE {
                    self.pos = len;
                    return Err(AVERROR_INVALIDDATA);
                }
                let ten = &self.data[self.pos..self.pos + ID3V2_HEADER_SIZE];
                if id3v2_match(ten) {
                    // handle_id3: append the rest of the tag, retry.
                    let tag_len = id3v2_tag_len(ten).max(0) as usize;
                    let todo = tag_len.saturating_sub(ID3V2_HEADER_SIZE);
                    let avail = (len - (self.pos + ID3V2_HEADER_SIZE)).min(todo);
                    self.pos += ID3V2_HEADER_SIZE + avail;
                    continue;
                }
                // Not ID3: adts_aac_resync from after the 10 consumed bytes.
                self.pos += ID3V2_HEADER_SIZE;
                self.pos = Self::resync(&self.data, self.pos)?;
                continue;
            }

            let fsize = ((rb32(&self.data, self.pos + 3) >> 13) & 0x1FFF) as usize;
            if fsize < ADTS_HEADER_SIZE {
                self.pos += ADTS_HEADER_SIZE;
                return Err(AVERROR_INVALIDDATA);
            }
            // The parser's sync state machine needs 8 bytes from the frame
            // start; a trailing fragment shorter than that is dropped.
            if self.pos + 8 > len {
                self.pos = len;
                return Err(AVERROR_EOF);
            }
            let avail = fsize.min(len - self.pos);

            // The AAC parser validates the full ADTS header; keep the last
            // good sample rate for duration math.
            if let Ok(h) = adts_header_parse(&self.data[self.pos..self.pos + ADTS_HEADER_SIZE]) {
                let sr = h.sample_rate as i32;
                if sr != self.sample_rate {
                    self.sample_rate = sr;
                    self.duration = Self::frame_duration(sr);
                }
            }

            let mut pkt = AVPacket::new(&self.data[self.pos..self.pos + avail]);
            pkt.stream_index = 0;
            pkt.flags = rustmpeg_util::pkt_flag::KEY;
            pkt.pos = self.parser_offset;
            pkt.time_base = ctx
                .streams
                .first()
                .map_or(AVRational::new(0, 1), |st| st.time_base);

            let is_last = !Self::has_frame_at(&self.data, self.pos + avail);
            if self.emitted == 0 && is_last {
                // ffprobe quirk: the very first packet of a stream that is
                // emitted only at parser flush has no pts/duration because no
                // earlier packet established cur_dts / the frame duration.
                pkt.pts = AV_NOPTS_VALUE;
                pkt.dts = AV_NOPTS_VALUE;
                pkt.duration = 0;
            } else {
                pkt.pts = self.next_pts;
                pkt.dts = self.next_pts;
                pkt.duration = self.duration;
                self.next_pts += self.duration;
            }
            self.emitted += 1;
            self.parser_offset += avail as i64;
            self.pos += avail;
            return Ok(pkt);
        }
    }
}

// ---------------------------------------------------------------------------
// Muxer (adtsenc.c)
// ---------------------------------------------------------------------------

/// Build the 7-byte ADTS header exactly like `adts_write_frame_header`.
/// `full_frame_size` includes the header, the payload and any PCE data.
pub fn adts_write_frame_header(
    buf: &mut [u8; ADTS_HEADER_SIZE],
    full_frame_size: usize,
    objecttype: i32,
    sample_rate_index: i32,
    channel_conf: i32,
    mpeg_id: i32,
) -> Result<(), i32> {
    if full_frame_size > ADTS_MAX_FRAME_BYTES {
        return Err(AVERROR_INVALIDDATA);
    }
    let mut bw = BitWriter::new();
    bw.put(12, 0xfff); // syncword
    bw.put(1, mpeg_id as u32); // ID
    bw.put(2, 0); // layer
    bw.put(1, 1); // protection_absent
    bw.put(2, objecttype as u32); // profile_objecttype
    bw.put(4, sample_rate_index as u32);
    bw.put(1, 0); // private_bit
    bw.put(3, channel_conf as u32); // channel_configuration
    bw.put(1, 0); // original_copy
    bw.put(1, 0); // home
    bw.put(1, 0); // copyright_identification_bit
    bw.put(1, 0); // copyright_identification_start
    bw.put(13, full_frame_size as u32); // aac_frame_length
    bw.put(11, 0x7ff); // adts_buffer_fullness
    bw.put(2, 0); // number_of_raw_data_blocks_in_frame
    bw.flush();
    buf.copy_from_slice(bw.as_bytes());
    Ok(())
}

/// ADTS muxer state (`ADTSContext`).
#[derive(Debug)]
pub struct AdtsMuxer {
    write_adts: bool,
    objecttype: i32,
    sample_rate_index: i32,
    channel_conf: i32,
    pce_size: usize,
    pce_data: Vec<u8>,
    /// `write_mpeg2` option: 0 = MPEG-4 (ID bit 0), 1 = MPEG-2.
    pub mpeg_id: i32,
    started: bool,
}

impl Default for AdtsMuxer {
    fn default() -> Self {
        Self {
            write_adts: false,
            objecttype: 0,
            sample_rate_index: 0,
            channel_conf: 0,
            pce_size: 0,
            pce_data: Vec::new(),
            mpeg_id: 0,
            started: false,
        }
    }
}

impl AdtsMuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `write_mpeg2` AVOption (default off).
    pub fn set_write_mpeg2(&mut self, on: bool) {
        self.mpeg_id = i32::from(on);
    }

    /// `adts_decode_extradata`: parse the AudioSpecificConfig and prepare the
    /// header fields (and PCE payload when `channel_configuration == 0`).
    fn decode_extradata(&mut self, asc: &[u8]) -> Result<(), i32> {
        let (m4ac, off) = mpeg4audio_get_config(asc, true)?;
        self.objecttype = m4ac.object_type - 1;
        self.sample_rate_index = m4ac.sampling_index;
        self.channel_conf = m4ac.chan_config;

        // C compares `adts->objecttype > 3U`: a negative value converts to a
        // huge unsigned and is rejected too.
        if self.objecttype < 0 || self.objecttype > 3 {
            return Err(AVERROR_INVALIDDATA);
        }
        if self.sample_rate_index == 15 {
            return Err(AVERROR_INVALIDDATA);
        }
        if self.channel_conf > 7 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut gb = BitReader::new(asc);
        gb.skip_long(i64::from(off));
        if gb.get(1) != 0 {
            // 960/120 MDCT window
            return Err(AVERROR_INVALIDDATA);
        }
        if gb.get(1) != 0 {
            // scalable configurations
            return Err(AVERROR_INVALIDDATA);
        }
        if gb.get(1) != 0 {
            // extension flag
            return Err(AVERROR_INVALIDDATA);
        }
        if self.channel_conf == 0 {
            let mut pb = BitWriter::new();
            pb.put(3, 5); // ID_PCE
            let bits = copy_pce_data(&mut pb, &mut gb);
            pb.flush();
            self.pce_size = ((bits + 3) / 8) as usize;
            self.pce_data = pb.into_bytes();
        }
        self.write_adts = true;
        Ok(())
    }
}

impl OutputFormat for AdtsMuxer {
    fn name(&self) -> &'static str {
        "adts"
    }

    fn long_name(&self) -> &'static str {
        "ADTS AAC (Advanced Audio Coding)"
    }

    fn write_header(
        &mut self,
        ctx: &mut AVFormatContext,
        _io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        if ctx.streams.is_empty() {
            return Err(-22);
        }
        if ctx.streams[0].codecpar.codec_id != AV_CODEC_ID_AAC {
            return Err(-22);
        }
        // adts_init: only extradata enables header writing.
        let extradata = ctx.streams[0].codecpar.extradata.clone();
        if !extradata.is_empty() {
            self.decode_extradata(&extradata)?;
        }
        self.started = true;
        ctx.format_name = "adts".to_string();
        ctx.format_long_name = "ADTS AAC (Advanced Audio Coding)".to_string();
        Ok(())
    }

    fn write_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        if !self.started {
            return Err(-22);
        }
        if pkt.size() == 0 {
            return Ok(());
        }
        if ctx.streams[0].codecpar.extradata.is_empty() {
            if let Some((_, sd)) = pkt
                .side_data
                .iter()
                .find(|(t, _)| *t == AV_PKT_DATA_NEW_EXTRADATA)
            {
                self.decode_extradata(sd)?;
                ctx.streams[0].codecpar.extradata.clone_from(sd);
            }
        }
        if self.write_adts {
            let mut buf = [0u8; ADTS_HEADER_SIZE];
            adts_write_frame_header(
                &mut buf,
                ADTS_HEADER_SIZE + pkt.size() + self.pce_size,
                self.objecttype,
                self.sample_rate_index,
                self.channel_conf,
                self.mpeg_id,
            )?;
            io.avio_write(&buf)?;
            if self.pce_size > 0 {
                io.avio_write(&self.pce_data[..self.pce_size])?;
                self.pce_size = 0;
            }
        }
        io.avio_write(pkt.data())?;
        Ok(())
    }

    fn write_trailer(
        &mut self,
        _ctx: &mut AVFormatContext,
        _io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        // adts_write_trailer is a no-op unless APE tagging is enabled.
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// LOAS/LATM demuxer (loasdec.c) + muxer (latmenc.c)
// ---------------------------------------------------------------------------

/// `LOAS_SYNC_WORD` (loasdec.c): 11-bit syncword of a LOAS AudioSyncStream
/// (`0x2b7`, i.e. `0x56e` in the top 11 bits of the first three bytes).
pub const LOAS_SYNC_WORD: u32 = 0x2b7;

/// `RAW_PACKET_SIZE` (rawdec.c): default of `raw_packet_size`, also the
/// partial-read size of `ff_raw_read_partial_packet`.
pub const RAW_PACKET_SIZE: i32 = 1024;

/// `MAX_EXTRADATA_SIZE` (latmenc.c).
pub const MAX_EXTRADATA_SIZE: usize = 1024;

/// `smc-interval` AVOption default (latmenc.c).
pub const LATM_DEFAULT_SMC_INTERVAL: i32 = 0x14;

/// Maximum LATM payload length: the 13-bit LOAS length field / `0x1fff`
/// (latmenc.c `too_large`).
pub const LATM_MAX_PAYLOAD: usize = 0x1fff;

/// `mime_type` of the latm muxer (`audio/MP4A-LATM`).
pub const LATM_MIME_TYPE: &str = "audio/MP4A-LATM";

/// `extensions` of the latm muxer (latmenc.c).
pub const LATM_EXTENSIONS: &str = "latm,loas";

/// `LOAS_HEADER_SIZE`: the 3-byte LOAS/AudioSyncStream header.
pub const LOAS_HEADER_SIZE: usize = 3;

/// `loas_probe` (loasdec.c): walk every start offset, count chained LOAS
/// frames (syncword in the top 11 bits, `3 + length >= 7`) and apply the
/// upstream score tiers.
#[must_use]
pub fn loas_probe(data: &[u8]) -> i32 {
    let mut max_frames = 0i32;
    let mut first_frames = 0i32;
    // C: end = buf0 + p->buf_size - 3 (a short buffer walks past the start,
    // which cannot happen: the probe buffer is padded). Clamp instead.
    if data.len() < 3 {
        return 0;
    }
    let end = data.len() - 3;
    let mut buf = 0usize;
    while buf < end {
        let mut buf2 = buf;
        let mut frames = 0i32;
        while buf2 < end {
            let header = (u32::from(data[buf2]) << 16)
                | (u32::from(data[buf2 + 1]) << 8)
                | u32::from(data[buf2 + 2]);
            if (header >> 13) != LOAS_SYNC_WORD {
                break;
            }
            let mut fsize = (header & 0x1fff) as i32 + 3;
            if fsize < 7 {
                break;
            }
            fsize = fsize.min((end - buf2) as i32);
            buf2 += fsize as usize;
            frames += 1;
        }
        max_frames = max_frames.max(frames);
        if buf == 0 {
            first_frames = frames;
        }
        buf = buf2 + 1;
    }
    if first_frames >= 3 {
        AVPROBE_SCORE_EXTENSION + 1
    } else if max_frames > 100 {
        AVPROBE_SCORE_EXTENSION
    } else if max_frames >= 3 {
        AVPROBE_SCORE_EXTENSION / 2
    } else {
        0
    }
}

/// First index of a LOAS syncword: `0x56` then `0xE0` in the top 3 bits of the
/// second byte (the parser's 11-bit `LATM_HEADER` match over a 3-byte state).
fn find_loas_sync(buf: &[u8]) -> Option<usize> {
    if buf.len() < 2 {
        return None;
    }
    (0..buf.len() - 1).find(|&i| buf[i] == 0x56 && (buf[i + 1] & 0xE0) == 0xE0)
}

/// Stream parameters the AAC LATM decoder derives from a `StreamMuxConfig`
/// (`libavcodec/latm_template.c` + `aacdec`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LatmStreamConfig {
    /// AudioSpecificConfig bytes; empty when the exact length cannot be
    /// derived (a PCE with `channelConfiguration == 0`).
    pub asc: Vec<u8>,
    /// `AudioObjectType` from the ASC.
    pub object_type: i32,
    /// `channelConfiguration` from the ASC.
    pub chan_config: i32,
    /// Channel count (`ff_mpeg4audio_channels`; 0 when a PCE carries them).
    pub channels: i32,
    /// Core sample rate.
    pub sample_rate: i32,
    /// Samples per frame (`1024` for AAC-LC long frames, `960` short...).
    pub frame_length: i32,
}

/// Parse the `AudioMuxElement` header of a LATM payload (the bytes after the
/// 3-byte LOAS header) far enough to extract the AudioSpecificConfig.
///
/// `audioMuxVersion == 0` is supported (what FFmpeg's muxer writes and what
/// common encoders produce); version 1 carries the ASC inside `latmGetValue`
/// fields and is not ported, so `None` is returned for it. `None` is also the
/// answer when `useSameStreamMux == 1` (the caller reuses the previous
/// configuration).
#[must_use]
pub fn latm_stream_config(payload: &[u8]) -> Option<LatmStreamConfig> {
    let mut gb = BitReader::new(payload);
    let use_same_stream_mux = gb.get(1);
    if use_same_stream_mux != 0 {
        return None;
    }
    let audio_mux_version = gb.get(1);
    if audio_mux_version != 0 {
        // audioMuxVersionA + tara/latmGetValue layout not ported.
        return None;
    }
    gb.get(1); // allStreamsSameTimeFraming
    gb.get(6); // numSubFrames
    gb.get(4); // numProgram
    gb.get(3); // numLayer
    // audioMuxVersion == 0: AudioSpecificConfig follows, byte aligned here
    // (1 + 1 + 1 + 6 + 4 + 3 = 16 bits).
    let asc_off = gb.bit_pos() / 8;
    let asc_all = payload.get(asc_off..)?;
    let (m4ac, off) = mpeg4audio_get_config(asc_all, true).ok()?;
    let asc_len = asc_byte_len(asc_all, off, m4ac.chan_config);
    Some(LatmStreamConfig {
        asc: asc_len.map_or_else(Vec::new, |n| asc_all[..n].to_vec()),
        object_type: m4ac.object_type,
        chan_config: m4ac.chan_config,
        channels: m4ac.channels,
        sample_rate: m4ac.sample_rate,
        frame_length: if m4ac.frame_length > 0 {
            m4ac.frame_length
        } else {
            1024
        },
    })
}

/// Byte length of the AudioSpecificConfig through the end of
/// `GASpecificConfig` (`frameLengthFlag`, `dependsOnCoreCoder` [+ 14 bits],
/// `extensionFlag`). `None` for `channelConfiguration == 0`: the PCE length is
/// not computed here (documented limit).
fn asc_byte_len(asc: &[u8], off: i32, chan_config: i32) -> Option<usize> {
    if chan_config == 0 || off < 0 {
        return None;
    }
    let mut gb = BitReader::new(asc);
    gb.skip_long(i64::from(off));
    gb.get(1); // frameLengthFlag
    if gb.get(1) != 0 {
        gb.skip(14); // coreCoderDelay
    }
    gb.get(1); // extensionFlag
    Some((gb.bit_pos() + 7) / 8)
}

/// LOAS/LATM demuxer (`ff_loas_demuxer`).
///
/// `loas_read_header` creates the stream; `read_packet` is
/// `ff_raw_read_partial_packet` (1024-byte `raw_packet_size` reads) fed into
/// the LATM parser framing, since this port has no separate parse stage (the
/// same mapping [`AacDemuxer`] uses for the ADTS parser). The parser keeps all
/// unconsumed bytes, so a packet can start with junk before a syncword, and a
/// trailing partial frame is emitted at EOF - both match ffprobe.
#[derive(Debug)]
pub struct LoasDemuxer {
    /// `raw_packet_size` AVOption (rawdec.c, default 1024).
    pub raw_packet_size: i32,
    /// Unconsumed bytes (the parser's `ParseContext.buffer`).
    buf: Vec<u8>,
    /// Absolute file offset of `buf[0]` (`AVPacket.pos` of the next packet).
    base: i64,
    eof: bool,
    started: bool,
    next_pts: i64,
    duration: i64,
    sample_rate: i32,
    frame_length: i32,
    emitted: u64,
    config: Option<LatmStreamConfig>,
}

impl Default for LoasDemuxer {
    fn default() -> Self {
        Self {
            raw_packet_size: RAW_PACKET_SIZE,
            buf: Vec::new(),
            base: 0,
            eof: false,
            started: false,
            next_pts: 0,
            duration: 0,
            sample_rate: 0,
            frame_length: 1024,
            emitted: 0,
            config: None,
        }
    }
}

impl LoasDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Probe entry point, see [`loas_probe`].
    #[must_use]
    pub fn probe_bytes(data: &[u8]) -> i32 {
        loas_probe(data)
    }

    /// `ff_raw_read_partial_packet`'s read half: one `raw_packet_size` read
    /// from the AVIOContext into the parser buffer. `avio_read_partial`
    /// reports AVERROR_EOF at end of file (our AvioRead returns 0).
    fn fill(&mut self, io: &mut dyn AvioRead) -> Result<(), i32> {
        if self.eof {
            return Ok(());
        }
        if self.raw_packet_size <= 0 {
            return Err(-22); // AVERROR(EINVAL): AVOption range is 1..INT_MAX
        }
        let mut data = vec![0u8; self.raw_packet_size as usize];
        let n = io.avio_read(&mut data)?;
        if n == 0 {
            self.eof = true;
        } else {
            self.buf.extend_from_slice(&data[..n]);
        }
        Ok(())
    }

    /// Per-frame packet duration: `av_rescale_rnd(frame_length, tb.den,
    /// sample_rate * tb.num, AV_ROUND_DOWN)` (demux.c compute_pkt_fields with
    /// the decoder's frame size).
    fn frame_duration(frame_length: i32, sample_rate: i32) -> i64 {
        if sample_rate <= 0 || frame_length <= 0 {
            return 0;
        }
        av_rescale_rnd(
            i64::from(frame_length),
            i64::from(ADTS_TIME_BASE.den),
            i64::from(sample_rate) * i64::from(ADTS_TIME_BASE.num),
            AvRounding::Down,
        )
    }

    /// Fill the decoder-derived stream fields (upstream
    /// `avformat_find_stream_info` opens the AAC LATM decoder).
    fn apply_config(&mut self, ctx: &mut AVFormatContext, cfg: &LatmStreamConfig) {
        self.sample_rate = cfg.sample_rate;
        self.frame_length = cfg.frame_length;
        self.duration = Self::frame_duration(self.frame_length, self.sample_rate);
        let st = &mut ctx.streams[0];
        st.codecpar.sample_rate = cfg.sample_rate;
        // aac_ac3_parser.c/aacdec.c: avctx->profile = object_type - 1.
        st.codecpar.profile = cfg.object_type - 1;
        st.codecpar.ch_layout = channel_layout_default(cfg.channels);
        st.codecpar.format = rustmpeg_util::AV_SAMPLE_FMT_FLTP;
        st.codecpar.frame_size = self.frame_length;
        // aacdec.c sets avctx->seek_preroll = 1024 for AAC LATM.
        st.codecpar.seek_preroll = 1024;
        if !cfg.asc.is_empty() {
            st.codecpar.extradata.clone_from(&cfg.asc);
        }
    }
}

impl InputFormat for LoasDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        loas_probe(data)
    }

    fn name(&self) -> &'static str {
        "loas"
    }

    fn long_name(&self) -> &'static str {
        "LOAS AudioSyncStream"
    }

    fn read_header(
        &mut self,
        ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
    ) -> Result<(), i32> {
        // loas_read_header: create the stream, no input is read here.
        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.codec_id = AV_CODEC_ID_AAC_LATM;
        // LCM of all possible AAC sample rates.
        st.time_base = ADTS_TIME_BASE;
        ctx.format_name = "loas".to_string();
        ctx.format_long_name = "LOAS AudioSyncStream".to_string();
        self.started = true;
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        if !self.started {
            return Err(AVERROR_INVALIDDATA);
        }
        loop {
            // Decide whether the buffered bytes contain a whole LOAS frame.
            let sync = find_loas_sync(&self.buf);
            let (packet_len, flush) = match sync {
                Some(s) if self.buf.len() >= s + LOAS_HEADER_SIZE => {
                    let size = (usize::from(self.buf[s + 1] & 0x1f) << 8)
                        | usize::from(self.buf[s + 2]);
                    let total = s + LOAS_HEADER_SIZE + size;
                    if self.buf.len() >= total {
                        (total, false)
                    } else if self.eof {
                        // Parser flush at EOF: emit whatever is buffered.
                        (self.buf.len(), true)
                    } else {
                        self.fill(io)?;
                        continue;
                    }
                }
                _ => {
                    if self.eof {
                        if self.buf.is_empty() {
                            return Err(AVERROR_EOF);
                        }
                        (self.buf.len(), true)
                    } else {
                        self.fill(io)?;
                        continue;
                    }
                }
            };

            let packet_data = self.buf[..packet_len].to_vec();
            // StreamMuxConfig inside this packet (always at the first
            // syncword; the parser keeps junk in front of it).
            if let Some(s) = find_loas_sync(&packet_data) {
                if let Some(cfg) = latm_stream_config(&packet_data[s + LOAS_HEADER_SIZE..]) {
                    if self.config.as_ref() != Some(&cfg) {
                        self.apply_config(ctx, &cfg);
                        self.config = Some(cfg);
                    }
                }
            }

            let mut pkt = AVPacket::new(&packet_data);
            pkt.stream_index = 0;
            pkt.flags = rustmpeg_util::pkt_flag::KEY;
            pkt.pos = self.base;
            pkt.time_base = ctx
                .streams
                .first()
                .map_or(AVRational::new(0, 1), |st| st.time_base);
            if self.emitted == 0 && flush {
                // First packet comes from the parser flush: no earlier packet
                // established cur_dts or the frame duration.
                pkt.pts = AV_NOPTS_VALUE;
                pkt.dts = AV_NOPTS_VALUE;
                pkt.duration = 0;
            } else {
                pkt.pts = self.next_pts;
                pkt.dts = self.next_pts;
                pkt.duration = self.duration;
                self.next_pts += self.duration;
            }
            self.emitted += 1;
            self.base += packet_len as i64;
            self.buf.drain(..packet_len);
            return Ok(pkt);
        }
    }
}

/// `copy_bits` (latmenc.c): copy `length` bits MSB-first, 16 bits at a time
/// from big-endian words. Reads past `src` as zero, which is what the C code
/// gets from `AV_INPUT_BUFFER_PADDING_SIZE` zero padding.
fn copy_bits(pb: &mut BitWriter, src: &[u8], length: usize) {
    let words = length >> 4;
    let bits = length & 15;
    for i in 0..words {
        pb.put(16, u32::from(rb16_padded(src, 2 * i)));
    }
    if bits != 0 {
        pb.put(bits as u32, u32::from(rb16_padded(src, 2 * words)) >> (16 - bits));
    }
}

/// `AV_RB16` with zero padding past the end.
fn rb16_padded(d: &[u8], off: usize) -> u16 {
    let hi = d.get(off).copied().unwrap_or(0);
    let lo = d.get(off + 1).copied().unwrap_or(0);
    u16::from_be_bytes([hi, lo])
}

/// `avio_write` that treats a short write as AVERROR(EIO).
fn write_all(io: &mut dyn AvioWrite, data: &[u8]) -> Result<(), i32> {
    let n = io.avio_write(data)?;
    if n == data.len() {
        Ok(())
    } else {
        Err(-5)
    }
}

/// LATM/LOAS muxer (`ff_latm_muxer`).
#[derive(Debug)]
pub struct LatmMuxer {
    /// `LATMContext.off`: bit offset of the ASC end.
    off: i32,
    channel_conf: i32,
    object_type: i32,
    counter: i32,
    /// `mod`: the `smc-interval` AVOption (default 20).
    smc_interval: i32,
    /// Stream codec was AAC_LATM: raw LOAS passthrough.
    raw: bool,
    started: bool,
}

impl Default for LatmMuxer {
    fn default() -> Self {
        Self {
            off: 0,
            channel_conf: 0,
            object_type: 0,
            counter: 0,
            smc_interval: LATM_DEFAULT_SMC_INTERVAL,
            raw: false,
            started: false,
        }
    }
}

impl LatmMuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `smc-interval` AVOption: interval between `StreamMuxConfig` headers.
    /// AVOption bounds it to 1..=0xffff; values outside are clamped (C would
    /// trap on a zero modulus).
    pub fn set_smc_interval(&mut self, interval: i32) {
        self.smc_interval = interval.clamp(1, 0xffff);
    }

    /// Current `smc-interval`.
    #[must_use]
    pub fn smc_interval(&self) -> i32 {
        self.smc_interval
    }

    /// `latm_decode_extradata`: parse the ASC and remember the header fields.
    fn decode_extradata(&mut self, asc: &[u8]) -> Result<(), i32> {
        if asc.len() > MAX_EXTRADATA_SIZE {
            return Err(AVERROR_INVALIDDATA);
        }
        let (m4ac, off) = mpeg4audio_get_config(asc, true)?;
        self.off = off;
        // Trap: C checks ctx->object_type *before* assigning it from m4ac, so
        // the ALS alignment test sees the previous config (0 on first call).
        if self.object_type == AOT_ALS && (self.off & 7) != 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        if m4ac.object_type > AOT_SBR && m4ac.object_type != AOT_ALS {
            return Err(AVERROR_INVALIDDATA);
        }
        self.channel_conf = m4ac.chan_config;
        self.object_type = m4ac.object_type;
        Ok(())
    }

    /// `latm_write_frame_header`.
    fn write_frame_header(&mut self, bs: &mut BitWriter, par_extradata: &[u8]) {
        // AudioMuxElement
        bs.put(1, u32::from(self.counter != 0));
        if self.counter == 0 {
            // StreamMuxConfig
            bs.put(1, 0); // audioMuxVersion
            bs.put(1, 1); // allStreamsSameTimeFraming
            bs.put(6, 0); // numSubFrames
            bs.put(4, 0); // numProgram
            bs.put(3, 0); // numLayer

            // AudioSpecificConfig
            if self.object_type == AOT_ALS {
                let start = (self.off >> 3).max(0) as usize;
                let len = (par_extradata.len() as i32 - (self.off >> 3)).max(0) as usize * 8;
                copy_bits(bs, par_extradata.get(start..).unwrap_or(&[]), len);
            } else {
                // + 3 assumes not scalable and dependsOnCoreCoder == 0,
                // see decode_ga_specific_config in libavcodec/aacdec.c
                let bits = (self.off + 3).max(0) as usize;
                copy_bits(bs, par_extradata, bits);
                if self.channel_conf == 0 {
                    let mut gb = BitReader::new(par_extradata);
                    gb.skip_long(i64::from(self.off + 3));
                    copy_pce_data(bs, &mut gb);
                }
            }

            bs.put(3, 0); // frameLengthType
            bs.put(8, 0xff); // latmBufferFullness
            bs.put(1, 0); // otherDataPresent
            bs.put(1, 0); // crcCheckPresent
        }
        self.counter += 1;
        self.counter %= self.smc_interval;
    }

    /// `latm_check_bitstream`: the framework inserts the `aac_adtstoasc`
    /// bitstream filter when AAC packets still carry ADTS headers. This port
    /// has no BSF chain, so the filter name is reported for the caller.
    #[must_use]
    pub fn check_bitstream(&self, codec_id: i32, pkt: &AVPacket) -> Option<&'static str> {
        if codec_id == AV_CODEC_ID_AAC && pkt.size() > 2 && (rb16_padded(pkt.data(), 0) & 0xfff0) == 0xfff0
        {
            Some("aac_adtstoasc")
        } else {
            None
        }
    }
}

impl OutputFormat for LatmMuxer {
    fn name(&self) -> &'static str {
        "latm"
    }

    fn long_name(&self) -> &'static str {
        "LOAS/LATM"
    }

    fn write_header(
        &mut self,
        ctx: &mut AVFormatContext,
        _io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        let Some(st) = ctx.streams.first() else {
            return Err(-22);
        };
        let codec_id = st.codecpar.codec_id;
        if codec_id == AV_CODEC_ID_AAC_LATM {
            self.raw = true;
        } else if codec_id == AV_CODEC_ID_AAC || codec_id == AV_CODEC_ID_MP4ALS {
            let extradata = st.codecpar.extradata.clone();
            if !extradata.is_empty() && self.decode_extradata(&extradata).is_err() {
                // latm_write_header collapses the parse error to INVALIDDATA.
                return Err(AVERROR_INVALIDDATA);
            }
        } else {
            // latmenc.c: "Only AAC, LATM and ALS are supported" -> EINVAL.
            return Err(-22);
        }
        ctx.format_name = "latm".to_string();
        ctx.format_long_name = "LOAS/LATM".to_string();
        self.started = true;
        Ok(())
    }

    fn write_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        if !self.started {
            return Err(-22);
        }
        if ctx.streams[0].codecpar.codec_id == AV_CODEC_ID_AAC_LATM {
            // ff_raw_write_packet
            return write_all(io, pkt.data());
        }

        if ctx.streams[0].codecpar.extradata.is_empty() {
            // A packet that already looks like a LOAS frame passes through.
            if pkt.size() > 2
                && pkt.data()[0] == 0x56
                && (pkt.data()[1] >> 4) == 0xe
                && (u32::from(rb16_padded(pkt.data(), 1)) & 0x1fff) as usize + 3 == pkt.size()
            {
                return write_all(io, pkt.data());
            }
            if let Some((_, sd)) = pkt
                .side_data
                .iter()
                .find(|(t, _)| *t == AV_PKT_DATA_NEW_EXTRADATA)
            {
                if self.decode_extradata(sd).is_err() {
                    return Err(AVERROR_INVALIDDATA);
                }
                ctx.streams[0].codecpar.extradata.clone_from(sd);
            } else {
                return Err(AVERROR_INVALIDDATA);
            }
        }

        if pkt.size() > LATM_MAX_PAYLOAD {
            return Err(AVERROR_INVALIDDATA);
        }

        let mut bs = BitWriter::new();
        self.write_frame_header(&mut bs, &ctx.streams[0].codecpar.extradata);

        // PayloadLengthInfo()
        let size = pkt.size() as i32;
        let mut i = 0i32;
        while i <= size - 255 {
            bs.put(8, 255);
            i += 255;
        }
        bs.put(8, (size - i) as u32);

        // The LATM payload is written unaligned: PayloadMux()
        let data = pkt.data();
        if !data.is_empty() && (data[0] & 0xe1) == 0x81 {
            // Convert byte-aligned DSE to non-aligned: the input stream is
            // naturally byte aligned, so just drop the byte-align flag.
            bs.put(8, u32::from(data[0] & 0xfe));
            copy_bits(&mut bs, &data[1..], 8 * (data.len() - 1));
        } else {
            copy_bits(&mut bs, data, 8 * data.len());
        }

        bs.flush();
        let len = bs.as_bytes().len();
        if len > LATM_MAX_PAYLOAD {
            // too_large
            return Err(AVERROR_INVALIDDATA);
        }

        let header = [
            0x56u8,
            0xe0 | ((len >> 8) & 0x1f) as u8,
            (len & 0xff) as u8,
        ];
        write_all(io, &header)?;
        write_all(io, bs.as_bytes())?;
        Ok(())
    }

    fn write_trailer(
        &mut self,
        _ctx: &mut AVFormatContext,
        _io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        // latmenc has no write_trailer.
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_codec_core::codec_par::AVCodecParameters;
    use rustmpeg_format_core::avio::MemoryIo;

    /// One synthetic ADTS frame: header for `payload_len` payload bytes plus
    /// a zero payload.
    fn frame(payload_len: usize) -> Vec<u8> {
        let mut h = [0u8; ADTS_HEADER_SIZE];
        adts_write_frame_header(&mut h, ADTS_HEADER_SIZE + payload_len, 1, 4, 1, 0).unwrap();
        let mut v = h.to_vec();
        v.resize(ADTS_HEADER_SIZE + payload_len, 0);
        v
    }

    #[test]
    fn bit_io_roundtrip() {
        let mut bw = BitWriter::new();
        bw.put(12, 0xfff);
        bw.put(1, 0);
        bw.put(2, 1);
        bw.put(13, 0x1abc);
        bw.put(3, 5);
        bw.flush();
        let bytes = bw.into_bytes();
        let mut br = BitReader::new(&bytes);
        assert_eq!(br.get(12), 0xfff);
        assert_eq!(br.get(1), 0);
        assert_eq!(br.get(2), 1);
        assert_eq!(br.get(13), 0x1abc);
        assert_eq!(br.get(3), 5);
        // Past the end reads zero bits, never panics.
        assert_eq!(br.get(32), 0);
    }

    #[test]
    fn adts_header_fields_parse() {
        // First header of the native encoder's 44.1k mono output.
        let f = adts_header_fields(&[0xff, 0xf1, 0x50, 0x40, 0x19, 0x7f, 0xfc]).unwrap();
        assert_eq!(f.id, 0);
        assert_eq!(f.layer, 0);
        assert_eq!(f.protection_absent, 1);
        assert_eq!(f.profile, 1);
        assert_eq!(f.sample_rate_index, 4);
        assert_eq!(f.channel_config, 1);
        assert_eq!(f.frame_length, 203);
        assert_eq!(f.buffer_fullness, 0x7ff);
        assert_eq!(f.raw_data_blocks, 0);
        assert_eq!(f.sample_rate(), 44100);
        assert_eq!(f.channels(), 1);
        assert_eq!(f.samples(), 1024);
        let h = adts_header_parse(&[0xff, 0xf1, 0x50, 0x40, 0x19, 0x7f, 0xfc]).unwrap();
        assert_eq!(h.object_type, 2);
        assert_eq!(h.sample_rate, 44100);
        assert_eq!(h.bit_rate, 203 * 8 * 44100 / 1024);
        // protection_absent == 0 (CRC header) parses the same 54 bits.
        let f = adts_header_fields(&[0xff, 0xf0, 0x50, 0x40, 0x19, 0x80, 0xfc]).unwrap();
        assert_eq!(f.protection_absent, 0);
        assert_eq!(f.frame_length, 204);
    }

    #[test]
    fn adts_header_errors() {
        assert_eq!(
            adts_header_fields(&[0xff, 0x00, 0x50, 0x40, 0x19, 0x7f, 0xfc]).unwrap_err(),
            AAC_PARSE_ERROR_SYNC
        );
        // sample rate index 15 -> 0 in the table
        assert_eq!(
            adts_header_fields(&[0xff, 0xf1, 0x7e, 0x40, 0x19, 0x7f, 0xfc]).unwrap_err(),
            AAC_PARSE_ERROR_SAMPLE_RATE
        );
        // frame length 6 < 7
        assert_eq!(
            adts_header_fields(&[0xff, 0xf1, 0x50, 0x40, 0x00, 0xdf, 0xfc]).unwrap_err(),
            AAC_PARSE_ERROR_FRAME_SIZE
        );
        assert_eq!(
            adts_header_parse_buf(&[0xff, 0xf1]).unwrap_err(),
            AVERROR_INVALIDDATA
        );
    }

    #[test]
    fn probe_score_tiers() {
        assert_eq!(adts_aac_probe(b""), 0);
        assert_eq!(adts_aac_probe(b"hello world, not aac at all"), 0);
        let one = frame(100);
        assert_eq!(adts_aac_probe(&one), 1);
        let mut two = frame(100);
        two.extend_from_slice(&frame(50));
        assert_eq!(adts_aac_probe(&two), 1);
        let mut three = frame(100);
        three.extend_from_slice(&frame(50));
        three.extend_from_slice(&frame(30));
        assert_eq!(adts_aac_probe(&three), 51);
        // Chain away from the start: first_frames stays 0 -> EXTENSION/2.
        let mut prefixed = vec![0x4a, 0x55, 0x4e, 0x4b];
        prefixed.extend_from_slice(&three);
        assert_eq!(adts_aac_probe(&prefixed), 25);
        // A leading ID3v2 tag is stripped (FF_INFMT_FLAG_ID3V2_AUTO).
        let mut tagged = vec![0x49, 0x44, 0x33, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00];
        tagged.extend_from_slice(&three);
        assert_eq!(adts_aac_probe(&tagged), 51);
    }

    #[test]
    fn channel_layouts() {
        use rustmpeg_codec_core::codec_par::ChannelLayout;
        assert_eq!(channel_layout_default(1), ChannelLayout::from_mask(0x4));
        assert_eq!(channel_layout_default(2), ChannelLayout::from_mask(0x3));
        // av_channel_layout_default picks the first name-ordered entry:
        // 3 -> "2.1", 4 -> "4.0", 5 -> "5.0", 6 -> "5.1", 7 -> "6.1", 8 -> "7.1"
        assert_eq!(channel_layout_default(3), ChannelLayout::from_mask(0xB));
        assert_eq!(channel_layout_default(4), ChannelLayout::from_mask(0x107));
        assert_eq!(channel_layout_default(5), ChannelLayout::from_mask(0x37));
        assert_eq!(channel_layout_default(6), ChannelLayout::from_mask(0x3F));
        assert_eq!(channel_layout_default(7), ChannelLayout::from_mask(0x70F));
        assert_eq!(channel_layout_default(8), ChannelLayout::from_mask(0x63F));
        assert_eq!(
            channel_layout_default(9),
            ChannelLayout {
                mask: 0,
                nb_channels: 9
            }
        );
    }

    #[test]
    fn mpeg4audio_configs() {
        let (c, off) = mpeg4audio_get_config(&[0x12, 0x08], true).unwrap();
        assert_eq!(c.object_type, AOT_AAC_LC);
        assert_eq!(c.sampling_index, 4);
        assert_eq!(c.sample_rate, 44100);
        assert_eq!(c.chan_config, 1);
        assert_eq!(c.channels, 1);
        assert_eq!(c.frame_length, 1024);
        // mpeg4audio.c returns specific_config_bitindex - start, where the
        // index is captured before GASpecificConfig: 5+4+4 == 13 for LC.
        assert_eq!(off, 13);
        let (c, _) = mpeg4audio_get_config(&[0x11, 0x90], true).unwrap();
        assert_eq!((c.sample_rate, c.chan_config, c.channels), (48000, 2, 2));
        let (c, _) = mpeg4audio_get_config(&[0x15, 0x88], true).unwrap();
        assert_eq!(c.sample_rate, 8000);
        // Escape sample rate index 15 -> explicit 24-bit rate (0x00AC44 =
        // 44100).
        let (c, _) = mpeg4audio_get_config(&[0x17, 0x80, 0x56, 0x22, 0x00], true).unwrap();
        assert_eq!(c.sampling_index, 15);
        assert_eq!(c.sample_rate, 44100);
        assert!(mpeg4audio_get_config(&[], true).is_err());
        // chan_config 13 is outside ff_mpeg4audio_channels (valid but unusual
        // 24-channel entry is index 13; index 15 is invalid).
        let mut bad = [0u8; 3];
        // AOT LC, sfi 4, chan_config 15 -> outside ff_mpeg4audio_channels.
        bad[0] = 0x12;
        bad[1] = 0x7F;
        assert!(mpeg4audio_get_config(&bad, true).is_err());
    }

    #[test]
    fn mux_header_from_extradata() {
        // 44.1k mono LC (objecttype = AOT - 1 = 1): same header the native
        // encoder writes.
        let mut h = [0u8; ADTS_HEADER_SIZE];
        adts_write_frame_header(&mut h, 203, 1, 4, 1, 0).unwrap();
        assert_eq!(h, [0xff, 0xf1, 0x50, 0x40, 0x19, 0x7f, 0xfc]);
        // MPEG-2 ID bit.
        adts_write_frame_header(&mut h, 203, 1, 4, 1, 1).unwrap();
        assert_eq!(h, [0xff, 0xf9, 0x50, 0x40, 0x19, 0x7f, 0xfc]);
        // 7350 Hz is sampling index 12.
        adts_write_frame_header(&mut h, 100, 1, 12, 1, 0).unwrap();
        assert_eq!((h[2] >> 2) & 0xF, 12);
        // Frame size limit.
        assert_eq!(
            adts_write_frame_header(&mut h, ADTS_MAX_FRAME_BYTES + 1, 0, 4, 1, 0).unwrap_err(),
            AVERROR_INVALIDDATA
        );
    }

    #[test]
    fn mux_writes_header_when_extradata_present() {
        let mut mux = AdtsMuxer::new();
        let mut out = MemoryIo::new_writable();
        let mut ctx = AVFormatContext::new("o.aac");
        {
            let st = ctx.new_stream();
            st.codecpar = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_AAC);
            st.codecpar.sample_rate = 44100;
            st.codecpar.ch_layout.nb_channels = 1;
            st.codecpar.extradata = vec![0x12, 0x08];
        }
        mux.write_header(&mut ctx, &mut out).unwrap();
        mux.write_packet(&mut ctx, &mut out, &AVPacket::new(&[0u8; 196]))
            .unwrap();
        mux.write_trailer(&mut ctx, &mut out).unwrap();
        let bytes = out.into_bytes();
        assert_eq!(bytes.len(), 203);
        assert_eq!(&bytes[..7], &[0xff, 0xf1, 0x50, 0x40, 0x19, 0x7f, 0xfc]);
    }

    #[test]
    fn mux_pce_channel_config_zero() {
        // ASC: LC, 44.1k, channel_configuration 0 + a minimal PCE
        // (1 front SCE, no comments).
        let asc = [0x12u8, 0x00, 0x05, 0x04, 0x00, 0x00, 0x00, 0x00];
        let (c, off) = mpeg4audio_get_config(&asc, true).unwrap();
        assert_eq!(c.chan_config, 0);
        assert_eq!(off, 13);
        let mut mux = AdtsMuxer::new();
        let mut out = MemoryIo::new_writable();
        let mut ctx = AVFormatContext::new("o.aac");
        {
            let st = ctx.new_stream();
            st.codecpar = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_AAC);
            st.codecpar.sample_rate = 44100;
            st.codecpar.extradata = asc.to_vec();
        }
        mux.write_header(&mut ctx, &mut out).unwrap();
        assert!(mux.write_adts);
        // 3 ID_PCE bits + 39 PCE bits, aligned to 48, + 8 comment bits == 56
        // bits == 7 bytes: pce_size = (53 + 3) / 8.
        assert_eq!(mux.pce_size, 7);
        // ID_PCE (101) followed by the PCE bytes of `asc` from bit 16 on,
        // shifted by three bits: 0x05 0x04 ... -> A0 A0 80 ...
        assert_eq!(
            &mux.pce_data[..7],
            &[0xA0, 0xA0, 0x80, 0x00, 0x00, 0x00, 0x00]
        );
        mux.write_packet(&mut ctx, &mut out, &AVPacket::new(&[0u8; 10]))
            .unwrap();
        let bytes = out.into_bytes();
        assert_eq!(bytes.len(), 7 + 7 + 10);
        // channel_configuration 0 in the header, frame length 7+7+10 = 24.
        assert_eq!(bytes[2] & 0x01, 0);
        assert_eq!(
            (((bytes[3] as usize) & 3) << 11)
                | ((bytes[4] as usize) << 3)
                | ((bytes[5] as usize) >> 5),
            24
        );
    }

    #[test]
    fn id3_helpers() {
        let tag = [0x49, 0x44, 0x33, 0x04, 0x00, 0x00, 0x00, 0x00, 0x02, 0x01];
        assert!(id3v2_match(&tag));
        assert_eq!(id3v2_tag_len(&tag), 10 + 0x101);
        let mut footer = tag;
        footer[5] = 0x10;
        assert_eq!(id3v2_tag_len(&footer), 10 + 0x101 + 10);
        assert!(!id3v2_match(b"ID3"));
        assert!(!id3v2_match(&[0x49, 0x44, 0x33, 0xff, 0, 0, 0, 0, 0, 0]));
    }

    #[test]
    fn latm_copy_bits_zero_pads() {
        // Reads past the source as zero bits (C's AV_INPUT_BUFFER_PADDING_SIZE).
        let mut bw = BitWriter::new();
        copy_bits(&mut bw, &[0xAB], 16);
        bw.flush();
        assert_eq!(bw.as_bytes(), &[0xAB, 0x00]);
        // Partial word: only the top 12 bits of 0xABCD.
        let mut bw = BitWriter::new();
        copy_bits(&mut bw, &[0xAB, 0xCD], 12);
        bw.flush();
        assert_eq!(bw.as_bytes(), &[0xAB, 0xC0]);
    }

    #[test]
    fn latm_pce_matches_adts_pce_bits() {
        // ASC: LC, 44.1k, channel_configuration 0 + a minimal PCE.
        let asc = [0x12u8, 0x00, 0x05, 0x04, 0x00, 0x00, 0x00, 0x00];
        let mut amux = AdtsMuxer::new();
        let mut aout = MemoryIo::new_writable();
        let mut actx = AVFormatContext::new("o.aac");
        {
            let st = actx.new_stream();
            st.codecpar = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_AAC);
            st.codecpar.extradata = asc.to_vec();
        }
        amux.write_header(&mut actx, &mut aout).unwrap();
        let adts_pce = amux.pce_data.clone();
        let pce_bits = amux.pce_size * 8;
        assert_eq!(pce_bits, 56);

        let mut lmux = LatmMuxer::new();
        let mut lout = MemoryIo::new_writable();
        let mut lctx = AVFormatContext::new("o.latm");
        {
            let st = lctx.new_stream();
            st.codecpar = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_AAC);
            st.codecpar.extradata = asc.to_vec();
        }
        lmux.write_header(&mut lctx, &mut lout).unwrap();
        lmux.write_packet(&mut lctx, &mut lout, &AVPacket::new(&[0u8; 4]))
            .unwrap();
        let bytes = lout.into_bytes();
        // Skip the 3-byte LOAS header.
        let mut gb = BitReader::new(&bytes[3..]);
        assert_eq!(gb.get(16), 0x2000); // AudioMuxElement + StreamMuxConfig
        assert_eq!(gb.get(16), 0x1200); // ASC prefix (off + 3 bits)
        // latmenc writes the PCE payload *without* the ID_PCE element header
        // that adtsenc prepends (the PCE is inline in the ASC here). The two
        // writers start at different bit positions (32 vs 3), so only the
        // semantic fields can be compared: 34 fixed bits, then the byte
        // alignment, the comment length and the comment bytes.
        let mut ab = BitReader::new(&adts_pce);
        ab.get(3); // ID_PCE
        for i in 0..34 {
            assert_eq!(gb.get(1), ab.get(1), "pce field bit {i}");
        }
        gb.align();
        ab.align();
        let latm_comments = gb.get(8);
        assert_eq!(latm_comments, ab.get(8), "comment length");
        for i in 0..latm_comments {
            assert_eq!(gb.get(8), ab.get(8), "comment byte {i}");
        }
    }

    #[test]
    fn latm_audio_mux_version_1_not_ported() {
        // useSameStreamMux = 0, audioMuxVersion = 1, audioMuxVersionA = 0.
        assert_eq!(latm_stream_config(&[0b0100_0000]), None);
        // useSameStreamMux = 1: continuation frame.
        assert_eq!(latm_stream_config(&[0b1000_0000]), None);
    }

    #[test]
    fn latm_smc_interval_bounds() {
        let mut m = LatmMuxer::new();
        assert_eq!(m.smc_interval(), LATM_DEFAULT_SMC_INTERVAL);
        m.set_smc_interval(0);
        assert_eq!(m.smc_interval(), 1);
        m.set_smc_interval(0x1_0000);
        assert_eq!(m.smc_interval(), 0xffff);
    }
}
