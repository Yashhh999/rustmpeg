//! MPEG-4 descriptor reader: `ff_mp4_read_dec_config_descr` (libavformat/isom.c)
//! and the MPEG-4 AudioSpecificConfig parser it uses for AAC streams
//! (`avpriv_mpeg4audio_get_config2` / `ff_mpeg4audio_get_config_gb`,
//! libavcodec/mpeg4audio.c), FFmpeg release/9.1.
//!
//! `mpegts.c` calls `ff_mp4_read_dec_config_descr()` when a PMT stream carries
//! an SL descriptor (or FMC descriptor) whose ES_ID matches an ES descriptor
//! from the program's IOD descriptor (or when `m4sl_cb` reads an OD section).
//! The descriptor body starts with the DecoderConfigDescriptor fields
//! (`objectTypeIndication`, `streamType`, `bufferSizeDB`, `maxBitrate`,
//! `avgBitrate`) followed by the `DecoderSpecificInfo` descriptor whose payload
//! becomes the codec extradata (AudioSpecificConfig for AAC).

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::{AVCodecParameters, ChannelLayout};
use rustmpeg_util::AVERROR_INVALIDDATA;

// ---------------------------------------------------------------------------
// Bit reader: the subset of `GetBitContext` (libavcodec/get_bits.h) used by
// ff_mpeg4audio_get_config_gb, with the same checked-mode semantics as
// `rustmpeg-bitstream`'s port: reads past the end are zero and `skip` clamps
// at `size_in_bits + 8`.
// ---------------------------------------------------------------------------

struct BitReader<'a> {
    buffer: &'a [u8],
    index: i32,
    size_in_bits: i32,
    size_in_bits_plus8: i32,
}

impl<'a> BitReader<'a> {
    fn new(buffer: &'a [u8]) -> Self {
        let size_in_bits = (buffer.len() as i64 * 8) as i32;
        Self {
            buffer,
            index: 0,
            size_in_bits,
            size_in_bits_plus8: size_in_bits + 8,
        }
    }

    fn bits_left(&self) -> i32 {
        self.size_in_bits - self.index
    }

    fn bits_count(&self) -> i32 {
        self.index
    }

    fn buffer_at(&self, i: usize) -> u8 {
        self.buffer.get(i).copied().unwrap_or(0)
    }

    /// Rebuild the BE 32-bit cache at the current index (C
    /// `UPDATE_CACHE_BE`), zero-filling past the end.
    fn cache_be(&self) -> u32 {
        let byte_pos = (self.index >> 3) as usize;
        let shift = (self.index & 7) as u32;
        let mut v: u64 = 0;
        for k in 0..8 {
            v |= u64::from(self.buffer_at(byte_pos + k)) << (56 - 8 * k);
        }
        (v << shift >> 32) as u32
    }

    fn skip_counter(&mut self, n: i32) {
        let next = self.index + n;
        self.index = if next < self.size_in_bits_plus8 {
            next
        } else {
            self.size_in_bits_plus8
        };
    }

    fn show_bits(&self, n: i32) -> u32 {
        if n <= 0 {
            return 0;
        }
        if n == 32 {
            self.cache_be()
        } else {
            self.cache_be() >> (32 - n as u32)
        }
    }

    fn get_bits(&mut self, n: i32) -> u32 {
        if n <= 0 {
            return 0;
        }
        let tmp = self.show_bits(n);
        self.skip_counter(n);
        tmp
    }

    fn get_bits1(&mut self) -> u32 {
        self.get_bits(1)
    }

    fn skip_bits(&mut self, n: i32) {
        self.skip_counter(n);
    }

    fn get_bits_long(&mut self, n: i32) -> u32 {
        if n == 0 {
            return 0;
        }
        self.get_bits(n)
    }

    fn skip_bits_long(&mut self, n: i32) {
        let lo = -self.index;
        let hi = self.size_in_bits_plus8 - self.index;
        let clamped = if n < lo {
            lo
        } else if n > hi {
            hi
        } else {
            n
        };
        self.index += clamped;
    }
}

// ---------------------------------------------------------------------------
// MPEG-4 AudioSpecificConfig (libavcodec/mpeg4audio.c / mpeg4audio.h)
// ---------------------------------------------------------------------------

/// `ff_mpeg4audio_sample_rates[16]` (zero padded).
const MPEG4AUDIO_SAMPLE_RATES: [i32; 16] = [
    96000, 88200, 64000, 48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000, 7350, 0,
    0, 0,
];

/// `ff_mpeg4audio_channels[15]`.
const MPEG4AUDIO_CHANNELS: [u8; 15] = [0, 1, 2, 3, 4, 5, 6, 8, 0, 0, 0, 7, 8, 24, 8];

/// `ff_mpa_freq_tab[3]` (libavcodec/mpegaudiodata.c).
const MPA_FREQ_TAB: [i32; 3] = [44100, 48000, 32000];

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
const AOT_ESCAPE: i32 = 31;
const AOT_ALS: i32 = 36;
const AOT_ER_AAC_ELD: i32 = 39;
const AOT_USAC: i32 = 42;

/// `MPEG4AudioConfig` (mpeg4audio.h).
#[derive(Debug, Clone, Copy, Default)]
struct Mpeg4AudioConfig {
    object_type: i32,
    sampling_index: i32,
    sample_rate: i32,
    chan_config: i32,
    sbr: i32,
    ext_object_type: i32,
    ext_sampling_index: i32,
    ext_sample_rate: i32,
    ext_chan_config: i32,
    channels: i32,
    ps: i32,
    frame_length_short: i32,
    frame_length: i32,
}

fn get_object_type(gb: &mut BitReader<'_>) -> i32 {
    let mut object_type = gb.get_bits(5) as i32;
    if object_type == AOT_ESCAPE {
        object_type = 32 + gb.get_bits(6) as i32;
    }
    object_type
}

fn get_sample_rate(gb: &mut BitReader<'_>, index: &mut i32) -> i32 {
    *index = gb.get_bits(4) as i32;
    if *index == 0x0f {
        gb.get_bits_long(24) as i32
    } else {
        MPEG4AUDIO_SAMPLE_RATES[*index as usize]
    }
}

fn mkbetype(a: u8, b: u8, c: u8, d: u8) -> u32 {
    u32::from(a) << 24 | u32::from(b) << 16 | u32::from(c) << 8 | u32::from(d)
}

/// `parse_config_ALS`.
fn parse_config_als(
    gb: &mut BitReader<'_>,
    c: &mut Mpeg4AudioConfig,
) -> Result<(), i32> {
    if gb.bits_left() < 112 {
        return Err(AVERROR_INVALIDDATA);
    }
    if gb.get_bits_long(32) != mkbetype(b'A', b'L', b'S', 0) {
        return Err(AVERROR_INVALIDDATA);
    }
    // override AudioSpecificConfig channel configuration and sample rate
    // which are buggy in old ALS conformance files
    c.sample_rate = gb.get_bits_long(32) as i32;
    if c.sample_rate <= 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    gb.skip_bits_long(32); // number of samples
    c.chan_config = 0;
    c.channels = gb.get_bits(16) as i32 + 1;
    Ok(())
}

/// `ff_mpeg4audio_get_config_gb`: returns the specific-config bit index
/// (negative values are errors).
fn mpeg4audio_get_config_gb(
    c: &mut Mpeg4AudioConfig,
    gb: &mut BitReader<'_>,
    sync_extension: bool,
) -> Result<i32, i32> {
    let start_bit_index = gb.bits_count();
    c.object_type = get_object_type(gb);
    c.sample_rate = get_sample_rate(gb, &mut c.sampling_index);
    c.chan_config = gb.get_bits(4) as i32;
    if c.chan_config < MPEG4AUDIO_CHANNELS.len() as i32 {
        c.channels = i32::from(MPEG4AUDIO_CHANNELS[c.chan_config as usize]);
    } else {
        return Err(AVERROR_INVALIDDATA);
    }
    c.sbr = -1;
    c.ps = -1;
    if c.object_type == AOT_SBR
        || (c.object_type == AOT_PS
            // check for W6132 Annex YYYY draft MP3onMP4
            && !(gb.show_bits(3) & 0x03 != 0 && gb.show_bits(9) & 0x3F == 0))
    {
        if c.object_type == AOT_PS {
            c.ps = 1;
        }
        c.ext_object_type = AOT_SBR;
        c.sbr = 1;
        c.ext_sample_rate = get_sample_rate(gb, &mut c.ext_sampling_index);
        c.object_type = get_object_type(gb);
        if c.object_type == AOT_ER_BSAC {
            c.ext_chan_config = gb.get_bits(4) as i32;
        }
    } else {
        c.ext_object_type = AOT_NULL;
        c.ext_sample_rate = 0;
    }
    let mut specific_config_bitindex = gb.bits_count();

    if c.object_type == AOT_ALS {
        gb.skip_bits(5);
        if gb.show_bits(24) != mkbetype(0, b'A', b'L', b'S') {
            gb.skip_bits(24);
        }
        specific_config_bitindex = gb.bits_count();
        parse_config_als(gb, c)?;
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
            if gb.get_bits(5) == 0x1f {
                gb.skip_bits(24);
            }
            let core_sbr_frame_len_idx = gb.get_bits(3) as i32;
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
            if gb.show_bits(11) == 0x2b7 {
                // sync extension
                gb.get_bits(11);
                c.ext_object_type = get_object_type(gb);
                if c.ext_object_type == AOT_SBR {
                    c.sbr = gb.get_bits1() as i32;
                    if c.sbr == 1 {
                        c.ext_sample_rate = get_sample_rate(gb, &mut c.ext_sampling_index);
                        if c.ext_sample_rate == c.sample_rate {
                            c.sbr = -1;
                        }
                    }
                }
                if gb.bits_left() > 11 && gb.get_bits(11) == 0x548 {
                    c.ps = gb.get_bits1() as i32;
                }
                break;
            } else {
                gb.skip_bits(1);
            }
        }
    }

    // PS requires SBR
    if c.sbr == 0 {
        c.ps = 0;
    }
    // Limit implicit PS to the HE-AACv2 Profile
    if (c.ps == -1 && c.object_type != AOT_AAC_LC) || (c.channels & !0x01) != 0 {
        c.ps = 0;
    }

    Ok(specific_config_bitindex - start_bit_index)
}

/// `avpriv_mpeg4audio_get_config2(&cfg, buf, size, 1, logctx)`.
fn mpeg4audio_get_config2(c: &mut Mpeg4AudioConfig, buf: &[u8], sync_extension: bool) -> i32 {
    if buf.is_empty() {
        return AVERROR_INVALIDDATA;
    }
    let mut gb = BitReader::new(buf);
    match mpeg4audio_get_config_gb(c, &mut gb, sync_extension) {
        Ok(v) => v,
        Err(e) => e,
    }
}

// ---------------------------------------------------------------------------
// Description reader over the DecoderConfigDescriptor payload
// ---------------------------------------------------------------------------

/// Byte reader mirroring the `ffio_init_read_context` AVIO used by
/// `ff_mp4_read_dec_config_descr`: reads past the end return 0.
struct Pb<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Pb<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    fn r8(&mut self) -> u8 {
        let v = self.data.get(self.pos).copied().unwrap_or(0);
        self.pos += 1;
        v
    }

    fn rb16(&mut self) -> u16 {
        (u16::from(self.r8()) << 8) | u16::from(self.r8())
    }

    fn rb24(&mut self) -> u32 {
        (u32::from(self.rb16()) << 8) | u32::from(self.r8())
    }

    fn rb32(&mut self) -> u32 {
        (self.rb24() << 8) | u32::from(self.r8())
    }

    /// `ff_mp4_read_descr_len`.
    fn read_descr_len(&mut self) -> usize {
        let mut len = 0usize;
        for _ in 0..4 {
            let c = self.r8();
            len = (len << 7) | usize::from(c & 0x7f);
            if c & 0x80 == 0 {
                break;
            }
        }
        len
    }

    /// `ff_mp4_read_descr`: returns `(tag, len)`.
    fn read_descr(&mut self) -> (u8, usize) {
        let tag = self.r8();
        let len = self.read_descr_len();
        (tag, len)
    }
}

/// `MP4DecSpecificDescrTag`.
const MP4_DEC_SPECIFIC_DESCR_TAG: u8 = 0x05;

/// `ff_mp4_obj_type[]` (isom.c), first match wins.
const MP4_OBJ_TYPE: &[(i32, u32)] = &[
    (AV_CODEC_ID_MOV_TEXT, 0x08),
    (AV_CODEC_ID_MPEG4, 0x20),
    (AV_CODEC_ID_H264, 0x21),
    (AV_CODEC_ID_HEVC, 0x23),
    (AV_CODEC_ID_VVC, 0x33),
    (AV_CODEC_ID_AAC, 0x40),
    (AV_CODEC_ID_MP4ALS, 0x40), /* 14496-3 ALS */
    (AV_CODEC_ID_MPEG2VIDEO, 0x61), /* MPEG-2 Main */
    (AV_CODEC_ID_MPEG2VIDEO, 0x60), /* MPEG-2 Simple */
    (AV_CODEC_ID_MPEG2VIDEO, 0x62), /* MPEG-2 SNR */
    (AV_CODEC_ID_MPEG2VIDEO, 0x63), /* MPEG-2 Spatial */
    (AV_CODEC_ID_MPEG2VIDEO, 0x64), /* MPEG-2 High */
    (AV_CODEC_ID_MPEG2VIDEO, 0x65), /* MPEG-2 422 */
    (AV_CODEC_ID_AAC, 0x66), /* MPEG-2 AAC Main */
    (AV_CODEC_ID_AAC, 0x67), /* MPEG-2 AAC Low */
    (AV_CODEC_ID_AAC, 0x68), /* MPEG-2 AAC SSR */
    (AV_CODEC_ID_MP3, 0x69), /* 13818-3 */
    (AV_CODEC_ID_MP2, 0x69), /* 11172-3 */
    (AV_CODEC_ID_MPEG1VIDEO, 0x6A), /* 11172-2 */
    (AV_CODEC_ID_MP3, 0x6B), /* 11172-3 */
    (AV_CODEC_ID_MJPEG, 0x6C), /* 10918-1 */
    (AV_CODEC_ID_PNG, 0x6D),
    (AV_CODEC_ID_JPEG2000, 0x6E), /* 15444-1 */
    (AV_CODEC_ID_VC1, 0xA3),
    (AV_CODEC_ID_DIRAC, 0xA4),
    (AV_CODEC_ID_AC3, 0xA5),
    (AV_CODEC_ID_EAC3, 0xA6),
    (AV_CODEC_ID_DTS, 0xA9), /* mp4ra.org */
    (AV_CODEC_ID_OPUS, 0xAD), /* mp4ra.org */
    (AV_CODEC_ID_VP9, 0xB1), /* mp4ra.org */
    (AV_CODEC_ID_TSCC2, 0xD0), /* nonstandard, camtasia uses this */
    (AV_CODEC_ID_EVRC, 0xD1), /* nonstandard, pvAuthor uses this */
    (AV_CODEC_ID_VORBIS, 0xDD), /* nonstandard, gpac uses this */
    (AV_CODEC_ID_DVD_SUBTITLE, 0xE0), /* nonstandard, see unsupported-embedded-subs-2.mp4 */
    (AV_CODEC_ID_QCELP, 0xE1),
    (AV_CODEC_ID_MPEG4SYSTEMS, 0x01),
    (AV_CODEC_ID_MPEG4SYSTEMS, 0x02),
];

/// `mp4_audio_types[]` (isom.c), first match wins.
const MP4_AUDIO_TYPES: &[(i32, u32)] = &[
    (AV_CODEC_ID_MP3ON4, 29), /* AOT_PS */
    (AV_CODEC_ID_MP3ON4, 32), /* AOT_L1 */
    (AV_CODEC_ID_MP3ON4, 33), /* AOT_L2 */
    (AV_CODEC_ID_MP3ON4, 34), /* AOT_L3 */
    (AV_CODEC_ID_MP4ALS, 36), /* AOT_ALS */
];

/// `ff_codec_get_id`.
fn codec_get_id(tags: &[(i32, u32)], tag: u32) -> i32 {
    for &(id, t) in tags {
        if t == tag {
            return id;
        }
    }
    AV_CODEC_ID_NONE
}

/// `ff_mp4_read_dec_config_descr` (libavformat/isom.c): parse the
/// DecoderConfigDescriptor body in `data` and update `par`.
///
/// Returns 0 on success, `AVERROR_INVALIDDATA` (or the error from the
/// AudioSpecificConfig parser) on failure.
pub(super) fn ff_mp4_read_dec_config_descr(par: &mut AVCodecParameters, data: &[u8]) -> i32 {
    let mut pb = Pb::new(data);
    let object_type_id = pb.r8();
    pb.r8(); // stream type
    pb.rb24(); // buffer size db
    pb.rb32(); // rc_max_rate

    par.bit_rate = i64::from(pb.rb32()); // avg bitrate

    let codec_id = codec_get_id(MP4_OBJ_TYPE, u32::from(object_type_id));
    if codec_id != AV_CODEC_ID_NONE {
        par.codec_id = codec_id;
    }

    let (tag, len) = pb.read_descr();
    if tag == MP4_DEC_SPECIFIC_DESCR_TAG {
        /* As per 14496-3:2009 9.D.2.2, No decSpecificInfo is defined
         * for MPEG-1 Audio or MPEG-2 Audio; MPEG-2 AAC excluded. */
        if object_type_id == 0x69 || object_type_id == 0x6b {
            return 0;
        }
        if len == 0 || len > (1 << 30) {
            return AVERROR_INVALIDDATA;
        }
        // ff_get_extradata(logctx, st->codecpar, pb, len)
        if pb.remaining() < len {
            par.extradata.clear();
            return AVERROR_INVALIDDATA;
        }
        let start = pb.pos;
        pb.pos += len;
        par.extradata = pb.data[start..start + len].to_vec();

        if par.codec_id == AV_CODEC_ID_AAC {
            let mut cfg = Mpeg4AudioConfig::default();
            let ret = mpeg4audio_get_config2(&mut cfg, &par.extradata, true);
            if ret < 0 {
                return ret;
            }
            if cfg.channels != par.ch_layout.nb_channels {
                // av_channel_layout_uninit(); ch_layout.order = UNSPEC;
                // ch_layout.nb_channels = cfg.channels;
                par.ch_layout = ChannelLayout {
                    mask: 0,
                    nb_channels: cfg.channels,
                };
            }
            if cfg.object_type == AOT_PS && cfg.sampling_index < 3 {
                // old mp3on4
                par.sample_rate = MPA_FREQ_TAB[cfg.sampling_index as usize];
            } else if cfg.ext_sample_rate != 0 {
                par.sample_rate = cfg.ext_sample_rate;
            } else {
                par.sample_rate = cfg.sample_rate;
            }
            match cfg.object_type {
                AOT_AAC_MAIN
                | AOT_AAC_LC
                | AOT_AAC_SSR
                | AOT_AAC_LTP
                | AOT_ER_AAC_LC
                | AOT_ER_AAC_LD
                | AOT_ER_AAC_ELD
                | AOT_USAC => {
                    par.frame_size = cfg.frame_length;
                }
                _ => {}
            }
            let audio_codec = codec_get_id(MP4_AUDIO_TYPES, cfg.object_type as u32);
            par.codec_id = if audio_codec != AV_CODEC_ID_NONE {
                audio_codec
            } else {
                AV_CODEC_ID_AAC
            };
        }
    }
    0
}
