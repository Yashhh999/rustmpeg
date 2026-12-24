//! IEC 61937 (S/PDIF) payload probing and packet reading.
//!
//! Literal port of `libavformat/spdifdec.c`, `libavformat/spdif.h` and
//! `libavformat/spdif.c` (FFmpeg release/9.1), plus the ADTS header subset
//! used by `spdif_get_offset_and_codec`:
//! `libavcodec/adts_header.c` (`ff_adts_header_parse`) and
//! `libavcodec/adts_parser.c` (`av_adts_header_parse`).
//!
//! `wavdec.c` wires it through `set_spdif` (when the WAV codec tag is 1,
//! probe the first 64 KiB of the data chunk; on a probe score above
//! `AVPROBE_SCORE_EXTENSION` adopt the detected codec and route
//! `wav_read_packet` to [`ff_spdif_read_packet`]).
//!
//! # Documented limits
//!
//! * `avpriv_request_sample` / `avpriv_report_missing_feature` /
//!   `av_log` calls have no local logging receiver and are omitted; the
//!   control flow (error codes, returns) is identical.
//! * `need_parsing` (`AVSTREAM_PARSE_FULL` for EAC3, `AVSTREAM_PARSE_HEADERS`
//!   otherwise) is generic-layer state not modelled by the local `AVStream`.
//! * The WAV demuxer already created stream 0, so the `if (!s->nb_streams)`
//!   stream-creation branch in `ff_spdif_read_packet` is kept for the
//!   standalone-function case but is not reached from `WavDemuxer`.

// Bit-exact C port: the integer casts mirror the C conversions.
#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::mpeg4audio::FF_MPEG4AUDIO_SAMPLE_RATES;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::AVFormatContext;
use rustmpeg_format_core::format::{AVPROBE_SCORE_EXTENSION, AVPROBE_SCORE_MAX};
use rustmpeg_util::{AVERROR_EOF, AVERROR_PATCHWELCOME, AVPacket, AV_NOPTS_VALUE};

/// `SYNCWORD1` (spdif.h).
pub const SYNCWORD1: u16 = 0xF872;
/// `SYNCWORD2` (spdif.h).
pub const SYNCWORD2: u16 = 0x4E1F;
/// `BURST_HEADER_SIZE` (spdif.h).
pub const BURST_HEADER_SIZE: i32 = 0x8;
/// `SPDIF_MAX_OFFSET` (spdifdec.c): largest offset between bursts handled,
/// i.e. AAC with samples = 4096.
pub const SPDIF_MAX_OFFSET: i32 = 16384;
/// `AC3_FRAME_SIZE` (ac3defs.h): `AC3_MAX_BLOCKS * 256`.
pub const AC3_FRAME_SIZE: i32 = 6 * 256;
/// `AV_AAC_ADTS_HEADER_SIZE` (adts_parser.h).
pub const AV_AAC_ADTS_HEADER_SIZE: usize = 7;

/// `enum IEC61937DataType` (spdif.h).
pub mod iec61937_data_type {
    pub const AC3: i32 = 0x01;
    pub const MPEG1_LAYER1: i32 = 0x04;
    pub const MPEG1_LAYER23: i32 = 0x05;
    pub const MPEG2_EXT: i32 = 0x06;
    pub const MPEG2_AAC: i32 = 0x07;
    pub const MPEG2_LAYER1_LSF: i32 = 0x08;
    pub const MPEG2_LAYER2_LSF: i32 = 0x09;
    pub const MPEG2_LAYER3_LSF: i32 = 0x0A;
    pub const DTS1: i32 = 0x0B;
    pub const DTS2: i32 = 0x0C;
    pub const DTS3: i32 = 0x0D;
    pub const ATRAC: i32 = 0x0E;
    pub const ATRAC3: i32 = 0x0F;
    pub const ATRACX: i32 = 0x10;
    pub const DTSHD: i32 = 0x11;
    pub const WMAPRO: i32 = 0x12;
    pub const MPEG2_AAC_LSF_2048: i32 = 0x13;
    pub const MPEG2_AAC_LSF_4096: i32 = 0x13 | 0x20;
    pub const EAC3: i32 = 0x15;
    pub const TRUEHD: i32 = 0x16;
    pub const MAX_ENUM: i32 = 0xFFFF;
}

/// `spdif_mpeg_pkt_offset[2][3]` (spdif.h).
pub const SPDIF_MPEG_PKT_OFFSET: [[i32; 3]; 2] = [
    // LAYER1  LAYER2  LAYER3
    [3072, 9216, 4608], // MPEG-2 LSF
    [1536, 4608, 4608], // MPEG-1
];

// ---------------------------------------------------------------------------
// ADTS header parser (libavcodec/adts_header.c, adts_parser.c, adts_header.h)
// ---------------------------------------------------------------------------

/// `AACParseError` values (adts_header.h).
pub const AAC_PARSE_ERROR_SYNC: i32 = -0x0103_0c0a;
pub const AAC_PARSE_ERROR_SAMPLE_RATE: i32 = -0x0303_0c0a;
pub const AAC_PARSE_ERROR_FRAME_SIZE: i32 = -0x0403_0c0a;

/// `AACADTSHeaderInfo` (adts_header.h).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AACADTSHeaderInfo {
    pub sample_rate: u32,
    pub samples: u32,
    pub bit_rate: u32,
    pub crc_absent: u8,
    pub object_type: u8,
    pub sampling_index: u8,
    pub chan_config: u8,
    pub num_aac_frames: u8,
    pub frame_length: u32,
}

/// Minimal MSB-first bit reader matching the `get_bits()` sequence used by
/// `ff_adts_header_parse` (the header is exactly 56 bits in a 7-byte buffer).
struct AdtsBits<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> AdtsBits<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    /// `get_bits(gbc, n)` for `n <= 13`.
    fn get_bits(&mut self, n: usize) -> u32 {
        let mut v: u32 = 0;
        for _ in 0..n {
            let byte = self.buf.get(self.pos >> 3).copied().unwrap_or(0);
            let bit = (u32::from(byte) >> (7 - (self.pos & 7))) & 1;
            v = (v << 1) | bit;
            self.pos += 1;
        }
        v
    }

    fn skip(&mut self, n: usize) {
        self.pos += n;
    }
}

/// `ff_adts_header_parse()` (adts_header.c) over the first 7 bytes of `buf`.
/// Returns the frame length (`size`) on success or an `AAC_PARSE_ERROR_*`
/// value.
pub fn ff_adts_header_parse(buf: &[u8], hdr: &mut AACADTSHeaderInfo) -> i32 {
    *hdr = AACADTSHeaderInfo::default();
    let mut gbc = AdtsBits::new(buf);

    if gbc.get_bits(12) != 0xfff {
        return AAC_PARSE_ERROR_SYNC;
    }

    gbc.skip(1); /* id */
    gbc.skip(2); /* layer */
    let crc_abs = gbc.get_bits(1); /* protection_absent */
    let aot = gbc.get_bits(2); /* profile_objecttype */
    let sr = gbc.get_bits(4); /* sample_frequency_index */
    let sample_rate = FF_MPEG4AUDIO_SAMPLE_RATES[sr as usize];
    if sample_rate == 0 {
        return AAC_PARSE_ERROR_SAMPLE_RATE;
    }
    gbc.skip(1); /* private_bit */
    let ch = gbc.get_bits(3); /* channel_configuration */

    gbc.skip(1); /* original/copy */
    gbc.skip(1); /* home */

    /* adts_variable_header */
    gbc.skip(1); /* copyright_identification_bit */
    gbc.skip(1); /* copyright_identification_start */
    let size = gbc.get_bits(13); /* aac_frame_length */
    if size < AV_AAC_ADTS_HEADER_SIZE as u32 {
        return AAC_PARSE_ERROR_FRAME_SIZE;
    }

    gbc.skip(11); /* adts_buffer_fullness */
    let rdb = gbc.get_bits(2); /* number_of_raw_data_blocks_in_frame */

    hdr.object_type = (aot + 1) as u8;
    hdr.chan_config = ch as u8;
    hdr.crc_absent = crc_abs as u8;
    hdr.num_aac_frames = (rdb + 1) as u8;
    hdr.sampling_index = sr as u8;
    hdr.sample_rate = sample_rate as u32;
    hdr.samples = (rdb + 1) * 1024;
    hdr.bit_rate = size * 8 * hdr.sample_rate / hdr.samples;
    hdr.frame_length = size;

    size as i32
}

/// `ff_adts_header_parse_buf()` (adts_header.c).
pub fn ff_adts_header_parse_buf(buf: &[u8], hdr: &mut AACADTSHeaderInfo) -> i32 {
    ff_adts_header_parse(buf, hdr)
}

/// `av_adts_header_parse()` (adts_parser.c): returns 0 on success and
/// writes the sample count and AAC frame count.
pub fn av_adts_header_parse(buf: &[u8], samples: &mut u32, frames: &mut u8) -> i32 {
    if buf.len() < AV_AAC_ADTS_HEADER_SIZE {
        // C reads AV_AAC_ADTS_HEADER_SIZE bytes unconditionally from `buf`;
        // the slice length is checked here instead of reading out of bounds.
        return -22; // AVERROR(EINVAL)
    }
    let mut hdr = AACADTSHeaderInfo::default();
    let err = ff_adts_header_parse_buf(buf, &mut hdr);
    if err < 0 {
        return err;
    }
    *samples = hdr.samples;
    *frames = hdr.num_aac_frames;
    0
}

// ---------------------------------------------------------------------------
// spdifdec.c
// ---------------------------------------------------------------------------

/// `spdif_get_offset_and_codec()`: computes the byte offset to the next burst
/// and the codec id for an IEC 61937 `data_type`. Returns 0 or an error.
pub fn spdif_get_offset_and_codec(
    data_type: i32,
    buf: &[u8],
    offset: &mut i32,
    codec: &mut i32,
) -> i32 {
    use iec61937_data_type as dt;
    match data_type & 0xff {
        dt::AC3 => {
            *offset = AC3_FRAME_SIZE << 2;
            *codec = AV_CODEC_ID_AC3;
        }
        dt::MPEG1_LAYER1 => {
            *offset = SPDIF_MPEG_PKT_OFFSET[1][0];
            *codec = AV_CODEC_ID_MP1;
        }
        dt::MPEG1_LAYER23 => {
            *offset = SPDIF_MPEG_PKT_OFFSET[1][0];
            *codec = AV_CODEC_ID_MP3;
        }
        dt::MPEG2_EXT => {
            *offset = 4608;
            *codec = AV_CODEC_ID_MP3;
        }
        dt::MPEG2_AAC => {
            let mut samples: u32 = 0;
            let mut frames: u8 = 0;
            let ret = av_adts_header_parse(buf, &mut samples, &mut frames);
            if ret < 0 {
                // "Invalid AAC packet in IEC 61937"
                return ret;
            }
            *offset = (samples << 2) as i32;
            *codec = AV_CODEC_ID_AAC;
        }
        dt::MPEG2_LAYER1_LSF => {
            *offset = SPDIF_MPEG_PKT_OFFSET[0][0];
            *codec = AV_CODEC_ID_MP1;
        }
        dt::MPEG2_LAYER2_LSF => {
            *offset = SPDIF_MPEG_PKT_OFFSET[0][1];
            *codec = AV_CODEC_ID_MP2;
        }
        dt::MPEG2_LAYER3_LSF => {
            *offset = SPDIF_MPEG_PKT_OFFSET[0][2];
            *codec = AV_CODEC_ID_MP3;
        }
        dt::DTS1 => {
            *offset = 2048;
            *codec = AV_CODEC_ID_DTS;
        }
        dt::DTS2 => {
            *offset = 4096;
            *codec = AV_CODEC_ID_DTS;
        }
        dt::DTS3 => {
            *offset = 8192;
            *codec = AV_CODEC_ID_DTS;
        }
        dt::EAC3 => {
            *offset = 24576;
            *codec = AV_CODEC_ID_EAC3;
        }
        _ => {
            // avpriv_request_sample(s, "Data type 0x%04x in IEC 61937", data_type)
            return AVERROR_PATCHWELCOME;
        }
    }
    0
}

/// `(AV_BSWAP16C(SYNCWORD1) << 16 | AV_BSWAP16C(SYNCWORD2))`: the 32-bit
/// state value built from the four bytes `72 f8 1f 4e`.
const SYNC_STATE: u32 = ((SYNCWORD1.swap_bytes() as u32) << 16) | SYNCWORD2.swap_bytes() as u32;

/// `ff_spdif_probe()` (spdifdec.c): probes `p_buf` for IEC 61937 bursts and
/// stores the detected codec id in `codec`. Returns an `AVPROBE_SCORE_*`
/// value (0, `AVPROBE_SCORE_EXTENSION / 4`, `AVPROBE_SCORE_EXTENSION` or
/// `AVPROBE_SCORE_MAX`).
pub fn ff_spdif_probe(p_buf: &[u8], codec: &mut i32) -> i32 {
    let buf_size = p_buf.len() as i64;
    let mut probe_end: i64 =
        i64::from(2 * SPDIF_MAX_OFFSET).min(buf_size.wrapping_sub(1));
    let mut expected_code: i64 = 7;
    let mut state: u32 = 0;
    let mut sync_codes: i32 = 0;
    let mut consecutive_codes: i32 = 0;
    let mut buf: i64 = 0;

    while buf < probe_end {
        state = (state << 8) | u32::from(p_buf[buf as usize]);

        if state == SYNC_STATE && p_buf[(buf + 1) as usize] < 0x37 {
            sync_codes += 1;

            if buf == expected_code {
                consecutive_codes += 1;
                if consecutive_codes >= 2 {
                    return AVPROBE_SCORE_MAX;
                }
            } else {
                consecutive_codes = 0;
            }

            /* spdif_get_offset_and_codec() parses AV_AAC_ADTS_HEADER_SIZE
             * bytes starting at buf[5] (the payload after the 4 byte sync and
             * the Pc/Pd burst header), so that many bytes must be available. */
            if buf + 5 + AV_AAC_ADTS_HEADER_SIZE as i64 > buf_size {
                break;
            }

            /* continue probing to find more sync codes */
            probe_end = (buf + i64::from(SPDIF_MAX_OFFSET)).min(buf_size - 1);

            /* skip directly to the next sync code */
            let data_type = (i32::from(p_buf[(buf + 2) as usize]) << 8)
                | i32::from(p_buf[(buf + 1) as usize]);
            let mut offset: i32 = 0;
            if spdif_get_offset_and_codec(data_type, &p_buf[(buf + 5) as usize..], &mut offset, codec)
                == 0
            {
                if buf + i64::from(offset) >= buf_size {
                    break;
                }
                expected_code = buf + i64::from(offset);
                buf = expected_code - 7;
            }
        }
        buf += 1;
    }

    if sync_codes == 0 {
        return 0;
    }

    if sync_codes >= 6 {
        /* good amount of sync codes but with unexpected offsets */
        return AVPROBE_SCORE_EXTENSION;
    }

    /* some sync codes were found */
    AVPROBE_SCORE_EXTENSION / 4
}

/// `spdif_get_pkt_size_bits()` (spdifdec.c).
pub fn spdif_get_pkt_size_bits(type_: i32, code: i32) -> i32 {
    match type_ & 0xff {
        iec61937_data_type::EAC3 => code << 3,
        _ => code,
    }
}

/// `ff_spdif_bswap_buf16()` (spdif.c): byte-swap each 16-bit word in place.
pub fn ff_spdif_bswap_buf16(buf: &mut [u8], w: usize) {
    let mut i = 0;
    while i + 8 <= w {
        for j in i..i + 8 {
            buf.swap(2 * j, 2 * j + 1);
        }
        i += 8;
    }
    while i < w {
        buf.swap(2 * i, 2 * i + 1);
        i += 1;
    }
}

/// `avio_read()` fill semantics over the local `AvioRead` trait: read until
/// `buf` is full or EOF/error. Returns the number of bytes read.
fn avio_read_fill(io: &mut dyn AvioRead, buf: &mut [u8]) -> usize {
    let mut total = 0usize;
    while total < buf.len() {
        match io.avio_read(&mut buf[total..]) {
            Ok(0) => break,
            Ok(n) => total += n,
            Err(_) => break,
        }
    }
    total
}

/// `ff_spdif_read_packet()` (spdifdec.c): scan for the IEC 61937 sync word,
/// read the burst header and payload, byte-swap the payload, validate the
/// data type, skip the padding to the next burst, and create the stream on
/// the first packet (when the context has none).
pub fn ff_spdif_read_packet(
    ctx: &mut AVFormatContext,
    io: &mut dyn AvioRead,
) -> Result<AVPacket, i32> {
    let mut state: u32 = 0;

    while state != SYNC_STATE {
        let mut b = [0u8; 1];
        let n = match io.avio_read(&mut b) {
            Ok(n) => n,
            Err(e) => return Err(e),
        };
        if n != 1 {
            return Err(AVERROR_EOF);
        }
        state = (state << 8) | u32::from(b[0]);
    }

    // data_type = avio_rl16(pb); pkt_size_bits = spdif_get_pkt_size_bits(data_type, avio_rl16(pb));
    let mut hdr = [0u8; 4];
    let n = avio_read_fill(io, &mut hdr);
    if n < 4 {
        // avio_rl16() returns 0 at EOF; the original reads the remaining bytes
        // as zero without an error.
        for byte in &mut hdr[n..] {
            *byte = 0;
        }
    }
    let data_type = i32::from(u16::from_le_bytes([hdr[0], hdr[1]]));
    let code = i32::from(u16::from_le_bytes([hdr[2], hdr[3]]));
    let pkt_size_bits = spdif_get_pkt_size_bits(data_type, code);

    // if (pkt_size_bits % 16) avpriv_request_sample(s, "Packet not ending at a 16-bit boundary");
    let pkt_size = (((pkt_size_bits + 15) & !15) >> 3) as usize;

    let pos = io.avio_tell() - i64::from(BURST_HEADER_SIZE);

    let mut data = vec![0u8; pkt_size];
    let got = avio_read_fill(io, &mut data);
    if got < pkt_size {
        return Err(AVERROR_EOF);
    }

    ff_spdif_bswap_buf16(&mut data, pkt_size >> 1);

    let mut offset: i32 = 0;
    let mut codec_id: i32 = 0;
    let ret = spdif_get_offset_and_codec(data_type, &data, &mut offset, &mut codec_id);
    if ret < 0 {
        return Err(ret);
    }

    /* skip over the padding to the beginning of the next frame */
    let skip = i64::from(offset) - i64::from(pkt_size as i32) - i64::from(BURST_HEADER_SIZE);
    let _ = io.avio_seek(skip, 1);

    if ctx.streams.is_empty() {
        /* first packet, create a stream */
        let st = ctx.new_stream();
        st.codecpar.codec_type = rustmpeg_codec_core::codec_id::AVMEDIA_TYPE_AUDIO;
        st.codecpar.codec_id = codec_id;
        // need_parsing = AVSTREAM_PARSE_FULL for EAC3, AVSTREAM_PARSE_HEADERS otherwise
    } else if codec_id != ctx.streams[0].codecpar.codec_id {
        // avpriv_report_missing_feature(s, "Codec change in IEC 61937");
        return Err(AVERROR_PATCHWELCOME);
    }

    if ctx.bit_rate == 0 && ctx.streams[0].codecpar.sample_rate != 0 {
        /* stream bitrate matches 16-bit stereo PCM bitrate for currently
         * supported codecs */
        ctx.bit_rate = 2 * 16i64 * i64::from(ctx.streams[0].codecpar.sample_rate);
    }

    let mut pkt = AVPacket::new(&data);
    pkt.pos = pos;
    pkt.stream_index = 0;
    pkt.time_base = ctx.streams[0].time_base;
    pkt.pts = AV_NOPTS_VALUE;
    pkt.dts = AV_NOPTS_VALUE;
    pkt.duration = 0;
    Ok(pkt)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_format_core::avio::MemoryIo;

    /// Build a minimal valid ADTS header with `size` frame length, 48 kHz,
    /// AAC-LC (profile 1), stereo (ch 2), no CRC, one raw data block.
    fn adts_header(size: u32) -> [u8; 7] {
        // 12 bits sync 0xfff, 1 id, 2 layer, 1 prot_absent=1, 2 profile=1,
        // 4 sr_index=3 (48000), 1 private, 3 chan=2, 1 orig, 1 home,
        // 1 copyright_bit, 1 copyright_start, 13 frame_size, 11 fullness,
        // 2 rdb=0.
        let bits: u64 = (0xfffu64 << 44)
            | (1u64 << 40)
            | (1u64 << 38)
            | (3u64 << 34)
            | (2u64 << 30)
            | (u64::from(size) << 13)
            | (0x7ffu64 << 2);
        let b = bits.to_be_bytes();
        [b[1], b[2], b[3], b[4], b[5], b[6], b[7]]
    }

    #[test]
    fn adts_header_parses_samples_and_frames() {
        let hdr_bytes = adts_header(128);
        let mut hdr = AACADTSHeaderInfo::default();
        assert_eq!(ff_adts_header_parse(&hdr_bytes, &mut hdr), 128);
        assert_eq!(hdr.sample_rate, 48000);
        assert_eq!(hdr.sampling_index, 3);
        assert_eq!(hdr.chan_config, 2);
        assert_eq!(hdr.object_type, 2);
        assert_eq!(hdr.num_aac_frames, 1);
        assert_eq!(hdr.samples, 1024);
        assert_eq!(hdr.frame_length, 128);
        assert_eq!(hdr.bit_rate, 128 * 8 * 48000 / 1024);

        let mut samples = 0u32;
        let mut frames = 0u8;
        assert_eq!(av_adts_header_parse(&hdr_bytes, &mut samples, &mut frames), 0);
        assert_eq!((samples, frames), (1024, 1));

        // rdb = 3 -> 4 frames, 4096 samples
        let mut b = adts_header(128);
        b[6] |= 0x03;
        assert_eq!(av_adts_header_parse(&b, &mut samples, &mut frames), 0);
        assert_eq!((samples, frames), (4096, 4));
    }

    #[test]
    fn adts_header_errors() {
        let mut hdr = AACADTSHeaderInfo::default();
        let mut bad = adts_header(128);
        bad[0] = 0;
        assert_eq!(ff_adts_header_parse(&bad, &mut hdr), AAC_PARSE_ERROR_SYNC);
        let mut bad = adts_header(128);
        // sr_index = 13 (0 Hz in the padded table)
        bad[2] = (bad[2] & 0xc3) | (13 << 2);
        assert_eq!(
            ff_adts_header_parse(&bad, &mut hdr),
            AAC_PARSE_ERROR_SAMPLE_RATE
        );
        let bad = adts_header(6);
        assert_eq!(
            ff_adts_header_parse(&bad, &mut hdr),
            AAC_PARSE_ERROR_FRAME_SIZE
        );
        let mut samples = 0u32;
        let mut frames = 0u8;
        assert_eq!(av_adts_header_parse(&[0u8; 3], &mut samples, &mut frames), -22);
    }

    #[test]
    fn offset_and_codec_table() {
        for (dt, off, cid) in [
            (iec61937_data_type::AC3, 6144, AV_CODEC_ID_AC3),
            (iec61937_data_type::MPEG1_LAYER1, 1536, AV_CODEC_ID_MP1),
            (iec61937_data_type::MPEG1_LAYER23, 1536, AV_CODEC_ID_MP3),
            (iec61937_data_type::MPEG2_EXT, 4608, AV_CODEC_ID_MP3),
            (iec61937_data_type::MPEG2_LAYER1_LSF, 3072, AV_CODEC_ID_MP1),
            (iec61937_data_type::MPEG2_LAYER2_LSF, 9216, AV_CODEC_ID_MP2),
            (iec61937_data_type::MPEG2_LAYER3_LSF, 4608, AV_CODEC_ID_MP3),
            (iec61937_data_type::DTS1, 2048, AV_CODEC_ID_DTS),
            (iec61937_data_type::DTS2, 4096, AV_CODEC_ID_DTS),
            (iec61937_data_type::DTS3, 8192, AV_CODEC_ID_DTS),
            (iec61937_data_type::EAC3, 24576, AV_CODEC_ID_EAC3),
        ] {
            let mut offset = 0;
            let mut codec = 0;
            assert_eq!(
                spdif_get_offset_and_codec(dt, &[0u8; 16], &mut offset, &mut codec),
                0
            );
            assert_eq!((offset, codec), (off, cid), "data type {dt:#x}");
        }
        // AAC: offset = samples << 2 = 4096
        let hdr_bytes = adts_header(128);
        let mut offset = 0;
        let mut codec = 0;
        assert_eq!(
            spdif_get_offset_and_codec(
                iec61937_data_type::MPEG2_AAC,
                &hdr_bytes,
                &mut offset,
                &mut codec
            ),
            0
        );
        assert_eq!((offset, codec), (4096, AV_CODEC_ID_AAC));
        // Unknown data type -> AVERROR_PATCHWELCOME
        assert_eq!(
            spdif_get_offset_and_codec(0x02, &[0u8; 16], &mut offset, &mut codec),
            AVERROR_PATCHWELCOME
        );
        // EAC3 sizes are given in bytes -> << 3 bits
        assert_eq!(spdif_get_pkt_size_bits(iec61937_data_type::EAC3, 100), 800);
        assert_eq!(spdif_get_pkt_size_bits(iec61937_data_type::AC3, 100), 100);
    }

    /// A synthetic IEC 61937 AC3 stream with `bursts` bursts, each 6144 bytes
    /// apart: 8-byte header + `payload_len` bytes of payload followed by
    /// padding.
    fn spdif_stream(bursts: usize, payload_len: usize) -> Vec<u8> {
        let mut out = Vec::new();
        for i in 0..bursts {
            let mut burst = vec![0u8; 6144];
            burst[0..4].copy_from_slice(&[0x72, 0xf8, 0x1f, 0x4e]);
            burst[4..6].copy_from_slice(&(iec61937_data_type::AC3 as u16).to_le_bytes());
            let bits = (payload_len * 8) as u16;
            burst[6..8].copy_from_slice(&bits.to_le_bytes());
            for (j, b) in burst[8..8 + payload_len].iter_mut().enumerate() {
                *b = ((i * 31 + j) & 0xff) as u8;
            }
            out.extend_from_slice(&burst);
        }
        out
    }

    #[test]
    fn probe_scores() {
        let mut codec = 0;
        let bytes = spdif_stream(3, 416);
        assert_eq!(ff_spdif_probe(&bytes, &mut codec), AVPROBE_SCORE_MAX);
        assert_eq!(codec, AV_CODEC_ID_AC3);
        // Single sync code -> AVPROBE_SCORE_EXTENSION / 4
        let mut codec = 0;
        assert_eq!(
            ff_spdif_probe(&bytes[..6144], &mut codec),
            AVPROBE_SCORE_EXTENSION / 4
        );
        // No sync code
        let mut codec = 0;
        assert_eq!(ff_spdif_probe(&[0u8; 100], &mut codec), 0);
        assert_eq!(ff_spdif_probe(&[], &mut codec), 0);
    }

    #[test]
    fn read_packet_bswaps_payload_and_skips_padding() {
        let bytes = spdif_stream(3, 416);
        let mut ctx = AVFormatContext::new("spdif");
        let mut io = MemoryIo::from_slice(&bytes);
        let p = ff_spdif_read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.size(), 416);
        assert_eq!(p.pos, 0);
        // payload bytes were swapped in 16-bit pairs
        for j in 0..416 {
            let expected = (j ^ 1) as u8;
            assert_eq!(p.data()[j], expected);
        }
        assert_eq!(ctx.streams.len(), 1);
        assert_eq!(ctx.streams[0].codecpar.codec_id, AV_CODEC_ID_AC3);
        // after skipping the padding the cursor is on the next burst
        assert_eq!(io.avio_tell(), 6144);
        let p2 = ff_spdif_read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p2.pos, 6144);
        assert_eq!(p2.size(), 416);
    }

    #[test]
    fn read_packet_eof_and_codec_change() {
        let mut ctx = AVFormatContext::new("spdif");
        let mut io = MemoryIo::from_slice(&[]);
        assert_eq!(ff_spdif_read_packet(&mut ctx, &mut io).unwrap_err(), AVERROR_EOF);
        // A stream whose stream 0 codec differs from the burst's codec.
        let bytes = spdif_stream(2, 416);
        let mut ctx = AVFormatContext::new("spdif");
        let st = ctx.new_stream();
        st.codecpar.codec_id = AV_CODEC_ID_MP3;
        let mut io = MemoryIo::from_slice(&bytes);
        assert_eq!(
            ff_spdif_read_packet(&mut ctx, &mut io).unwrap_err(),
            AVERROR_PATCHWELCOME
        );
    }
}
