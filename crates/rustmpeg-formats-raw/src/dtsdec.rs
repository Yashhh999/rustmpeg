//! Raw DTS demuxer — port of `libavformat/dtsdec.c` (`ff_dts_demuxer`),
//! FFmpeg release/9.1.
//!
//! The demuxer is the generic raw-audio shell (`ff_raw_audio_read_header` +
//! `ff_raw_read_partial_packet`, `raw_codec_id = AV_CODEC_ID_DTS`,
//! `raw_packet_size` AVOption default 1024); all the substance is in
//! `dts_probe`. The probe scans the input from offset `FFMIN(4096, buf_size)`
//! in steps of two bytes, keeping a rolling 32-bit big-endian `state` window,
//! and classifies every position as
//!
//! * an extension substream (`DCA_SYNCWORD_SUBSTREAM`, DTS-HD EXSS): the
//!   96-bit window at `pos - 2` is bit-read (42-bit skip, wide-header flag,
//!   `hdr_size`, `framesize`), validated for 4-byte alignment / minimum size /
//!   bounds, and accepted only when the CCITT CRC-16 over `buf + 3` of
//!   `hdr_size - 5` bytes is zero. Consecutive accepted EXSS markers decay by
//!   one when they are not exactly `framesize` apart; more than three yields
//!   `AVPROBE_SCORE_EXTENSION + 1`.
//! * a core frame (`DCA_SYNCWORD_CORE_BE/LE`, `..._14B_BE/LE`): the 16 bits
//!   after the sync word pick the marker (0..3), the 18 bytes at `pos - 2`
//!   are normalized by `avpriv_dca_convert_bitstream` (BE/LE pass-through or
//!   byte-swap, 14-bit repacked MSB-first) and validated by
//!   `avpriv_dca_parse_core_frame_header`. The final marker is
//!   `marker + 4 * sr_code` and is counted in `markers[4*16]`.
//!
//! The final score is `AVPROBE_SCORE_EXTENSION + 1` when the EXSS count
//! exceeds three, or when the dominant core marker count exceeds three, the
//! average frame spacing is below 32 KiB, that marker holds more than 3/4 of
//! all hits, and the average absolute difference of little-endian 16-bit
//! words four bytes apart exceeds 600 (audio entropy). Otherwise 0.
//!
//! # Traps reproduced literally
//!
//! * The probe **skips the first 4096 bytes** (`pos` starts at
//!   `FFMIN(4096, p->buf_size)`), so a stream whose frames all live below
//!   offset 4096 scores 0 (ffprobe still opens it via the `.dts` extension
//!   hint). The first candidate is also special: `state` starts at `-1`, so
//!   the first iteration is `0xFFFF_xxxx | be16(pos)` and a sync word exactly
//!   at the start offset is only recognized one iteration later (when
//!   `state` has rolled into the clean 4-byte window `[pos-2, pos+2)`).
//! * `state` is a `uint32_t` rolling `(state << 16) | be16` window; the
//!   shift wraps (`wrapping_shl`).
//! * Reads past `p->buf_size` see the `AV_INPUT_BUFFER_PADDING_SIZE` zero
//!   tail (the second `bytestream_get_be16`, the EXSS 12-byte window and the
//!   18-byte convert window are all zero-filled past the end).
//! * `diff` accumulates `|((int16_t)le16(pos)) - ((int16_t)le16(pos-4))|`
//!   only when at least one of the two words is non-zero; `diffcount` starts
//!   at 1 (so the final division never divides by zero).
//! * `avpriv_dca_parse_core_frame_header` returns `AVERROR_INVALIDDATA`
//!   (not the inner `DCA_PARSE_ERROR_*`) on any validation failure; the probe
//!   only tests `< 0`.
//!
//! # Documented limits
//!
//! * `AVFMT_GENERIC_INDEX`, `extensions = "dts"`, `priv_class`
//!   (`ff_raw_demuxer_class`) and `raw_codec_id` have no field in the local
//!   `InputFormat` trait; `raw_packet_size` is modelled as a public field.
//! * The probe sees the whole input slice; upstream only sees the probe
//!   buffer prefix (`AVProbeData.buf_size`), which the caller controls.
//! * `need_parsing = AVSTREAM_PARSE_FULL_RAW` (set by
//!   `ff_raw_audio_read_header`) is not modelled: the raw demuxer emits
//!   1024-byte chunks and the DTS parser in `demux.c` re-chunks them. Tests
//!   therefore compare with `-fflags noparse`.
//! * `ff_raw_read_partial_packet` uses `avio_read_partial` upstream; the
//!   crate models it with `avio_read` (identical for the seekable
//!   file/memory sources used here), and maps a zero-length read to
//!   `AVERROR_EOF` like the other raw demuxers in this crate.

use rustmpeg_bitstream::{GetBitContext, PutBitContext};
use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_DTS, AVMEDIA_TYPE_AUDIO};
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::crc::{av_crc_with, AvCrcId};
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket};

/// `DCA_CORE_FRAME_HEADER_SIZE` (libavcodec/dca.h).
const DCA_CORE_FRAME_HEADER_SIZE: usize = 18;
/// `AVPROBE_SCORE_EXTENSION` (libavformat/avformat.h).
const AVPROBE_SCORE_EXTENSION: i32 = 50;

/// `DCA_SYNCWORD_CORE_BE` (libavcodec/dca_syncwords.h).
const DCA_SYNCWORD_CORE_BE: u32 = 0x7FFE_8001;
/// `DCA_SYNCWORD_CORE_LE` (libavcodec/dca_syncwords.h).
const DCA_SYNCWORD_CORE_LE: u32 = 0xFE7F_0180;
/// `DCA_SYNCWORD_CORE_14B_BE` (libavcodec/dca_syncwords.h).
const DCA_SYNCWORD_CORE_14B_BE: u32 = 0x1FFF_E800;
/// `DCA_SYNCWORD_CORE_14B_LE` (libavcodec/dca_syncwords.h).
const DCA_SYNCWORD_CORE_14B_LE: u32 = 0xFF1F_00E8;
/// `DCA_SYNCWORD_SUBSTREAM` (libavcodec/dca_syncwords.h).
const DCA_SYNCWORD_SUBSTREAM: u32 = 0x6458_2025;

/// `DCA_PCMBLOCK_SAMPLES` (libavcodec/dca_core.h).
const DCA_PCMBLOCK_SAMPLES: i32 = 32;
/// `DCA_SUBBAND_SAMPLES` (libavcodec/dca_core.h).
const DCA_SUBBAND_SAMPLES: i32 = 8;
/// `DCA_AMODE_COUNT` (libavcodec/dca_core.h).
const DCA_AMODE_COUNT: i32 = 10;
/// `DCA_LFE_FLAG_INVALID` (libavcodec/dca_core.h).
const DCA_LFE_FLAG_INVALID: i32 = 3;

/// `ff_dca_sample_rates[16]` (libavcodec/dca.c).
const DCA_SAMPLE_RATES: [u32; 16] = [
    8000, 16000, 32000, 64000, 128000, 22050, 44100, 88200, 176400, 352800, 12000, 24000, 48000,
    96000, 192000, 384000,
];
/// `ff_dca_bits_per_sample[8]` (libavcodec/dca.c).
const DCA_BITS_PER_SAMPLE: [u8; 8] = [16, 16, 20, 20, 0, 24, 24, 0];

/// `DCA_PARSE_ERROR_*` (libavcodec/dca.h).
mod dca_parse_error {
    pub(crate) const SYNC_WORD: i32 = -1;
    pub(crate) const DEFICIT_SAMPLES: i32 = -2;
    pub(crate) const PCM_BLOCKS: i32 = -3;
    pub(crate) const FRAME_SIZE: i32 = -4;
    pub(crate) const AMODE: i32 = -5;
    pub(crate) const SAMPLE_RATE: i32 = -6;
    pub(crate) const RESERVED_BIT: i32 = -7;
    pub(crate) const LFE_FLAG: i32 = -8;
    pub(crate) const PCM_RES: i32 = -9;
}

/// `DCACoreFrameHeader` (libavcodec/dca.h).
///
/// The probe only reads `sr_code` back, but every field is parsed and stored
/// to keep the validation order of `ff_dca_parse_core_frame_header` exact.
#[derive(Debug, Default, Clone, Copy)]
#[allow(dead_code)]
pub struct DcaCoreFrameHeader {
    pub normal_frame: bool,
    pub deficit_samples: i32,
    pub crc_present: bool,
    pub npcmblocks: i32,
    pub frame_size: i32,
    pub audio_mode: i32,
    pub sr_code: i32,
    pub br_code: i32,
    pub drc_present: bool,
    pub ts_present: bool,
    pub aux_present: bool,
    pub hdcd_master: bool,
    pub ext_audio_type: i32,
    pub ext_audio_present: bool,
    pub sync_ssf: bool,
    pub lfe_present: i32,
    pub predictor_history: bool,
    pub filter_perfect: bool,
    pub encoder_rev: i32,
    pub copy_hist: i32,
    pub pcmr_code: i32,
    pub sumdiff_front: bool,
    pub sumdiff_surround: bool,
    pub dn_code: i32,
}

/// `ff_dca_parse_core_frame_header` (libavcodec/dca.c): bit-read the core
/// frame header from `buf` (big-endian) and validate every field. Returns a
/// `DCA_PARSE_ERROR_*` code on the first failure (fields parsed before the
/// error stay filled in, as in C).
///
/// `avpriv_dca_parse_core_frame_header` wraps this with `init_get_bits8` and
/// maps any failure to `AVERROR_INVALIDDATA`; the probe only tests `< 0`, so
/// the raw error code is returned here.
fn parse_core_frame_header(h: &mut DcaCoreFrameHeader, buf: &[u8]) -> i32 {
    let mut gb = GetBitContext::init_get_bits(buf);

    if gb.get_bits_long(32) != DCA_SYNCWORD_CORE_BE {
        return dca_parse_error::SYNC_WORD;
    }
    h.normal_frame = gb.get_bits1() != 0;
    h.deficit_samples = gb.get_bits(5) as i32 + 1;
    if h.deficit_samples != DCA_PCMBLOCK_SAMPLES {
        return dca_parse_error::DEFICIT_SAMPLES;
    }
    h.crc_present = gb.get_bits1() != 0;
    h.npcmblocks = gb.get_bits(7) as i32 + 1;
    if h.npcmblocks & (DCA_SUBBAND_SAMPLES - 1) != 0 {
        return dca_parse_error::PCM_BLOCKS;
    }
    h.frame_size = gb.get_bits(14) as i32 + 1;
    if h.frame_size < 96 {
        return dca_parse_error::FRAME_SIZE;
    }
    h.audio_mode = gb.get_bits(6) as i32;
    if h.audio_mode >= DCA_AMODE_COUNT {
        return dca_parse_error::AMODE;
    }
    h.sr_code = gb.get_bits(4) as i32;
    if DCA_SAMPLE_RATES[h.sr_code as usize] == 0 {
        return dca_parse_error::SAMPLE_RATE;
    }
    h.br_code = gb.get_bits(5) as i32;
    if gb.get_bits1() != 0 {
        return dca_parse_error::RESERVED_BIT;
    }
    h.drc_present = gb.get_bits1() != 0;
    h.ts_present = gb.get_bits1() != 0;
    h.aux_present = gb.get_bits1() != 0;
    h.hdcd_master = gb.get_bits1() != 0;
    h.ext_audio_type = gb.get_bits(3) as i32;
    h.ext_audio_present = gb.get_bits1() != 0;
    h.sync_ssf = gb.get_bits1() != 0;
    h.lfe_present = gb.get_bits(2) as i32;
    if h.lfe_present == DCA_LFE_FLAG_INVALID {
        return dca_parse_error::LFE_FLAG;
    }
    h.predictor_history = gb.get_bits1() != 0;
    if h.crc_present {
        gb.skip_bits(16);
    }
    h.filter_perfect = gb.get_bits1() != 0;
    h.encoder_rev = gb.get_bits(4) as i32;
    h.copy_hist = gb.get_bits(2) as i32;
    h.pcmr_code = gb.get_bits(3) as i32;
    if DCA_BITS_PER_SAMPLE[h.pcmr_code as usize] == 0 {
        return dca_parse_error::PCM_RES;
    }
    h.sumdiff_front = gb.get_bits1() != 0;
    h.sumdiff_surround = gb.get_bits1() != 0;
    h.dn_code = gb.get_bits(4) as i32;
    0
}

/// `avpriv_dca_parse_core_frame_header` (libavcodec/dca.c): `init_get_bits8`
/// over `buf` then `ff_dca_parse_core_frame_header`, mapping failure to
/// `AVERROR_INVALIDDATA`.
fn avpriv_dca_parse_core_frame_header(h: &mut DcaCoreFrameHeader, buf: &[u8]) -> i32 {
    if parse_core_frame_header(h, buf) < 0 {
        AVERROR_INVALIDDATA
    } else {
        0
    }
}

/// `avpriv_dca_convert_bitstream` (libavcodec/dca.c): normalize the four core
/// sync-word variants to big-endian 16-bit core framing.
///
/// `src` is the 18-byte window at the sync word (zero-padded past the input),
/// `dst` receives at most `max_size` bytes. Returns the number of bytes
/// written, or `AVERROR_INVALIDDATA` for an unknown sync word.
fn avpriv_dca_convert_bitstream(src: &[u8], max_size: usize, dst: &mut [u8]) -> i32 {
    // if ((unsigned) src_size > (unsigned) max_size) src_size = max_size;
    let src_size = src.len().min(max_size);
    let mrk = u32::from_be_bytes([
        src.get(0).copied().unwrap_or(0),
        src.get(1).copied().unwrap_or(0),
        src.get(2).copied().unwrap_or(0),
        src.get(3).copied().unwrap_or(0),
    ]);
    match mrk {
        DCA_SYNCWORD_CORE_BE | DCA_SYNCWORD_SUBSTREAM => {
            // memcpy(dst, src, src_size);
            dst[..src_size].copy_from_slice(&src[..src_size]);
            src_size as i32
        }
        DCA_SYNCWORD_CORE_LE => {
            // for (i = 0; i < (src_size + 1) >> 1; i++) AV_WB16(dst, AV_RL16(src));
            let words = (src_size + 1) >> 1;
            for i in 0..words {
                let lo = src.get(2 * i).copied().unwrap_or(0);
                let hi = src.get(2 * i + 1).copied().unwrap_or(0);
                // AV_RL16(src) = lo | hi<<8 ; AV_WB16 writes hi then lo.
                dst[2 * i] = hi;
                if 2 * i + 1 < dst.len() {
                    dst[2 * i + 1] = lo;
                }
            }
            src_size as i32
        }
        DCA_SYNCWORD_CORE_14B_BE | DCA_SYNCWORD_CORE_14B_LE => {
            // Pack 14-bit words MSB-first; 9 words -> 126 bits -> 16 bytes.
            let mut pb = PutBitContext::new();
            let be = mrk == DCA_SYNCWORD_CORE_14B_BE;
            let words = (src_size + 1) >> 1;
            for i in 0..words {
                let a = src.get(2 * i).copied().unwrap_or(0);
                let b = src.get(2 * i + 1).copied().unwrap_or(0);
                let w = if be {
                    u16::from_be_bytes([a, b])
                } else {
                    u16::from_le_bytes([a, b])
                };
                pb.put_bits(14, u64::from(w & 0x3FFF));
            }
            pb.flush_put_bits();
            let out = pb.output();
            let len = out.len().min(dst.len());
            dst[..len].copy_from_slice(&out[..len]);
            out.len() as i32
        }
        _ => AVERROR_INVALIDDATA,
    }
}

/// `dts_probe` (libavformat/dtsdec.c).
///
/// `data` is the `AVProbeData` buffer; reads past its end see the
/// `AV_INPUT_BUFFER_PADDING_SIZE` zero tail.
#[must_use]
pub fn dts_probe(data: &[u8]) -> i32 {
    let buf_size = data.len();

    // bytestream_get_be16 / AV_RL16 with zero-fill past the end.
    let be16 = |off: usize| -> u32 {
        let a = data.get(off).copied().unwrap_or(0);
        let b = data.get(off + 1).copied().unwrap_or(0);
        (u32::from(a) << 8) | u32::from(b)
    };
    let rl16 = |off: usize| -> u32 {
        let a = data.get(off).copied().unwrap_or(0);
        let b = data.get(off + 1).copied().unwrap_or(0);
        u32::from(a) | (u32::from(b) << 8)
    };

    let mut state: u32 = u32::MAX; // uint32_t state = -1;
    let mut markers = [0i32; 4 * 16];
    let mut exss_markers: i32 = 0;
    let mut exss_nextpos: i64 = 0;
    let mut diff: i64 = 0;
    let mut diffcount: i64 = 1;

    // for (pos = FFMIN(4096, p->buf_size); pos < p->buf_size - 2; pos += 2)
    let mut pos: i64 = (4096i64).min(buf_size as i64);
    let end: i64 = buf_size as i64 - 2;
    while pos < end {
        let pos_usize = pos as usize;

        // bufp = buf = p->buf + pos; state = (state << 16) | be16(&bufp);
        state = state.wrapping_shl(16) | be16(pos_usize);

        if pos >= 4 {
            let a = rl16(pos_usize);
            let b = rl16(pos_usize - 4);
            if a != 0 || b != 0 {
                let sa = a as u16 as i16 as i32;
                let sb = b as u16 as i16 as i32;
                diff += i64::from((sa - sb).unsigned_abs());
                diffcount += 1;
            }
        }

        // extension substream (EXSS)
        if state == DCA_SYNCWORD_SUBSTREAM {
            if pos < exss_nextpos {
                pos += 2;
                continue;
            }

            // init_get_bits(&gb, buf - 2, 96): 12-byte window at pos - 2.
            let mut window = [0u8; 12];
            for (k, slot) in window.iter_mut().enumerate() {
                *slot = data.get(pos_usize - 2 + k).copied().unwrap_or(0);
            }
            let mut gb = GetBitContext::init_get_bits(&window);
            gb.skip_bits_long(42);

            let wide_hdr = gb.get_bits1();
            let hdr_size = gb.get_bits(8 + 4 * wide_hdr as i32) as i32 + 1;
            let framesize = gb.get_bits(16 + 4 * wide_hdr as i32) as i32 + 1;
            if hdr_size & 3 != 0 || framesize & 3 != 0 {
                pos += 2;
                continue;
            }
            if hdr_size < 16 || framesize < hdr_size {
                pos += 2;
                continue;
            }
            if pos - 2 + i64::from(hdr_size) > buf_size as i64 {
                pos += 2;
                continue;
            }
            // av_crc(AV_CRC_16_CCITT, 0xffff, buf + 3, hdr_size - 5)
            let crc_start = pos_usize + 3;
            let crc_len = (hdr_size - 5) as usize;
            let crc = av_crc_with(AvCrcId::Crc16Ccitt, 0xffff, &data[crc_start..crc_start + crc_len]);
            if crc != 0 {
                pos += 2;
                continue;
            }

            if pos == exss_nextpos {
                exss_markers += 1;
            } else {
                exss_markers = std::cmp::max(1, exss_markers - 1);
            }
            exss_nextpos = pos + i64::from(framesize);
            pos += 2;
            continue;
        }

        // regular bitstream: bufp now points at pos + 2.
        let next = be16(pos_usize + 2);
        let marker: i32;
        if state == DCA_SYNCWORD_CORE_BE && (next & 0xFC00) == 0xFC00 {
            marker = 0;
        } else if state == DCA_SYNCWORD_CORE_LE && (next & 0x00FC) == 0x00FC {
            marker = 1;
        } else if state == DCA_SYNCWORD_CORE_14B_BE && (next & 0xFFF0) == 0x07F0 {
            marker = 2;
        } else if state == DCA_SYNCWORD_CORE_14B_LE && (next & 0xF0FF) == 0xF007 {
            marker = 3;
        } else {
            pos += 2;
            continue;
        }

        // avpriv_dca_convert_bitstream(buf - 2, 18, hdr, 18)
        let src_off = pos_usize - 2;
        let mut src = [0u8; DCA_CORE_FRAME_HEADER_SIZE];
        for (k, slot) in src.iter_mut().enumerate() {
            *slot = data.get(src_off + k).copied().unwrap_or(0);
        }
        let mut hdr = [0u8; DCA_CORE_FRAME_HEADER_SIZE];
        let ret = avpriv_dca_convert_bitstream(&src, DCA_CORE_FRAME_HEADER_SIZE, &mut hdr);
        if ret < 0 {
            pos += 2;
            continue;
        }
        // avpriv_dca_parse_core_frame_header(&h, hdr, ret)
        let mut h = DcaCoreFrameHeader::default();
        if avpriv_dca_parse_core_frame_header(&mut h, &hdr[..ret as usize]) < 0 {
            pos += 2;
            continue;
        }

        let marker = marker + 4 * h.sr_code;
        markers[marker as usize] += 1;
        pos += 2;
    }

    if exss_markers > 3 {
        return AVPROBE_SCORE_EXTENSION + 1;
    }

    let mut sum: i64 = 0;
    let mut max: usize = 0;
    for (i, &m) in markers.iter().enumerate() {
        sum += i64::from(m);
        if markers[max] < m {
            max = i;
        }
    }

    if markers[max] > 3
        && buf_size as i64 / i64::from(markers[max]) < 32 * 1024
        && i64::from(markers[max]) * 4 > sum * 3
        && diff / diffcount > 600
    {
        return AVPROBE_SCORE_EXTENSION + 1;
    }

    0
}

/// Raw DTS demuxer (`ff_dts_demuxer`).
///
/// `ff_raw_audio_read_header` creates one audio stream with
/// `codec_id = AV_CODEC_ID_DTS` and `start_time = 0`; the parameters are
/// extracted from the compressed bitstream by the parser/decoder later.
/// `ff_raw_read_partial_packet` emits `raw_packet_size` (default 1024) byte
/// chunks with `pos` set to the source offset.
#[derive(Debug)]
pub struct DtsDemuxer {
    /// `raw_packet_size` AVOption (rawdec.c, default 1024).
    pub raw_packet_size: i32,
}

impl DtsDemuxer {
    /// `ff_dts_demuxer` (raw_codec_id = AV_CODEC_ID_DTS).
    #[must_use]
    pub fn new() -> Self {
        Self {
            raw_packet_size: 1024,
        }
    }

    /// `dts_probe` (libavformat/dtsdec.c).
    #[must_use]
    pub fn probe_bytes(data: &[u8]) -> i32 {
        dts_probe(data)
    }

    /// `ff_raw_read_partial_packet` (libavformat/rawdec.c).
    fn raw_read_partial_packet(&self, io: &mut dyn AvioRead) -> Result<AVPacket, i32> {
        let size = self.raw_packet_size;
        if size < 0 {
            return Err(-22); // av_new_packet rejects negative sizes (AVERROR(EINVAL))
        }
        let pos = io.avio_tell();
        let mut data = vec![0u8; size as usize];
        let n = io.avio_read(&mut data)?;
        if n == 0 {
            return Err(AVERROR_EOF);
        }
        data.truncate(n);
        let mut pkt = AVPacket::new(&data);
        pkt.pos = pos;
        pkt.stream_index = 0;
        Ok(pkt)
    }
}

impl Default for DtsDemuxer {
    fn default() -> Self {
        Self::new()
    }
}

impl InputFormat for DtsDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        Self::probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "dts"
    }

    fn long_name(&self) -> &'static str {
        "raw DTS"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, _io: &mut dyn AvioRead) -> Result<(), i32> {
        // ff_raw_audio_read_header (libavformat/rawdec.c).
        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.codec_id = AV_CODEC_ID_DTS;
        st.start_time = 0;
        ctx.format_name = self.name().to_string();
        ctx.format_long_name = self.long_name().to_string();
        Ok(())
    }

    fn read_packet(&mut self, _ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<AVPacket, i32> {
        self.raw_read_partial_packet(io)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a valid big-endian core frame header (18 bytes) with the given
    /// `sr_code`, `frame_size`, `audio_mode`, `crc_present` and `pcmr_code`.
    /// The trailing payload is left zero.
    fn core_header(sr_code: u32, frame_size: u32, audio_mode: u32, crc_present: bool, pcmr_code: u32) -> [u8; 18] {
        let mut bits: Vec<u32> = Vec::new();
        let mut push = |v: u32, n: u32| {
            for i in (0..n).rev() {
                bits.push((v >> i) & 1);
            }
        };
        // 32-bit sync word 0x7FFE8001
        push(DCA_SYNCWORD_CORE_BE, 32);
        push(1, 1); // normal_frame (real DTS core frames use 1; the 14-bit
                    // probe path requires it so the repacked sync word lands
                    // on 0x7FFE8001)
        push(31, 5); // deficit_samples - 1 == 31 -> 32
        push(u32::from(crc_present), 1);
        push(7, 7); // npcmblocks - 1 == 7 -> 8 (multiple of 8)
        push(frame_size - 1, 14);
        push(audio_mode, 6);
        push(sr_code, 4);
        push(0, 5); // br_code
        push(0, 1); // reserved
        push(0, 1); // drc_present
        push(0, 1); // ts_present
        push(0, 1); // aux_present
        push(0, 1); // hdcd_master
        push(0, 3); // ext_audio_type
        push(0, 1); // ext_audio_present
        push(0, 1); // sync_ssf
        push(0, 2); // lfe_present
        push(0, 1); // predictor_history
        if crc_present {
            push(0, 16); // CRC placeholder
        }
        push(0, 1); // filter_perfect
        push(0, 4); // encoder_rev
        push(0, 2); // copy_hist
        push(pcmr_code, 3);
        push(0, 1); // sumdiff_front
        push(0, 1); // sumdiff_surround
        push(0, 4); // dn_code
        assert!(bits.len() <= 18 * 8, "header bits {}", bits.len());
        let mut out = [0u8; 18];
        for (i, &b) in bits.iter().enumerate() {
            out[i >> 3] |= (b as u8) << (7 - (i & 7));
        }
        out
    }

    /// Deterministic xorshift32 payload so the entropy condition
    /// (`diff / diffcount > 600`) is comfortably satisfied.
    fn xorshift(seed: &mut u32) -> u32 {
        let mut x = *seed;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        *seed = x;
        x
    }

    /// A synthetic stream: `pad` zero bytes then `n` frames of `frame_size`
    /// bytes, each a valid core header followed by pseudo-random payload.
    fn synthetic_stream(pad: usize, n: usize, frame_size: usize, sr_code: u32) -> Vec<u8> {
        let mut out = vec![0u8; pad];
        let hdr = core_header(sr_code, frame_size as u32, 2, false, 0);
        let mut seed = 0x1234_5678u32;
        for _ in 0..n {
            out.extend_from_slice(&hdr);
            let mut rest = frame_size - 18;
            while rest > 0 {
                let w = xorshift(&mut seed);
                let b = w.to_le_bytes();
                let take = rest.min(4);
                out.extend_from_slice(&b[..take]);
                rest -= take;
            }
        }
        out
    }

    #[test]
    fn probe_empty_and_short() {
        assert_eq!(dts_probe(&[]), 0);
        assert_eq!(dts_probe(&[0u8; 100]), 0);
        // Frames below offset 4096 are never scanned.
        let small = synthetic_stream(0, 8, 512, 12);
        assert_eq!(dts_probe(&small), 0);
    }

    #[test]
    fn probe_random() {
        let mut seed = 0xDEAD_BEEFu32;
        let data: Vec<u8> = (0..8192).map(|_| {
            let v = xorshift(&mut seed);
            (v & 0xFF) as u8
        }).collect();
        assert_eq!(dts_probe(&data), 0);
    }

    #[test]
    fn probe_core_frames_positive() {
        // 4096 pad + 8 frames of 512 bytes, all sr_code 12 (48000).
        let data = synthetic_stream(4096, 8, 512, 12);
        assert_eq!(dts_probe(&data), AVPROBE_SCORE_EXTENSION + 1);
    }

    #[test]
    fn probe_core_frames_too_few() {
        // Only 3 markers: not > 3.
        let data = synthetic_stream(4096, 3, 512, 12);
        assert_eq!(dts_probe(&data), 0);
    }

    #[test]
    fn probe_core_frames_mixed_sr() {
        // 8 frames but split across two sr_codes: dominant marker is 4,
        // sum is 8, 4*4 > 8*3 is false -> 0.
        let mut data = vec![0u8; 4096];
        let hdr_a = core_header(12, 512, 2, false, 0);
        let hdr_b = core_header(13, 512, 2, false, 0);
        let mut seed = 0x1234_5678u32;
        for i in 0..8 {
            let hdr = if i % 2 == 0 { &hdr_a } else { &hdr_b };
            data.extend_from_slice(hdr);
            let mut rest = 512 - 18;
            while rest > 0 {
                let w = xorshift(&mut seed);
                let b = w.to_le_bytes();
                let take = rest.min(4);
                data.extend_from_slice(&b[..take]);
                rest -= take;
            }
        }
        assert_eq!(dts_probe(&data), 0);
    }

    #[test]
    fn probe_core_frames_low_entropy() {
        // Constant NONZERO payload: every LE16 word 4 bytes apart is equal and
        // non-zero, so `diffcount` grows with every position while `diff` only
        // accumulates the (few) header-word differences. diff/diffcount stays
        // far below 600.
        let hdr = core_header(12, 512, 2, false, 0);
        let mut data = vec![0u8; 4096];
        for _ in 0..8 {
            data.extend_from_slice(&hdr);
            data.extend(std::iter::repeat_n(0xAAu8, 512 - 18));
        }
        assert_eq!(dts_probe(&data), 0);
    }

    #[test]
    fn probe_core_frames_bad_frame_size() {
        // frame_size < 96 is rejected by the header parser.
        let hdr = core_header(12, 95, 2, false, 0);
        let mut data = vec![0u8; 4096];
        for _ in 0..8 {
            data.extend_from_slice(&hdr);
            data.extend(std::iter::repeat_n(0xAAu8, 512 - 18));
        }
        assert_eq!(dts_probe(&data), 0);
    }

    #[test]
    fn probe_core_frames_bad_pcmr() {
        // pcmr_code 4 -> ff_dca_bits_per_sample[4] == 0.
        let hdr = core_header(12, 512, 2, false, 4);
        let mut data = vec![0u8; 4096];
        let mut seed = 0x1234_5678u32;
        for _ in 0..8 {
            data.extend_from_slice(&hdr);
            let mut rest = 512 - 18;
            while rest > 0 {
                let w = xorshift(&mut seed);
                let b = w.to_le_bytes();
                let take = rest.min(4);
                data.extend_from_slice(&b[..take]);
                rest -= take;
            }
        }
        assert_eq!(dts_probe(&data), 0);
    }

    #[test]
    fn probe_core_frames_14bit_be() {
        // 14-bit big-endian: the sync word is 0x1FFFE800 and the word after
        // it must satisfy `& 0xFFF0 == 0x07F0`. `avpriv_dca_convert_bitstream`
        // masks each of the 9 BE 16-bit words to 14 bits and repacks them
        // MSB-first, so a frame whose 9 words are the first 126 bits of a
        // valid BE core header (split into 14-bit chunks) round-trips to that
        // header. With normal_frame=1 the third chunk is 0x07F0..0x07FF, which
        // is exactly what the second-word probe check requires.
        let be_hdr = core_header(12, 512, 2, false, 0);
        let mut words = [0u16; 9];
        for i in 0..9 {
            let mut v = 0u16;
            for b in 0..14 {
                let bit = (be_hdr[(i * 14 + b) >> 3] >> (7 - ((i * 14 + b) & 7))) & 1;
                v = (v << 1) | u16::from(bit);
            }
            words[i] = v;
        }
        // Sanity: the repacked sync word and second-word probe check.
        assert_eq!(words[0], 0x1FFF);
        assert_eq!(words[1], 0x2800);
        assert_eq!(words[2] & 0xFFF0, 0x07F0);

        // convert_bitstream reads AV_RB16 and masks to 14 bits, so the frame
        // stores the full 16-bit words whose low 14 bits are the chunks:
        // [0x1FFF, 0xE800, chunk2, ...]. 0xE800 & 0x3FFF == 0x2800 == chunk1.
        let mut frame = Vec::with_capacity(512);
        frame.extend_from_slice(&0x1FFFu16.to_be_bytes());
        frame.extend_from_slice(&0xE800u16.to_be_bytes());
        for &w in &words[2..] {
            frame.extend_from_slice(&w.to_be_bytes());
        }
        let mut seed = 0x1234_5678u32;
        while frame.len() < 512 {
            let v = xorshift(&mut seed);
            frame.extend_from_slice(&v.to_le_bytes());
        }
        frame.truncate(512);

        // Isolate: the 18-byte frame must convert back to the BE header and
        // parse cleanly before the probe scan is involved.
        let mut hdr = [0u8; 18];
        let ret = avpriv_dca_convert_bitstream(&frame[..18], 18, &mut hdr);
        assert_eq!(ret, 16, "14B_BE convert length");
        assert_eq!(&hdr[..15], &be_hdr[..15], "14B_BE repacked header");
        let mut h = DcaCoreFrameHeader::default();
        assert_eq!(avpriv_dca_parse_core_frame_header(&mut h, &hdr[..ret as usize]), 0);

        let mut data = vec![0u8; 4096];
        for _ in 0..8 {
            data.extend_from_slice(&frame);
        }
        assert_eq!(dts_probe(&data), AVPROBE_SCORE_EXTENSION + 1);
    }

    #[test]
    fn probe_core_frames_14bit_le() {
        // 14-bit little-endian: sync 0xFF1F00E8, next word & 0xF0FF == 0xF007.
        // convert_bitstream reads AV_RL16 and repacks the 14-bit values
        // MSB-first, so the frame is the 14-bit chunks of a BE header stored
        // as LE 16-bit words.
        let be_hdr = core_header(12, 512, 2, false, 0);
        let mut words = [0u16; 9];
        for i in 0..9 {
            let mut v = 0u16;
            for b in 0..14 {
                let bit = (be_hdr[(i * 14 + b) >> 3] >> (7 - ((i * 14 + b) & 7))) & 1;
                v = (v << 1) | u16::from(bit);
            }
            words[i] = v;
        }
        // convert_bitstream reads AV_RL16 and masks to 14 bits, so the frame
        // stores the full 16-bit words whose low 14 bits are the chunks:
        // [0x1FFF, 0xE800, chunk2, ...]. 0xE800 & 0x3FFF == 0x2800 == chunk1.
        let mut frame = Vec::with_capacity(512);
        frame.extend_from_slice(&0x1FFFu16.to_le_bytes());
        frame.extend_from_slice(&0xE800u16.to_le_bytes());
        for &w in &words[2..] {
            frame.extend_from_slice(&w.to_le_bytes());
        }
        // LE sync word: bytes FF 1F 00 E8 (BE value 0xFF1F00E8).
        assert_eq!(&frame[0..4], &[0xFF, 0x1F, 0x00, 0xE8]);
        // second word: BE16 & 0xF0FF == 0xF007
        let w2 = u16::from_be_bytes([frame[4], frame[5]]);
        assert_eq!(w2 & 0xF0FF, 0xF007);

        let mut seed = 0x1234_5678u32;
        while frame.len() < 512 {
            let v = xorshift(&mut seed);
            frame.extend_from_slice(&v.to_le_bytes());
        }
        frame.truncate(512);

        let mut data = vec![0u8; 4096];
        for _ in 0..8 {
            data.extend_from_slice(&frame);
        }
        assert_eq!(dts_probe(&data), AVPROBE_SCORE_EXTENSION + 1);
    }

    #[test]
    fn convert_bitstream_be_le() {
        let src: [u8; 18] = core_header(12, 512, 2, false, 0);
        let mut dst = [0u8; 18];
        let n = avpriv_dca_convert_bitstream(&src, 18, &mut dst);
        assert_eq!(n, 18);
        assert_eq!(dst, src);

        // LE variant: byte-swapped words.
        let mut le = [0u8; 18];
        for i in 0..9 {
            le[2 * i] = src[2 * i + 1];
            le[2 * i + 1] = src[2 * i];
        }
        let mut dst2 = [0u8; 18];
        let n = avpriv_dca_convert_bitstream(&le, 18, &mut dst2);
        assert_eq!(n, 18);
        assert_eq!(dst2, src);
    }

    #[test]
    fn convert_bitstream_unknown() {
        let src = [0xAAu8; 18];
        let mut dst = [0u8; 18];
        assert_eq!(avpriv_dca_convert_bitstream(&src, 18, &mut dst), AVERROR_INVALIDDATA);
    }

    #[test]
    fn parse_core_frame_header_fields() {
        let src = core_header(12, 512, 2, false, 0);
        let mut h = DcaCoreFrameHeader::default();
        assert_eq!(avpriv_dca_parse_core_frame_header(&mut h, &src), 0);
        assert_eq!(h.sr_code, 12);
        assert_eq!(h.frame_size, 512);
        assert_eq!(h.audio_mode, 2);
        assert_eq!(h.npcmblocks, 8);
        assert_eq!(h.deficit_samples, 32);
        assert!(!h.crc_present);

        // Bad sync word.
        let mut bad = src;
        bad[0] ^= 0xFF;
        let mut h = DcaCoreFrameHeader::default();
        assert!(avpriv_dca_parse_core_frame_header(&mut h, &bad) < 0);
    }

    /// One valid DTS-HD EXSS frame: sync `0x64582025`, wide_hdr=0,
    /// hdr_size=16, framesize=16, and CCITT CRC-16 over bytes 5..16 == 0.
    /// The CRC sits in the last two bytes so the probe's bit fields (bits
    /// 42..67, bytes 5..9) are untouched.
    const EXSS_FRAME: [u8; 16] = [
        0x64, 0x58, 0x20, 0x25, 0x00, 0x01, 0xe0, 0x01, 0xe0, 0x00, 0x00, 0x00, 0x00, 0x00, 0xb0,
        0x31,
    ];

    #[test]
    fn probe_exss_positive() {
        // 4096 pad + 6 back-to-back EXSS frames (period == framesize): each
        // detection lands exactly on exss_nextpos, so exss_markers reaches 6.
        let mut data = vec![0u8; 4096];
        for _ in 0..6 {
            data.extend_from_slice(&EXSS_FRAME);
        }
        assert_eq!(dts_probe(&data), AVPROBE_SCORE_EXTENSION + 1);
    }

    #[test]
    fn probe_exss_too_few() {
        // A single EXSS frame: exss_markers == 1 (not > 3), no core markers.
        let mut data = vec![0u8; 4096];
        data.extend_from_slice(&EXSS_FRAME);
        assert_eq!(dts_probe(&data), 0);
    }

    #[test]
    fn probe_exss_bad_crc() {
        // Corrupt the CRC byte: every frame is rejected, exss_markers == 0.
        let mut bad = EXSS_FRAME;
        bad[15] ^= 0xFF;
        let mut data = vec![0u8; 4096];
        for _ in 0..6 {
            data.extend_from_slice(&bad);
        }
        assert_eq!(dts_probe(&data), 0);
    }

    #[test]
    fn upstream_constants() {
        assert_eq!(DCA_CORE_FRAME_HEADER_SIZE, 18);
        assert_eq!(AVPROBE_SCORE_EXTENSION, 50);
        assert_eq!(DCA_SYNCWORD_SUBSTREAM, 0x6458_2025);
    }

    #[test]
    fn demuxer_header_and_packets() {
        let data = synthetic_stream(4096, 4, 512, 12);
        let mut demux = DtsDemuxer::new();
        assert_eq!(demux.name(), "dts");
        assert_eq!(demux.long_name(), "raw DTS");
        assert_eq!(demux.probe(&data), AVPROBE_SCORE_EXTENSION + 1);

        let mut ctx = AVFormatContext::new("t.dts");
        let mut io = rustmpeg_format_core::avio::MemoryIo::from_slice(&data);
        demux.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(ctx.format_name, "dts");
        assert_eq!(ctx.format_long_name, "raw DTS");
        assert_eq!(ctx.streams.len(), 1);
        assert_eq!(ctx.streams[0].codecpar.codec_type, AVMEDIA_TYPE_AUDIO);
        assert_eq!(ctx.streams[0].codecpar.codec_id, AV_CODEC_ID_DTS);
        assert_eq!(ctx.streams[0].start_time, 0);

        let mut pos = 0i64;
        let mut count = 0usize;
        loop {
            match demux.read_packet(&mut ctx, &mut io) {
                Ok(p) => {
                    assert_eq!(p.stream_index, 0);
                    assert_eq!(p.pos, pos);
                    assert_eq!(p.size(), 1024.min(data.len() - pos as usize));
                    pos += p.size() as i64;
                    count += 1;
                }
                Err(e) => {
                    assert_eq!(e, AVERROR_EOF);
                    break;
                }
            }
        }
        assert_eq!(count, (data.len() + 1023) / 1024);
    }
}
