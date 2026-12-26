//! MacCaption MCC - port of `libavformat/mccdec.c` + `libavformat/mccenc.c`
//! (FFmpeg release/9.1), including the SMPTE 436M/291M helpers those files
//! call (`libavcodec/smpte_436m.c`) and the `eia608_to_smpte436m` bitstream
//! filter (`libavcodec/bsf/eia608_to_smpte436m.c`) that the muxer inserts for
//! EIA-608 input.
//!
//! MCC is a text file: a header block of `key=value` attributes followed by
//! lines `HH:MM:SS:FF[.field[,line]]<TAB><ANC data as hex or aliases>`.
//! The demuxer turns every line into one ANC packet (or, by default
//! `eia608_extract=1`, decodes the ANC payload as a CTA-708 Caption
//! Distribution Packet and emits the EIA-608/708 triples).
//!
//! # Rust model
//!
//! * The text reader, C-string helpers and the subtitle queue are the shared
//!   `libavformat/subtitles.c` ports from [`crate::srt::subtitles`] and
//!   [`crate::text`].
//! * ANC structures are fixed-size arrays exactly like the C structs
//!   ([`Anc8Bit`], [`CodedAnc`]); the bytestream writer reproduces
//!   `PutByteContext` including its sticky `eof` flag.
//! * `avio_printf` is a `format!` + `avio_write`.
//!
//! # Documented limits
//!
//! * `localtime_r` does not exist in safe `std`: like `rustmpeg-util`'s
//!   `av_parse_time`, the muxer header date is rendered in UTC. Oracle
//!   fixtures are produced with `TZ=UTC`, so the bytes are identical there.
//! * The `LIBAVFORMAT_IDENT` version suffix is not modelled: the default
//!   `Creation Program` is `Lavf` in both bitexact and normal mode.
//! * The muxer's `eia608_to_smpte436m` bitstream filter is applied inline by
//!   [`MccMuxer::write_packet`] when the stream codec is EIA-608, because
//!   this crate has no BSF layer. `wrapping_type`, `sample_coding` and
//!   `line_number` use the filter defaults (VANC frame, 8-bit luma, 9).
//! * `AVCodecParameters` has no `ch_layout`/other fields the C code never
//!   touches here, and stream metadata is the local `Vec<(String, String)>`.

use crate::srt::subtitles::{SubQueue, TextReader};
use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_EIA_608, AV_CODEC_ID_SMPTE_436M_ANC, AVMEDIA_TYPE_DATA, AVMEDIA_TYPE_SUBTITLE,
};
use rustmpeg_format_core::avio::{AvioRead, AvioWrite};
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat, flags};
use rustmpeg_util::avstring::av_isspace;
use rustmpeg_util::error::AVERROR_BUFFER_TOO_SMALL;
use rustmpeg_util::opt::av_parse_video_rate;
use rustmpeg_util::parseutils::av_parse_time;
use rustmpeg_util::timecode::{
    AV_TIMECODE_FLAG_DROPFRAME, AVTimecode, av_timecode_init, av_timecode_init_from_components,
    av_timecode_make_string,
};
use rustmpeg_util::{AVBuffer, AVERROR_INVALIDDATA, AV_NOPTS_VALUE, AVPacket, AVRational};

/// `AVERROR(EAGAIN)` (POSIX EAGAIN = 11 on the oracle).
const AVERROR_EAGAIN: i32 = -11;
/// `AVERROR(EINVAL)`.
const AVERROR_EINVAL: i32 = -22;

// ---------------------------------------------------------------------------
// SMPTE 436M / 291M subset (libavcodec/smpte_436m.c)
// ---------------------------------------------------------------------------

/// `AV_SMPTE_291M_ANC_PAYLOAD_CAPACITY`.
const ANC_PAYLOAD_CAP: usize = 0xFF;
/// `AV_SMPTE_436M_CODED_ANC_SAMPLE_CAPACITY` = payload capacity + 4.
const CODED_ANC_SAMPLE_CAP: usize = ANC_PAYLOAD_CAP + 4;
/// `AV_SMPTE_436M_CODED_ANC_PAYLOAD_CAPACITY`.
const CODED_ANC_PAYLOAD_CAP: usize = (CODED_ANC_SAMPLE_CAP + 2) / 3 * 4;

/// `AV_SMPTE_436M_WRAPPING_TYPE_VANC_FRAME`.
const WRAPPING_VANC_FRAME: u8 = 1;
/// `AV_SMPTE_436M_WRAPPING_TYPE_VANC_FIELD_1`.
const WRAPPING_VANC_FIELD_1: u8 = 2;
/// `AV_SMPTE_436M_WRAPPING_TYPE_VANC_FIELD_2`.
const WRAPPING_VANC_FIELD_2: u8 = 3;
/// `AV_SMPTE_436M_WRAPPING_TYPE_VANC_PROGRESSIVE_FRAME`.
const WRAPPING_VANC_PROGRESSIVE_FRAME: u8 = 4;
/// `AV_SMPTE_436M_WRAPPING_TYPE_HANC_FRAME`.
const WRAPPING_HANC_FRAME: u8 = 0x11;
/// `AV_SMPTE_436M_WRAPPING_TYPE_HANC_FIELD_1`.
const WRAPPING_HANC_FIELD_1: u8 = 0x12;
/// `AV_SMPTE_436M_WRAPPING_TYPE_HANC_FIELD_2`.
const WRAPPING_HANC_FIELD_2: u8 = 0x13;
/// `AV_SMPTE_436M_WRAPPING_TYPE_HANC_PROGRESSIVE_FRAME`.
const WRAPPING_HANC_PROGRESSIVE_FRAME: u8 = 0x14;

/// `AV_SMPTE_436M_PAYLOAD_SAMPLE_CODING_8BIT_LUMA`.
const SAMPLE_CODING_8BIT_LUMA: u8 = 4;

/// `AV_SMPTE_291M_ANC_DID_CTA_708`.
const ANC_DID_CTA_708: u8 = 0x61;
/// `AV_SMPTE_291M_ANC_SDID_CTA_708`.
const ANC_SDID_CTA_708: u8 = 0x1;

/// `AVSmpte291mAnc8bit`.
#[derive(Clone, Copy)]
struct Anc8Bit {
    did: u8,
    sdid_or_dbn: u8,
    data_count: u8,
    payload: [u8; ANC_PAYLOAD_CAP],
    checksum: u8,
}

impl Default for Anc8Bit {
    fn default() -> Self {
        Self {
            did: 0,
            sdid_or_dbn: 0,
            data_count: 0,
            payload: [0; ANC_PAYLOAD_CAP],
            checksum: 0,
        }
    }
}

/// `AVSmpte436mCodedAnc`.
#[derive(Clone)]
struct CodedAnc {
    line_number: u16,
    wrapping_type: u8,
    payload_sample_coding: u8,
    payload_sample_count: u16,
    payload_array_length: u32,
    payload: [u8; CODED_ANC_PAYLOAD_CAP],
}

impl Default for CodedAnc {
    fn default() -> Self {
        Self {
            line_number: 0,
            wrapping_type: 0,
            payload_sample_coding: 0,
            payload_sample_count: 0,
            payload_array_length: 0,
            payload: [0; CODED_ANC_PAYLOAD_CAP],
        }
    }
}

/// `validate_smpte_436m_anc_wrapping_type`.
fn validate_wrapping_type(wrapping_type: u8) -> Result<(), i32> {
    match wrapping_type {
        WRAPPING_VANC_FRAME
        | WRAPPING_VANC_FIELD_1
        | WRAPPING_VANC_FIELD_2
        | WRAPPING_VANC_PROGRESSIVE_FRAME
        | WRAPPING_HANC_FRAME
        | WRAPPING_HANC_FIELD_1
        | WRAPPING_HANC_FIELD_2
        | WRAPPING_HANC_PROGRESSIVE_FRAME => Ok(()),
        _ => Err(AVERROR_INVALIDDATA),
    }
}

/// `validate_smpte_436m_anc_payload_sample_coding`.
fn validate_payload_sample_coding(coding: u8) -> Result<(), i32> {
    match coding {
        // 1..=3 are VBI-only, rejected for ANC.
        4..=12 => Ok(()),
        _ => Err(AVERROR_INVALIDDATA),
    }
}

/// `av_smpte_436m_coded_anc_payload_size`.
fn coded_anc_payload_size(sample_coding: u8, sample_count: u16) -> Result<i32, i32> {
    if usize::from(sample_count) > CODED_ANC_SAMPLE_CAP {
        return Err(AVERROR_INVALIDDATA);
    }
    match sample_coding {
        1..=3 => Err(AVERROR_INVALIDDATA),
        // 8-bit: "The Payload Byte Array shall be padded to achieve UInt32
        // alignment." (section 4.4 of ST 436M-2006)
        4..=6 | 10..=12 => Ok((i32::from(sample_count) + 3) & -4),
        // 10-bit: 3 samples per UInt32, padded to UInt32 alignment.
        7..=9 => Ok(4 * ((i32::from(sample_count) + 2) / 3)),
        _ => Err(AVERROR_INVALIDDATA),
    }
}

/// `av_smpte_436m_coded_anc_validate`.
fn coded_anc_validate(anc: &CodedAnc) -> Result<(), i32> {
    validate_wrapping_type(anc.wrapping_type)?;
    validate_payload_sample_coding(anc.payload_sample_coding)?;
    if anc.payload_array_length as usize > CODED_ANC_PAYLOAD_CAP {
        return Err(AVERROR_INVALIDDATA);
    }
    let size = coded_anc_payload_size(anc.payload_sample_coding, anc.payload_sample_count)?;
    if anc.payload_array_length < size as u32 {
        return Err(AVERROR_INVALIDDATA);
    }
    Ok(())
}

/// `SMPTE_436M_ANC_ENTRY_HEADER_SIZE`.
const ANC_ENTRY_HEADER_SIZE: i32 = 2 + 1 + 1 + 2 + 4 + 4;

/// `smpte_436m_anc_decode_entry`: returns the entry size.
fn anc_decode_entry(input: &[u8], anc: &mut CodedAnc) -> Result<usize, i32> {
    if input.len() < ANC_ENTRY_HEADER_SIZE as usize {
        return Err(AVERROR_INVALIDDATA);
    }
    let mut needed_size = ANC_ENTRY_HEADER_SIZE;
    let mut p = 0usize;
    anc.line_number = u16::from_be_bytes([input[p], input[p + 1]]);
    p += 2;
    anc.wrapping_type = input[p];
    p += 1;
    anc.payload_sample_coding = input[p];
    p += 1;
    anc.payload_sample_count = u16::from_be_bytes([input[p], input[p + 1]]);
    p += 2;
    anc.payload_array_length = u32::from_be_bytes([input[p], input[p + 1], input[p + 2], input[p + 3]]);
    p += 4;
    let element_size = u32::from_be_bytes([input[p], input[p + 1], input[p + 2], input[p + 3]]);
    p += 4;
    if element_size != 1 {
        return Err(AVERROR_INVALIDDATA);
    }
    // C: `needed_size += anc->payload_array_length` in `int` arithmetic.
    needed_size = needed_size.wrapping_add(anc.payload_array_length as i32);
    if needed_size > input.len() as i32 {
        return Err(AVERROR_INVALIDDATA);
    }
    if anc.payload_array_length as usize > CODED_ANC_PAYLOAD_CAP {
        return Err(AVERROR_INVALIDDATA);
    }
    anc.payload[..anc.payload_array_length as usize]
        .copy_from_slice(&input[p..p + anc.payload_array_length as usize]);
    coded_anc_validate(anc)?;
    Ok(needed_size as usize)
}

/// `smpte_436m_anc_encode_entry` into `out` (must be big enough).
fn anc_encode_entry(out: &mut [u8], anc: &CodedAnc) -> Result<usize, i32> {
    if anc.payload_array_length as usize > CODED_ANC_PAYLOAD_CAP {
        return Err(AVERROR_INVALIDDATA);
    }
    let needed_size = (ANC_ENTRY_HEADER_SIZE as usize).wrapping_add(anc.payload_array_length as usize);
    if needed_size > out.len() {
        return Err(AVERROR_BUFFER_TOO_SMALL);
    }
    let mut p = 0usize;
    out[p..p + 2].copy_from_slice(&anc.line_number.to_be_bytes());
    p += 2;
    out[p] = anc.wrapping_type;
    p += 1;
    out[p] = anc.payload_sample_coding;
    p += 1;
    out[p..p + 2].copy_from_slice(&anc.payload_sample_count.to_be_bytes());
    p += 2;
    out[p..p + 4].copy_from_slice(&anc.payload_array_length.to_be_bytes());
    p += 4;
    out[p..p + 4].copy_from_slice(&1u32.to_be_bytes());
    p += 4;
    out[p..p + anc.payload_array_length as usize]
        .copy_from_slice(&anc.payload[..anc.payload_array_length as usize]);
    Ok(needed_size)
}

/// Size `av_smpte_436m_anc_encode(NULL, 0, ..)` would return.
fn anc_encode_size(count: usize, packets: &[CodedAnc]) -> Result<usize, i32> {
    if count >= (1usize << 16) {
        return Err(AVERROR_INVALIDDATA);
    }
    let mut needed = 2usize;
    for packet in packets.iter().take(count) {
        if packet.payload_array_length as usize > CODED_ANC_PAYLOAD_CAP {
            return Err(AVERROR_INVALIDDATA);
        }
        needed = needed.wrapping_add(ANC_ENTRY_HEADER_SIZE as usize + packet.payload_array_length as usize);
    }
    Ok(needed)
}

/// `av_smpte_436m_anc_encode`.
fn anc_encode(out: &mut [u8], count: u16, packets: &[CodedAnc]) -> Result<usize, i32> {
    let needed = anc_encode_size(usize::from(count), packets)?;
    if out.len() < needed {
        return Err(AVERROR_BUFFER_TOO_SMALL);
    }
    let mut p = 0usize;
    out[0..2].copy_from_slice(&count.to_be_bytes());
    p += 2;
    for packet in packets.iter().take(usize::from(count)) {
        p += anc_encode_entry(&mut out[p..], packet)?;
    }
    Ok(needed)
}

/// `av_smpte_436m_anc_append` on an in-memory packet.
fn anc_append(pkt_data: &[u8], count: u16, packets: &[CodedAnc]) -> Result<Vec<u8>, i32> {
    let (mut final_count, write_start) = if pkt_data.len() >= 2 {
        (u16::from_be_bytes([pkt_data[0], pkt_data[1]]), pkt_data.len())
    } else if pkt_data.is_empty() {
        (0u16, 2usize)
    } else {
        return Err(AVERROR_INVALIDDATA);
    };
    // C adds in `int` then checks the 16-bit bound.
    let sum = i32::from(final_count) + i32::from(count);
    if sum >= (1 << 16) {
        return Err(AVERROR_INVALIDDATA);
    }
    final_count = sum as u16;
    let mut additional_size = write_start as i64 - pkt_data.len() as i64;
    for packet in packets {
        if packet.payload_array_length as usize > CODED_ANC_PAYLOAD_CAP {
            return Err(AVERROR_INVALIDDATA);
        }
        additional_size += (ANC_ENTRY_HEADER_SIZE as usize + packet.payload_array_length as usize) as i64;
    }
    let new_len = pkt_data.len() as i64 + additional_size;
    if new_len < 0 || new_len > i32::MAX as i64 {
        return Err(AVERROR_INVALIDDATA);
    }
    let mut out = vec![0u8; new_len as usize];
    out[..pkt_data.len()].copy_from_slice(pkt_data);
    let mut p = write_start;
    for packet in packets {
        p += anc_encode_entry(&mut out[p..], packet)?;
    }
    out[0..2].copy_from_slice(&final_count.to_be_bytes());
    Ok(out)
}

/// `AVSmpte436mAncIterator`.
struct AncIterator<'a> {
    anc_packets_left: u16,
    size_left: i32,
    data: &'a [u8],
    offset: usize,
}

impl<'a> AncIterator<'a> {
    /// `av_smpte_436m_anc_iter_init`.
    fn init(data: &'a [u8]) -> Result<Self, i32> {
        if data.len() < 2 {
            return Err(AVERROR_INVALIDDATA);
        }
        let count = u16::from_be_bytes([data[0], data[1]]);
        let size_left = (data.len() - 2) as i32;
        if i32::from(count) > size_left {
            return Err(AVERROR_INVALIDDATA);
        }
        Ok(Self {
            anc_packets_left: count,
            size_left,
            data,
            offset: 2,
        })
    }

    /// `av_smpte_436m_anc_iter_next`: `None` = `AVERROR_EOF`.
    fn next(&mut self) -> Result<Option<CodedAnc>, i32> {
        if self.anc_packets_left == 0 {
            return Ok(None);
        }
        self.anc_packets_left = self.anc_packets_left.wrapping_sub(1);
        let mut anc = CodedAnc::default();
        match anc_decode_entry(&self.data[self.offset..self.offset + self.size_left as usize], &mut anc)
        {
            Ok(ret) => {
                self.offset += ret;
                self.size_left -= ret as i32;
                Ok(Some(anc))
            }
            Err(e) => {
                self.anc_packets_left = 0;
                Err(e)
            }
        }
    }
}

/// `av_smpte_291m_anc_8bit_decode`.
fn anc_8bit_decode(
    out: &mut Anc8Bit,
    sample_coding: u8,
    sample_count: u16,
    payload: &[u8; CODED_ANC_PAYLOAD_CAP],
) -> Result<(), i32> {
    match sample_coding {
        1..=3 => Err(AVERROR_INVALIDDATA),
        4..=6 | 10..=12 => {
            if sample_count < 3 {
                return Err(AVERROR_INVALIDDATA);
            }
            out.did = payload[0];
            out.sdid_or_dbn = payload[1];
            out.data_count = payload[2];
            if sample_count < u16::from(out.data_count) + 3 {
                return Err(AVERROR_INVALIDDATA);
            }
            out.payload[..out.data_count as usize]
                .copy_from_slice(&payload[3..3 + out.data_count as usize]);
            // The checksum isn't stored in 8-bit mode, so calculate it.
            anc_8bit_fill_checksum(out);
            Ok(())
        }
        7..=9 => Err(rustmpeg_util::AVERROR_PATCHWELCOME),
        _ => Err(AVERROR_INVALIDDATA),
    }
}

/// `av_smpte_291m_anc_8bit_fill_checksum`.
fn anc_8bit_fill_checksum(anc: &mut Anc8Bit) {
    let mut checksum = anc.did.wrapping_add(anc.sdid_or_dbn).wrapping_add(anc.data_count);
    for &b in &anc.payload[..anc.data_count as usize] {
        checksum = checksum.wrapping_add(b);
    }
    anc.checksum = checksum;
}

/// `av_smpte_291m_anc_8bit_get_sample_count`.
fn anc_8bit_get_sample_count(anc: &Anc8Bit, sample_coding: u8) -> Result<u16, i32> {
    match sample_coding {
        1..=3 => Err(AVERROR_INVALIDDATA),
        // 3 for did, sdid_or_dbn and data_count; checksum isn't stored.
        4..=6 | 10..=12 => Ok(u16::from(anc.data_count) + 3),
        7..=9 => Err(rustmpeg_util::AVERROR_PATCHWELCOME),
        _ => Err(AVERROR_INVALIDDATA),
    }
}

/// `av_smpte_291m_anc_8bit_encode`.
fn anc_8bit_encode(
    line_number: u16,
    wrapping_type: u8,
    sample_coding: u8,
    payload: &Anc8Bit,
) -> Result<CodedAnc, i32> {
    let mut out = CodedAnc {
        line_number,
        wrapping_type,
        payload_sample_coding: sample_coding,
        ..CodedAnc::default()
    };
    let ret = anc_8bit_get_sample_count(payload, sample_coding)?;
    out.payload_sample_count = ret;
    let ret = coded_anc_payload_size(sample_coding, out.payload_sample_count)?;
    out.payload_array_length = ret as u32;
    match sample_coding {
        1..=3 => Err(AVERROR_INVALIDDATA),
        4..=6 | 10..=12 => {
            let len = out.payload_array_length as usize;
            // fill trailing padding with zeros
            out.payload[len - 4..len].fill(0);
            out.payload[0] = payload.did;
            out.payload[1] = payload.sdid_or_dbn;
            out.payload[2] = payload.data_count;
            out.payload[3..3 + payload.data_count as usize]
                .copy_from_slice(&payload.payload[..payload.data_count as usize]);
            Ok(out)
        }
        7..=9 => Err(rustmpeg_util::AVERROR_PATCHWELCOME),
        _ => Err(AVERROR_INVALIDDATA),
    }
}

/// `bytestream2` reader over the 291M payload (sticky end-of-buffer).
struct GetByte<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> GetByte<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn left(&self) -> usize {
        self.data.len() - self.pos
    }

    /// `bytestream2_get_byte`: 0 (and the buffer moved to the end) on EOF.
    fn get_byte(&mut self) -> u8 {
        if self.left() < 1 {
            self.pos = self.data.len();
            return 0;
        }
        let b = self.data[self.pos];
        self.pos += 1;
        b
    }

    /// `bytestream2_get_be16`.
    fn get_be16(&mut self) -> u16 {
        if self.left() < 2 {
            self.pos = self.data.len();
            return 0;
        }
        let v = u16::from_be_bytes([self.data[self.pos], self.data[self.pos + 1]]);
        self.pos += 2;
        v
    }

    /// `bytestream2_skip`.
    fn skip(&mut self, size: usize) {
        self.pos += size.min(self.left());
    }

    /// `bytestream2_get_bufferu`.
    fn get_bufferu(&mut self, dst: &mut [u8]) {
        let n = dst.len();
        dst.copy_from_slice(&self.data[self.pos..self.pos + n]);
        self.pos += n;
    }
}

/// `av_smpte_291m_anc_8bit_extract_cta_708`. Returns `cc_count`; `cc_data`
/// is optional (C allows NULL to only probe).
fn anc_8bit_extract_cta_708(anc: &Anc8Bit, cc_data: Option<&mut [u8]>) -> Result<usize, i32> {
    if anc.did != ANC_DID_CTA_708 || anc.sdid_or_dbn != ANC_SDID_CTA_708 {
        return Err(AVERROR_EAGAIN);
    }
    let mut gb = GetByte::new(&anc.payload[..anc.data_count as usize]);
    // Based on the Caption Distribution Packet (CDP) definition:
    // https://pub.smpte.org/latest/st334-2/st0334-2-2015.pdf
    let cdp_identifier = gb.get_be16();
    if cdp_identifier != 0x9669 {
        return Err(AVERROR_INVALIDDATA);
    }
    let _cdp_length = gb.get_byte();
    let _cdp_frame_rate = gb.get_byte();
    let _flags = gb.get_byte();
    let _cdp_hdr_sequence_cntr = gb.get_be16();
    let mut section_id = gb.get_byte();

    const TIME_CODE_SECTION_ID: u8 = 0x71;
    if section_id == TIME_CODE_SECTION_ID {
        gb.skip(4); // skip time code section
        section_id = gb.get_byte();
    }
    const CC_DATA_SECTION_ID: u8 = 0x72;
    if section_id != CC_DATA_SECTION_ID {
        return Err(AVERROR_EAGAIN);
    }
    if gb.left() < 1 {
        return Err(AVERROR_INVALIDDATA);
    }
    // 0x1F for lower 5 bits, upper 3 bits are marker bits
    let cc_count = usize::from(gb.get_byte() & 0x1F);
    let data_length = cc_count * 3; // EIA-608/CTA-708 triples are 3 bytes
    if gb.left() < data_length {
        return Err(AVERROR_INVALIDDATA);
    }
    if let Some(dst) = cc_data {
        gb.get_bufferu(&mut dst[..data_length]);
    }
    Ok(cc_count)
}

// ---------------------------------------------------------------------------
// MCC demuxer (mccdec.c)
// ---------------------------------------------------------------------------

/// `MCCTimecode`.
#[derive(Clone, Copy, Default)]
struct MccTimecode {
    hh: u32,
    mm: u32,
    ss: u32,
    ff: u32,
    field: u32,
    line_number: u32,
}

/// `TimeTracker`.
#[derive(Clone, Copy, Default)]
struct TimeTracker {
    last_ts: i64,
    twenty_four_hr: i64,
    timecode: AVTimecode,
}

/// `struct ValidTimeCodeRate` table (mccdec.c order: 30DF before 30).
const VALID_TIME_CODE_RATES: [(AVRational, &str); 7] = [
    (AVRational { num: 24, den: 1 }, "24"),
    (AVRational { num: 25, den: 1 }, "25"),
    (AVRational { num: 30000, den: 1001 }, "30DF"),
    (AVRational { num: 30, den: 1 }, "30"),
    (AVRational { num: 50, den: 1 }, "50"),
    (AVRational { num: 60000, den: 1001 }, "60DF"),
    (AVRational { num: 60, den: 1 }, "60"),
];

/// `time_tracker_init`.
fn time_tracker_init(tt: &mut TimeTracker, st: &mut rustmpeg_format_core::context::AVStream, rate: AVRational) -> Result<(), i32> {
    *tt = TimeTracker {
        last_ts: 0,
        ..TimeTracker::default()
    };
    let flags = if rate.den == 1001 {
        AV_TIMECODE_FLAG_DROPFRAME as i32
    } else {
        0
    };
    let ret = av_timecode_init(&mut tt.timecode, rate, flags, 0);
    if ret < 0 {
        return Err(ret);
    }
    // wrap pts values at 24hr ourselves since they can be bigger than fits
    // in an int
    let mut twenty_four_hr = AVTimecode::default();
    let ret = av_timecode_init_from_components(
        &mut twenty_four_hr,
        rate,
        tt.timecode.flags as i32,
        24,
        0,
        0,
        0,
    );
    if ret < 0 {
        return Err(ret);
    }
    tt.twenty_four_hr = i64::from(twenty_four_hr.start);
    // timecode uses reciprocal of timebase
    crate::text::set_pts_info(&mut st.time_base, rate.den as u32, rate.num as u32);
    st.pts_wrap_bits = 64;
    Ok(())
}

/// `time_tracker_set_time`.
fn time_tracker_set_time(tt: &mut TimeTracker, tc: &MccTimecode) -> Result<(), i32> {
    let last = tt.timecode;
    let ret = av_timecode_init_from_components(
        &mut tt.timecode,
        last.rate,
        last.flags as i32,
        tc.hh as i32,
        tc.mm as i32,
        tc.ss as i32,
        tc.ff as i32,
    );
    if ret < 0 {
        tt.timecode = last;
        return Err(ret);
    }
    tt.last_ts = tt.last_ts.wrapping_sub(i64::from(last.start));
    tt.last_ts = tt.last_ts.wrapping_add(i64::from(tt.timecode.start));
    if tt.timecode.start < last.start {
        tt.last_ts = tt.last_ts.wrapping_add(tt.twenty_four_hr);
    }
    Ok(())
}

/// `av_stristart` on bytes: case-insensitive prefix; `None` when it does not
/// match (the C NUL terminator never matches a non-empty prefix).
fn stristart_bytes(s: &[u8], prefix: &[u8]) -> Option<usize> {
    if s.len() < prefix.len() {
        return None;
    }
    if s[..prefix.len()]
        .iter()
        .zip(prefix)
        .all(|(a, b)| a.eq_ignore_ascii_case(b))
    {
        Some(prefix.len())
    } else {
        None
    }
}

/// `parse_time_code_rate`.
fn parse_time_code_rate(
    tt: &mut TimeTracker,
    st: &mut rustmpeg_format_core::context::AVStream,
    time_code_rate: &[u8],
) -> Result<(), i32> {
    for (rate, name) in VALID_TIME_CODE_RATES {
        if let Some(consumed) = stristart_bytes(time_code_rate, name.as_bytes()) {
            let after = &time_code_rate[consumed..];
            let mut bad_after = false;
            for &c in after {
                if !av_isspace(c) {
                    bad_after = true;
                    break;
                }
            }
            if bad_after {
                continue;
            }
            return time_tracker_init(tt, st, rate);
        }
    }
    Err(AVERROR_INVALIDDATA)
}

/// `convert`: one MCC character to its nibble/alias value (uint8_t wrap).
fn convert(x: u8) -> u8 {
    if x >= b'a' {
        x.wrapping_sub(87)
    } else if x >= b'A' {
        x.wrapping_sub(55)
    } else {
        x.wrapping_sub(b'0')
    }
}

/// The 27 bytes of C's `cc_pad[27]` initializer: `"\xFA\x0\x0"` repeated
/// nine times - each literal carries its NUL terminator - truncated to 27.
const CC_PAD: [u8; 27] = [
    0xFA, 0, 0, 0, 0xFA, 0, 0, 0, 0xFA, 0, 0, 0, 0xFA, 0, 0, 0, 0xFA, 0, 0, 0, 0xFA, 0, 0, 0, 0xFA,
    0, 0,
];

/// `aliases[idx].value` (index = character value - 16).
fn alias_value(key: u8) -> &'static [u8] {
    match key {
        16 => &CC_PAD[..3],
        17 => &CC_PAD[..6],
        18 => &CC_PAD[..9],
        19 => &CC_PAD[..12],
        20 => &CC_PAD[..15],
        21 => &CC_PAD[..18],
        22 => &CC_PAD[..21],
        23 => &CC_PAD[..24],
        24 => &CC_PAD[..27],
        25 => &[0xFB, 0x80, 0x80],
        26 => &[0xFC, 0x80, 0x80],
        27 => &[0xFD, 0x80, 0x80],
        28 => &[0x96, 0x69],
        29 => &[0x61, 0x01],
        30 => &[0xFC, 0x80, 0x80],
        31 => &[0xFC, 0x80, 0x80],
        32 => &[0xE1, 0x00, 0x00, 0x00],
        35 => &[0x00],
        _ => &[],
    }
}

/// `bytestream2` writer (`PutByteContext`): sticky eof, clamped seek.
struct PutByte<'a> {
    buf: &'a mut [u8],
    pos: usize,
    eof: bool,
}

impl<'a> PutByte<'a> {
    fn new(buf: &'a mut [u8]) -> Self {
        Self {
            buf,
            pos: 0,
            eof: false,
        }
    }

    fn put_byte(&mut self, b: u8) {
        if !self.eof && self.buf.len() - self.pos >= 1 {
            self.buf[self.pos] = b;
            self.pos += 1;
        } else {
            self.eof = true;
        }
    }

    fn put_buffer(&mut self, src: &[u8]) {
        if self.eof {
            return;
        }
        let size2 = (self.buf.len() - self.pos).min(src.len());
        if size2 != src.len() {
            self.eof = true;
        }
        self.buf[self.pos..self.pos + size2].copy_from_slice(&src[..size2]);
        self.pos += size2;
    }

    /// `bytestream2_seek_p(.., offset, SEEK_CUR)`.
    fn seek_cur(&mut self, offset: i64) {
        self.eof = false;
        let remaining = (self.buf.len() - self.pos) as i64;
        if remaining < offset {
            self.eof = true;
        }
        let off = offset.clamp(-(self.pos as i64), remaining);
        self.pos = (self.pos as i64 + off) as usize;
    }

    fn tell(&self) -> usize {
        self.pos
    }
}

/// `mcc_parse_time_code_part`.
fn parse_time_code_part(
    line: &[u8],
    line_left: &mut usize,
    value: &mut u32,
    max: u32,
    after_set: &[u8],
) -> Result<u8, i32> {
    *value = 0;
    let at = |i: usize| line.get(i).copied().unwrap_or(0);
    if !at(*line_left).is_ascii_digit() {
        return Err(AVERROR_INVALIDDATA);
    }
    while at(*line_left).is_ascii_digit() {
        let digit = u32::from(at(*line_left) - b'0');
        *value = value.wrapping_mul(10).wrapping_add(digit);
        *line_left += 1;
        if *value > max {
            return Err(AVERROR_INVALIDDATA);
        }
    }
    let after = at(*line_left);
    if after == 0 || !after_set.contains(&after) {
        return Err(AVERROR_INVALIDDATA);
    }
    *line_left += 1;
    Ok(after)
}

/// `mcc_parse_time_code`.
fn parse_time_code(line: &[u8], line_left: &mut usize, tc: &mut MccTimecode) -> Result<(), i32> {
    *tc = MccTimecode {
        field: 0,
        line_number: 9,
        ..MccTimecode::default()
    };
    parse_time_code_part(line, line_left, &mut tc.hh, 23, b":")?;
    parse_time_code_part(line, line_left, &mut tc.mm, 59, b":")?;
    parse_time_code_part(line, line_left, &mut tc.ss, 59, b":;")?;
    let mut ret = parse_time_code_part(line, line_left, &mut tc.ff, 59, b".\t")?;
    if ret == b'.' {
        ret = parse_time_code_part(line, line_left, &mut tc.field, 1, b",\t")?;
        if ret == b',' {
            ret = parse_time_code_part(line, line_left, &mut tc.line_number, 0xFFFF, b"\t")?;
        }
    }
    if ret != b'\t' {
        return Err(AVERROR_INVALIDDATA);
    }
    Ok(())
}

/// `ff_subtitles_read_line` (subtitles.c) on the shared [`TextReader`].
///
/// C returns early only on NUL (EOF keeps `cur`, an embedded NUL is
/// `AVERROR_INVALIDDATA`; mcc ignores the return value), and after a line
/// break consumes *all* following CRs and one LF.
fn read_line_c(tr: &mut TextReader<'_>, size: usize) -> Vec<u8> {
    let mut buf = Vec::new();
    if size == 0 {
        return buf;
    }
    while buf.len() + 1 < size {
        let c = tr.r8();
        if c == 0 {
            return buf;
        }
        if c == b'\r' || c == b'\n' {
            break;
        }
        buf.push(c);
    }
    while tr.peek_r8() == b'\r' {
        tr.r8();
    }
    if tr.peek_r8() == b'\n' {
        tr.r8();
    }
    buf
}

/// MacCaption demuxer (`ff_mcc_demuxer`).
#[derive(Debug)]
pub struct MccDemuxer {
    /// The `eia608_extract` AVOption (default 1): extract EIA-608/708
    /// captions from VANC packets.
    pub eia608_extract: bool,
    q: SubQueue,
}

impl MccDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self {
            eia608_extract: true,
            q: SubQueue::default(),
        }
    }

    /// `mcc_probe`.
    #[must_use]
    pub fn probe_bytes(data: &[u8]) -> i32 {
        let mut io = rustmpeg_format_core::avio::MemoryIo::from_slice(data);
        // mcc_probe uses ff_text_init_buf(), which sniffs the UTF-8/UTF-16
        // BOM (UTF-16 is converted to UTF-8 before the 28-byte compare).
        let mut tr = TextReader::new(&mut io);
        while tr.peek_r8() == b'\r' || tr.peek_r8() == b'\n' {
            tr.r8();
        }
        let mut buf = [0u8; 28];
        tr.read_into(&mut buf);
        if buf == *b"File Format=MacCaption_MCC V" {
            100
        } else {
            0
        }
    }
}

impl Default for MccDemuxer {
    fn default() -> Self {
        Self::new()
    }
}

impl MccDemuxer {
    /// `mcc_read_seek` (`ff_subtitles_queue_seek`) as wired by `.read_seek2`.
    pub fn read_seek2(
        &mut self,
        _ctx: &mut AVFormatContext,
        stream_index: i32,
        min_ts: i64,
        ts: i64,
        max_ts: i64,
        flags: i32,
    ) -> Result<(), i32> {
        self.q.seek(stream_index, min_ts, ts, max_ts, flags)
    }
}

impl InputFormat for MccDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        Self::probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "mcc"
    }

    fn long_name(&self) -> &'static str {
        "MacCaption"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        ctx.new_stream();
        let mut coded_anc = CodedAnc {
            payload_sample_coding: SAMPLE_CODING_8BIT_LUMA,
            ..CodedAnc::default()
        };
        {
            let st = &mut ctx.streams[0];
            if self.eia608_extract {
                st.codecpar.codec_type = AVMEDIA_TYPE_SUBTITLE;
                st.codecpar.codec_id = AV_CODEC_ID_EIA_608;
            } else {
                st.codecpar.codec_type = AVMEDIA_TYPE_DATA;
                st.codecpar.codec_id = AV_CODEC_ID_SMPTE_436M_ANC;
                st.metadata
                    .push(("data_type".to_string(), "vbi_vanc_smpte_436M".to_string()));
            }
        }
        let mut tt = TimeTracker::default();
        time_tracker_init(&mut tt, &mut ctx.streams[0], AVRational::new(30, 1))?;

        let mut tr = TextReader::new(io);
        let mut ret: i32 = 0;
        while !tr.eof() {
            let pos = tr.pos();
            let line = read_line_c(&mut tr, 4096);
            let line = crate::text::c_str(&line).to_vec();
            if line.starts_with(b"File Format=MacCaption_MCC V") {
                continue;
            }
            if line.starts_with(b"//") {
                continue;
            }
            if line.starts_with(b"Time Code Rate=") {
                ret = match parse_time_code_rate(&mut tt, &mut ctx.streams[0], &line[15..]) {
                    Ok(()) => 0,
                    Err(e) => e,
                };
                if ret < 0 {
                    return Err(ret);
                }
                continue;
            }
            if line.contains(&b'=') {
                continue; // skip attributes
            }
            let mut line_left = 0usize;
            while av_isspace(line.get(line_left).copied().unwrap_or(0)) {
                line_left += 1;
            }
            if line.get(line_left).copied().unwrap_or(0) == 0 {
                continue; // skip empty lines
            }
            let mut tc = MccTimecode::default();
            ret = match parse_time_code(&line, &mut line_left, &mut tc) {
                Ok(()) => 0,
                Err(e) => e,
            };
            if ret < 0 {
                continue;
            }

            let last_pts = tt.last_ts;
            ret = match time_tracker_set_time(&mut tt, &tc) {
                Ok(()) => 0,
                Err(e) => e,
            };
            if ret < 0 {
                continue;
            }
            let merge = last_pts == tt.last_ts;

            coded_anc.line_number = tc.line_number as u16;
            coded_anc.wrapping_type = if tc.field != 0 {
                WRAPPING_VANC_FIELD_2
            } else {
                WRAPPING_VANC_FRAME
            };

            {
                let mut pb = PutByte::new(&mut coded_anc.payload);
                while line_left < line.len() {
                    let v = convert(line[line_left]);
                    line_left += 1;
                    if (16..=35).contains(&v) {
                        pb.put_buffer(alias_value(v));
                    } else {
                        if line_left >= line.len() {
                            break;
                        }
                        let vv = convert(line[line_left]);
                        line_left += 1;
                        let byte = ((u32::from(v) << 4) | u32::from(vv)) as u8;
                        pb.put_byte(byte);
                    }
                }
                if pb.eof {
                    continue;
                }
                // remove trailing ANC checksum byte (not the CDP one), it's
                // not included in 8-bit sample encodings.
                pb.seek_cur(-1);
                coded_anc.payload_sample_count = pb.tell() as u16;
                if coded_anc.payload_sample_count == 0 {
                    continue; // ignore if too small
                }
                // add padding to align to 4 bytes
                while !pb.eof && pb.tell() % 4 != 0 {
                    pb.put_byte(0);
                }
                if pb.eof {
                    continue;
                }
                coded_anc.payload_array_length = pb.tell() as u32;
            }

            let idx;
            if self.eia608_extract {
                let mut anc = Anc8Bit::default();
                if anc_8bit_decode(
                    &mut anc,
                    coded_anc.payload_sample_coding,
                    coded_anc.payload_sample_count,
                    &coded_anc.payload,
                )
                .is_err()
                {
                    continue;
                }
                // reuse line
                let mut cc = vec![0u8; 4096];
                let cc_count = match anc_8bit_extract_cta_708(&anc, Some(&mut cc)) {
                    Ok(n) => n,
                    Err(_) => continue,
                };
                idx = self.q.insert(&cc[..cc_count * 3], merge);
            } else {
                idx = self.q.insert(&[], merge);
                let sub = &mut self.q.subs[idx];
                let data = anc_append(sub.data(), 1, &[coded_anc.clone()])?;
                sub.buf = Some(AVBuffer::from_bytes(&data));
                sub.offset = 0;
            }
            let sub = &mut self.q.subs[idx];
            sub.pos = pos;
            sub.pts = tt.last_ts;
            sub.duration = 1;
        }

        self.q.finalize();
        if ret < 0 {
            return Err(ret);
        }
        if let Some(first) = self.q.subs.first() {
            // compute_pkt_fields() sets st->start_time from the first packet.
            ctx.streams[0].start_time = first.pts;
        }
        ctx.format_name = "mcc".to_string();
        ctx.format_long_name = "MacCaption".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        self.q.read_packet()
    }

    fn read_seek(
        &mut self,
        ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
        ts: i64,
        by_bytes: bool,
    ) -> Result<(), i32> {
        let flags = if by_bytes {
            crate::srt::subtitles::AVSEEK_FLAG_BYTE
        } else {
            0
        };
        self.read_seek2(ctx, -1, i64::MIN, ts, i64::MAX, flags)
    }

    fn read_trailer(
        &mut self,
        _ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
    ) -> Result<(), i32> {
        self.q.clear();
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// MCC muxer (mccenc.c)
// ---------------------------------------------------------------------------

/// One entry of the muxer's `valid_time_code_rates` table.
const MUX_VALID_TIME_CODE_RATES: [AVRational; 7] = [
    AVRational { num: 24, den: 1 },
    AVRational { num: 25, den: 1 },
    AVRational { num: 30000, den: 1001 },
    AVRational { num: 30, den: 1 },
    AVRational { num: 50, den: 1 },
    AVRational { num: 60000, den: 1001 },
    AVRational { num: 60, den: 1 },
];

/// `MCC_VERSION_1`.
pub const MCC_VERSION_1: u32 = 1;
/// `MCC_VERSION_2`.
pub const MCC_VERSION_2: u32 = 2;

/// `MCC_HEADER`: the descriptive header block (without the `%c`/`%s`
/// substitutions).
const MCC_HEADER: &str = "File Format=MacCaption_MCC V";
const MCC_HEADER_BODY: &str = "\n\
\n\
///////////////////////////////////////////////////////////////////////////////////\n\
// Computer Prompting and Captioning Company\n\
// Ancillary Data Packet Transfer File\n\
//\n\
// Permission to generate this format is granted provided that\n\
//   1. This ANC Transfer file format is used on an as-is basis and no warranty is given, and\n\
//   2. This entire descriptive information text is included in a generated .mcc file.\n\
//\n\
// General file format:\n\
//   HH:MM:SS:FF(tab)[Hexadecimal ANC data in groups of 2 characters]\n\
//     Hexadecimal data starts with the Ancillary Data Packet DID (Data ID defined in S291M)\n\
//       and concludes with the Check Sum following the User Data Words.\n\
//     Each time code line must contain at most one complete ancillary data packet.\n\
//     To transfer additional ANC Data successive lines may contain identical time code.\n";

const MCC_HEADER_TAIL: &str = "//\n\
//   ANC data bytes may be represented by one ASCII character according to the following schema:\n\
//     G  FAh 00h 00h\n\
//     H  2 x (FAh 00h 00h)\n\
//     I  3 x (FAh 00h 00h)\n\
//     J  4 x (FAh 00h 00h)\n\
//     K  5 x (FAh 00h 00h)\n\
//     L  6 x (FAh 00h 00h)\n\
//     M  7 x (FAh 00h 00h)\n\
//     N  8 x (FAh 00h 00h)\n\
//     O  9 x (FAh 00h 00h)\n\
//     P  FBh 80h 80h\n\
//     Q  FCh 80h 80h\n\
//     R  FDh 80h 80h\n\
//     S  96h 69h\n\
//     T  61h 01h\n\
//     U  E1h 00h 00h 00h\n\
//     Z  00h\n\
//\n\
///////////////////////////////////////////////////////////////////////////////////\n";

/// The UUID documented in mccenc.c.
const MCC_FFMPEG_UUID: &str = "0087C4F6-A6B4-5469-8C8E-BBF44950401D";

/// `mcc_bytes_to_hex`: convert ANC bytes to MCC hex/alias text.
fn mcc_bytes_to_hex(bytes: &[u8], use_u_alias: bool) -> Vec<u8> {
    let mut dest = Vec::with_capacity(bytes.len() * 2);
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        match b {
            0xFA => {
                let mut code = b'G';
                let mut j = i;
                let mut last = 0u8;
                while code <= b'O' {
                    if bytes.len() - j < 3 {
                        break;
                    }
                    if bytes[j] != 0xFA || bytes[j + 1] != 0 || bytes[j + 2] != 0 {
                        break;
                    }
                    last = code;
                    j += 3;
                    code += 1;
                }
                if last != 0 {
                    dest.push(last);
                    i = j;
                    continue;
                }
            }
            0xFB..=0xFD => {
                if bytes.len() - i >= 3 && bytes[i + 1] == 0x80 && bytes[i + 2] == 0x80 {
                    dest.push(b - 0xFB + b'P');
                    i += 3;
                    continue;
                }
            }
            0x96 => {
                if bytes.len() - i >= 2 && bytes[i + 1] == 0x69 {
                    dest.push(b'S');
                    i += 2;
                    continue;
                }
            }
            0x61 => {
                if bytes.len() - i >= 2 && bytes[i + 1] == 0x01 {
                    dest.push(b'T');
                    i += 2;
                    continue;
                }
            }
            0xE1 => {
                if use_u_alias
                    && bytes.len() - i >= 4
                    && bytes[i + 1] == 0
                    && bytes[i + 2] == 0
                    && bytes[i + 3] == 0
                {
                    dest.push(b'U');
                    i += 4;
                    continue;
                }
            }
            0 => {
                dest.push(b'Z');
                i += 1;
                continue;
            }
            _ => {}
        }
        let hi = b >> 4;
        let lo = b & 0xF;
        dest.push(if hi < 0xA { hi + b'0' } else { hi - 0xA + b'A' });
        dest.push(if lo < 0xA { lo + b'0' } else { lo - 0xA + b'A' });
        i += 1;
    }
    dest
}

/// `civil_from_days` (Howard Hinnant): days since 1970-01-01 -> (y, m, d).
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64; // [0, 146096]
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365; // [0, 399]
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365]
    let mp = (5 * doy + 2) / 153; // [0, 11]
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32; // [1, 31]
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (y + i64::from(m <= 2), m, d)
}

/// `struct tm` subset of a `localtime_r` result. The port renders UTC (see
/// the module limits): `tm_wday` is 0 = Sunday like C.
struct Tm {
    tm_year: i64,
    tm_mon: usize,
    tm_mday: i64,
    tm_hour: i64,
    tm_min: i64,
    tm_sec: i64,
    tm_wday: usize,
}

fn utc_tm(secs: i64) -> Tm {
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    let (year, month, mday) = civil_from_days(days);
    Tm {
        tm_year: year - 1900,
        tm_mon: (month - 1) as usize,
        tm_mday: i64::from(mday),
        tm_hour: rem / 3600,
        tm_min: rem / 60 % 60,
        tm_sec: rem % 60,
        tm_wday: ((days % 7) + 4).rem_euclid(7) as usize,
    }
}

/// MacCaption muxer (`ff_mcc_muxer` + its `mcc_init`).
#[derive(Debug)]
pub struct MccMuxer {
    /// `override_time_code_rate` AVOption.
    pub override_time_code_rate: Option<String>,
    /// `use_u_alias` AVOption (default 0).
    pub use_u_alias: bool,
    /// `mcc_version` AVOption (default 2, range 1..=2).
    pub mcc_version: u32,
    /// `creation_program` AVOption (default NULL).
    pub creation_program: Option<String>,
    /// `creation_time` AVOption (default "now").
    pub creation_time: String,
    timecode: AVTimecode,
    twenty_four_hr: i64,
    cdp_sequence_cntr: u16,
    eia608_input: bool,
    cdp_frame_rate: AVRational,
}

impl MccMuxer {
    #[must_use]
    pub fn new() -> Self {
        Self {
            override_time_code_rate: None,
            use_u_alias: false,
            mcc_version: MCC_VERSION_2,
            creation_program: None,
            creation_time: "now".to_string(),
            timecode: AVTimecode::default(),
            twenty_four_hr: 0,
            cdp_sequence_cntr: 0,
            eia608_input: false,
            cdp_frame_rate: AVRational::new(0, 1),
        }
    }

    /// `mcc_write_header` body (after `mcc_init`).
    fn write_header_text(&self, ctx: &AVFormatContext, io: &mut dyn AvioWrite) -> Result<(), i32> {
        let creation_program = match &self.creation_program {
            Some(p) => {
                if p.contains('\n') {
                    return Err(AVERROR_EINVAL);
                }
                p.clone()
            }
            None => {
                // LIBAVFORMAT_IDENT is not modelled; the bitexact value is
                // "Lavf".
                if ctx.flags & flags::BITEXACT != 0 {
                    "Lavf".to_string()
                } else {
                    "Lavf".to_string()
                }
            }
        };
        if ctx.flags & flags::BITEXACT != 0 && self.creation_time.eq_ignore_ascii_case("now") {
            // Upstream logs AV_LOG_ERROR and keeps going.
        }
        let mut timeval: i64 = 0;
        let ret = av_parse_time(&mut timeval, &self.creation_time, false);
        if ret < 0 {
            return Err(ret);
        }
        let tm = utc_tm(timeval / 1_000_000);
        const MONTHS: [&str; 12] = [
            "January",
            "February",
            "March",
            "April",
            "May",
            "June",
            "July",
            "August",
            "September",
            "October",
            "November",
            "December",
        ];
        const WEEKDAYS: [&str; 7] = [
            "Sunday",
            "Monday",
            "Tuesday",
            "Wednesday",
            "Thursday",
            "Friday",
            "Saturday",
        ];
        let month = MONTHS[tm.tm_mon];
        let weekday = WEEKDAYS[tm.tm_wday];
        let version_char = (b'0' + self.mcc_version as u8) as char;
        let rate_suffix = if self.mcc_version == MCC_VERSION_1 {
            ""
        } else {
            ", 60DF"
        };
        let header = format!(
            "{MCC_HEADER}{version_char}.0{MCC_HEADER_BODY}\
//     Time Code Rate=[24, 25, 30, 30DF, 50, 60{rate_suffix}]\n{MCC_HEADER_TAIL}\n\
UUID={MCC_FFMPEG_UUID}\n\
Creation Program={creation_program}\n\
Creation Date={weekday}, {month} {}, {}\n\
Creation Time={:02}:{:02}:{:02}\n\
Time Code Rate={}{}\n\n",
            tm.tm_mday,
            tm.tm_year + 1900,
            tm.tm_hour,
            tm.tm_min,
            tm.tm_sec,
            self.timecode.fps,
            if self.timecode.flags & AV_TIMECODE_FLAG_DROPFRAME != 0 {
                "DF"
            } else {
                ""
            }
        );
        io.avio_write(header.as_bytes())?;
        Ok(())
    }

    /// `mcc_write_packet` for one already-initialized muxer.
    fn write_anc_packet(&mut self, io: &mut dyn AvioWrite, pkt: &AVPacket) -> Result<(), i32> {
        let pts = pkt.pts;
        if pts == AV_NOPTS_VALUE {
            return Ok(()); // "Insufficient timestamps."
        }
        // wrap pts values at 24hr ourselves since they can be bigger than
        // fits in an int
        let framenum = (pts % self.twenty_four_hr) as i32;
        let mut timecode_str = av_timecode_make_string(&self.timecode, framenum);
        // .mcc doesn't use ; for drop-frame time codes
        timecode_str = timecode_str.replace(';', ":");

        let converted;
        let data: &[u8] = if self.eia608_input {
            converted = eia608_to_smpte436m(
                pkt.data(),
                self.cdp_frame_rate,
                &mut self.cdp_sequence_cntr,
            )?;
            &converted
        } else {
            pkt.data()
        };

        let mut iter = AncIterator::init(data)?;
        loop {
            let coded_anc = match iter.next() {
                Ok(Some(anc)) => anc,
                Ok(None) => break, // AVERROR_EOF
                Err(e) => return Err(e),
            };
            let mut anc = Anc8Bit::default();
            anc_8bit_decode(
                &mut anc,
                coded_anc.payload_sample_coding,
                coded_anc.payload_sample_count,
                &coded_anc.payload,
            )?;
            // 4 for did, sdid_or_dbn, data_count, and checksum fields.
            let mut mcc_anc = Vec::with_capacity(4 + ANC_PAYLOAD_CAP);
            mcc_anc.push(anc.did);
            mcc_anc.push(anc.sdid_or_dbn);
            mcc_anc.push(anc.data_count);
            mcc_anc.extend_from_slice(&anc.payload[..anc.data_count as usize]);
            mcc_anc.push(anc.checksum);

            let field_number: u32 = match coded_anc.wrapping_type {
                WRAPPING_VANC_FRAME | WRAPPING_VANC_FIELD_1 | WRAPPING_VANC_PROGRESSIVE_FRAME => 0,
                WRAPPING_VANC_FIELD_2 => 1,
                _ => {
                    // "Unsupported SMPTE 436M ANC Wrapping Type ... -- discarding"
                    continue;
                }
            };

            let field_and_line = if coded_anc.line_number != 9 {
                format!(".{field_number},{}", coded_anc.line_number)
            } else if field_number != 0 {
                format!(".{field_number}")
            } else {
                String::new()
            };

            if self.mcc_version == MCC_VERSION_1 && !field_and_line.is_empty() {
                // MCC Version 1.0 doesn't support field/line ANC packets.
                continue;
            }

            let hex = mcc_bytes_to_hex(&mcc_anc, self.use_u_alias);
            io.avio_write(timecode_str.as_bytes())?;
            io.avio_write(field_and_line.as_bytes())?;
            io.avio_write(b"\t")?;
            io.avio_write(&hex)?;
            io.avio_write(b"\n")?;
        }
        Ok(())
    }
}

impl Default for MccMuxer {
    fn default() -> Self {
        Self::new()
    }
}

impl OutputFormat for MccMuxer {
    fn name(&self) -> &'static str {
        "mcc"
    }

    fn long_name(&self) -> &'static str {
        "MacCaption"
    }

    fn write_header(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        // mcc_init
        if ctx.streams.len() != 1 {
            return Err(AVERROR_EINVAL);
        }
        let mut time_code_rate = ctx.streams[0].avg_frame_rate;
        if let Some(override_rate) = &self.override_time_code_rate {
            time_code_rate = av_parse_video_rate(override_rate)?;
        }
        let mut ret = AVERROR_EINVAL;
        for rate in MUX_VALID_TIME_CODE_RATES {
            if time_code_rate.num == rate.num && time_code_rate.den == rate.den {
                ret = 0;
                break;
            }
        }
        if ret != 0 {
            return Err(AVERROR_EINVAL);
        }
        ctx.streams[0].time_base = AVRational::new(time_code_rate.den, time_code_rate.num);
        // avpriv_set_pts_info also stores the wrap bits when the reduction
        // is exact (all supported rates are).
        ctx.streams[0].pts_wrap_bits = 64;

        let mut timecode_flags = 0u32;
        if time_code_rate.den == 1001 && time_code_rate.num % 30000 == 0 {
            timecode_flags |= AV_TIMECODE_FLAG_DROPFRAME;
        }
        let mut timecode = AVTimecode::default();
        let r = av_timecode_init(&mut timecode, time_code_rate, timecode_flags as i32, 0);
        if r < 0 {
            return Err(r);
        }
        self.timecode = timecode;
        if self.mcc_version == MCC_VERSION_1
            && self.timecode.fps == 60
            && self.timecode.flags & AV_TIMECODE_FLAG_DROPFRAME != 0
        {
            return Err(AVERROR_EINVAL);
        }
        // get av_timecode to calculate how many frames are in 24hr
        let mut twenty_four_hr = AVTimecode::default();
        let r = av_timecode_init_from_components(
            &mut twenty_four_hr,
            time_code_rate,
            timecode_flags as i32,
            24,
            0,
            0,
            0,
        );
        if r < 0 {
            return Err(r);
        }
        self.twenty_four_hr = i64::from(twenty_four_hr.start);

        let codec_id = ctx.streams[0].codecpar.codec_id;
        if codec_id == AV_CODEC_ID_EIA_608 {
            self.eia608_input = true;
            self.cdp_frame_rate = time_code_rate;
        } else if codec_id != AV_CODEC_ID_SMPTE_436M_ANC {
            return Err(AVERROR_EINVAL);
        }

        // mcc_write_header
        self.write_header_text(ctx, io)
    }

    fn write_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        self.write_anc_packet(io, pkt)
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
// eia608_to_smpte436m bitstream filter subset
// ---------------------------------------------------------------------------

/// `ff_eia608_to_smpte436m_filter`: one EIA-608 triple packet in, one
/// SMPTE 436M ANC packet out (defaults: line 9, VANC frame, 8-bit luma).
fn eia608_to_smpte436m(
    input: &[u8],
    cdp_frame_rate: AVRational,
    cdp_sequence_cntr: &mut u16,
) -> Result<Vec<u8>, i32> {
    let cdp_frame_rate_byte = match (cdp_frame_rate.num, cdp_frame_rate.den) {
        (24000, 1001) => 0x1F,
        (24, 1) => 0x2F,
        (25, 1) => 0x3F,
        (30000, 1001) => 0x4F,
        (30, 1) => 0x5F,
        (50, 1) => 0x6F,
        (60000, 1001) => 0x7F,
        (60, 1) => 0x8F,
        _ => return Err(AVERROR_EINVAL),
    };

    let mut anc = Anc8Bit {
        did: 0x61,
        sdid_or_dbn: 0x1,
        ..Anc8Bit::default()
    };
    let mut p: Vec<u8> = Vec::with_capacity(ANC_PAYLOAD_CAP);

    p.push(0x96); // cdp_identifier -- always 0x9669
    p.push(0x69);
    let cdp_length_idx = p.len();
    p.push(0); // cdp_length
    p.push(cdp_frame_rate_byte);
    const FLAG_CC_DATA_PRESENT: u8 = 0x40;
    const FLAG_CAPTION_SERVICE_ACTIVE: u8 = 0x2;
    const FLAG_RESERVED: u8 = 0x1; // must always be set
    p.push(FLAG_CC_DATA_PRESENT | FLAG_CAPTION_SERVICE_ACTIVE | FLAG_RESERVED);
    p.extend_from_slice(&cdp_sequence_cntr.to_be_bytes());

    const CC_DATA_SECTION_ID: u8 = 0x72;
    p.push(CC_DATA_SECTION_ID);
    let cc_count_idx = p.len();
    p.push(0); // cc_count

    const CC_COUNT_MASK: i32 = 0x1F;
    const CDP_FOOTER_SIZE: i32 = 4;

    let mut cc_count = (input.len() / 3) as i32;
    let space_left = ANC_PAYLOAD_CAP as i32 - p.len() as i32;
    let cc_data_space_left = space_left - CDP_FOOTER_SIZE;
    let max_cc_count = (cc_data_space_left / 3).max(CC_COUNT_MASK);
    if cc_count > max_cc_count {
        cc_count = max_cc_count;
    }
    // other bits are reserved and set to ones
    p[cc_count_idx] = (cc_count as u8) | !CC_COUNT_MASK as u8;
    for i in 0..cc_count as usize {
        let start = i * 3;
        p.push(input[start] | 0xF8); // fill reserved bits with ones
        p.push(input[start + 1]);
        p.push(input[start + 2]);
    }

    const CDP_FOOTER_ID: u8 = 0x74;
    p.push(CDP_FOOTER_ID);
    p.extend_from_slice(&cdp_sequence_cntr.to_be_bytes());
    let packet_checksum_idx = p.len();
    p.push(0);

    anc.data_count = p.len() as u8;
    p[cdp_length_idx] = anc.data_count;

    let mut sum: i32 = 0;
    for &b in &p {
        sum += i32::from(b);
    }
    // set to an 8-bit value such that the sum of the bytes of the whole CDP
    // mod 2^8 is 0
    p[packet_checksum_idx] = (-sum) as u8;

    *cdp_sequence_cntr = cdp_sequence_cntr.wrapping_add(1);
    // cdp_sequence_cntr wraps around at 16-bits
    // (wrapping_add already does)

    anc.payload[..p.len()].copy_from_slice(&p);
    anc_8bit_fill_checksum(&mut anc);

    let coded_anc = anc_8bit_encode(
        9,
        WRAPPING_VANC_FRAME,
        SAMPLE_CODING_8BIT_LUMA,
        &anc,
    )?;
    let size = anc_encode_size(1, std::slice::from_ref(&coded_anc))?;
    let mut out = vec![0u8; size];
    anc_encode(&mut out, 1, &[coded_anc])?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn convert_wraps_like_uint8() {
        assert_eq!(convert(b'0'), 0);
        assert_eq!(convert(b'9'), 9);
        assert_eq!(convert(b'A'), 10);
        assert_eq!(convert(b'F'), 15);
        assert_eq!(convert(b'a'), 10);
        assert_eq!(convert(b'f'), 15);
        // non-alphanumeric characters wrap in uint8_t arithmetic
        assert_eq!(convert(b' '), 0xF0);
        assert_eq!(convert(b':'), 10);
    }

    #[test]
    fn alias_prefixes_match_c_literals() {
        // The first group is a prefix of (FA 00 00 00) repeated.
        assert_eq!(alias_value(16), &[0xFA, 0, 0]);
        assert_eq!(alias_value(17), &[0xFA, 0, 0, 0, 0xFA, 0]);
        assert_eq!(alias_value(24), &CC_PAD[..]);
        assert_eq!(alias_value(25), &[0xFB, 0x80, 0x80]);
        assert_eq!(alias_value(35), &[0]);
        assert!(alias_value(33).is_empty());
    }

    #[test]
    fn probe_skips_leading_newlines() {
        let mut data = b"\r\n\n".to_vec();
        data.extend_from_slice(b"File Format=MacCaption_MCC V2.0\n");
        assert_eq!(MccDemuxer::probe_bytes(&data), 100);
        // Exactly the first 28 bytes are compared: a truncated prefix fails.
        assert_eq!(MccDemuxer::probe_bytes(b"File Format=MacCaption_MCC "), 0);
        assert_eq!(MccDemuxer::probe_bytes(b""), 0);
    }

    #[test]
    fn probe_sniffs_bom_and_read_line_consumes_cr_runs() {
        assert_eq!(
            MccDemuxer::probe_bytes(b"\xEF\xBB\xBFFile Format=MacCaption_MCC V2.0\n"),
            100
        );
        // UTF-16LE BOM + "File Format=MacCaption_MCC V2.0\n" converted by
        // ff_text_init_buf.
        let text = "File Format=MacCaption_MCC V2.0\n";
        let mut data = vec![0xFF, 0xFE];
        for u in text.encode_utf16() {
            data.extend_from_slice(&u.to_le_bytes());
        }
        assert_eq!(MccDemuxer::probe_bytes(&data), 100);

        // ff_subtitles_read_line consumes every CR after a break and one LF.
        let mut io =
            rustmpeg_format_core::avio::MemoryIo::from_slice(b"a\r\r\nb\r\nc\n");
        let mut tr = TextReader::new(&mut io);
        assert_eq!(read_line_c(&mut tr, 4096), b"a");
        assert_eq!(read_line_c(&mut tr, 4096), b"b");
        assert_eq!(read_line_c(&mut tr, 4096), b"c");
    }

    #[test]
    fn bytes_to_hex_aliases() {
        assert_eq!(mcc_bytes_to_hex(&[0xFA, 0, 0], false), b"G");
        assert_eq!(mcc_bytes_to_hex(&[0xFA, 0, 0, 0xFA, 0, 0], false), b"H");
        let nine: Vec<u8> = std::iter::repeat_n([0xFA, 0, 0], 9).flatten().collect();
        assert_eq!(mcc_bytes_to_hex(&nine, false), b"O");
        // Greedy alias stops at the first non-matching group.
        assert_eq!(
            mcc_bytes_to_hex(&[0xFA, 0, 0, 0xFA, 0, 1], false),
            b"GFAZ01"
        );
        assert_eq!(mcc_bytes_to_hex(&[0xFA], false), b"FA");
        assert_eq!(mcc_bytes_to_hex(&[0xFB, 0x80, 0x80], false), b"P");
        assert_eq!(mcc_bytes_to_hex(&[0xFC, 0x80, 0x80], false), b"Q");
        assert_eq!(mcc_bytes_to_hex(&[0xFD, 0x80, 0x80], false), b"R");
        assert_eq!(mcc_bytes_to_hex(&[0x96, 0x69], false), b"S");
        assert_eq!(mcc_bytes_to_hex(&[0x61, 0x01], false), b"T");
        assert_eq!(mcc_bytes_to_hex(&[0x00], false), b"Z");
        // The U alias is opt-in.
        assert_eq!(mcc_bytes_to_hex(&[0xE1, 0, 0, 0], false), b"E1ZZZ");
        assert_eq!(mcc_bytes_to_hex(&[0xE1, 0, 0, 0], true), b"U");
        assert_eq!(mcc_bytes_to_hex(&[0xE1, 0, 0], true), b"E1ZZ");
        // An odd nibble is padded with hex digits, never an alias.
        assert_eq!(mcc_bytes_to_hex(&[0xAB], false), b"AB");
    }

    #[test]
    fn time_code_parsing() {
        let mut tc = MccTimecode::default();
        let mut left = 0usize;
        parse_time_code(b"01:02:03:04\t", &mut left, &mut tc).unwrap();
        assert_eq!((tc.hh, tc.mm, tc.ss, tc.ff), (1, 2, 3, 4));
        assert_eq!((tc.field, tc.line_number), (0, 9));
        assert_eq!(left, 12);

        // ';' is accepted for the seconds/frames separator.
        let mut tc = MccTimecode::default();
        let mut left = 0usize;
        parse_time_code(b"01:02:03;04\t", &mut left, &mut tc).unwrap();
        assert_eq!(tc.ff, 4);

        // Field and line number.
        let mut tc = MccTimecode::default();
        let mut left = 0usize;
        parse_time_code(b"00:00:01:00.1,11\t", &mut left, &mut tc).unwrap();
        assert_eq!((tc.field, tc.line_number), (1, 11));

        // Out-of-range components and missing trailing tab are rejected.
        let mut tc = MccTimecode::default();
        let mut left = 0usize;
        assert_eq!(
            parse_time_code(b"24:00:00:00\t", &mut left, &mut tc),
            Err(AVERROR_INVALIDDATA)
        );
        let mut tc = MccTimecode::default();
        let mut left = 0usize;
        assert_eq!(
            parse_time_code(b"00:00:01:00.2,1\t", &mut left, &mut tc),
            Err(AVERROR_INVALIDDATA)
        );
        let mut tc = MccTimecode::default();
        let mut left = 0usize;
        assert_eq!(
            parse_time_code(b"00:00:01:00", &mut left, &mut tc),
            Err(AVERROR_INVALIDDATA)
        );
    }

    #[test]
    fn utc_tm_matches_civil_calendar() {
        let tm = utc_tm(0);
        assert_eq!((tm.tm_year, tm.tm_mon, tm.tm_mday), (70, 0, 1));
        assert_eq!((tm.tm_hour, tm.tm_min, tm.tm_sec), (0, 0, 0));
        assert_eq!(tm.tm_wday, 4); // Thursday
        let tm = utc_tm(1_577_934_245); // 2020-01-02T03:04:05Z
        assert_eq!((tm.tm_year, tm.tm_mon, tm.tm_mday), (120, 0, 2));
        assert_eq!((tm.tm_hour, tm.tm_min, tm.tm_sec), (3, 4, 5));
        assert_eq!(tm.tm_wday, 4); // Thursday
        let tm = utc_tm(-1);
        assert_eq!((tm.tm_year, tm.tm_mon, tm.tm_mday), (69, 11, 31));
        assert_eq!(tm.tm_wday, 3); // Wednesday
    }

    #[test]
    fn demux_error_at_end_fails_header() {
        // The C read_header returns the last parse error even though earlier
        // lines were queued: a trailing malformed line fails the header.
        let data = b"File Format=MacCaption_MCC V2.0\nTime Code Rate=30\nbad\n";
        let mut demux = MccDemuxer::new();
        let mut ctx = AVFormatContext::new("bad.mcc");
        let mut io = rustmpeg_format_core::avio::MemoryIo::from_slice(data);
        assert_eq!(
            demux.read_header(&mut ctx, &mut io),
            Err(AVERROR_INVALIDDATA)
        );
    }

    #[test]
    fn anc_roundtrip_and_extract() {
        // CDP from the eia608 BSF: 9669 + header + 72 section with 2 triples.
        let mut payload = vec![0x96, 0x69, 14, 0x5F, 0x43, 0x00, 0x07, 0x72, 0x82];
        payload.extend_from_slice(&[0xFC, 0x94, 0x20, 0xFC, 0x94, 0x2F]);
        payload.push(0x74);
        payload.extend_from_slice(&[0x00, 0x07]);
        let mut sum = 0i32;
        for &b in &payload {
            sum += i32::from(b);
        }
        payload.push((-sum) as u8);
        let mut anc = Anc8Bit {
            did: 0x61,
            sdid_or_dbn: 0x01,
            data_count: payload.len() as u8,
            ..Anc8Bit::default()
        };
        anc.payload[..payload.len()].copy_from_slice(&payload);
        anc_8bit_fill_checksum(&mut anc);

        let coded = anc_8bit_encode(9, WRAPPING_VANC_FRAME, SAMPLE_CODING_8BIT_LUMA, &anc).unwrap();
        let size = anc_encode_size(1, std::slice::from_ref(&coded)).unwrap();
        let mut packet = vec![0u8; size];
        anc_encode(&mut packet, 1, std::slice::from_ref(&coded)).unwrap();

        let mut iter = AncIterator::init(&packet).unwrap();
        let coded2 = iter.next().unwrap().unwrap();
        assert!(iter.next().unwrap().is_none());
        assert_eq!(coded2.payload_sample_count, coded.payload_sample_count);
        assert_eq!(
            &coded2.payload[..coded2.payload_array_length as usize],
            &coded.payload[..coded.payload_array_length as usize]
        );

        let mut decoded = Anc8Bit::default();
        anc_8bit_decode(
            &mut decoded,
            coded2.payload_sample_coding,
            coded2.payload_sample_count,
            &coded2.payload,
        )
        .unwrap();
        assert_eq!(decoded.did, 0x61);
        assert_eq!(decoded.sdid_or_dbn, 0x01);
        assert_eq!(decoded.checksum, anc.checksum);
        let mut cc = [0u8; 32];
        let n = anc_8bit_extract_cta_708(&decoded, Some(&mut cc)).unwrap();
        assert_eq!(n, 2);
        assert_eq!(&cc[..6], &[0xFC, 0x94, 0x20, 0xFC, 0x94, 0x2F]);
    }
}
