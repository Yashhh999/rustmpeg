//! MXF SMPTE-436M VBI/ANC parsing - literal port of
//! `libavcodec/smpte_436m.c` (release/9.1).
//!
//! The C module works on raw pointers; this port keeps the same byte layout
//! and validation order with checked slices. `AVPacket` comes from
//! `rustmpeg-util` and `av_grow_packet` from `rustmpeg-codec-core`.
//!
//! `AVSmpte436mCodedAnc::payload_array_length` is the authoritative payload
//! length; the fixed array is `AV_SMPTE_436M_CODED_ANC_PAYLOAD_CAPACITY`
//! (348) bytes, `((0xFF + 4 + 2) / 3) * 4`.

use rustmpeg_codec_core::packet::av_grow_packet;
use rustmpeg_util::error::AVERROR_BUFFER_TOO_SMALL;
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA};
use rustmpeg_util::AVPacket;

/// `AV_SMPTE_291M_ANC_PAYLOAD_CAPACITY`.
pub const AV_SMPTE_291M_ANC_PAYLOAD_CAPACITY: usize = 0xFF;
/// `AV_SMPTE_436M_CODED_ANC_SAMPLE_CAPACITY`.
pub const AV_SMPTE_436M_CODED_ANC_SAMPLE_CAPACITY: usize = AV_SMPTE_291M_ANC_PAYLOAD_CAPACITY + 4;
/// `AV_SMPTE_436M_CODED_ANC_PAYLOAD_CAPACITY`.
pub const AV_SMPTE_436M_CODED_ANC_PAYLOAD_CAPACITY: usize =
    ((AV_SMPTE_436M_CODED_ANC_SAMPLE_CAPACITY + 2) / 3) * 4;

/// `AVERROR(EAGAIN)`.
pub const AVERROR_EAGAIN: i32 = -11;
/// `AVERROR_PATCHWELCOME`.
pub const AVERROR_PATCHWELCOME: i32 = rustmpeg_util::AVERROR_PATCHWELCOME;

/// `AVSmpte436mWrappingType` values.
pub mod wrapping_type {
    pub const VANC_FRAME: i32 = 1;
    pub const VANC_FIELD_1: i32 = 2;
    pub const VANC_FIELD_2: i32 = 3;
    pub const VANC_PROGRESSIVE_FRAME: i32 = 4;
    pub const HANC_FRAME: i32 = 0x11;
    pub const HANC_FIELD_1: i32 = 0x12;
    pub const HANC_FIELD_2: i32 = 0x13;
    pub const HANC_PROGRESSIVE_FRAME: i32 = 0x14;
    pub const MAX: i32 = 0xFF;
}

/// `AVSmpte436mPayloadSampleCoding` values.
pub mod sample_coding {
    pub const ONE_BIT_LUMA: i32 = 1;
    pub const ONE_BIT_COLOR_DIFF: i32 = 2;
    pub const ONE_BIT_LUMA_AND_COLOR_DIFF: i32 = 3;
    pub const EIGHT_BIT_LUMA: i32 = 4;
    pub const EIGHT_BIT_COLOR_DIFF: i32 = 5;
    pub const EIGHT_BIT_LUMA_AND_COLOR_DIFF: i32 = 6;
    pub const TEN_BIT_LUMA: i32 = 7;
    pub const TEN_BIT_COLOR_DIFF: i32 = 8;
    pub const TEN_BIT_LUMA_AND_COLOR_DIFF: i32 = 9;
    pub const EIGHT_BIT_LUMA_WITH_PARITY_ERROR: i32 = 10;
    pub const EIGHT_BIT_COLOR_DIFF_WITH_PARITY_ERROR: i32 = 11;
    pub const EIGHT_BIT_LUMA_AND_COLOR_DIFF_WITH_PARITY_ERROR: i32 = 12;
    pub const MAX: i32 = 0xFF;
}

/// `AVSmpte291mAnc8bit`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AVSmpte291mAnc8bit {
    pub did: u8,
    pub sdid_or_dbn: u8,
    pub data_count: u8,
    pub payload: [u8; AV_SMPTE_291M_ANC_PAYLOAD_CAPACITY],
    pub checksum: u8,
}

impl Default for AVSmpte291mAnc8bit {
    fn default() -> Self {
        Self {
            did: 0,
            sdid_or_dbn: 0,
            data_count: 0,
            payload: [0; AV_SMPTE_291M_ANC_PAYLOAD_CAPACITY],
            checksum: 0,
        }
    }
}

/// `AVSmpte436mCodedAnc`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AVSmpte436mCodedAnc {
    pub line_number: u16,
    pub wrapping_type: i32,
    pub payload_sample_coding: i32,
    pub payload_sample_count: u16,
    pub payload_array_length: u32,
    pub payload: [u8; AV_SMPTE_436M_CODED_ANC_PAYLOAD_CAPACITY],
}

impl Default for AVSmpte436mCodedAnc {
    fn default() -> Self {
        Self {
            line_number: 0,
            wrapping_type: 0,
            payload_sample_coding: 0,
            payload_sample_count: 0,
            payload_array_length: 0,
            payload: [0; AV_SMPTE_436M_CODED_ANC_PAYLOAD_CAPACITY],
        }
    }
}

/// `AVSmpte436mAncIterator` (the C struct holds a raw pointer; the port
/// borrows the remaining bytes).
#[derive(Clone, Copy, Debug)]
pub struct AVSmpte436mAncIterator<'a> {
    pub anc_packets_left: u16,
    pub size_left: i32,
    pub data_left: &'a [u8],
}

fn validate_wrapping_type(wt: i32) -> i32 {
    match wt {
        wrapping_type::VANC_FRAME
        | wrapping_type::VANC_FIELD_1
        | wrapping_type::VANC_FIELD_2
        | wrapping_type::VANC_PROGRESSIVE_FRAME
        | wrapping_type::HANC_FRAME
        | wrapping_type::HANC_FIELD_1
        | wrapping_type::HANC_FIELD_2
        | wrapping_type::HANC_PROGRESSIVE_FRAME => 0,
        _ => AVERROR_INVALIDDATA,
    }
}

fn validate_payload_sample_coding(coding: i32) -> i32 {
    match coding {
        sample_coding::ONE_BIT_LUMA
        | sample_coding::ONE_BIT_COLOR_DIFF
        | sample_coding::ONE_BIT_LUMA_AND_COLOR_DIFF => AVERROR_INVALIDDATA,
        sample_coding::EIGHT_BIT_LUMA
        | sample_coding::EIGHT_BIT_COLOR_DIFF
        | sample_coding::EIGHT_BIT_LUMA_AND_COLOR_DIFF
        | sample_coding::TEN_BIT_LUMA
        | sample_coding::TEN_BIT_COLOR_DIFF
        | sample_coding::TEN_BIT_LUMA_AND_COLOR_DIFF
        | sample_coding::EIGHT_BIT_LUMA_WITH_PARITY_ERROR
        | sample_coding::EIGHT_BIT_COLOR_DIFF_WITH_PARITY_ERROR
        | sample_coding::EIGHT_BIT_LUMA_AND_COLOR_DIFF_WITH_PARITY_ERROR => 0,
        _ => AVERROR_INVALIDDATA,
    }
}

/// `av_smpte_436m_coded_anc_validate`.
pub fn av_smpte_436m_coded_anc_validate(anc: &AVSmpte436mCodedAnc) -> i32 {
    let ret = validate_wrapping_type(anc.wrapping_type);
    if ret < 0 {
        return ret;
    }
    let ret = validate_payload_sample_coding(anc.payload_sample_coding);
    if ret < 0 {
        return ret;
    }
    if anc.payload_array_length as usize > AV_SMPTE_436M_CODED_ANC_PAYLOAD_CAPACITY {
        return AVERROR_INVALIDDATA;
    }
    let ret = av_smpte_436m_coded_anc_payload_size(anc.payload_sample_coding, anc.payload_sample_count);
    if ret < 0 {
        return ret;
    }
    if anc.payload_array_length < ret as u32 {
        return AVERROR_INVALIDDATA;
    }
    0
}

/// `AV_RB16`.
fn rb16(p: &[u8]) -> u16 {
    u16::from_be_bytes([*p.first().unwrap_or(&0), *p.get(1).unwrap_or(&0)])
}
/// `AV_RB32`.
fn rb32(p: &[u8]) -> u32 {
    u32::from_be_bytes([
        *p.first().unwrap_or(&0),
        *p.get(1).unwrap_or(&0),
        *p.get(2).unwrap_or(&0),
        *p.get(3).unwrap_or(&0),
    ])
}

/// `SMPTE_436M_ANC_ENTRY_HEADER_SIZE`.
const SMPTE_436M_ANC_ENTRY_HEADER_SIZE: usize = 2 + 1 + 1 + 2 + 4 + 4;

/// `smpte_436m_anc_decode_entry`: returns bytes read or AVERROR.
fn smpte_436m_anc_decode_entry(input: &[u8], size: i32, anc: &mut AVSmpte436mCodedAnc) -> i32 {
    if size < 0 || SMPTE_436M_ANC_ENTRY_HEADER_SIZE > size as usize || input.len() < SMPTE_436M_ANC_ENTRY_HEADER_SIZE {
        return AVERROR_INVALIDDATA;
    }
    let mut inpos = 0usize;
    let mut needed_size = SMPTE_436M_ANC_ENTRY_HEADER_SIZE;
    anc.line_number = rb16(&input[inpos..]);
    inpos += 2;
    anc.wrapping_type = input[inpos] as i32;
    inpos += 1;
    anc.payload_sample_coding = input[inpos] as i32;
    inpos += 1;
    anc.payload_sample_count = rb16(&input[inpos..]);
    inpos += 2;
    anc.payload_array_length = rb32(&input[inpos..]);
    inpos += 4;
    let payload_array_element_size = rb32(&input[inpos..]);
    inpos += 4;
    if payload_array_element_size != 1 {
        return AVERROR_INVALIDDATA;
    }
    needed_size += anc.payload_array_length as usize;
    // `needed_size > size` with size >= 0; the C addition wraps in int only
    // for absurd lengths, which are rejected by the capacity check as well.
    if needed_size > size as usize {
        return AVERROR_INVALIDDATA;
    }
    if anc.payload_array_length as usize > AV_SMPTE_436M_CODED_ANC_PAYLOAD_CAPACITY {
        return AVERROR_INVALIDDATA;
    }
    let len = anc.payload_array_length as usize;
    if input.len() < inpos + len {
        return AVERROR_INVALIDDATA;
    }
    anc.payload[..len].copy_from_slice(&input[inpos..inpos + len]);
    let ret = av_smpte_436m_coded_anc_validate(anc);
    if ret < 0 {
        return ret;
    }
    needed_size as i32
}

/// `smpte_436m_anc_encode_entry`: returns bytes written (or that would be
/// written for `out == None`) or AVERROR.
fn smpte_436m_anc_encode_entry(
    out: Option<&mut [u8]>,
    size: i32,
    anc: &AVSmpte436mCodedAnc,
) -> i32 {
    if anc.payload_array_length as usize > AV_SMPTE_436M_CODED_ANC_PAYLOAD_CAPACITY {
        return AVERROR_INVALIDDATA;
    }
    let needed_size = SMPTE_436M_ANC_ENTRY_HEADER_SIZE + anc.payload_array_length as usize;
    let Some(out) = out else {
        return needed_size as i32;
    };
    if size < 0 || needed_size > size as usize || out.len() < needed_size {
        return AVERROR_BUFFER_TOO_SMALL;
    }
    let mut o = 0usize;
    out[o..o + 2].copy_from_slice(&anc.line_number.to_be_bytes());
    o += 2;
    out[o] = anc.wrapping_type as u8;
    o += 1;
    out[o] = anc.payload_sample_coding as u8;
    o += 1;
    out[o..o + 2].copy_from_slice(&anc.payload_sample_count.to_be_bytes());
    o += 2;
    out[o..o + 4].copy_from_slice(&anc.payload_array_length.to_be_bytes());
    o += 4;
    out[o..o + 4].copy_from_slice(&1u32.to_be_bytes()); // payload_array_element_size
    o += 4;
    let len = anc.payload_array_length as usize;
    out[o..o + len].copy_from_slice(&anc.payload[..len]);
    needed_size as i32
}

/// `av_smpte_436m_anc_encode`.
pub fn av_smpte_436m_anc_encode(
    mut out: Option<&mut [u8]>,
    size: i32,
    anc_packet_count: i32,
    anc_packets: &[AVSmpte436mCodedAnc],
) -> i32 {
    if anc_packet_count < 0 || anc_packet_count >= (1 << 16) || size < 0 {
        return AVERROR_INVALIDDATA;
    }

    let mut needed_size = 2i32;
    let mut pos = 0usize;
    let mut remaining = size;
    if let Some(buf) = out.as_deref_mut() {
        if remaining < needed_size {
            return AVERROR_BUFFER_TOO_SMALL;
        }
        if buf.len() < 2 {
            return AVERROR_BUFFER_TOO_SMALL;
        }
        buf[0..2].copy_from_slice(&(anc_packet_count as u16).to_be_bytes());
        pos += 2;
        remaining -= 2;
    }
    for i in 0..anc_packet_count as usize {
        let ret = smpte_436m_anc_encode_entry(
            out.as_deref_mut().map(|b| &mut b[pos..]),
            remaining,
            &anc_packets[i],
        );
        if ret < 0 {
            return ret;
        }
        needed_size += ret;
        if out.is_some() {
            remaining -= ret;
            pos += ret as usize;
        }
    }
    needed_size
}

/// `av_smpte_436m_anc_append`.
pub fn av_smpte_436m_anc_append(
    pkt: &mut AVPacket,
    anc_packet_count: i32,
    anc_packets: &[AVSmpte436mCodedAnc],
) -> i32 {
    let mut final_packet_count = 0i32;
    let mut write_start = 2usize;
    if pkt.size() >= 2 {
        final_packet_count = rb16(pkt.data()) as i32;
        write_start = pkt.size();
    } else if pkt.size() != 0 {
        return AVERROR_INVALIDDATA;
    }
    if anc_packet_count < 0 || anc_packet_count >= (1 << 16) {
        return AVERROR_INVALIDDATA;
    }
    final_packet_count += anc_packet_count;
    if final_packet_count >= (1 << 16) {
        return AVERROR_INVALIDDATA;
    }
    let mut additional_size = write_start as i32 - pkt.size() as i32;
    for i in 0..anc_packet_count as usize {
        let ret = smpte_436m_anc_encode_entry(None, 0, &anc_packets[i]);
        if ret < 0 {
            return ret;
        }
        additional_size += ret;
    }
    let ret = av_grow_packet(pkt, additional_size);
    if ret < 0 {
        return ret;
    }
    for i in 0..anc_packet_count as usize {
        let cur_size = pkt.size();
        let buf = pkt.make_writable();
        let start = write_start.min(buf.len());
        let ret = smpte_436m_anc_encode_entry(
            Some(&mut buf[start..]),
            (cur_size - write_start) as i32,
            &anc_packets[i],
        );
        // av_assert0(ret >= 0): the buffer was grown to fit every packet.
        debug_assert!(ret >= 0);
        write_start += ret.max(0) as usize;
    }
    let buf = pkt.make_writable();
    buf[0..2].copy_from_slice(&(final_packet_count as u16).to_be_bytes());
    0
}

/// `av_smpte_436m_anc_iter_init`.
pub fn av_smpte_436m_anc_iter_init<'a>(
    iter: &mut AVSmpte436mAncIterator<'a>,
    buf: &'a [u8],
    buf_size: i32,
) -> i32 {
    if buf_size < 2 {
        return AVERROR_INVALIDDATA;
    }
    *iter = AVSmpte436mAncIterator {
        anc_packets_left: rb16(buf),
        size_left: buf_size - 2,
        data_left: &buf[2..],
    };
    if iter.anc_packets_left as i32 > iter.size_left {
        return AVERROR_INVALIDDATA;
    }
    0
}

/// `av_smpte_436m_anc_iter_next`.
pub fn av_smpte_436m_anc_iter_next(
    iter: &mut AVSmpte436mAncIterator<'_>,
    anc: &mut AVSmpte436mCodedAnc,
) -> i32 {
    if iter.anc_packets_left == 0 {
        return AVERROR_EOF;
    }
    iter.anc_packets_left -= 1;
    let ret = smpte_436m_anc_decode_entry(iter.data_left, iter.size_left, anc);
    if ret < 0 {
        iter.anc_packets_left = 0;
        return ret;
    }
    let ret = ret as usize;
    iter.data_left = &iter.data_left[ret.min(iter.data_left.len())..];
    iter.size_left -= ret as i32;
    0
}

/// `av_smpte_436m_coded_anc_payload_size`.
pub fn av_smpte_436m_coded_anc_payload_size(sample_coding: i32, sample_count: u16) -> i32 {
    if sample_count as usize > AV_SMPTE_436M_CODED_ANC_SAMPLE_CAPACITY {
        return AVERROR_INVALIDDATA;
    }
    match sample_coding {
        sample_coding::ONE_BIT_LUMA
        | sample_coding::ONE_BIT_COLOR_DIFF
        | sample_coding::ONE_BIT_LUMA_AND_COLOR_DIFF => AVERROR_INVALIDDATA,
        sample_coding::EIGHT_BIT_LUMA
        | sample_coding::EIGHT_BIT_COLOR_DIFF
        | sample_coding::EIGHT_BIT_LUMA_AND_COLOR_DIFF
        | sample_coding::EIGHT_BIT_LUMA_WITH_PARITY_ERROR
        | sample_coding::EIGHT_BIT_COLOR_DIFF_WITH_PARITY_ERROR
        | sample_coding::EIGHT_BIT_LUMA_AND_COLOR_DIFF_WITH_PARITY_ERROR => {
            // "The Payload Byte Array shall be padded to achieve UInt32
            // alignment."
            (sample_count as i32 + 3) & -4
        }
        sample_coding::TEN_BIT_LUMA
        | sample_coding::TEN_BIT_COLOR_DIFF
        | sample_coding::TEN_BIT_LUMA_AND_COLOR_DIFF => {
            4 * ((sample_count as i32 + 2) / 3)
        }
        _ => AVERROR_INVALIDDATA,
    }
}

/// `av_smpte_291m_anc_8bit_decode`.
pub fn av_smpte_291m_anc_8bit_decode(
    out: &mut AVSmpte291mAnc8bit,
    sample_coding: i32,
    sample_count: u16,
    payload: &[u8],
) -> i32 {
    match sample_coding {
        sample_coding::ONE_BIT_LUMA
        | sample_coding::ONE_BIT_COLOR_DIFF
        | sample_coding::ONE_BIT_LUMA_AND_COLOR_DIFF => AVERROR_INVALIDDATA,
        sample_coding::EIGHT_BIT_LUMA
        | sample_coding::EIGHT_BIT_COLOR_DIFF
        | sample_coding::EIGHT_BIT_LUMA_AND_COLOR_DIFF
        | sample_coding::EIGHT_BIT_LUMA_WITH_PARITY_ERROR
        | sample_coding::EIGHT_BIT_COLOR_DIFF_WITH_PARITY_ERROR
        | sample_coding::EIGHT_BIT_LUMA_AND_COLOR_DIFF_WITH_PARITY_ERROR => {
            if sample_count < 3 {
                return AVERROR_INVALIDDATA;
            }
            out.did = payload[0];
            out.sdid_or_dbn = payload[1];
            out.data_count = payload[2];
            if sample_count < out.data_count as u16 + 3 {
                return AVERROR_INVALIDDATA;
            }
            let n = out.data_count as usize;
            if payload.len() < 3 + n {
                return AVERROR_INVALIDDATA;
            }
            out.payload[..n].copy_from_slice(&payload[3..3 + n]);
            // the checksum isn't stored in 8-bit mode, so calculate it.
            av_smpte_291m_anc_8bit_fill_checksum(out);
            0
        }
        sample_coding::TEN_BIT_LUMA
        | sample_coding::TEN_BIT_COLOR_DIFF
        | sample_coding::TEN_BIT_LUMA_AND_COLOR_DIFF => {
            // C logs "decoding an ANC packet using the 10-bit SMPTE 436M
            // sample coding isn't implemented."
            AVERROR_PATCHWELCOME
        }
        _ => AVERROR_INVALIDDATA,
    }
}

/// `av_smpte_291m_anc_8bit_fill_checksum`.
pub fn av_smpte_291m_anc_8bit_fill_checksum(anc: &mut AVSmpte291mAnc8bit) {
    let mut checksum = anc.did.wrapping_add(anc.sdid_or_dbn).wrapping_add(anc.data_count);
    for i in 0..anc.data_count as usize {
        checksum = checksum.wrapping_add(anc.payload[i]);
    }
    anc.checksum = checksum;
}

/// `av_smpte_291m_anc_8bit_get_sample_count`.
pub fn av_smpte_291m_anc_8bit_get_sample_count(anc: &AVSmpte291mAnc8bit, sample_coding: i32) -> i32 {
    match sample_coding {
        sample_coding::ONE_BIT_LUMA
        | sample_coding::ONE_BIT_COLOR_DIFF
        | sample_coding::ONE_BIT_LUMA_AND_COLOR_DIFF => AVERROR_INVALIDDATA,
        sample_coding::EIGHT_BIT_LUMA
        | sample_coding::EIGHT_BIT_COLOR_DIFF
        | sample_coding::EIGHT_BIT_LUMA_AND_COLOR_DIFF
        | sample_coding::EIGHT_BIT_LUMA_WITH_PARITY_ERROR
        | sample_coding::EIGHT_BIT_COLOR_DIFF_WITH_PARITY_ERROR
        | sample_coding::EIGHT_BIT_LUMA_AND_COLOR_DIFF_WITH_PARITY_ERROR => {
            // 3 for did, sdid_or_dbn, and data_count; checksum isn't stored
            // in 8-bit modes
            3 + anc.data_count as i32
        }
        sample_coding::TEN_BIT_LUMA
        | sample_coding::TEN_BIT_COLOR_DIFF
        | sample_coding::TEN_BIT_LUMA_AND_COLOR_DIFF => {
            // C logs "encoding an ANC packet using the 10-bit SMPTE 436M
            // sample coding isn't implemented."
            AVERROR_PATCHWELCOME
        }
        _ => AVERROR_INVALIDDATA,
    }
}

/// `av_smpte_291m_anc_8bit_encode`.
pub fn av_smpte_291m_anc_8bit_encode(
    out: &mut AVSmpte436mCodedAnc,
    line_number: u16,
    wrapping_type: i32,
    sample_coding: i32,
    payload: &AVSmpte291mAnc8bit,
) -> i32 {
    out.line_number = line_number;
    out.wrapping_type = wrapping_type;
    out.payload_sample_coding = sample_coding;

    let ret = av_smpte_291m_anc_8bit_get_sample_count(payload, sample_coding);
    if ret < 0 {
        return ret;
    }
    out.payload_sample_count = ret as u16;

    let ret = av_smpte_436m_coded_anc_payload_size(sample_coding, out.payload_sample_count);
    if ret < 0 {
        return ret;
    }
    out.payload_array_length = ret as u32;

    match sample_coding {
        sample_coding::ONE_BIT_LUMA
        | sample_coding::ONE_BIT_COLOR_DIFF
        | sample_coding::ONE_BIT_LUMA_AND_COLOR_DIFF => AVERROR_INVALIDDATA,
        sample_coding::EIGHT_BIT_LUMA
        | sample_coding::EIGHT_BIT_COLOR_DIFF
        | sample_coding::EIGHT_BIT_LUMA_AND_COLOR_DIFF
        | sample_coding::EIGHT_BIT_LUMA_WITH_PARITY_ERROR
        | sample_coding::EIGHT_BIT_COLOR_DIFF_WITH_PARITY_ERROR
        | sample_coding::EIGHT_BIT_LUMA_AND_COLOR_DIFF_WITH_PARITY_ERROR => {
            let len = out.payload_array_length as usize;
            // fill trailing padding with zeros
            // av_assert0(out->payload_array_length >= 4)
            debug_assert!(len >= 4);
            if len < 4 {
                return AVERROR_INVALIDDATA;
            }
            out.payload[len - 4..len].fill(0);

            out.payload[0] = payload.did;
            out.payload[1] = payload.sdid_or_dbn;
            out.payload[2] = payload.data_count;

            let n = payload.data_count as usize;
            out.payload[3..3 + n].copy_from_slice(&payload.payload[..n]);
            0
        }
        sample_coding::TEN_BIT_LUMA
        | sample_coding::TEN_BIT_COLOR_DIFF
        | sample_coding::TEN_BIT_LUMA_AND_COLOR_DIFF => AVERROR_PATCHWELCOME,
        _ => AVERROR_INVALIDDATA,
    }
}

/// `GetByteContext` with the `bytestream2` checked-read semantics: reads
/// past the end return 0 and never advance the cursor.
struct GetByteContext<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> GetByteContext<'a> {
    /// `bytestream2_init`.
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    /// `bytestream2_get_byte`.
    fn get_byte(&mut self) -> u8 {
        match self.buf.get(self.pos) {
            Some(&b) => {
                self.pos += 1;
                b
            }
            None => 0,
        }
    }

    /// `bytestream2_get_be16`.
    fn get_be16(&mut self) -> u16 {
        ((self.get_byte() as u16) << 8) | self.get_byte() as u16
    }

    /// `bytestream2_skip`.
    fn skip(&mut self, n: usize) {
        self.pos = self.pos.saturating_add(n).min(self.buf.len());
    }

    /// `bytestream2_get_bytes_left`.
    fn bytes_left(&self) -> usize {
        self.buf.len() - self.pos
    }

    /// `bytestream2_get_bufferu`: unchecked copy (the caller checked the
    /// size first in C; here a short buffer copies what is available).
    fn get_bufferu(&mut self, dst: &mut [u8]) -> usize {
        let n = dst.len().min(self.bytes_left());
        dst[..n].copy_from_slice(&self.buf[self.pos..self.pos + n]);
        self.pos += n;
        n
    }
}

/// `AV_SMPTE_291M_ANC_DID_CTA_708`.
pub const AV_SMPTE_291M_ANC_DID_CTA_708: u8 = 0x61;
/// `AV_SMPTE_291M_ANC_SDID_CTA_708`.
pub const AV_SMPTE_291M_ANC_SDID_CTA_708: u8 = 0x1;

/// `av_smpte_291m_anc_8bit_extract_cta_708`: returns `cc_count` on success.
pub fn av_smpte_291m_anc_8bit_extract_cta_708(
    anc: &AVSmpte291mAnc8bit,
    cc_data: Option<&mut [u8]>,
) -> i32 {
    if anc.did != AV_SMPTE_291M_ANC_DID_CTA_708 || anc.sdid_or_dbn != AV_SMPTE_291M_ANC_SDID_CTA_708 {
        return AVERROR_EAGAIN;
    }
    let mut gb = GetByteContext::new(&anc.payload[..anc.data_count as usize]);
    // based on Caption Distribution Packet (CDP) Definition:
    // https://pub.smpte.org/latest/st334-2/st0334-2-2015.pdf
    let cdp_identifier = gb.get_be16();
    if cdp_identifier != 0x9669 {
        // CDPs always have this value
        return AVERROR_INVALIDDATA;
    }
    gb.get_byte(); // cdp_length
    gb.get_byte(); // cdp_frame_rate and reserved
    gb.get_byte(); // flags
    gb.get_be16(); // cdp_hdr_sequence_cntr
    let mut section_id = gb.get_byte() as u32;

    const TIME_CODE_SECTION_ID: u32 = 0x71;
    if section_id == TIME_CODE_SECTION_ID {
        gb.skip(4); // skip time code section
        section_id = gb.get_byte() as u32;
    }
    const CC_DATA_SECTION_ID: u32 = 0x72;
    if section_id == CC_DATA_SECTION_ID {
        if gb.bytes_left() < 1 {
            return AVERROR_INVALIDDATA; // too_short
        }
        // 0x1F for lower 5 bits, upper 3 bits are marker bits
        let cc_count = (gb.get_byte() & 0x1F) as usize;
        let data_length = cc_count * 3; // EIA-608/CTA-708 triples are 3 bytes
        if gb.bytes_left() < data_length {
            return AVERROR_INVALIDDATA; // too_short
        }
        if let Some(cc_data) = cc_data {
            let n = data_length.min(cc_data.len());
            gb.get_bufferu(&mut cc_data[..n]);
        }
        return cc_count as i32;
    }
    AVERROR_EAGAIN
}
