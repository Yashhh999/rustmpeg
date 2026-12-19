//! `libavformat/nal.c` -- NAL helper functions for muxers (FFmpeg
//! release/9.1).
//!
//! Ported literally:
//! - `nal_find_startcode_internal` / [`ff_nal_find_startcode`]
//! - `nal_parse_units` (both the `AVIOContext` and the [`NaluList`] variants)
//! - [`ff_nal_parse_units`], [`ff_nal_units_create_list`],
//!   [`ff_nal_units_write_list`], [`ff_nal_parse_units_buf`]
//! - [`ff_nal_mp4_find_startcode`]
//! - [`ff_nal_unit_extract_rbsp`]
//!
//! # Rust model
//!
//! * C pointers into the input are byte offsets (`i64`); reads outside the
//!   slice return 0, which is what the C code sees in the
//!   `AV_INPUT_BUFFER_PADDING_SIZE` zero padding it requires.
//! * The alignment prologue of `nal_find_startcode_internal` only affects
//!   performance (the word check examines every possible start offset inside
//!   its four-byte window), so the port models the pointer as 4-aligned and
//!   keeps the three-phase structure.
//! * `NALUList.nalus` is a `Vec<Nalu>`; `av_fast_realloc` growth becomes
//!   `Vec::push` and the C `SIZE_MAX / sizeof(NALU)` overflow guard is kept.
//! * `AVERROR(ENOMEM)` from `av_malloc` is not modellable (`Vec` aborts on
//!   OOM); [`ff_nal_unit_extract_rbsp`] therefore returns the buffer directly
//!   instead of a nullable pointer.
//!
//! # Limits
//!
//! * [`ff_nal_unit_extract_rbsp`] takes the C `uint32_t src_len` from the
//!   slice length; inputs above `UINT32_MAX` are outside the C contract.
//! * `nal_parse_units` requires at least one sink (`pb` or `list`); the C
//!   code dereferences a NULL list otherwise.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::must_use_candidate
)]

use crate::aviobuf::{AV_INPUT_BUFFER_PADDING_SIZE, AVIOContext};
use rustmpeg_util::error::averror;

use crate::errno::ERANGE;

/// `NALU`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Nalu {
    pub offset: i32,
    pub size: u32,
}

/// `NALUList`.
#[derive(Debug, Clone, Default)]
pub struct NaluList {
    pub nalus: Vec<Nalu>,
}

impl NaluList {
    /// `nb_nalus`.
    #[must_use]
    pub fn nb_nalus(&self) -> usize {
        self.nalus.len()
    }
}

/// Zero-padded byte read (`p[i]` where the C buffer has zero padding).
#[inline]
fn at(buf: &[u8], i: i64) -> u8 {
    if i >= 0 {
        buf.get(i as usize).copied().unwrap_or(0)
    } else {
        0
    }
}

/// `nal_find_startcode_internal()`: first `00 00 01` starting before `end`.
fn nal_find_startcode_internal(buf: &[u8], p0: i64, end0: i64) -> i64 {
    let mut p = p0;
    let mut end = end0 - 3;

    // `a = p + 4 - (p & 3)`: alignment is modelled as 0 -> a = p + 4.
    let a = p + 4;
    while p < a && p < end {
        if at(buf, p) == 0 && at(buf, p + 1) == 0 && at(buf, p + 2) == 1 {
            return p;
        }
        p += 1;
    }

    end -= 3;
    while p < end {
        let x = u32::from_le_bytes([
            at(buf, p),
            at(buf, p + 1),
            at(buf, p + 2),
            at(buf, p + 3),
        ]);
        if (x.wrapping_sub(0x0101_0101) & !x & 0x8080_8080) != 0 {
            if at(buf, p + 1) == 0 {
                if at(buf, p) == 0 && at(buf, p + 2) == 1 {
                    return p;
                }
                if at(buf, p + 2) == 0 && at(buf, p + 3) == 1 {
                    return p + 1;
                }
            }
            if at(buf, p + 3) == 0 {
                if at(buf, p + 2) == 0 && at(buf, p + 4) == 1 {
                    return p + 2;
                }
                if at(buf, p + 4) == 0 && at(buf, p + 5) == 1 {
                    return p + 3;
                }
            }
        }
        p += 4;
    }

    end += 3;
    while p < end {
        if at(buf, p) == 0 && at(buf, p + 1) == 0 && at(buf, p + 2) == 1 {
            return p;
        }
        p += 1;
    }

    end + 3
}

/// `ff_nal_find_startcode()`: like the internal search, but extend a 3-byte
/// start code backwards over a preceding zero (4-byte start code).
#[must_use]
pub fn ff_nal_find_startcode(buf: &[u8], p: i64, end: i64) -> i64 {
    let out = nal_find_startcode_internal(buf, p, end);
    if p < out && out < end && at(buf, out - 1) == 0 {
        out - 1
    } else {
        out
    }
}

/// `nal_parse_units()`: split Annex B into length-prefixed NAL units, writing
/// them to `pb` or recording them in `list`.
fn nal_parse_units<O>(
    mut pb: Option<&mut AVIOContext<O>>,
    mut list: Option<&mut NaluList>,
    buf_in: &[u8],
) -> i32 {
    let pos: i64 = 0;
    let end = buf_in.len() as i64;
    let mut size: i32 = 0;

    let mut nal_start = ff_nal_find_startcode(buf_in, pos, end);
    loop {
        // while (nal_start < end && !*(nal_start++));
        while nal_start < end {
            let b = at(buf_in, nal_start);
            nal_start += 1;
            if b != 0 {
                break;
            }
        }
        if nal_start == end {
            break;
        }

        let nal_end = ff_nal_find_startcode(buf_in, nal_start, end);
        let mut nalu_size = (nal_end - nal_start) as usize;
        while nalu_size > 0 && at(buf_in, nal_start + nalu_size as i64 - 1) == 0 {
            nalu_size -= 1;
        }

        if let Some(pb) = pb.as_mut() {
            pb.avio_wb32(nalu_size as u32);
            pb.avio_write(&buf_in[nal_start as usize..nal_start as usize + nalu_size]);
        } else if let Some(list) = list.as_mut() {
            let nalu_limit = usize::MAX / std::mem::size_of::<Nalu>();
            if list.nalus.len() >= nalu_limit {
                return averror(ERANGE);
            }
            list.nalus.push(Nalu {
                offset: nal_start as i32,
                size: nalu_size as u32,
            });
        }

        size = size.wrapping_add(4).wrapping_add(nalu_size as i32);
        nal_start = nal_end;
    }
    size
}

/// `ff_nal_parse_units()`: write the Annex B input as length-prefixed NAL
/// units.
pub fn ff_nal_parse_units<O>(pb: &mut AVIOContext<O>, buf_in: &[u8]) -> i32 {
    nal_parse_units(Some(pb), None, buf_in)
}

/// `ff_nal_units_create_list()`.
pub fn ff_nal_units_create_list(list: &mut NaluList, buf: &[u8]) -> i32 {
    list.nalus.clear();
    nal_parse_units::<()>(None, Some(list), buf)
}

/// `ff_nal_units_write_list()`.
pub fn ff_nal_units_write_list<O>(list: &NaluList, pb: &mut AVIOContext<O>, buf: &[u8]) {
    for nalu in &list.nalus {
        pb.avio_wb32(nalu.size);
        let start = nalu.offset as usize;
        pb.avio_write(&buf[start..start + nalu.size as usize]);
    }
}

/// `ff_nal_parse_units_buf()`: returns the C `*size` and the mp4-style
/// length-prefixed buffer (which carries `AV_INPUT_BUFFER_PADDING_SIZE` zero
/// padding; only the first `size` bytes are payload).
///
/// The C function returns 0 unconditionally and hands back the dynamic
/// buffer; the buffer and its size are the return value here.
#[must_use]
pub fn ff_nal_parse_units_buf(buf_in: &[u8]) -> (i32, Vec<u8>) {
    let mut pb = crate::aviobuf::avio_open_dyn_buf();
    ff_nal_parse_units(&mut pb, buf_in);
    crate::aviobuf::avio_close_dyn_buf(pb)
}

/// `ff_nal_mp4_find_startcode()`: skip a `nal_length_size`-byte length prefix
/// and return the position just past that NAL, or `None` when the length does
/// not fit in the remaining bytes.
#[must_use]
pub fn ff_nal_mp4_find_startcode(
    buf: &[u8],
    start: usize,
    nal_length_size: i32,
) -> Option<usize> {
    let end = buf.len();
    if end - start < nal_length_size.max(0) as usize {
        return None;
    }
    let mut res: u32 = 0;
    let mut pos = start;
    let mut n = nal_length_size;
    while n > 0 {
        res = (res << 8) | u32::from(buf[pos]);
        pos += 1;
        n -= 1;
    }
    // C compares the unsigned length against the pointer difference
    // (converted to size_t); a huge length never fits.
    if u64::from(res) > (end - pos) as u64 {
        return None;
    }
    Some(pos + res as usize)
}

/// `ff_nal_unit_extract_rbsp()`: strip emulation-prevention bytes after the
/// first `header_len` bytes and zero-pad the result.
///
/// Returns `(buffer, dst_len)`; `buffer.len() == dst_len +
/// AV_INPUT_BUFFER_PADDING_SIZE` exactly like the C allocation.
#[must_use]
pub fn ff_nal_unit_extract_rbsp(src: &[u8], header_len: i32) -> (Vec<u8>, u32) {
    let src_len = src.len();
    let mut dst = vec![0u8; src_len + AV_INPUT_BUFFER_PADDING_SIZE as usize];

    let mut i: usize = 0;
    let mut len: usize = 0;
    // NAL unit header
    while (i as i32) < header_len && i < src_len {
        dst[len] = src[i];
        len += 1;
        i += 1;
    }

    while i + 2 < src_len {
        if src[i] == 0 && src[i + 1] == 0 && src[i + 2] == 3 {
            dst[len] = src[i];
            len += 1;
            dst[len] = src[i + 1];
            len += 1;
            i += 3; // remove emulation_prevention_three_byte
        } else {
            dst[len] = src[i];
            len += 1;
            i += 1;
        }
    }
    while i < src_len {
        dst[len] = src[i];
        len += 1;
        i += 1;
    }

    // memset(dst + len, 0, AV_INPUT_BUFFER_PADDING_SIZE) is already zeroed.
    (dst, len as u32)
}
