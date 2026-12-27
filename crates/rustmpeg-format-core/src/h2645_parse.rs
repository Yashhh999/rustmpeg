//! `libavformat/h2645_parse.c` -- which is a one-line `#include` of
//! `libavcodec/h2645_parse.c`, the H.264/HEVC/VVC/LCEVC common NAL
//! splitting code (FFmpeg release/9.1).
//!
//! Ported literally:
//! - [`ff_h2645_extract_rbsp`] (the `HAVE_FAST_UNALIGNED && HAVE_FAST_64BIT`
//!   word-at-a-time path, which is what x86 builds use)
//! - [`ff_h2645_packet_split`], [`ff_h2645_unit_requires_zero_byte`]
//! - [`get_nalsize`] (the `h2645_parse.h` inline)
//! - the four NAL-header parsers (`h264`/`hevc`/`vvc`/`lcevc`) and
//!   [`get_bit_length`]
//! - the NAL type constants (`H264_NAL_*`, `HEVC_NAL_*`, `VVC_*`,
//!   `LCEVC_*`) and the `H2645_FLAG_*` flags
//!
//! # Rust model
//!
//! * The C `H2645NAL.data` / `raw_data` are pointers into either the caller's
//!   input buffer (zero-copy) or the packet's `rbsp_buffer`. Rust cannot hold
//!   those borrows next to the owning `H2645Packet`, so each [`H2645Nal`]
//!   owns a `Vec<u8>` copy of its unescaped `data` and its `raw_data`.
//!   Callers that need the bytes read `nal.data` / `nal.raw_data`.
//! * The C `H2645NAL.gb` (`GetBitContext`) is modelled by [`H2645Nal::gb_index`]
//!   plus [`H2645Nal::gb`], which rebuilds an equivalent [`GetBits`] over the
//!   owned `data` and fast-forwards to the stored bit index. The header
//!   parsers store the resulting index back, exactly like the C mutates
//!   `nal->gb`.
//! * `H2645RBSP.rbsp_buffer` is kept as the C-style growable buffer (with the
//!   upstream `rbsp_buffer_size += si` gap accounting) so the allocation
//!   sizing is faithful, but NALs do not borrow it.
//! * `H2645_FLAG_USE_REF` / `rbsp_buffer_ref` (the reference-counted
//!   `AVBufferRef` variant) is not modelled: the buffer is always owned.
//! * `get_nalsize`'s `logctx` and all `av_log` calls are dropped (no log
//!   callback in this crate).
//!
//! # Documented skips
//!
//! * The NAL type *name* tables (`h264_nal_type_name` etc.) are logging-only
//!   and are not ported.
//! * `av_assert*` checks are omitted (they only guard internal invariants).
//! * `AVERROR(ENOMEM)` from `av_malloc`/`av_fast_realloc` is not modellable
//!   (`Vec` aborts on OOM); the corresponding error paths disappear.
//!
//! # Limits
//!
//! * The C `int length` / `nal_length_size` are taken from slice lengths /
//!   arguments; inputs above `INT_MAX` are outside the C contract.
//! * [`ff_h2645_extract_rbsp`] reads up to 8 bytes past `length` (the C
//!   `AV_RN64` word read); callers must provide the
//!   `AV_INPUT_BUFFER_PADDING_SIZE` zero padding, exactly like C. The Rust
//!   helper zero-fills past the slice end, so a shorter slice is safe but a
//!   caller relying on the padding bytes being *read* (not just zero) must
//!   pass them.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::missing_errors_doc,
    clippy::must_use_candidate,
    clippy::similar_names,
    clippy::too_many_lines
)]

use std::mem::size_of;

use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_HEVC, AV_CODEC_ID_H264, AV_CODEC_ID_LCEVC, AV_CODEC_ID_VVC,
};
use rustmpeg_util::char::ff_ctz;
use rustmpeg_util::error::AVERROR_INVALIDDATA;

use crate::aviobuf::AV_INPUT_BUFFER_PADDING_SIZE;
use crate::bits::GetBits;
use crate::errno::ERANGE;

/// `MAX_MBPAIR_SIZE` (h2645_parse.h).
pub const MAX_MBPAIR_SIZE: usize = 256 * 1024;

/// `H2645_FLAG_IS_NALFF` (h2645_parse.h).
pub const H2645_FLAG_IS_NALFF: i32 = 1 << 0;
/// `H2645_FLAG_SMALL_PADDING` (h2645_parse.h).
pub const H2645_FLAG_SMALL_PADDING: i32 = 1 << 1;
/// `H2645_FLAG_USE_REF` (h2645_parse.h).
pub const H2645_FLAG_USE_REF: i32 = 1 << 2;

// ---------------------------------------------------------------------------
// libavcodec/h264.h NAL types
// ---------------------------------------------------------------------------

pub const H264_NAL_UNSPECIFIED: i32 = 0;
pub const H264_NAL_SLICE: i32 = 1;
pub const H264_NAL_DPA: i32 = 2;
pub const H264_NAL_DPB: i32 = 3;
pub const H264_NAL_DPC: i32 = 4;
pub const H264_NAL_IDR_SLICE: i32 = 5;
pub const H264_NAL_SEI: i32 = 6;
pub const H264_NAL_SPS: i32 = 7;
pub const H264_NAL_PPS: i32 = 8;
pub const H264_NAL_AUD: i32 = 9;
pub const H264_NAL_END_SEQUENCE: i32 = 10;
pub const H264_NAL_END_STREAM: i32 = 11;
pub const H264_NAL_FILLER_DATA: i32 = 12;
pub const H264_NAL_SPS_EXT: i32 = 13;
pub const H264_NAL_PREFIX: i32 = 14;
pub const H264_NAL_SUB_SPS: i32 = 15;
pub const H264_NAL_DPS: i32 = 16;
pub const H264_NAL_RESERVED17: i32 = 17;
pub const H264_NAL_RESERVED18: i32 = 18;
pub const H264_NAL_AUXILIARY_SLICE: i32 = 19;
pub const H264_NAL_EXTEN_SLICE: i32 = 20;
pub const H264_NAL_DEPTH_EXTEN_SLICE: i32 = 21;
pub const H264_NAL_RESERVED22: i32 = 22;
pub const H264_NAL_RESERVED23: i32 = 23;
pub const H264_NAL_UNSPECIFIED24: i32 = 24;
pub const H264_NAL_UNSPECIFIED25: i32 = 25;
pub const H264_NAL_UNSPECIFIED26: i32 = 26;
pub const H264_NAL_UNSPECIFIED27: i32 = 27;
pub const H264_NAL_UNSPECIFIED28: i32 = 28;
pub const H264_NAL_UNSPECIFIED29: i32 = 29;
pub const H264_NAL_UNSPECIFIED30: i32 = 30;
pub const H264_NAL_UNSPECIFIED31: i32 = 31;

// ---------------------------------------------------------------------------
// libavcodec/hevc/hevc.h NAL types
// ---------------------------------------------------------------------------

pub const HEVC_NAL_TRAIL_N: i32 = 0;
pub const HEVC_NAL_TRAIL_R: i32 = 1;
pub const HEVC_NAL_TSA_N: i32 = 2;
pub const HEVC_NAL_TSA_R: i32 = 3;
pub const HEVC_NAL_STSA_N: i32 = 4;
pub const HEVC_NAL_STSA_R: i32 = 5;
pub const HEVC_NAL_RADL_N: i32 = 6;
pub const HEVC_NAL_RADL_R: i32 = 7;
pub const HEVC_NAL_RASL_N: i32 = 8;
pub const HEVC_NAL_RASL_R: i32 = 9;
pub const HEVC_NAL_VCL_N10: i32 = 10;
pub const HEVC_NAL_VCL_R11: i32 = 11;
pub const HEVC_NAL_VCL_N12: i32 = 12;
pub const HEVC_NAL_VCL_R13: i32 = 13;
pub const HEVC_NAL_VCL_N14: i32 = 14;
pub const HEVC_NAL_VCL_R15: i32 = 15;
pub const HEVC_NAL_BLA_W_LP: i32 = 16;
pub const HEVC_NAL_BLA_W_RADL: i32 = 17;
pub const HEVC_NAL_BLA_N_LP: i32 = 18;
pub const HEVC_NAL_IDR_W_RADL: i32 = 19;
pub const HEVC_NAL_IDR_N_LP: i32 = 20;
pub const HEVC_NAL_CRA_NUT: i32 = 21;
pub const HEVC_NAL_RSV_IRAP_VCL22: i32 = 22;
pub const HEVC_NAL_RSV_IRAP_VCL23: i32 = 23;
pub const HEVC_NAL_RSV_VCL24: i32 = 24;
pub const HEVC_NAL_RSV_VCL25: i32 = 25;
pub const HEVC_NAL_RSV_VCL26: i32 = 26;
pub const HEVC_NAL_RSV_VCL27: i32 = 27;
pub const HEVC_NAL_RSV_VCL28: i32 = 28;
pub const HEVC_NAL_RSV_VCL29: i32 = 29;
pub const HEVC_NAL_RSV_VCL30: i32 = 30;
pub const HEVC_NAL_RSV_VCL31: i32 = 31;
pub const HEVC_NAL_VPS: i32 = 32;
pub const HEVC_NAL_SPS: i32 = 33;
pub const HEVC_NAL_PPS: i32 = 34;
pub const HEVC_NAL_AUD: i32 = 35;
pub const HEVC_NAL_EOS_NUT: i32 = 36;
pub const HEVC_NAL_EOB_NUT: i32 = 37;
pub const HEVC_NAL_FD_NUT: i32 = 38;
pub const HEVC_NAL_SEI_PREFIX: i32 = 39;
pub const HEVC_NAL_SEI_SUFFIX: i32 = 40;
pub const HEVC_NAL_RSV_NVCL41: i32 = 41;
pub const HEVC_NAL_RSV_NVCL42: i32 = 42;
pub const HEVC_NAL_RSV_NVCL43: i32 = 43;
pub const HEVC_NAL_RSV_NVCL44: i32 = 44;
pub const HEVC_NAL_RSV_NVCL45: i32 = 45;
pub const HEVC_NAL_RSV_NVCL46: i32 = 46;
pub const HEVC_NAL_RSV_NVCL47: i32 = 47;
pub const HEVC_NAL_UNSPEC48: i32 = 48;
pub const HEVC_NAL_UNSPEC49: i32 = 49;
pub const HEVC_NAL_UNSPEC50: i32 = 50;
pub const HEVC_NAL_UNSPEC51: i32 = 51;
pub const HEVC_NAL_UNSPEC52: i32 = 52;
pub const HEVC_NAL_UNSPEC53: i32 = 53;
pub const HEVC_NAL_UNSPEC54: i32 = 54;
pub const HEVC_NAL_UNSPEC55: i32 = 55;
pub const HEVC_NAL_UNSPEC56: i32 = 56;
pub const HEVC_NAL_UNSPEC57: i32 = 57;
pub const HEVC_NAL_UNSPEC58: i32 = 58;
pub const HEVC_NAL_UNSPEC59: i32 = 59;
pub const HEVC_NAL_UNSPEC60: i32 = 60;
pub const HEVC_NAL_UNSPEC61: i32 = 61;
pub const HEVC_NAL_UNSPEC62: i32 = 62;
pub const HEVC_NAL_UNSPEC63: i32 = 63;

// ---------------------------------------------------------------------------
// libavcodec/vvc.h NAL types
// ---------------------------------------------------------------------------

pub const VVC_TRAIL_NUT: i32 = 0;
pub const VVC_STSA_NUT: i32 = 1;
pub const VVC_RADL_NUT: i32 = 2;
pub const VVC_RASL_NUT: i32 = 3;
pub const VVC_RSV_VCL_4: i32 = 4;
pub const VVC_RSV_VCL_5: i32 = 5;
pub const VVC_RSV_VCL_6: i32 = 6;
pub const VVC_IDR_W_RADL: i32 = 7;
pub const VVC_IDR_N_LP: i32 = 8;
pub const VVC_CRA_NUT: i32 = 9;
pub const VVC_GDR_NUT: i32 = 10;
pub const VVC_RSV_IRAP_11: i32 = 11;
pub const VVC_OPI_NUT: i32 = 12;
pub const VVC_DCI_NUT: i32 = 13;
pub const VVC_VPS_NUT: i32 = 14;
pub const VVC_SPS_NUT: i32 = 15;
pub const VVC_PPS_NUT: i32 = 16;
pub const VVC_PREFIX_APS_NUT: i32 = 17;
pub const VVC_SUFFIX_APS_NUT: i32 = 18;
pub const VVC_PH_NUT: i32 = 19;
pub const VVC_AUD_NUT: i32 = 20;
pub const VVC_EOS_NUT: i32 = 21;
pub const VVC_EOB_NUT: i32 = 22;
pub const VVC_PREFIX_SEI_NUT: i32 = 23;
pub const VVC_SUFFIX_SEI_NUT: i32 = 24;
pub const VVC_FD_NUT: i32 = 25;
pub const VVC_RSV_NVCL_26: i32 = 26;
pub const VVC_RSV_NVCL_27: i32 = 27;
pub const VVC_UNSPEC_28: i32 = 28;
pub const VVC_UNSPEC_29: i32 = 29;
pub const VVC_UNSPEC_30: i32 = 30;
pub const VVC_UNSPEC_31: i32 = 31;

// ---------------------------------------------------------------------------
// libavcodec/lcevc.h NAL types
// ---------------------------------------------------------------------------

pub const LCEVC_UNSPEC0_NUT: i32 = 0;
pub const LCEVC_UNSPEC1_NUT: i32 = 1;
pub const LCEVC_UNSPEC2_NUT: i32 = 2;
pub const LCEVC_UNSPEC3_NUT: i32 = 3;
pub const LCEVC_UNSPEC4_NUT: i32 = 4;
pub const LCEVC_UNSPEC5_NUT: i32 = 5;
pub const LCEVC_UNSPEC6_NUT: i32 = 6;
pub const LCEVC_UNSPEC7_NUT: i32 = 7;
pub const LCEVC_UNSPEC8_NUT: i32 = 8;
pub const LCEVC_UNSPEC9_NUT: i32 = 9;
pub const LCEVC_UNSPEC10_NUT: i32 = 10;
pub const LCEVC_UNSPEC11_NUT: i32 = 11;
pub const LCEVC_UNSPEC12_NUT: i32 = 12;
pub const LCEVC_UNSPEC13_NUT: i32 = 13;
pub const LCEVC_UNSPEC14_NUT: i32 = 14;
pub const LCEVC_UNSPEC15_NUT: i32 = 15;
pub const LCEVC_UNSPEC16_NUT: i32 = 16;
pub const LCEVC_UNSPEC17_NUT: i32 = 17;
pub const LCEVC_UNSPEC18_NUT: i32 = 18;
pub const LCEVC_UNSPEC19_NUT: i32 = 19;
pub const LCEVC_UNSPEC20_NUT: i32 = 20;
pub const LCEVC_UNSPEC21_NUT: i32 = 21;
pub const LCEVC_UNSPEC22_NUT: i32 = 22;
pub const LCEVC_UNSPEC23_NUT: i32 = 23;
pub const LCEVC_UNSPEC24_NUT: i32 = 24;
pub const LCEVC_UNSPEC25_NUT: i32 = 25;
pub const LCEVC_UNSPEC26_NUT: i32 = 26;
pub const LCEVC_UNSPEC27_NUT: i32 = 27;
pub const LCEVC_NON_IDR_NUT: i32 = 28;
pub const LCEVC_IDR_NUT: i32 = 29;
pub const LCEVC_RSV_NUT: i32 = 30;
pub const LCEVC_UNSPEC31_NUT: i32 = 31;

// ---------------------------------------------------------------------------
// bytestream2 (the small subset h2645_parse.c uses)
// ---------------------------------------------------------------------------

/// `GetByteContext` (libavcodec/bytestream.h), read-only, over a slice.
/// `bytestream2_skip` clamps at the end (`FFMIN(end - buffer, size)`); a
/// negative `size` is cast to `unsigned` exactly like the C macro, so it
/// skips to the end.
struct ByteStream<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> ByteStream<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    /// `bytestream2_get_bytes_left`.
    fn get_bytes_left(&self) -> i32 {
        (self.buf.len() - self.pos) as i32
    }

    /// `bytestream2_tell`.
    fn tell(&self) -> i32 {
        self.pos as i32
    }

    /// `bytestream2_skip` (clamping, unsigned size).
    fn skip(&mut self, size: i32) {
        let size = size as u32;
        let left = (self.buf.len() - self.pos) as u32;
        self.pos += size.min(left) as usize;
    }

    /// `bc.buffer` (the current position slice).
    fn buffer(&self) -> &'a [u8] {
        &self.buf[self.pos..]
    }

    /// `bytestream2_peek_be32`.
    fn peek_be32(&self) -> u32 {
        if self.buf.len() - self.pos < 4 {
            return 0;
        }
        u32::from_be_bytes([
            self.buf[self.pos],
            self.buf[self.pos + 1],
            self.buf[self.pos + 2],
            self.buf[self.pos + 3],
        ])
    }
}

// ---------------------------------------------------------------------------
// H2645RBSP / H2645NAL / H2645Packet
// ---------------------------------------------------------------------------

/// `H2645RBSP` (h2645_parse.h). The `rbsp_buffer_ref` variant is not
/// modelled (see module docs).
#[derive(Debug, Default, Clone)]
pub struct H2645Rbsp {
    pub rbsp_buffer: Vec<u8>,
    pub rbsp_buffer_alloc_size: i32,
    pub rbsp_buffer_size: i32,
}

/// `H2645NAL` (h2645_parse.h). `data` / `raw_data` are owned copies (see
/// module docs); `gb_index` is the bit index of the C `nal->gb`.
#[derive(Debug, Default, Clone)]
pub struct H2645Nal {
    pub data: Vec<u8>,
    pub size: i32,
    pub size_bits: i32,
    pub raw_data: Vec<u8>,
    pub raw_size: i32,
    /// Bit index of the C `nal->gb.index` after the header parse.
    pub gb_index: i32,
    pub type_: i32,
    pub ref_idc: i32,
    pub temporal_id: i32,
    pub nuh_layer_id: i32,
    pub skipped_bytes: i32,
    pub skipped_bytes_pos_size: i32,
    pub skipped_bytes_pos: Vec<i32>,
}

impl H2645Nal {
    /// Rebuild the C `nal->gb` over the owned `data`, fast-forwarded to
    /// `gb_index`. Equivalent to the C `GetBitContext` state.
    #[must_use]
    pub fn gb(&self) -> GetBits<'_> {
        let mut gb = GetBits::init_get_bits_size(&self.data, self.size_bits);
        gb.skip_bits_long(self.gb_index);
        gb
    }
}

/// `H2645Packet` (h2645_parse.h): an input packet split into NAL units.
/// `nals` has `nals_allocated` slots; the first `nb_nals` are valid (the C
/// reuses the slot at index `nb_nals` across failed parses).
#[derive(Debug, Default, Clone)]
pub struct H2645Packet {
    pub nals: Vec<H2645Nal>,
    pub rbsp: H2645Rbsp,
    pub nb_nals: i32,
    pub nals_allocated: i32,
    pub nal_buffer_size: u32,
}

impl H2645Packet {
    /// `ff_h2645_packet_uninit` is Rust drop; this is the explicit form.
    pub fn uninit(&mut self) {
        self.nals.clear();
        self.nals_allocated = 0;
        self.nal_buffer_size = 0;
        self.rbsp.rbsp_buffer.clear();
        self.rbsp.rbsp_buffer_alloc_size = 0;
        self.rbsp.rbsp_buffer_size = 0;
    }
}

// ---------------------------------------------------------------------------
// ff_h2645_extract_rbsp
// ---------------------------------------------------------------------------

/// Zero-padded byte access (the C `AV_INPUT_BUFFER_PADDING_SIZE` padding).
fn at(src: &[u8], i: i64) -> u8 {
    if i < 0 {
        return 0;
    }
    src.get(i as usize).copied().unwrap_or(0)
}

/// `AV_RN64` (native unaligned 64-bit read), zero-padded past the end.
fn rn64(src: &[u8], i: i64) -> u64 {
    let mut b = [0u8; 8];
    for k in 0..8 {
        b[k] = at(src, i + k as i64);
    }
    u64::from_le_bytes(b)
}

/// `ff_h2645_extract_rbsp()`: unescape emulation-prevention bytes.
///
/// Returns the number of raw bytes consumed (`si`).
pub fn ff_h2645_extract_rbsp(
    src: &[u8],
    length: i32,
    rbsp: &mut H2645Rbsp,
    nal: &mut H2645Nal,
    small_padding: bool,
) -> i32 {
    let mut length = length;
    nal.skipped_bytes = 0;

    // The C HAVE_FAST_UNALIGNED && HAVE_FAST_64BIT path.
    let mut i: i64 = 0;
    while i + 1 < i64::from(length) {
        let v = rn64(src, i);
        if ((!v & v.wrapping_sub(0x0100_0100_0100_0101)) & 0x8000_8000_8000_8080) == 0 {
            i += 9;
            continue;
        }
        // FIND_FIRST_ZERO
        if i > 0 && at(src, i) == 0 {
            i -= 1;
        }
        while at(src, i) != 0 {
            i += 1;
        }
        // STARTCODE_TEST
        if i + 2 < i64::from(length)
            && at(src, i + 1) == 0
            && (at(src, i + 2) == 3 || at(src, i + 2) == 1)
        {
            if at(src, i + 2) == 1 {
                // startcode, so we must be past the end
                length = i as i32;
            }
            break;
        }
        i -= 7;
        i += 9;
    }

    if i >= i64::from(length) - 1 && small_padding {
        // no escaped 0
        nal.data = src[..length as usize].to_vec();
        nal.raw_data = nal.data.clone();
        nal.size = length;
        nal.raw_size = length;
        return length;
    } else if i > i64::from(length) {
        i = i64::from(length);
    }

    // Ensure the rbsp buffer has room (alloc_rbsp_buffer is called by the
    // packet split; here we just grow defensively).
    let need = rbsp.rbsp_buffer_size as i64 + i + i64::from(AV_INPUT_BUFFER_PADDING_SIZE);
    if need > rbsp.rbsp_buffer.len() as i64 {
        rbsp.rbsp_buffer.resize(need.max(0) as usize, 0);
    }

    let dst_off = rbsp.rbsp_buffer_size as usize;
    let i_usize = i as usize;
    rbsp.rbsp_buffer[dst_off..dst_off + i_usize].copy_from_slice(&src[..i_usize]);
    let mut di = i_usize;
    let mut si = i_usize;
    let len = length as usize;

    // The C `goto nsc` skips the tail `while (si < length)` copy when a
    // start code is found; the labeled block reproduces that.
    'nsc: {
        while si + 2 < len {
            // remove escapes (very rare 1:2^22)
            if src[si + 2] > 3 {
                rbsp.rbsp_buffer[dst_off + di] = src[si];
                di += 1;
                si += 1;
                rbsp.rbsp_buffer[dst_off + di] = src[si];
                di += 1;
                si += 1;
            } else if src[si] == 0 && src[si + 1] == 0 && src[si + 2] != 0 {
                if src[si + 2] == 3 {
                    // escape
                    rbsp.rbsp_buffer[dst_off + di] = 0;
                    di += 1;
                    rbsp.rbsp_buffer[dst_off + di] = 0;
                    di += 1;
                    si += 3;

                    if !nal.skipped_bytes_pos.is_empty() {
                        nal.skipped_bytes += 1;
                        if nal.skipped_bytes_pos.len() < nal.skipped_bytes as usize {
                            nal.skipped_bytes_pos.resize(nal.skipped_bytes as usize * 2, 0);
                        }
                        nal.skipped_bytes_pos[nal.skipped_bytes as usize - 1] = di as i32 - 1;
                    }
                    continue;
                } else {
                    // next start code
                    break 'nsc;
                }
            } else {
                rbsp.rbsp_buffer[dst_off + di] = src[si];
                di += 1;
                si += 1;
            }
        }
        while si < len {
            rbsp.rbsp_buffer[dst_off + di] = src[si];
            di += 1;
            si += 1;
        }
    }

    // memset(dst + di, 0, AV_INPUT_BUFFER_PADDING_SIZE)
    let pad = AV_INPUT_BUFFER_PADDING_SIZE as usize;
    let pad_start = dst_off + di;
    let pad_end = (pad_start + pad).min(rbsp.rbsp_buffer.len());
    for b in &mut rbsp.rbsp_buffer[pad_start..pad_end] {
        *b = 0;
    }

    nal.data = rbsp.rbsp_buffer[dst_off..dst_off + di].to_vec();
    nal.size = di as i32;
    nal.raw_data = src[..si].to_vec();
    nal.raw_size = si as i32;
    rbsp.rbsp_buffer_size += si as i32;

    si as i32
}

// ---------------------------------------------------------------------------
// NAL header parsers
// ---------------------------------------------------------------------------

/// `get_bit_length()` (h2645_parse.c).
fn get_bit_length(nal: &H2645Nal, min_size: i32, skip_trailing_zeros: bool) -> i32 {
    let mut size = nal.size;
    let mut trailing_padding = 0;

    if skip_trailing_zeros {
        while size > 0 && nal.data[(size - 1) as usize] == 0 {
            size -= 1;
        }
    }

    if size == 0 {
        return 0;
    }

    if size <= min_size {
        if nal.size < min_size {
            return AVERROR_INVALIDDATA;
        }
        size = min_size;
    } else {
        let v = nal.data[(size - 1) as usize];
        // remove the stop bit and following trailing zeros,
        // or nothing for damaged bitstreams
        if v != 0 {
            trailing_padding = ff_ctz(u32::from(v)) + 1;
        }
    }

    if size > i32::MAX / 8 {
        return -ERANGE;
    }
    size *= 8;

    size - trailing_padding
}

/// `lcevc_parse_nal_header()`.
fn lcevc_parse_nal_header(nal: &mut H2645Nal) -> i32 {
    let mut type_ = 0;
    let mut gb_index = 0;
    let ret = {
        let mut gb = nal.gb();
        if gb.get_bits1() != 0 {
            // forbidden_zero_bit
            AVERROR_INVALIDDATA
        } else if gb.get_bits1() != 1 {
            // forbidden_one_bit
            AVERROR_INVALIDDATA
        } else {
            type_ = gb.get_bits(5) as i32;
            gb_index = gb.get_bits_count();
            0
        }
    };
    if ret == 0 {
        nal.type_ = type_;
        nal.gb_index = gb_index;
    }
    ret
}

/// `vvc_parse_nal_header()`.
fn vvc_parse_nal_header(nal: &mut H2645Nal) -> i32 {
    let mut nuh_layer_id = 0;
    let mut type_ = 0;
    let mut temporal_id = 0;
    let mut gb_index = 0;
    let mut ret = 0;
    {
        let mut gb = nal.gb();
        if gb.get_bits1() != 0 {
            // forbidden_zero_bit
            ret = AVERROR_INVALIDDATA;
        } else {
            gb.skip_bits1(); // nuh_reserved_zero_bit

            nuh_layer_id = gb.get_bits(6) as i32;
            type_ = gb.get_bits(5) as i32;
            temporal_id = gb.get_bits(3) as i32 - 1;
            gb_index = gb.get_bits_count();
            if temporal_id < 0 {
                ret = AVERROR_INVALIDDATA;
            }
        }
    }
    // The C assigns nal->nuh_layer_id/type/temporal_id before the checks.
    nal.nuh_layer_id = nuh_layer_id;
    nal.type_ = type_;
    nal.temporal_id = temporal_id;
    nal.gb_index = gb_index;
    if ret != 0 {
        return ret;
    }

    if (type_ >= VVC_IDR_W_RADL && type_ <= VVC_RSV_IRAP_11) && temporal_id != 0 {
        return AVERROR_INVALIDDATA;
    }
    0
}

/// `hevc_parse_nal_header()`.
fn hevc_parse_nal_header(nal: &mut H2645Nal) -> i32 {
    let mut type_ = 0;
    let mut nuh_layer_id = 0;
    let mut temporal_id = 0;
    let mut gb_index = 0;
    let mut ret = 0;
    {
        let mut gb = nal.gb();
        if gb.get_bits1() != 0 {
            ret = AVERROR_INVALIDDATA;
        } else {
            type_ = gb.get_bits(6) as i32;
            nuh_layer_id = gb.get_bits(6) as i32;
            temporal_id = gb.get_bits(3) as i32 - 1;
            gb_index = gb.get_bits_count();
            if temporal_id < 0 {
                ret = AVERROR_INVALIDDATA;
            }
        }
    }
    nal.type_ = type_;
    nal.nuh_layer_id = nuh_layer_id;
    nal.temporal_id = temporal_id;
    nal.gb_index = gb_index;
    ret
}

/// `h264_parse_nal_header()`.
fn h264_parse_nal_header(nal: &mut H2645Nal) -> i32 {
    let mut ref_idc = 0;
    let mut type_ = 0;
    let mut gb_index = 0;
    let ret = {
        let mut gb = nal.gb();
        if gb.get_bits1() != 0 {
            AVERROR_INVALIDDATA
        } else {
            ref_idc = gb.get_bits(2) as i32;
            type_ = gb.get_bits(5) as i32;
            gb_index = gb.get_bits_count();
            0
        }
    };

    if ret == 0 {
        nal.ref_idc = ref_idc;
        nal.type_ = type_;
        nal.gb_index = gb_index;
    }
    ret
}

/// `find_next_start_code()` (h2645_parse.c). `buf` is the search start,
/// `next_avc` the end offset relative to `buf`.
fn find_next_start_code(buf: &[u8], next_avc: i64) -> i64 {
    let mut i: i64 = 0;

    if i + 3 >= next_avc {
        return next_avc - i;
    }

    while i + 3 < next_avc {
        if at(buf, i) == 0 && at(buf, i + 1) == 0 && at(buf, i + 2) == 1 {
            break;
        }
        i += 1;
    }
    i + 3
}

/// `alloc_rbsp_buffer()` (h2645_parse.c). The `use_ref` variant is not
/// modelled; the buffer is always owned. On failure the buffer is cleared
/// (the C `fail:` label).
pub fn alloc_rbsp_buffer(rbsp: &mut H2645Rbsp, size: usize, _use_ref: bool) {
    let pad = AV_INPUT_BUFFER_PADDING_SIZE as usize;
    let min_size = size;
    let mut size = size;

    if size > i32::MAX as usize - pad {
        rbsp.rbsp_buffer_alloc_size = 0;
        rbsp.rbsp_buffer.clear();
        return;
    }
    size += pad;

    if rbsp.rbsp_buffer_alloc_size >= size as i32 {
        // av_assert0(rbsp->rbsp_buffer)
        if rbsp.rbsp_buffer.len() < min_size + pad {
            rbsp.rbsp_buffer.resize(min_size + pad, 0);
        }
        for b in &mut rbsp.rbsp_buffer[min_size..min_size + pad] {
            *b = 0;
        }
        return;
    }

    size = (size + size / 16 + 32).min(i32::MAX as usize);

    rbsp.rbsp_buffer = vec![0u8; size];
    rbsp.rbsp_buffer_alloc_size = size as i32;
}

/// `get_nalsize()` (h2645_parse.h inline).
pub fn get_nalsize(nal_length_size: i32, buf: &[u8], buf_size: i32, buf_index: &mut i32) -> i32 {
    let mut nalsize: i32 = 0;

    if *buf_index >= buf_size - nal_length_size {
        // the end of the buffer is reached, refill it
        return AVERROR_INVALIDDATA;
    }

    for _ in 0..nal_length_size {
        nalsize = (nalsize << 8) | i32::from(buf[*buf_index as usize]);
        *buf_index += 1;
    }
    if nalsize <= 0 || nalsize > buf_size - *buf_index {
        return AVERROR_INVALIDDATA;
    }
    nalsize
}

/// `ff_h2645_packet_split()`: split an input packet into NAL units.
///
/// Returns 0 on success, `AVERROR_INVALIDDATA` / `AVERROR(ENOMEM)` (not
/// modellable).
pub fn ff_h2645_packet_split(
    pkt: &mut H2645Packet,
    buf: &[u8],
    length: i32,
    nal_length_size: i32,
    codec_id: i32,
    flags: i32,
) -> i32 {
    let mut bc = ByteStream::new(buf);
    let mut next_avc: i32 = if flags & H2645_FLAG_IS_NALFF != 0 { 0 } else { length };
    let padding: i64 = if flags & H2645_FLAG_SMALL_PADDING != 0 { 0 } else { MAX_MBPAIR_SIZE as i64 };

    alloc_rbsp_buffer(
        &mut pkt.rbsp,
        (i64::from(length) + padding) as usize,
        flags & H2645_FLAG_USE_REF != 0,
    );

    if pkt.rbsp.rbsp_buffer.is_empty() {
        return AVERROR_INVALIDDATA; // AVERROR(ENOMEM) not modellable
    }

    pkt.rbsp.rbsp_buffer_size = 0;
    pkt.nb_nals = 0;
    while bc.get_bytes_left() >= 4 {
        let extract_length: i32;
        let mut skip_trailing_zeros = true;

        if bc.tell() == next_avc {
            let mut i = 0i32;
            extract_length = get_nalsize(nal_length_size, bc.buffer(), bc.get_bytes_left(), &mut i);
            if extract_length < 0 {
                return extract_length;
            }

            bc.skip(nal_length_size);

            next_avc = bc.tell() + extract_length;
        } else {
            if bc.tell() > next_avc {
                // av_log(... "Exceeded next NALFF position, re-syncing.")
            }

            // search start code
            let start = bc.tell();
            let buf_index =
                find_next_start_code(&buf[start as usize..], i64::from(next_avc - start));

            bc.skip(buf_index as i32);

            if bc.get_bytes_left() == 0 {
                if pkt.nb_nals > 0 {
                    // No more start codes: we discarded some irrelevant
                    // bytes at the end of the packet.
                    return 0;
                } else {
                    // av_log(... "No start code is found.")
                    return AVERROR_INVALIDDATA;
                }
            }

            extract_length = bc.get_bytes_left().min(next_avc - bc.tell());

            if bc.tell() >= next_avc {
                // skip to the start of the next NAL
                bc.skip(next_avc - bc.tell());
                continue;
            }
        }

        if pkt.nals_allocated < pkt.nb_nals + 1 {
            let new_size = pkt.nals_allocated + 1;

            if new_size >= i32::MAX / size_of::<H2645Nal>() as i32 {
                return AVERROR_INVALIDDATA; // AVERROR(ENOMEM) not modellable
            }

            pkt.nals.resize(new_size as usize, H2645Nal::default());

            let nal = &mut pkt.nals[pkt.nb_nals as usize];
            nal.skipped_bytes_pos_size = 1024.min(extract_length / 3 + 1);
            nal.skipped_bytes_pos = vec![0i32; nal.skipped_bytes_pos_size.max(0) as usize];

            pkt.nals_allocated = new_size;
        }

        // Split the borrow of pkt into disjoint field borrows.
        let H2645Packet {
            nals,
            rbsp,
            nb_nals,
            ..
        } = pkt;
        let nal = &mut nals[*nb_nals as usize];

        let consumed = ff_h2645_extract_rbsp(
            bc.buffer(),
            extract_length,
            rbsp,
            nal,
            flags & H2645_FLAG_SMALL_PADDING != 0,
        );
        if consumed < 0 {
            return consumed;
        }

        // (flags & H2645_FLAG_IS_NALFF) && (extract_length != consumed) && extract_length
        //   -> av_log(... "NALFF: Consumed only %d bytes instead of %d")

        bc.skip(consumed);

        // see commit 3566042a0
        if bc.get_bytes_left() >= 4 && bc.peek_be32() == 0x0000_01E0 {
            skip_trailing_zeros = false;
        }

        nal.size_bits = get_bit_length(
            nal,
            1 + i32::from(codec_id == AV_CODEC_ID_HEVC),
            skip_trailing_zeros,
        );

        if nal.size <= 0 || nal.size_bits <= 0 {
            continue;
        }

        // init_get_bits(&nal->gb, nal->data, nal->size_bits): index = 0.
        // (size_bits is bounded by INT_MAX-7 by get_bit_length, so the C
        // init_get_bits validation cannot fail here.)
        nal.gb_index = 0;

        // Reset type in case it contains a stale value from a previously parsed NAL
        nal.type_ = 0;

        let ret = if codec_id == AV_CODEC_ID_VVC {
            vvc_parse_nal_header(nal)
        } else if codec_id == AV_CODEC_ID_LCEVC {
            lcevc_parse_nal_header(nal)
        } else if codec_id == AV_CODEC_ID_HEVC {
            let r = hevc_parse_nal_header(nal);
            if nal.nuh_layer_id == 63 {
                continue;
            }
            r
        } else {
            h264_parse_nal_header(nal)
        };
        if ret < 0 {
            // av_log(... "Failed to parse header of NALU (type %d): ...")
            continue;
        }

        *nb_nals += 1;
    }

    0
}

/// `ff_h2645_unit_requires_zero_byte()`.
pub fn ff_h2645_unit_requires_zero_byte(codec_id: i32, type_: u32, nal_unit_index: i32) -> i32 {
    // Section B.1.2 in H.264, section B.2.2 in H.265, H.266.
    if nal_unit_index == 0 {
        // Assume that this is the first NAL unit in an access unit.
        return 1;
    }
    if codec_id == AV_CODEC_ID_H264 {
        return i32::from(type_ == H264_NAL_SPS as u32 || type_ == H264_NAL_PPS as u32);
    }
    if codec_id == AV_CODEC_ID_HEVC {
        return i32::from(
            type_ == HEVC_NAL_VPS as u32
                || type_ == HEVC_NAL_SPS as u32
                || type_ == HEVC_NAL_PPS as u32,
        );
    }
    if codec_id == AV_CODEC_ID_VVC {
        return i32::from(type_ >= VVC_OPI_NUT as u32 && type_ <= VVC_SUFFIX_APS_NUT as u32);
    }
    0
}
