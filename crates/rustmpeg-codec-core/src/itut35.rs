//! `libavcodec/itut35.c` + `libavcodec/itut35.h` - literal port of the
//! ITU-T T.35 metadata buffer parser of `FFmpeg` release/9.1.
//!
//! # Coverage
//!
//! * The `itut35.h` constants [`ITU_T_T35_COUNTRY_CODE_CN`],
//!   [`ITU_T_T35_COUNTRY_CODE_UK`], [`ITU_T_T35_COUNTRY_CODE_US`],
//!   [`ITU_T_T35_PROVIDER_CODE_HDR_VIVID`],
//!   [`ITU_T_T35_PROVIDER_CODE_VNOVA`],
//!   [`ITU_T_T35_PROVIDER_CODE_ATSC`],
//!   [`ITU_T_T35_PROVIDER_CODE_DOLBY`],
//!   [`ITU_T_T35_PROVIDER_CODE_AOM`],
//!   [`ITU_T_T35_PROVIDER_CODE_SAMSUNG`],
//!   [`ITU_T_T35_PROVIDER_CODE_SMPTE`] and
//!   [`FF_ITUT_T35_FLAG_COUNTRY_CODE`], plus [`FFITUTT35`].
//! * [`ff_itut_t35_parse_buffer`]: every branch of the upstream function.
//!
//! # Mapping onto the local model
//!
//! * `GetByteContext` is a local minimal copy with the exact
//!   `libavcodec/bytestream.h` semantics used by `itut35.c`: checked getters
//!   return `0` and set the read position to the end when fewer bytes than
//!   requested remain; `*u` getters and `skipu` advance unconditionally (the C
//!   code checks `bytestream2_get_bytes_left()` before calling them).
//! * `FFITUTT35.payload` is a borrowed slice into the caller's buffer plus
//!   `payload_size`, mirroring the C pointer/size pair.
//!
//! # Documented skips
//!
//! * `ff_itut_t35_parse_payload_to_struct()`,
//!   `ff_itut_t35_parse_payload_to_frame()` and `ff_itut_t35_unref()` are not
//!   ported here: they dispatch into metadata parsers that live in other
//!   crates (`ff_aom_parse_film_grain_sets`, `ff_parse_a53_cc`,
//!   `ff_parse_itu_t_t35_to_dynamic_hdr_vivid`, `ff_dovi_rpu_parse`,
//!   `av_dynamic_hdr_plus_from_t35`, `av_dynamic_hdr_smpte2094_app5_from_t35`)
//!   and into the `AVFrame` side-data model, which are outside this crate's
//!   dependency set. `ff_itut_t35_parse_buffer()` itself makes no allocations
//!   and is self-contained, exactly as the header documents.
//!
//! # Documented limits
//!
//! * C takes `size_t buf_size` and passes it to `bytestream2_init(..., int)`;
//!   the local port takes `buf_size: usize` and clamps it to `buf.len()` (a
//!   `buf_size` larger than the supplied slice would be an out-of-bounds read
//!   in C).
//! * `av_log()` is not called by this function, so nothing is omitted.
//!
//! # Traps
//!
//! * An empty buffer returns `0` (ignored): `bytestream2_get_byte()` yields
//!   `0` when empty, which is an unsupported country code, not an error.
//!   `[0xFF]` returns `AVERROR_INVALIDDATA`.
//! * For the US/ATSC `'DTG1'` active-format identifier, the C code checks
//!   that two bytes remain, then consumes only **one** byte (the
//!   `active_format_flag` byte) and returns `0` if bit `0x40` is clear. The
//!   remaining byte is part of the payload (payload starts at offset 8).
//! * `ff_itut_t35_parse_buffer()` only writes the output fields on success
//!   (`1`); on `0` or an error the caller's struct is left untouched.
//! * `FF_ITUT_T35_FLAG_COUNTRY_CODE` makes the parser read the country code
//!   from `itut_t35.country_code` and not from the buffer; the `0xFF`
//!   extension-byte skip is then not performed.

#![allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]

use rustmpeg_util::AVERROR_INVALIDDATA;

/// `ITU_T_T35_COUNTRY_CODE_CN` (`itut35.h`).
pub const ITU_T_T35_COUNTRY_CODE_CN: i32 = 0x26;
/// `ITU_T_T35_COUNTRY_CODE_UK` (`itut35.h`).
pub const ITU_T_T35_COUNTRY_CODE_UK: i32 = 0xB4;
/// `ITU_T_T35_COUNTRY_CODE_US` (`itut35.h`).
pub const ITU_T_T35_COUNTRY_CODE_US: i32 = 0xB5;

/// `ITU_T_T35_PROVIDER_CODE_HDR_VIVID` (`itut35.h`).
pub const ITU_T_T35_PROVIDER_CODE_HDR_VIVID: i32 = 0x0004;
/// `ITU_T_T35_PROVIDER_CODE_VNOVA` (`itut35.h`).
pub const ITU_T_T35_PROVIDER_CODE_VNOVA: i32 = 0x5000;
/// `ITU_T_T35_PROVIDER_CODE_ATSC` (`itut35.h`).
pub const ITU_T_T35_PROVIDER_CODE_ATSC: i32 = 0x0031;
/// `ITU_T_T35_PROVIDER_CODE_DOLBY` (`itut35.h`).
pub const ITU_T_T35_PROVIDER_CODE_DOLBY: i32 = 0x003B;
/// `ITU_T_T35_PROVIDER_CODE_AOM` (`itut35.h`).
pub const ITU_T_T35_PROVIDER_CODE_AOM: i32 = 0x5890;
/// `ITU_T_T35_PROVIDER_CODE_SAMSUNG` (`itut35.h`).
pub const ITU_T_T35_PROVIDER_CODE_SAMSUNG: i32 = 0x003C;
/// `ITU_T_T35_PROVIDER_CODE_SMPTE` (`itut35.h`).
pub const ITU_T_T35_PROVIDER_CODE_SMPTE: i32 = 0x0090;

/// `FF_ITUT_T35_FLAG_COUNTRY_CODE` (`itut35.h`).
pub const FF_ITUT_T35_FLAG_COUNTRY_CODE: i32 = 1 << 0;

/// `MKBETAG('D', 'T', 'G', '1')` (`itut35.c`).
const MKBETAG_DTG1: u32 = 0x4454_4731;
/// `MKBETAG('G', 'A', '9', '4')` (`itut35.c`).
const MKBETAG_GA94: u32 = 0x4741_3934;

/// `FFITUTT35` (`itut35.h`): parsed ITU-T T.35 header and payload reference.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FFITUTT35<'a> {
    /// Country code (first byte, or pre-set by the caller when
    /// [`FF_ITUT_T35_FLAG_COUNTRY_CODE`] is passed).
    pub country_code: i32,
    /// Terminal provider code.
    pub provider_code: i32,
    /// Provider oriented code.
    pub provider_oriented_code: u32,
    /// Start of the actual payload (borrowed from the input buffer).
    pub payload: &'a [u8],
    /// Size of the actual payload in bytes.
    pub payload_size: usize,
}

impl Default for FFITUTT35<'_> {
    fn default() -> Self {
        Self {
            country_code: 0,
            provider_code: 0,
            provider_oriented_code: 0,
            payload: &[],
            payload_size: 0,
        }
    }
}

/// Minimal `GetByteContext` (`libavcodec/bytestream.h`) with the exact
/// semantics of the functions `itut35.c` uses.
#[derive(Debug, Clone, Copy)]
struct GetByteContext<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> GetByteContext<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    /// `bytestream2_get_bytes_left()`.
    fn bytes_left(&self) -> usize {
        self.buf.len() - self.pos
    }

    /// `bytestream2_skipu()`: unconditional advance.
    fn skipu(&mut self, size: usize) {
        self.pos += size;
    }

    /// `bytestream2_get_byteu()`: unchecked byte read.
    fn get_byteu(&mut self) -> u32 {
        let v = u32::from(self.buf[self.pos]);
        self.pos += 1;
        v
    }

    /// `bytestream2_get_byte()`: checked byte read (returns 0 and moves to the
    /// end when the buffer is empty).
    fn get_byte(&mut self) -> i32 {
        if self.bytes_left() < 1 {
            self.pos = self.buf.len();
            return 0;
        }
        self.get_byteu() as i32
    }

    /// `bytestream2_get_be16u()`: unchecked big-endian 16-bit read.
    fn get_be16u(&mut self) -> u32 {
        let p = &self.buf[self.pos..self.pos + 2];
        self.pos += 2;
        (u32::from(p[0]) << 8) | u32::from(p[1])
    }

    /// `bytestream2_get_be32u()`: unchecked big-endian 32-bit read.
    fn get_be32u(&mut self) -> u32 {
        let p = &self.buf[self.pos..self.pos + 4];
        self.pos += 4;
        (u32::from(p[0]) << 24) | (u32::from(p[1]) << 16) | (u32::from(p[2]) << 8) | u32::from(p[3])
    }

    /// `gb.buffer`, i.e. the remaining bytes.
    fn rest(&self) -> &'a [u8] {
        &self.buf[self.pos..]
    }
}

/// `ff_itut_t35_parse_buffer()` (`itut35.c`): parse a raw ITU-T T.35 buffer
/// to obtain the country code, provider code and the payload slice.
///
/// Returns `1` on success, `0` when the payload type is unsupported/ignored,
/// or a negative `AVERROR` (`AVERROR_INVALIDDATA`) on truncated input.
///
/// `buf_size` is the C `size_t` size; it is clamped to `buf.len()`.
pub fn ff_itut_t35_parse_buffer<'a>(
    itut_t35: &mut FFITUTT35<'a>,
    buf: &'a [u8],
    buf_size: usize,
    flags: i32,
) -> i32 {
    let end = buf_size.min(buf.len());
    let data: &'a [u8] = &buf[..end];
    let mut gb = GetByteContext::new(data);

    let provider_code: i32;
    let country_code: i32;
    let mut provider_oriented_code: u32 = 0;

    if flags & FF_ITUT_T35_FLAG_COUNTRY_CODE != 0 {
        country_code = itut_t35.country_code;
    } else {
        country_code = gb.get_byte();
        if country_code == 0xFF {
            if gb.bytes_left() < 1 {
                return AVERROR_INVALIDDATA;
            }

            gb.skipu(1); // itu_t_t35_country_code_extension_byte
        }
    }

    match country_code {
        ITU_T_T35_COUNTRY_CODE_US => {
            if gb.bytes_left() < 2 {
                return AVERROR_INVALIDDATA;
            }
            provider_code = gb.get_be16u() as i32;

            match provider_code {
                ITU_T_T35_PROVIDER_CODE_ATSC => {
                    if gb.bytes_left() < 4 {
                        return AVERROR_INVALIDDATA;
                    }
                    provider_oriented_code = gb.get_be32u();
                    match provider_oriented_code {
                        MKBETAG_DTG1 => {
                            // afd_data
                            if gb.bytes_left() < 2 {
                                return AVERROR_INVALIDDATA;
                            }
                            if gb.get_byteu() & 0x40 == 0 {
                                return 0; // ignore
                            }
                        }
                        MKBETAG_GA94 => {
                            // closed captions
                        }
                        _ => {
                            // ignore unsupported identifiers
                            return 0;
                        }
                    }
                }
                ITU_T_T35_PROVIDER_CODE_AOM => {
                    if gb.bytes_left() < 1 {
                        return AVERROR_INVALIDDATA;
                    }

                    provider_oriented_code = gb.get_byteu();
                    if provider_oriented_code != 0x0001 {
                        return 0; // ignore
                    }
                }
                ITU_T_T35_PROVIDER_CODE_SAMSUNG => {
                    if gb.bytes_left() < 3 {
                        return AVERROR_INVALIDDATA;
                    }
                    provider_oriented_code = gb.get_be16u();
                    let application_identifier = gb.get_byteu();

                    if provider_oriented_code != 1 || application_identifier != 4 {
                        return 0; // ignore
                    }
                }
                ITU_T_T35_PROVIDER_CODE_DOLBY => {
                    if gb.bytes_left() < 4 {
                        return AVERROR_INVALIDDATA;
                    }
                    provider_oriented_code = gb.get_be32u();
                    if provider_oriented_code != 0x800 {
                        return 0; // ignore
                    }
                }
                ITU_T_T35_PROVIDER_CODE_SMPTE => {
                    if gb.bytes_left() < 2 {
                        return AVERROR_INVALIDDATA;
                    }
                    provider_oriented_code = gb.get_be16u();
                    if provider_oriented_code != 1 {
                        return 0; // ignore
                    }
                }
                _ => {
                    // ignore unsupported provider codes
                    return 0;
                }
            }
        }
        ITU_T_T35_COUNTRY_CODE_UK => {
            if gb.bytes_left() < 3 {
                return AVERROR_INVALIDDATA;
            }

            gb.skipu(1); // t35_uk_country_code_second_octet
            provider_code = gb.get_be16u() as i32;

            match provider_code {
                ITU_T_T35_PROVIDER_CODE_VNOVA => {}
                _ => {
                    // ignore unsupported provider codes
                    return 0;
                }
            }
        }
        ITU_T_T35_COUNTRY_CODE_CN => {
            if gb.bytes_left() < 2 {
                return AVERROR_INVALIDDATA;
            }
            provider_code = gb.get_be16u() as i32;

            match provider_code {
                ITU_T_T35_PROVIDER_CODE_HDR_VIVID => {
                    if gb.bytes_left() < 2 {
                        return AVERROR_INVALIDDATA;
                    }

                    provider_oriented_code = gb.get_be16u();
                    if provider_oriented_code != 0x0005 {
                        return 0; // ignore
                    }
                }
                _ => {
                    // ignore unsupported provider codes
                    return 0;
                }
            }
        }
        _ => {
            // ignore unsupported country codes
            return 0;
        }
    }

    if gb.bytes_left() == 0 {
        return AVERROR_INVALIDDATA;
    }

    itut_t35.payload = gb.rest();
    itut_t35.payload_size = gb.bytes_left();

    itut_t35.country_code = country_code;
    itut_t35.provider_code = provider_code;
    itut_t35.provider_oriented_code = provider_oriented_code;

    1
}
