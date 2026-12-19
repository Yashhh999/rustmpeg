//! `libavcodec/canopus.c` + `canopus.h` - literal port of FFmpeg
//! release/9.1.
//!
//! # Coverage
//!
//! * `ff_canopus_parse_info_tag()`: parse the Canopus `INFO` tag chunk,
//!   storing the reduced sample aspect ratio and the field order on the
//!   codec context.
//!
//! # Documented limits
//!
//! * `av_log()` is omitted (no log context); return values are unchanged.
//! * `GetByteContext` is the local [`GetByteContext`] with the exact
//!   `bytestream2_*` semantics used by the function: `bytestream2_skip()`
//!   clamps to the end and `bytestream2_get_le32()` returns 0 (and moves to
//!   the end) when fewer than four bytes remain.
//! * C takes `size_t size` but `bytestream2_init()` takes an `int` size; a
//!   `size` larger than the slice is clamped to the slice length (C would
//!   read past the caller's buffer).
//! * C assigns `avctx->sample_aspect_ratio.num/den` directly. The local
//!   `AVCodecContext` stores the ratio in the `aspect` AVOption (C range
//!   0..10), so a negative reduced ratio - only possible when the `u32` par
//!   value exceeds `INT_MAX` - is rejected and the field stays unchanged
//!   (C would store the negative value).
//!
//! # Traps
//!
//! * `bytestream2_get_le32()` returns `unsigned int`, assigned to `int`:
//!   values above `INT_MAX` become negative before `av_reduce()`. The port
//!   keeps the `u32 as i32` conversion.
//! * The short (`size == 0x18`) INFO tag returns before the FIEL tag is
//!   read, so the field order is left untouched.
//! * On truncated input the clamped reads return 0, which maps to
//!   `AV_FIELD_TT` - a truncated tag is parsed as top-field-first, exactly
//!   like the C code.

// Casts mirror the C implicit conversions of the original code
// (unsigned int -> int).
#![allow(clippy::cast_possible_wrap, clippy::cast_sign_loss)]

use rustmpeg_util::opt::av_opt_set_q;
use rustmpeg_util::{AVRational, av_reduce};

use crate::avcodec::AVCodecContext;
use crate::codec_par::field_order;

/// `GetByteContext` (`bytestream.h`) with the clamping read semantics of
/// the functions `canopus.c` uses.
#[derive(Debug, Clone, Copy)]
pub struct GetByteContext<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> GetByteContext<'a> {
    /// `bytestream2_init()`.
    #[must_use]
    pub fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    /// `bytestream2_get_bytes_left()`.
    #[must_use]
    pub fn bytes_left(&self) -> usize {
        self.buf.len() - self.pos
    }

    /// `bytestream2_skip()`: skip at most what is left.
    pub fn skip(&mut self, size: u32) {
        self.pos += self.bytes_left().min(size as usize);
    }

    /// `bytestream2_get_le32()`: little-endian 32-bit read; if fewer than
    /// four bytes are left, move to the end and return 0.
    pub fn get_le32(&mut self) -> u32 {
        if self.bytes_left() < 4 {
            self.pos = self.buf.len();
            return 0;
        }
        let v = u32::from_le_bytes(
            self.buf[self.pos..self.pos + 4]
                .try_into()
                .expect("4 bytes"),
        );
        self.pos += 4;
        v
    }
}

/// `ff_canopus_parse_info_tag()`: parse a Canopus `INFO` chunk.
///
/// `src` is the tag payload and `size` the C `size_t` length (clamped to
/// `src.len()` by the local bytestream).
pub fn ff_canopus_parse_info_tag(avctx: &mut AVCodecContext, src: &[u8], size: usize) -> i32 {
    let mut gbc = GetByteContext::new(&src[..size.min(src.len())]);

    /* Parse aspect ratio. */
    gbc.skip(8); // unknown, 16 bits 1
    let par_x = gbc.get_le32() as i32;
    let par_y = gbc.get_le32() as i32;
    if par_x != 0 && par_y != 0 {
        let (num, den, _exact) = av_reduce(i64::from(par_x), i64::from(par_y), 255);
        // C assigns the two fields directly; the local context stores them in
        // the "aspect" AVOption (range 0..10), so a negative ratio - only
        // possible when the u32 par value exceeds INT_MAX - is rejected and
        // the field is left unchanged (documented limit).
        let _ = av_opt_set_q(&mut avctx.opts, "aspect", AVRational::new(num, den), 0);
    }

    /* Short INFO tag (used in CLLC) has only AR data. */
    if size == 0x18 {
        return 0;
    }

    gbc.skip(16); // unknown RDRT tag

    /* Parse FIEL tag. */
    gbc.skip(8); // 'FIEL' and 4 bytes 0
    let order = gbc.get_le32();
    match order {
        0 => avctx.set_option_int("field_order", i64::from(field_order::TT)),
        1 => avctx.set_option_int("field_order", i64::from(field_order::BB)),
        2 => avctx.set_option_int("field_order", i64::from(field_order::PROGRESSIVE)),
        _ => {}
    }

    0
}
