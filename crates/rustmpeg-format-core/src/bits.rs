//! Minimal `GetBitContext` + Exp-Golomb helpers shared by the
//! `av1`/`avc`/`nal` ports (libavcodec/get_bits.h, golomb.h, leb.h; checked
//! mode, the upstream default).
//!
//! `rustmpeg-bitstream` already ports the same headers, but it is not a
//! declared dependency of this crate (and adding one would change the
//! workspace lockfile), so the small subset used here is reproduced with the
//! identical checked-mode semantics:
//!
//! * state is `index` (bits consumed), `size_in_bits`, `size_in_bits_plus8`;
//! * reads past the end return zero bits (the C caller's buffer padding);
//! * `skip_bits` clamps `index` at `size_in_bits_plus8`;
//! * `skip_bits_long` clamps into `[-index, size_in_bits + 8 - index]`;
//! * `bits_left()` may go negative after an overread.
//!
//! `init_get_bits()`'s argument validation (`bit_size < 0 ||
//! bit_size > INT_MAX - 7` -> `AVERROR_INVALIDDATA`) is the caller's guard in
//! C; the constructors here document that callers must pass a valid size.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::must_use_candidate
)]

use rustmpeg_util::char::av_log2;

/// `GetBitContext` (big-endian / default reader).
#[derive(Debug, Clone, Copy)]
pub struct GetBits<'a> {
    buffer: &'a [u8],
    index: i32,
    size_in_bits: i32,
    size_in_bits_plus8: i32,
}

impl<'a> GetBits<'a> {
    /// `init_get_bits(s, buf, buf_size * 8)`.
    #[must_use]
    pub fn init_get_bits(buffer: &'a [u8]) -> Self {
        Self::init_get_bits_size(buffer, (buffer.len() as i64 * 8) as i32)
    }

    /// `init_get_bits(s, buf, bit_size)` with an explicit bit count.
    ///
    /// The C validation `bit_size < 0 || bit_size > INT_MAX - 7` is
    /// documented at the call sites instead of being representable here.
    #[must_use]
    pub fn init_get_bits_size(buffer: &'a [u8], bit_size: i32) -> Self {
        Self {
            buffer,
            index: 0,
            size_in_bits: bit_size,
            size_in_bits_plus8: bit_size + 8,
        }
    }

    #[inline]
    fn buffer_at(&self, i: usize) -> u8 {
        self.buffer.get(i).copied().unwrap_or(0)
    }

    /// BE 32-bit cache at the current index, mirroring
    /// `UPDATE_CACHE_BE_EXT(name, gb, 64, 32)`:
    /// `cache = (uint32_t)(AV_RB64(buf + idx>>3) << (idx&7) >> (64-32))`.
    fn cache_be(&self) -> u32 {
        let byte_pos = (self.index >> 3) as usize;
        let shift = (self.index & 7) as u32;
        let mut v: u64 = 0;
        for k in 0..8 {
            v |= u64::from(self.buffer_at(byte_pos + k)) << (56 - 8 * k);
        }
        (v << shift >> 32) as u32
    }

    #[inline]
    fn skip_counter(&mut self, n: i32) {
        // SKIP_COUNTER: index = min(size_in_bits_plus8, index + n)
        let next = self.index + n;
        self.index = if next < self.size_in_bits_plus8 {
            next
        } else {
            self.size_in_bits_plus8
        };
    }

    /// `skip_bits_long` (checked): `index += clip(n, -index, size+8-index)`.
    pub fn skip_bits_long(&mut self, n: i32) {
        let lo = -self.index;
        let hi = self.size_in_bits_plus8 - self.index;
        self.index += n.clamp(lo, hi);
    }

    /// `show_bits(s, n)` (1..=32).
    #[must_use]
    pub fn show_bits(&self, n: i32) -> u32 {
        debug_assert!((0..=32).contains(&n));
        if n <= 0 {
            return 0;
        }
        if n == 32 {
            self.cache_be()
        } else {
            self.cache_be() >> (32 - n as u32)
        }
    }

    /// `get_bits(s, n)`, 1..=32 (C asserts 1..=25 for the cached path;
    /// `get_bits_long` covers 26..=32; both are folded here).
    pub fn get_bits(&mut self, n: i32) -> u32 {
        debug_assert!((0..=32).contains(&n));
        if n <= 0 {
            return 0;
        }
        let tmp = if n <= 25 {
            self.show_bits(n)
        } else if n == 32 {
            self.cache_be()
        } else {
            self.cache_be() >> (32 - n as u32)
        };
        self.skip_counter(n);
        tmp
    }

    /// `get_bits1`.
    pub fn get_bits1(&mut self) -> u32 {
        self.get_bits(1)
    }

    /// `get_bits_long(s, n)`, 0..=32.
    pub fn get_bits_long(&mut self, n: i32) -> u32 {
        if n == 0 { 0 } else { self.get_bits(n) }
    }

    /// `skip_bits(s, n)` (n >= 0).
    pub fn skip_bits(&mut self, n: i32) {
        debug_assert!(n >= 0);
        self.skip_counter(n);
    }

    /// `skip_bits1`.
    pub fn skip_bits1(&mut self) {
        self.skip_bits(1);
    }

    /// `get_bits_count(s)`.
    #[must_use]
    pub const fn get_bits_count(&self) -> i32 {
        self.index
    }

    /// `get_bits_left(s)`.
    #[must_use]
    pub const fn get_bits_left(&self) -> i32 {
        self.size_in_bits - self.index
    }
}

/// `get_ue_golomb_long()` (libavcodec/golomb.h): unsigned Exp-Golomb,
/// unbounded (0..=UINT32_MAX-1). Overreads return zero bits, exactly like C.
pub fn get_ue_golomb_long(gb: &mut GetBits) -> u32 {
    let buf = gb.show_bits(32);
    let log = 31 - av_log2(buf);
    gb.skip_bits_long(log);
    gb.get_bits_long(log + 1).wrapping_sub(1)
}

/// `get_se_golomb_long()`: signed Exp-Golomb.
///
/// The C code computes `sign = (buf & 1) - 1; return ((buf >> 1) ^ sign) +
/// 1;` in *unsigned* arithmetic and converts the result to `int`. Doing the
/// same in `i32` would arithmetic-shift instead of the C logical shift for
/// `buf >= 2^31`; the port keeps `u32` ops and casts at the end.
pub fn get_se_golomb_long(gb: &mut GetBits) -> i32 {
    let buf = get_ue_golomb_long(gb);
    let sign = (buf & 1).wrapping_sub(1);
    ((buf >> 1) ^ sign).wrapping_add(1) as i32
}

/// `get_leb128()` (libavcodec/leb.h): up to eight little-endian 7-bit groups.
pub fn get_leb128(gb: &mut GetBits) -> i64 {
    let mut ret: i64 = 0;
    for i in 0..8 {
        let byte = gb.get_bits(8);
        ret |= i64::from(byte & 0x7f) << (i * 7);
        if byte & 0x80 == 0 {
            break;
        }
    }
    ret
}
