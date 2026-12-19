//! `libavcodec/opus/rc.c` + `rc.h` (release/9.1) - the Opus range coder,
//! decoder side only (the encoder is not part of the Opus decoder).
//!
//! Rust mapping notes:
//! * `RawBitsContext.position` is a C pointer into the packet; here it is an
//!   index into the same byte slice the [`GetBitContext`] reads (`0..=size`),
//!   decremented exactly where C does `*--position`.
//! * All unsigned arithmetic that C performs modulo 2^32 uses `wrapping_*`.

#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::excessive_precision,
    clippy::float_cmp,
    clippy::if_same_then_else,
    clippy::many_single_char_names,
    clippy::missing_errors_doc,
    clippy::missing_panics_doc,
    clippy::module_name_repetitions,
    clippy::must_use_candidate,
    clippy::needless_range_loop,
    clippy::precedence,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::unreadable_literal,
    clippy::unnecessary_cast,
    clippy::wildcard_imports
)]

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_util::av_log2;

/// `OPUS_RC_BITS`.
pub const OPUS_RC_BITS: u32 = 32;
/// `OPUS_RC_SYM`.
pub const OPUS_RC_SYM: u32 = 8;
/// `OPUS_RC_CEIL`.
pub const OPUS_RC_CEIL: u32 = (1 << OPUS_RC_SYM) - 1;
/// `OPUS_RC_TOP`.
pub const OPUS_RC_TOP: u32 = 1u32 << 31;
/// `OPUS_RC_BOT`.
pub const OPUS_RC_BOT: u32 = OPUS_RC_TOP >> OPUS_RC_SYM;
/// `OPUS_RC_SHIFT`.
pub const OPUS_RC_SHIFT: u32 = OPUS_RC_BITS - OPUS_RC_SYM - 1;

/// `opus_ilog(i)` (`rc.h`): `av_log2(i) + !!(i)`.
#[inline]
#[must_use]
pub fn opus_ilog(i: u32) -> u32 {
    (av_log2(i) + i32::from(i != 0)) as u32
}

/// `RawBitsContext`.
#[derive(Clone, Copy, Debug, Default)]
pub struct RawBitsContext {
    /// C `const uint8_t *position`: index into the packet bytes.
    pub position: usize,
    pub bytes: u32,
    pub cachelen: u32,
    pub cacheval: u32,
}

/// `OpusRangeCoder` (decoder fields; the encoder-only fields are not part of
/// the Opus decoder).
#[derive(Clone)]
pub struct OpusRangeCoder<'a> {
    pub gb: GetBitContext<'a>,
    pub rb: RawBitsContext,
    pub range: u32,
    pub value: u32,
    pub total_bits: u32,
}

impl<'a> Default for OpusRangeCoder<'a> {
    fn default() -> Self {
        Self {
            gb: GetBitContext::init_get_bits(&[]),
            rb: RawBitsContext::default(),
            range: 0,
            value: 0,
            total_bits: 0,
        }
    }
}

/// `opus_rc_tell()`: bits of entropy consumed so far, integer precision.
#[inline]
#[must_use]
pub fn opus_rc_tell(rc: &OpusRangeCoder) -> u32 {
    rc.total_bits
        .wrapping_sub(av_log2(rc.range) as u32)
        .wrapping_sub(1)
}

/// `opus_rc_tell_frac()`: bits consumed to 1/8th bit precision.
#[must_use]
pub fn opus_rc_tell_frac(rc: &OpusRangeCoder) -> u32 {
    let total_bits = rc.total_bits << 3;
    let mut rcbuffer = av_log2(rc.range) as u32 + 1;
    let mut range = rc.range >> (rcbuffer.saturating_sub(16).min(31));

    for _ in 0..3 {
        range = range.wrapping_mul(range) >> 15;
        let bit = range >> 16;
        rcbuffer = (rcbuffer << 1) | bit;
        range >>= bit;
    }

    total_bits.wrapping_sub(rcbuffer)
}

/// `opus_rc_dec_normalize()`.
fn normalize(rc: &mut OpusRangeCoder) {
    while rc.range <= OPUS_RC_BOT {
        rc.value = ((rc.value << OPUS_RC_SYM) | (rc.gb.get_bits(OPUS_RC_SYM as i32) ^ OPUS_RC_CEIL))
            & (OPUS_RC_TOP - 1);
        rc.range <<= OPUS_RC_SYM;
        rc.total_bits += OPUS_RC_SYM;
    }
}

/// `opus_rc_dec_update()`.
fn dec_update(rc: &mut OpusRangeCoder, scale: u32, low: u32, high: u32, total: u32) {
    rc.value = rc.value.wrapping_sub(scale.wrapping_mul(total - high));
    rc.range = if low != 0 {
        scale.wrapping_mul(high - low)
    } else {
        rc.range.wrapping_sub(scale.wrapping_mul(total - high))
    };
    normalize(rc);
}

/// `ff_opus_rc_dec_cdf()`: decode a value from a cumulative distribution.
pub fn ff_opus_rc_dec_cdf(rc: &mut OpusRangeCoder, cdf: &[u16]) -> u32 {
    let total = u32::from(cdf[0]);
    let scale = rc.range / total;
    let mut symbol = rc.value / scale + 1;
    symbol = total - symbol.min(total);

    // C: total = *cdf++; the symbol search starts at the second entry.
    let cdf = &cdf[1..];
    let mut k = 0usize;
    while k + 1 < cdf.len() && u32::from(cdf[k]) <= symbol {
        k += 1;
    }
    let high = u32::from(cdf[k]);
    let low = if k != 0 { u32::from(cdf[k - 1]) } else { 0 };

    dec_update(rc, scale, low, high, total);

    k as u32
}

/// `ff_opus_rc_dec_log()`: decode a bit with probability 2^-bits.
pub fn ff_opus_rc_dec_log(rc: &mut OpusRangeCoder, bits: u32) -> u32 {
    let scale = rc.range >> bits;
    let k;
    if rc.value >= scale {
        rc.value -= scale;
        rc.range -= scale;
        k = 0;
    } else {
        rc.range = scale;
        k = 1;
    }
    normalize(rc);
    k
}

/// `ff_opus_rc_get_raw()`: read raw bits at the end of the frame, backwards.
pub fn ff_opus_rc_get_raw(rc: &mut OpusRangeCoder, count: u32) -> u32 {
    let data = rc.gb.buffer();
    while rc.rb.bytes != 0 && rc.rb.cachelen < count {
        rc.rb.position -= 1;
        rc.rb.cacheval |= u32::from(data[rc.rb.position]) << rc.rb.cachelen;
        rc.rb.cachelen += 8;
        rc.rb.bytes -= 1;
    }

    let value = rc.rb.cacheval & ((1u32 << count) - 1);
    rc.rb.cacheval >>= count;
    rc.rb.cachelen = rc.rb.cachelen.wrapping_sub(count);
    rc.total_bits += count;

    value
}

/// `ff_opus_rc_dec_uint()`: decode a uniformly distributed integer in
/// `0..size`.
pub fn ff_opus_rc_dec_uint(rc: &mut OpusRangeCoder, size: u32) -> u32 {
    let size_m1 = size.wrapping_sub(1);
    let bits = opus_ilog(size_m1);
    let total = if bits > 8 { (size_m1 >> (bits - 8)) + 1 } else { size };

    let scale = rc.range / total;
    let mut k = rc.value / scale + 1;
    k = total.wrapping_sub(k.min(total));
    dec_update(rc, scale, k, k + 1, total);

    if bits > 8 {
        k = (k << (bits - 8)) | ff_opus_rc_get_raw(rc, bits - 8);
        k.min(size_m1)
    } else {
        k
    }
}

/// `ff_opus_rc_dec_uint_step()`: decode an integer with the CELT stereo
/// step distribution.
pub fn ff_opus_rc_dec_uint_step(rc: &mut OpusRangeCoder, k0: i32) -> u32 {
    let total = ((k0 + 1) * 3 + k0) as u32;
    let scale = rc.range / total;
    let mut symbol = rc.value / scale + 1;
    symbol = total - symbol.min(total);

    let k = if (symbol as i32) < (k0 + 1) * 3 {
        symbol / 3
    } else {
        symbol - ((k0 + 1) * 2) as u32
    };

    let (low, high) = if (k as i32) <= k0 {
        (3 * k, 3 * (k + 1))
    } else {
        (k - 1 - k0 as u32 + 3 * (k0 as u32 + 1), k - k0 as u32 + 3 * (k0 as u32 + 1))
    };
    dec_update(rc, scale, low, high, total);
    k
}

/// `ff_opus_rc_dec_uint_tri()`: decode an integer with a triangular
/// distribution.
pub fn ff_opus_rc_dec_uint_tri(rc: &mut OpusRangeCoder, qn: i32) -> u32 {
    let total = (((qn >> 1) + 1) * ((qn >> 1) + 1)) as u32;
    let scale = rc.range / total;
    let mut center = rc.value / scale + 1;
    center = total - center.min(total);

    let (k, low, symbol);
    if center < total >> 1 {
        k = (ff_sqrt(8 * center + 1) - 1) >> 1;
        low = k * (k + 1) >> 1;
        symbol = k + 1;
    } else {
        k = (2 * (qn as u32 + 1) - ff_sqrt(8 * (total - center - 1) + 1)) >> 1;
        low = total - (((qn as u32 + 1 - k) * (qn as u32 + 2 - k)) >> 1);
        symbol = qn as u32 + 1 - k;
    }

    dec_update(rc, scale, low, low + symbol, total);
    k
}

/// `ff_opus_rc_dec_laplace()`: decode a value from a Laplace distribution.
pub fn ff_opus_rc_dec_laplace(rc: &mut OpusRangeCoder, symbol: u32, decay: i32) -> i32 {
    let mut value = 0i32;
    let mut low = 0u32;
    let mut symbol = symbol;

    let scale = rc.range >> 15;
    let mut center = rc.value / scale + 1;
    center = (1 << 15) - center.min(1 << 15);

    if center >= symbol {
        value += 1;
        low = symbol;
        symbol = 1 + (((32768 - 32 - symbol).wrapping_mul((16384 - decay) as u32)) >> 15);

        while symbol > 1 && center >= low + 2 * symbol {
            value += 1;
            symbol = symbol.wrapping_mul(2);
            low += symbol;
            symbol = (((symbol - 2).wrapping_mul(decay as u32)) >> 15) + 1;
        }

        if symbol <= 1 {
            let distance = (center - low) >> 1;
            value += distance as i32;
            low += 2 * distance;
        }

        if center < low + symbol {
            value *= -1;
        } else {
            low += symbol;
        }
    }

    dec_update(rc, scale, low, (low + symbol).min(32768), 32768);

    value
}

/// `ff_opus_rc_dec_init()`: initialize the range decoder on `data`.
pub fn ff_opus_rc_dec_init<'a>(rc: &mut OpusRangeCoder<'a>, data: &'a [u8]) -> i32 {
    if (data.len() as i64) * 8 > i64::from(i32::MAX) {
        return rustmpeg_util::error::averror(22); // AVERROR(EINVAL)
    }
    rc.gb = GetBitContext::init_get_bits(data);

    rc.range = 128;
    rc.value = 127 - rc.gb.get_bits(7);
    rc.total_bits = 9;
    normalize(rc);

    0
}

/// `ff_opus_rc_dec_raw_init()`: set up the raw-bits reader.
///
/// `rightend` is the C `data + size` pointer expressed as an index into the
/// same slice.
pub fn ff_opus_rc_dec_raw_init(rc: &mut OpusRangeCoder, rightend: usize, bytes: u32) {
    rc.rb.position = rightend;
    rc.rb.bytes = bytes;
    rc.rb.cachelen = 0;
    rc.rb.cacheval = 0;
}

// ---------------------------------------------------------------------------
// integer math helpers from `libavcodec/mathops.h` used by the Opus code
// ---------------------------------------------------------------------------

/// `MUL16(a, b)`.
#[inline]
#[must_use]
pub fn mul16(a: i32, b: i32) -> i32 {
    a.wrapping_mul(b)
}

/// `MULH(a, b)`: `MUL64(a, b) >> 32`.
#[inline]
#[must_use]
pub fn mulh(a: i32, b: i32) -> i32 {
    (i64::from(a) * i64::from(b) >> 32) as i32
}

/// `MULL(a, b, s)`: `MUL64(a, b) >> s`.
#[inline]
#[must_use]
pub fn mull(a: i32, b: i32, s: i32) -> i64 {
    (i64::from(a) * i64::from(b)) >> s
}

/// `ff_sqrt_tab[256]` (libavcodec/mathtables.c).
pub static FF_SQRT_TAB: [u8; 256] = [
    0, 16, 23, 28, 32, 36, 40, 43, 46, 48, 51, 54, 56, 58, 60, 62, 64, 66, 68, 70, 72, 74, 76, 77,
    79, 80, 82, 84, 85, 87, 88, 90, 91, 92, 94, 95, 96, 98, 99, 100, 102, 103, 104, 105, 107, 108,
    109, 110, 111, 112, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128,
    129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 144, 145, 146,
    147, 148, 149, 150, 151, 151, 152, 153, 154, 155, 156, 156, 157, 158, 159, 160, 160, 161, 162,
    163, 164, 164, 165, 166, 167, 168, 168, 169, 170, 171, 171, 172, 173, 174, 174, 175, 176, 176,
    177, 178, 179, 179, 180, 181, 182, 182, 183, 184, 184, 185, 186, 186, 187, 188, 188, 189, 190,
    190, 191, 192, 192, 193, 194, 194, 195, 196, 196, 197, 198, 198, 199, 200, 200, 201, 202, 202,
    203, 204, 204, 205, 205, 206, 207, 207, 208, 208, 209, 210, 210, 211, 212, 212, 213, 213, 214,
    215, 215, 216, 216, 217, 218, 218, 219, 219, 220, 220, 221, 222, 222, 223, 223, 224, 224, 225,
    226, 226, 227, 227, 228, 228, 229, 230, 230, 231, 231, 232, 232, 233, 233, 234, 235, 235, 236,
    236, 237, 237, 238, 238, 239, 239, 240, 240, 241, 242, 242, 243, 243, 244, 244, 245, 245, 246,
    246, 247, 247, 248, 248, 249, 249, 250, 250, 251, 251, 252, 252, 253, 253, 254, 254, 255, 255,
    255,
];

/// `ff_sqrt(a)` (mathops.h) - the exact integer square root used by the
/// triangular decoder.
#[must_use]
pub fn ff_sqrt(a: u32) -> u32 {
    let b: u32;
    if a < 255 {
        return (u32::from(FF_SQRT_TAB[(a + 1) as usize]) - 1) >> 4;
    } else if a < (1 << 12) {
        b = u32::from(FF_SQRT_TAB[(a >> 4) as usize]) >> 2;
    } else if a < (1 << 14) {
        b = u32::from(FF_SQRT_TAB[(a >> 6) as usize]) >> 1;
    } else if a < (1 << 16) {
        b = u32::from(FF_SQRT_TAB[(a >> 8) as usize]);
    } else {
        let s = av_log2(a >> 16) >> 1;
        let c = a >> (s + 2);
        let mut b = u32::from(FF_SQRT_TAB[(c >> (s + 8)) as usize]);
        b = fastdiv(c, b) + (b << s);
        return b - u32::from(a < b * b);
    }
    b - u32::from(a < b * b)
}

/// `FASTDIV(a, b)`: `(a * ff_inverse[b]) >> 32` with the upstream
/// `ff_inverse` table values (`floor((2^32 - 1)/b) + 1`, `b = 1` special-cased
/// to `2^32 - 1` as in libavcodec/mathtables.c).
#[inline]
fn fastdiv(a: u32, b: u32) -> u32 {
    let inv: u32 = if b <= 1 {
        u32::MAX
    } else {
        ((((1u64 << 32) - 1) / u64::from(b)) + 1) as u32
    };
    ((u64::from(a) * u64::from(inv)) >> 32) as u32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::opus_tables::ff_celt_model_spread;

    /// Golden vector produced with the C `rc.c` implementation (release/9.1).
    #[test]
    fn range_decoder_golden() {
        let data: [u8; 32] = [
            0xa7, 0x3c, 0x91, 0x05, 0xe2, 0x7b, 0x14, 0xcd, 0x58, 0x66, 0x2f, 0xb0, 0x93, 0x41,
            0xde, 0x0a, 0x75, 0xc8, 0x36, 0x9d, 0x11, 0xfa, 0x64, 0x27, 0x8e, 0x53, 0xcb, 0x02,
            0x39, 0xa4, 0x6f, 0xd8,
        ];
        let mut rc = OpusRangeCoder::default();
        assert_eq!(ff_opus_rc_dec_init(&mut rc, &data), 0);
        assert_eq!(
            (rc.value, rc.range, rc.total_bits),
            (744_601_469, 2_147_483_648, 33)
        );

        for (i, want) in [0u32, 0, 0, 1, 0, 1].into_iter().enumerate() {
            assert_eq!(ff_opus_rc_dec_log(&mut rc, 3), want, "log3[{i}]");
        }
        assert_eq!(opus_rc_tell(&rc), 8);
        assert_eq!(opus_rc_tell_frac(&rc), 63);

        for (i, want) in [2u32, 0, 2, 0].into_iter().enumerate() {
            assert_eq!(ff_opus_rc_dec_cdf(&mut rc, &ff_celt_model_spread), want, "cdf[{i}]");
        }
        for (i, want) in [0u32, 5, 0, 4].into_iter().enumerate() {
            assert_eq!(ff_opus_rc_dec_uint(&mut rc, 6), want, "uint6[{i}]");
        }
        for (i, want) in [5u32, 6, 2].into_iter().enumerate() {
            assert_eq!(ff_opus_rc_dec_uint_tri(&mut rc, 9), want, "tri9[{i}]");
        }
        for (i, want) in [2u32, 1, 3].into_iter().enumerate() {
            assert_eq!(ff_opus_rc_dec_uint_step(&mut rc, 4), want, "step4[{i}]");
        }
        for (i, want) in [1i32, 1, -1].into_iter().enumerate() {
            assert_eq!(ff_opus_rc_dec_laplace(&mut rc, 320, 10), want, "laplace[{i}]");
        }
        assert_eq!(ff_opus_rc_dec_uint(&mut rc, 1000), 784);

        ff_opus_rc_dec_raw_init(&mut rc, 32, 12);
        for (i, want) in [24u32, 30, 27, 8].into_iter().enumerate() {
            assert_eq!(ff_opus_rc_get_raw(&mut rc, 5), want, "raw[{i}]");
        }

        assert_eq!(
            (rc.range, rc.value, rc.total_bits),
            (642_361_600, 120_502_732, 103)
        );
    }

    #[test]
    fn ilog_matches_c() {
        assert_eq!(opus_ilog(0), 0);
        assert_eq!(opus_ilog(1), 1);
        assert_eq!(opus_ilog(2), 2);
        assert_eq!(opus_ilog(255), 8);
        assert_eq!(opus_ilog(256), 9);
        assert_eq!(opus_ilog(u32::MAX), 32);
    }
}
