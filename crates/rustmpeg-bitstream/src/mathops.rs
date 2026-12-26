/*
 * Simple math operations - port of libavcodec/mathops.h.
 *
 * Only the generic (non-arch) inline functions/macros are ported.
 * Arch-specific overrides (ARM/MIPS/PPC/RISCV/X86) are not applicable.
 */

/// `MUL64(a,b)` - signed 64-bit multiply.
#[inline]
pub const fn mul64(a: i64, b: i64) -> i64 {
    // C: ((int64_t)(a) * (int64_t)(b))
    (a as i64).wrapping_mul(b as i64)
}

/// `MULL(a,b,s)` - signed multiply, shift right by `s`.
#[inline]
pub const fn mull(a: i32, b: i32, s: u32) -> i32 {
    ((mul64(a as i64, b as i64)) >> s) as i32
}

/// `MULH(a,b)` - high 32 bits of signed 32x32->64 product.
#[inline]
pub const fn mulh(a: i32, b: i32) -> i32 {
    (mul64(a as i64, b as i64) >> 32) as i32
}

/// `UMULH(a,b)` - high 32 bits of unsigned 32x32->64 product.
#[inline]
pub const fn umulh(a: u32, b: u32) -> u32 {
    (((a as u64) * (b as u64)) >> 32) as u32
}

/// `MAC64(d,a,b)` equivalent: `d + a*b`.
#[inline]
pub const fn mac64(d: i64, a: i32, b: i32) -> i64 {
    d.wrapping_add(mul64(a as i64, b as i64))
}

/// `MLS64(d,a,b)` equivalent: `d - a*b`.
#[inline]
pub const fn mls64(d: i64, a: i32, b: i32) -> i64 {
    d.wrapping_sub(mul64(a as i64, b as i64))
}

/// `MAC16(rt,ra,rb)` equivalent.
#[inline]
pub const fn mac16(rt: i32, ra: i32, rb: i32) -> i32 {
    rt.wrapping_add(ra.wrapping_mul(rb))
}

/// `MUL16(ra,rb)`.
#[inline]
pub const fn mul16(ra: i32, rb: i32) -> i32 {
    ra.wrapping_mul(rb)
}

/// `MLS16(rt,ra,rb)`.
#[inline]
pub const fn mls16(rt: i32, ra: i32, rb: i32) -> i32 {
    rt.wrapping_sub(ra.wrapping_mul(rb))
}

/// `mid_pred` / `median3_c`.
#[inline]
pub const fn mid_pred(a: i32, b: i32, c: i32) -> i32 {
    if a > b {
        if c > a {
            a
        } else if c > b {
            c
        } else {
            b
        }
    } else if b > c {
        if c > a {
            c
        } else {
            a
        }
    } else {
        b
    }
}

/// `median4` as in mathops.h.
#[inline]
pub const fn median4(a: i32, b: i32, c: i32, d: i32) -> i32 {
    if a < b {
        if c < d {
            (if b < d { b } else { d }).wrapping_add(if a > c { a } else { c }) / 2
        } else {
            (if b < c { b } else { c }).wrapping_add(if a > d { a } else { d }) / 2
        }
    } else if c < d {
        (if a < d { a } else { d }).wrapping_add(if b > c { b } else { c }) / 2
    } else {
        (if a < c { a } else { c }).wrapping_add(if b > d { b } else { d }) / 2
    }
}

/// `FF_SIGNBIT(x)` - arithmetic sign bit propagation.
#[inline]
pub const fn ff_signbit(x: i32) -> i32 {
    x >> 31
}

/// `sign_extend` (C macro/function in mathops.h).
#[inline]
pub const fn sign_extend(val: i32, bits: u32) -> i32 {
    let shift = 32u32.saturating_sub(bits);
    ((val as u32) << shift) as i32 >> shift
}

/// `sign_extend64`.
#[inline]
pub const fn sign_extend64(val: i64, bits: u32) -> i64 {
    let shift = 64u32.saturating_sub(bits);
    ((val as u64) << shift) as i64 >> shift
}

/// `zero_extend`.
#[inline]
pub const fn zero_extend(val: u32, bits: u32) -> u32 {
    let shift = 32u32.saturating_sub(bits);
    (val << shift) >> shift
}

/// `NEG_SSR32(a,s)`.
#[inline]
pub const fn neg_ssr32(a: i32, s: u32) -> i32 {
    a >> (32 - s)
}

/// `NEG_USR32(a,s)`.
#[inline]
pub const fn neg_usr32(a: u32, s: u32) -> u32 {
    a >> (32 - s)
}

/// `ff_u8_to_s8`.
#[inline]
pub const fn ff_u8_to_s8(a: u8) -> i8 {
    a as i8
}

/// `ff_sqrf`.
#[inline]
pub fn ff_sqrf(a: f32) -> f32 {
    a * a
}
