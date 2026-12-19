//! `libavutil/integer.c` + `integer.h` (release/9.1) port: arbitrary
//! precision signed integers on a fixed 8 × 16-bit limb array.
//!
//! [`AVInteger`] is the C struct verbatim (`uint16_t v[8]`, little-endian
//! limbs). Every operation keeps the C integer arithmetic: `int` carries are
//! kept in full (not truncated to the limb) between iterations, limb stores
//! truncate modulo 2^16, and [`av_cmp_i`] reproduces the `(v >> 16) | 1`
//! sign trick. [`av_mod_i`] takes the C `AVInteger *quot` as
//! `Option<&mut AVInteger>` (the C `NULL` selects an internal temporary) and
//! is a literal port of the shift-and-subtract loop; the `av_assert2`
//! preconditions are compiled out in release builds, so out-of-contract
//! inputs (a negative divisor, division by zero) follow the same C control
//! flow here instead of aborting.
//!
//! [`av_i2int`] only reads `v[0..4]` (the C code ignores the upper limbs),
//! so a value that does not fit in 64 bits is truncated to its low 64 bits.

/// `AV_INTEGER_SIZE` (`integer.h`): number of 16-bit limbs.
pub const AV_INTEGER_SIZE: usize = 8;

/// `AVInteger` (`integer.h`): 8 little-endian 16-bit limbs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct AVInteger {
    pub v: [u16; AV_INTEGER_SIZE],
}

impl AVInteger {
    /// `static const AVInteger zero_i` (all limbs zero).
    pub const ZERO: AVInteger = AVInteger {
        v: [0; AV_INTEGER_SIZE],
    };
}

/// `av_add_i()`: limb-wise addition, carry in the high 16 bits of `int`.
#[must_use]
pub fn av_add_i(mut a: AVInteger, b: AVInteger) -> AVInteger {
    let mut carry: u32 = 0;
    for i in 0..AV_INTEGER_SIZE {
        carry = (carry >> 16) + a.v[i] as u32 + b.v[i] as u32;
        a.v[i] = carry as u16;
    }
    a
}

/// `av_sub_i()`: limb-wise subtraction. The C `int` carry keeps its sign, so
/// the next iteration's `carry >> 16` is an arithmetic shift (-1 on borrow).
#[must_use]
pub fn av_sub_i(mut a: AVInteger, b: AVInteger) -> AVInteger {
    let mut carry: i32 = 0;
    for i in 0..AV_INTEGER_SIZE {
        carry = (carry >> 16) + a.v[i] as i32 - b.v[i] as i32;
        a.v[i] = carry as u16;
    }
    a
}

/// `av_log2_i()`: index of the highest set bit, or -1 for zero (the C code
/// returns -1 even though the header comment says 0).
#[must_use]
pub fn av_log2_i(a: AVInteger) -> i32 {
    for i in (0..AV_INTEGER_SIZE).rev() {
        if a.v[i] != 0 {
            return crate::char::av_log2_16bit(a.v[i] as u32) + 16 * i as i32;
        }
    }
    -1
}

/// `av_mul_i()`: schoolbook multiplication with `unsigned` carries.
#[must_use]
pub fn av_mul_i(a: AVInteger, b: AVInteger) -> AVInteger {
    let mut out = AVInteger::default();
    let na = (av_log2_i(a) + 16) >> 4;
    let nb = (av_log2_i(b) + 16) >> 4;

    for i in 0..na {
        let mut carry: u32 = 0;
        if a.v[i as usize] != 0 {
            let mut j = i;
            while (j as usize) < AV_INTEGER_SIZE && j - i <= nb {
                carry = (carry >> 16)
                    .wrapping_add(out.v[j as usize] as u32)
                    .wrapping_add(
                        (a.v[i as usize] as u32).wrapping_mul(b.v[(j - i) as usize] as u32),
                    );
                out.v[j as usize] = carry as u16;
                j += 1;
            }
        }
    }
    out
}

/// `av_cmp_i()`: 1 if `a > b`, -1 if `a < b`, 0 if equal. The C code compares
/// the top limb as `int16_t` and maps any nonzero difference to `(v >> 16) | 1`.
#[must_use]
pub fn av_cmp_i(a: AVInteger, b: AVInteger) -> i32 {
    let mut v = (a.v[AV_INTEGER_SIZE - 1] as i16 as i32) - (b.v[AV_INTEGER_SIZE - 1] as i16 as i32);
    if v != 0 {
        return (v >> 16) | 1;
    }
    for i in (0..AV_INTEGER_SIZE - 1).rev() {
        v = a.v[i] as i32 - b.v[i] as i32;
        if v != 0 {
            return (v >> 16) | 1;
        }
    }
    0
}

/// `av_shr_i()`: shift right by `s` bits; a negative `s` shifts left. The C
/// `unsigned index = i + (s >> 4)` wraps for negative shifts, which makes the
/// two bounds tests fail and yields zero limbs.
#[must_use]
pub fn av_shr_i(a: AVInteger, s: i32) -> AVInteger {
    let mut out = AVInteger::default();
    for i in 0..AV_INTEGER_SIZE {
        let index = (i as i32 + (s >> 4)) as u32;
        let mut v: u32 = 0;
        let index1 = index.wrapping_add(1);
        if index1 < AV_INTEGER_SIZE as u32 {
            v = a.v[index1 as usize] as u32 * (1u32 << 16);
        }
        if index < AV_INTEGER_SIZE as u32 {
            v |= a.v[index as usize] as u32;
        }
        out.v[i] = (v >> ((s & 15) as u32)) as u16;
    }
    out
}

/// `av_mod_i()`: remainder of `a / b`, storing the quotient through `quot`
/// when given (C `NULL` uses a temporary). Literal port including the
/// recursive negative-dividend normalization and the signed-shift loop.
pub fn av_mod_i(mut quot: Option<&mut AVInteger>, mut a: AVInteger, mut b: AVInteger) -> AVInteger {
    let mut quot_temp = AVInteger::default();
    let quot: &mut AVInteger = match quot.as_deref_mut() {
        Some(q) => q,
        None => &mut quot_temp,
    };

    let mut i = av_log2_i(a) - av_log2_i(b);

    if (a.v[AV_INTEGER_SIZE - 1] as i16) < 0 {
        a = av_mod_i(Some(&mut *quot), av_sub_i(AVInteger::ZERO, a), b);
        *quot = av_sub_i(AVInteger::ZERO, *quot);
        return av_sub_i(AVInteger::ZERO, a);
    }

    // C: av_assert2(a >= 0 && b >= 0); av_assert2(av_log2_i(b) >= 0) —
    // compiled out unless ASSERT_LEVEL >= 2.

    if i > 0 {
        b = av_shr_i(b, -i);
    }

    *quot = AVInteger::default();

    while i >= 0 {
        *quot = av_shr_i(*quot, -1);
        if av_cmp_i(a, b) >= 0 {
            a = av_sub_i(a, b);
            quot.v[0] = quot.v[0].wrapping_add(1);
        }
        b = av_shr_i(b, 1);
        i -= 1;
    }
    a
}

/// `av_div_i()`: quotient of `a / b` (via [`av_mod_i`]).
#[must_use]
pub fn av_div_i(a: AVInteger, b: AVInteger) -> AVInteger {
    let mut quot = AVInteger::default();
    av_mod_i(Some(&mut quot), a, b);
    quot
}

/// `av_int2i()`: sign-extending split of an `int64_t` into limbs.
#[must_use]
pub fn av_int2i(mut a: i64) -> AVInteger {
    let mut out = AVInteger::default();
    for i in 0..AV_INTEGER_SIZE {
        out.v[i] = a as u16;
        a >>= 16;
    }
    out
}

/// `av_i2int()`: reassemble only `v[0..4]` into an `int64_t` (the C cast of a
/// `uint64_t` that may exceed `INT64_MAX` is the two's-complement wrap).
#[must_use]
pub fn av_i2int(a: AVInteger) -> i64 {
    let mut out: u64 = a.v[3] as u64;
    for i in (0..=2).rev() {
        out = (out << 16) | a.v[i] as u64;
    }
    out as i64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_and_arithmetic() {
        for &a in &[0i64, 1, -1, 7, 123456789, -987654321, i64::MAX, i64::MIN] {
            let ai = av_int2i(a);
            assert_eq!(av_i2int(ai), a);
        }
        let a = av_int2i(123456789);
        let b = av_int2i(1234);
        assert_eq!(av_i2int(av_add_i(a, b)), 123456789 + 1234);
        assert_eq!(av_i2int(av_sub_i(a, b)), 123456789 - 1234);
        assert_eq!(av_i2int(av_mul_i(a, b)), 123456789 * 1234);
        assert_eq!(av_i2int(av_div_i(a, b)), 123456789 / 1234);
    }

    #[test]
    fn shifts_and_log2() {
        let a = av_int2i(0x1234_5678);
        assert_eq!(av_i2int(av_shr_i(a, 9)), 0x1234_5678i64 >> 9);
        assert_eq!(av_i2int(av_shr_i(a, -9)), 0x1234_5678i64 << 9);
        assert_eq!(av_log2_i(a), 28);
        assert_eq!(av_log2_i(AVInteger::ZERO), -1);
    }

    #[test]
    fn cmp_matches_signed_order() {
        for &(a, b) in &[
            (0i64, 0i64),
            (1, 0),
            (0, 1),
            (-1, 1),
            (1, -1),
            (-5, -3),
            (i64::MAX, i64::MIN),
            (65535, 65536),
            (65536, 65535),
        ] {
            let ai = av_int2i(a);
            let bi = av_int2i(b);
            assert_eq!(av_cmp_i(ai, bi), (a > b) as i32 - (a < b) as i32);
        }
    }

    #[test]
    fn mod_matches_c_remainder() {
        // Upstream's contract is a non-negative divisor (av_assert2); a
        // negative one is out of contract and the C release build returns
        // `a` with quotient 0, so only valid inputs are compared here.
        for &(a, b) in &[(7i64, 3i64), (100, 7), (-7, 3), (-7, 2), (123456789, 4321)] {
            let mut q = AVInteger::default();
            let r = av_mod_i(Some(&mut q), av_int2i(a), av_int2i(b));
            assert_eq!(av_i2int(r), a % b);
            assert_eq!(av_i2int(q), a / b);
        }
        // Out-of-contract negative divisor: observable release-C behavior.
        let mut q = AVInteger::default();
        assert_eq!(
            av_i2int(av_mod_i(Some(&mut q), av_int2i(7), av_int2i(-3))),
            7
        );
        assert_eq!(av_i2int(q), 0);
    }

    #[test]
    fn i2int_ignores_upper_limbs() {
        let mut a = AVInteger::default();
        a.v[4] = 0xffff;
        a.v[0] = 1;
        assert_eq!(av_i2int(a), 1);
    }
}
