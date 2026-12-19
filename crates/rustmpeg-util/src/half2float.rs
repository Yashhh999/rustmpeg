//! `libavutil/half2float.c` + `half2float.h` (release/9.1) port: the
//! float16 → float32 conversion tables.
//!
//! The C header selects between the compiler's `_Float16` conversion
//! (`HAVE_FAST_FLOAT16`) and the reference table lookup. This port implements
//! the table path literally (the reference release/9.1 build has
//! `HAVE_FAST_FLOAT16 0`); the hardware path is a platform optimization with
//! different NaN-payload behaviour and is not modeled.
//!
//! [`Half2FloatTables`] is the C struct (3072 × `uint32_t` mantissa,
//! 64 × `uint32_t` exponent, 64 × `uint16_t` offset = 12672 bytes on the
//! x86-64 oracle); [`ff_init_half2float_tables`] fills it exactly like the C
//! loops and [`half2float`] is the header's inline lookup.

/// `Half2FloatTables` (`half2float.h`), non-`HAVE_FAST_FLOAT16` members.
#[derive(Clone)]
pub struct Half2FloatTables {
    /// `uint32_t mantissatable[3072]`.
    pub mantissatable: [u32; 3072],
    /// `uint32_t exponenttable[64]`.
    pub exponenttable: [u32; 64],
    /// `uint16_t offsettable[64]`.
    pub offsettable: [u16; 64],
}

impl Default for Half2FloatTables {
    fn default() -> Self {
        Self {
            mantissatable: [0; 3072],
            exponenttable: [0; 64],
            offsettable: [0; 64],
        }
    }
}

/// `convertmantissa()` (`!HAVE_FAST_FLOAT16`): normalize the 10-bit half
/// mantissa into a float32 mantissa with exponent bias adjustment.
fn convertmantissa(i: u32) -> u32 {
    let mut m = (i << 13) as i32; // Zero pad mantissa bits
    let mut e: i32 = 0; // Zero exponent

    while m & 0x0080_0000 == 0 {
        // While not normalized
        e -= 0x0080_0000; // Decrement exponent (1<<23)
        m = m.wrapping_shl(1); // Shift mantissa
    }

    m &= !0x0080_0000; // Clear leading 1 bit
    e += 0x3880_0000; // Adjust bias ((127-14)<<23)

    (m | e) as u32 // Return combined number
}

/// `ff_init_half2float_tables()`: fill the mantissa/exponent/offset tables.
pub fn ff_init_half2float_tables(t: &mut Half2FloatTables) {
    t.mantissatable[0] = 0;
    for i in 1..1024usize {
        t.mantissatable[i] = convertmantissa(i as u32);
    }
    for i in 1024..2048usize {
        t.mantissatable[i] = 0x3800_0000u32.wrapping_add(((i - 1024) as u32) << 13);
    }
    for i in 2048..3072usize {
        t.mantissatable[i] = t.mantissatable[i - 1024] | 0x0040_0000;
    }
    t.mantissatable[2048] = t.mantissatable[1024];

    t.exponenttable[0] = 0;
    for i in 1..31usize {
        t.exponenttable[i] = (i as u32) << 23;
    }
    for i in 33..63usize {
        t.exponenttable[i] = 0x8000_0000u32.wrapping_add(((i - 32) as u32) << 23);
    }
    t.exponenttable[31] = 0x4780_0000;
    t.exponenttable[32] = 0x8000_0000;
    t.exponenttable[63] = 0xC780_0000;

    t.offsettable[0] = 0;
    for i in 1..64usize {
        t.offsettable[i] = 1024;
    }
    t.offsettable[31] = 2048;
    t.offsettable[32] = 0;
    t.offsettable[63] = 2048;
}

/// `half2float()` (the `!HAVE_FAST_FLOAT16` branch): table lookup returning
/// the float32 bit pattern. C adds the two `uint32_t` table entries with
/// unsigned wrap-around, kept here.
#[inline]
#[must_use]
pub fn half2float(h: u16, t: &Half2FloatTables) -> u32 {
    let hi = (h >> 10) as usize;
    t.mantissatable[t.offsettable[hi] as usize + (h & 0x3ff) as usize]
        .wrapping_add(t.exponenttable[hi])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn size_and_known_conversions() {
        assert_eq!(
            std::mem::size_of::<Half2FloatTables>(),
            3072 * 4 + 64 * 4 + 64 * 2
        );
        let mut t = Half2FloatTables::default();
        ff_init_half2float_tables(&mut t);
        assert_eq!(half2float(0x0000, &t), 0x0000_0000);
        assert_eq!(half2float(0x8000, &t), 0x8000_0000);
        assert_eq!(half2float(0x3c00, &t), 0x3f80_0000); // 1.0
        assert_eq!(half2float(0xbc00, &t), 0xbf80_0000); // -1.0
        assert_eq!(half2float(0x7c00, &t), 0x7f80_0000); // +inf
        assert_eq!(half2float(0xfc00, &t), 0xff80_0000); // -inf
        assert_eq!(half2float(0x3555, &t), 0x3eaa_a000); // 1/3 ~
    }
}
