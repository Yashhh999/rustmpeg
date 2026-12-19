//! `aandcttab.c` - AAN (Arai, Agui and Nakajima) (I)DCT tables.
//!
//! Two 8x8 `uint16_t` tables scaled up by 14 bits, used by the JPEG-family
//! integer DCT/IDCT. The values are copied verbatim from upstream 9.1.

/// `ff_aanscales[64]` - forward AAN DCT scale factors.
pub const FF_AANSCALES: [u16; 64] = [
    16384, 22725, 21407, 19266, 16384, 12873, 8867, 4520, 22725, 31521, 29692, 26722, 22725, 17855,
    12299, 6270, 21407, 29692, 27969, 25172, 21407, 16819, 11585, 5906, 19266, 26722, 25172, 22654,
    19266, 15137, 10426, 5315, 16384, 22725, 21407, 19266, 16384, 12873, 8867, 4520, 12873, 17855,
    16819, 15137, 12873, 10114, 6967, 3552, 8867, 12299, 11585, 10426, 8867, 6967, 4799, 2446, 4520,
    6270, 5906, 5315, 4520, 3552, 2446, 1247,
];

/// `ff_inv_aanscales[64]` - inverse AAN IDCT scale factors.
pub const FF_INV_AANSCALES: [u16; 64] = [
    4096, 2953, 3135, 3483, 4096, 5213, 7568, 14846, 2953, 2129, 2260, 2511, 2953, 3759, 5457,
    10703, 3135, 2260, 2399, 2666, 3135, 3990, 5793, 11363, 3483, 2511, 2666, 2962, 3483, 4433,
    6436, 12625, 4096, 2953, 3135, 3483, 4096, 5213, 7568, 14846, 5213, 3759, 3990, 4433, 5213,
    6635, 9633, 18895, 7568, 5457, 5793, 6436, 7568, 9633, 13985, 27432, 14846, 10703, 11363,
    12625, 14846, 18895, 27432, 53809,
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tables_are_transposes_like_the_c_source() {
        // The 8x8 tables are symmetric, as in the C file.
        for y in 0..8 {
            for x in 0..8 {
                assert_eq!(FF_AANSCALES[y * 8 + x], FF_AANSCALES[x * 8 + y]);
                assert_eq!(FF_INV_AANSCALES[y * 8 + x], FF_INV_AANSCALES[x * 8 + y]);
            }
        }
        // DC entries are the documented powers of two.
        assert_eq!(FF_AANSCALES[0], 16384);
        assert_eq!(FF_INV_AANSCALES[0], 4096);
    }
}
