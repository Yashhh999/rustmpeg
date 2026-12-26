use crate::reader::GetBitContext;

/// Get unary code of limited length
/// @param gb GetBitContext
/// @param[in] stop The bitstop value (unary code of 1's or 0's)
/// @param[in] len Maximum length
/// @return unary 0 based code index. This is also the length in bits of the
/// code excluding the stop bit.
/// (in case len=1)
/// 1            0
/// 0            1
/// (in case len=2)
/// 1            0
/// 01           1
/// 00           2
/// (in case len=3)
/// 1            0
/// 01           1
/// 001          2
/// 000          3
#[inline]
pub fn get_unary(gb: &mut GetBitContext<'_>, stop: u32, len: i32) -> i32 {
    let mut i: i32 = 0;
    while i < len && gb.get_bits1() != stop {
        i += 1;
    }
    i
}

/// Get unary code terminated by a 0 with a maximum length of 33
/// @param gb GetBitContext
/// @return Unary length/index
#[inline]
pub fn get_unary_0_33(gb: &mut GetBitContext<'_>) -> i32 {
    get_unary(gb, 0, 33)
}

#[inline]
pub fn get_unary_0_9(gb: &mut GetBitContext<'_>) -> i32 {
    get_unary(gb, 0, 9)
}
