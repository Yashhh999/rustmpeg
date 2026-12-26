//! Table-dependent helpers of `libavcodec/mathops.h` (FFmpeg release/9.1)
//! plus the two `libavcodec/mathtables.c` tables they read.
//!
//! The pure helpers (`MUL64`, `MULH`, `median3`, `sign_extend`, ...)
//! live in [`crate::mathops`]; this module carries the parts of
//! `mathops.h` that need the static tables:
//!
//! * [`FF_SQRT_TAB`] / [`FF_INVERSE`] — verbatim from
//!   `libavcodec/mathtables.c` (`ff_sqrt_tab[256]`,
//!   `ff_inverse[257]`).
//! * [`ff_sqrt`] — the generic (`CONFIG_SMALL == 0`) inline
//!   implementation, including the `FASTDIV` Newton step.
//! * [`fastdiv`] — `FASTDIV(a,b)`.
//! * `PACK_2U8` / `PACK_4U8` / `PACK_2U16` and the signed variants —
//!   the little-endian (x86) branch of the macros.
//! * [`MAX_NEG_CROP`] — `#define MAX_NEG_CROP 1024`.
//!
//! The arch overrides (`arm/mathops.h`, `x86/mathops.h`, ...) are not
//! applicable. `ff_crop_tab`, `ff_zigzag_direct`, `ff_zigzag_scan`,
//! `ff_log2_run` and `ff_square_tab` live in
//! `rustmpeg-codecs-video::mathtables` (upstream `mathtables.c`); they
//! are not needed by any `mathops.h` inline function.

#![allow(clippy::unreadable_literal)]

use rustmpeg_util::char::av_log2_16bit;

/// `MAX_NEG_CROP` (`mathops.h`).
pub const MAX_NEG_CROP: usize = 1024;

/// `ff_sqrt_tab[256]` (`mathtables.c`).
pub const FF_SQRT_TAB: [u8; 256] = [
    0, 16, 23, 28, 32, 36, 40, 43, 46, 48, 51, 54, 56, 58, 60, 62,
    64, 66, 68, 70, 72, 74, 76, 77, 79, 80, 82, 84, 85, 87, 88, 90,
    91, 92, 94, 95, 96, 98, 99, 100, 102, 103, 104, 105, 107, 108, 109, 110,
    111, 112, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127,
    128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143,
    144, 144, 145, 146, 147, 148, 149, 150, 151, 151, 152, 153, 154, 155, 156, 156,
    157, 158, 159, 160, 160, 161, 162, 163, 164, 164, 165, 166, 167, 168, 168, 169,
    170, 171, 171, 172, 173, 174, 174, 175, 176, 176, 177, 178, 179, 179, 180, 181,
    182, 182, 183, 184, 184, 185, 186, 186, 187, 188, 188, 189, 190, 190, 191, 192,
    192, 193, 194, 194, 195, 196, 196, 197, 198, 198, 199, 200, 200, 201, 202, 202,
    203, 204, 204, 205, 205, 206, 207, 207, 208, 208, 209, 210, 210, 211, 212, 212,
    213, 213, 214, 215, 215, 216, 216, 217, 218, 218, 219, 219, 220, 220, 221, 222,
    222, 223, 223, 224, 224, 225, 226, 226, 227, 227, 228, 228, 229, 230, 230, 231,
    231, 232, 232, 233, 233, 234, 235, 235, 236, 236, 237, 237, 238, 238, 239, 239,
    240, 240, 241, 242, 242, 243, 243, 244, 244, 245, 245, 246, 246, 247, 247, 248,
    248, 249, 249, 250, 250, 251, 251, 252, 252, 253, 253, 254, 254, 255, 255, 255,
];

/// `ff_inverse[257]` (`mathtables.c`).
pub const FF_INVERSE: [u32; 257] = [
    0, 4294967295, 2147483648, 1431655766, 1073741824, 858993460, 715827883, 613566757, 536870912, 477218589, 429496730, 390451573, 357913942, 330382100, 306783379, 286331154,
    268435456, 252645136, 238609295, 226050911, 214748365, 204522253, 195225787, 186737709, 178956971, 171798692, 165191050, 159072863, 153391690, 148102321, 143165577, 138547333,
    134217728, 130150525, 126322568, 122713352, 119304648, 116080198, 113025456, 110127367, 107374183, 104755300, 102261127, 99882961, 97612894, 95443718, 93368855, 91382283,
    89478486, 87652394, 85899346, 84215046, 82595525, 81037119, 79536432, 78090315, 76695845, 75350304, 74051161, 72796056, 71582789, 70409300, 69273667, 68174085,
    67108864, 66076420, 65075263, 64103990, 63161284, 62245903, 61356676, 60492498, 59652324, 58835169, 58040099, 57266231, 56512728, 55778797, 55063684, 54366675,
    53687092, 53024288, 52377650, 51746594, 51130564, 50529028, 49941481, 49367441, 48806447, 48258060, 47721859, 47197443, 46684428, 46182445, 45691142, 45210183,
    44739243, 44278014, 43826197, 43383509, 42949673, 42524429, 42107523, 41698712, 41297763, 40904451, 40518560, 40139882, 39768216, 39403370, 39045158, 38693400,
    38347923, 38008561, 37675152, 37347542, 37025581, 36709123, 36398028, 36092163, 35791395, 35495598, 35204650, 34918434, 34636834, 34359739, 34087043, 33818641,
    33554432, 33294321, 33038210, 32786010, 32537632, 32292988, 32051995, 31814573, 31580642, 31350127, 31122952, 30899046, 30678338, 30460761, 30246249, 30034737,
    29826162, 29620465, 29417585, 29217465, 29020050, 28825284, 28633116, 28443493, 28256364, 28071682, 27889399, 27709467, 27531842, 27356480, 27183338, 27012373,
    26843546, 26676816, 26512144, 26349493, 26188825, 26030105, 25873297, 25718368, 25565282, 25414008, 25264514, 25116768, 24970741, 24826401, 24683721, 24542671,
    24403224, 24265352, 24129030, 23994231, 23860930, 23729102, 23598722, 23469767, 23342214, 23216040, 23091223, 22967740, 22845571, 22724695, 22605092, 22486740,
    22369622, 22253717, 22139007, 22025474, 21913099, 21801865, 21691755, 21582751, 21474837, 21367997, 21262215, 21157475, 21053762, 20951060, 20849356, 20748635,
    20648882, 20550083, 20452226, 20355296, 20259280, 20164166, 20069941, 19976593, 19884108, 19792477, 19701685, 19611723, 19522579, 19434242, 19346700, 19259944,
    19173962, 19088744, 19004281, 18920561, 18837576, 18755316, 18673771, 18592933, 18512791, 18433337, 18354562, 18276457, 18199014, 18122225, 18046082, 17970575,
    17895698, 17821442, 17747799, 17674763, 17602325, 17530479, 17459217, 17388532, 17318417, 17248865, 17179870, 17111424, 17043522, 16976156, 16909321, 16843010,
    16777216,
];

/// `FASTDIV(a,b)` — `(uint32_t)(((uint64_t)a * ff_inverse[b]) >> 32)`.
#[inline]
pub fn fastdiv(a: u32, b: u32) -> u32 {
    (((a as u64) * (FF_INVERSE[b as usize] as u64)) >> 32) as u32
}

/// `ff_sqrt` (`mathops.h`, generic `CONFIG_SMALL == 0` path).
#[inline]
pub fn ff_sqrt(a: u32) -> u32 {
    let mut b: u32;
    if a < 255 {
        return (u32::from(FF_SQRT_TAB[(a + 1) as usize]) - 1) >> 4;
    } else if a < (1 << 12) {
        b = u32::from(FF_SQRT_TAB[(a >> 4) as usize]) >> 2;
    } else if a < (1 << 14) {
        b = u32::from(FF_SQRT_TAB[(a >> 6) as usize]) >> 1;
    } else if a < (1 << 16) {
        b = u32::from(FF_SQRT_TAB[(a >> 8) as usize]);
    } else {
        let s = av_log2_16bit(a >> 16) >> 1;
        let c = a >> (s + 2);
        b = u32::from(FF_SQRT_TAB[(c >> (s + 8)) as usize]);
        b = fastdiv(c, b) + (b << s);
    }
    b - u32::from(a < b.wrapping_mul(b))
}

/// `PACK_2U8(a,b)` (little-endian branch).
#[inline]
pub const fn pack_2u8(a: u32, b: u32) -> u32 {
    (b << 8) | a
}

/// `PACK_4U8(a,b,c,d)` (little-endian branch).
#[inline]
pub const fn pack_4u8(a: u32, b: u32, c: u32, d: u32) -> u32 {
    (d << 24) | (c << 16) | (b << 8) | a
}

/// `PACK_2U16(a,b)` (little-endian branch).
#[inline]
pub const fn pack_2u16(a: u32, b: u32) -> u32 {
    (b << 16) | a
}

/// `PACK_2S8(a,b)`.
#[inline]
pub const fn pack_2s8(a: i32, b: i32) -> u32 {
    pack_2u8((a & 255) as u32, (b & 255) as u32)
}

/// `PACK_4S8(a,b,c,d)`.
#[inline]
pub const fn pack_4s8(a: i32, b: i32, c: i32, d: i32) -> u32 {
    pack_4u8(
        (a & 255) as u32,
        (b & 255) as u32,
        (c & 255) as u32,
        (d & 255) as u32,
    )
}

/// `PACK_2S16(a,b)`.
#[inline]
pub const fn pack_2s16(a: i32, b: i32) -> u32 {
    pack_2u16((a & 0xffff) as u32, (b & 0xffff) as u32)
}

/// `COPY3_IF_LT(x, y, a, b, c, d)` — statement macro.
#[macro_export]
macro_rules! copy3_if_lt {
    ($x:ident, $y:expr, $a:ident, $b:expr, $c:ident, $d:expr) => {
        if $y < $x {
            $x = $y;
            $a = $b;
            $c = $d;
        }
    };
}

/// `MASK_ABS(mask, level)` — statement macro.
#[macro_export]
macro_rules! mask_abs {
    ($mask:ident, $level:ident) => {
        $mask = $level >> 31;
        $level = ($level ^ $mask) - $mask;
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ff_sqrt_exhaustive_16bit() {
        // Port of libavcodec/tests/mathops.c: for every u in 0..65536,
        // ff_sqrt(u*u) == u and ff_sqrt(u*u-1) == u-1 (u > 0).
        for u in 0..65536u32 {
            let s = u.wrapping_mul(u);
            let root = ff_sqrt(s);
            let root_m1 = ff_sqrt(s.wrapping_sub(1));
            if s != 0 {
                assert_eq!(root, u, "ff_sqrt({s})");
            }
            if u != 0 {
                assert_eq!(root_m1, u - 1, "ff_sqrt({})", s.wrapping_sub(1));
            }
        }
    }

    #[test]
    fn ff_sqrt_large() {
        // Spot-check the Newton branch (a >= 1<<16). u*u must fit u32.
        for u in [256u64, 1000, 65535] {
            let s = (u * u) as u32;
            assert_eq!(ff_sqrt(s), u as u32, "u={u}");
        }
        assert_eq!(ff_sqrt(0), 0);
        assert_eq!(ff_sqrt(1), 1);
        assert_eq!(ff_sqrt(2), 1);
        assert_eq!(ff_sqrt(3), 1);
        assert_eq!(ff_sqrt(4), 2);
        // C quirk: for a = 0xFFFFFFFF the Newton estimate is 65536 and
        // `b * b` wraps to 0, so the `a < b*b` correction is skipped and
        // ff_sqrt returns 65536 (the upstream test only covers u < 65536,
        // where the result is exact).
        assert_eq!(ff_sqrt(0xFFFF_FFFF), 65536);
    }

    #[test]
    fn pack_and_fastdiv() {
        assert_eq!(pack_2u8(0x12, 0x34), 0x3412);
        assert_eq!(pack_4u8(1, 2, 3, 4), 0x0403_0201);
        assert_eq!(pack_2u16(0x1234, 0x5678), 0x5678_1234);
        assert_eq!(pack_2s8(-1, 0x100), 0x00FF);
        assert_eq!(pack_4s8(-1, -2, -3, -4), 0xFC_FD_FE_FF);
        assert_eq!(pack_2s16(-1, 0x1_0000), 0x0000_FFFF);
        for b in 2..=256u32 {
            for &a in &[0u32, 1, 7, 1000, 16_909_558] {
                assert_eq!(fastdiv(a, b), a / b, "a={a} b={b}");
            }
        }
    }

    #[test]
    fn copy3_if_lt_and_mask_abs() {
        let (mut x, mut a, mut c) = (5, 50, 500);
        copy3_if_lt!(x, 3, a, 30, c, 300);
        assert_eq!((x, a, c), (3, 30, 300));
        let (mut x, mut a, mut c) = (5, 50, 500);
        copy3_if_lt!(x, 7, a, 70, c, 700);
        assert_eq!((x, a, c), (5, 50, 500));
        let (mut mask, mut level) = (0, -17);
        mask_abs!(mask, level);
        assert_eq!((mask, level), (-1, 17));
        let (mut mask, mut level) = (0, 17);
        mask_abs!(mask, level);
        assert_eq!((mask, level), (0, 17));
    }
}
