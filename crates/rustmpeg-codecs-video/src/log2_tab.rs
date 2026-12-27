//! `ff_log2_tab` - port of `libavutil/log2_tab.c`, which `libavcodec/log2_tab.c`
//! consists of (`FFmpeg` release/9.1).
//!
//! Upstream `libavcodec/log2_tab.c` is a one-line translation unit:
//!
//! ```c
//! #include "libavutil/log2_tab.c"
//! ```
//!
//! so this module is a literal port of `libavutil/log2_tab.c` (release/9.1)
//! into the libavcodec-side crate. `rustmpeg-util`'s `char` module is the
//! parallel port of the same C text for the libavutil side; the two are kept
//! behaviorally equivalent (the oracle test cross-checks them), exactly as the
//! two C translation units include the same source file.
//!
//! The table maps a byte to `floor(log2(byte))`. `ff_log2_tab[0]` is 0 but is
//! never reached by the fast paths, because `ff_log2` forces `v | 1`. The two
//! table consumers from `libavutil/intmath.h` (the header that declares
//! `extern const uint8_t ff_log2_tab[256]`) are ported here as [`ff_log2_c`]
//! and [`ff_log2_16bit_c`]. On GCC with `HAVE_FAST_CLZ` the C compiler instead
//! uses the builtin fast path `31 - __builtin_clz((x) | 1)`; that path and the
//! table path produce identical results, which the oracle test verifies for
//! every `u32` input.
//!
//! # C source (release/9.1, `libavutil/log2_tab.c`)
//!
//! ```c
//! const uint8_t ff_log2_tab[256]={
//!         0,0,1,1,2,2,2,2,3,3,3,3,3,3,3,3,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,
//!         5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,
//!         6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,
//!         6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,
//!         7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,
//!         7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,
//!         7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,
//!         7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7
//! };
//! ```
//!
//! # Traps
//!
//! * [`ff_log2_16bit_c`] assumes `v <= 0xFFFF`; a larger value indexes past
//!   the 256-byte table (out-of-bounds read in C, bounds-check panic here).
//! * [`ff_log2_c`] returns 0 for `v == 0` (both range tests fail and
//!   `ff_log2_tab[0] == 0`), matching `av_log2(0) == 0`.

/// `ff_log2_tab[256]` (`libavutil/log2_tab.c`): `floor(log2(i))` per byte
/// value, with entry 0 unused by the fast path (`ff_log2` forces `v | 1`).
pub const FF_LOG2_TAB: [u8; 256] = [
    0, 0, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
    5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5,
    6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6,
    6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6,
    7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
    7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
    7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
    7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
];

/// `ff_log2_c()` (`libavutil/intmath.h`): table-based floor(log2(v));
/// `ff_log2_c(0) == 0`.
#[inline]
#[must_use]
pub const fn ff_log2_c(v: u32) -> i32 {
    let mut v = v;
    let mut n = 0i32;
    if v & 0xffff_0000 != 0 {
        v >>= 16;
        n += 16;
    }
    if v & 0xff00 != 0 {
        v >>= 8;
        n += 8;
    }
    n + FF_LOG2_TAB[v as usize] as i32
}

/// `ff_log2_16bit_c()` (`libavutil/intmath.h`): 16-bit-input fast path.
///
/// Trap: like C, this assumes `v <= 0xFFFF`; a larger value indexes past
/// `ff_log2_tab` (out-of-bounds read in C, bounds-check panic here).
#[inline]
#[must_use]
pub const fn ff_log2_16bit_c(v: u32) -> i32 {
    let mut v = v;
    let mut n = 0i32;
    if v & 0xff00 != 0 {
        v >>= 8;
        n += 8;
    }
    n + FF_LOG2_TAB[v as usize] as i32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn log2_tab_is_floor_log2() {
        assert_eq!(FF_LOG2_TAB.len(), 256);
        assert_eq!(
            FF_LOG2_TAB[0], 0,
            "ff_log2_tab[0] is unused by the fast path"
        );
        for (i, &v) in FF_LOG2_TAB.iter().enumerate().skip(1) {
            let i = u32::try_from(i).unwrap();
            assert!(
                (1u32 << v) <= i && i < (1u32 << (v + 1)),
                "FF_LOG2_TAB[{i}] = {v} is not floor(log2({i}))"
            );
        }
    }

    /// The GCC `HAVE_FAST_CLZ` path from `libavutil/intmath.h`:
    /// `ff_log2(x) = 31 - __builtin_clz((x) | 1)`.
    #[allow(clippy::cast_possible_wrap, clippy::manual_ilog2)]
    const fn builtin(v: u32) -> i32 {
        (31 - (v | 1).leading_zeros()) as i32
    }

    #[test]
    fn ff_log2_c_matches_builtin_fast_path() {
        // Complete proof, not a sample: for v < 2^16 the C code reduces to the
        // 16-bit fast path, so all 65536 such v are checked directly; for
        // v >= 2^16 the C code shifts v right by 16 and adds 16, so the result
        // depends only on the high 16 bits, which are all checked too.
        for v in 0..=0xFFFFu32 {
            assert_eq!(ff_log2_c(v), builtin(v), "v={v:#06x}");
        }
        for hi in 1..=0xFFFFu32 {
            for lo in [0u32, 1, 0xFF, 0x100, 0xFFFF] {
                let v = (hi << 16) | lo;
                assert_eq!(ff_log2_c(v), 16 + ff_log2_c(hi), "v={v:#010x}");
                assert_eq!(ff_log2_c(v), builtin(v), "v={v:#010x}");
            }
        }
    }

    #[test]
    fn ff_log2_16bit_c_matches_builtin_fast_path() {
        for v in 0..=0xFFFFu32 {
            assert_eq!(ff_log2_16bit_c(v), builtin(v), "v={v:#06x}");
            assert_eq!(ff_log2_16bit_c(v), ff_log2_c(v), "v={v:#06x}");
        }
    }

    #[test]
    #[should_panic(expected = "index out of bounds")]
    fn ff_log2_16bit_c_out_of_range_panics() {
        // C reads ff_log2_tab out of bounds for v > 0xFFFF (undefined
        // behavior); the Rust port bounds-checks. Documented trap.
        let _ = ff_log2_16bit_c(0x1_0000);
    }
}
