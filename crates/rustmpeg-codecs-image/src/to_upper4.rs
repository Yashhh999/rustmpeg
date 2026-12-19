//! `to_upper4.c` / `to_upper4.h` - uppercase the four bytes of a FOURCC.
//!
//! Upstream keeps `ff_toupper4()` in the header (`to_upper4.h`) and the `.c`
//! file only includes it. The port keeps the exact same expression:
//! `av_toupper()` maps ASCII `a`..`z` to uppercase and leaves every other
//! byte untouched (it is *not* locale-aware).

/// `av_toupper()` (libavutil/avstring.h): ASCII-only, `a`..`z` -> `A`..`Z`.
#[inline]
fn av_toupper(c: u32) -> u32 {
    if (b'a' as u32..=b'z' as u32).contains(&c) {
        c ^ 0x20
    } else {
        c
    }
}

/// `ff_toupper4()`: uppercase each of the four bytes of a FOURCC.
#[inline]
pub fn ff_toupper4(x: u32) -> u32 {
    av_toupper(x & 0xFF)
        | (av_toupper((x >> 8) & 0xFF) << 8)
        | (av_toupper((x >> 16) & 0xFF) << 16)
        | (av_toupper(x >> 24) << 24)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ascii_only() {
        assert_eq!(ff_toupper4(u32::from_le_bytes(*b"abcd")), u32::from_le_bytes(*b"ABCD"));
        assert_eq!(ff_toupper4(u32::from_le_bytes(*b"a1Z9")), u32::from_le_bytes(*b"A1Z9"));
        // high bytes are left untouched
        assert_eq!(ff_toupper4(0xE0E1E2E3), 0xE0E1E2E3);
        assert_eq!(ff_toupper4(0), 0);
    }
}
