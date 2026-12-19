//! `libavutil/utils.c` (release/9.1) port: the small shared helpers
//! `av_get_media_type_string`, `av_get_picture_type_char`,
//! `av_fourcc_make_string`, `av_get_time_base_q` and `av_assert0_fpu`.
//!
//! `av_fourcc_make_string` in C writes into a caller buffer of
//! `AV_FOURCC_MAX_STRING_SIZE` bytes. The longest possible output is
//! `"[255][255][255][255]"` (20 bytes + NUL), so the buffer can never
//! truncate; this port returns the string directly.

use crate::frame::picture_type;
use crate::rational::AVRational;

/// `AV_TIME_BASE` (avutil.h): the microsecond time base.
pub const AV_TIME_BASE: i32 = 1_000_000;

/// `AV_FOURCC_MAX_STRING_SIZE` (avutil.h).
pub const AV_FOURCC_MAX_STRING_SIZE: usize = 32;

/// `enum AVMediaType` values (avutil.h).
pub mod media_type {
    pub const UNKNOWN: i32 = -1;
    pub const VIDEO: i32 = 0;
    pub const AUDIO: i32 = 1;
    pub const DATA: i32 = 2;
    pub const SUBTITLE: i32 = 3;
    pub const ATTACHMENT: i32 = 4;
    pub const NB: i32 = 5;
}

/// `av_get_media_type_string()` (`NULL` -> `None`).
#[must_use]
pub fn av_get_media_type_string(media_type: i32) -> Option<&'static str> {
    match media_type {
        media_type::VIDEO => Some("video"),
        media_type::AUDIO => Some("audio"),
        media_type::DATA => Some("data"),
        media_type::SUBTITLE => Some("subtitle"),
        media_type::ATTACHMENT => Some("attachment"),
        _ => None,
    }
}

/// `av_get_picture_type_char()`.
#[must_use]
pub fn av_get_picture_type_char(pict_type: i32) -> char {
    match pict_type {
        picture_type::I => 'I',
        picture_type::P => 'P',
        picture_type::B => 'B',
        picture_type::S => 'S',
        picture_type::SI => 'i',
        picture_type::SP => 'p',
        picture_type::BI => 'b',
        _ => '?',
    }
}

/// `av_fourcc_make_string()`: printable FourCC bytes are kept as-is, the
/// others become `[N]`. Bytes are emitted least-significant first.
#[must_use]
pub fn av_fourcc_make_string(fourcc: u32) -> String {
    let mut out = String::new();
    let mut fourcc = fourcc;
    for _ in 0..4 {
        let c = (fourcc & 0xff) as i32;
        let print_chr = (b'0' as i32..=b'9' as i32).contains(&c)
            || (b'a' as i32..=b'z' as i32).contains(&c)
            || (b'A' as i32..=b'Z' as i32).contains(&c)
            || (c != 0 && ". -_".contains(c as u8 as char));
        if print_chr {
            out.push(c as u8 as char);
        } else {
            out.push_str(&format!("[{c}]"));
        }
        fourcc >>= 8;
    }
    out
}

/// `av_get_time_base_q()`: `{1, AV_TIME_BASE}`.
#[must_use]
pub fn av_get_time_base_q() -> AVRational {
    AVRational::new(1, AV_TIME_BASE)
}

/// `av_assert0_fpu()`: upstream asserts that the x87/MMX state is present on
/// x86 when `HAVE_MMX_INLINE` is enabled. This crate forbids `unsafe`, so the
/// inline-asm branch cannot be ported; this is the `HAVE_MMX_INLINE == 0`
/// body, a no-op. (`FF_API_ASSERT_FPU` is still true for 9.1:
/// `LIBAVUTIL_VERSION_MAJOR` 61 < 62.)
pub fn av_assert0_fpu() {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn media_and_picture_names() {
        assert_eq!(av_get_media_type_string(media_type::VIDEO), Some("video"));
        assert_eq!(av_get_media_type_string(media_type::AUDIO), Some("audio"));
        assert_eq!(av_get_media_type_string(media_type::DATA), Some("data"));
        assert_eq!(
            av_get_media_type_string(media_type::SUBTITLE),
            Some("subtitle")
        );
        assert_eq!(
            av_get_media_type_string(media_type::ATTACHMENT),
            Some("attachment")
        );
        assert_eq!(av_get_media_type_string(media_type::UNKNOWN), None);
        assert_eq!(av_get_media_type_string(media_type::NB), None);

        assert_eq!(av_get_picture_type_char(picture_type::I), 'I');
        assert_eq!(av_get_picture_type_char(picture_type::SI), 'i');
        assert_eq!(av_get_picture_type_char(picture_type::BI), 'b');
        assert_eq!(av_get_picture_type_char(picture_type::NONE), '?');
        assert_eq!(av_get_picture_type_char(99), '?');
    }

    #[test]
    fn fourcc() {
        assert_eq!(av_fourcc_make_string(0x41424344), "DCBA");
        assert_eq!(av_fourcc_make_string(0x44434241), "ABCD");
        assert_eq!(av_fourcc_make_string(0), "[0][0][0][0]");
        assert_eq!(av_fourcc_make_string(0xffff_ffff), "[255][255][255][255]");
        assert_eq!(av_fourcc_make_string(0x2020_2020), "    ");
        assert_eq!(av_fourcc_make_string(0x0000_002e), ".[0][0][0]");
    }

    #[test]
    fn time_base() {
        assert_eq!(av_get_time_base_q(), AVRational::new(1, 1_000_000));
        av_assert0_fpu();
    }
}
