//! Shared text/AVIO primitives for the line-oriented subtitle demuxers in
//! this crate: `ff_get_line` (libavformat/aviobuf.c), the `sscanf` subset
//! they parse their timestamp lines with, and `avpriv_set_pts_info`.
//!
//! The scanner models C string semantics: a NUL byte ends the input, so
//! conversions never read past it. Numeric conversions saturate like
//! `strtol`/`strtoul` on a 32-bit-`long` platform (the Windows oracle),
//! where `%d` goes through `long` = `int32` and `%u` through
//! `unsigned long` = `uint32`.

use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_util::{AVRational, av_reduce};

/// C `isspace`.
pub(crate) fn is_space(c: u8) -> bool {
    matches!(c, b' ' | b'\t' | b'\n' | 0x0B | 0x0C | b'\r')
}

/// View of a buffer as a C string: everything up to the first NUL byte.
pub(crate) fn c_str(data: &[u8]) -> &[u8] {
    match data.iter().position(|&b| b == 0) {
        Some(n) => &data[..n],
        None => data,
    }
}

/// C `strcspn`.
pub(crate) fn strcspn(s: &[u8], set: &[u8]) -> usize {
    s.iter().position(|c| set.contains(c)).unwrap_or(s.len())
}

fn read_r8(io: &mut dyn AvioRead) -> u8 {
    let mut b = [0u8; 1];
    match io.avio_read(&mut b) {
        Ok(1) => b[0],
        _ => 0,
    }
}

/// `ff_get_line` (libavformat/aviobuf.c): reads up to `maxlen - 1` bytes,
/// keeping the line terminator, stopping after CR/LF/NUL. A consumed CR
/// that is not followed by LF is pushed back.
pub(crate) fn get_line(io: &mut dyn AvioRead, maxlen: usize) -> Vec<u8> {
    let mut out = Vec::new();
    let mut c;
    loop {
        c = read_r8(io);
        if c != 0 && out.len() < maxlen.saturating_sub(1) {
            out.push(c);
        }
        if c == b'\n' || c == b'\r' || c == 0 {
            break;
        }
    }
    if c == b'\r' {
        let c2 = read_r8(io);
        if c2 != b'\n' && !io.avio_eof() {
            let _ = io.avio_seek(-1, 1); // SEEK_CUR
        }
    }
    out
}

/// `avpriv_set_pts_info` subset: `av_reduce` with `INT_MAX`, keeping the
/// old time base when the reduction is inexact.
pub(crate) fn set_pts_info(tb: &mut AVRational, pts_num: u32, pts_den: u32) {
    let (num, den, exact) = av_reduce(i64::from(pts_num), i64::from(pts_den), i64::from(i32::MAX));
    if exact != 0 {
        *tb = AVRational::new(num, den);
    }
}

/// Minimal `sscanf` engine for the conversions the demuxers use
/// (`%d`, `%u`, field widths, `%c`, literals). Input is a C string.
pub(crate) struct Scan<'a> {
    s: &'a [u8],
    i: usize,
}

impl<'a> Scan<'a> {
    pub(crate) fn new(s: &'a [u8]) -> Self {
        Self { s, i: 0 }
    }

    /// Current byte, or 0 at end of string.
    fn at(&self) -> u8 {
        self.s.get(self.i).copied().unwrap_or(0)
    }

    /// Current offset (`%n`).
    pub(crate) fn pos(&self) -> usize {
        self.i
    }

    /// Whitespace skip performed by every conversion except `%c`/`%[`.
    fn skip_ws(&mut self) {
        while self.i < self.s.len() && is_space(self.s[self.i]) {
            self.i += 1;
        }
    }

    /// A whitespace directive in the format string (`' '`): matches any
    /// amount of whitespace, including none (C `scanf`).
    pub(crate) fn ws(&mut self) {
        self.skip_ws();
    }

    /// One literal character of the format string.
    pub(crate) fn ch(&mut self, c: u8) -> bool {
        if self.i < self.s.len() && self.s[self.i] == c {
            self.i += 1;
            true
        } else {
            false
        }
    }

    /// The sign/digit run shared by `%d` and `%u`; `width` is the field
    /// width (counted after whitespace skipping, as scanf does).
    fn number(&mut self, width: usize) -> Option<(bool, u64)> {
        self.skip_ws();
        let mut rem = width;
        let mut neg = false;
        if rem == 0 {
            return None;
        }
        match self.at() {
            b'+' => {
                self.i += 1;
                rem -= 1;
            }
            b'-' => {
                neg = true;
                self.i += 1;
                rem -= 1;
            }
            _ => {}
        }
        let start = self.i;
        let mut v: u64 = 0;
        while rem > 0 && self.at().is_ascii_digit() {
            v = v
                .saturating_mul(10)
                .saturating_add(u64::from(self.at() - b'0'));
            self.i += 1;
            rem -= 1;
        }
        if self.i == start {
            None
        } else {
            Some((neg, v))
        }
    }

    /// Convert a parsed magnitude like `strtol` into an `int`.
    #[allow(clippy::cast_possible_wrap, clippy::cast_possible_truncation)]
    fn to_int(neg: bool, mag: u64) -> i32 {
        // The magnitude is clamped to the 32-bit `long` range first, so the
        // casts below cannot wrap (the oracle platform has 32-bit `long`).
        let v: i64 = if neg {
            -(mag.min(1 << 31) as i64)
        } else {
            mag.min(u64::from(i32::MAX as u32)) as i64
        };
        v as i32
    }

    /// Convert a parsed magnitude like `strtoll` into an `i64`.
    fn to_long_long(neg: bool, mag: u64) -> i64 {
        if neg {
            if mag >= 1u64 << 63 {
                i64::MIN
            } else {
                #[allow(clippy::cast_possible_wrap)]
                let v = mag as i64;
                -v
            }
        } else if mag > i64::MAX as u64 {
            i64::MAX
        } else {
            #[allow(clippy::cast_possible_wrap)]
            let v = mag as i64;
            v
        }
    }

    /// `%d`: optional sign and decimal digits.
    pub(crate) fn int(&mut self) -> Option<i32> {
        let (neg, mag) = self.number(usize::MAX)?;
        Some(Self::to_int(neg, mag))
    }

    /// `%lld` (`SCNd64`): like `%d` but through 64-bit `strtoll` semantics.
    pub(crate) fn long_long(&mut self) -> Option<i64> {
        let (neg, mag) = self.number(usize::MAX)?;
        Some(Self::to_long_long(neg, mag))
    }

    /// `%<width>d` (e.g. `%3d` in a probe pattern).
    pub(crate) fn int_width(&mut self, width: usize) -> Option<i32> {
        let (neg, mag) = self.number(width)?;
        Some(Self::to_int(neg, mag))
    }

    /// `%u`: like `%d` but converted through `unsigned long`.
    #[allow(clippy::cast_possible_truncation)]
    pub(crate) fn uint(&mut self) -> Option<u32> {
        let (neg, mag) = self.number(usize::MAX)?;
        // Clamped to the 32-bit `unsigned long` range before the cast.
        let m = mag.min(u64::from(u32::MAX)) as u32;
        Some(if neg { m.wrapping_neg() } else { m })
    }

    /// `%c`: exactly one character (None at end of string).
    pub(crate) fn any(&mut self) -> Option<u8> {
        let c = self.s.get(self.i).copied()?;
        if c == 0 {
            return None;
        }
        self.i += 1;
        Some(c)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scanf_subset() {
        let mut sc = Scan::new(b"  -12:7x");
        assert_eq!(sc.int(), Some(-12));
        assert!(sc.ch(b':'));
        assert_eq!(sc.uint(), Some(7));
        assert_eq!(sc.any(), Some(b'x'));
        assert_eq!(sc.any(), None);

        // Field width limits the conversion, sign included.
        let mut sc = Scan::new(b"1234");
        assert_eq!(sc.int_width(3), Some(123));
        assert_eq!(sc.int_width(3), Some(4));

        // %u wraps a negative value through unsigned long.
        let mut sc = Scan::new(b"-1");
        assert_eq!(sc.uint(), Some(u32::MAX));

        // %lld saturates like strtoll at the int64 limits.
        let mut sc = Scan::new(b"-12");
        assert_eq!(sc.long_long(), Some(-12));
        let mut sc = Scan::new(b"9223372036854775808");
        assert_eq!(sc.long_long(), Some(i64::MAX));
        let mut sc = Scan::new(b"-9223372036854775809");
        assert_eq!(sc.long_long(), Some(i64::MIN));
        let mut sc = Scan::new(b"junk");
        assert_eq!(sc.long_long(), None);
    }

    #[test]
    fn c_helpers() {
        assert_eq!(c_str(b"abc\0def"), b"abc");
        assert_eq!(strcspn(b"ab\r\ncd", b"\r\n"), 2);
        assert_eq!(strcspn(b"abcd", b"\r\n"), 4);
    }
}
