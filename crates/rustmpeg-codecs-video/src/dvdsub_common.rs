//! DVD subtitle palette parsing - literal port of `libavcodec/dvdsub.c`
//! (release/9.1). The DVD subtitle decoder itself lives in `dvdsub.rs`
//! (a port of `dvdsubdec.c`); this module is the shared helper used by both
//! the decoder and encoder.
//!
//! `ff_dvdsub_parse_palette` reads 16 palette entries with `strtoul(.., 16)`
//! and skips `,` / ASCII whitespace between them. The port reproduces
//! `strtoul` exactly, including the Windows `unsigned long` width (32 bits,
//! so overflow saturates at `0xFFFFFFFF`) and the end-pointer rule that a
//! failed parse leaves the pointer at the original input.

/// `av_isspace`: locale-independent ASCII whitespace.
fn av_isspace(c: u8) -> bool {
    matches!(c, b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r')
}

/// `strtoul(p, &end, 16)` for a NUL-terminated string, with `unsigned long`
/// being 32-bit (Windows LLP64, the reference platform).
///
/// Returns `(value, bytes consumed from the start of `s`)`; on "no digits"
/// the consumed count is 0, exactly like `strtoul`'s end pointer.
fn strtoul16(s: &[u8]) -> (u32, usize) {
    let mut i = 0;
    while i < s.len() && av_isspace(s[i]) {
        i += 1;
    }
    let mut negative = false;
    if i < s.len() && (s[i] == b'+' || s[i] == b'-') {
        negative = s[i] == b'-';
        i += 1;
    }
    // base 16 accepts an optional 0x/0X prefix
    if i + 1 < s.len() && s[i] == b'0' && (s[i + 1] == b'x' || s[i + 1] == b'X') {
        // only if a hex digit follows, per strtoul
        let after = s.get(i + 2).copied().unwrap_or(0);
        if after.is_ascii_hexdigit() {
            i += 2;
        }
    }
    let start_digits = i;
    let mut value: u64 = 0;
    let mut overflow = false;
    while i < s.len() {
        let c = s[i];
        let d = match c {
            b'0'..=b'9' => (c - b'0') as u64,
            b'a'..=b'f' => (c - b'a' + 10) as u64,
            b'A'..=b'F' => (c - b'A' + 10) as u64,
            _ => break,
        };
        value = value.saturating_mul(16).saturating_add(d);
        if value > u32::MAX as u64 {
            overflow = true;
            value = u32::MAX as u64;
        }
        i += 1;
    }
    if i == start_digits {
        // no conversion: end pointer is the original input
        return (0, 0);
    }
    let mut v = value as u32;
    if overflow {
        v = u32::MAX;
    }
    if negative {
        v = (0u32).wrapping_sub(v);
    }
    (v, i)
}

/// `ff_dvdsub_parse_palette`: fills 16 entries from a comma/space separated
/// hex string.
pub fn ff_dvdsub_parse_palette(palette: &mut [u32; 16], p: &str) {
    let bytes = p.as_bytes();
    let mut pos = 0usize;
    for entry in palette.iter_mut() {
        let (v, used) = strtoul16(&bytes[pos..]);
        *entry = v;
        pos += used;
        while pos < bytes.len() && (bytes[pos] == b',' || av_isspace(bytes[pos])) {
            pos += 1;
        }
    }
}
