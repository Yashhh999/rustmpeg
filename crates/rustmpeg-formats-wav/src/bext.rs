//! `bext` broadcast-extension chunk and `wav_metadata_conv`.
//!
//! Literal ports of:
//! - `wav_parse_bext_string()` / `wav_parse_bext_tag()` / `wav_metadata_conv`
//!   (`libavformat/wavdec.c`, demux)
//! - `bwf_write_bext_string()` / `bwf_write_bext_chunk()` (`libavformat/wavenc.c`,
//!   mux)
//!
//! The chunk is the EBU Tech 3285 broadcast extension: five fixed-length text
//! fields, a 64-bit time reference, a version word, a 64-byte UMID, 190 reserved
//! bytes and an optional NUL-terminated coding history. Upstream reads/writes
//! it field by field, ignoring the chunk size except for the coding history;
//! that is preserved here.

use rustmpeg_format_core::avio::{AvioRead, AvioWrite, MemoryIo};
use rustmpeg_format_core::metadata::{AVMetadataConv, ff_metadata_conv};
use rustmpeg_util::intreadwrite::av_wl32;
use rustmpeg_util::opt::{AVDictionary, av_dict_get, av_dict_set};
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA};

/// `wav_metadata_conv[]` (`libavformat/wavdec.c`): bext native names ->
/// generic metadata names.
pub const WAV_METADATA_CONV: &[AVMetadataConv] = &[
    AVMetadataConv {
        native: "description",
        generic: "comment",
    },
    AVMetadataConv {
        native: "originator",
        generic: "encoded_by",
    },
    AVMetadataConv {
        native: "origination_date",
        generic: "date",
    },
    AVMetadataConv {
        native: "origination_time",
        generic: "creation_time",
    },
];

/// `ff_metadata_conv_ctx(s, NULL, wav_metadata_conv)`.
pub fn wav_metadata_to_generic(metadata: &mut Option<AVDictionary>) {
    ff_metadata_conv(metadata, None, Some(WAV_METADATA_CONV));
}

/// C string view of `bytes`: everything up to the first NUL (lossy UTF-8,
/// like every other string in the local `AVDictionary`).
fn c_string(bytes: &[u8]) -> String {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).into_owned()
}

/// `ffio_read_size()`: read exactly `buf.len()` bytes; a short read is
/// `AVERROR_INVALIDDATA` (even when the underlying error is `AVERROR_EOF`).
fn read_size(io: &mut dyn AvioRead, buf: &mut [u8]) -> Result<(), i32> {
    match io.avio_read(buf) {
        Ok(n) if n == buf.len() => Ok(()),
        Err(e) if e != AVERROR_EOF => Err(e),
        _ => Err(AVERROR_INVALIDDATA),
    }
}

/// `avio_skip()`: seek relative, failure ignored by all bext callers.
fn skip(io: &mut dyn AvioRead, n: i64) {
    if n > 0 {
        let _ = io.avio_seek(n, 1);
    }
}

/// `avio_rl16()`: a short read yields the zero-padded value (C latches
/// `eof_reached` and returns 0 bytes).
fn rl16(io: &mut dyn AvioRead) -> u16 {
    let mut b = [0u8; 2];
    let n = io.avio_read(&mut b).unwrap_or(0);
    let mut v = [0u8; 2];
    v[..n].copy_from_slice(&b[..n]);
    u16::from_le_bytes(v)
}

/// `avio_rl64()` (see [`rl16`]).
fn rl64(io: &mut dyn AvioRead) -> u64 {
    let mut b = [0u8; 8];
    let n = io.avio_read(&mut b).unwrap_or(0);
    let mut v = [0u8; 8];
    v[..n].copy_from_slice(&b[..n]);
    u64::from_le_bytes(v)
}

/// `avio_rb64()` (see [`rl16`]).
fn rb64(io: &mut dyn AvioRead) -> u64 {
    let mut b = [0u8; 8];
    let n = io.avio_read(&mut b).unwrap_or(0);
    let mut v = [0u8; 8];
    v[..n].copy_from_slice(&b[..n]);
    u64::from_be_bytes(v)
}

/// `wav_parse_bext_string()`: read a fixed-length field, store it when the
/// C string is non-empty.
fn parse_bext_string(
    io: &mut dyn AvioRead,
    metadata: &mut Option<AVDictionary>,
    key: &str,
    length: usize,
) -> Result<(), i32> {
    let mut temp = vec![0u8; length];
    read_size(io, &mut temp)?;
    let value = c_string(&temp);
    if !value.is_empty() {
        av_dict_set(metadata, Some(key), Some(&value), 0);
    }
    Ok(())
}

/// `wav_parse_bext_tag()`: parse a `bext` chunk payload of `size` bytes.
///
/// # Errors
/// `AVERROR_INVALIDDATA` on a truncated fixed field, an oversized coding
/// history (> 1 MiB) or a truncated coding history.
pub fn read_bext_tag(
    io: &mut dyn AvioRead,
    metadata: &mut Option<AVDictionary>,
    size: i64,
) -> Result<(), i32> {
    parse_bext_string(io, metadata, "description", 256)?;
    parse_bext_string(io, metadata, "originator", 32)?;
    parse_bext_string(io, metadata, "originator_reference", 32)?;
    parse_bext_string(io, metadata, "origination_date", 10)?;
    parse_bext_string(io, metadata, "origination_time", 8)?;

    let time_reference = rl64(io);
    av_dict_set(
        metadata,
        Some("time_reference"),
        Some(&format!("{time_reference}")),
        0,
    );

    // Version >= 1 carries a UMID; version 0 leaves 254 reserved bytes.
    let mut umid_parts = [0u64; 8];
    let mut umid_mask: u64 = 0;
    if rl16(io) >= 1 {
        for part in &mut umid_parts {
            *part = rb64(io);
            umid_mask |= *part;
        }
        if umid_mask != 0 {
            // SMPTE 330M-2004 Annex C formatting.
            let s = if umid_parts[4] == 0
                && umid_parts[5] == 0
                && umid_parts[6] == 0
                && umid_parts[7] == 0
            {
                // basic UMID
                format!(
                    "0x{:016X}{:016X}{:016X}{:016X}",
                    umid_parts[0], umid_parts[1], umid_parts[2], umid_parts[3]
                )
            } else {
                // extended UMID
                format!(
                    "0x{:016X}{:016X}{:016X}{:016X}{:016X}{:016X}{:016X}{:016X}",
                    umid_parts[0],
                    umid_parts[1],
                    umid_parts[2],
                    umid_parts[3],
                    umid_parts[4],
                    umid_parts[5],
                    umid_parts[6],
                    umid_parts[7]
                )
            };
            av_dict_set(metadata, Some("umid"), Some(&s), 0);
        }
        skip(io, 190);
    } else {
        skip(io, 254);
    }

    if size > 602 {
        let coding_history_size = size - 602;
        if coding_history_size > 1024 * 1024 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut history = vec![0u8; coding_history_size as usize];
        read_size(io, &mut history)?;
        let value = c_string(&history);
        av_dict_set(metadata, Some("coding_history"), Some(&value), 0);
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// Mux side
// ---------------------------------------------------------------------------

/// `avio_wl32()`.
fn avio_wl32(io: &mut dyn AvioWrite, v: u32) -> Result<(), i32> {
    let mut b = [0u8; 4];
    av_wl32(&mut b, v);
    io.avio_write(&b)?;
    Ok(())
}

/// `ff_end_tag()` (`riffenc.c`) on a seekable scratch buffer.
fn end_tag(io: &mut MemoryIo, start: i64) -> Result<(), i32> {
    debug_assert_eq!(start & 1, 0);
    let pos = AvioWrite::avio_tell(io);
    if pos & 1 != 0 {
        io.avio_write(&[0u8])?;
    }
    io.avio_seek(start - 4, 0)?;
    let mut b = [0u8; 4];
    av_wl32(&mut b, (pos - start) as u32);
    io.avio_write(&b)?;
    io.avio_seek((pos + 1) & !1, 0)?;
    Ok(())
}

/// `ffio_fill(pb, 0, count)`: writes nothing for a non-positive count.
fn fill(io: &mut dyn AvioWrite, count: i64) -> Result<(), i32> {
    let zeros = [0u8; 256];
    let mut left = count;
    while left > 0 {
        let n = left.min(zeros.len() as i64) as usize;
        io.avio_write(&zeros[..n])?;
        left -= n as i64;
    }
    Ok(())
}

/// C string bytes of a dictionary value (everything up to the first NUL).
fn c_str_bytes(s: &str) -> &[u8] {
    let b = s.as_bytes();
    match b.iter().position(|&c| c == 0) {
        Some(end) => &b[..end],
        None => b,
    }
}

/// `bwf_write_bext_string()`: write the metadata value (truncated to
/// `maxlen`), zero-filled to `maxlen`.
fn put_bext_string(
    io: &mut dyn AvioWrite,
    metadata: Option<&AVDictionary>,
    key: &str,
    maxlen: usize,
) -> Result<(), i32> {
    let mut len = 0usize;
    if let Some(tag) = av_dict_get(metadata, key, None, 0) {
        let value = c_str_bytes(tag.value.as_deref().unwrap_or(""));
        len = value.len().min(maxlen);
        io.avio_write(&value[..len])?;
    }
    fill(io, (maxlen - len) as i64)
}

/// `strtoll(str, NULL, 10)`: leading ASCII whitespace, optional sign, decimal
/// digits; saturates on overflow (errno is ignored by the caller).
fn strtoll_decimal(s: &[u8]) -> i64 {
    let mut i = 0usize;
    while i < s.len() && matches!(s[i], b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r') {
        i += 1;
    }
    let mut negative = false;
    if i < s.len() && (s[i] == b'+' || s[i] == b'-') {
        negative = s[i] == b'-';
        i += 1;
    }
    let mut value: u64 = 0;
    let mut overflow = false;
    let mut any = false;
    while i < s.len() && s[i].is_ascii_digit() {
        any = true;
        let d = u64::from(s[i] - b'0');
        match value.checked_mul(10).and_then(|v| v.checked_add(d)) {
            Some(v) => value = v,
            None => overflow = true,
        }
        i += 1;
    }
    if !any {
        return 0;
    }
    if negative {
        if overflow || value > (i64::MAX as u64) + 1 {
            i64::MIN
        } else {
            (value as i64).wrapping_neg()
        }
    } else if overflow || value > i64::MAX as u64 {
        i64::MAX
    } else {
        value as i64
    }
}

/// `strtoull(str, NULL, 16)`: whitespace, optional sign, optional `0x`,
/// hex digits; saturates to `u64::MAX` on overflow, a negative sign wraps.
fn strtoull_hex(s: &[u8]) -> u64 {
    let mut i = 0usize;
    while i < s.len() && matches!(s[i], b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r') {
        i += 1;
    }
    let mut negative = false;
    if i < s.len() && (s[i] == b'+' || s[i] == b'-') {
        negative = s[i] == b'-';
        i += 1;
    }
    if i + 1 < s.len() && s[i] == b'0' && (s[i + 1] == b'x' || s[i + 1] == b'X') {
        i += 2;
    }
    let mut value: u64 = 0;
    let mut overflow = false;
    let mut any = false;
    while i < s.len() {
        let d = match s[i] {
            b'0'..=b'9' => u64::from(s[i] - b'0'),
            b'a'..=b'f' => u64::from(s[i] - b'a') + 10,
            b'A'..=b'F' => u64::from(s[i] - b'A') + 10,
            _ => break,
        };
        any = true;
        match value.checked_mul(16).and_then(|v| v.checked_add(d)) {
            Some(v) => value = v,
            None => overflow = true,
        }
        i += 1;
    }
    if !any {
        return 0;
    }
    let value = if overflow { u64::MAX } else { value };
    if negative {
        value.wrapping_neg()
    } else {
        value
    }
}

/// `avio_wl64()`.
fn wl64(io: &mut dyn AvioWrite, v: u64) -> Result<(), i32> {
    io.avio_write(&v.to_le_bytes())?;
    Ok(())
}

/// `avio_wb64()`.
fn wb64(io: &mut dyn AvioWrite, v: u64) -> Result<(), i32> {
    io.avio_write(&v.to_be_bytes())?;
    Ok(())
}

/// `avio_wl16()`.
fn wl16(io: &mut dyn AvioWrite, v: u16) -> Result<(), i32> {
    io.avio_write(&v.to_le_bytes())?;
    Ok(())
}

/// `bwf_write_bext_chunk()`: render the complete `bext` chunk (size patched,
/// odd payload padded) and copy it to the sink.
///
/// # Errors
/// Propagates the sink's write error.
pub fn write_bext_chunk(
    io: &mut dyn AvioWrite,
    metadata: Option<&AVDictionary>,
) -> Result<(), i32> {
    let mut scratch = MemoryIo::new_writable();
    scratch.avio_write(b"bext")?;
    avio_wl32(&mut scratch, u32::MAX)?;
    let start = AvioWrite::avio_tell(&mut scratch);

    put_bext_string(&mut scratch, metadata, "description", 256)?;
    put_bext_string(&mut scratch, metadata, "originator", 32)?;
    put_bext_string(&mut scratch, metadata, "originator_reference", 32)?;
    put_bext_string(&mut scratch, metadata, "origination_date", 10)?;
    put_bext_string(&mut scratch, metadata, "origination_time", 8)?;

    let time_reference = match av_dict_get(metadata, "time_reference", None, 0) {
        Some(tag) => strtoll_decimal(c_str_bytes(tag.value.as_deref().unwrap_or(""))) as u64,
        None => 0,
    };
    wl64(&mut scratch, time_reference)?;
    wl16(&mut scratch, 1)?; // version 1

    match av_dict_get(metadata, "umid", None, 0) {
        Some(tag) if c_str_bytes(tag.value.as_deref().unwrap_or("")).len() > 2 => {
            let value = c_str_bytes(tag.value.as_deref().unwrap_or(""));
            let len = value.len() - 2;
            let mut i: i64 = 0;
            while i < (len / 16) as i64 {
                let off = 2 + (i as usize) * 16;
                wb64(&mut scratch, strtoull_hex(&value[off..off + 16]))?;
                i += 1;
            }
            let pad = 64 - i * 8;
            if pad > 0 {
                fill(&mut scratch, pad)?;
            }
        }
        _ => fill(&mut scratch, 64)?, // zero UMID
    }

    fill(&mut scratch, 190)?; // reserved

    if let Some(tag) = av_dict_get(metadata, "coding_history", None, 0) {
        // avio_put_str(): value + terminating NUL
        let value = c_str_bytes(tag.value.as_deref().unwrap_or(""));
        scratch.avio_write(value)?;
        scratch.avio_write(&[0u8])?;
    }

    end_tag(&mut scratch, start)?;
    io.avio_write(scratch.as_bytes())?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dict(pairs: &[(&str, &str)]) -> Option<AVDictionary> {
        let mut d = None;
        for (k, v) in pairs {
            av_dict_set(&mut d, Some(k), Some(v), 0);
        }
        d
    }

    fn pairs(d: &Option<AVDictionary>) -> Vec<(String, String)> {
        d.as_ref()
            .map(|d| {
                d.entries()
                    .iter()
                    .map(|e| (e.key.clone(), e.value.clone().unwrap_or_default()))
                    .collect()
            })
            .unwrap_or_default()
    }

    #[test]
    fn strtoll_decimal_matches_c() {
        assert_eq!(strtoll_decimal(b""), 0);
        assert_eq!(strtoll_decimal(b"  -42xyz"), -42);
        assert_eq!(strtoll_decimal(b"+7"), 7);
        assert_eq!(strtoll_decimal(b"not a number"), 0);
        assert_eq!(strtoll_decimal(b"9223372036854775808"), i64::MAX);
        assert_eq!(strtoll_decimal(b"-9223372036854775809"), i64::MIN);
        // -9223372036854775808 parses exactly (2^63 magnitude is not overflow)
        assert_eq!(strtoll_decimal(b"-9223372036854775808"), i64::MIN);
    }

    #[test]
    fn strtoull_hex_matches_c() {
        assert_eq!(strtoull_hex(b"0123456789ABCDEF"), 0x0123_4567_89AB_CDEF);
        assert_eq!(strtoull_hex(b"0x10"), 16);
        assert_eq!(strtoull_hex(b"zz"), 0);
        assert_eq!(strtoull_hex(b"FFFFFFFFFFFFFFFF0"), u64::MAX);
        assert_eq!(strtoull_hex(b"-1"), u64::MAX);
    }

    #[test]
    fn write_read_roundtrip_all_fields() {
        let meta = dict(&[
            ("description", "A description"),
            ("originator", "Orig"),
            ("originator_reference", "OrigRef"),
            ("origination_date", "2024-12-19"),
            ("origination_time", "01:02:03"),
            ("time_reference", "123456"),
            (
                "umid",
                "0x0123456789ABCDEF0123456789ABCDEF0123456789ABCDEF0123456789ABCDEF",
            ),
            ("coding_history", "A=PCM,F=8000,W=16,M=mono"),
        ]);
        let mut io = MemoryIo::new_writable();
        write_bext_chunk(&mut io, meta.as_ref()).unwrap();
        let bytes = io.into_bytes();
        assert_eq!(&bytes[..4], b"bext");
        let size = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
        assert_eq!(size, 602 + "A=PCM,F=8000,W=16,M=mono".len() + 1);
        assert_eq!(bytes.len(), 8 + size + (size & 1));

        // Skip the chunk header and parse the payload.
        let payload = &bytes[8..8 + size];
        let mut r = MemoryIo::from_slice(payload);
        let mut md = None;
        read_bext_tag(&mut r, &mut md, size as i64).unwrap();
        assert_eq!(
            pairs(&md),
            vec![
                ("description".to_string(), "A description".to_string()),
                ("originator".to_string(), "Orig".to_string()),
                ("originator_reference".to_string(), "OrigRef".to_string()),
                ("origination_date".to_string(), "2024-12-19".to_string()),
                ("origination_time".to_string(), "01:02:03".to_string()),
                ("time_reference".to_string(), "123456".to_string()),
                (
                    "umid".to_string(),
                    "0x0123456789ABCDEF0123456789ABCDEF0123456789ABCDEF0123456789ABCDEF"
                        .to_string()
                ),
                (
                    "coding_history".to_string(),
                    "A=PCM,F=8000,W=16,M=mono".to_string()
                ),
            ]
        );
        wav_metadata_to_generic(&mut md);
        assert_eq!(
            pairs(&md),
            vec![
                ("comment".to_string(), "A description".to_string()),
                ("encoded_by".to_string(), "Orig".to_string()),
                ("originator_reference".to_string(), "OrigRef".to_string()),
                ("date".to_string(), "2024-12-19".to_string()),
                ("creation_time".to_string(), "01:02:03".to_string()),
                ("time_reference".to_string(), "123456".to_string()),
                (
                    "umid".to_string(),
                    "0x0123456789ABCDEF0123456789ABCDEF0123456789ABCDEF0123456789ABCDEF"
                        .to_string()
                ),
                (
                    "coding_history".to_string(),
                    "A=PCM,F=8000,W=16,M=mono".to_string()
                ),
            ]
        );
    }

    #[test]
    fn write_bext_without_metadata_is_zero_filled() {
        let mut io = MemoryIo::new_writable();
        write_bext_chunk(&mut io, None).unwrap();
        let bytes = io.into_bytes();
        assert_eq!(&bytes[..4], b"bext");
        assert_eq!(u32::from_le_bytes(bytes[4..8].try_into().unwrap()), 602);
        // version 1 at offset 8 + 338 + 8 = 354
        assert_eq!(&bytes[354..356], &1u16.to_le_bytes());
        assert!(bytes[356..].iter().all(|&b| b == 0));
    }

    #[test]
    fn read_short_string_field_is_invalid_data() {
        let mut r = MemoryIo::from_slice(b"short");
        let mut md = None;
        assert_eq!(
            read_bext_tag(&mut r, &mut md, 602),
            Err(AVERROR_INVALIDDATA)
        );
    }

    #[test]
    fn read_version_zero_umid_absent() {
        // 338 text bytes + time ref + version 0 + 254 reserved.
        let mut payload = vec![0u8; 338];
        payload.extend_from_slice(&7u64.to_le_bytes());
        payload.extend_from_slice(&0u16.to_le_bytes());
        payload.extend_from_slice(&[0xAA; 254]);
        let mut r = MemoryIo::from_slice(&payload);
        let mut md = None;
        read_bext_tag(&mut r, &mut md, payload.len() as i64).unwrap();
        assert_eq!(
            pairs(&md),
            vec![("time_reference".to_string(), "7".to_string())]
        );
    }

    #[test]
    fn read_extended_umid_formats_eight_parts() {
        let mut payload = vec![0u8; 338];
        payload.extend_from_slice(&0u64.to_le_bytes());
        payload.extend_from_slice(&1u16.to_le_bytes());
        for i in 1..=8u64 {
            payload.extend_from_slice(&i.to_be_bytes());
        }
        payload.extend_from_slice(&[0u8; 190]);
        let mut r = MemoryIo::from_slice(&payload);
        let mut md = None;
        read_bext_tag(&mut r, &mut md, payload.len() as i64).unwrap();
        let umid = av_dict_get(md.as_ref(), "umid", None, 0).unwrap();
        assert_eq!(
            umid.value.as_deref(),
            Some(
                "0x0000000000000001000000000000000200000000000000030000000000000004\
                 0000000000000005000000000000000600000000000000070000000000000008"
            )
        );
    }

    #[test]
    fn read_coding_history_too_large_is_invalid_data() {
        let mut payload = vec![0u8; 602];
        payload.resize(602 + 1024 * 1024 + 1, 0);
        let mut r = MemoryIo::from_slice(&payload);
        let mut md = None;
        assert_eq!(
            read_bext_tag(&mut r, &mut md, payload.len() as i64),
            Err(AVERROR_INVALIDDATA)
        );
    }
}
