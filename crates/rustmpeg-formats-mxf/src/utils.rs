//! Small infrastructure ports used by the MXF demuxer: `AVIOContext` access
//! helpers (libavformat/aviobuf.c), string readers, UUID/hex formatting,
//! `av_timegm` and `av_get_bits_per_sample`.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_util::{AVERROR_INVALIDDATA, AVERROR_EOF};

/// `SEEK_SET`.
pub const SEEK_SET: i32 = 0;
/// `SEEK_CUR`.
pub const SEEK_CUR: i32 = 1;
/// `SEEK_END`.
pub const SEEK_END: i32 = 2;

/// `avio_r8`: one byte, 0 at EOF (aviobuf.c).
pub fn avio_r8(io: &mut dyn AvioRead) -> u8 {
    let mut b = [0u8; 1];
    match io.avio_read(&mut b) {
        Ok(1) => b[0],
        _ => 0,
    }
}

/// `avio_rb16`: big-endian 16-bit, missing bytes read as zero.
pub fn avio_rb16(io: &mut dyn AvioRead) -> u16 {
    (u16::from(avio_r8(io)) << 8) | u16::from(avio_r8(io))
}

/// `avio_rl16`.
pub fn avio_rl16(io: &mut dyn AvioRead) -> u16 {
    u16::from(avio_r8(io)) | (u16::from(avio_r8(io)) << 8)
}

/// `avio_rb24`.
pub fn avio_rb24(io: &mut dyn AvioRead) -> u32 {
    (u32::from(avio_r8(io)) << 16) | (u32::from(avio_r8(io)) << 8) | u32::from(avio_r8(io))
}

/// `avio_rb32`.
pub fn avio_rb32(io: &mut dyn AvioRead) -> u32 {
    (u32::from(avio_rb16(io)) << 16) | u32::from(avio_rb16(io))
}

/// `avio_rl32`.
pub fn avio_rl32(io: &mut dyn AvioRead) -> u32 {
    (u32::from(avio_rl16(io))) | (u32::from(avio_rl16(io)) << 16)
}

/// `avio_rb64`.
pub fn avio_rb64(io: &mut dyn AvioRead) -> u64 {
    (u64::from(avio_rb32(io)) << 32) | u64::from(avio_rb32(io))
}

/// `avio_read`: fill `buf` as far as possible; returns the number of bytes
/// read (short at EOF). Like C, an I/O error after some bytes returns the
/// partial count instead of the error.
pub fn avio_read(io: &mut dyn AvioRead, buf: &mut [u8]) -> Result<usize, i32> {
    let mut total = 0usize;
    while total < buf.len() {
        match io.avio_read(&mut buf[total..]) {
            Ok(0) => break,
            Ok(n) => total += n,
            Err(e) => return if total > 0 { Ok(total) } else { Err(e) },
        }
    }
    Ok(total)
}

/// `ffio_read_size`: read exactly `buf.len()` bytes or fail with
/// `AVERROR_INVALIDDATA`.
pub fn ffio_read_size(io: &mut dyn AvioRead, buf: &mut [u8]) -> Result<(), i32> {
    if avio_read(io, buf)? != buf.len() {
        return Err(AVERROR_INVALIDDATA);
    }
    Ok(())
}

/// `avio_skip`: `avio_seek(s, offset, SEEK_CUR)`. Negative offsets seek
/// backwards exactly like upstream (used by the S436M and triplet paths).
pub fn avio_skip(io: &mut dyn AvioRead, offset: i64) -> i64 {
    io.avio_seek(offset, SEEK_CUR).unwrap_or(-1)
}

/// `avio_seek`.
pub fn avio_seek(io: &mut dyn AvioRead, offset: i64, whence: i32) -> Result<i64, i32> {
    io.avio_seek(offset, whence)
}

/// `avio_tell`.
pub fn avio_tell(io: &mut dyn AvioRead) -> i64 {
    io.avio_tell()
}

/// `avio_feof`.
pub fn avio_feof(io: &mut dyn AvioRead) -> bool {
    io.avio_eof()
}

/// `avio_size`.
pub fn avio_size(io: &mut dyn AvioRead) -> i64 {
    io.avio_size()
}

/// `avio_get_str`: read a NUL-terminated string of at most `maxlen` bytes.
/// Returns the bytes read (NUL included when present) like upstream, and the
/// string content (without the terminator) in the vector.
pub fn avio_get_str(io: &mut dyn AvioRead, maxlen: i32) -> (Vec<u8>, usize) {
    let mut out = Vec::new();
    if maxlen <= 0 {
        return (out, 0);
    }
    let buflen = maxlen as usize;
    for i in 0..buflen {
        let b = avio_r8(io);
        if b == 0 {
            return (out, i + 1);
        }
        out.push(b);
    }
    (out, buflen)
}

/// `avio_get_str16`: UTF-16 (BE or LE) to UTF-8 (`avio_get_str16_n` in
/// aviobuf.c). Stops at a NUL code unit; surrogate pairs are combined with
/// `GET_UTF16` semantics (an invalid pair aborts the conversion).
pub fn avio_get_str16(io: &mut dyn AvioRead, maxlen: i32, be: bool) -> Vec<u8> {
    let read16 = |io: &mut dyn AvioRead| -> u16 {
        if be {
            avio_rb16(io)
        } else {
            avio_rl16(io)
        }
    };
    let push_utf8 = |out: &mut Vec<u8>, ch: u32| {
        if let Some(c) = char::from_u32(ch) {
            let mut buf = [0u8; 4];
            out.extend_from_slice(c.encode_utf8(&mut buf).as_bytes());
        }
    };
    let mut out: Vec<u8> = Vec::new();
    let mut ret: i32 = 0;
    while ret + 1 < maxlen {
        // GET_UTF16(val, (ret += 2) <= maxlen ? read(pb) : 0, break;)
        ret += 2;
        let mut val = u32::from(if ret <= maxlen { read16(io) } else { 0 });
        let hi = val.wrapping_sub(0xD800);
        if hi < 0x800 {
            ret += 2;
            let second = u32::from(if ret <= maxlen { read16(io) } else { 0 });
            val = second.wrapping_sub(0xDC00);
            if val > 0x3FF || hi > 0x3FF {
                break;
            }
            val += (hi << 10) + 0x10000;
        }
        if val == 0 {
            break;
        }
        push_utf8(&mut out, val);
    }
    out
}

/// `av_get_packet`: read up to `size` bytes into a packet payload. Returns
/// the payload (possibly short) or `AVERROR_EOF` when nothing is left.
/// Reads incrementally like `av_append_packet`, so a bogus huge KLV length
/// cannot force a huge allocation.
pub fn av_get_packet(io: &mut dyn AvioRead, size: i64) -> Result<Vec<u8>, i32> {
    if size < 0 {
        // av_grow_packet rejects a negative size with AVERROR(EINVAL).
        return Err(-22);
    }
    if size == 0 {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    let mut left = size as u64;
    let mut chunk = [0u8; 65536];
    while left > 0 {
        let want = (left.min(chunk.len() as u64)) as usize;
        let n = io.avio_read(&mut chunk[..want])?;
        if n == 0 {
            break;
        }
        out.extend_from_slice(&chunk[..n]);
        left -= n as u64;
    }
    if out.is_empty() {
        return Err(AVERROR_EOF);
    }
    Ok(out)
}

/// `av_shrink_packet`: keep only the first `size` payload bytes. Upstream
/// returns when the packet is already short enough (size 0 truncates).
pub fn av_shrink_packet(data: &mut Vec<u8>, size: i32) {
    if size < 0 {
        // C would write at a negative offset (UB); keep the packet.
        return;
    }
    if data.len() <= size as usize {
        return;
    }
    data.truncate(size as usize);
}

/// `ff_data_to_hex` (libavutil/hex.c): hex-encode `src`, uppercase when
/// `lowercase` is false.
#[must_use]
pub fn ff_data_to_hex(src: &[u8], lowercase: bool) -> String {
    const UC: &[u8; 16] = b"0123456789ABCDEF";
    const LC: &[u8; 16] = b"0123456789abcdef";
    let table = if lowercase { LC } else { UC };
    let mut out = String::with_capacity(src.len() * 2);
    for &b in src {
        out.push(table[(b >> 4) as usize] as char);
        out.push(table[(b & 0xF) as usize] as char);
    }
    out
}

/// `av_uuid_unparse` (libavutil/uuid.c).
#[must_use]
pub fn av_uuid_unparse(uuid: &[u8; 16]) -> String {
    format!(
        "{:02x}{:02x}{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
        uuid[0], uuid[1], uuid[2], uuid[3], uuid[4], uuid[5], uuid[6], uuid[7],
        uuid[8], uuid[9], uuid[10], uuid[11], uuid[12], uuid[13], uuid[14], uuid[15]
    )
}

/// `av_timegm` (libavutil/parseutils.c): `timegm`/days-from-civil without
/// relying on libc. `tm_year` is years since 1900, `tm_mon` 0-based.
#[must_use]
pub fn av_timegm(year_since_1900: i32, mon0: i32, mday: i32, hour: i32, min: i32, sec: i32) -> i64 {
    let year = i64::from(year_since_1900) + 1900;
    let month = i64::from(mon0) + 1; // 1..=12
    let day = i64::from(mday);
    // Howard Hinnant's days_from_civil (proleptic Gregorian).
    let y = if month <= 2 { year - 1 } else { year };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let mp = (month + 9) % 12;
    let doy = (153 * mp + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146_097 + doe - 719_468;
    days * 86_400 + i64::from(hour) * 3600 + i64::from(min) * 60 + i64::from(sec)
}

/// `ff_dict_set_timestamp` (libavformat/utils.c): ISO-8601
/// `%Y-%m-%dT%H:%M:%S.%06dZ` in UTC (`gmtime_r` upstream).
#[must_use]
pub fn format_timestamp(timestamp_us: i64) -> String {
    let microsecs = timestamp_us % 1_000_000;
    let seconds = timestamp_us / 1_000_000 - i64::from(microsecs < 0);
    let days = seconds.div_euclid(86_400);
    let secs_of_day = seconds.rem_euclid(86_400);
    let (year, month, day) = days_to_civil(days);
    let hh = secs_of_day / 3600;
    let mm = secs_of_day / 60 % 60;
    let ss = secs_of_day % 60;
    let us = microsecs + i64::from(microsecs < 0) * 1_000_000;
    format!("{year:04}-{month:02}-{day:02}T{hh:02}:{mm:02}:{ss:02}.{us:06}Z")
}

fn days_to_civil(z_in: i64) -> (i64, i64, i64) {
    let z = z_in + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (if m <= 2 { y + 1 } else { y }, m, d)
}

/// `av_get_exact_bits_per_sample` (libavcodec/utils.c subset sufficient for
/// MXF PCM handling).
#[must_use]
pub fn av_get_exact_bits_per_sample(codec_id: i32) -> i32 {
    match codec_id {
        AV_CODEC_ID_PCM_ALAW | AV_CODEC_ID_PCM_MULAW | AV_CODEC_ID_PCM_S8
        | AV_CODEC_ID_PCM_U8 => 8,
        AV_CODEC_ID_PCM_S16BE | AV_CODEC_ID_PCM_S16LE | AV_CODEC_ID_PCM_U16BE
        | AV_CODEC_ID_PCM_U16LE => 16,
        AV_CODEC_ID_PCM_S24BE | AV_CODEC_ID_PCM_S24LE | AV_CODEC_ID_PCM_U24BE
        | AV_CODEC_ID_PCM_U24LE | AV_CODEC_ID_PCM_S24DAUD => 24,
        AV_CODEC_ID_PCM_S32BE | AV_CODEC_ID_PCM_S32LE | AV_CODEC_ID_PCM_U32BE
        | AV_CODEC_ID_PCM_U32LE | AV_CODEC_ID_PCM_F32BE | AV_CODEC_ID_PCM_F32LE => 32,
        AV_CODEC_ID_PCM_F64BE | AV_CODEC_ID_PCM_F64LE | AV_CODEC_ID_PCM_S64BE
        | AV_CODEC_ID_PCM_S64LE => 64,
        _ => 0,
    }
}

/// `av_get_bits_per_sample`.
#[must_use]
pub fn av_get_bits_per_sample(codec_id: i32) -> i32 {
    // MXF uses this for PCM and MPEG audio; the exact table above covers the
    // PCM cases and the MXF-specific default (0) matches upstream for the
    // rest.
    av_get_exact_bits_per_sample(codec_id)
}

/// `av_get_media_type_string`.
#[must_use]
pub fn av_get_media_type_string(media_type: i32) -> &'static str {
    match media_type {
        AVMEDIA_TYPE_VIDEO => "video",
        AVMEDIA_TYPE_AUDIO => "audio",
        AVMEDIA_TYPE_SUBTITLE => "subtitle",
        AVMEDIA_TYPE_DATA => "data",
        AVMEDIA_TYPE_ATTACHMENT => "attachment",
        _ => "",
    }
}

/// `is_pcm`: "normal" PCM codecs are a contiguous id range.
#[must_use]
pub fn is_pcm(codec_id: i32) -> bool {
    codec_id >= AV_CODEC_ID_PCM_S16LE && codec_id < AV_CODEC_ID_PCM_S24DAUD
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_format_core::avio::MemoryIo;

    #[test]
    fn avio_get_str16_combines_surrogate_pairs() {
        // U+1F600 = D83D DE00 (BE), then the terminator.
        let mut io = MemoryIo::from_slice(&[0xD8, 0x3D, 0xDE, 0x00, 0x00, 0x00]);
        assert_eq!(avio_get_str16(&mut io, 6, true), vec![0xF0, 0x9F, 0x98, 0x80]);
        // GET_UTF16 rejects an invalid pair and aborts the conversion.
        let mut io = MemoryIo::from_slice(&[0xD8, 0x3D, 0x00, 0x41]);
        assert!(avio_get_str16(&mut io, 4, true).is_empty());
    }

    #[test]
    fn format_timestamp_matches_ff_dict_set_timestamp() {
        assert_eq!(format_timestamp(0), "1970-01-01T00:00:00.000000Z");
        assert_eq!(
            format_timestamp(1_234_567_890),
            "1970-01-01T00:20:34.567890Z"
        );
        // Truncating division plus the microsecond carry for pre-1970.
        assert_eq!(format_timestamp(-1), "1969-12-31T23:59:59.999999Z");
    }
}
