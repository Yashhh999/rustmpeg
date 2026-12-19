//! RIFF INFO metadata chunks (`LIST`/`INFO`).
//!
//! Literal ports of:
//! - `ff_read_riff_info()` (`libavformat/riffdec.c`)
//! - `ff_riff_write_info()` / `ff_riff_write_info_tag()` / `riff_has_valid_tags()`
//!   / `riff_tags[]` (`libavformat/riffenc.c`)
//! - `ff_riff_info_conv[]` (`libavformat/riff.c`)
//! - the `wav_metadata_conv`-less half of `wav_read_header`'s metadata handling
//!   and `ff_riff_write_info(s)` in `wav_write_header` (`wavdec.c`/`wavenc.c`)
//!
//! `ff_start_tag`/`ff_end_tag` are modelled on a seekable [`MemoryIo`] scratch
//! buffer: the WAV muxer's `AvioWrite` sink has no seek, so the `LIST` chunk is
//! assembled completely (size patched, odd payload padded) and then copied out
//! byte-for-byte. This is exactly what upstream's seek-back patching produces.

use rustmpeg_format_core::avio::{AvioRead, AvioWrite, MemoryIo};
use rustmpeg_format_core::metadata::{ff_metadata_conv, AVMetadataConv};
use rustmpeg_util::intreadwrite::av_wl32;
use rustmpeg_util::opt::{av_dict_get, av_dict_set, AVDictionary, AV_DICT_MATCH_CASE};
use rustmpeg_util::{averror, AVERROR_EOF, AVERROR_INVALIDDATA};

/// `AVERROR(ENOMEM)` (MSVC and POSIX `ENOMEM` is 12).
const AVERROR_ENOMEM: i32 = averror(12);

/// `ff_riff_info_conv[]` (`libavformat/riff.c`): native RIFF tag <-> generic
/// metadata name.
pub const RIFF_INFO_CONV: &[AVMetadataConv] = &[
    AVMetadataConv { native: "IART", generic: "artist" },
    AVMetadataConv { native: "ICMT", generic: "comment" },
    AVMetadataConv { native: "ICOP", generic: "copyright" },
    AVMetadataConv { native: "ICRD", generic: "date" },
    AVMetadataConv { native: "IGNR", generic: "genre" },
    AVMetadataConv { native: "ILNG", generic: "language" },
    AVMetadataConv { native: "INAM", generic: "title" },
    AVMetadataConv { native: "IPRD", generic: "album" },
    AVMetadataConv { native: "IPRT", generic: "track" },
    AVMetadataConv { native: "ITRK", generic: "track" },
    AVMetadataConv { native: "ISFT", generic: "encoder" },
    AVMetadataConv { native: "ISMP", generic: "timecode" },
    AVMetadataConv { native: "ITCH", generic: "encoded_by" },
];

/// `riff_tags[]` (`libavformat/riffenc.c`): every native tag the muxer writes,
/// in write order (`IARL` first, `ITCH` last).
pub const RIFF_TAGS: &[&str] = &[
    "IARL", "IART", "IAS1", "IAS2", "IAS3", "IAS4", "IAS5", "IAS6", "IAS7", "IAS8", "IAS9",
    "ICMS", "ICMT", "ICOP", "ICRD", "ICRP", "IDIM", "IDPI", "IENG", "IGNR", "IKEY", "ILGT",
    "ILNG", "IMED", "INAM", "IPLT", "IPRD", "IPRT", "ITRK", "ISBJ", "ISFT", "ISHP", "ISMP",
    "ISRC", "ISRF", "ITCH",
];

/// `avio_rl32()` with the C `AVIOContext.eof_reached` latch: a short read sets
/// `eof` (reading exactly the last four bytes does not).
fn avio_rl32_eof(io: &mut dyn AvioRead, eof: &mut bool) -> u32 {
    let mut b = [0u8; 4];
    match io.avio_read(&mut b) {
        Ok(4) => u32::from_le_bytes(b),
        Ok(n) => {
            *eof = true;
            let mut v = [0u8; 4];
            v[..n].copy_from_slice(&b[..n]);
            u32::from_le_bytes(v)
        }
        Err(_) => {
            *eof = true;
            0
        }
    }
}

/// `avio_wl32()`.
fn avio_wl32(io: &mut dyn AvioWrite, v: u32) -> Result<(), i32> {
    let mut b = [0u8; 4];
    av_wl32(&mut b, v);
    io.avio_write(&b).map(|_| ())
}

/// C string view of `bytes`: everything up to the first NUL (lossy UTF-8,
/// like every other string that enters the local `AVDictionary`).
fn c_string(bytes: &[u8]) -> String {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).into_owned()
}

/// `ff_metadata_conv(&s->metadata, ff_riff_info_conv, NULL)`:
/// generic names -> native RIFF tags (mux direction).
pub fn metadata_to_native(metadata: &mut Option<AVDictionary>) {
    ff_metadata_conv(metadata, Some(RIFF_INFO_CONV), None);
}

/// `ff_metadata_conv(&s->metadata, NULL, ff_riff_info_conv)`:
/// native RIFF tags -> generic names (demux direction).
pub fn metadata_to_generic(metadata: &mut Option<AVDictionary>) {
    ff_metadata_conv(metadata, None, Some(RIFF_INFO_CONV));
}

/// `riff_has_valid_tags()`: does the dictionary carry at least one tag the
/// muxer can write (case-sensitive match)?
#[must_use]
pub fn riff_has_valid_tags(metadata: Option<&AVDictionary>) -> bool {
    RIFF_TAGS
        .iter()
        .any(|tag| av_dict_get(metadata, tag, None, AV_DICT_MATCH_CASE).is_some())
}

/// `ff_riff_write_info_tag()`: `tag` + size (`strlen + 1`) + NUL-terminated
/// string + pad byte when the size is odd. Empty strings are not written.
///
/// # Errors
/// Propagates the sink's write error.
pub fn riff_write_info_tag(io: &mut dyn AvioWrite, tag: &str, s: &str) -> Result<(), i32> {
    let len = s.len();
    if len > 0 && len < u32::MAX as usize {
        let len = len + 1; // include the NUL
        let tagb: [u8; 4] = {
            let mut t = [0u8; 4];
            for (i, b) in tag.bytes().take(4).enumerate() {
                t[i] = b;
            }
            t
        };
        io.avio_write(&tagb)?;
        avio_wl32(io, len as u32)?;
        io.avio_write(s.as_bytes())?;
        io.avio_write(&[0u8])?;
        if len & 1 != 0 {
            io.avio_write(&[0u8])?;
        }
    }
    Ok(())
}

/// `ff_end_tag()` on the scratch buffer: pad to even, patch the chunk size at
/// `start - 4` with `pos - start` (`pos` taken *before* the pad byte), seek to
/// `FFALIGN(pos, 2)`.
fn end_tag(io: &mut MemoryIo, start: i64) -> Result<(), i32> {
    debug_assert_eq!(start & 1, 0);
    let pos = AvioWrite::avio_tell(io);
    if pos & 1 != 0 {
        io.avio_write(&[0u8])?;
    }
    io.avio_seek(start - 4, 0)?;
    avio_wl32(io, (pos - start) as u32)?;
    io.avio_seek((pos + 1) & !1, 0)?;
    Ok(())
}

/// `ff_riff_write_info()`: convert generic metadata names to RIFF tags, then
/// write `LIST`/`INFO` with every known tag when at least one is present.
/// The metadata dictionary is mutated exactly like upstream (`s->metadata`).
///
/// # Errors
/// Propagates the sink's write error.
pub fn riff_write_info(
    io: &mut dyn AvioWrite,
    metadata: &mut Option<AVDictionary>,
) -> Result<(), i32> {
    metadata_to_native(metadata);

    // Writing an empty LIST is not nice and may cause problems.
    if !riff_has_valid_tags(metadata.as_ref()) {
        return Ok(());
    }

    let mut scratch = MemoryIo::new_writable();
    // ff_start_tag(&scratch, "LIST")
    scratch.avio_write(b"LIST")?;
    avio_wl32(&mut scratch, u32::MAX)?;
    let list_pos = AvioWrite::avio_tell(&mut scratch);
    scratch.avio_write(b"INFO")?;
    for tag in RIFF_TAGS {
        if let Some(t) = av_dict_get(metadata.as_ref(), tag, None, AV_DICT_MATCH_CASE) {
            riff_write_info_tag(&mut scratch, &t.key, t.value.as_deref().unwrap_or(""))?;
        }
    }
    end_tag(&mut scratch, list_pos)?;
    io.avio_write(scratch.as_bytes())?;
    Ok(())
}

/// `ff_read_riff_info()`: parse `size` bytes of `LIST`/`INFO` payload into the
/// metadata dictionary. Keys keep their native fourcc; conversion to generic
/// names is [`metadata_to_generic`] afterwards.
///
/// # Errors
/// `AVERROR_INVALIDDATA` for a malformed subchunk header, `AVERROR_EOF` for
/// a truncated payload, `AVERROR(ENOMEM)` when the value allocation fails.
pub fn read_riff_info(
    io: &mut dyn AvioRead,
    metadata: &mut Option<AVDictionary>,
    size: i64,
) -> Result<(), i32> {
    let start = io.avio_tell();
    let end = start + size;
    let mut eof = false;

    loop {
        let cur = io.avio_tell();
        if cur < 0 || cur > end.wrapping_sub(8) {
            // cur <= end - 8 is the loop condition (`tag + size`).
            break;
        }

        let mut chunk_code = avio_rl32_eof(io, &mut eof);
        let mut chunk_size = i64::from(avio_rl32_eof(io, &mut eof));
        if eof {
            if chunk_code != 0 || chunk_size != 0 {
                // upstream: av_log(AV_LOG_WARNING, "INFO subchunk truncated")
                return Err(AVERROR_INVALIDDATA);
            }
            return Err(AVERROR_EOF);
        }
        if chunk_size > end || end - chunk_size < cur || chunk_size == i64::from(u32::MAX) {
            // Upstream recovery hack: step back one byte and re-read. The
            // avio_seek return value is ignored in C.
            let _ = io.avio_seek(-9, 1);
            chunk_code = avio_rl32_eof(io, &mut eof);
            chunk_size = i64::from(avio_rl32_eof(io, &mut eof));
            if chunk_size > end || end - chunk_size < cur || chunk_size == i64::from(u32::MAX) {
                // upstream: av_log(AV_LOG_WARNING, "too big INFO subchunk")
                return Err(AVERROR_INVALIDDATA);
            }
        }

        chunk_size += chunk_size & 1;

        if chunk_code == 0 {
            if chunk_size != 0 {
                let _ = io.avio_seek(chunk_size, 1);
            } else if eof {
                // upstream: av_log(AV_LOG_WARNING, "truncated file")
                return Err(AVERROR_EOF);
            }
            continue;
        }

        // av_mallocz(chunk_size + 1): fallible like the C allocation.
        let mut value: Vec<u8> = Vec::new();
        if value.try_reserve_exact(chunk_size as usize + 1).is_err() {
            return Err(AVERROR_ENOMEM);
        }
        value.resize(chunk_size as usize + 1, 0);

        let n = io
            .avio_read(&mut value[..chunk_size as usize])
            .unwrap_or(0);
        if n as i64 != chunk_size {
            // upstream: av_log(AV_LOG_WARNING, "premature end of file while reading INFO tag")
        }

        // C: AV_WL32(key, chunk_code); key[4] = 0;
        let key = c_string(&chunk_code.to_le_bytes());
        let val = c_string(&value[..n]);
        av_dict_set(metadata, Some(&key), Some(&val), 0);
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_util::opt::av_dict_count;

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
    fn conv_is_bidirectional() {
        let mut d = dict(&[("title", "T"), ("artist", "A"), ("track", "3")]);
        metadata_to_native(&mut d);
        assert_eq!(
            pairs(&d),
            vec![
                ("INAM".to_string(), "T".to_string()),
                ("IART".to_string(), "A".to_string()),
                // first table match for "track" is IPRT
                ("IPRT".to_string(), "3".to_string()),
            ]
        );
        metadata_to_generic(&mut d);
        assert_eq!(
            pairs(&d),
            vec![
                ("title".to_string(), "T".to_string()),
                ("artist".to_string(), "A".to_string()),
                ("track".to_string(), "3".to_string()),
            ]
        );
    }

    #[test]
    fn write_info_empty_or_unknown_metadata_writes_nothing() {
        let mut io = MemoryIo::new_writable();
        let mut d = None;
        riff_write_info(&mut io, &mut d).unwrap();
        assert!(io.as_bytes().is_empty());

        let mut d = dict(&[("unknown_key", "x")]);
        riff_write_info(&mut io, &mut d).unwrap();
        assert!(io.as_bytes().is_empty());
    }

    #[test]
    fn write_info_tag_order_sizes_and_padding() {
        // Insertion order is deliberately not the table order.
        let mut d = dict(&[
            ("title", "Hello"),
            ("artist", "World"),
            ("comment", "odd"),
            ("genre", ""),
        ]);
        let mut io = MemoryIo::new_writable();
        riff_write_info(&mut io, &mut d).unwrap();
        let b = io.as_bytes();

        let mut expected: Vec<u8> = Vec::new();
        expected.extend_from_slice(b"LIST");
        let mut payload: Vec<u8> = Vec::new();
        payload.extend_from_slice(b"INFO");
        // IART before INAM (table order); empty IGNR value is skipped but the
        // key still counts as valid for the LIST presence check.
        payload.extend_from_slice(b"IART");
        payload.extend_from_slice(&6u32.to_le_bytes());
        payload.extend_from_slice(b"World\0");
        payload.extend_from_slice(b"ICMT");
        payload.extend_from_slice(&4u32.to_le_bytes());
        payload.extend_from_slice(b"odd\0");
        payload.extend_from_slice(b"INAM");
        payload.extend_from_slice(&6u32.to_le_bytes());
        payload.extend_from_slice(b"Hello\0");
        expected.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        expected.extend_from_slice(&payload);
        assert_eq!(b, &expected[..]);
        // Metadata was converted in place.
        assert_eq!(
            pairs(&d),
            vec![
                ("INAM".to_string(), "Hello".to_string()),
                ("IART".to_string(), "World".to_string()),
                ("ICMT".to_string(), "odd".to_string()),
                ("IGNR".to_string(), String::new()),
            ]
        );
    }

    #[test]
    fn write_info_odd_payload_gets_pad_byte() {
        let mut d = dict(&[("title", "ab")]); // tag entry: 4+4+3 = 11 -> pad -> 12; INFO 4 -> 16 even
        let mut io = MemoryIo::new_writable();
        riff_write_info(&mut io, &mut d).unwrap();
        assert_eq!(io.as_bytes().len(), 8 + 16);

        // A single 1-byte value: INAM entry = 4+4+2 = 10, INFO 4 => LIST size 14.
        let mut d = dict(&[("title", "a")]);
        let mut io = MemoryIo::new_writable();
        riff_write_info(&mut io, &mut d).unwrap();
        let b = io.as_bytes();
        assert_eq!(&b[..4], b"LIST");
        assert_eq!(u32::from_le_bytes([b[4], b[5], b[6], b[7]]), 14);
        assert_eq!(&b[8..12], b"INFO");
        assert_eq!(&b[12..16], b"INAM");
        assert_eq!(u32::from_le_bytes([b[16], b[17], b[18], b[19]]), 2);
        assert_eq!(&b[20..22], b"a\0");
    }

    #[test]
    fn read_info_roundtrip() {
        let mut d = dict(&[("title", "Hello"), ("artist", "World"), ("comment", "odd")]);
        let mut w = MemoryIo::new_writable();
        riff_write_info(&mut w, &mut d).unwrap();
        let bytes = w.into_bytes();

        // Skip LIST + size + INFO, then read the payload.
        let mut r = MemoryIo::from_slice(&bytes);
        r.avio_seek(12, 0).unwrap();
        let mut md = None;
        read_riff_info(&mut r, &mut md, (bytes.len() - 12) as i64).unwrap();
        assert_eq!(
            pairs(&md),
            vec![
                ("IART".to_string(), "World".to_string()),
                ("ICMT".to_string(), "odd".to_string()),
                ("INAM".to_string(), "Hello".to_string()),
            ]
        );
        metadata_to_generic(&mut md);
        assert_eq!(
            pairs(&md),
            vec![
                ("artist".to_string(), "World".to_string()),
                ("comment".to_string(), "odd".to_string()),
                ("title".to_string(), "Hello".to_string()),
            ]
        );
    }

    #[test]
    fn read_info_truncated_subchunk() {
        // INFO header claims a 100-byte subchunk inside an 8-byte payload.
        // The backstep seek fails (position 8 - 9 < 0) and the re-read hits
        // EOF, so upstream ends in the "truncated file" AVERROR_EOF path.
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"INAM");
        bytes.extend_from_slice(&100u32.to_le_bytes());
        let mut r = MemoryIo::from_slice(&bytes);
        let mut md = None;
        assert_eq!(
            read_riff_info(&mut r, &mut md, bytes.len() as i64),
            Err(AVERROR_EOF)
        );
    }

    #[test]
    fn read_info_too_big_after_backstep() {
        // JUNK lands cur at 16; the next subchunk size is bogus and the
        // one-byte-shifted re-read also gives UINT_MAX -> INVALIDDATA.
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"JUNK");
        bytes.extend_from_slice(&8u32.to_le_bytes());
        bytes.extend_from_slice(&[0u8; 7]); // 8..15
        bytes.push(b'T'); // 15
        bytes.extend_from_slice(b"AGX"); // 16..19
        bytes.push(0xFF); // 19
        bytes.extend_from_slice(&[0xFF, 0xFF, 0xFF]); // 20..23 (orig size 0x00FFFFFF)
        bytes.extend_from_slice(&[0u8; 6]); // 24..30
        let mut r = MemoryIo::from_slice(&bytes);
        let mut md = None;
        assert_eq!(
            read_riff_info(&mut r, &mut md, bytes.len() as i64),
            Err(AVERROR_INVALIDDATA)
        );
    }

    #[test]
    fn read_info_bogus_size_backstep_seek_failure_is_ignored() {
        // Position 8: the -9 SEEK_CUR backstep targets -1 and fails; C ignores
        // the return value and the re-read hits EOF (0/0) -> AVERROR_EOF.
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"INAM");
        bytes.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes()); // == UINT_MAX -> invalid
        let mut r = MemoryIo::from_slice(&bytes);
        let mut md = None;
        assert_eq!(
            read_riff_info(&mut r, &mut md, bytes.len() as i64),
            Err(AVERROR_EOF)
        );
    }

    #[test]
    fn read_info_backstep_recovery_reads_shifted_tag() {
        // A valid 8-byte JUNK subchunk first, then a subchunk whose size is
        // invalid; the -9 backstep re-reads starting one byte earlier and the
        // shifted tag "TAGX" with size 2 is accepted.
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"JUNK");
        bytes.extend_from_slice(&8u32.to_le_bytes()); // cur = 16 after skip
        bytes.extend_from_slice(&[0u8; 7]); // 8..15
        bytes.push(b'T'); // 15: first byte of the shifted tag
        bytes.extend_from_slice(b"AGX"); // 16..19
        bytes.push(2); // 19: shifted size = [2, 0, 0, 0] = 2
        bytes.extend_from_slice(&[0, 0, 0]); // 20..23
        bytes.push(0xFF); // 23: original size [0,0,0,0xFF] = 0xFF000000 (invalid)
        bytes.extend_from_slice(&[b'Z', 0]); // 24..26: the 2-byte value [0xFF, 'Z']
        bytes.extend_from_slice(&[0u8; 4]); // 26..30
        let mut r = MemoryIo::from_slice(&bytes);
        let mut md = None;
        read_riff_info(&mut r, &mut md, bytes.len() as i64).unwrap();
        let e = av_dict_get(md.as_ref(), "TAGX", None, 0).expect("shifted tag");
        assert_eq!(e.value.as_deref(), Some("\u{FFFD}Z"));
    }

    #[test]
    fn read_info_empty_payload_returns_ok() {
        let mut r = MemoryIo::from_slice(b"");
        let mut md = None;
        assert_eq!(read_riff_info(&mut r, &mut md, 0), Ok(()));
        assert_eq!(av_dict_count(md.as_ref()), 0);
    }
}
