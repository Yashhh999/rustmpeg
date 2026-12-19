//! Regenerates the FLAC ID3v2 / raw-frame probe oracle fixtures in this
//! directory. Not built by cargo (`tests/id3/` is not a test target); compile
//! and run it by hand with the reference ffmpeg 9.1 on PATH:
//!
//! ```text
//! rustc -O generate.rs -o generate.exe
//! ./generate.exe <scratch-dir-with-base.flac> <this-directory>
//! ```
//!
//! `base.flac` is a normal ffmpeg 9.1 FLAC (`-c:a flac`, 44100 Hz mono). This
//! program performs only container surgery:
//!
//! * `raw_frames.flac`: the audio frames alone, without the `fLaC` marker or
//!   metadata blocks (`flac_read_header`'s "no marker" path).
//! * `id3_tags.flac`: an ID3v2.3 tag (text frames, TXXX, COMM, v2.3 date
//!   fields) prepended to `base.flac` (`FF_INFMT_FLAG_ID3V2_AUTO` stripping;
//!   the FLAC still has its VorbisComment, so upstream discards the ID3 tags).
//! * `id3_nometa.flac`: an ID3v2.4 tag with a footer (UTF-16 text) prepended
//!   to a STREAMINFO-only FLAC (no VorbisComment: upstream would keep the
//!   ID3 tags as format metadata).
//! * `probe_low.flac`: `base.flac` with the STREAMINFO min/max block sizes
//!   zeroed, so `flac_probe()` returns AVPROBE_SCORE_EXTENSION instead of MAX.
//!
//! ffprobe captures are produced by the caller (see README.md).

use std::fs;

#[derive(Clone)]
struct Block {
    typ: u8,
    body: Vec<u8>,
}

fn parse_flac(b: &[u8]) -> (Vec<Block>, Vec<u8>) {
    assert_eq!(&b[..4], b"fLaC");
    let mut p = 4usize;
    let mut out = Vec::new();
    loop {
        let h = b[p];
        let size = ((b[p + 1] as usize) << 16) | ((b[p + 2] as usize) << 8) | b[p + 3] as usize;
        out.push(Block {
            typ: h & 0x7f,
            body: b[p + 4..p + 4 + size].to_vec(),
        });
        p += 4 + size;
        if h & 0x80 != 0 {
            break;
        }
    }
    (out, b[p..].to_vec())
}

fn write_flac(blocks: &[Block], tail: &[u8]) -> Vec<u8> {
    let mut out = b"fLaC".to_vec();
    for (i, bl) in blocks.iter().enumerate() {
        let last = if i + 1 == blocks.len() { 0x80 } else { 0 };
        let n = bl.body.len();
        assert!(n < 1 << 24);
        out.push(last | bl.typ);
        out.extend_from_slice(&[(n >> 16) as u8, (n >> 8) as u8, n as u8]);
        out.extend_from_slice(&bl.body);
    }
    out.extend_from_slice(tail);
    out
}

fn syncsafe(n: usize) -> [u8; 4] {
    [
        ((n >> 21) & 0x7F) as u8,
        ((n >> 14) & 0x7F) as u8,
        ((n >> 7) & 0x7F) as u8,
        (n & 0x7F) as u8,
    ]
}

fn id3_tag(version: u8, flags: u8, frames: &[Vec<u8>]) -> Vec<u8> {
    let body: Vec<u8> = frames.concat();
    let mut v = b"ID3".to_vec();
    v.extend_from_slice(&[version, 0, flags]);
    v.extend_from_slice(&syncsafe(body.len()));
    v.extend_from_slice(&body);
    if version == 4 && flags & 0x10 != 0 {
        // Footer, always 10 bytes.
        v.extend_from_slice(b"3DI");
        v.extend_from_slice(&[version, 0, flags]);
        v.extend_from_slice(&syncsafe(body.len()));
    }
    v
}

/// ID3v2.3 frame: plain u32 size.
fn frame23(id: &[u8; 4], body: &[u8]) -> Vec<u8> {
    let mut v = id.to_vec();
    v.extend_from_slice(&(body.len() as u32).to_be_bytes());
    v.extend_from_slice(&[0, 0]);
    v.extend_from_slice(body);
    v
}

/// ISO-8859-1 text frame (encoding byte 0).
fn text23(id: &[u8; 4], s: &str) -> Vec<u8> {
    let mut body = vec![0u8];
    body.extend_from_slice(s.as_bytes());
    frame23(id, &body)
}

/// ID3v2.4 frame: syncsafe size.
fn frame24(id: &[u8; 4], body: &[u8]) -> Vec<u8> {
    let mut v = id.to_vec();
    v.extend_from_slice(&syncsafe(body.len()));
    v.extend_from_slice(&[0, 0]);
    v.extend_from_slice(body);
    v
}

/// UTF-16 with BOM text frame (encoding byte 1).
fn text24_utf16(id: &[u8; 4], s: &str) -> Vec<u8> {
    let mut body = vec![1u8, 0xFF, 0xFE];
    for u in s.encode_utf16() {
        body.extend_from_slice(&u.to_le_bytes());
    }
    frame24(id, &body)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let src = &args[1];
    let dst = &args[2];
    let base = fs::read(format!("{src}/base.flac")).unwrap();
    let (blocks, tail) = parse_flac(&base);

    // raw_frames.flac: no marker, no metadata.
    fs::write(format!("{dst}/raw_frames.flac"), &tail).unwrap();

    // id3_tags.flac: v2.3 tag in front of the complete FLAC.
    let mut comm = vec![0u8, b'e', b'n', b'g'];
    comm.extend_from_slice(b"desc\0the comment");
    let tag = id3_tag(
        3,
        0,
        &[
            text23(b"TIT2", "Id3 Title"),
            text23(b"TPE1", "Id3 Artist"),
            text23(b"TALB", "Id3 Album"),
            text23(b"TRCK", "7"),
            text23(b"TYER", "2024"),
            text23(b"TDAT", "1503"),
            text23(b"TIME", "1122"),
            frame23(b"TXXX", b"\0MYKEY\0myval"),
            frame23(b"COMM", &comm),
        ],
    );
    let mut out = tag;
    out.extend_from_slice(&base);
    fs::write(format!("{dst}/id3_tags.flac"), out).unwrap();

    // id3_nometa.flac: v2.4 tag with footer in front of a STREAMINFO-only FLAC.
    let si_only: Vec<Block> = blocks.iter().filter(|b| b.typ == 0).cloned().collect();
    let tag = id3_tag(
        4,
        0x10,
        &[
            text24_utf16(b"TIT2", "Utf16 Title"),
            frame24(b"TXXX", b"\x00KEY\x00val"),
        ],
    );
    let mut out = tag;
    out.extend_from_slice(&write_flac(&si_only, &tail));
    fs::write(format!("{dst}/id3_nometa.flac"), out).unwrap();

    // probe_low.flac: min block size zeroed -> score 50 (the decoder still
    // accepts the stream; a zero max block size would be rejected).
    let mut low = blocks.clone();
    let i = low.iter().position(|b| b.typ == 0).unwrap();
    low[i].body[0..2].fill(0);
    fs::write(format!("{dst}/probe_low.flac"), write_flac(&low, &tail)).unwrap();

    println!("fixtures written to {dst}");
}
