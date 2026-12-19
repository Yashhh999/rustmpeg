//! Regenerates the ID3v2-prefixed TTA oracle fixtures in this directory.
//! Not built by cargo (`tests/id3v2/` is not a test target); compile and run
//! it by hand:
//!
//! ```text
//! rustc -O generate.rs -o generate.exe
//! ./generate.exe <crate-tests-dir> <this-directory>
//! ```
//!
//! The TTA muxer has no ID3v2 writer, so the leading tags are crafted here
//! (the same container surgery ffmpeg's mp3 muxer does) and prepended to the
//! existing TTA fixtures.  `remux_tta_mono_id3v2.tta` is produced by system
//! ffmpeg 9.1 afterwards:
//!
//! ```text
//! ffmpeg -i tta_mono_id3v2.tta -c copy -fflags +bitexact remux_tta_mono_id3v2.tta
//! ```

use std::fs;

fn syncsafe(n: usize) -> [u8; 4] {
    [
        ((n >> 21) & 0x7F) as u8,
        ((n >> 14) & 0x7F) as u8,
        ((n >> 7) & 0x7F) as u8,
        (n & 0x7F) as u8,
    ]
}

fn id3_tag(version: u8, flags: u8, frames: &[Vec<u8>], footer: bool) -> Vec<u8> {
    let body: Vec<u8> = frames.concat();
    let mut v = b"ID3".to_vec();
    v.extend_from_slice(&[version, 0, flags]);
    v.extend_from_slice(&syncsafe(body.len()));
    v.extend_from_slice(&body);
    if footer {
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

/// ID3v2.4 frame: syncsafe size.
fn frame24(id: &[u8; 4], body: &[u8]) -> Vec<u8> {
    let mut v = id.to_vec();
    v.extend_from_slice(&syncsafe(body.len()));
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

/// UTF-16LE-with-BOM text frame (encoding byte 1).
fn text24_utf16(id: &[u8; 4], s: &str) -> Vec<u8> {
    let mut body = vec![1u8, 0xFF, 0xFE];
    for u in s.encode_utf16() {
        body.extend_from_slice(&u.to_le_bytes());
    }
    frame24(id, &body)
}

/// 1x1 PNG payload for the APIC frame (only the signature is inspected).
const PNG: &[u8] = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x06\x00\x00\x00fakepngdata";

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let tests = &args[1];
    let out = &args[2];

    let mono = fs::read(format!("{tests}/data/tta_mono.tta")).unwrap();
    let id3v1 = fs::read(format!("{tests}/id3v1/tta_mono_id3v1.tta")).unwrap();
    let ape = fs::read(format!("{tests}/apetag/tagged.tta")).unwrap();

    // v2.3 text tag: title/artist/album/year+date/track/genre.
    let text_tag = id3_tag(
        3,
        0,
        &[
            text23(b"TIT2", "Id3 Title"),
            text23(b"TPE1", "Id3 Artist"),
            text23(b"TALB", "Id3 Album"),
            text23(b"TYER", "2024"),
            text23(b"TDAT", "1503"),
            text23(b"TRCK", "7"),
            text23(b"TCON", "Rock"),
        ],
        false,
    );

    // v2.3 tag with every non-text extra: APIC (attached picture), CHAP
    // (chapter with a nested TIT2) and PRIV (escaped owner metadata).
    let mut apic = vec![0u8]; // encoding
    apic.extend_from_slice(b"image/png\0");
    apic.push(3); // picture type: front cover
    apic.extend_from_slice(b"cover desc\0");
    apic.extend_from_slice(PNG);
    let mut chap = Vec::new();
    chap.extend_from_slice(b"ch1\0");
    chap.extend_from_slice(&0u32.to_be_bytes()); // start
    chap.extend_from_slice(&500u32.to_be_bytes()); // end
    chap.extend_from_slice(&u32::MAX.to_be_bytes()); // start offset
    chap.extend_from_slice(&u32::MAX.to_be_bytes()); // end offset
    chap.extend_from_slice(&text23(b"TIT2", "Chapter One"));
    let mut priv_frame = Vec::new();
    priv_frame.extend_from_slice(b"owner1\0");
    priv_frame.extend_from_slice(b"hello\0world");
    let rich_tag = id3_tag(
        3,
        0,
        &[
            text23(b"TIT2", "Rich Title"),
            text23(b"TPE1", "Rich Artist"),
            frame23(b"APIC", &apic),
            frame23(b"CHAP", &chap),
            frame23(b"PRIV", &priv_frame),
        ],
        false,
    );

    // v2.4 tag with a footer: UTF-16 text + TXXX.
    let mut txxx = vec![0u8];
    txxx.extend_from_slice(b"KEY\0val");
    let v24_tag = id3_tag(
        4,
        0x10,
        &[text24_utf16(b"TIT2", "Utf16 Title"), frame24(b"TXXX", &txxx)],
        true,
    );

    let write = |name: &str, tag: &[u8], tail: &[u8]| {
        let mut v = tag.to_vec();
        v.extend_from_slice(tail);
        fs::write(format!("{out}/{name}"), v).unwrap();
    };
    write("tta_mono_id3v2.tta", &text_tag, &mono);
    write("tta_mono_id3v2_rich.tta", &rich_tag, &mono);
    write("tta_id3v2_then_id3v1.tta", &text_tag, &id3v1);
    write("tta_id3v2_then_ape.tta", &text_tag, &ape);
    // Two consecutive tags: the read loop consumes both.
    let mut two_tags = text_tag.clone();
    two_tags.extend_from_slice(&v24_tag);
    write("tta_mono_id3v2_x2.tta", &two_tags, &mono);
    // v2.4 footer handling: the footer must be skipped, not read as audio.
    write("tta_mono_id3v2_v24_footer.tta", &v24_tag, &mono);
    println!(
        "text {} bytes, rich {} bytes, v2.4+footer {} bytes",
        text_tag.len(),
        rich_tag.len(),
        v24_tag.len()
    );
}
