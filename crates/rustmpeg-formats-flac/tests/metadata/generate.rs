//! Regenerates the FLAC metadata oracle fixtures in this directory.
//!
//! Not built by cargo (`tests/metadata/` is not a test target); compile and
//! run it by hand with the reference ffmpeg 9.1 on PATH:
//!
//! ```text
//! rustc -O generate.rs -o generate.exe
//! ./generate.exe <scratch-dir-with-base-files> <this-directory>
//! ```
//!
//! The scratch base files are produced by ffmpeg 9.1 (see README.md):
//! `base.flac`, `tags.flac`, `chmask.flac`, `seekbase.flac`, `pic.flac`.
//! This program performs only FLAC metadata block surgery on them:
//! duplicate VorbisComment tag, CUESHEET and SEEKTABLE insertion, and a
//! base64 `METADATA_BLOCK_PICTURE` comment. ffprobe is then run on the
//! results by the caller to capture the oracle text.

use std::fs;
use std::process::Command;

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

fn vorbis_split(body: &[u8]) -> (Vec<u8>, Vec<Vec<u8>>) {
    let vl = u32::from_le_bytes(body[0..4].try_into().unwrap()) as usize;
    let vendor = body[4..4 + vl].to_vec();
    let mut p = 4 + vl;
    let n = u32::from_le_bytes(body[p..p + 4].try_into().unwrap()) as usize;
    p += 4;
    let mut entries = Vec::new();
    for _ in 0..n {
        let l = u32::from_le_bytes(body[p..p + 4].try_into().unwrap()) as usize;
        p += 4;
        entries.push(body[p..p + l].to_vec());
        p += l;
    }
    (vendor, entries)
}

fn vorbis_join(vendor: &[u8], entries: &[Vec<u8>]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&(vendor.len() as u32).to_le_bytes());
    out.extend_from_slice(vendor);
    out.extend_from_slice(&(entries.len() as u32).to_le_bytes());
    for e in entries {
        out.extend_from_slice(&(e.len() as u32).to_le_bytes());
        out.extend_from_slice(e);
    }
    out
}

/// 395-byte CUESHEET head (catalog/lead-in/flags/reserved) then tracks.
fn cuesheet(tracks: &[(u64, u8, [u8; 12])], lead_out: u64) -> Vec<u8> {
    let mut b = vec![0u8; 395];
    // media catalog number: 128 bytes (zeros)
    b[128..136].copy_from_slice(&88200u64.to_be_bytes()); // lead-in samples
    b.push((tracks.len() + 1) as u8);
    for (start, num, isrc) in tracks {
        b.extend_from_slice(&start.to_be_bytes());
        b.push(*num);
        b.extend_from_slice(isrc);
        b.push(0); // flags
        b.extend_from_slice(&[0; 13]);
        b.push(1); // one index point
        b.extend_from_slice(&0u64.to_be_bytes()); // index offset
        b.push(1); // index number
        b.extend_from_slice(&[0; 3]);
    }
    // lead-out track
    b.extend_from_slice(&lead_out.to_be_bytes());
    b.push(170);
    b.extend_from_slice(&[0; 12]);
    b.push(0);
    b.extend_from_slice(&[0; 13]);
    b.push(0);
    b
}

const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

fn base64(input: &[u8]) -> String {
    let mut out = String::new();
    for chunk in input.chunks(3) {
        let b = [
            chunk[0],
            chunk.get(1).copied().unwrap_or(0),
            chunk.get(2).copied().unwrap_or(0),
        ];
        let v = (u32::from(b[0]) << 16) | (u32::from(b[1]) << 8) | u32::from(b[2]);
        out.push(B64[(v >> 18) as usize & 63] as char);
        out.push(B64[(v >> 12) as usize & 63] as char);
        out.push(if chunk.len() > 1 { B64[(v >> 6) as usize & 63] as char } else { '=' });
        out.push(if chunk.len() > 2 { B64[v as usize & 63] as char } else { '=' });
    }
    out
}

/// `(pos, pts, duration)` of every audio packet, from ffprobe.
fn ffprobe_packets(path: &str) -> Vec<(i64, i64, i64)> {
    let out = Command::new("ffprobe")
        .args([
            "-v", "error",
            "-show_entries", "packet=pts,duration,pos",
            "-of", "default=noprint_wrappers=1",
            path,
        ])
        .output()
        .expect("run ffprobe");
    assert!(out.status.success(), "ffprobe failed: {}", String::from_utf8_lossy(&out.stderr));
    let text = String::from_utf8_lossy(&out.stdout);
    let mut v = Vec::new();
    let (mut pts, mut dur, mut pos) = (0i64, 0i64, 0i64);
    let mut have = 0u32;
    for line in text.lines() {
        if let Some(x) = line.strip_prefix("pts=") {
            pts = x.parse().unwrap();
            have |= 1;
        } else if let Some(x) = line.strip_prefix("duration=") {
            dur = x.parse().unwrap();
            have |= 2;
        } else if let Some(x) = line.strip_prefix("pos=") {
            pos = x.parse().unwrap();
            have |= 4;
        }
        if have == 7 {
            v.push((pos, pts, dur));
            have = 0;
        }
    }
    v
}

fn first_frame_offset(blocks: &[Block]) -> usize {
    4 + blocks.iter().map(|b| 4 + b.body.len()).sum::<usize>()
}

fn find(blocks: &[Block], typ: u8) -> usize {
    blocks.iter().position(|b| b.typ == typ).expect("block present")
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let src = &args[1];
    let dst = &args[2];
    let read = |n: &str| fs::read(format!("{src}/{n}")).unwrap();

    // tags.flac: append a duplicate ARTIST comment (merged as "Alice;Bob").
    {
        let (mut blocks, tail) = parse_flac(&read("tags.flac"));
        let vi = find(&blocks, 4);
        let (vendor, mut entries) = vorbis_split(&blocks[vi].body);
        entries.push(b"artist=Bob".to_vec());
        blocks[vi].body = vorbis_join(&vendor, &entries);
        fs::write(format!("{dst}/tags.flac"), write_flac(&blocks, &tail)).unwrap();
    }

    // chmask.flac: ffmpeg already wrote the 2.1 mask tag; copy unchanged.
    fs::copy(format!("{src}/chmask.flac"), format!("{dst}/chmask.flac")).unwrap();

    // cuesheet.flac: insert a CUESHEET block after STREAMINFO.
    {
        let (mut blocks, tail) = parse_flac(&read("base.flac"));
        let cs = cuesheet(
            &[
                (0, 1, *b"USRC17607839"),
                (11025, 2, *b"USRC17607840"),
            ],
            22050,
        );
        blocks.insert(1, Block { typ: 5, body: cs });
        fs::write(format!("{dst}/cuesheet.flac"), write_flac(&blocks, &tail)).unwrap();
    }

    // seektable.flac: SEEKTABLE built from the real packet positions of
    // seekbase.flac (offsets relative to the first frame), plus a
    // placeholder point.
    {
        let path = format!("{src}/seekbase.flac");
        let (mut blocks, tail) = parse_flac(&fs::read(&path).unwrap());
        let first = first_frame_offset(&blocks) as i64;
        let pkts = ffprobe_packets(&path);
        assert!(!pkts.is_empty());
        let mut body = Vec::new();
        for (pos, pts, dur) in &pkts {
            assert!(*dur > 0 && *dur <= u16::MAX as i64);
            body.extend_from_slice(&(*pts as u64).to_be_bytes());
            body.extend_from_slice(&((*pos - first) as u64).to_be_bytes());
            body.extend_from_slice(&(*dur as u16).to_be_bytes());
        }
        body.extend_from_slice(&u64::MAX.to_be_bytes());
        body.extend_from_slice(&0u64.to_be_bytes());
        body.extend_from_slice(&0u16.to_be_bytes());
        blocks.insert(1, Block { typ: 3, body });
        fs::write(format!("{dst}/seektable.flac"), write_flac(&blocks, &tail)).unwrap();
    }

    // pic_comment.flac: embed the PNG picture as a base64
    // METADATA_BLOCK_PICTURE VorbisComment instead of a PICTURE block.
    {
        let (pic_blocks, _) = parse_flac(&read("pic.flac"));
        let pic_body = &pic_blocks[find(&pic_blocks, 6)].body;
        let (mut blocks, tail) = parse_flac(&read("base.flac"));
        let vi = find(&blocks, 4);
        let (vendor, mut entries) = vorbis_split(&blocks[vi].body);
        entries.push(format!("METADATA_BLOCK_PICTURE={}", base64(pic_body)).into_bytes());
        blocks[vi].body = vorbis_join(&vendor, &entries);
        fs::write(format!("{dst}/pic_comment.flac"), write_flac(&blocks, &tail)).unwrap();
    }

    println!("fixtures written to {dst}");
}

