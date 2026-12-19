//! Oracle test for AES-encrypted MXF triplets (`mxf_decrypt_triplet`).
//!
//! Fixtures (both embedded, same byte length so every partition/index offset
//! stays valid):
//! - `crypto/aes_base.mxf`: 2-frame MPEG-2 `OP1a` file written by ffmpeg 9.1.
//! - `crypto/aes_encrypted.mxf`: the same file with both essence element KLVs
//!   replaced by encrypted-triplet KLVs (SMPTE 429-6). The triplet payload is
//!   AES-128-CBC, key `rustmpeg-mxf-key`, and the plaintext is a prefix of the
//!   original essence.
//!
//! The expected hashes are the literal ffprobe 9.1 output with
//! `-fflags +noparse+nofillin -show_packets -show_data_hash md5`, once with
//! `-cryptokey 727573746d7065672d6d78662d6b6579` (the `AVFormatContext` key
//! option) and once without. The demuxer exposes the key through
//! `MxfDemuxer::set_decryption_key` because the local `AVFormatContext` has no
//! `key` field.

use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_formats_mxf::MxfDemuxer;
use rustmpeg_util::{AVERROR_EOF, AVPacket, av_md5_digest};

const BASE: &[u8] = include_bytes!("crypto/aes_base.mxf");
const ENCRYPTED: &[u8] = include_bytes!("crypto/aes_encrypted.mxf");
const KEY: [u8; 16] = *b"rustmpeg-mxf-key";

/// ffprobe 9.1 packet hashes, in order.
const KEYED_MD5: [[u8; 16]; 2] = [
    [
        0x94, 0xff, 0x9b, 0xc8, 0x0e, 0x8c, 0xf9, 0x94, 0x37, 0x1e, 0xfd, 0xe1, 0xdf, 0xba, 0x9c,
        0x4f,
    ],
    [
        0xdd, 0x6a, 0xbb, 0x4b, 0x3d, 0x34, 0x7b, 0x57, 0xed, 0x19, 0xe1, 0xcb, 0xc0, 0xad, 0x83,
        0x5d,
    ],
];
const UNKEYED_MD5: [[u8; 16]; 2] = [
    [
        0x58, 0xed, 0x21, 0x5e, 0x8b, 0x31, 0xc5, 0x13, 0x70, 0xa1, 0x9c, 0x8e, 0xbc, 0x5f, 0xde,
        0x66,
    ],
    [
        0x7a, 0x6c, 0xd7, 0x26, 0x10, 0x5b, 0x7c, 0xd5, 0xca, 0xb3, 0xf6, 0xf7, 0x8d, 0xc5, 0xc0,
        0xcd,
    ],
];

fn demux_all(data: &[u8], key: Option<[u8; 16]>) -> Vec<AVPacket> {
    let mut d = MxfDemuxer::new();
    if let Some(key) = key {
        d.set_decryption_key(key);
    }
    let mut ctx = AVFormatContext::new("in.mxf");
    let mut io = MemoryIo::from_slice(data);
    d.read_header(&mut ctx, &mut io).expect("read_header");
    let mut pkts = Vec::new();
    loop {
        match d.read_packet(&mut ctx, &mut io) {
            Ok(p) => pkts.push(p),
            Err(e) => {
                assert_eq!(e, AVERROR_EOF, "unexpected demux error");
                break;
            }
        }
    }
    pkts
}

fn md5s(pkts: &[AVPacket]) -> Vec<[u8; 16]> {
    pkts.iter().map(|p| av_md5_digest(p.data())).collect()
}

#[test]
fn keyed_demux_matches_ffprobe() {
    let pkts = demux_all(ENCRYPTED, Some(KEY));
    assert_eq!(pkts.len(), 2);
    assert_eq!(pkts[0].size(), 14640);
    assert_eq!(pkts[1].size(), 7376);
    assert_eq!(md5s(&pkts), KEYED_MD5);
}

#[test]
fn unkeyed_demux_matches_ffprobe() {
    let pkts = demux_all(ENCRYPTED, None);
    assert_eq!(pkts.len(), 2);
    assert_eq!(md5s(&pkts), UNKEYED_MD5);
}

/// Decryption recovers exactly the prefix of the original essence packet.
#[test]
fn keyed_output_is_plaintext_prefix() {
    let base = demux_all(BASE, None);
    let dec = demux_all(ENCRYPTED, Some(KEY));
    assert_eq!(base.len(), dec.len());
    for (plain, got) in base.iter().zip(&dec) {
        assert!(got.size() <= plain.size());
        assert_eq!(
            got.data(),
            &plain.data()[..got.size()],
            "packet {} is not the plaintext prefix",
            got.stream_index
        );
    }
}

#[test]
fn wrong_key_and_cleared_key() {
    let plain = md5s(&demux_all(ENCRYPTED, Some(KEY)));
    let mut wrong = KEY;
    wrong[0] ^= 0xff;
    let bad = md5s(&demux_all(ENCRYPTED, Some(wrong)));
    assert_ne!(bad, plain);
    assert_ne!(bad, UNKEYED_MD5.to_vec());

    let mut d = MxfDemuxer::new();
    d.set_decryption_key(KEY);
    d.clear_decryption_key();
    let mut ctx = AVFormatContext::new("in.mxf");
    let mut io = MemoryIo::from_slice(ENCRYPTED);
    d.read_header(&mut ctx, &mut io).expect("read_header");
    let p = d.read_packet(&mut ctx, &mut io).expect("packet");
    assert_eq!(av_md5_digest(p.data()), UNKEYED_MD5[0]);
}
