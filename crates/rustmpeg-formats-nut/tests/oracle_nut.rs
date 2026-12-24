//! Oracle tests for the NUT demuxer/muxer against fixtures produced by
//! FFmpeg 9.1.
//!
//! Fixture matrix (all generated with the system FFmpeg 9.1 on PATH):
//!
//! | fixture      | generation                                                        | ref                    |
//! |--------------|-------------------------------------------------------------------|------------------------|
//! | `av.nut`     | `testsrc2=64x48@25` + `sine`, 0.2 s, mpeg4 + mp2                   | `ref_av.nut`           |
//! | `a.nut`      | `sine`, 0.2 s, pcm_s16le                                           | `ref_a.nut`            |
//! | `long.nut`   | same as av.nut, 2 s (several sync points + index entries)          | `ref_long.nut`         |
//! | `multi.nut`  | same as av.nut, 0.5 s (3 streams: keyframe-0 escape frame codes)   | `ref_multi.nut`        |
//! | `tags_src.nut` | testsrc2 x3 + sine, 0.04 s, png + flv1 + targa + pcm_s16le      | `tags_ref.nut`         |
//!
//! Every `ref_*.nut` is `ffmpeg -i <fixture> -c copy -fflags +bitexact -f nut`
//! and must be reproduced byte-identically by demuxing the fixture and
//! muxing the packets back with [`NutMuxer`]. `tags_ref.nut` is the same
//! command applied to `tags_src.nut`; it exercises codec tags from
//! `ff_codec_bmp_tags` that the crate previously did not carry.

use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::AVFormatContext;
use rustmpeg_format_core::context::{InputFormat, OutputFormat};
use rustmpeg_formats_nut::nut;
use rustmpeg_formats_nut::nutdec::NutDemuxer;
use rustmpeg_formats_nut::nutenc::NutMuxer;
use rustmpeg_util::{AV_NOPTS_VALUE, AVERROR_EOF, AVPacket, AVRational, av_md5_digest};

const AV_NUT: &[u8] = include_bytes!("fixtures/av.nut");
const A_NUT: &[u8] = include_bytes!("fixtures/a.nut");
const LONG_NUT: &[u8] = include_bytes!("fixtures/long.nut");
const MULTI_NUT: &[u8] = include_bytes!("fixtures/multi.nut");
const TAGS_SRC: &[u8] = include_bytes!("fixtures/tags_src.nut");
const TAGS_REF: &[u8] = include_bytes!("fixtures/tags_ref.nut");
const REF_AV_NUT: &[u8] = include_bytes!("fixtures/ref_av.nut");
const REF_A_NUT: &[u8] = include_bytes!("fixtures/ref_a.nut");
const REF_LONG_NUT: &[u8] = include_bytes!("fixtures/ref_long.nut");
const REF_MULTI_NUT: &[u8] = include_bytes!("fixtures/ref_multi.nut");

/// `(stream_index, pts, size, pos, flags, md5(data))` per packet, from
/// `ffprobe -show_packets -show_data`.
type PacketExpect = (i32, i64, usize, i64, i32, [u8; 16]);

const AV_PACKETS: &[PacketExpect] = &[
    (
        1,
        0,
        1253,
        435,
        1,
        [
            0x20, 0xa8, 0x71, 0xc6, 0x9d, 0x73, 0x3b, 0xc2, 0x46, 0x76, 0x03, 0x5b, 0xeb, 0x33,
            0x9d, 0xb7,
        ],
    ),
    (
        0,
        559,
        2090,
        1708,
        1,
        [
            0x44, 0x8d, 0xbc, 0xa6, 0x22, 0x5e, 0xf9, 0xe9, 0xbb, 0xaf, 0xbe, 0x05, 0xc4, 0x0e,
            0x68, 0xb7,
        ],
    ),
    (
        1,
        1152,
        1254,
        3803,
        1,
        [
            0x7c, 0xde, 0x86, 0xd4, 0x87, 0x56, 0xeb, 0x29, 0x7e, 0x4c, 0x55, 0xaa, 0x59, 0xe1,
            0xe7, 0x24,
        ],
    ),
    (
        0,
        2607,
        18,
        5060,
        0,
        [
            0x78, 0x98, 0x1e, 0x5e, 0xe6, 0xd3, 0xb2, 0x39, 0x14, 0x92, 0x74, 0x4e, 0xe4, 0xae,
            0xd4, 0x1a,
        ],
    ),
    (
        1,
        2304,
        1254,
        5079,
        1,
        [
            0xe9, 0x3a, 0xf5, 0xfc, 0xb4, 0x0f, 0xd7, 0x98, 0x56, 0x8f, 0x28, 0x6d, 0x4c, 0xd2,
            0x00, 0xc9,
        ],
    ),
    (
        1,
        3456,
        1254,
        6332,
        1,
        [
            0x2f, 0x72, 0xc2, 0xeb, 0x5f, 0x41, 0x71, 0x03, 0x5c, 0x4c, 0x49, 0x3c, 0x30, 0x90,
            0x78, 0x67,
        ],
    ),
    (
        0,
        4655,
        16,
        7589,
        0,
        [
            0x26, 0xdb, 0xe7, 0xce, 0xaf, 0x56, 0xa7, 0x88, 0xab, 0xb4, 0x2c, 0xb0, 0x26, 0xc4,
            0xe5, 0x1f,
        ],
    ),
    (
        1,
        4608,
        1254,
        7606,
        1,
        [
            0x0b, 0xd2, 0x37, 0xc2, 0xa9, 0x59, 0x70, 0x18, 0xdf, 0x24, 0x4d, 0xbf, 0x42, 0x6c,
            0xd4, 0x43,
        ],
    ),
    (
        1,
        5760,
        1254,
        8859,
        1,
        [
            0xad, 0x08, 0x97, 0x17, 0xce, 0x5f, 0x39, 0x61, 0xfa, 0x5b, 0xdb, 0xb4, 0x0a, 0x92,
            0x4e, 0x96,
        ],
    ),
    (
        0,
        6703,
        149,
        10113,
        0,
        [
            0x88, 0x48, 0x1c, 0x3d, 0x43, 0x32, 0xa1, 0x86, 0x68, 0x94, 0x7d, 0x05, 0xc5, 0xc9,
            0x64, 0xbd,
        ],
    ),
    (
        1,
        6912,
        1254,
        10263,
        1,
        [
            0x57, 0xdc, 0x20, 0x69, 0xea, 0xff, 0xfa, 0x07, 0xd9, 0xbf, 0x6e, 0x01, 0x2b, 0x77,
            0xb7, 0x6f,
        ],
    ),
    (
        0,
        8751,
        18,
        11520,
        0,
        [
            0x5b, 0x18, 0x5c, 0xf3, 0x7b, 0x47, 0x56, 0xc8, 0xca, 0x81, 0x20, 0xeb, 0xef, 0xa4,
            0xc9, 0x80,
        ],
    ),
    (
        1,
        8064,
        1254,
        11539,
        1,
        [
            0x3a, 0x02, 0x5f, 0x1a, 0x7b, 0x5c, 0x89, 0x4e, 0xf6, 0x05, 0xce, 0xab, 0xc6, 0x99,
            0x98, 0xcc,
        ],
    ),
];

const A_PACKETS: &[PacketExpect] = &[
    (
        0,
        0,
        2048,
        259,
        1,
        [
            0xab, 0xa8, 0x01, 0x87, 0xb9, 0xd2, 0x34, 0x23, 0x7f, 0x26, 0x63, 0x55, 0xcb, 0xeb,
            0xd0, 0xdd,
        ],
    ),
    (
        0,
        1024,
        2048,
        2312,
        1,
        [
            0xc5, 0x06, 0x3e, 0xc3, 0x8f, 0x87, 0x91, 0x63, 0xf7, 0x08, 0x72, 0x1b, 0x3d, 0x60,
            0x79, 0x88,
        ],
    ),
    (
        0,
        2048,
        2048,
        4365,
        1,
        [
            0xe0, 0xa7, 0x90, 0x7d, 0x1c, 0x43, 0xc5, 0x22, 0xde, 0xf4, 0xf8, 0x9c, 0xcd, 0x45,
            0x41, 0x54,
        ],
    ),
    (
        0,
        3072,
        2048,
        6418,
        1,
        [
            0x01, 0x01, 0xf1, 0x75, 0x8b, 0x1d, 0x03, 0x0c, 0x94, 0xbe, 0x5e, 0xb7, 0xf7, 0x4a,
            0xa8, 0x76,
        ],
    ),
    (
        0,
        4096,
        2048,
        8471,
        1,
        [
            0x30, 0xa9, 0x87, 0xb5, 0x5b, 0x84, 0xf2, 0x07, 0xdc, 0xfc, 0x88, 0x0f, 0x4a, 0xa9,
            0xfd, 0x44,
        ],
    ),
    (
        0,
        5120,
        2048,
        10524,
        1,
        [
            0xdd, 0xa6, 0xb0, 0x89, 0x57, 0x94, 0xfb, 0xec, 0xf0, 0x6f, 0x38, 0xf3, 0xc7, 0x25,
            0xb8, 0x8d,
        ],
    ),
    (
        0,
        6144,
        2048,
        12577,
        1,
        [
            0xda, 0x00, 0x02, 0x52, 0x75, 0xc3, 0xbe, 0x63, 0x86, 0x7d, 0xe0, 0xc5, 0xb6, 0x30,
            0xf8, 0x03,
        ],
    ),
    (
        0,
        7168,
        2048,
        14630,
        1,
        [
            0x1f, 0x5a, 0x20, 0xa5, 0x6e, 0x1e, 0x2b, 0xae, 0xc6, 0xb8, 0x2f, 0x18, 0x90, 0x58,
            0x47, 0x93,
        ],
    ),
    (
        0,
        8192,
        1256,
        16683,
        1,
        [
            0xbd, 0xac, 0x91, 0xf4, 0x4f, 0x86, 0x03, 0x68, 0x65, 0xc7, 0xfa, 0x7b, 0xbc, 0x8d,
            0xe8, 0x07,
        ],
    ),
];

const MPEG4_EXTRADATA: &[u8] = &[
    0x00, 0x00, 0x01, 0xb0, 0x01, 0x00, 0x00, 0x01, 0xb5, 0x89, 0x13, 0x00, 0x00, 0x01, 0x00, 0x00,
    0x00, 0x01, 0x20, 0x00, 0xc4, 0x8d, 0x88, 0x00, 0xcd, 0x02, 0x04, 0x06, 0x14, 0x43, 0x00, 0x00,
    0x01, 0xb2, 0x4c, 0x61, 0x76, 0x63, 0x36, 0x33, 0x2e, 0x32, 0x34, 0x2e, 0x31, 0x30, 0x30,
];

fn demux_all(bytes: &[u8]) -> (AVFormatContext, NutDemuxer, Vec<AVPacket>) {
    let mut d = NutDemuxer::new();
    let mut ctx = AVFormatContext::new("in.nut");
    let mut io = MemoryIo::from_slice(bytes);
    d.read_header(&mut ctx, &mut io).expect("read_header");
    let mut pkts = Vec::new();
    loop {
        match d.read_packet(&mut ctx, &mut io) {
            Ok(p) => pkts.push(p),
            Err(e) if e == AVERROR_EOF => break,
            Err(e) => panic!("read_packet error {e}"),
        }
    }
    (ctx, d, pkts)
}

fn assert_packets(pkts: &[AVPacket], expected: &[PacketExpect]) {
    assert_eq!(pkts.len(), expected.len(), "packet count");
    for (i, (p, e)) in pkts.iter().zip(expected).enumerate() {
        let (stream, pts, size, pos, flags, md5) = *e;
        assert_eq!(p.stream_index, stream, "pkt {i} stream");
        assert_eq!(p.pts, pts, "pkt {i} pts");
        assert_eq!(p.size(), size, "pkt {i} size");
        assert_eq!(p.pos, pos, "pkt {i} pos");
        assert_eq!(p.flags & 1, flags, "pkt {i} key flag");
        assert_eq!(av_md5_digest(p.data()), md5, "pkt {i} data md5");
    }
}

// ---------------------------------------------------------------------------
// Probe
// ---------------------------------------------------------------------------

#[test]
fn probe_scores() {
    assert_eq!(NutDemuxer::probe_bytes(AV_NUT), 100);
    assert_eq!(NutDemuxer::probe_bytes(A_NUT), 100);
    // The probe only accepts the main start code within the first
    // buf_size-8 bytes.
    assert_eq!(NutDemuxer::probe_bytes(b"not a nut file at all"), 0);
    assert_eq!(NutDemuxer::probe_bytes(b""), 0);
    assert_eq!(NutDemuxer::probe_bytes(b"nut/multimedia container\0"), 0);
    let mut shifted = vec![0u8; 3];
    shifted.extend_from_slice(AV_NUT);
    assert_eq!(NutDemuxer::probe_bytes(&shifted), 100);
}

// ---------------------------------------------------------------------------
// Streams / codecpar
// ---------------------------------------------------------------------------

#[test]
fn demux_av_streams() {
    let (ctx, d, _) = demux_all(AV_NUT);
    assert_eq!(ctx.format_name, "nut");
    assert_eq!(ctx.format_long_name, "NUT");
    assert_eq!(ctx.streams.len(), 2);
    assert_eq!(ctx.duration, 182_857);

    let v = &ctx.streams[0];
    assert_eq!(v.codecpar.codec_type, 0); // video
    assert_eq!(v.codecpar.codec_id, 12); // mpeg4
    assert_eq!(v.codecpar.codec_tag, u32::from_le_bytes(*b"FMP4"));
    assert_eq!(v.time_base, AVRational::new(1, 51200));
    assert_eq!((v.codecpar.width, v.codecpar.height), (64, 48));
    assert_eq!(v.sample_aspect_ratio, AVRational::new(1, 1));
    assert_eq!(v.r_frame_rate, AVRational::new(25, 1));
    assert_eq!(v.codecpar.extradata, MPEG4_EXTRADATA);
    assert_eq!(v.codecpar.video_delay, 0);
    assert_eq!(
        v.metadata,
        vec![("encoder".to_string(), "Lavc63.24.100 mpeg4".to_string())]
    );

    let a = &ctx.streams[1];
    assert_eq!(a.codecpar.codec_type, 1); // audio
    assert_eq!(a.codecpar.codec_id, 394); // mp2
    assert_eq!(a.codecpar.codec_tag, 0x50);
    assert_eq!(a.time_base, AVRational::new(1, 44100));
    assert_eq!(a.codecpar.sample_rate, 44100);
    assert_eq!(a.codecpar.ch_layout.nb_channels, 1);
    assert!(a.codecpar.extradata.is_empty());

    assert_eq!(
        d.metadata,
        vec![("encoder".to_string(), "Lavf63.16.100".to_string())]
    );
}

#[test]
fn demux_audio_streams() {
    let (ctx, d, _) = demux_all(A_NUT);
    assert_eq!(ctx.streams.len(), 1);
    assert_eq!(ctx.duration, 185_760);
    let a = &ctx.streams[0];
    assert_eq!(a.codecpar.codec_type, 1);
    assert_eq!(a.codecpar.codec_id, 278); // pcm_s16le
    assert_eq!(
        a.codecpar.codec_tag,
        u32::from_le_bytes([b'P', b'S', b'D', 16])
    );
    assert_eq!(a.time_base, AVRational::new(1, 44100));
    assert_eq!(a.codecpar.sample_rate, 44100);
    assert_eq!(a.codecpar.ch_layout.nb_channels, 1);
    assert_eq!(
        d.metadata,
        vec![("encoder".to_string(), "Lavf63.16.100".to_string())]
    );
}

// ---------------------------------------------------------------------------
// Packets + EOF
// ---------------------------------------------------------------------------

#[test]
fn demux_av_packets() {
    let (_, _, pkts) = demux_all(AV_NUT);
    assert_packets(&pkts, AV_PACKETS);
    for p in &pkts {
        assert_eq!(p.dts, p.pts, "decode_delay is 0 in the fixture");
        assert_ne!(p.pts, AV_NOPTS_VALUE);
    }
}

#[test]
fn demux_audio_packets() {
    let (_, _, pkts) = demux_all(A_NUT);
    assert_packets(&pkts, A_PACKETS);
}

#[test]
fn eof_is_reported_once_streams_are_exhausted() {
    let mut d = NutDemuxer::new();
    let mut ctx = AVFormatContext::new("in.nut");
    let mut io = MemoryIo::from_slice(A_NUT);
    d.read_header(&mut ctx, &mut io).unwrap();
    let mut n = 0;
    loop {
        match d.read_packet(&mut ctx, &mut io) {
            Ok(_) => n += 1,
            Err(e) => {
                assert_eq!(e, AVERROR_EOF);
                break;
            }
        }
    }
    assert_eq!(n, A_PACKETS.len());
    // Repeated calls keep reporting EOF.
    assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap_err(), AVERROR_EOF);
}

// ---------------------------------------------------------------------------
// Corrupt inputs
// ---------------------------------------------------------------------------

fn run_demux_quietly(data: &[u8]) -> Option<usize> {
    let mut d = NutDemuxer::new();
    let mut ctx = AVFormatContext::new("corrupt.nut");
    let mut io = MemoryIo::from_slice(data);
    d.read_header(&mut ctx, &mut io).ok()?;
    let mut n = 0usize;
    for _ in 0..2000 {
        match d.read_packet(&mut ctx, &mut io) {
            Ok(_) => n += 1,
            Err(_) => break,
        }
    }
    Some(n)
}

#[test]
fn corrupt_never_panics() {
    for data in [AV_NUT, A_NUT, LONG_NUT] {
        // Truncations at many lengths.
        let mut len = 0;
        while len < data.len() {
            let _ = run_demux_quietly(&data[..len]);
            len += 23;
        }
        // Deterministic byte corruption (LCG).
        let mut state: u64 = 0x1234_5678_9abc_def0;
        for _ in 0..250 {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let mut buf = data.to_vec();
            let idx = (state >> 33) as usize % buf.len();
            buf[idx] ^= (state as u8) | 1;
            let _ = run_demux_quietly(&buf);
        }
    }
    // Exhaustive flips over the header region of av.nut (fast: they fail
    // during header parsing).
    for idx in 25..AV_NUT.len().min(600) {
        for mask in [0x01u8, 0x80, 0xFF] {
            let mut buf = AV_NUT.to_vec();
            buf[idx] ^= mask;
            let _ = run_demux_quietly(&buf);
        }
    }
}

#[test]
fn header_errors() {
    // No main start code anywhere.
    let mut d = NutDemuxer::new();
    let mut ctx = AVFormatContext::new("bad.nut");
    let mut io = MemoryIo::from_slice(b"garbage, definitely not nut");
    assert_eq!(
        d.read_header(&mut ctx, &mut io).unwrap_err(),
        rustmpeg_util::AVERROR_INVALIDDATA
    );

    // Main start code present but the header is truncated.
    let mut d = NutDemuxer::new();
    let mut ctx = AVFormatContext::new("bad.nut");
    let mut io = MemoryIo::from_slice(&AV_NUT[..40]);
    assert_eq!(
        d.read_header(&mut ctx, &mut io).unwrap_err(),
        rustmpeg_util::AVERROR_INVALIDDATA
    );

    // Empty input.
    let mut d = NutDemuxer::new();
    let mut ctx = AVFormatContext::new("bad.nut");
    let mut io = MemoryIo::from_slice(b"");
    assert_eq!(
        d.read_header(&mut ctx, &mut io).unwrap_err(),
        rustmpeg_util::AVERROR_INVALIDDATA
    );
}

#[test]
fn header_crc_mismatch_is_rejected() {
    // a.nut: MAIN payload ends at 115 (trailing CRC at 111..115),
    // STREAM payload ends at 148 (CRC at 144..148).
    for pos in [112usize, 146] {
        let mut buf = A_NUT.to_vec();
        buf[pos] ^= 0xFF;
        let mut d = NutDemuxer::new();
        let mut ctx = AVFormatContext::new("bad.nut");
        let mut io = MemoryIo::from_slice(&buf);
        assert_eq!(
            d.read_header(&mut ctx, &mut io).unwrap_err(),
            rustmpeg_util::AVERROR_INVALIDDATA,
            "corrupt CRC at {pos}"
        );
    }
}

#[test]
fn seek_long_lands_on_syncpoint_and_continues() {
    let (_, _, all) = demux_all(LONG_NUT);
    let ids: Vec<(i32, i64, [u8; 16])> = all
        .iter()
        .map(|p| (p.stream_index, p.pts, av_md5_digest(p.data())))
        .collect();

    let mut d = NutDemuxer::new();
    let mut ctx = AVFormatContext::new("long.nut");
    let mut io = MemoryIo::from_slice(LONG_NUT);
    d.read_header(&mut ctx, &mut io).unwrap();
    // 0.5 s in stream 0's time base (51200).
    d.read_seek(&mut ctx, &mut io, 25_600, false).unwrap();

    // Every packet returned after the seek must continue the original
    // sequence in order (non-key packets may be dropped until a keyframe).
    let mut cursor = 0usize;
    let mut returned = 0;
    for _ in 0..12 {
        match d.read_packet(&mut ctx, &mut io) {
            Ok(p) => {
                let id = (p.stream_index, p.pts, av_md5_digest(p.data()));
                let found = ids[cursor..].iter().position(|e| *e == id);
                let Some(i) = found else {
                    panic!("packet {id:?} not found after position {cursor}");
                };
                cursor += i + 1;
                returned += 1;
            }
            Err(e) => {
                assert_eq!(e, AVERROR_EOF);
                break;
            }
        }
    }
    assert!(returned > 4, "only {returned} packets after seek");
}

// ---------------------------------------------------------------------------
// Seeking
// ---------------------------------------------------------------------------

#[test]
fn seek_audio_uses_index() {
    let mut d = NutDemuxer::new();
    let mut ctx = AVFormatContext::new("a.nut");
    let mut io = MemoryIo::from_slice(A_NUT);
    d.read_header(&mut ctx, &mut io).unwrap();
    d.read_seek(&mut ctx, &mut io, 0, false).unwrap();
    let p = d.read_packet(&mut ctx, &mut io).unwrap();
    assert_eq!(p.pts, 0);
    assert_eq!(p.pos, 259);
    assert_eq!(av_md5_digest(p.data()), A_PACKETS[0].5);
}

#[test]
fn seek_syncpoint_path() {
    // av.nut has no index entry for stream 0, so this exercises the
    // syncpoint-tree + ff_gen_search path of read_seek.
    let mut d = NutDemuxer::new();
    let mut ctx = AVFormatContext::new("av.nut");
    let mut io = MemoryIo::from_slice(AV_NUT);
    d.read_header(&mut ctx, &mut io).unwrap();
    // 0.1 s in stream 0's time base (51200): the C algorithm lands on the
    // first sync point for this short file.
    d.read_seek(&mut ctx, &mut io, 5120, false).unwrap();
    let p = d.read_packet(&mut ctx, &mut io).unwrap();
    assert_eq!(p.pts, 0);
    assert_eq!(p.pos, 435);
}

#[test]
fn seek_uses_requested_stream_index() {
    // multi.nut (ffprobe 9.1):
    //   stream 0 (mpeg4, 1/51200): index entries [(pos 1824, pts 559)]
    //   stream 1 (mp2,   1/44100): index entries [(560,0),(3936,1152),(36000,11520)]
    //   stream 2 (pcm,   1/44100): index entries [(3936,481),(36000,10721),(68128,20961)]
    //
    // Seeking stream 0 to 11520 (its own time base) has only a backward
    // entry, so upstream's `flags ^ AVSEEK_FLAG_BACKWARD` fallback lands on
    // the syncpoint at 1827: first packet is video pts 559 pos 1849.
    let mut d0 = NutDemuxer::new();
    let mut ctx0 = AVFormatContext::new("multi.nut");
    let mut io0 = MemoryIo::from_slice(MULTI_NUT);
    d0.read_header(&mut ctx0, &mut io0).unwrap();
    d0.read_seek_stream(&mut ctx0, &mut io0, 0, 11520, 0)
        .unwrap();
    let p0 = d0.read_packet(&mut ctx0, &mut io0).unwrap();
    assert_eq!((p0.stream_index, p0.pts, p0.pos), (0, 559, 1849));

    // The same numeric timestamp in stream 1's time base (1/44100) selects
    // stream 1's index entry at pos 36000 -> syncpoint at 36005. ffprobe
    // reports the packets from there: stream 2 pts 10721 pos 36028, stream 0
    // pts 12847 pos 38081 (non-key, dropped by skip_until_key_frame), stream
    // 1 pts 11520 pos 38146.
    let mut d1 = NutDemuxer::new();
    let mut ctx1 = AVFormatContext::new("multi.nut");
    let mut io1 = MemoryIo::from_slice(MULTI_NUT);
    d1.read_header(&mut ctx1, &mut io1).unwrap();
    d1.read_seek_stream(&mut ctx1, &mut io1, 1, 11520, 0)
        .unwrap();
    let p1 = d1.read_packet(&mut ctx1, &mut io1).unwrap();
    assert_eq!((p1.stream_index, p1.pts, p1.pos), (2, 10721, 36028));
    let p2 = d1.read_packet(&mut ctx1, &mut io1).unwrap();
    assert_eq!((p2.stream_index, p2.pts, p2.pos), (1, 11520, 38146));

    // Without AVSEEK_FLAG_BACKWARD, stream 1 target 2304 rounds forward to
    // its entry at pts 11520 (pos 36000 -> syncpoint 36005). With
    // AVSEEK_FLAG_BACKWARD it picks the entry at pts 1152 (pos 3936 ->
    // syncpoint 3939), whose first packet is stream 2 pts 481 pos 3961.
    let mut d2 = NutDemuxer::new();
    let mut ctx2 = AVFormatContext::new("multi.nut");
    let mut io2 = MemoryIo::from_slice(MULTI_NUT);
    d2.read_header(&mut ctx2, &mut io2).unwrap();
    d2.read_seek_stream(&mut ctx2, &mut io2, 1, 2304, 0)
        .unwrap();
    let pf = d2.read_packet(&mut ctx2, &mut io2).unwrap();
    assert_eq!((pf.stream_index, pf.pts, pf.pos), (2, 10721, 36028));

    let mut d3 = NutDemuxer::new();
    let mut ctx3 = AVFormatContext::new("multi.nut");
    let mut io3 = MemoryIo::from_slice(MULTI_NUT);
    d3.read_header(&mut ctx3, &mut io3).unwrap();
    d3.read_seek_stream(
        &mut ctx3,
        &mut io3,
        1,
        2304,
        rustmpeg_format_core::avio::AVSEEK_FLAG_BACKWARD,
    )
    .unwrap();
    let pb = d3.read_packet(&mut ctx3, &mut io3).unwrap();
    assert_eq!((pb.stream_index, pb.pts, pb.pos), (2, 481, 3961));

    // stream_index 2 uses its own entries: target 20961 -> pos 68128 ->
    // syncpoint 68134, first packet stream 2 pts 20961 pos 68157.
    let mut d4 = NutDemuxer::new();
    let mut ctx4 = AVFormatContext::new("multi.nut");
    let mut io4 = MemoryIo::from_slice(MULTI_NUT);
    d4.read_header(&mut ctx4, &mut io4).unwrap();
    d4.read_seek_stream(&mut ctx4, &mut io4, 2, 20961, 0)
        .unwrap();
    let p4 = d4.read_packet(&mut ctx4, &mut io4).unwrap();
    assert_eq!((p4.stream_index, p4.pts, p4.pos), (2, 20961, 68157));

    // Out-of-range stream index is reported as EINVAL instead of indexing
    // out of bounds (upstream dereferences s->streams[stream_index]).
    assert_eq!(
        d4.read_seek_stream(&mut ctx4, &mut io4, 3, 0, 0)
            .unwrap_err(),
        -22
    );
    assert_eq!(
        d4.read_seek_stream(&mut ctx4, &mut io4, -1, 0, 0)
            .unwrap_err(),
        -22
    );
}

#[test]
fn codec_tags_cover_bmp_table() {
    // Previously missing ff_codec_bmp_tags entries now map like upstream.
    assert_eq!(nut::nut_video_get_id(u32::from_le_bytes(*b"MPNG")), 61); // png
    assert_eq!(nut::nut_video_get_id(u32::from_le_bytes(*b"FLV1")), 21); // flv1
    assert_eq!(nut::nut_video_get_id(u32::from_le_bytes(*b"tga ")), 93); // targa
    assert_eq!(nut::nut_video_get_id(u32::from_le_bytes(*b"LJPG")), 7); // mjpeg wins over ljpeg
    assert_eq!(nut::nut_video_get_id(u32::from_le_bytes(*b"JPGL")), 7); // mjpeg
    assert_eq!(nut::nut_video_get_id(u32::from_le_bytes(*b"ZMBV")), 81); // zmbv
    // First matching tag for each codec id (ff_codec_bmp_tags order).
    assert_eq!(nut::nut_codec_get_tag(61), u32::from_le_bytes(*b"MPNG"));
    assert_eq!(nut::nut_codec_get_tag(21), u32::from_le_bytes(*b"FLV1"));
    assert_eq!(nut::nut_codec_get_tag(93), u32::from_le_bytes(*b"tga "));
}

#[test]
fn demux_codec_tags_from_ffmpeg_nut() {
    // tags_src.nut:
    //   ffmpeg -f lavfi -i testsrc2=64x48:rate=25 \
    //          -f lavfi -i testsrc2=32x32:rate=25 \
    //          -f lavfi -i testsrc2=16x16:rate=25 \
    //          -f lavfi -i sine=frequency=440:sample_rate=44100 \
    //          -map 0 -map 1 -map 2 -map 3 -t 0.04 \
    //          -c:v:0 png -c:v:1 flv1 -c:v:2 targa -c:a pcm_s16le \
    //          -fflags +bitexact -f nut tags_src.nut
    // ffprobe 9.1 reports codec tags MPNG, FLV1, "tga ", PSD[16].
    let (ctx, _, pkts) = demux_all(TAGS_SRC);
    assert_eq!(ctx.streams.len(), 4);
    let expected = [
        (0, 61, u32::from_le_bytes(*b"MPNG"), 64, 48),
        (0, 21, u32::from_le_bytes(*b"FLV1"), 32, 32),
        (0, 93, u32::from_le_bytes(*b"tga "), 16, 16),
    ];
    for (i, &(ty, id, tag, w, h)) in expected.iter().enumerate() {
        let st = &ctx.streams[i];
        assert_eq!(st.codecpar.codec_type, ty, "stream {i} type");
        assert_eq!(st.codecpar.codec_id, id, "stream {i} codec_id");
        assert_eq!(st.codecpar.codec_tag, tag, "stream {i} codec_tag");
        assert_eq!((st.codecpar.width, st.codecpar.height), (w, h));
    }
    let a = &ctx.streams[3];
    assert_eq!(a.codecpar.codec_type, 1);
    assert_eq!(a.codecpar.codec_id, 278);
    assert_eq!(
        a.codecpar.codec_tag,
        u32::from_le_bytes([b'P', b'S', b'D', 16])
    );
    assert_eq!(a.codecpar.sample_rate, 44100);
    // ffprobe:
    //   0,pts=0,size=1038,pos=566,K__
    //   1,pts=0,size=1056,pos=1623,K__
    //   2,pts=0,size=494,pos=2699,K__
    //   3,pts=0,size=2048,pos=3213,K__
    //   3,pts=1024,size=1480,pos=5266,K__
    let got: Vec<(i32, i64, usize, i64, i32)> = pkts
        .iter()
        .map(|p| (p.stream_index, p.pts, p.size(), p.pos, p.flags & 1))
        .collect();
    assert_eq!(
        got,
        vec![
            (0, 0, 1038, 566, 1),
            (1, 0, 1056, 1623, 1),
            (2, 0, 494, 2699, 1),
            (3, 0, 2048, 3213, 1),
            (3, 1024, 1480, 5266, 1),
        ]
    );
}

#[test]
fn remux_tagged_codecs_byte_identical() {
    // tags_ref.nut = ffmpeg -i tags_src.nut -map 0 -c copy -fflags +bitexact -f nut
    assert_remux(TAGS_SRC, &[0, 0, 0, 705_600], TAGS_REF);
}

// ---------------------------------------------------------------------------
// Byte-identical remux
// ---------------------------------------------------------------------------

/// Find the first differing byte offset for a readable assertion message.
fn first_diff(a: &[u8], b: &[u8]) -> Option<usize> {
    let common = a.len().min(b.len());
    if let Some(off) = a[..common]
        .iter()
        .zip(&b[..common])
        .position(|(x, y)| x != y)
    {
        return Some(off);
    }
    if a.len() != b.len() {
        return Some(common);
    }
    None
}

/// Demux `input`, then mux it back like
/// `ffmpeg -i input -c copy -fflags +bitexact -f nut ref`.
///
/// `bit_rates` supplies `AVCodecParameters.bit_rate` per stream. NUT does
/// not store it; upstream gets it from `avformat_find_stream_info` (the
/// decoder), which is outside the demuxer. Missing `block_align` is filled
/// in like `init_muxer` does
/// (`nb_channels * av_get_bits_per_sample(codec_id) >> 3`). The CLI's
/// `-fflags +bitexact` also drops the global `encoder` metadata entry
/// (`init_muxer`), which is mirrored here.
fn remux(input: &[u8], bit_rates: &[i64]) -> Vec<u8> {
    let (mut in_ctx, mut demux, pkts) = demux_all(input);
    let mut out_ctx = AVFormatContext::new("out.nut");
    for (i, st) in in_ctx.streams.iter().enumerate() {
        let mut st = st.clone();
        st.codecpar.bit_rate = bit_rates[i];
        if st.codecpar.block_align == 0 {
            st.codecpar.block_align = st.codecpar.ch_layout.nb_channels
                * rustmpeg_formats_nut::codec_utils::av_get_bits_per_sample(st.codecpar.codec_id)
                >> 3;
        }
        out_ctx.streams.push(st);
    }
    let mut mux = NutMuxer::new();
    let mut meta = demux.metadata.clone();
    meta.retain(|(k, _)| k != "encoder" && !k.starts_with("encoder-"));
    mux.set_metadata(meta);

    let mut out = MemoryIo::new_writable();
    mux.write_header(&mut out_ctx, &mut out).unwrap();
    for p in &pkts {
        mux.write_packet(&mut out_ctx, &mut out, p).unwrap();
    }
    mux.write_trailer(&mut out_ctx, &mut out).unwrap();
    out.into_bytes()
}

fn assert_remux(input: &[u8], bit_rates: &[i64], reference: &[u8]) {
    let output = remux(input, bit_rates);
    if let Ok(dir) = std::env::var("NUT_DUMP_DIR") {
        let tag = reference.len();
        std::fs::write(format!("{dir}/mine_{tag}.nut"), &output).unwrap();
        std::fs::write(format!("{dir}/ref_{tag}.nut"), reference).unwrap();
    }
    if let Some(off) = first_diff(&output, reference) {
        let lo = off.saturating_sub(16);
        let hi = (off + 16).min(reference.len());
        let got = &output[lo..hi.min(output.len())];
        let want = &reference[lo..hi];
        panic!(
            "remux differs at byte {off} (len {} vs {})\n got: {:02x?}\nwant: {:02x?}",
            output.len(),
            reference.len(),
            got,
            want
        );
    }
}

#[test]
fn remux_av_byte_identical() {
    assert_remux(AV_NUT, &[0, 384_000], REF_AV_NUT);
}

#[test]
fn remux_a_byte_identical() {
    assert_remux(A_NUT, &[705_600], REF_A_NUT);
}

#[test]
fn remux_long_byte_identical() {
    assert_remux(LONG_NUT, &[0, 384_000], REF_LONG_NUT);
}

#[test]
fn demux_multi_streams() {
    // multi.nut: video + mp2 + pcm_s16le.
    let (ctx, _, pkts) = demux_all(MULTI_NUT);
    assert_eq!(ctx.streams.len(), 3);
    assert_eq!(ctx.streams[0].codecpar.codec_type, 0);
    assert_eq!(ctx.streams[0].codecpar.codec_id, 12); // mpeg4
    assert_eq!(ctx.streams[1].codecpar.codec_type, 1);
    assert_eq!(ctx.streams[1].codecpar.codec_id, 394); // mp2
    assert_eq!(ctx.streams[2].codecpar.codec_type, 1);
    assert_eq!(ctx.streams[2].codecpar.codec_id, 278); // pcm_s16le
    assert_eq!(ctx.streams[0].time_base, AVRational::new(1, 51200));
    assert_eq!(ctx.streams[1].time_base, AVRational::new(1, 44100));
    assert_eq!(ctx.streams[2].time_base, AVRational::new(1, 44100));
    assert!(!pkts.is_empty());
}

#[test]
fn remux_three_stream_byte_identical() {
    // 3 streams exercise the keyframe-0 escape frame codes. The reference
    // is remuxed from itself: the oracle reproduces `ref_multi.nut`
    // byte-identically when remuxing it again (checked with FFmpeg 9.1),
    // so no interleaving step is needed to compare.
    let (ctx, _, _) = demux_all(REF_MULTI_NUT);
    let rates: Vec<i64> = ctx
        .streams
        .iter()
        .map(|st| match st.codecpar.codec_id {
            394 => 384_000, // mp2
            278 => 705_600, // pcm_s16le
            _ => 0,
        })
        .collect();
    assert_eq!(ctx.streams.len(), 3);
    assert_remux(REF_MULTI_NUT, &rates, REF_MULTI_NUT);
}

// ---------------------------------------------------------------------------
// Muxer error handling
// ---------------------------------------------------------------------------

#[test]
fn muxer_rejects_missing_codec_tag() {
    let mut ctx = AVFormatContext::new("o.nut");
    {
        let st = ctx.new_stream();
        st.codecpar.codec_type = 1;
        st.codecpar.codec_id = 394;
        st.codecpar.sample_rate = 44100;
        st.codecpar.ch_layout.nb_channels = 1;
        st.time_base = AVRational::new(1, 44100);
    }
    let mut mux = NutMuxer::new();
    let mut out = MemoryIo::new_writable();
    assert_eq!(mux.write_header(&mut ctx, &mut out).unwrap_err(), -22);
}

#[test]
fn muxer_rejects_negative_pts() {
    let mut ctx = AVFormatContext::new("o.nut");
    {
        let st = ctx.new_stream();
        st.codecpar.codec_type = 1;
        st.codecpar.codec_id = 278;
        st.codecpar.codec_tag = u32::from_le_bytes([b'P', b'S', b'D', 16]);
        st.codecpar.sample_rate = 44100;
        st.codecpar.ch_layout.nb_channels = 1;
        st.time_base = AVRational::new(1, 44100);
    }
    let mut mux = NutMuxer::new();
    let mut out = MemoryIo::new_writable();
    mux.write_header(&mut ctx, &mut out).unwrap();
    let mut pkt = AVPacket::new(&[1, 2, 3]);
    pkt.pts = -1;
    pkt.dts = -1;
    assert_eq!(mux.write_packet(&mut ctx, &mut out, &pkt).unwrap_err(), -22);
}

#[test]
fn muxer_roundtrip_through_demuxer() {
    // Mux a tiny PCM stream, then demux it back and compare parameters and
    // packet payloads.
    let mut ctx = AVFormatContext::new("o.nut");
    {
        let st = ctx.new_stream();
        st.codecpar.codec_type = 1;
        st.codecpar.codec_id = 278;
        st.codecpar.codec_tag = u32::from_le_bytes([b'P', b'S', b'D', 16]);
        st.codecpar.sample_rate = 44100;
        st.codecpar.ch_layout.nb_channels = 1;
        st.codecpar.block_align = 2;
        st.codecpar.bit_rate = 705_600;
        st.time_base = AVRational::new(1, 44100);
    }
    let payloads: Vec<Vec<u8>> = (0..3u8).map(|i| vec![i; 100]).collect();
    let mut mux = NutMuxer::new();
    let mut out = MemoryIo::new_writable();
    mux.write_header(&mut ctx, &mut out).unwrap();
    for (i, data) in payloads.iter().enumerate() {
        let mut pkt = AVPacket::new(data);
        pkt.pts = i as i64 * 50;
        pkt.dts = pkt.pts;
        pkt.stream_index = 0;
        pkt.flags = rustmpeg_util::pkt_flag::KEY;
        mux.write_packet(&mut ctx, &mut out, &pkt).unwrap();
    }
    mux.write_trailer(&mut ctx, &mut out).unwrap();
    let bytes = out.into_bytes();

    assert_eq!(NutDemuxer::probe_bytes(&bytes), 100);
    let (dctx, _, pkts) = demux_all(&bytes);
    assert_eq!(dctx.streams[0].codecpar.codec_id, 278);
    assert_eq!(dctx.streams[0].codecpar.sample_rate, 44100);
    assert_eq!(dctx.streams[0].time_base, AVRational::new(1, 44100));
    assert_eq!(pkts.len(), payloads.len());
    for (p, want) in pkts.iter().zip(&payloads) {
        assert_eq!(p.data(), &want[..]);
    }
}

#[test]
fn seek_flags_backward_stays_at_or_before_target() {
    // nutdec read_seek honours AVSEEK_FLAG_BACKWARD in the index search;
    // InputFormat::read_seek has no flags argument, so the full word goes
    // through NutDemuxer::read_seek_flags.
    let mut d = NutDemuxer::new();
    let mut ctx = AVFormatContext::new("a.nut");
    let mut io = MemoryIo::from_slice(A_NUT);
    d.read_header(&mut ctx, &mut io).unwrap();
    let target = 5 * 1024; // packet 5's pts
    d.read_seek_flags(
        &mut ctx,
        &mut io,
        target,
        rustmpeg_format_core::avio::AVSEEK_FLAG_BACKWARD,
    )
    .unwrap();
    let p = d.read_packet(&mut ctx, &mut io).unwrap();
    assert!(
        p.pts <= target,
        "backward seek returned pts {} > {target}",
        p.pts
    );
    assert!(A_PACKETS.iter().any(|e| e.1 == p.pts));
}

#[test]
fn pts_wrap_bits_match_avpriv_set_pts_info() {
    // nutdec: avpriv_set_pts_info(st, 63, tb.num, tb.den).
    let (ctx, _, _) = demux_all(AV_NUT);
    assert!(ctx.streams.iter().all(|st| st.pts_wrap_bits == 63));

    // nutenc: avpriv_set_pts_info(st, 64, tb.num, tb.den).
    let mut ctx = AVFormatContext::new("o.nut");
    {
        let st = ctx.new_stream();
        st.codecpar.codec_type = 1;
        st.codecpar.codec_id = 278; // pcm_s16le
        st.codecpar.codec_tag = u32::from_le_bytes([b'P', b'S', b'D', 16]);
        st.codecpar.sample_rate = 44100;
        st.codecpar.ch_layout.nb_channels = 1;
        st.time_base = AVRational::new(1, 44100);
    }
    let mut mux = NutMuxer::new();
    let mut out = MemoryIo::new_writable();
    mux.write_header(&mut ctx, &mut out).unwrap();
    assert_eq!(ctx.streams[0].pts_wrap_bits, 64);
}

#[test]
fn demuxer_honours_stream_discard() {
    let mut d = NutDemuxer::new();
    let mut ctx = AVFormatContext::new("av.nut");
    let mut io = MemoryIo::from_slice(AV_NUT);
    d.read_header(&mut ctx, &mut io).unwrap();
    // nutdec decode_frame reads AVStream.discard: drop every audio packet
    // and every non-key video packet.
    ctx.streams[0].discard = rustmpeg_format_core::context::discard::NONKEY;
    ctx.streams[1].discard = rustmpeg_format_core::context::discard::ALL;

    let mut per_stream = [0usize; 2];
    loop {
        match d.read_packet(&mut ctx, &mut io) {
            Ok(p) => {
                if p.stream_index == 0 {
                    assert_ne!(p.flags & 1, 0, "non-key video packet was not discarded");
                }
                per_stream[p.stream_index as usize] += 1;
            }
            Err(e) if e == AVERROR_EOF => break,
            Err(e) => panic!("read_packet error {e}"),
        }
    }
    assert_eq!(per_stream[1], 0, "discarded stream must deliver nothing");
    assert_eq!(
        per_stream[0],
        AV_PACKETS.iter().filter(|e| e.0 == 0 && e.4 == 1).count()
    );
}

#[test]
fn shared_helpers() {
    // varint round trip
    for v in [
        0u64,
        1,
        127,
        128,
        255,
        16_383,
        16_384,
        u32::MAX as u64,
        u64::MAX,
    ] {
        let mut buf = Vec::new();
        nut::put_v(&mut buf, v);
        assert_eq!(buf.len() as i32, nut::get_v_length(v));
    }
    // codec tag lookups used by the fixtures
    assert_eq!(nut::nut_video_get_id(u32::from_le_bytes(*b"FMP4")), 12);
    assert_eq!(nut::nut_audio_get_id(0x50), 394);
    assert_eq!(
        nut::nut_audio_get_id(u32::from_le_bytes([b'P', b'S', b'D', 16])),
        278
    );
    assert_eq!(
        nut::nut_codec_get_tag(278),
        u32::from_le_bytes([b'P', b'S', b'D', 16])
    );
}
