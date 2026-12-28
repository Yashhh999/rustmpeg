//! Differential oracle tests for the raw H.261 video demuxer ported from
//! `libavformat/h261dec.c` (`ff_h261_demuxer`), FFmpeg release/9.1
//! (commit 08fe207), to [`rustmpeg_formats_raw::h261dec`].
//!
//! # Oracle
//!
//! The C harness sources live next to this file:
//!
//! * `h261_probe_oracle.c` compiles the *verbatim* release/9.1
//!   `libavformat/h261dec.c` against the FFmpeg source tree (the
//!   `FF_DEF_RAWVIDEO_DEMUXER` instantiation is stubbed out) and replays a
//!   corpus of probe buffers through `h261_probe()`.
//! * `h261_demux_oracle.c` opens real streams with the *real* static
//!   libavformat 9.1 h261 demuxer, disables the H.261 parser
//!   (`need_parsing = AVSTREAM_PARSE_NONE`) so `av_read_frame()` returns
//!   the raw `ff_raw_read_partial_packet()` chunks, and dumps the
//!   demuxer-owned stream fields plus every packet.
//!
//! Both were built at dev time with `gcc -O2 -fwrapv` against
//! `/home/vscode/ffmpeg9` + `/home/vscode/ffmpeg9-inst` and their output
//! is committed as fixtures:
//!
//! * `probe_corpus.txt` — 98,910 cases (`<score> <hex>` per line):
//!   exhaustive 1- and 2-byte inputs, exhaustive 3-byte inputs over a
//!   PSC/GOB alphabet, exhaustive 4-byte inputs over a smaller alphabet,
//!   30,000 fixed-seed random inputs, structured PSC/GOB sequences
//!   (valid QCIF/CIF, wrong orders, the 25-point band), padding edge
//!   cases, and prefixes + full copies of three ffmpeg-generated streams.
//! * `demux_{qcif,cif,qcif_intra}.txt` — stream fields and every raw
//!   1024-byte packet (pos/size/flags/data) for the three streams.
//!
//! This test never invokes C or ffmpeg; it only replays the fixtures.
//!
//! # Upstream traps covered
//!
//! * `h261_probe` reads past `buf_size` (`AV_RB16(&buf[i])` at the last
//!   byte, `AV_RB64(&buf[FFMAX(i-1,0)])` up to `buf_size + 5`); the
//!   `AVProbeData` guarantee is `AVPROBE_PADDING_SIZE` (32) zero bytes.
//! * `(AV_RB16(...) - 1) < 0xFFU` is unsigned: value 0 wraps and fails.
//! * `av_log2_16bit(0) == 0` (`ff_log2_tab[0] == 0`), so the shift is
//!   always in `[0, 7]` and the `uint32_t` truncation is well-defined.
//! * The `FFMAX(i-1, 0)` quirk: a PSC at byte offset 0 is read one byte
//!   shifted and is *not* recognised; the corpus's leading `0xFF` filler
//!   exists precisely so the first PSC is observable.
//! * `src_fmt` latches only on `gn == 0` and is never reset; the CIF LUT
//!   maps `12 -> 0`, `13..15 -> 16`, the QCIF LUT maps `2,4,6..15 -> 16`.
//!   `src_fmt = code & 8` reads the *freeze-picture-release* bit of PTYPE
//!   (not the source-format bit), so a key picture selects the CIF LUT even
//!   for a QCIF stream.
//! * `ff_raw_video_read_header` sets `need_parsing = AVSTREAM_PARSE_FULL_RAW`
//!   (a demux.c consumer concern) and `avpriv_set_pts_info(st, 64, 1,
//!   1200000)`; `ff_raw_read_partial_packet` returns the byte count (0 at
//!   EOF), which the crate's `AvioRead` model maps to `AVERROR_EOF`.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::missing_panics_doc,
    clippy::too_many_lines,
    clippy::unnecessary_cast
)]

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_H261, AVMEDIA_TYPE_VIDEO};
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_formats_raw::h261dec::{probe_bytes, H261Demuxer};
use rustmpeg_util::{AVERROR_EOF, AVRational};

const FIXTURE_DIR: &str = "tests/oracle_raw_h261dec";
const CORPUS_CASES: usize = 98_910;

fn load(path: &str) -> Vec<u8> {
    std::fs::read(path).unwrap_or_else(|e| panic!("{path}: {e}"))
}

fn load_text(path: &str) -> String {
    std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"))
}

fn hex_to_bytes(hex: &str) -> Vec<u8> {
    assert_eq!(hex.len() % 2, 0, "odd hex length");
    (0..hex.len() / 2)
        .map(|i| u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).unwrap())
        .collect()
}

/// Replay every corpus case through the Rust probe and compare with the
/// score dumped by the verbatim C `h261_probe`.
#[test]
fn probe_corpus_matches_c_oracle() {
    let text = load_text(&format!("{FIXTURE_DIR}/probe_corpus.txt"));
    let mut n = 0usize;
    let mut scores = [0usize; 3]; // 0, 25, 50
    for line in text.lines() {
        let (score, hex) = line
            .split_once(' ')
            .unwrap_or_else(|| panic!("case {n}: malformed line"));
        let score: i32 = score.parse().unwrap();
        let data = hex_to_bytes(hex);
        let got = probe_bytes(&data);
        assert_eq!(got, score, "case {n}: {}", hex);
        match score {
            0 => scores[0] += 1,
            25 => scores[1] += 1,
            50 => scores[2] += 1,
            other => panic!("unexpected score {other}"),
        }
        n += 1;
    }
    assert_eq!(n, CORPUS_CASES);
    // The corpus must actually exercise the non-zero bands, otherwise a
    // probe that always returns 0 would pass.
    assert!(scores[1] > 0, "no 25-point cases");
    assert!(scores[2] > 0, "no 50-point cases");
    println!("probe corpus: {n} cases, scores {scores:?}");
}

/// The probe latches the CIF/QCIF LUT from `code & 8`, i.e. the
/// freeze-picture-release bit of PTYPE, not the source-format bit.
#[test]
fn probe_freeze_bit_selects_lut() {
    fn picture(gn_values: &[u8], ptype: u8) -> Vec<u8> {
        let mut v = vec![0x00, 0x01, 0x00, ptype];
        for &gn in gn_values {
            v.extend_from_slice(&[0x00, 0x01, gn << 4, 0x00]);
        }
        v
    }
    fn stream(pictures: &[Vec<u8>]) -> Vec<u8> {
        let mut v = vec![0xFF];
        for p in pictures {
            v.extend_from_slice(p);
        }
        v
    }
    let cif_gns: Vec<u8> = (1..=12).collect();
    let qcif = vec![0x01, 0x03, 0x05];

    // 10 CIF pictures with freeze = 1 -> CIF LUT -> 50.
    let pics: Vec<Vec<u8>> = (0..10)
        .map(|_| picture(&cif_gns, 0x08))
        .collect();
    assert_eq!(probe_bytes(&stream(&pics)), 50);

    // The same GOBs with freeze = 0 -> QCIF LUT -> 0.
    let pics: Vec<Vec<u8>> = (0..10)
        .map(|_| picture(&cif_gns, 0x00))
        .collect();
    assert_eq!(probe_bytes(&stream(&pics)), 0);

    // QCIF GOBs with freeze = 1 -> CIF LUT -> 0.
    let pics: Vec<Vec<u8>> = (0..10)
        .map(|_| picture(&qcif, 0x08))
        .collect();
    assert_eq!(probe_bytes(&stream(&pics)), 0);

    // QCIF GOBs with freeze = 0 -> QCIF LUT -> 50.
    let pics: Vec<Vec<u8>> = (0..10)
        .map(|_| picture(&qcif, 0x00))
        .collect();
    assert_eq!(probe_bytes(&stream(&pics)), 50);
}

/// Hand-checked probe edge cases (expected values taken from the C oracle).
#[test]
fn probe_edge_cases() {
    let cases: &[(&[u8], i32)] = &[
        (&[], 0),
        (&[0x00], 0),
        (&[0x00, 0x00], 0),
        (&[0x00, 0x01], 0),
        (&[0x00, 0x01, 0x00], 0),
        (&[0x00, 0x01, 0x00, 0x00], 0),
        // A PSC at offset 0 is missed by the FFMAX(i-1,0) quirk.
        (&[0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x10, 0x00], 0),
        // ... but a leading filler byte makes it observable.
        (&[0xFF, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x10, 0x00], 0),
        // 0x00 0x00 0x10 is the non-byte-aligned PSC shape.
        (&[0xFF, 0x00, 0x00, 0x10, 0x00], 0),
        // Trailing zero padding must not be mistaken for a PSC.
        (&[0xFF, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00], 0),
    ];
    for (data, expected) in cases {
        assert_eq!(probe_bytes(data), *expected, "case {data:02x?}");
    }
}

#[derive(Debug, Default)]
struct RefPacket {
    index: usize,
    stream_index: i32,
    pos: i64,
    size: usize,
    flags: i32,
    data: Vec<u8>,
}

#[derive(Debug, Default)]
struct DemuxReference {
    nb_streams: i32,
    codec_type: i32,
    codec_id: i32,
    time_base: (i32, i32),
    avg_frame_rate: (i32, i32),
    pts_wrap_bits: i32,
    format_name: String,
    format_long_name: String,
    packets: Vec<RefPacket>,
}

fn parse_demux_reference(text: &str) -> DemuxReference {
    let mut r = DemuxReference::default();
    let mut cur: Option<RefPacket> = None;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("pkt ") {
            let mut it = rest.split_whitespace();
            let index: usize = it.next().unwrap().parse().unwrap();
            assert_eq!(it.next(), Some("stream"));
            let stream_index: i32 = it.next().unwrap().parse().unwrap();
            assert_eq!(it.next(), Some("pos"));
            let pos: i64 = it.next().unwrap().parse().unwrap();
            assert_eq!(it.next(), Some("size"));
            let size: usize = it.next().unwrap().parse().unwrap();
            assert_eq!(it.next(), Some("flags"));
            let flags: i32 = it.next().unwrap().parse().unwrap();
            cur = Some(RefPacket {
                index,
                stream_index,
                pos,
                size,
                flags,
                data: Vec::new(),
            });
        } else if let Some(hex) = line.strip_prefix("data ") {
            let pkt = cur.as_mut().expect("data before pkt");
            pkt.data = hex_to_bytes(hex);
            assert_eq!(pkt.data.len(), pkt.size);
            r.packets.push(std::mem::take(pkt));
            cur = None;
        } else if let Some(rest) = line.strip_prefix("end packets ") {
            let n: usize = rest.parse().unwrap();
            assert_eq!(r.packets.len(), n);
        } else if let Some((key, value)) = line.split_once(' ') {
            match key {
                "nb_streams" => r.nb_streams = value.parse().unwrap(),
                "codec_type" => r.codec_type = value.parse().unwrap(),
                "codec_id" => r.codec_id = value.parse().unwrap(),
                "time_base" => {
                    let (n, d) = value.split_once('/').unwrap();
                    r.time_base = (n.parse().unwrap(), d.parse().unwrap());
                }
                "avg_frame_rate" => {
                    let (n, d) = value.split_once('/').unwrap();
                    r.avg_frame_rate = (n.parse().unwrap(), d.parse().unwrap());
                }
                "pts_wrap_bits" => r.pts_wrap_bits = value.parse().unwrap(),
                "format_name" => r.format_name = value.to_string(),
                "format_long_name" => r.format_long_name = value.to_string(),
                _ => panic!("unknown reference key {key}"),
            }
        } else {
            panic!("malformed reference line {line:?}");
        }
    }
    r
}

/// Demux the three ffmpeg-generated streams and compare every
/// demuxer-owned field and packet byte with the real libavformat 9.1
/// h261 demuxer (parser disabled).
#[test]
fn demux_matches_c_oracle() {
    for name in ["qcif", "cif", "qcif_intra"] {
        let data = load(&format!("{FIXTURE_DIR}/{name}.h261"));
        let reference = parse_demux_reference(&load_text(&format!(
            "{FIXTURE_DIR}/demux_{name}.txt"
        )));

        let mut demux = H261Demuxer::new();
        assert_eq!(demux.probe(&data), 50, "{name}: probe");

        let mut ctx = AVFormatContext::new("x.h261");
        let mut io = MemoryIo::from_slice(&data);
        demux
            .read_header(&mut ctx, &mut io)
            .unwrap_or_else(|e| panic!("{name}: read_header {e}"));

        assert_eq!(ctx.streams.len() as i32, reference.nb_streams, "{name}");
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_type, reference.codec_type, "{name}");
        assert_eq!(st.codecpar.codec_id, reference.codec_id, "{name}");
        assert_eq!(
            (st.time_base.num, st.time_base.den),
            reference.time_base,
            "{name}"
        );
        assert_eq!(
            (st.avg_frame_rate.num, st.avg_frame_rate.den),
            reference.avg_frame_rate,
            "{name}"
        );
        assert_eq!(st.pts_wrap_bits, reference.pts_wrap_bits, "{name}");
        assert_eq!(ctx.format_name, reference.format_name, "{name}");
        assert_eq!(
            ctx.format_long_name,
            reference.format_long_name,
            "{name}"
        );

        let mut off = 0usize;
        for (n, want) in reference.packets.iter().enumerate() {
            assert_eq!(want.index, n, "{name}: reference packet index");
            let pkt = demux
                .read_packet(&mut ctx, &mut io)
                .unwrap_or_else(|e| panic!("{name}: packet {n}: {e}"));
            assert_eq!(pkt.pos, want.pos, "{name}: packet {n} pos");
            assert_eq!(pkt.stream_index, want.stream_index, "{name}: packet {n} stream");
            assert_eq!(pkt.flags, want.flags, "{name}: packet {n} flags");
            assert_eq!(pkt.size(), want.size, "{name}: packet {n} size");
            assert_eq!(pkt.data(), want.data, "{name}: packet {n} data");
            assert_eq!(off, want.pos as usize, "{name}: packet {n} offset");
            off += pkt.size();
        }
        assert_eq!(off, data.len(), "{name}: concatenation");
        assert_eq!(
            demux.read_packet(&mut ctx, &mut io).unwrap_err(),
            AVERROR_EOF,
            "{name}: EOF"
        );
    }
}

/// The private `raw_packet_size` and `framerate` options are modelled on
/// `FFRawVideoDemuxerContext`.
#[test]
fn demux_custom_options() {
    let data = load(&format!("{FIXTURE_DIR}/qcif.h261"));
    let mut demux = H261Demuxer {
        framerate: AVRational::new(30_000, 1001),
        raw_packet_size: 100,
    };
    let mut ctx = AVFormatContext::new("x.h261");
    let mut io = MemoryIo::from_slice(&data);
    demux.read_header(&mut ctx, &mut io).unwrap();
    assert_eq!(
        ctx.streams[0].avg_frame_rate,
        AVRational::new(30_000, 1001)
    );
    let mut off = 0usize;
    let mut chunks = 0usize;
    loop {
        match demux.read_packet(&mut ctx, &mut io) {
            Ok(pkt) => {
                assert_eq!(pkt.pos, off as i64);
                assert_eq!(pkt.size(), 100.min(data.len() - off));
                assert_eq!(pkt.data(), &data[off..off + pkt.size()]);
                off += pkt.size();
                chunks += 1;
            }
            Err(e) => {
                assert_eq!(e, AVERROR_EOF);
                break;
            }
        }
    }
    assert_eq!(off, data.len());
    assert_eq!(chunks, (data.len() + 99) / 100);
}

/// Empty input: the header still succeeds, the first read is EOF.
#[test]
fn demux_empty_input() {
    let mut demux = H261Demuxer::new();
    let mut ctx = AVFormatContext::new("x.h261");
    let mut io = MemoryIo::from_slice(&[]);
    demux.read_header(&mut ctx, &mut io).unwrap();
    assert_eq!(ctx.streams.len(), 1);
    assert_eq!(ctx.streams[0].codecpar.codec_id, AV_CODEC_ID_H261);
    assert_eq!(ctx.streams[0].codecpar.codec_type, AVMEDIA_TYPE_VIDEO);
    assert_eq!(
        demux.read_packet(&mut ctx, &mut io).unwrap_err(),
        AVERROR_EOF
    );
}

/// The demuxer never sets packet timestamps (AVFMT_NOTIMESTAMPS); only
/// pos/stream_index/size are owned by ff_raw_read_partial_packet.
#[test]
fn packets_have_no_timestamps() {
    let data = load(&format!("{FIXTURE_DIR}/qcif.h261"));
    let mut demux = H261Demuxer::new();
    let mut ctx = AVFormatContext::new("x.h261");
    let mut io = MemoryIo::from_slice(&data);
    demux.read_header(&mut ctx, &mut io).unwrap();
    let pkt = demux.read_packet(&mut ctx, &mut io).unwrap();
    assert_eq!(pkt.pts, rustmpeg_util::AV_NOPTS_VALUE);
    assert_eq!(pkt.dts, rustmpeg_util::AV_NOPTS_VALUE);
    assert_eq!(pkt.duration, 0);
    assert_eq!(pkt.time_base, AVRational::new(0, 1));
}
