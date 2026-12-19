//! Oracle differential for the literal `libavformat/pcm.c` port
//! (`ff_pcm_read_seek`), the AIFF demuxer's `read_seek` callback, against
//! FFmpeg 9.1.
//!
//! Fixtures under `tests/pcm_seek/` are real AIFF/AIFF-C files written by the
//! system ffmpeg 9.1 plus `ffprobe` 9.1 packet tables and stream parameters
//! (see `tests/pcm_seek/README.md` for the exact commands). Every packet the
//! demuxer returns is compared against ffprobe's table, and every seek target
//! is validated against the byte position `ff_pcm_read_seek()` computes from
//! the ffprobe-reported `bit_rate`/`block_align`/`sample_rate`.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::{AvioRead, MemoryIo};
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_formats_aiff::AiffDemuxer;
use rustmpeg_formats_aiff::pcm::{AVSEEK_FLAG_BACKWARD, ff_pcm_read_seek};
use rustmpeg_util::{AVERROR_EOF, AVPacket, AVRational};

const FIXTURES: &[&str] = &[
    "pcm_mono16.aiff",
    "pcm_stereo24.aiff",
    "adpcm_ima_qt.aifc",
    "pcm_stereo16le.aifc",
];

fn fixture_path(name: &str) -> String {
    format!("tests/pcm_seek/{name}")
}

#[derive(Debug, Clone)]
struct Probe {
    codec_name: String,
    codec_tag: u32,
    sample_rate: i32,
    channels: i32,
    bits_per_sample: i32,
    block_align: i32,
    bit_rate: i64,
    duration_ts: i64,
}

/// ffprobe prints a fourcc as text when printable, `[0][0][0][0]` otherwise.
fn parse_tag(s: &str) -> u32 {
    let b = s.as_bytes();
    if s.starts_with('[') || b.len() != 4 {
        return 0;
    }
    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

fn parse_probe(name: &str) -> Probe {
    let text = std::fs::read_to_string(format!("tests/pcm_seek/{name}.probe.txt")).unwrap();
    let mut p = Probe {
        codec_name: String::new(),
        codec_tag: 0,
        sample_rate: 0,
        channels: 0,
        bits_per_sample: 0,
        block_align: 0,
        bit_rate: 0,
        duration_ts: 0,
    };
    for line in text.lines() {
        let Some((k, v)) = line.split_once('=') else {
            continue;
        };
        match k {
            "codec_name" => p.codec_name = v.to_string(),
            "codec_tag_string" => p.codec_tag = parse_tag(v),
            "sample_rate" => p.sample_rate = v.parse().unwrap(),
            "channels" => p.channels = v.parse().unwrap(),
            "bits_per_sample" => p.bits_per_sample = v.parse().unwrap(),
            "block_align" => p.block_align = v.parse().unwrap(),
            "bit_rate" => p.bit_rate = v.parse().unwrap(),
            "duration_ts" => p.duration_ts = v.parse().unwrap(),
            other => panic!("unexpected probe key {other}"),
        }
    }
    p
}

#[derive(Debug, Clone, Copy)]
struct Row {
    pts: i64,
    duration: i64,
    size: usize,
    pos: i64,
}

fn parse_packets(name: &str) -> Vec<Row> {
    std::fs::read_to_string(format!("tests/pcm_seek/{name}.packets.csv"))
        .unwrap()
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let f: Vec<&str> = l.split(',').collect();
            assert_eq!(f.len(), 4, "bad csv line {l}");
            Row {
                pts: f[0].parse().unwrap(),
                duration: f[1].parse().unwrap(),
                size: f[2].parse().unwrap(),
                pos: f[3].parse().unwrap(),
            }
        })
        .collect()
}

fn codec_id_for(name: &str) -> i32 {
    match name {
        "pcm_s16be" => AV_CODEC_ID_PCM_S16BE,
        "pcm_s24be" => AV_CODEC_ID_PCM_S24BE,
        "pcm_s16le" => AV_CODEC_ID_PCM_S16LE,
        "adpcm_ima_qt" => AV_CODEC_ID_ADPCM_IMA_QT,
        other => panic!("unexpected codec {other}"),
    }
}

struct Demuxed {
    demux: AiffDemuxer,
    ctx: AVFormatContext,
    io: MemoryIo,
    packets: Vec<AVPacket>,
    /// Concatenated sound data (what a decoder would see).
    bytes: Vec<u8>,
}

fn open(name: &str) -> Demuxed {
    let data = std::fs::read(fixture_path(name)).unwrap();
    let mut demux = AiffDemuxer::new();
    let mut ctx = AVFormatContext::new(name);
    let mut io = MemoryIo::from_slice(&data);
    demux
        .read_header(&mut ctx, &mut io)
        .unwrap_or_else(|e| panic!("{name}: header {e}"));
    let mut packets = Vec::new();
    let mut bytes = Vec::new();
    loop {
        match demux.read_packet(&mut ctx, &mut io) {
            Ok(p) => {
                bytes.extend_from_slice(p.data());
                packets.push(p);
            }
            Err(AVERROR_EOF) => break,
            Err(e) => panic!("{name}: packet error {e}"),
        }
    }
    Demuxed {
        demux,
        ctx,
        io,
        packets,
        bytes,
    }
}

#[test]
fn oracle_pcm_header_and_packets() {
    for &name in FIXTURES {
        let probe = parse_probe(name);
        let rows = parse_packets(name);
        let d = open(name);
        let st = &d.ctx.streams[0];
        assert_eq!(
            st.codecpar.codec_id,
            codec_id_for(&probe.codec_name),
            "{name}"
        );
        assert_eq!(st.codecpar.codec_tag, probe.codec_tag, "{name}");
        assert_eq!(st.codecpar.sample_rate, probe.sample_rate, "{name}");
        assert_eq!(st.codecpar.ch_layout.nb_channels, probe.channels, "{name}");
        assert_eq!(
            st.codecpar.bits_per_coded_sample, probe.bits_per_sample,
            "{name}"
        );
        // ffprobe does not print block_align for these files; derive it from
        // the codec parameters (PCM: bits*channels/8, ima4: 34*channels).
        let expected_ba = if st.codecpar.codec_id == AV_CODEC_ID_ADPCM_IMA_QT {
            34 * probe.channels
        } else {
            probe.bits_per_sample * probe.channels / 8
        };
        assert_eq!(st.codecpar.block_align, expected_ba, "{name}");
        if probe.block_align > 0 {
            assert_eq!(st.codecpar.block_align, probe.block_align, "{name}");
        }
        assert_eq!(st.codecpar.bit_rate, probe.bit_rate, "{name}");
        assert_eq!(st.duration, probe.duration_ts, "{name}");
        assert_eq!(
            st.time_base,
            AVRational::new(1, probe.sample_rate),
            "{name}"
        );
        assert_eq!(st.start_time, 0, "{name}");

        assert_eq!(d.packets.len(), rows.len(), "{name} packet count");
        for (i, (p, r)) in d.packets.iter().zip(&rows).enumerate() {
            assert_eq!(p.pts, r.pts, "{name} packet {i} pts");
            assert_eq!(p.dts, r.pts, "{name} packet {i} dts");
            assert_eq!(p.duration, r.duration, "{name} packet {i} duration");
            assert_eq!(p.data().len(), r.size, "{name} packet {i} size");
            assert_eq!(p.pos, r.pos, "{name} packet {i} pos");
            assert_eq!(p.stream_index, 0, "{name} packet {i} stream");
        }
        let first = rows.first().unwrap();
        let last = rows.last().unwrap();
        assert_eq!(
            d.bytes.len() as i64,
            last.pos + last.size as i64 - first.pos,
            "{name} sound data size"
        );
    }
}

#[test]
fn oracle_pcm_seek_packet_boundaries() {
    for &name in FIXTURES {
        let rows = parse_packets(name);
        let mut d = open(name);
        let data_start = rows[0].pos;
        for (i, r) in rows.iter().enumerate() {
            d.demux
                .read_seek(&mut d.ctx, &mut d.io, r.pts, false)
                .unwrap_or_else(|e| panic!("{name}: seek to {} failed {e}", r.pts));
            let p = d
                .demux
                .read_packet(&mut d.ctx, &mut d.io)
                .unwrap_or_else(|e| panic!("{name}: read after seek {} failed {e}", r.pts));
            assert_eq!(p.pts, r.pts, "{name} seek {i} pts");
            assert_eq!(p.duration, r.duration, "{name} seek {i} duration");
            assert_eq!(p.pos, r.pos, "{name} seek {i} pos");
            assert_eq!(p.data().len(), r.size, "{name} seek {i} size");
            let rel = (r.pos - data_start) as usize;
            assert_eq!(
                p.data(),
                &d.bytes[rel..rel + r.size],
                "{name} seek {i} data"
            );
        }
    }
}

/// `ff_pcm_read_seek` rounds UP to the next block by default: a timestamp
/// one sample past a packet start lands on the next block (or next packet
/// boundary for block-based codecs).
#[test]
fn oracle_pcm_seek_non_boundary_rounds_up() {
    for &name in FIXTURES {
        let probe = parse_probe(name);
        let rows = parse_packets(name);
        let mut d = open(name);
        let data_start = rows[0].pos;
        let ba = i64::from(d.ctx.streams[0].codecpar.block_align);
        let byte_rate = probe.bit_rate >> 3;
        let sr = i64::from(probe.sample_rate);
        // Skip the last packet: rounding up may land exactly at data_end.
        for r in rows.iter().take(rows.len() - 1) {
            let ts = r.pts + 1;
            let num = i128::from(ts) * i128::from(byte_rate);
            let den = i128::from(sr) * i128::from(ba);
            let blocks = (num + den - 1) / den;
            let byte_pos = blocks * i128::from(ba);
            let expected_pts = byte_pos * i128::from(sr) / i128::from(byte_rate);
            d.demux.read_seek(&mut d.ctx, &mut d.io, ts, false).unwrap();
            let p = d.demux.read_packet(&mut d.ctx, &mut d.io).unwrap();
            assert_eq!(
                p.pos,
                data_start + byte_pos as i64,
                "{name}: ts {ts} position"
            );
            assert_eq!(p.pts, expected_pts as i64, "{name}: ts {ts} pts");
            assert!(p.pts >= r.pts + 1, "{name}: ts {ts} moved forward");
            let rel = byte_pos as usize;
            assert_eq!(
                p.data(),
                &d.bytes[rel..rel + p.data().len()],
                "{name}: ts {ts} data"
            );
        }
    }
}

/// Direct `ff_pcm_read_seek` calls with `AVSEEK_FLAG_BACKWARD`
/// (`AV_ROUND_DOWN`), plus the overflow guard.
#[test]
fn oracle_pcm_read_seek_backward_and_overflow() {
    for &name in FIXTURES {
        let probe = parse_probe(name);
        let rows = parse_packets(name);
        let mut d = open(name);
        let data_start = rows[0].pos;
        let ba = i64::from(d.ctx.streams[0].codecpar.block_align);
        let byte_rate = probe.bit_rate >> 3;
        let sr = i64::from(probe.sample_rate);
        for r in rows.iter().skip(1) {
            let ts = r.pts + 1;
            let num = i128::from(ts) * i128::from(byte_rate);
            let den = i128::from(sr) * i128::from(ba);
            let blocks = num / den; // floor
            let byte_pos = blocks * i128::from(ba);
            let expected_dts = byte_pos * i128::from(sr) / i128::from(byte_rate);
            let cur_dts = ff_pcm_read_seek(
                &mut d.ctx,
                &mut d.io,
                0,
                ts,
                AVSEEK_FLAG_BACKWARD,
                data_start,
            )
            .unwrap();
            assert_eq!(cur_dts, expected_dts as i64, "{name}: ts {ts}");
            assert_eq!(
                d.io.avio_tell(),
                data_start + byte_pos as i64,
                "{name}: ts {ts}"
            );
        }
        // timestamp * byte_rate overflow guard
        assert_eq!(
            ff_pcm_read_seek(&mut d.ctx, &mut d.io, 0, i64::MAX / 2, 0, data_start),
            Err(-1),
            "{name}: overflow guard"
        );
    }
}
