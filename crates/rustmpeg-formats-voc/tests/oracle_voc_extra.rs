//! Extra differential oracle tests for the VOC demuxer/muxer extensions
//! (`FFmpeg` release/9.1), against the system `FFmpeg` 9.1 (Gyan full build).
//!
//! Feature 1 - demuxer `avpriv_set_pts_info`/seek fidelity:
//! - `avpriv_set_pts_info(st, 64, 1, sample_rate)` also sets
//!   `st.pts_wrap_bits = 64`; the demuxer now mirrors that.
//! - `voc_read_seek` passes its `flags` word to `av_index_search_timestamp`,
//!   so `AVSEEK_FLAG_BACKWARD` selects the last index entry at or before the
//!   timestamp instead of the first one at or after it. The local
//!   `InputFormat` trait only carries `by_bytes`, so
//!   [`VocDemuxer::read_seek_flags`] exposes the raw flags word; the trait
//!   method forwards `AVSEEK_FLAG_BYTE` when `by_bytes` is set (the index
//!   search ignores that bit, exactly like `tta_read_seek`).
//!
//! Feature 2 - muxer `init_muxer` codec-tag fidelity:
//! - a caller-provided `codec_tag` is kept when `validate_codec_tag()`
//!   accepts it and rejected with `AVERROR_INVALIDDATA` otherwise; a zero
//!   tag is still resolved from the VOC tag list.
//!
//! Fixtures under `tests/voc_extra` (hex, 16 bytes per line):
//! - `mulaw_mono`, `alaw_stereo`, `s16_4ch`, `u8_44k`: produced by system
//!   ffmpeg 9.1, e.g.
//!   `ffmpeg -f lavfi -i "sine=frequency=440:sample_rate=8000:duration=0.05" -c:a pcm_mulaw -f voc mulaw_8k_mono.voc`
//!   (`pcm_alaw -ac 2`, `pcm_s16le -ac 4`, `pcm_u8 -ar 44100`). They cover
//!   the mu-law tag, a-law stereo, multichannel block 9 data and the
//!   lossy block-1 rate quantization (44100 Hz -> rate byte 233 ->
//!   1000000/23 = 43478 Hz, which ffprobe reports as well).
//! - `sbpro3`, `sbpro2`, `adpcm_ct`: hand-assembled because no encoder
//!   exists for those decode-only codecs; each is a valid file for the
//!   upstream demuxer (verified with ffprobe 9.1: `adpcm_sbpro_3`,
//!   `adpcm_sbpro_2`, `adpcm_ct`).
//! - `extended_then_new`: hand-assembled block 8 followed by block 9; the
//!   extended block's rate/channels are local variables that block 9 never
//!   consumes, so the block 9 rate (16000) and channel count (2) win -
//!   ffprobe 9.1 agrees.
//! - `s8_unknown_tag`: `ffmpeg -f lavfi -i sine -c:a pcm_s8 -tag:a 0x1234
//!   -f voc` - a codec and tag that are both absent from
//!   `ff_voc_codec_tags`; `validate_codec_tag()` accepts that pair, so the
//!   file is written as block 9 with tag 0x1234.
//!
//! ffprobe 9.1 references are the `(size, pts, duration, pos)` tuples and
//! stream values below. `remux_hex` is the exact output of
//! `ffmpeg -i <fixture> -c copy -f voc` (the source hex when identical).
//! The `duration`/`bit_rate` ffprobe prints for streams come from
//! `avformat_find_stream_info`, which this crate does not implement; only
//! demuxer-set fields are asserted (see `oracle_voc.rs`).

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::{AVSEEK_FLAG_BACKWARD, AVSEEK_FLAG_BYTE, MemoryIo};
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_formats_voc::{
    VOC_MAGIC, VocDemuxer, VocMuxer, validate_codec_tag, voc_codec_get_tag,
};
use rustmpeg_util::{
    AV_NOPTS_VALUE, AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational, pkt_flag,
};

/// (size, pts, duration, pos)
type Pkt = (usize, i64, i64, i64);

struct Fixture {
    name: &'static str,
    hex: &'static str,
    remux_hex: &'static str,
    codec_id: i32,
    sample_rate: i32,
    channels: i32,
    bits: i32,
    bit_rate: i64,
    packets: &'static [Pkt],
}

const FIXTURES: &[Fixture] = &[
    Fixture {
        name: "mulaw_mono.voc",
        hex: "tests/voc_extra/mulaw_mono.voc.hex",
        remux_hex: "tests/voc_extra/mulaw_mono.voc.hex",
        codec_id: AV_CODEC_ID_PCM_MULAW,
        sample_rate: 8000,
        channels: 1,
        bits: 8,
        bit_rate: 64_000,
        packets: &[(400, 0, 400, 42)],
    },
    Fixture {
        name: "alaw_stereo.voc",
        hex: "tests/voc_extra/alaw_stereo.voc.hex",
        remux_hex: "tests/voc_extra/alaw_stereo.voc.hex",
        codec_id: AV_CODEC_ID_PCM_ALAW,
        sample_rate: 8000,
        channels: 2,
        bits: 8,
        bit_rate: 128_000,
        packets: &[(800, 0, 400, 42)],
    },
    Fixture {
        name: "s16_4ch.voc",
        hex: "tests/voc_extra/s16_4ch.voc.hex",
        remux_hex: "tests/voc_extra/s16_4ch.remux.hex",
        codec_id: AV_CODEC_ID_PCM_S16LE,
        sample_rate: 8000,
        channels: 4,
        bits: 16,
        bit_rate: 512_000,
        packets: &[(2048, 0, 256, 42), (1152, 256, 144, 2090)],
    },
    Fixture {
        name: "u8_44k.voc",
        hex: "tests/voc_extra/u8_44k.voc.hex",
        remux_hex: "tests/voc_extra/u8_44k.voc.hex",
        codec_id: AV_CODEC_ID_PCM_U8,
        sample_rate: 43_478,
        channels: 1,
        bits: 0,
        bit_rate: 0,
        packets: &[
            (1024, 0, 1024, 32),
            (1024, 1024, 1024, 1060),
            (157, 2048, 157, 2088),
        ],
    },
    Fixture {
        name: "sbpro3.voc",
        hex: "tests/voc_extra/sbpro3.voc.hex",
        remux_hex: "tests/voc_extra/sbpro3.remux.hex",
        codec_id: AV_CODEC_ID_ADPCM_SBPRO_3,
        sample_rate: 8000,
        channels: 1,
        bits: 0,
        bit_rate: 0,
        packets: &[(300, 0, 0, 32)],
    },
    Fixture {
        name: "sbpro2.voc",
        hex: "tests/voc_extra/sbpro2.voc.hex",
        remux_hex: "tests/voc_extra/sbpro2.remux.hex",
        codec_id: AV_CODEC_ID_ADPCM_SBPRO_2,
        sample_rate: 8000,
        channels: 1,
        bits: 0,
        bit_rate: 0,
        packets: &[(300, 0, 0, 32)],
    },
    Fixture {
        name: "adpcm_ct.voc",
        hex: "tests/voc_extra/adpcm_ct.voc.hex",
        remux_hex: "tests/voc_extra/adpcm_ct.remux.hex",
        codec_id: AV_CODEC_ID_ADPCM_CT,
        sample_rate: 8000,
        channels: 1,
        bits: 4,
        bit_rate: 32_000,
        packets: &[(300, 0, 600, 42)],
    },
    Fixture {
        name: "extended_then_new.voc",
        hex: "tests/voc_extra/extended_then_new.voc.hex",
        remux_hex: "tests/voc_extra/extended_then_new.remux.hex",
        codec_id: AV_CODEC_ID_PCM_S16LE,
        sample_rate: 16_000,
        channels: 2,
        bits: 16,
        bit_rate: 512_000,
        packets: &[(300, 0, 75, 50)],
    },
    Fixture {
        // Block 1 with rate byte 255 -> avpriv_set_pts_info(64, 1, 1000000):
        // the maximum block-1 sample rate. Hand-assembled and verified with
        // ffprobe 9.1 (pcm_u8, 1000000 Hz, time_base 1/1000000); the remux
        // is byte-identical.
        name: "rate_1m.voc",
        hex: "tests/voc_extra/rate_1m.voc.hex",
        remux_hex: "tests/voc_extra/rate_1m.voc.hex",
        codec_id: AV_CODEC_ID_PCM_U8,
        sample_rate: 1_000_000,
        channels: 1,
        bits: 0,
        bit_rate: 0,
        packets: &[(4, 0, 4, 32)],
    },
];

fn load_hex(path: &str) -> Vec<u8> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    text.split_whitespace()
        .map(|tok| u8::from_str_radix(tok, 16).unwrap_or_else(|e| panic!("{path}: {tok:?}: {e}")))
        .collect()
}

fn diff_report(name: &str, ours: &[u8], oracle: &[u8]) -> String {
    let at = ours
        .iter()
        .zip(oracle)
        .position(|(a, b)| a != b)
        .unwrap_or(ours.len().min(oracle.len()));
    format!(
        "{name} mux mismatch: len {} vs {}, first diff at {}: ours {:02x?} oracle {:02x?}",
        ours.len(),
        oracle.len(),
        at,
        &ours[at.saturating_sub(8)..(at + 8).min(ours.len())],
        &oracle[at.saturating_sub(8)..(at + 8).min(oracle.len())]
    )
}

/// Open a fixture and read every packet, returning the demuxed payloads.
fn demux_all(f: &Fixture) -> (VocDemuxer, AVFormatContext, MemoryIo, Vec<Vec<u8>>) {
    let data = load_hex(f.hex);
    let mut ctx = AVFormatContext::new(f.name);
    let mut io = MemoryIo::from_slice(&data);
    let mut demux = VocDemuxer::new();
    assert_eq!(demux.probe(&data), 100, "{} probe", f.name);
    demux
        .read_header(&mut ctx, &mut io)
        .unwrap_or_else(|e| panic!("{} header: {e}", f.name));
    assert_eq!(ctx.format_name, "voc", "{} format", f.name);
    assert!(ctx.streams.is_empty(), "{} lazy stream", f.name);

    let mut payloads = Vec::new();
    for (i, &(size, pts, duration, pos)) in f.packets.iter().enumerate() {
        let p = demux
            .read_packet(&mut ctx, &mut io)
            .unwrap_or_else(|e| panic!("{} pkt {i}: {e}", f.name));
        assert_eq!(p.data().len(), size, "{} pkt {i} size", f.name);
        assert_eq!(p.pts, pts, "{} pkt {i} pts", f.name);
        assert_eq!(p.dts, pts, "{} pkt {i} dts", f.name);
        assert_eq!(p.duration, duration, "{} pkt {i} duration", f.name);
        assert_eq!(p.pos, pos, "{} pkt {i} pos", f.name);
        assert_eq!(
            p.flags & pkt_flag::KEY,
            pkt_flag::KEY,
            "{} pkt {i} key",
            f.name
        );
        payloads.push(p.data().to_vec());
    }

    let st = &ctx.streams[0];
    assert_eq!(st.codecpar.codec_id, f.codec_id, "{} codec", f.name);
    assert_eq!(st.codecpar.sample_rate, f.sample_rate, "{} rate", f.name);
    assert_eq!(
        st.codecpar.ch_layout.nb_channels, f.channels,
        "{} ch",
        f.name
    );
    assert_eq!(st.codecpar.bits_per_coded_sample, f.bits, "{} bits", f.name);
    assert_eq!(st.codecpar.bit_rate, f.bit_rate, "{} br", f.name);
    assert_eq!(
        st.time_base,
        AVRational::new(1, f.sample_rate),
        "{} tb",
        f.name
    );
    // avpriv_set_pts_info(st, 64, ...) sets the wrap bits.
    assert_eq!(st.pts_wrap_bits, 64, "{} pts_wrap_bits", f.name);
    assert_eq!(st.start_time, 0, "{} start", f.name);
    assert_eq!(st.duration, AV_NOPTS_VALUE, "{} duration", f.name);

    assert_eq!(
        demux.read_packet(&mut ctx, &mut io).unwrap_err(),
        AVERROR_EOF,
        "{} eof",
        f.name
    );
    (demux, ctx, io, payloads)
}

fn check(f: &Fixture) {
    let (_demux, ctx, _io, payloads) = demux_all(f);

    // Re-mux and require the exact ffmpeg 9.1 remux bytes.
    let mut out = MemoryIo::new_writable();
    let mut mux = VocMuxer::new();
    let mut mctx = AVFormatContext::new("out.voc");
    mctx.new_stream().codecpar = ctx.streams[0].codecpar.clone();
    mux.write_header(&mut mctx, &mut out).unwrap();
    for p in &payloads {
        mux.write_packet(&mut mctx, &mut out, &AVPacket::new(p))
            .unwrap();
    }
    mux.write_trailer(&mut mctx, &mut out).unwrap();
    let bytes = out.into_bytes();
    let oracle = load_hex(f.remux_hex);
    assert_eq!(bytes, oracle, "{}", diff_report(f.name, &bytes, &oracle));
}

#[test]
fn oracle_voc_extra_mulaw_mono() {
    check(&FIXTURES[0]);
}

#[test]
fn oracle_voc_extra_alaw_stereo() {
    check(&FIXTURES[1]);
}

#[test]
fn oracle_voc_extra_s16_4ch() {
    check(&FIXTURES[2]);
}

#[test]
fn oracle_voc_extra_u8_44k_rate_quantization() {
    check(&FIXTURES[3]);
}

#[test]
fn oracle_voc_extra_sbpro3() {
    check(&FIXTURES[4]);
}

#[test]
fn oracle_voc_extra_sbpro2() {
    check(&FIXTURES[5]);
}

#[test]
fn oracle_voc_extra_adpcm_ct() {
    check(&FIXTURES[6]);
}

#[test]
fn oracle_voc_extra_extended_then_new() {
    check(&FIXTURES[7]);
}

#[test]
fn oracle_voc_extra_rate_1m_block1() {
    check(&FIXTURES[8]);
}

// ------------------------------------------------------------- seek flags

/// `u8_44k` has four index entries (0, 1024, 2048, 2205 in 1/43478 units).
#[test]
fn oracle_voc_extra_seek_backward_flag() {
    let f = &FIXTURES[3];
    let (mut demux, mut ctx, mut io, _) = demux_all(f);
    let entries: Vec<i64> = demux.index_entries().iter().map(|e| e.timestamp).collect();
    assert_eq!(entries, vec![0, 1024, 2048, 2205]);

    // flags == 0: first entry with timestamp >= 1500 -> 2048.
    demux.read_seek_flags(&mut ctx, &mut io, 1500, 0).unwrap();
    assert_eq!(demux.read_packet(&mut ctx, &mut io).unwrap().pts, 2048);

    // AVSEEK_FLAG_BACKWARD: last entry with timestamp <= 1500 -> 1024.
    demux
        .read_seek_flags(&mut ctx, &mut io, 1500, AVSEEK_FLAG_BACKWARD)
        .unwrap();
    assert_eq!(demux.read_packet(&mut ctx, &mut io).unwrap().pts, 1024);

    // The last entry can never be selected (upstream needs index < n-1),
    // with either flag.
    assert_eq!(
        demux
            .read_seek_flags(&mut ctx, &mut io, 2205, 0)
            .unwrap_err(),
        -1
    );
    assert_eq!(
        demux
            .read_seek_flags(&mut ctx, &mut io, 2205, AVSEEK_FLAG_BACKWARD)
            .unwrap_err(),
        -1
    );

    // Past the end: index == n -> -1; backward gives a == n-1 -> -1 too.
    assert_eq!(
        demux
            .read_seek_flags(&mut ctx, &mut io, 5000, 0)
            .unwrap_err(),
        -1
    );
    assert_eq!(
        demux
            .read_seek_flags(&mut ctx, &mut io, 5000, AVSEEK_FLAG_BACKWARD)
            .unwrap_err(),
        -1
    );

    // Before the first entry: forward clamps to entry 0, backward gives
    // a == -1 -> -1 (ff_index_search_timestamp returns -1 for m < 0).
    demux.read_seek_flags(&mut ctx, &mut io, -1, 0).unwrap();
    assert_eq!(demux.read_packet(&mut ctx, &mut io).unwrap().pts, 0);
    assert_eq!(
        demux
            .read_seek_flags(&mut ctx, &mut io, -1, AVSEEK_FLAG_BACKWARD)
            .unwrap_err(),
        -1
    );
}

/// The trait method has no flags word: it searches forward and hands
/// `by_bytes` through as `AVSEEK_FLAG_BYTE` (inert in the index search).
#[test]
fn oracle_voc_extra_seek_trait_by_bytes_is_forward() {
    let f = &FIXTURES[3];
    let (mut demux, mut ctx, mut io, _) = demux_all(f);
    demux.read_seek(&mut ctx, &mut io, 1500, true).unwrap();
    assert_eq!(demux.read_packet(&mut ctx, &mut io).unwrap().pts, 2048);

    // AVSEEK_FLAG_BYTE alone does not switch to backward search.
    demux
        .read_seek_flags(&mut ctx, &mut io, 1500, AVSEEK_FLAG_BYTE)
        .unwrap();
    assert_eq!(demux.read_packet(&mut ctx, &mut io).unwrap().pts, 2048);
}

// ---------------------------------------------------------- muxer tag rules

fn audio_par(codec_id: i32, tag: u32, rate: i32, ch: i32, bits: i32) -> AVFormatContext {
    let mut ctx = AVFormatContext::new("o.voc");
    let st = ctx.new_stream();
    st.codecpar = rustmpeg_codec_core::codec_par::AVCodecParameters::new(
        rustmpeg_codec_core::codec_id::AVMEDIA_TYPE_AUDIO,
        codec_id,
    );
    st.codecpar.codec_tag = tag;
    st.codecpar.sample_rate = rate;
    st.codecpar.ch_layout.nb_channels = ch;
    st.codecpar.bits_per_coded_sample = bits;
    ctx
}

/// Payload of the first block-9 sound block in a VOC file.
fn block9_payload(data: &[u8]) -> Vec<u8> {
    assert_eq!(&data[..VOC_MAGIC.len()], VOC_MAGIC);
    assert_eq!(data[26], 0x09, "expected a NEW_VOICE_DATA block");
    let len = u32::from_le_bytes([data[27], data[28], data[29], 0]) as usize;
    data[42..42 + (len - 12)].to_vec()
}

#[test]
fn oracle_voc_extra_mux_preset_tag_accepted() {
    // ffmpeg -i mulaw_mono.voc -c copy -tag:a 0x07 -f voc out.voc: exit 0.
    let f = &FIXTURES[0];
    let data = load_hex(f.hex);
    let payload = block9_payload(&data);
    let mut ctx = audio_par(AV_CODEC_ID_PCM_MULAW, 0x07, 8000, 1, 8);
    let mut out = MemoryIo::new_writable();
    let mut mux = VocMuxer::new();
    mux.write_header(&mut ctx, &mut out).unwrap();
    mux.write_packet(&mut ctx, &mut out, &AVPacket::new(&payload))
        .unwrap();
    mux.write_trailer(&mut ctx, &mut out).unwrap();
    assert_eq!(out.into_bytes(), data);
}

#[test]
fn oracle_voc_extra_mux_preset_tag_mismatch_rejected() {
    // ffmpeg -i s16_mono.voc -c copy -tag:a 0x05 -f voc:
    //   Tag [5][0][0][0] incompatible with output codec id '65536' ([4][0][0][0])
    //   Could not write header ... Invalid data found when processing input
    let mut ctx = audio_par(AV_CODEC_ID_PCM_S16LE, 0x05, 8000, 1, 16);
    let mut out = MemoryIo::new_writable();
    assert_eq!(
        VocMuxer::new()
            .write_header(&mut ctx, &mut out)
            .unwrap_err(),
        AVERROR_INVALIDDATA
    );
}

#[test]
fn oracle_voc_extra_mux_unknown_tag_for_known_codec_rejected() {
    // ffmpeg -i u8_mono.voc -c copy -tag:a 0x1234 -f voc:
    //   Could not write header ... Invalid data found when processing input
    // (id is in the table with another tag -> fail at normal strictness).
    let mut ctx = audio_par(AV_CODEC_ID_PCM_U8, 0x1234, 8000, 1, 0);
    let mut out = MemoryIo::new_writable();
    assert_eq!(
        VocMuxer::new()
            .write_header(&mut ctx, &mut out)
            .unwrap_err(),
        AVERROR_INVALIDDATA
    );
}

#[test]
fn oracle_voc_extra_mux_unknown_codec_and_tag() {
    // ffmpeg -f lavfi -i sine -c:a pcm_s8 -tag:a 0x1234 -f voc:
    // neither id nor tag is in the table, so init_muxer accepts the pair and
    // vocenc writes block 9 with tag 0x1234; byte-identical to the oracle.
    let data = load_hex("tests/voc_extra/s8_unknown_tag.voc.hex");
    let payload = block9_payload(&data);
    let mut ctx = audio_par(AV_CODEC_ID_PCM_S8, 0x1234, 8000, 1, 8);
    let mut out = MemoryIo::new_writable();
    let mut mux = VocMuxer::new();
    mux.write_header(&mut ctx, &mut out).unwrap();
    mux.write_packet(&mut ctx, &mut out, &AVPacket::new(&payload))
        .unwrap();
    mux.write_trailer(&mut ctx, &mut out).unwrap();
    assert_eq!(out.into_bytes(), data);
}

#[test]
fn oracle_voc_extra_validate_codec_tag_table() {
    assert!(validate_codec_tag(AV_CODEC_ID_PCM_S16LE, 0x04));
    assert!(validate_codec_tag(AV_CODEC_ID_ADPCM_CT, 0x0200));
    assert!(!validate_codec_tag(AV_CODEC_ID_PCM_S16LE, 0x05));
    assert!(!validate_codec_tag(AV_CODEC_ID_PCM_U8, 0x1234));
    // Neither codec nor tag in the table -> accepted.
    assert!(validate_codec_tag(AV_CODEC_ID_PCM_S8, 0x1234));
    // Tag 0 is "unset" upstream and is never validated.
    assert_eq!(voc_codec_get_tag(AV_CODEC_ID_PCM_S8), 0);
}
