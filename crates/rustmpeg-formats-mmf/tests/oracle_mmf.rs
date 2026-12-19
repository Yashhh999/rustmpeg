//! Differential oracle tests against `FFmpeg` 9.1 (Gyan full build).
//!
//! Fixture bytes are embedded as hex under `tests/fixtures` and were produced
//! at dev time with:
//!
//! ```text
//! ffmpeg -f lavfi -i "sine=frequency=440:sample_rate=<rate>:duration=<d>" \
//!        -ac <ch> -c:a pcm_s16le in.wav
//! ffmpeg -i in.wav -c:a adpcm_yamaha [-strict -2] -f mmf out.mmf
//! ```
//!
//! `aspi_variant.mmf` is hand-assembled (the MMF muxer never writes `AspI`):
//! it inserts an `AspI` chunk before `Awa` in `mono8000_01.mmf` and fixes the
//! `ATR`/`MMMD` size fields; ffprobe 9.1 decodes it like the original with
//! `pos` shifted by 11. `mono8000_01_bitexact.mmf` comes from
//! `ffmpeg -i mono8000_01.mmf -c copy -fflags +bitexact -f mmf`.
//!
//! `fate_mmf.mmf` is upstream's own FATE vector for this muxer, reproduced
//! with the system ffmpeg 9.1:
//!
//! ```text
//! tests/audiogen asynth1.sw            # upstream tests/audiogen.c defaults
//! ffmpeg -auto_conversion_filters -flags +bitexact -idct simple \
//!        -sws_flags +accurate_rnd+bitexact -fflags +bitexact -threads 1 \
//!        -ar 44100 -f s16le -i asynth1.sw \
//!        -flags +bitexact -idct simple -sws_flags +accurate_rnd+bitexact \
//!        -fflags +bitexact -threads 1 -dct fastint -metadata title=lavftest \
//!        -t 1 -qscale 10 -f mmf fate_mmf.mmf
//! ```
//!
//! It matches `tests/ref/lavf/mmf` exactly: 22611 bytes, MD5
//! `643fadf7482f6d937ed75ec4f508e4f1`, decoded output CRC `0x8dea1388`. The
//! FATE command is bitexact (OPDA `VN:Lavf,`, header 83 bytes) and the
//! ADPCM-Yamaha encoder pads the 44100 samples to 45056 (six packets:
//! 4096x5 + 2048).
//!
//! The hand-assembled edge fixtures are derived from `mono8000_01.mmf`
//! (sizes fixed like `aspi_variant`):
//! - `multi_skip_head.mmf`: an extra `CNTI` + `OPDA` chunk after the first
//!   `CNTI` (two of each are skipped before `ATR`),
//! - `multi_skip_tail.mmf`: `Atsq` + `AspI` + `Atsq` before `Awa` (the wave
//!   skip loop runs three times),
//! - `trailing_chunk.mmf`: an `Mtsq` chunk after the `Awa` payload (ignored:
//!   packets stop at `data_end`),
//! - `awa_zero.mmf`: `Awa` size 0 (no packets),
//! - `awa_short.mmf`: `Awa` size 2 (one 2-byte packet),
//! - `awa_short_read.mmf`: `Awa` size 5000 but 1024 bytes present
//!   (`av_get_packet` flags the short read CORRUPT).
//!
//! `zero8000.mmf` is `ffmpeg -f lavfi -i anullsrc=r=8000:cl=mono -t 0 -c:a
//! adpcm_yamaha -f mmf` (header only, gatetime 0). `stereo_pipe.mmf` and
//! `bitexact_pipe.mmf` are the same encode written to `pipe:1` (stereo with
//! `-strict -2`; bitexact with `-fflags +bitexact` after `-i`): `Awa` keeps
//! the `0xffffffff` placeholder and the short final read is CORRUPT.
//!
//! Expected stream/packet values below are ffprobe 9.1 output for those
//! files. At dev time `ffmpeg -i fixture -c copy [-strict -2] -f mmf out.mmf`
//! reproduced every fixture byte-for-byte (`piped8000_15.mmf` remuxes to
//! `seekable8000_15.mmf`), so the mux assertions compare our output against
//! the embedded oracle bytes directly. `piped8000_15.mmf` is the same encode
//! written to a pipe (`-f mmf pipe:1`): `mmf_write_trailer` patches nothing
//! there, and the final short packet is flagged `AV_PKT_FLAG_CORRUPT` by
//! `av_get_packet`. Re-muxing it to a seekable output reproduces
//! `seekable8000_15.mmf`.
//!
//! Stream `start_time`/`duration` are `AV_NOPTS_VALUE`: `mmf_read_header`
//! never sets them (ffprobe's `duration_ts` comes from
//! `avformat_find_stream_info`, which is outside this crate).

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_format_core::avio::{MemoryIo, AVIO_SEEKABLE_NORMAL};
use rustmpeg_format_core::context::{flags, AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_formats_mmf::{
    layout_masks, MmfDemuxer, MmfMuxer, FF_COMPLIANCE_EXPERIMENTAL,
};
use rustmpeg_util::{
    pkt_flag, AVPacket, AVRational, AV_NOPTS_VALUE, AVERROR_EOF,
};

/// `(size, pts, duration, pos, flags)`.
type Pkt = (usize, i64, i64, i64, i32);

struct Fixture {
    name: &'static str,
    hex: &'static str,
    /// Oracle bytes for the re-muxed output (usually the fixture itself).
    remux_hex: &'static str,
    /// Stereo muxing needs `-strict -2` / `FF_COMPLIANCE_EXPERIMENTAL`.
    strict: bool,
    bitexact: bool,
    /// Whether the output models a seekable file (`AVIO_SEEKABLE_NORMAL`)
    /// rather than a pipe; `mmf_write_trailer` patches only the former.
    seekable: bool,
    sample_rate: i32,
    channels: i32,
    bit_rate: i64,
    packets: &'static [Pkt],
}

const KEY: i32 = pkt_flag::KEY;
const KEY_CORRUPT: i32 = pkt_flag::KEY | pkt_flag::CORRUPT;

const FIXTURES: &[Fixture] = &[
    Fixture {
        name: "mono8000_01.mmf",
        hex: "tests/fixtures/mono8000_01.mmf.hex",
        remux_hex: "tests/fixtures/mono8000_01.mmf.hex",
        strict: false,
        bitexact: false,
        seekable: true,
        sample_rate: 8000,
        channels: 1,
        bit_rate: 32000,
        packets: &[(1024, 0, 2048, 92, KEY)],
    },
    Fixture {
        name: "mono8000_2s.mmf",
        hex: "tests/fixtures/mono8000_2s.mmf.hex",
        remux_hex: "tests/fixtures/mono8000_2s.mmf.hex",
        strict: false,
        bitexact: false,
        seekable: true,
        sample_rate: 8000,
        channels: 1,
        bit_rate: 32000,
        packets: &[
            (4096, 0, 8192, 92, KEY),
            (4096, 8192, 8192, 4188, KEY),
        ],
    },
    Fixture {
        name: "mono8000_25s.mmf",
        hex: "tests/fixtures/mono8000_25s.mmf.hex",
        remux_hex: "tests/fixtures/mono8000_25s.mmf.hex",
        strict: false,
        bitexact: false,
        seekable: true,
        sample_rate: 8000,
        channels: 1,
        bit_rate: 32000,
        packets: &[
            (4096, 0, 8192, 92, KEY),
            (4096, 8192, 8192, 4188, KEY),
            (2048, 16384, 4096, 8284, KEY),
        ],
    },
    Fixture {
        name: "stereo8000_01.mmf",
        hex: "tests/fixtures/stereo8000_01.mmf.hex",
        remux_hex: "tests/fixtures/stereo8000_01.mmf.hex",
        strict: true,
        bitexact: false,
        seekable: true,
        sample_rate: 8000,
        channels: 2,
        bit_rate: 32000,
        packets: &[(1024, 0, 1024, 92, KEY)],
    },
    Fixture {
        name: "mono44100_01.mmf",
        hex: "tests/fixtures/mono44100_01.mmf.hex",
        remux_hex: "tests/fixtures/mono44100_01.mmf.hex",
        strict: false,
        bitexact: false,
        seekable: true,
        sample_rate: 44100,
        channels: 1,
        bit_rate: 176_400,
        packets: &[(3072, 0, 6144, 92, KEY)],
    },
    Fixture {
        name: "mono11025_02.mmf",
        hex: "tests/fixtures/mono11025_02.mmf.hex",
        remux_hex: "tests/fixtures/mono11025_02.mmf.hex",
        strict: false,
        bitexact: false,
        seekable: true,
        sample_rate: 11025,
        channels: 1,
        bit_rate: 44100,
        packets: &[(2048, 0, 4096, 92, KEY)],
    },
    Fixture {
        name: "aspi_variant.mmf",
        hex: "tests/fixtures/aspi_variant.mmf.hex",
        // Hand-assembled input: re-muxing drops the AspI chunk, yielding the
        // canonical file.
        remux_hex: "tests/fixtures/mono8000_01.mmf.hex",
        strict: false,
        bitexact: false,
        seekable: true,
        sample_rate: 8000,
        channels: 1,
        bit_rate: 32000,
        packets: &[(1024, 0, 2048, 103, KEY)],
    },
    Fixture {
        name: "mono8000_01_bitexact.mmf",
        hex: "tests/fixtures/mono8000_01_bitexact.mmf.hex",
        remux_hex: "tests/fixtures/mono8000_01_bitexact.mmf.hex",
        strict: false,
        bitexact: true,
        seekable: true,
        sample_rate: 8000,
        channels: 1,
        bit_rate: 32000,
        packets: &[(1024, 0, 2048, 83, KEY)],
    },
    Fixture {
        name: "mono4000_05.mmf",
        hex: "tests/fixtures/mono4000_05.mmf.hex",
        remux_hex: "tests/fixtures/mono4000_05.mmf.hex",
        strict: false,
        bitexact: false,
        seekable: true,
        sample_rate: 4000,
        channels: 1,
        bit_rate: 16000,
        packets: &[(1024, 0, 2048, 92, KEY)],
    },
    Fixture {
        name: "mono22050_05.mmf",
        hex: "tests/fixtures/mono22050_05.mmf.hex",
        remux_hex: "tests/fixtures/mono22050_05.mmf.hex",
        strict: false,
        bitexact: false,
        seekable: true,
        sample_rate: 22050,
        channels: 1,
        bit_rate: 88200,
        packets: &[
            (4096, 0, 8192, 92, KEY),
            (2048, 8192, 4096, 4188, KEY),
        ],
    },
    Fixture {
        // The same encode written to a pipe: avio is not seekable, so
        // mmf_write_trailer patches nothing (the Awa size stays
        // 0xffffffff) and the final short packet is flagged CORRUPT by
        // av_get_packet.
        name: "piped8000_15.mmf (non-seekable)",
        hex: "tests/fixtures/piped8000_15.mmf.hex",
        remux_hex: "tests/fixtures/piped8000_15.mmf.hex",
        strict: false,
        bitexact: false,
        seekable: false,
        sample_rate: 8000,
        channels: 1,
        bit_rate: 32000,
        packets: &[
            (4096, 0, 8192, 92, KEY),
            (2048, 8192, 4096, 4188, KEY_CORRUPT),
        ],
    },
    Fixture {
        // The same piped input re-muxed to a seekable output: the trailer
        // patches restore the canonical file produced by ffmpeg.
        name: "piped8000_15.mmf (re-muxed seekable)",
        hex: "tests/fixtures/piped8000_15.mmf.hex",
        remux_hex: "tests/fixtures/seekable8000_15.mmf.hex",
        strict: false,
        bitexact: false,
        seekable: true,
        sample_rate: 8000,
        channels: 1,
        bit_rate: 32000,
        packets: &[
            (4096, 0, 8192, 92, KEY),
            (2048, 8192, 4096, 4188, KEY_CORRUPT),
        ],
    },
    Fixture {
        // Upstream FATE vector (tests/ref/lavf/mmf), bitexact 44100 Hz mono.
        name: "fate_mmf.mmf",
        hex: "tests/fixtures/fate_mmf.mmf.hex",
        remux_hex: "tests/fixtures/fate_mmf.mmf.hex",
        strict: false,
        bitexact: true,
        seekable: true,
        sample_rate: 44100,
        channels: 1,
        bit_rate: 176_400,
        packets: &[
            (4096, 0, 8192, 83, KEY),
            (4096, 8192, 8192, 4179, KEY),
            (4096, 16384, 8192, 8275, KEY),
            (4096, 24576, 8192, 12371, KEY),
            (4096, 32768, 8192, 16467, KEY),
            (2048, 40960, 4096, 20563, KEY),
        ],
    },
    Fixture {
        // Zero audio packets: Awa size 0, Atsq gatetime 0.
        name: "zero8000.mmf",
        hex: "tests/fixtures/zero8000.mmf.hex",
        remux_hex: "tests/fixtures/zero8000.mmf.hex",
        strict: false,
        bitexact: false,
        seekable: true,
        sample_rate: 8000,
        channels: 1,
        bit_rate: 32000,
        packets: &[],
    },
    Fixture {
        // Extra CNTI + OPDA chunks before ATR: pos shifts by 25.
        name: "multi_skip_head.mmf",
        hex: "tests/fixtures/multi_skip_head.mmf.hex",
        remux_hex: "tests/fixtures/mono8000_01.mmf.hex",
        strict: false,
        bitexact: false,
        seekable: true,
        sample_rate: 8000,
        channels: 1,
        bit_rate: 32000,
        packets: &[(1024, 0, 2048, 117, KEY)],
    },
    Fixture {
        // Atsq + AspI + Atsq before Awa: pos shifts by 59.
        name: "multi_skip_tail.mmf",
        hex: "tests/fixtures/multi_skip_tail.mmf.hex",
        remux_hex: "tests/fixtures/mono8000_01.mmf.hex",
        strict: false,
        bitexact: false,
        seekable: true,
        sample_rate: 8000,
        channels: 1,
        bit_rate: 32000,
        packets: &[(1024, 0, 2048, 151, KEY)],
    },
    Fixture {
        // Mtsq chunk after the Awa payload: not read as audio (data_end).
        name: "trailing_chunk.mmf",
        hex: "tests/fixtures/trailing_chunk.mmf.hex",
        remux_hex: "tests/fixtures/mono8000_01.mmf.hex",
        strict: false,
        bitexact: false,
        seekable: true,
        sample_rate: 8000,
        channels: 1,
        bit_rate: 32000,
        packets: &[(1024, 0, 2048, 92, KEY)],
    },
    Fixture {
        // Awa size 0 despite 1024 payload bytes: no packets.
        name: "awa_zero.mmf",
        hex: "tests/fixtures/awa_zero.mmf.hex",
        remux_hex: "tests/fixtures/zero8000.mmf.hex",
        strict: false,
        bitexact: false,
        seekable: true,
        sample_rate: 8000,
        channels: 1,
        bit_rate: 32000,
        packets: &[],
    },
    Fixture {
        // Awa size 2: one 2-byte packet, duration 4.
        name: "awa_short.mmf",
        hex: "tests/fixtures/awa_short.mmf.hex",
        remux_hex: "tests/fixtures/awa_short_remux.mmf.hex",
        strict: false,
        bitexact: false,
        seekable: true,
        sample_rate: 8000,
        channels: 1,
        bit_rate: 32000,
        packets: &[(2, 0, 4, 92, KEY)],
    },
    Fixture {
        // Awa claims 5000 bytes, 1024 present: short read -> CORRUPT.
        name: "awa_short_read.mmf",
        hex: "tests/fixtures/awa_short_read.mmf.hex",
        remux_hex: "tests/fixtures/mono8000_01.mmf.hex",
        strict: false,
        bitexact: false,
        seekable: true,
        sample_rate: 8000,
        channels: 1,
        bit_rate: 32000,
        packets: &[(1024, 0, 2048, 92, KEY_CORRUPT)],
    },
    Fixture {
        // Stereo written to a pipe (-strict -2): Awa size placeholder and
        // Atsq zeros stay.
        name: "stereo_pipe.mmf (non-seekable)",
        hex: "tests/fixtures/stereo_pipe.mmf.hex",
        remux_hex: "tests/fixtures/stereo_pipe.mmf.hex",
        strict: true,
        bitexact: false,
        seekable: false,
        sample_rate: 8000,
        channels: 2,
        bit_rate: 32000,
        packets: &[(4096, 0, 4096, 92, KEY)],
    },
    Fixture {
        // Bitexact written to a pipe: header 83 bytes, one 2048-byte packet
        // requested as 4096 -> CORRUPT.
        name: "bitexact_pipe.mmf (non-seekable)",
        hex: "tests/fixtures/bitexact_pipe.mmf.hex",
        remux_hex: "tests/fixtures/bitexact_pipe.mmf.hex",
        strict: false,
        bitexact: true,
        seekable: false,
        sample_rate: 8000,
        channels: 1,
        bit_rate: 32000,
        packets: &[(2048, 0, 4096, 83, KEY_CORRUPT)],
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

fn layout(channels: i32) -> rustmpeg_codec_core::codec_par::ChannelLayout {
    match channels {
        1 => rustmpeg_codec_core::codec_par::ChannelLayout {
            mask: layout_masks::MONO,
            nb_channels: 1,
        },
        2 => rustmpeg_codec_core::codec_par::ChannelLayout {
            mask: layout_masks::STEREO,
            nb_channels: 2,
        },
        n => rustmpeg_codec_core::codec_par::ChannelLayout {
            mask: 0,
            nb_channels: n,
        },
    }
}

fn mux_fixture(f: &Fixture, packets: &[Vec<u8>], seekable_trailer: bool) -> Vec<u8> {
    let mut out = MemoryIo::new_writable();
    let mut mux = MmfMuxer::new();
    if f.strict {
        mux.strict_std_compliance = FF_COMPLIANCE_EXPERIMENTAL;
    }
    mux.pb_seekable = if f.seekable { AVIO_SEEKABLE_NORMAL } else { 0 };
    let mut mctx = AVFormatContext::new("out.mmf");
    if f.bitexact {
        mctx.flags |= flags::BITEXACT;
    }
    {
        let st = mctx.new_stream();
        st.codecpar = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_ADPCM_YAMAHA);
        st.codecpar.sample_rate = f.sample_rate;
        st.codecpar.ch_layout = layout(f.channels);
    }
    mux.write_header(&mut mctx, &mut out)
        .unwrap_or_else(|e| panic!("{} mux header: {e}", f.name));
    for p in packets {
        mux.write_packet(&mut mctx, &mut out, &AVPacket::new(p))
            .unwrap_or_else(|e| panic!("{} mux pkt: {e}", f.name));
    }
    if seekable_trailer {
        // Literal mmf_write_trailer: avio_seek back over the header.
        mux.write_trailer_seekable(&mut mctx, &mut out)
            .unwrap_or_else(|e| panic!("{} seekable trailer: {e}", f.name));
        out.into_bytes()
    } else {
        // Forward-only output: the caller applies the trailer patches.
        mux.write_trailer(&mut mctx, &mut out).unwrap();
        let mut bytes = out.into_bytes();
        mux.patch(&mut bytes);
        bytes
    }
}

fn check(f: &Fixture) {
    let data = load_hex(f.hex);
    let mut ctx = AVFormatContext::new(f.name);
    let mut io = MemoryIo::from_slice(&data);
    let mut demux = MmfDemuxer::new();

    assert_eq!(demux.probe(&data), 100, "{} probe", f.name);
    demux
        .read_header(&mut ctx, &mut io)
        .unwrap_or_else(|e| panic!("{} header: {e}", f.name));

    let st = &ctx.streams[0];
    assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_ADPCM_YAMAHA, "{} codec", f.name);
    assert_eq!(st.codecpar.codec_tag, 0, "{} tag", f.name);
    assert_eq!(st.codecpar.sample_rate, f.sample_rate, "{} rate", f.name);
    assert_eq!(st.codecpar.ch_layout.nb_channels, f.channels, "{} ch", f.name);
    assert_eq!(st.codecpar.ch_layout, layout(f.channels), "{} layout", f.name);
    assert_eq!(st.codecpar.bits_per_coded_sample, 4, "{} bits", f.name);
    assert_eq!(st.codecpar.block_align, 0, "{} ba", f.name);
    assert_eq!(st.codecpar.bit_rate, f.bit_rate, "{} br", f.name);
    assert_eq!(st.time_base, AVRational::new(1, f.sample_rate), "{} tb", f.name);
    assert_eq!(st.start_time, AV_NOPTS_VALUE, "{} start", f.name);
    assert_eq!(st.duration, AV_NOPTS_VALUE, "{} duration", f.name);
    assert_eq!(st.metadata.len(), 0, "{} metadata", f.name);

    // Packet-by-packet parity with ffprobe.
    let tb = ctx.streams[0].time_base;
    let mut packets: Vec<Vec<u8>> = Vec::new();
    for (i, &(size, pts, duration, pos, pflags)) in f.packets.iter().enumerate() {
        let p = demux
            .read_packet(&mut ctx, &mut io)
            .unwrap_or_else(|e| panic!("{} pkt {i}: {e}", f.name));
        assert_eq!(p.data().len(), size, "{} pkt {i} size", f.name);
        assert_eq!(p.pts, pts, "{} pkt {i} pts", f.name);
        assert_eq!(p.dts, pts, "{} pkt {i} dts", f.name);
        assert_eq!(p.duration, duration, "{} pkt {i} duration", f.name);
        assert_eq!(p.pos, pos, "{} pkt {i} pos", f.name);
        assert_eq!(p.stream_index, 0, "{} pkt {i} stream", f.name);
        assert_eq!(p.flags, pflags, "{} pkt {i} flags", f.name);
        assert_eq!(p.time_base, tb, "{} pkt {i} tb", f.name);
        packets.push(p.data().to_vec());
    }
    assert_eq!(
        demux.read_packet(&mut ctx, &mut io).unwrap_err(),
        AVERROR_EOF,
        "{} eof",
        f.name
    );

    // Re-mux and require byte-identical output to the oracle, through both
    // the forward-only `patch` path and the literal seekable trailer.
    let oracle = load_hex(f.remux_hex);
    let bytes = mux_fixture(f, &packets, false);
    assert_eq!(bytes, oracle, "{}", diff_report(f.name, &bytes, &oracle));
    let seekable = mux_fixture(f, &packets, true);
    assert_eq!(
        seekable,
        oracle,
        "{} (write_trailer_seekable)",
        diff_report(f.name, &seekable, &oracle)
    );
}

#[test]
fn oracle_mmf_mono8000() {
    check(&FIXTURES[0]);
}

#[test]
fn oracle_mmf_multipacket() {
    check(&FIXTURES[1]);
}

#[test]
fn oracle_mmf_multipacket_tail_and_varlength() {
    check(&FIXTURES[2]);
}

#[test]
fn oracle_mmf_stereo() {
    check(&FIXTURES[3]);
}

#[test]
fn oracle_mmf_44100() {
    check(&FIXTURES[4]);
}

#[test]
fn oracle_mmf_11025() {
    check(&FIXTURES[5]);
}

#[test]
fn oracle_mmf_aspi_skipped_chunk() {
    check(&FIXTURES[6]);
}

#[test]
fn oracle_mmf_bitexact_version() {
    check(&FIXTURES[7]);
}

#[test]
fn oracle_mmf_4000() {
    check(&FIXTURES[8]);
}

#[test]
fn oracle_mmf_22050() {
    check(&FIXTURES[9]);
}

#[test]
fn oracle_mmf_pipe_nonseekable() {
    check(&FIXTURES[10]);
}

#[test]
fn oracle_mmf_pipe_remux_seekable() {
    check(&FIXTURES[11]);
}

#[test]
fn oracle_mmf_fate_reference() {
    // Upstream tests/ref/lavf/mmf: 22611 bytes, md5 643fadf7...
    check(&FIXTURES[12]);
}

#[test]
fn oracle_mmf_zero_packets() {
    check(&FIXTURES[13]);
}

#[test]
fn oracle_mmf_multi_skip_head_chunks() {
    check(&FIXTURES[14]);
}

#[test]
fn oracle_mmf_multi_skip_tail_chunks() {
    check(&FIXTURES[15]);
}

#[test]
fn oracle_mmf_trailing_chunk_ignored() {
    check(&FIXTURES[16]);
}

#[test]
fn oracle_mmf_awa_zero_size() {
    check(&FIXTURES[17]);
}

#[test]
fn oracle_mmf_awa_short_size() {
    check(&FIXTURES[18]);
}

#[test]
fn oracle_mmf_awa_short_read_corrupt() {
    check(&FIXTURES[19]);
}

#[test]
fn oracle_mmf_stereo_pipe() {
    check(&FIXTURES[20]);
}

#[test]
fn oracle_mmf_bitexact_pipe() {
    check(&FIXTURES[21]);
}
