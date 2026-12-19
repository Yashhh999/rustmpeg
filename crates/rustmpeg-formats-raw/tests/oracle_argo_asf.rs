//! Differential oracle test against FFmpeg 9.1 (Gyan full build) for the
//! Argonaut Games ASF demuxer and muxer ported from release/9.1
//! (`libavformat/argo_asf.c`, `ff_argo_asf_demuxer` / `ff_argo_asf_muxer`).
//!
//! Fixture bytes are embedded as hex under `tests/argo_asf/`; the matching
//! `*.ffprobe.txt` files are real ffprobe 9.1 output (`ffprobe -f argo_asf
//! -show_format -show_streams -show_packets`) captured by `gen_fixtures.py`.
//!
//! Five fixtures were produced by the FFmpeg 9.1 argo_asf muxer itself
//! (`ffmpeg -c:a adpcm_argo -f argo_asf`) from PCM WAV inputs. The mux test
//! demuxes each one, re-muxes its packets and requires the output to be
//! byte-identical to the embedded file - including the `num_blocks` field
//! patched in the trailer and the embedded name.
//!
//! Packet `dts` is interpolated by `compute_pkt_fields()` (the demuxer sets
//! only `pts`), so the raw value is asserted as `AV_NOPTS_VALUE`.

mod common;

use common::{Reference, load_hex};
use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_ADPCM_ARGO, AVMEDIA_TYPE_AUDIO};
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_formats_raw::{ArgoAsfDemuxer, ArgoAsfMuxer};
use rustmpeg_util::opt::av_dict_set;
use rustmpeg_util::samplefmt::AV_SAMPLE_FMT_S16P;
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, AV_NOPTS_VALUE};

struct Fixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    probe: i32,
    header_error: Option<i32>,
    end: i32,
}

const FIXTURES: &[Fixture] = &[
    Fixture {
        name: "asf_mono",
        input: "tests/argo_asf/asf_mono.asf.hex",
        reference: "tests/argo_asf/asf_mono.asf.ffprobe.txt",
        probe: 51,
        header_error: None,
        end: AVERROR_EOF,
    },
    Fixture {
        name: "asf_stereo",
        input: "tests/argo_asf/asf_stereo.asf.hex",
        reference: "tests/argo_asf/asf_stereo.asf.ffprobe.txt",
        probe: 51,
        header_error: None,
        end: AVERROR_EOF,
    },
    Fixture {
        name: "asf_v11",
        input: "tests/argo_asf/asf_v11.asf.hex",
        reference: "tests/argo_asf/asf_v11.asf.ffprobe.txt",
        probe: 51,
        header_error: None,
        end: AVERROR_EOF,
    },
    Fixture {
        name: "asf_named",
        input: "tests/argo_asf/asf_named.asf.hex",
        reference: "tests/argo_asf/asf_named.asf.ffprobe.txt",
        probe: 51,
        header_error: None,
        end: AVERROR_EOF,
    },
    Fixture {
        name: "asf_title",
        input: "tests/argo_asf/asf_title.asf.hex",
        reference: "tests/argo_asf/asf_title.asf.ffprobe.txt",
        probe: 51,
        header_error: None,
        end: AVERROR_EOF,
    },
    Fixture {
        name: "asf_bad_samples",
        input: "tests/argo_asf/asf_bad_samples.asf.hex",
        reference: "tests/argo_asf/asf_bad_samples.asf.ffprobe.txt",
        probe: 51,
        header_error: Some(AVERROR_INVALIDDATA),
        end: AVERROR_EOF,
    },
    Fixture {
        name: "asf_bad_flags",
        input: "tests/argo_asf/asf_bad_flags.asf.hex",
        reference: "tests/argo_asf/asf_bad_flags.asf.ffprobe.txt",
        probe: 51,
        header_error: Some(AVERROR_PATCHWELCOME),
        end: AVERROR_EOF,
    },
    Fixture {
        name: "asf_multi_chunk",
        input: "tests/argo_asf/asf_multi_chunk.asf.hex",
        reference: "tests/argo_asf/asf_multi_chunk.asf.ffprobe.txt",
        probe: 51,
        header_error: Some(AVERROR_INVALIDDATA),
        end: AVERROR_EOF,
    },
    Fixture {
        name: "asf_bad_offset",
        input: "tests/argo_asf/asf_bad_offset.asf.hex",
        reference: "tests/argo_asf/asf_bad_offset.asf.ffprobe.txt",
        probe: 51,
        header_error: Some(AVERROR_INVALIDDATA),
        end: AVERROR_EOF,
    },
    Fixture {
        name: "asf_truncated",
        input: "tests/argo_asf/asf_truncated.asf.hex",
        reference: "tests/argo_asf/asf_truncated.asf.ffprobe.txt",
        probe: 51,
        header_error: None,
        end: AVERROR_EOF,
    },
    Fixture {
        name: "asf_short_header",
        input: "tests/argo_asf/asf_short_header.asf.hex",
        reference: "tests/argo_asf/asf_short_header.asf.ffprobe.txt",
        probe: 51,
        header_error: Some(AVERROR_INVALIDDATA),
        end: AVERROR_EOF,
    },
    Fixture {
        name: "asf_probe_unknown",
        input: "tests/argo_asf/asf_probe_unknown.asf.hex",
        reference: "tests/argo_asf/asf_probe_unknown.asf.ffprobe.txt",
        probe: 25,
        header_error: None,
        end: AVERROR_EOF,
    },
    Fixture {
        name: "asf_probe_none",
        input: "tests/argo_asf/asf_probe_none.asf.hex",
        reference: "tests/argo_asf/asf_probe_none.asf.ffprobe.txt",
        probe: 0,
        header_error: Some(AVERROR_INVALIDDATA),
        end: AVERROR_EOF,
    },
];

/// Demux a fixture into (stream codecpar, packets, metadata title).
fn demux_all(
    name: &str,
    data: &[u8],
) -> (
    rustmpeg_codec_core::codec_par::AVCodecParameters,
    Vec<rustmpeg_util::AVPacket>,
    Option<String>,
) {
    let mut demux = ArgoAsfDemuxer::new();
    let mut ctx = AVFormatContext::new(name);
    let mut io = MemoryIo::from_slice(data);
    demux
        .read_header(&mut ctx, &mut io)
        .unwrap_or_else(|e| panic!("{name}: header error {e}"));
    let mut packets = Vec::new();
    loop {
        match demux.read_packet(&mut ctx, &mut io) {
            Ok(p) => packets.push(p),
            Err(e) if e == AVERROR_EOF => break,
            Err(e) => panic!("{name}: packet error {e}"),
        }
    }
    let title = ctx
        .metadata
        .as_ref()
        .and_then(|d| d.get("title", None, 0))
        .and_then(|e| e.value.clone());
    (ctx.streams[0].codecpar.clone(), packets, title)
}

#[test]
fn oracle_argo_asf_demux() {
    for f in FIXTURES {
        let data = load_hex(f.input);
        let r = Reference::parse(f.reference);
        let mut demux = ArgoAsfDemuxer::new();
        assert_eq!(demux.probe(&data), f.probe, "{}: probe", f.name);

        let mut ctx = AVFormatContext::new(f.name);
        let mut io = MemoryIo::from_slice(&data);
        if let Err(e) = demux.read_header(&mut ctx, &mut io) {
            assert_eq!(Some(e), f.header_error, "{}: header error", f.name);
            continue;
        }
        assert_eq!(f.header_error, None, "{}: unexpected header success", f.name);

        assert_eq!(ctx.format_name, "argo_asf", "{}: format name", f.name);
        assert_eq!(ctx.format_long_name, "Argonaut Games ASF", "{}: long name", f.name);
        assert_eq!(ctx.streams.len(), r.streams.len(), "{}: stream count", f.name);

        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_AUDIO, "{}: type", f.name);
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_ADPCM_ARGO, "{}: codec", f.name);
        assert_eq!(st.codecpar.codec_tag, 0, "{}: codec tag", f.name);
        assert_eq!(st.codecpar.format, AV_SAMPLE_FMT_S16P, "{}: sample fmt", f.name);
        assert_eq!(
            st.codecpar.sample_rate.to_string(),
            r.stream_field(0, "sample_rate").unwrap(),
            "{}: sample rate",
            f.name
        );
        assert_eq!(
            st.codecpar.ch_layout.nb_channels.to_string(),
            r.stream_field(0, "channels").unwrap(),
            "{}: channels",
            f.name
        );
        assert_eq!(
            st.codecpar.ch_layout.nb_channels * 17,
            st.codecpar.block_align,
            "{}: block align",
            f.name
        );
        assert_eq!(st.codecpar.bits_per_coded_sample, 4, "{}: bits", f.name);
        assert_eq!(st.time_base, r.time_base(0), "{}: time base", f.name);
        assert_eq!(st.start_time, 0, "{}: start", f.name);
        assert_eq!(
            st.duration,
            r.stream_i64(0, "duration_ts").unwrap(),
            "{}: duration",
            f.name
        );
        assert_eq!(st.nb_frames.to_string(), r.stream_field(0, "nb_frames").unwrap(), "{}: frames", f.name);
        assert_eq!(
            st.codecpar.bit_rate.to_string(),
            r.stream_field(0, "bit_rate").unwrap(),
            "{}: bit rate",
            f.name
        );

        // Global metadata title = embedded file name.
        let title = ctx
            .metadata
            .as_ref()
            .and_then(|d| d.get("title", None, 0))
            .and_then(|e| e.value.clone());
        assert_eq!(title.as_deref(), r.format_field("TAG:title"), "{}: title", f.name);

        let stream_tb = st.time_base;
        for (idx, rp) in r.packets.iter().enumerate() {
            let p = demux
                .read_packet(&mut ctx, &mut io)
                .unwrap_or_else(|e| panic!("{}: packet {idx} error {e}", f.name));
            assert_eq!(p.stream_index, rp.stream_index, "{}: pkt {idx} stream", f.name);
            assert_eq!(p.size(), rp.size, "{}: pkt {idx} size", f.name);
            assert_eq!(p.pos, rp.pos.unwrap(), "{}: pkt {idx} pos", f.name);
            assert_eq!(p.pts, rp.pts.unwrap_or(AV_NOPTS_VALUE), "{}: pkt {idx} pts", f.name);
            assert_eq!(p.dts, AV_NOPTS_VALUE, "{}: pkt {idx} dts", f.name);
            assert_eq!(p.duration, rp.duration.unwrap_or(0), "{}: pkt {idx} duration", f.name);
            assert_eq!(p.flags, 0, "{}: pkt {idx} flags", f.name);
            assert_eq!(p.time_base, stream_tb, "{}: pkt {idx} tb", f.name);
            let pos = p.pos as usize;
            assert_eq!(p.data(), &data[pos..pos + p.size()], "{}: pkt {idx} payload", f.name);
        }

        let err = demux
            .read_packet(&mut ctx, &mut io)
            .err()
            .unwrap_or_else(|| panic!("{}: expected end error {}", f.name, f.end));
        assert_eq!(err, f.end, "{}: end error", f.name);
    }
}

struct MuxCase {
    name: &'static str,
    input: &'static str,
    url: &'static str,
    version: (i32, i32),
    name_opt: Option<&'static str>,
    title: Option<&'static str>,
}

/// The fixtures written by the FFmpeg 9.1 argo_asf muxer.
const MUX_CASES: &[MuxCase] = &[
    MuxCase {
        name: "asf_mono",
        input: "tests/argo_asf/asf_mono.asf.hex",
        url: "asf_mono.asf",
        version: (2, 1),
        name_opt: None,
        title: None,
    },
    MuxCase {
        name: "asf_stereo",
        input: "tests/argo_asf/asf_stereo.asf.hex",
        url: "asf_stereo.asf",
        version: (2, 1),
        name_opt: None,
        title: None,
    },
    MuxCase {
        name: "asf_v11",
        input: "tests/argo_asf/asf_v11.asf.hex",
        url: "asf_v11.asf",
        version: (1, 1),
        name_opt: None,
        title: None,
    },
    MuxCase {
        name: "asf_named",
        input: "tests/argo_asf/asf_named.asf.hex",
        url: "asf_named.asf",
        version: (2, 1),
        name_opt: Some("CUSTOM"),
        title: None,
    },
    MuxCase {
        name: "asf_title",
        input: "tests/argo_asf/asf_title.asf.hex",
        url: "asf_title.asf",
        version: (2, 1),
        name_opt: None,
        title: Some("TITLE"),
    },
];

#[test]
fn argo_asf_mux_roundtrip() {
    for c in MUX_CASES {
        let data = load_hex(c.input);
        let (codecpar, packets, _) = demux_all(c.name, &data);

        let mut ctx = AVFormatContext::new(c.url);
        {
            let st = ctx.new_stream();
            st.codecpar = codecpar;
        }
        if let Some(title) = c.title {
            av_dict_set(&mut ctx.metadata, Some("title"), Some(title), 0);
        }
        let mut mux = ArgoAsfMuxer::new();
        mux.version_major = c.version.0;
        mux.version_minor = c.version.1;
        mux.name = c.name_opt.map(str::to_string);
        let mut out = MemoryIo::new_writable();
        mux.write_header(&mut ctx, &mut out)
            .unwrap_or_else(|e| panic!("{}: write_header {e}", c.name));
        for p in &packets {
            mux.write_packet(&mut ctx, &mut out, p)
                .unwrap_or_else(|e| panic!("{}: write_packet {e}", c.name));
        }
        mux.write_trailer_seekable(&mut out)
            .unwrap_or_else(|e| panic!("{}: write_trailer {e}", c.name));
        assert_eq!(out.into_bytes(), data, "{}: byte-identical mux", c.name);
    }
}

#[test]
fn argo_asf_mux_errors() {
    fn ctx_with(par: rustmpeg_codec_core::codec_par::AVCodecParameters) -> AVFormatContext {
        let mut ctx = AVFormatContext::new("x.asf");
        ctx.new_stream().codecpar = par;
        ctx
    }
    use rustmpeg_codec_core::codec_par::AVCodecParameters;

    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_ADPCM_ARGO);
    par.sample_rate = 22050;
    par.block_align = 17;
    par.ch_layout.nb_channels = 1;
    let mut out = MemoryIo::new_writable();
    let mut mux = ArgoAsfMuxer::new();
    assert_eq!(
        mux.write_header(&mut ctx_with(par.clone()), &mut out),
        Ok(())
    );

    // block_align must be 17 * channels.
    let mut bad = par.clone();
    bad.block_align = 16;
    assert_eq!(
        ArgoAsfMuxer::new().write_header(&mut ctx_with(bad), &mut MemoryIo::new_writable()),
        Err(-22)
    );

    // More than two channels.
    let mut bad = par.clone();
    bad.ch_layout.nb_channels = 3;
    bad.block_align = 51;
    assert_eq!(
        ArgoAsfMuxer::new().write_header(&mut ctx_with(bad), &mut MemoryIo::new_writable()),
        Err(-22)
    );

    // v1.1 requires 22050 Hz.
    let mut bad = par.clone();
    bad.sample_rate = 48000;
    let mut v11 = ArgoAsfMuxer::new();
    v11.version_major = 1;
    v11.version_minor = 1;
    assert_eq!(
        v11.write_header(&mut ctx_with(bad), &mut MemoryIo::new_writable()),
        Err(-22)
    );

    // Packet size must be a multiple of block_align.
    let mut ctx = ctx_with(par.clone());
    let mut mux = ArgoAsfMuxer::new();
    let mut out = MemoryIo::new_writable();
    mux.write_header(&mut ctx, &mut out).unwrap();
    let pkt = rustmpeg_util::AVPacket::new(&[0u8; 20]);
    assert_eq!(
        mux.write_packet(&mut ctx, &mut out, &pkt),
        Err(AVERROR_INVALIDDATA)
    );
}
