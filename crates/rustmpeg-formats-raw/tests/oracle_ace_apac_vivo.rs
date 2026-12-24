//! Differential oracle tests against FFmpeg 9.1 (Gyan full build) for three
//! small demuxers ported from release/9.1:
//!
//! * ACE (tri-Ace Audio Container) - `libavformat/acedec.c` (`ff_ace_demuxer`)
//! * APAC (raw APAC)             - `libavformat/apac.c` (`ff_apac_demuxer`)
//! * Vivo                         - `libavformat/vivo.c` (`ff_vivo_demuxer`)
//!
//! Fixture bytes are embedded as hex under `tests/<fmt>/`; the matching
//! `*.ffprobe.txt` files are real ffprobe 9.1 output captured with
//! `ffprobe -v error -show_format -show_streams -show_packets
//! -show_data_hash md5` by each `gen_fixtures.py`. None of the three formats
//! has a muxer in FFmpeg 9.1, so there is no byte-identical mux reference.
//!
//! The demuxers own the format/stream fields (codec parameters, time base,
//! start time, stream duration, extradata, metadata) and the packet fields
//! (stream index, size, pos, payload, CORRUPT flag, and for Vivo the packet
//! duration). `pts`/`dts` and the KEY flag are added by
//! `compute_pkt_fields()`/`demux.c`; stream duration_ts for Vivo is also
//! estimated by `avformat_find_stream_info()` in some fixtures.

mod common;

use common::{load_hex, Reference};
use rustmpeg_codec_core::codec_id::{
    AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_APAC, AV_CODEC_ID_ATRAC3,
    AV_CODEC_ID_G723_1, AV_CODEC_ID_H263, AV_CODEC_ID_NONE, AV_CODEC_ID_SIREN,
};
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_formats_raw::{AceDemuxer, ApacDemuxer, VivoDemuxer};
use rustmpeg_util::hashes::AvMd5;
use rustmpeg_util::{
    AV_NOPTS_VALUE, AVERROR_EOF, AVERROR_INVALIDDATA, AVRational, pkt_flag,
};

fn md5_hex(data: &[u8]) -> String {
    use std::fmt::Write as _;
    let digest = AvMd5::digest(data);
    let mut s = String::with_capacity(32);
    for b in digest {
        let _ = write!(s, "{b:02x}");
    }
    s
}

// ---------------------------------------------------------------------------
// ACE
// ---------------------------------------------------------------------------

struct AceFixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    probe: i32,
    header_error: Option<i32>,
    codec: u32,
    channels: i32,
    rate: i32,
    block_align: i32,
    duration: i64,
}

const ACE_FIXTURES: &[AceFixture] = &[
    AceFixture {
        name: "ace_basic",
        input: "tests/ace/ace_basic.ace.hex",
        reference: "tests/ace/ace_basic.ace.ffprobe.txt",
        probe: 51,
        header_error: None,
        codec: 0,
        channels: 1,
        rate: 44100,
        block_align: 192,
        duration: 2048,
    },
    AceFixture {
        name: "ace_codec4_stereo",
        input: "tests/ace/ace_codec4_stereo.ace.hex",
        reference: "tests/ace/ace_codec4_stereo.ace.ffprobe.txt",
        probe: 51,
        header_error: None,
        codec: 4,
        channels: 2,
        rate: 48000,
        block_align: 192,
        duration: 1024,
    },
    AceFixture {
        name: "ace_codec5_tail",
        input: "tests/ace/ace_codec5_tail.ace.hex",
        reference: "tests/ace/ace_codec5_tail.ace.ffprobe.txt",
        probe: 51,
        header_error: None,
        codec: 5,
        channels: 1,
        rate: 32000,
        block_align: 152,
        duration: 1024,
    },
    AceFixture {
        name: "ace_asc_pos_duration0",
        input: "tests/ace/ace_asc_pos_duration0.ace.hex",
        reference: "tests/ace/ace_asc_pos_duration0.ace.ffprobe.txt",
        probe: 51,
        header_error: None,
        codec: 0,
        channels: 2,
        rate: 22050,
        block_align: 384,
        duration: 0,
    },
    AceFixture {
        name: "ace_no_payload",
        input: "tests/ace/ace_no_payload.ace.hex",
        reference: "tests/ace/ace_no_payload.ace.ffprobe.txt",
        probe: 51,
        header_error: None,
        codec: 0,
        channels: 1,
        rate: 8000,
        block_align: 192,
        duration: 1024,
    },
    AceFixture {
        name: "ace_channels0",
        input: "tests/ace/ace_channels0.ace.hex",
        reference: "tests/ace/ace_channels0.ace.ffprobe.txt",
        probe: 51,
        header_error: Some(AVERROR_INVALIDDATA),
        codec: 0,
        channels: 0,
        rate: 44100,
        block_align: 0,
        duration: 0,
    },
    AceFixture {
        name: "ace_channels9",
        input: "tests/ace/ace_channels9.ace.hex",
        reference: "tests/ace/ace_channels9.ace.ffprobe.txt",
        probe: 51,
        header_error: Some(AVERROR_INVALIDDATA),
        codec: 0,
        channels: 9,
        rate: 44100,
        block_align: 0,
        duration: 0,
    },
    AceFixture {
        name: "ace_size0",
        input: "tests/ace/ace_size0.ace.hex",
        reference: "tests/ace/ace_size0.ace.ffprobe.txt",
        probe: 51,
        header_error: Some(AVERROR_INVALIDDATA),
        codec: 0,
        channels: 1,
        rate: 44100,
        block_align: 0,
        duration: 0,
    },
    AceFixture {
        name: "ace_rate0",
        input: "tests/ace/ace_rate0.ace.hex",
        reference: "tests/ace/ace_rate0.ace.ffprobe.txt",
        probe: 51,
        header_error: Some(AVERROR_INVALIDDATA),
        codec: 0,
        channels: 1,
        rate: 0,
        block_align: 0,
        duration: 0,
    },
    AceFixture {
        name: "ace_rate_neg",
        input: "tests/ace/ace_rate_neg.ace.hex",
        reference: "tests/ace/ace_rate_neg.ace.ffprobe.txt",
        probe: 51,
        header_error: Some(AVERROR_INVALIDDATA),
        codec: 0,
        channels: 1,
        rate: -1,
        block_align: 0,
        duration: 0,
    },
    AceFixture {
        name: "ace_bad_magic",
        input: "tests/ace/ace_bad_magic.ace.hex",
        reference: "tests/ace/ace_bad_magic.ace.ffprobe.txt",
        probe: 0,
        header_error: Some(AVERROR_INVALIDDATA),
        codec: 0,
        channels: 1,
        rate: 44100,
        block_align: 0,
        duration: 0,
    },
    AceFixture {
        name: "ace_bad_asc_magic",
        input: "tests/ace/ace_bad_asc_magic.ace.hex",
        reference: "tests/ace/ace_bad_asc_magic.ace.ffprobe.txt",
        probe: 0,
        header_error: Some(AVERROR_INVALIDDATA),
        codec: 0,
        channels: 1,
        rate: 44100,
        block_align: 0,
        duration: 0,
    },
    AceFixture {
        name: "ace_asc_pos_short",
        input: "tests/ace/ace_asc_pos_short.ace.hex",
        reference: "tests/ace/ace_asc_pos_short.ace.ffprobe.txt",
        probe: 0,
        header_error: Some(AVERROR_INVALIDDATA),
        codec: 0,
        channels: 1,
        rate: 44100,
        block_align: 0,
        duration: 0,
    },
    AceFixture {
        name: "ace_asc_pos_past_eof",
        input: "tests/ace/ace_asc_pos_past_eof.ace.hex",
        reference: "tests/ace/ace_asc_pos_past_eof.ace.ffprobe.txt",
        probe: 0,
        header_error: Some(AVERROR_INVALIDDATA),
        codec: 0,
        channels: 1,
        rate: 44100,
        block_align: 0,
        duration: 0,
    },
    AceFixture {
        name: "ace_short",
        input: "tests/ace/ace_short.ace.hex",
        reference: "tests/ace/ace_short.ace.ffprobe.txt",
        probe: 0,
        header_error: Some(AVERROR_INVALIDDATA),
        codec: 0,
        channels: 1,
        rate: 44100,
        block_align: 0,
        duration: 0,
    },
];

fn expected_ace_extradata(codec: u32, channels: i32) -> Vec<u8> {
    let mut e = vec![0u8; 14];
    e[0..2].copy_from_slice(&1u16.to_le_bytes());
    let block_size = (2048u32 * channels as u32) as u16;
    e[2..4].copy_from_slice(&block_size.to_le_bytes());
    let joint = u16::from(codec == 4);
    e[6..8].copy_from_slice(&joint.to_le_bytes());
    e[8..10].copy_from_slice(&joint.to_le_bytes());
    e[10..12].copy_from_slice(&1u16.to_le_bytes());
    e
}

#[test]
fn oracle_ace_demux() {
    for f in ACE_FIXTURES {
        let data = load_hex(f.input);
        let r = Reference::parse(f.reference);
        let mut demux = AceDemuxer::new();
        assert_eq!(demux.probe(&data), f.probe, "{}: probe", f.name);

        let mut ctx = AVFormatContext::new(f.name);
        let mut io = MemoryIo::from_slice(&data);
        if let Err(e) = demux.read_header(&mut ctx, &mut io) {
            assert_eq!(Some(e), f.header_error, "{}: header error", f.name);
            assert_eq!(r.rc, 1, "{}: ffprobe should fail too", f.name);
            continue;
        }
        assert_eq!(f.header_error, None, "{}: unexpected header success", f.name);
        assert_eq!(r.rc, 0, "{}: ffprobe rc", f.name);

        assert_eq!(ctx.format_name, "ace", "{}: format name", f.name);
        assert_eq!(
            ctx.format_long_name, "tri-Ace Audio Container",
            "{}: long name", f.name
        );
        assert_eq!(r.format_field("format_name"), Some("ace"), "{}: ref name", f.name);
        assert_eq!(
            r.format_field("format_long_name"),
            Some("tri-Ace Audio Container"),
            "{}: ref long name",
            f.name
        );
        assert_eq!(
            r.format_field("probe_score"),
            Some(f.probe.to_string().as_str()),
            "{}: ref probe",
            f.name
        );
        assert_eq!(r.format_field("nb_streams"), Some("1"), "{}: ref streams", f.name);
        assert_eq!(ctx.streams.len(), 1, "{}: stream count", f.name);
        assert_eq!(r.streams.len(), 1, "{}: ref stream count", f.name);

        let st = &ctx.streams[0];
        assert_eq!(st.index, 0, "{}: index", f.name);
        assert_eq!(r.stream_field(0, "index"), Some("0"), "{}: ref index", f.name);
        assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_AUDIO, "{}: type", f.name);
        assert_eq!(r.stream_field(0, "codec_type"), Some("audio"), "{}: ref type", f.name);
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_ATRAC3, "{}: codec", f.name);
        assert_eq!(r.stream_field(0, "codec_name"), Some("atrac3"), "{}: ref codec", f.name);
        assert_eq!(st.codecpar.codec_tag, 0, "{}: tag", f.name);
        assert_eq!(r.stream_field(0, "codec_tag"), Some("0x0000"), "{}: ref tag", f.name);
        assert_eq!(st.codecpar.sample_rate, f.rate, "{}: rate", f.name);
        assert_eq!(
            r.stream_i64(0, "sample_rate"),
            Some(i64::from(f.rate)),
            "{}: ref rate",
            f.name
        );
        assert_eq!(st.codecpar.ch_layout.nb_channels, f.channels, "{}: channels", f.name);
        assert_eq!(
            r.stream_i64(0, "channels"),
            Some(i64::from(f.channels)),
            "{}: ref channels",
            f.name
        );
        assert_eq!(st.codecpar.ch_layout.mask, 0, "{}: mask", f.name);
        assert_eq!(
            r.stream_field(0, "channel_layout"),
            Some("unknown"),
            "{}: ref layout",
            f.name
        );
        assert_eq!(st.codecpar.block_align, f.block_align, "{}: block align", f.name);
        assert_eq!(st.start_time, 0, "{}: start time", f.name);
        assert_eq!(r.stream_field(0, "start_pts"), Some("0"), "{}: ref start", f.name);
        assert_eq!(st.duration, f.duration, "{}: duration", f.name);
        assert_eq!(
            r.stream_i64(0, "duration_ts"),
            Some(f.duration),
            "{}: ref duration",
            f.name
        );
        assert_eq!(st.time_base, AVRational::new(1, f.rate), "{}: time base", f.name);
        assert_eq!(r.time_base(0), AVRational::new(1, f.rate), "{}: ref time base", f.name);
        assert_eq!(st.codecpar.bits_per_coded_sample, 0, "{}: bits", f.name);
        assert_eq!(r.stream_field(0, "bits_per_sample"), Some("0"), "{}: ref bits", f.name);
        assert_eq!(st.codecpar.bit_rate, 0, "{}: bit rate", f.name);
        assert_eq!(r.stream_field(0, "bit_rate"), Some("N/A"), "{}: ref bit rate", f.name);

        let expected_extra = expected_ace_extradata(f.codec, f.channels);
        assert_eq!(st.codecpar.extradata, expected_extra, "{}: extradata", f.name);
        assert_eq!(r.stream_field(0, "extradata_size"), Some("14"), "{}: ref extra size", f.name);
        assert_eq!(
            r.stream_field(0, "extradata_hash").unwrap(),
            format!("MD5:{}", md5_hex(&expected_extra)),
            "{}: ref extra hash",
            f.name
        );

        let mut packets = Vec::new();
        let end = loop {
            match demux.read_packet(&mut ctx, &mut io) {
                Ok(p) => packets.push(p),
                Err(e) => break e,
            }
        };
        assert_eq!(end, AVERROR_EOF, "{}: end of stream", f.name);
        assert_eq!(packets.len(), r.packets.len(), "{}: packet count", f.name);
        for (idx, (p, rp)) in packets.iter().zip(&r.packets).enumerate() {
            assert_eq!(p.stream_index, rp.stream_index, "{}: pkt {idx} stream", f.name);
            assert_eq!(p.size(), rp.size, "{}: pkt {idx} size", f.name);
            assert_eq!(Some(p.pos), rp.pos, "{}: pkt {idx} pos", f.name);
            assert_eq!(
                p.flags & pkt_flag::CORRUPT != 0,
                rp.flags.contains('C'),
                "{}: pkt {idx} corrupt",
                f.name
            );
            assert_eq!(p.flags & pkt_flag::KEY, 0, "{}: pkt {idx} key left to demux.c", f.name);
            assert!(rp.flags.contains('K'), "{}: ref pkt {idx} key", f.name);
            assert_eq!(p.pts, AV_NOPTS_VALUE, "{}: pkt {idx} pts left to demux.c", f.name);
            assert_eq!(p.dts, AV_NOPTS_VALUE, "{}: pkt {idx} dts left to demux.c", f.name);
            assert_eq!(p.duration, 0, "{}: pkt {idx} duration left to demux.c", f.name);
            if let Some(hash) = &rp.data_hash {
                assert_eq!(md5_hex(p.data()), *hash, "{}: pkt {idx} md5", f.name);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// APAC
// ---------------------------------------------------------------------------

struct ApacFixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    probe: i32,
    header_error: Option<i32>,
    channels: i32,
    rate: i32,
    bits: i32,
}

const APAC_FIXTURES: &[ApacFixture] = &[
    ApacFixture {
        name: "apac_basic",
        input: "tests/apac/apac_basic.apc.hex",
        reference: "tests/apac/apac_basic.apc.ffprobe.txt",
        probe: 100,
        header_error: None,
        channels: 2,
        rate: 44100,
        bits: 16,
    },
    ApacFixture {
        name: "apac_mono_odd_pfmt",
        input: "tests/apac/apac_mono_odd_pfmt.apc.hex",
        reference: "tests/apac/apac_mono_odd_pfmt.apc.ffprobe.txt",
        probe: 100,
        header_error: None,
        channels: 1,
        rate: 48000,
        bits: 8,
    },
    ApacFixture {
        name: "apac_short_payload",
        input: "tests/apac/apac_short_payload.apc.hex",
        reference: "tests/apac/apac_short_payload.apc.ffprobe.txt",
        probe: 100,
        header_error: None,
        channels: 1,
        rate: 8000,
        bits: 16,
    },
    ApacFixture {
        name: "apac_no_payload",
        input: "tests/apac/apac_no_payload.apc.hex",
        reference: "tests/apac/apac_no_payload.apc.ffprobe.txt",
        probe: 100,
        header_error: None,
        channels: 2,
        rate: 32000,
        bits: 16,
    },
    ApacFixture {
        name: "apac_channels0",
        input: "tests/apac/apac_channels0.apc.hex",
        reference: "tests/apac/apac_channels0.apc.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
        channels: 0,
        rate: 44100,
        bits: 16,
    },
    ApacFixture {
        name: "apac_channels3",
        input: "tests/apac/apac_channels3.apc.hex",
        reference: "tests/apac/apac_channels3.apc.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
        channels: 3,
        rate: 44100,
        bits: 16,
    },
    ApacFixture {
        name: "apac_rate0",
        input: "tests/apac/apac_rate0.apc.hex",
        reference: "tests/apac/apac_rate0.apc.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
        channels: 2,
        rate: 0,
        bits: 16,
    },
    ApacFixture {
        name: "apac_rate_neg",
        input: "tests/apac/apac_rate_neg.apc.hex",
        reference: "tests/apac/apac_rate_neg.apc.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
        channels: 2,
        rate: -1,
        bits: 16,
    },
    ApacFixture {
        name: "apac_bad_pfmt_magic",
        input: "tests/apac/apac_bad_pfmt_magic.apc.hex",
        reference: "tests/apac/apac_bad_pfmt_magic.apc.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
        channels: 2,
        rate: 44100,
        bits: 16,
    },
    ApacFixture {
        name: "apac_bad_pad",
        input: "tests/apac/apac_bad_pad.apc.hex",
        reference: "tests/apac/apac_bad_pad.apc.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
        channels: 2,
        rate: 44100,
        bits: 16,
    },
    ApacFixture {
        name: "apac_pre_past_eof",
        input: "tests/apac/apac_pre_past_eof.apc.hex",
        reference: "tests/apac/apac_pre_past_eof.apc.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
        channels: 2,
        rate: 44100,
        bits: 16,
    },
    ApacFixture {
        name: "apac_truncated",
        input: "tests/apac/apac_truncated.apc.hex",
        reference: "tests/apac/apac_truncated.apc.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
        channels: 2,
        rate: 44100,
        bits: 16,
    },
    ApacFixture {
        name: "apac_bad_prof",
        input: "tests/apac/apac_bad_prof.apc.hex",
        reference: "tests/apac/apac_bad_prof.apc.ffprobe.txt",
        probe: 0,
        header_error: Some(AVERROR_INVALIDDATA),
        channels: 2,
        rate: 44100,
        bits: 16,
    },
    ApacFixture {
        name: "apac_short",
        input: "tests/apac/apac_short.apc.hex",
        reference: "tests/apac/apac_short.apc.ffprobe.txt",
        probe: 0,
        header_error: Some(AVERROR_INVALIDDATA),
        channels: 2,
        rate: 44100,
        bits: 16,
    },
];

#[test]
fn oracle_apac_demux() {
    for f in APAC_FIXTURES {
        let data = load_hex(f.input);
        let r = Reference::parse(f.reference);
        let mut demux = ApacDemuxer::new();
        assert_eq!(demux.probe(&data), f.probe, "{}: probe", f.name);

        let mut ctx = AVFormatContext::new(f.name);
        let mut io = MemoryIo::from_slice(&data);
        if let Err(e) = demux.read_header(&mut ctx, &mut io) {
            assert_eq!(Some(e), f.header_error, "{}: header error", f.name);
            assert_eq!(r.rc, 1, "{}: ffprobe should fail too", f.name);
            continue;
        }
        assert_eq!(f.header_error, None, "{}: unexpected header success", f.name);
        assert_eq!(r.rc, 0, "{}: ffprobe rc", f.name);

        assert_eq!(ctx.format_name, "apac", "{}: format name", f.name);
        assert_eq!(ctx.format_long_name, "raw APAC", "{}: long name", f.name);
        assert_eq!(r.format_field("format_name"), Some("apac"), "{}: ref name", f.name);
        assert_eq!(
            r.format_field("format_long_name"),
            Some("raw APAC"),
            "{}: ref long name",
            f.name
        );
        assert_eq!(
            r.format_field("probe_score"),
            Some(f.probe.to_string().as_str()),
            "{}: ref probe",
            f.name
        );
        assert_eq!(ctx.start_time, AV_NOPTS_VALUE, "{}: format start", f.name);
        assert_eq!(r.format_field("start_time"), Some("N/A"), "{}: ref format start", f.name);
        assert_eq!(ctx.duration, AV_NOPTS_VALUE, "{}: format duration", f.name);
        assert_eq!(r.format_field("duration"), Some("N/A"), "{}: ref format duration", f.name);
        assert_eq!(r.format_field("nb_streams"), Some("1"), "{}: ref streams", f.name);
        assert_eq!(ctx.streams.len(), 1, "{}: stream count", f.name);
        assert_eq!(r.streams.len(), 1, "{}: ref stream count", f.name);

        let st = &ctx.streams[0];
        assert_eq!(st.index, 0, "{}: index", f.name);
        assert_eq!(r.stream_field(0, "index"), Some("0"), "{}: ref index", f.name);
        assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_AUDIO, "{}: type", f.name);
        assert_eq!(r.stream_field(0, "codec_type"), Some("audio"), "{}: ref type", f.name);
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_APAC, "{}: codec", f.name);
        assert_eq!(r.stream_field(0, "codec_name"), Some("apac"), "{}: ref codec", f.name);
        assert_eq!(st.codecpar.codec_tag, 0, "{}: tag", f.name);
        assert_eq!(r.stream_field(0, "codec_tag"), Some("0x0000"), "{}: ref tag", f.name);
        assert_eq!(st.codecpar.sample_rate, f.rate, "{}: rate", f.name);
        assert_eq!(
            r.stream_i64(0, "sample_rate"),
            Some(i64::from(f.rate)),
            "{}: ref rate",
            f.name
        );
        assert_eq!(st.codecpar.ch_layout.nb_channels, f.channels, "{}: channels", f.name);
        assert_eq!(
            r.stream_i64(0, "channels"),
            Some(i64::from(f.channels)),
            "{}: ref channels",
            f.name
        );
        assert_eq!(st.codecpar.ch_layout.mask, 0, "{}: mask", f.name);
        assert_eq!(
            r.stream_field(0, "channel_layout"),
            Some("unknown"),
            "{}: ref layout",
            f.name
        );
        assert_eq!(
            st.codecpar.bits_per_coded_sample, f.bits,
            "{}: bits per coded sample",
            f.name
        );
        // ffprobe prints av_get_bits_per_sample(codec_id), which is 0 for APAC.
        assert_eq!(r.stream_field(0, "bits_per_sample"), Some("0"), "{}: ref bits", f.name);
        assert_eq!(st.time_base, AVRational::new(1, f.rate), "{}: time base", f.name);
        assert_eq!(r.time_base(0), AVRational::new(1, f.rate), "{}: ref time base", f.name);
        assert_eq!(st.start_time, AV_NOPTS_VALUE, "{}: start time", f.name);
        assert_eq!(r.stream_field(0, "start_pts"), Some("N/A"), "{}: ref start", f.name);
        assert_eq!(st.duration, AV_NOPTS_VALUE, "{}: duration", f.name);
        assert_eq!(r.stream_field(0, "duration_ts"), Some("N/A"), "{}: ref duration", f.name);
        assert_eq!(st.codecpar.bit_rate, 0, "{}: bit rate", f.name);
        assert_eq!(r.stream_field(0, "bit_rate"), Some("N/A"), "{}: ref bit rate", f.name);
        assert!(st.codecpar.extradata.is_empty(), "{}: no extradata", f.name);
        assert_eq!(r.stream_field(0, "extradata_size"), None, "{}: ref no extradata", f.name);

        let mut packets = Vec::new();
        let end = loop {
            match demux.read_packet(&mut ctx, &mut io) {
                Ok(p) => packets.push(p),
                Err(e) => break e,
            }
        };
        assert_eq!(end, AVERROR_EOF, "{}: end of stream", f.name);
        assert_eq!(packets.len(), r.packets.len(), "{}: packet count", f.name);
        for (idx, (p, rp)) in packets.iter().zip(&r.packets).enumerate() {
            assert_eq!(p.stream_index, rp.stream_index, "{}: pkt {idx} stream", f.name);
            assert_eq!(p.size(), rp.size, "{}: pkt {idx} size", f.name);
            assert_eq!(Some(p.pos), rp.pos, "{}: pkt {idx} pos", f.name);
            assert_eq!(p.flags & pkt_flag::CORRUPT, 0, "{}: pkt {idx} not corrupt", f.name);
            assert!(!rp.flags.contains('C'), "{}: ref pkt {idx} not corrupt", f.name);
            assert_eq!(p.flags & pkt_flag::KEY, 0, "{}: pkt {idx} key left to demux.c", f.name);
            assert!(rp.flags.contains('K'), "{}: ref pkt {idx} key", f.name);
            assert_eq!(p.pts, AV_NOPTS_VALUE, "{}: pkt {idx} pts left to demux.c", f.name);
            assert_eq!(p.dts, AV_NOPTS_VALUE, "{}: pkt {idx} dts left to demux.c", f.name);
            assert_eq!(p.duration, 0, "{}: pkt {idx} duration left to demux.c", f.name);
            assert_eq!(rp.pts, None, "{}: ref pkt {idx} pts N/A", f.name);
            assert_eq!(rp.dts, None, "{}: ref pkt {idx} dts N/A", f.name);
            assert_eq!(rp.duration, None, "{}: ref pkt {idx} duration N/A", f.name);
            if let Some(hash) = &rp.data_hash {
                assert_eq!(md5_hex(p.data()), *hash, "{}: pkt {idx} md5", f.name);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Vivo
// ---------------------------------------------------------------------------

struct VivoFixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    probe: i32,
    header_error: Option<i32>,
    version: i32,
    video_codec: i32,
    video_name: &'static str,
    audio_codec: i32,
    audio_name: &'static str,
    width: i32,
    height: i32,
    audio_rate: i32,
    video_tb: AVRational,
    audio_bits: i32,
    audio_block_align: i32,
    audio_layout_ref: &'static str,
    duration_us: Option<i64>,
    metadata: &'static [(&'static str, &'static str)],
}

const VIVO_FIXTURES: &[VivoFixture] = &[
    VivoFixture {
        name: "vivo_v1",
        input: "tests/vivo/vivo_v1.viv.hex",
        reference: "tests/vivo/vivo_v1.viv.ffprobe.txt",
        probe: 100,
        header_error: None,
        version: 1,
        video_codec: AV_CODEC_ID_H263,
        video_name: "h263",
        audio_codec: AV_CODEC_ID_G723_1,
        audio_name: "g723_1",
        width: 320,
        height: 240,
        audio_rate: 8000,
        video_tb: AVRational::new(1, 15),
        audio_bits: 8,
        audio_block_align: 24,
        audio_layout_ref: "unknown",
        duration_us: Some(1_500_000),
        metadata: &[("Artist", "Test")],
    },
    VivoFixture {
        name: "vivo_v2",
        input: "tests/vivo/vivo_v2.viv.hex",
        reference: "tests/vivo/vivo_v2.viv.ffprobe.txt",
        probe: 100,
        header_error: None,
        version: 2,
        video_codec: AV_CODEC_ID_NONE,
        video_name: "unknown",
        audio_codec: AV_CODEC_ID_SIREN,
        audio_name: "siren",
        width: 160,
        height: 120,
        audio_rate: 16000,
        video_tb: AVRational::new(1, 25),
        audio_bits: 16,
        audio_block_align: 40,
        audio_layout_ref: "mono",
        duration_us: Some(2_000_000),
        metadata: &[("Album", "Second")],
    },
    VivoFixture {
        name: "vivo_timeunit",
        input: "tests/vivo/vivo_timeunit.viv.hex",
        reference: "tests/vivo/vivo_timeunit.viv.ffprobe.txt",
        probe: 100,
        header_error: None,
        version: 1,
        video_codec: AV_CODEC_ID_H263,
        video_name: "h263",
        audio_codec: AV_CODEC_ID_G723_1,
        audio_name: "g723_1",
        width: 176,
        height: 144,
        audio_rate: 11025,
        video_tb: AVRational::new(1, 40),
        audio_bits: 8,
        audio_block_align: 24,
        audio_layout_ref: "unknown",
        duration_us: None,
        metadata: &[],
    },
    VivoFixture {
        name: "vivo_fps_fallback",
        input: "tests/vivo/vivo_fps_fallback.viv.hex",
        reference: "tests/vivo/vivo_fps_fallback.viv.ffprobe.txt",
        probe: 100,
        header_error: None,
        version: 1,
        video_codec: AV_CODEC_ID_H263,
        video_name: "h263",
        audio_codec: AV_CODEC_ID_G723_1,
        audio_name: "g723_1",
        width: 320,
        height: 200,
        audio_rate: 8000,
        video_tb: AVRational::new(1, 25),
        audio_bits: 8,
        audio_block_align: 24,
        audio_layout_ref: "unknown",
        duration_us: None,
        metadata: &[],
    },
    VivoFixture {
        name: "vivo_fps_double",
        input: "tests/vivo/vivo_fps_double.viv.hex",
        reference: "tests/vivo/vivo_fps_double.viv.ffprobe.txt",
        probe: 100,
        header_error: None,
        version: 2,
        video_codec: AV_CODEC_ID_NONE,
        video_name: "unknown",
        audio_codec: AV_CODEC_ID_SIREN,
        audio_name: "siren",
        width: 320,
        height: 240,
        audio_rate: 22050,
        video_tb: AVRational::new(100, 2997),
        audio_bits: 16,
        audio_block_align: 40,
        audio_layout_ref: "mono",
        duration_us: None,
        metadata: &[],
    },
    VivoFixture {
        name: "vivo_prefix82",
        input: "tests/vivo/vivo_prefix82.viv.hex",
        reference: "tests/vivo/vivo_prefix82.viv.ffprobe.txt",
        probe: 100,
        header_error: None,
        version: 1,
        video_codec: AV_CODEC_ID_H263,
        video_name: "h263",
        audio_codec: AV_CODEC_ID_G723_1,
        audio_name: "g723_1",
        width: 64,
        height: 64,
        audio_rate: 8000,
        video_tb: AVRational::new(1, 10),
        audio_bits: 8,
        audio_block_align: 24,
        audio_layout_ref: "unknown",
        duration_us: None,
        metadata: &[],
    },
    VivoFixture {
        name: "vivo_metadata",
        input: "tests/vivo/vivo_metadata.viv.hex",
        reference: "tests/vivo/vivo_metadata.viv.ffprobe.txt",
        probe: 100,
        header_error: None,
        version: 1,
        video_codec: AV_CODEC_ID_H263,
        video_name: "h263",
        audio_codec: AV_CODEC_ID_G723_1,
        audio_name: "g723_1",
        width: 320,
        height: 240,
        audio_rate: 8000,
        video_tb: AVRational::new(1, 12),
        audio_bits: 8,
        audio_block_align: 24,
        audio_layout_ref: "unknown",
        duration_us: None,
        metadata: &[
            ("Artist", "Second"),
            ("UnknownInt", "123"),
            ("BadWidth", "320x"),
            ("Empty", ""),
        ],
    },
    VivoFixture {
        name: "vivo_trunc_payload",
        input: "tests/vivo/vivo_trunc_payload.viv.hex",
        reference: "tests/vivo/vivo_trunc_payload.viv.ffprobe.txt",
        probe: 100,
        header_error: None,
        version: 1,
        video_codec: AV_CODEC_ID_H263,
        video_name: "h263",
        audio_codec: AV_CODEC_ID_G723_1,
        audio_name: "g723_1",
        width: 320,
        height: 240,
        audio_rate: 8000,
        video_tb: AVRational::new(1, 15),
        audio_bits: 8,
        audio_block_align: 24,
        audio_layout_ref: "unknown",
        duration_us: None,
        metadata: &[],
    },
    VivoFixture {
        name: "vivo_no_payload",
        input: "tests/vivo/vivo_no_payload.viv.hex",
        reference: "tests/vivo/vivo_no_payload.viv.ffprobe.txt",
        probe: 100,
        header_error: None,
        version: 1,
        video_codec: AV_CODEC_ID_H263,
        video_name: "h263",
        audio_codec: AV_CODEC_ID_G723_1,
        audio_name: "g723_1",
        width: 320,
        height: 240,
        audio_rate: 8000,
        video_tb: AVRational::new(1, 15),
        audio_bits: 8,
        audio_block_align: 24,
        audio_layout_ref: "unknown",
        duration_us: None,
        metadata: &[],
    },
    VivoFixture {
        name: "vivo_bad_fps",
        input: "tests/vivo/vivo_bad_fps.viv.hex",
        reference: "tests/vivo/vivo_bad_fps.viv.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
        version: 0,
        video_codec: 0,
        video_name: "",
        audio_codec: 0,
        audio_name: "",
        width: 0,
        height: 0,
        audio_rate: 0,
        video_tb: AVRational::new(0, 1),
        audio_bits: 0,
        audio_block_align: 0,
        audio_layout_ref: "",
        duration_us: None,
        metadata: &[],
    },
    VivoFixture {
        name: "vivo_bad_length",
        input: "tests/vivo/vivo_bad_length.viv.hex",
        reference: "tests/vivo/vivo_bad_length.viv.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
        version: 0,
        video_codec: 0,
        video_name: "",
        audio_codec: 0,
        audio_name: "",
        width: 0,
        height: 0,
        audio_rate: 0,
        video_tb: AVRational::new(0, 1),
        audio_bits: 0,
        audio_block_align: 0,
        audio_layout_ref: "",
        duration_us: None,
        metadata: &[],
    },
    VivoFixture {
        name: "vivo_unknown_type",
        input: "tests/vivo/vivo_unknown_type.viv.hex",
        reference: "tests/vivo/vivo_unknown_type.viv.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
        version: 0,
        video_codec: 0,
        video_name: "",
        audio_codec: 0,
        audio_name: "",
        width: 0,
        height: 0,
        audio_rate: 0,
        video_tb: AVRational::new(0, 1),
        audio_bits: 0,
        audio_block_align: 0,
        audio_layout_ref: "",
        duration_us: None,
        metadata: &[],
    },
    VivoFixture {
        name: "vivo_truncated_header",
        input: "tests/vivo/vivo_truncated_header.viv.hex",
        reference: "tests/vivo/vivo_truncated_header.viv.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
        version: 0,
        video_codec: 0,
        video_name: "",
        audio_codec: 0,
        audio_name: "",
        width: 0,
        height: 0,
        audio_rate: 0,
        video_tb: AVRational::new(0, 1),
        audio_bits: 0,
        audio_block_align: 0,
        audio_layout_ref: "",
        duration_us: None,
        metadata: &[],
    },
    VivoFixture {
        name: "vivo_header_only",
        input: "tests/vivo/vivo_header_only.viv.hex",
        reference: "tests/vivo/vivo_header_only.viv.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_EOF),
        version: 0,
        video_codec: 0,
        video_name: "",
        audio_codec: 0,
        audio_name: "",
        width: 0,
        height: 0,
        audio_rate: 0,
        video_tb: AVRational::new(0, 1),
        audio_bits: 0,
        audio_block_align: 0,
        audio_layout_ref: "",
        duration_us: None,
        metadata: &[],
    },
    VivoFixture {
        name: "vivo_bad_version",
        input: "tests/vivo/vivo_bad_version.viv.hex",
        reference: "tests/vivo/vivo_bad_version.viv.ffprobe.txt",
        probe: 0,
        header_error: Some(AVERROR_INVALIDDATA),
        version: 0,
        video_codec: 0,
        video_name: "",
        audio_codec: 0,
        audio_name: "",
        width: 0,
        height: 0,
        audio_rate: 0,
        video_tb: AVRational::new(0, 1),
        audio_bits: 0,
        audio_block_align: 0,
        audio_layout_ref: "",
        duration_us: None,
        metadata: &[],
    },
];

fn assert_vivo_metadata(
    ctx: &AVFormatContext,
    r: &Reference,
    name: &str,
    expected: &[(&str, &str)],
) {
    let entries = ctx.metadata.as_ref().map_or(&[][..], |d| d.entries());
    assert_eq!(entries.len(), expected.len(), "{name}: metadata count");
    for (key, value) in expected {
        let e = entries
            .iter()
            .find(|e| e.key == *key)
            .unwrap_or_else(|| panic!("{name}: missing metadata {key}"));
        assert_eq!(e.value.as_deref(), Some(*value), "{name}: metadata {key}");
        assert_eq!(
            r.format_field(&format!("TAG:{key}")),
            Some(*value),
            "{name}: ref metadata {key}"
        );
    }
    let ref_tags = r
        .format
        .iter()
        .filter(|(k, _)| k.starts_with("TAG:"))
        .count();
    assert_eq!(ref_tags, expected.len(), "{name}: ref metadata count");
}

#[test]
fn oracle_vivo_demux() {
    for f in VIVO_FIXTURES {
        let data = load_hex(f.input);
        let r = Reference::parse(f.reference);
        let mut demux = VivoDemuxer::new();
        assert_eq!(demux.probe(&data), f.probe, "{}: probe", f.name);

        let mut ctx = AVFormatContext::new(f.name);
        let mut io = MemoryIo::from_slice(&data);
        if let Err(e) = demux.read_header(&mut ctx, &mut io) {
            assert_eq!(Some(e), f.header_error, "{}: header error", f.name);
            assert_eq!(r.rc, 1, "{}: ffprobe should fail too", f.name);
            continue;
        }
        assert_eq!(f.header_error, None, "{}: unexpected header success", f.name);
        assert_eq!(r.rc, 0, "{}: ffprobe rc", f.name);
        if f.version == 1 {
            assert_eq!(f.video_codec, AV_CODEC_ID_H263, "{}: fixture v1 codec", f.name);
        } else {
            assert_eq!(f.video_codec, AV_CODEC_ID_NONE, "{}: fixture v2 codec", f.name);
        }
        assert_eq!(ctx.format_name, "vivo", "{}: format name", f.name);
        assert_eq!(ctx.format_long_name, "Vivo", "{}: long name", f.name);
        assert_eq!(r.format_field("format_name"), Some("vivo"), "{}: ref name", f.name);
        assert_eq!(r.format_field("format_long_name"), Some("Vivo"), "{}: ref long name", f.name);
        assert_eq!(
            r.format_field("probe_score"),
            Some(f.probe.to_string().as_str()),
            "{}: ref probe",
            f.name
        );
        assert_eq!(r.format_field("nb_streams"), Some("2"), "{}: ref streams", f.name);
        assert_eq!(ctx.streams.len(), 2, "{}: stream count", f.name);
        assert_eq!(r.streams.len(), 2, "{}: ref stream count", f.name);

        match f.duration_us {
            Some(us) => {
                assert_eq!(ctx.duration, us, "{}: format duration", f.name);
                assert_eq!(
                    r.format_field("duration"),
                    Some(format!("{:.6}", us as f64 / 1_000_000.0).as_str()),
                    "{}: ref format duration",
                    f.name
                );
            }
            None => assert_eq!(ctx.duration, AV_NOPTS_VALUE, "{}: format duration unset", f.name),
        }
        assert_vivo_metadata(&ctx, &r, f.name, f.metadata);

        // Stream 0: video
        {
            let st = &ctx.streams[0];
            assert_eq!(st.index, 0, "{}: v index", f.name);
            assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_VIDEO, "{}: v type", f.name);
            assert_eq!(st.codecpar.codec_id, f.video_codec, "{}: v codec", f.name);
            assert_eq!(r.stream_field(0, "codec_name"), Some(f.video_name), "{}: ref v codec", f.name);
            assert_eq!(st.codecpar.codec_tag, 0, "{}: v tag", f.name);
            assert_eq!(st.codecpar.width, f.width, "{}: v width", f.name);
            assert_eq!(st.codecpar.height, f.height, "{}: v height", f.name);
            assert_eq!(st.time_base, f.video_tb, "{}: v time base", f.name);
            assert_eq!(r.time_base(0), f.video_tb, "{}: ref v time base", f.name);
            assert_eq!(st.start_time, 0, "{}: v start", f.name);
            assert_eq!(st.duration, AV_NOPTS_VALUE, "{}: v duration unset", f.name);
            assert_eq!(st.codecpar.bit_rate, 0, "{}: v bit rate", f.name);
            assert_eq!(r.stream_field(0, "bit_rate"), Some("N/A"), "{}: ref v bit rate", f.name);
        }

        // Stream 1: audio
        {
            let st = &ctx.streams[1];
            assert_eq!(st.index, 1, "{}: a index", f.name);
            assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_AUDIO, "{}: a type", f.name);
            assert_eq!(st.codecpar.codec_id, f.audio_codec, "{}: a codec", f.name);
            assert_eq!(r.stream_field(1, "codec_name"), Some(f.audio_name), "{}: ref a codec", f.name);
            assert_eq!(st.codecpar.codec_tag, 0, "{}: a tag", f.name);
            assert_eq!(st.codecpar.sample_rate, f.audio_rate, "{}: a rate", f.name);
            assert_eq!(st.codecpar.ch_layout.nb_channels, 1, "{}: a channels", f.name);
            assert_eq!(st.codecpar.ch_layout.mask, 0, "{}: a mask", f.name);
            assert_eq!(
                st.codecpar.bits_per_coded_sample, f.audio_bits,
                "{}: a bits",
                f.name
            );
            assert_eq!(st.codecpar.block_align, f.audio_block_align, "{}: a block align", f.name);
            assert_eq!(st.codecpar.bit_rate, 6400, "{}: a bit rate", f.name);
            assert_eq!(r.stream_field(1, "bit_rate"), Some("6400"), "{}: ref a bit rate", f.name);
            assert_eq!(st.time_base, AVRational::new(1, f.audio_rate), "{}: a time base", f.name);
            assert_eq!(r.time_base(1), AVRational::new(1, f.audio_rate), "{}: ref a time base", f.name);
            assert_eq!(st.start_time, 0, "{}: a start", f.name);
            assert_eq!(st.duration, AV_NOPTS_VALUE, "{}: a duration unset", f.name);
            assert_eq!(
                r.stream_field(1, "channel_layout"),
                Some(f.audio_layout_ref),
                "{}: ref a layout",
                f.name
            );
            assert_eq!(r.stream_field(1, "bits_per_sample"), Some("0"), "{}: ref a bits", f.name);
        }

        let mut packets = Vec::new();
        let end = loop {
            match demux.read_packet(&mut ctx, &mut io) {
                Ok(p) => packets.push(p),
                Err(e) => break e,
            }
        };
        assert_eq!(end, AVERROR_EOF, "{}: end of stream", f.name);
        assert_eq!(packets.len(), r.packets.len(), "{}: packet count", f.name);
        for (idx, (p, rp)) in packets.iter().zip(&r.packets).enumerate() {
            assert_eq!(p.stream_index, rp.stream_index, "{}: pkt {idx} stream", f.name);
            assert_eq!(p.size(), rp.size, "{}: pkt {idx} size", f.name);
            assert_eq!(Some(p.pos), rp.pos, "{}: pkt {idx} pos", f.name);
            assert_eq!(
                p.flags & pkt_flag::CORRUPT != 0,
                rp.flags.contains('C'),
                "{}: pkt {idx} corrupt",
                f.name
            );
            assert_eq!(p.flags & pkt_flag::KEY, 0, "{}: pkt {idx} key left to demux.c", f.name);
            assert_eq!(p.pts, AV_NOPTS_VALUE, "{}: pkt {idx} pts left to demux.c", f.name);
            assert_eq!(p.dts, AV_NOPTS_VALUE, "{}: pkt {idx} dts left to demux.c", f.name);
            if p.duration > 0 {
                assert_eq!(rp.duration, Some(p.duration), "{}: pkt {idx} duration", f.name);
            } else {
                assert_eq!(rp.duration, None, "{}: pkt {idx} ref duration N/A", f.name);
            }
            if let Some(hash) = &rp.data_hash {
                assert_eq!(md5_hex(p.data()), *hash, "{}: pkt {idx} md5", f.name);
            }
        }
    }
}
