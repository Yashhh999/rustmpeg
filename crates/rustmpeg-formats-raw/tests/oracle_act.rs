//! Differential oracle test against FFmpeg 9.1 (Gyan full build) for the ACT
//! Voice demuxer ported from release/9.1 (`libavformat/act.c`,
//! `ff_act_demuxer`), including its `ff_get_wav_header` (riffdec.c) use.
//!
//! Fixture bytes are embedded as hex under `tests/act/`; the matching
//! `*.ffprobe.txt` files are real ffprobe 9.1 output (`ffprobe -f act
//! -show_format -show_streams -show_packets`) captured by `gen_fixtures.py`.
//! ACT has no muxer in FFmpeg 9.1.
//!
//! Demuxer-owned stream fields are checked against the reference; `sample_fmt`
//! and the packet `pts`/`dts` are filled in later by avformat_find_stream_info
//! / `compute_pkt_fields()`, so the port must leave them unset (raw values
//! asserted, ffprobe values documented).

mod common;

use common::{Reference, load_hex};
use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_G729, AVMEDIA_TYPE_AUDIO};
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_formats_raw::ActDemuxer;
use rustmpeg_util::{AVERROR_INVALIDDATA, AV_NOPTS_VALUE, AVRational};

struct Fixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    probe: i32,
    header_error: Option<i32>,
    /// Error of the read after the last reference packet.
    end: i32,
}

const FIXTURES: &[Fixture] = &[
    Fixture {
        name: "act_8k",
        input: "tests/act/act_8k.act.hex",
        reference: "tests/act/act_8k.act.ffprobe.txt",
        probe: 100,
        header_error: None,
        end: AVERROR_INVALIDDATA,
    },
    Fixture {
        name: "act_round",
        input: "tests/act/act_round.act.hex",
        reference: "tests/act/act_round.act.ffprobe.txt",
        probe: 100,
        header_error: None,
        end: AVERROR_INVALIDDATA,
    },
    Fixture {
        name: "act_one",
        input: "tests/act/act_one.act.hex",
        reference: "tests/act/act_one.act.ffprobe.txt",
        probe: 100,
        header_error: None,
        end: AVERROR_INVALIDDATA,
    },
    Fixture {
        name: "act_ext",
        input: "tests/act/act_ext.act.hex",
        reference: "tests/act/act_ext.act.ffprobe.txt",
        // probe hardcodes the fmt chunk size 16; this fixture uses 40.
        probe: 0,
        header_error: None,
        end: AVERROR_INVALIDDATA,
    },
    Fixture {
        name: "act_cb",
        input: "tests/act/act_cb.act.hex",
        reference: "tests/act/act_cb.act.ffprobe.txt",
        probe: 0,
        header_error: None,
        end: AVERROR_INVALIDDATA,
    },
    Fixture {
        name: "act_bad_rate",
        input: "tests/act/act_bad_rate.act.hex",
        reference: "tests/act/act_bad_rate.act.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
        end: AVERROR_INVALIDDATA,
    },
    Fixture {
        name: "act_short",
        input: "tests/act/act_short.act.hex",
        reference: "tests/act/act_short.act.ffprobe.txt",
        probe: 100,
        header_error: None,
        end: AVERROR_INVALIDDATA,
    },
    Fixture {
        name: "act_bad_probe",
        input: "tests/act/act_bad_probe.act.hex",
        reference: "tests/act/act_bad_probe.act.ffprobe.txt",
        probe: 0,
        header_error: None,
        end: AVERROR_INVALIDDATA,
    },
];

/// The demuxer's G.729 byte shuffle: `out = [s5,s0,s6,s1,s7,s2,s8,s3,s9,s4]`.
fn shuffle(src: &[u8]) -> [u8; 10] {
    [
        src[5], src[0], src[6], src[1], src[7], src[2], src[8], src[3], src[9], src[4],
    ]
}

#[test]
fn oracle_act_demux() {
    for f in FIXTURES {
        let data = load_hex(f.input);
        let r = Reference::parse(f.reference);
        let mut demux = ActDemuxer::new();
        assert_eq!(demux.probe(&data), f.probe, "{}: probe", f.name);

        let mut ctx = AVFormatContext::new(f.name);
        let mut io = MemoryIo::from_slice(&data);
        if let Err(e) = demux.read_header(&mut ctx, &mut io) {
            assert_eq!(Some(e), f.header_error, "{}: header error", f.name);
            continue;
        }
        assert_eq!(f.header_error, None, "{}: unexpected header success", f.name);

        assert_eq!(ctx.format_name, "act", "{}: format name", f.name);
        assert_eq!(ctx.format_long_name, "ACT Voice file format", "{}: long name", f.name);

        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_AUDIO, "{}: type", f.name);
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_G729, "{}: codec", f.name);
        assert_eq!(st.codecpar.sample_rate, 8000, "{}: rate", f.name);
        assert_eq!(
            st.codecpar.sample_rate.to_string(),
            r.stream_field(0, "sample_rate").unwrap(),
            "{}: ref rate",
            f.name
        );
        assert_eq!(st.codecpar.ch_layout.nb_channels, 1, "{}: channels", f.name);
        // ff_get_wav_header sets an unspecified layout; ACT only overrides the
        // channel count, so the mask stays 0 ("channel_layout=unknown").
        assert_eq!(st.codecpar.ch_layout.mask, 0, "{}: layout mask", f.name);
        assert_eq!(st.codecpar.frame_size, 80, "{}: frame size", f.name);
        assert_eq!(st.codecpar.block_align, 10, "{}: block align", f.name);
        assert_eq!(st.codecpar.bits_per_coded_sample, 8, "{}: bits", f.name);
        assert_eq!(st.time_base, AVRational::new(1, 100), "{}: tb", f.name);
        assert_eq!(st.time_base, r.time_base(0), "{}: ref tb", f.name);
        assert_eq!(st.start_time, AV_NOPTS_VALUE, "{}: start", f.name);
        assert_eq!(st.duration, r.stream_i64(0, "duration_ts").unwrap(), "{}: dur", f.name);
        assert_eq!(st.codecpar.bit_rate, 640_000, "{}: bit rate", f.name);
        assert_eq!(
            st.codecpar.bit_rate.to_string(),
            r.stream_field(0, "bit_rate").unwrap(),
            "{}: ref bit rate",
            f.name
        );
        let tag = r.stream_field(0, "codec_tag").unwrap();
        assert_eq!(
            st.codecpar.codec_tag,
            u32::from_str_radix(tag.trim_start_matches("0x"), 16).unwrap(),
            "{}: codec tag",
            f.name
        );
        match r.stream_field(0, "extradata_size") {
            Some(es) => assert_eq!(
                st.codecpar.extradata.len().to_string(),
                es,
                "{}: extradata size",
                f.name
            ),
            None => assert!(st.codecpar.extradata.is_empty(), "{}: extradata", f.name),
        }

        let payload = &data[512..];
        let stream_tb = st.time_base;
        // The demuxer's chunk cursor: reads 10 bytes, and when fewer than 10
        // remain in the 512-byte chunk it seeks back/forward to the chunk
        // boundary, so packets may overlap by up to 8 bytes.
        let mut cursor = 512usize;
        let mut left = 512i32;
        for (idx, rp) in r.packets.iter().enumerate() {
            let src = &payload[cursor - 512..cursor - 512 + 10];
            cursor += 10;
            left -= 10;
            if left < 10 {
                cursor = (cursor as i64 + i64::from(left)) as usize;
                left = 512;
            }
            let p = demux
                .read_packet(&mut ctx, &mut io)
                .unwrap_or_else(|e| panic!("{}: packet {idx} error {e}", f.name));
            assert_eq!(p.stream_index, 0, "{}: pkt {idx} stream", f.name);
            assert_eq!(p.size(), rp.size, "{}: pkt {idx} size", f.name);
            assert_eq!(p.size(), 10, "{}: pkt {idx} G.729 size", f.name);
            assert_eq!(p.duration, rp.duration.unwrap_or(1), "{}: pkt {idx} duration", f.name);
            assert_eq!(p.duration, 1, "{}", f.name);
            assert_eq!(p.pos, -1, "{}: pkt {idx} pos", f.name);
            assert_eq!(p.flags, 0, "{}: pkt {idx} flags", f.name);
            assert_eq!(p.pts, AV_NOPTS_VALUE, "{}: pkt {idx} pts", f.name);
            assert_eq!(p.dts, AV_NOPTS_VALUE, "{}: pkt {idx} dts", f.name);
            assert_eq!(p.time_base, stream_tb, "{}: pkt {idx} tb", f.name);
            assert_eq!(p.data(), &shuffle(src)[..], "{}: pkt {idx} source", f.name);
        }
        assert_eq!(
            r.packets.len().to_string(),
            r.stream_field(0, "nb_read_packets").unwrap(),
            "{}: ref packet count",
            f.name
        );

        let err = demux
            .read_packet(&mut ctx, &mut io)
            .err()
            .unwrap_or_else(|| panic!("{}: expected end error {}", f.name, f.end));
        assert_eq!(err, f.end, "{}: end error", f.name);
    }
}

#[test]
fn act_probe_heuristics() {
    let mut hdr = vec![0u8; 512];
    hdr[0..4].copy_from_slice(b"RIFF");
    hdr[8..12].copy_from_slice(b"WAVE");
    hdr[16..20].copy_from_slice(&16u32.to_le_bytes());
    hdr[256] = 0x84;
    assert_eq!(ActDemuxer::new().probe(&hdr), 100);

    // buf_size < 512.
    assert_eq!(ActDemuxer::new().probe(&hdr[..511]), 0);

    // Non-zero byte in [44, 256).
    let mut bad = hdr.clone();
    bad[44] = 1;
    assert_eq!(ActDemuxer::new().probe(&bad), 0);

    // Probe marker.
    let mut bad = hdr.clone();
    bad[256] = 0x83;
    assert_eq!(ActDemuxer::new().probe(&bad), 0);

    // Non-zero byte in [264, 512).
    let mut bad = hdr.clone();
    bad[300] = 1;
    assert_eq!(ActDemuxer::new().probe(&bad), 0);

    // fmt chunk size must be 16.
    let mut bad = hdr.clone();
    bad[16..20].copy_from_slice(&18u32.to_le_bytes());
    assert_eq!(ActDemuxer::new().probe(&bad), 0);
}
