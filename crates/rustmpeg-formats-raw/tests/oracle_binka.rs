//! Differential oracle test against FFmpeg 9.1 (Gyan full build) for the Bink
//! Audio demuxer ported from release/9.1 (`libavformat/binka.c`,
//! `ff_binka_demuxer`), covering both the "1FCB" and the UEBA ("ABEU")
//! header flavours.
//!
//! Fixture bytes are embedded as hex under `tests/binka/`; the matching
//! `*.ffprobe.txt` files are real ffprobe 9.1 output (`ffprobe -f binka
//! -show_format -show_streams -show_packets`) captured by `gen_fixtures.py`.
//! Bink Audio has no muxer in FFmpeg 9.1.
//!
//! Demuxer-owned fields are checked against the reference. Packet `pts`/`dts`
//! (and the duration of packets the demuxer leaves at 0) are produced later by
//! `compute_pkt_fields()` in libavformat/demux.c, not by binka.c, so the raw
//! demuxer values are asserted (`AV_NOPTS_VALUE`, 0) and the interpolated
//! ffprobe values are documented per fixture.

mod common;

use common::{Reference, load_hex};
use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_BINKAUDIO_DCT, AVMEDIA_TYPE_AUDIO};
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_formats_raw::BinkaDemuxer;
use rustmpeg_util::{AVERROR_INVALIDDATA, AV_NOPTS_VALUE};

/// `AV_PKT_DATA_SKIP_SAMPLES`.
const AV_PKT_DATA_SKIP_SAMPLES: i32 = 11;

struct Fixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    probe: i32,
    header_error: Option<i32>,
    /// Packet indices whose raw `duration` is 0: demux.c interpolates the
    /// ffprobe value from the codec's frame duration.
    zero_duration: &'static [usize],
    /// Error of the read after the last reference packet.
    end: i32,
}

const FIXTURES: &[Fixture] = &[
    Fixture {
        name: "bik_basic",
        input: "tests/binka/bik_basic.binka.hex",
        reference: "tests/binka/bik_basic.binka.ffprobe.txt",
        probe: 100,
        header_error: None,
        zero_duration: &[],
        end: AVERROR_INVALIDDATA,
    },
    Fixture {
        name: "bik_v2",
        input: "tests/binka/bik_v2.binka.hex",
        reference: "tests/binka/bik_v2.binka.ffprobe.txt",
        probe: 100,
        header_error: None,
        zero_duration: &[],
        end: AVERROR_INVALIDDATA,
    },
    Fixture {
        name: "bik_entries",
        input: "tests/binka/bik_entries.binka.hex",
        reference: "tests/binka/bik_entries.binka.ffprobe.txt",
        probe: 100,
        header_error: None,
        zero_duration: &[],
        end: AVERROR_INVALIDDATA,
    },
    Fixture {
        name: "bik_8k",
        input: "tests/binka/bik_8k.binka.hex",
        reference: "tests/binka/bik_8k.binka.ffprobe.txt",
        probe: 100,
        header_error: None,
        zero_duration: &[],
        end: AVERROR_INVALIDDATA,
    },
    Fixture {
        name: "bik_bad_probe",
        input: "tests/binka/bik_bad_probe.binka.hex",
        reference: "tests/binka/bik_bad_probe.binka.ffprobe.txt",
        probe: 0,
        header_error: None,
        zero_duration: &[],
        end: AVERROR_INVALIDDATA,
    },
    Fixture {
        name: "bik_ueba",
        input: "tests/binka/bik_ueba.binka.hex",
        reference: "tests/binka/bik_ueba.binka.ffprobe.txt",
        probe: 100,
        header_error: None,
        zero_duration: &[],
        end: AVERROR_INVALIDDATA,
    },
    Fixture {
        name: "bik_ueba_special",
        input: "tests/binka/bik_ueba_special.binka.hex",
        reference: "tests/binka/bik_ueba_special.binka.ffprobe.txt",
        probe: 100,
        header_error: None,
        zero_duration: &[],
        end: AVERROR_INVALIDDATA,
    },
    Fixture {
        name: "bik_ueba_zero",
        input: "tests/binka/bik_ueba_zero.binka.hex",
        reference: "tests/binka/bik_ueba_zero.binka.ffprobe.txt",
        probe: 100,
        header_error: None,
        // The special packet carries duration 0; ffprobe shows the DCT frame
        // duration (1920) filled in by compute_pkt_fields().
        zero_duration: &[0],
        end: AVERROR_INVALIDDATA,
    },
    Fixture {
        name: "bik_ueba_bad_rate",
        input: "tests/binka/bik_ueba_bad_rate.binka.hex",
        reference: "tests/binka/bik_ueba_bad_rate.binka.ffprobe.txt",
        // The UEBA probe requires a non-zero sample rate at offset 8.
        probe: 0,
        header_error: Some(AVERROR_INVALIDDATA),
        zero_duration: &[],
        end: AVERROR_INVALIDDATA,
    },
    Fixture {
        name: "bik_truncated",
        input: "tests/binka/bik_truncated.binka.hex",
        reference: "tests/binka/bik_truncated.binka.ffprobe.txt",
        probe: 100,
        header_error: None,
        zero_duration: &[],
        end: AVERROR_INVALIDDATA,
    },
];

#[test]
fn oracle_binka_demux() {
    for f in FIXTURES {
        let data = load_hex(f.input);
        let r = Reference::parse(f.reference);
        let mut demux = BinkaDemuxer::new();
        assert_eq!(demux.probe(&data), f.probe, "{}: probe", f.name);

        let mut ctx = AVFormatContext::new(f.name);
        let mut io = MemoryIo::from_slice(&data);
        if let Err(e) = demux.read_header(&mut ctx, &mut io) {
            assert_eq!(Some(e), f.header_error, "{}: header error", f.name);
            continue;
        }
        assert_eq!(f.header_error, None, "{}: unexpected header success", f.name);

        assert_eq!(ctx.format_name, "binka", "{}: format name", f.name);
        assert_eq!(ctx.format_long_name, "Bink Audio", "{}: long name", f.name);

        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_AUDIO, "{}: type", f.name);
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_BINKAUDIO_DCT, "{}: codec", f.name);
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
        assert_eq!(st.time_base, r.time_base(0), "{}: time base", f.name);
        assert_eq!(
            st.duration,
            r.stream_i64(0, "duration_ts").unwrap(),
            "{}: duration",
            f.name
        );
        // The demuxer does not set a channel layout (the C code only fills
        // nb_channels); ffprobe's channel_layout name is derived downstream.
        assert_eq!(st.codecpar.ch_layout.mask, 0, "{}: layout mask", f.name);

        let is_ueba = data.starts_with(b"ABEU");
        if is_ueba {
            assert_eq!(st.codecpar.extradata, vec![b'2'], "{}: extradata", f.name);
        } else {
            assert!(st.codecpar.extradata.is_empty(), "{}: extradata", f.name);
        }
        if let Some(es) = r.stream_field(0, "extradata_size") {
            assert_eq!(st.codecpar.extradata.len().to_string(), es, "{}: extradata size", f.name);
        }
        // Copies for the packet loop (ctx is borrowed mutably there).
        let stream_tb = st.time_base;
        let stream_rate = st.codecpar.sample_rate;

        for (idx, rp) in r.packets.iter().enumerate() {
            let p = demux
                .read_packet(&mut ctx, &mut io)
                .unwrap_or_else(|e| panic!("{}: packet {idx} error {e}", f.name));
            assert_eq!(p.stream_index, 0, "{}: pkt {idx} stream", f.name);
            assert_eq!(p.size(), rp.size, "{}: pkt {idx} size", f.name);
            assert_eq!(p.pos, rp.pos.unwrap(), "{}: pkt {idx} pos", f.name);
            assert_eq!(p.flags, 0, "{}: pkt {idx} flags", f.name);
            assert_eq!(p.pts, AV_NOPTS_VALUE, "{}: pkt {idx} pts", f.name);
            assert_eq!(p.dts, AV_NOPTS_VALUE, "{}: pkt {idx} dts", f.name);
            assert_eq!(p.time_base, stream_tb, "{}: pkt {idx} tb", f.name);

            if f.zero_duration.contains(&idx) {
                assert_eq!(p.duration, 0, "{}: pkt {idx} raw duration", f.name);
                assert!(rp.duration.is_some(), "{}: pkt {idx} ffprobe duration", f.name);
            } else {
                assert_eq!(
                    p.duration,
                    rp.duration.unwrap_or(0),
                    "{}: pkt {idx} duration",
                    f.name
                );
            }

            // First four bytes: little-endian payload size.
            let sz = u32::from_le_bytes(p.data()[0..4].try_into().unwrap());
            assert_eq!(sz as usize, p.size() - 4, "{}: pkt {idx} size prefix", f.name);

            let pos = p.pos as usize;
            let special = is_ueba && data[pos + 2] == 0xFF && data[pos + 3] == 0xFF;
            let prefix = if special {
                let real = u16::from_le_bytes([data[pos + 4], data[pos + 5]]);
                let dur = u16::from_le_bytes([data[pos + 6], data[pos + 7]]);
                assert_eq!(real as usize, p.size() - 4, "{}: pkt {idx} real size", f.name);
                assert_eq!(i64::from(dur), p.duration, "{}: pkt {idx} special duration", f.name);
                // discard padding = max(0, DCT frame samples - duration), only
                // when the packet's own duration is non-zero.
                let sr = stream_rate;
                let frame_samples = if sr < 22050 {
                    480
                } else if sr < 44100 {
                    960
                } else {
                    1920
                };
                let padding = if p.duration > 0 {
                    (frame_samples - p.duration as i32).max(0)
                } else {
                    0
                };
                if padding != 0 {
                    assert_eq!(p.side_data.len(), 1, "{}: pkt {idx} side data", f.name);
                    let (ty, sd) = &p.side_data[0];
                    assert_eq!(*ty, AV_PKT_DATA_SKIP_SAMPLES, "{}: pkt {idx} sd type", f.name);
                    assert_eq!(sd.len(), 10, "{}: pkt {idx} sd size", f.name);
                    assert_eq!(sd[0..4], [0u8, 0, 0, 0], "{}: pkt {idx} skip", f.name);
                    assert_eq!(
                        u32::from_le_bytes(sd[4..8].try_into().unwrap()),
                        padding as u32,
                        "{}: pkt {idx} discard padding",
                        f.name
                    );
                    assert_eq!(sd[8..10], [0u8, 0], "{}: pkt {idx} reasons", f.name);
                } else {
                    assert!(p.side_data.is_empty(), "{}: pkt {idx} no side data", f.name);
                }
                8
            } else {
                4
            };
            assert_eq!(
                p.data()[4..],
                data[pos + prefix..pos + prefix + (p.size() - 4)],
                "{}: pkt {idx} payload",
                f.name
            );
        }

        let err = demux
            .read_packet(&mut ctx, &mut io)
            .err()
            .unwrap_or_else(|| panic!("{}: expected end error {}", f.name, f.end));
        assert_eq!(err, f.end, "{}: end error", f.name);
    }
}

#[test]
fn binka_probe_heuristics() {
    let mut ueba = vec![0u8; 16];
    ueba[0..4].copy_from_slice(b"ABEU");
    ueba[4] = 1;
    ueba[5] = 1;
    ueba[8..12].copy_from_slice(&48000u32.to_le_bytes());
    assert_eq!(BinkaDemuxer::new().probe(&ueba), 100);

    // Zero sample rate: the UEBA probe requires AV_RL32(buf + 8) != 0.
    let mut zero = ueba.clone();
    zero[8..12].fill(0);
    assert_eq!(BinkaDemuxer::new().probe(&zero), 0);

    // Bad channel count.
    let mut bad = ueba.clone();
    bad[5] = 3;
    assert_eq!(BinkaDemuxer::new().probe(&bad), 0);

    // "1FCB" accepts version 1/2 only.
    let mut bink = b"1FCB\x01".to_vec();
    bink.resize(16, 0);
    assert_eq!(BinkaDemuxer::new().probe(&bink), 100);
    bink[4] = 3;
    assert_eq!(BinkaDemuxer::new().probe(&bink), 0);
}
