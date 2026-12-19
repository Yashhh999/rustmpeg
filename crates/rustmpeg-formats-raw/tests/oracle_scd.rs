//! Differential oracle test against FFmpeg 9.1 for the Square Enix SCD
//! demuxer (`libavformat/scd.c`).
//!
//! Fixture bytes are embedded as hex under `tests/scd/`; the matching
//! `*.ffprobe.txt` files are real ffprobe 9.1 output captured at dev time
//! (`ffprobe -show_format -show_streams -show_packets -show_data_hash md5
//! -strict -2`, forced with `-f scd` when the probe score is 0; see
//! `gen_fixtures.py`).
//!
//! Demuxing is experimental upstream, so the Rust port is built with
//! [`ScdDemuxer::with_strict`] for the fixtures that were captured with
//! `-strict -2`, and the default (refusing) path is checked against
//! `scd_strict_default`.
//!
//! Compared field by field: container name/long name/probe score, stream
//! parameters the demuxer owns (index, codec, rate, channels, layout mask,
//! time base, start time, per-stream `start`/`loop_start`/`loop_end` tags) and
//! the packet list (stream, size, pos, pts, duration, flags, payload MD5).
//! `dts` and the KEY flag are added by `compute_pkt_fields()`/demux.c, not by
//! this demuxer.

mod common;

use common::{Reference, load_hex};
use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_PCM_S16BE, AVMEDIA_TYPE_AUDIO};
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_formats_raw::ScdDemuxer;
use rustmpeg_util::{
    AV_NOPTS_VALUE, AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, AVRational, pkt_flag,
};

/// `AVERROR_EXPERIMENTAL` (re-exported by the crate for the strict gate).
use rustmpeg_formats_raw::scd::AVERROR_EXPERIMENTAL;

struct Fixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    probe: i32,
    /// `-strict -2` / `ScdDemuxer::with_strict(true)`.
    strict: bool,
    header_error: Option<i32>,
    end: i32,
}

const TWO_PCM: &str = "tests/scd/scd_two_pcm.scd.hex";
const TWO_PCM_REF: &str = "tests/scd/scd_two_pcm.scd.ffprobe.txt";

const FIXTURES: &[Fixture] = &[
    Fixture {
        name: "scd_two_pcm",
        input: TWO_PCM,
        reference: TWO_PCM_REF,
        probe: 100,
        strict: true,
        header_error: None,
        end: AVERROR_EOF,
    },
    Fixture {
        name: "scd_one_pcm",
        input: "tests/scd/scd_one_pcm.scd.hex",
        reference: "tests/scd/scd_one_pcm.scd.ffprobe.txt",
        probe: 100,
        strict: true,
        header_error: None,
        end: AVERROR_EOF,
    },
    Fixture {
        name: "scd_uneven",
        input: "tests/scd/scd_uneven.scd.hex",
        reference: "tests/scd/scd_uneven.scd.ffprobe.txt",
        probe: 100,
        strict: true,
        header_error: None,
        end: AVERROR_EOF,
    },
    Fixture {
        name: "scd_no_tracks",
        input: "tests/scd/scd_no_tracks.scd.hex",
        reference: "tests/scd/scd_no_tracks.scd.ffprobe.txt",
        probe: 100,
        strict: true,
        header_error: None,
        end: AVERROR_EOF,
    },
    Fixture {
        name: "scd_extra_header",
        input: "tests/scd/scd_extra_header.scd.hex",
        reference: "tests/scd/scd_extra_header.scd.ffprobe.txt",
        probe: 100,
        strict: true,
        header_error: None,
        end: AVERROR_EOF,
    },
    Fixture {
        name: "scd_max_loop",
        input: "tests/scd/scd_max_loop.scd.hex",
        reference: "tests/scd/scd_max_loop.scd.ffprobe.txt",
        probe: 100,
        strict: true,
        header_error: None,
        end: AVERROR_EOF,
    },
    Fixture {
        name: "scd_short_header",
        input: "tests/scd/scd_short_header.scd.hex",
        reference: "tests/scd/scd_short_header.scd.ffprobe.txt",
        probe: 0,
        strict: false,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
    },
    Fixture {
        name: "scd_bad_magic",
        input: "tests/scd/scd_bad_magic.scd.hex",
        reference: "tests/scd/scd_bad_magic.scd.ffprobe.txt",
        probe: 0,
        strict: true,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
    },
    Fixture {
        name: "scd_bad_version",
        input: "tests/scd/scd_bad_version.scd.hex",
        reference: "tests/scd/scd_bad_version.scd.ffprobe.txt",
        probe: 100,
        strict: true,
        header_error: Some(AVERROR_PATCHWELCOME),
        end: 0,
    },
    Fixture {
        name: "scd_bad_header_size",
        input: "tests/scd/scd_bad_header_size.scd.hex",
        reference: "tests/scd/scd_bad_header_size.scd.ffprobe.txt",
        probe: 100,
        strict: true,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
    },
    Fixture {
        name: "scd_bad_channels",
        input: "tests/scd/scd_bad_channels.scd.hex",
        reference: "tests/scd/scd_bad_channels.scd.ffprobe.txt",
        probe: 100,
        strict: true,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
    },
    Fixture {
        name: "scd_bad_channels_hi",
        input: "tests/scd/scd_bad_channels_hi.scd.hex",
        reference: "tests/scd/scd_bad_channels_hi.scd.ffprobe.txt",
        probe: 100,
        strict: true,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
    },
    Fixture {
        name: "scd_bad_rate",
        input: "tests/scd/scd_bad_rate.scd.hex",
        reference: "tests/scd/scd_bad_rate.scd.ffprobe.txt",
        probe: 100,
        strict: true,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
    },
    Fixture {
        name: "scd_bad_loop",
        input: "tests/scd/scd_bad_loop.scd.hex",
        reference: "tests/scd/scd_bad_loop.scd.ffprobe.txt",
        probe: 100,
        strict: true,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
    },
    // Captured without -strict -2: read_header refuses.
    Fixture {
        name: "scd_strict_default",
        input: "tests/scd/scd_strict_default.scd.hex",
        reference: "tests/scd/scd_strict_default.scd.ffprobe.txt",
        probe: 100,
        strict: false,
        header_error: Some(AVERROR_EXPERIMENTAL),
        end: 0,
    },
];

fn md5_hex(data: &[u8]) -> String {
    use std::fmt::Write as _;
    let mut s = String::new();
    for b in rustmpeg_util::hashes::AvMd5::digest(data) {
        let _ = write!(s, "{b:02x}");
    }
    s
}

#[test]
fn oracle_scd_demux() {
    for f in FIXTURES {
        let data = load_hex(f.input);
        let r = Reference::parse(f.reference);
        let mut demux = ScdDemuxer::with_strict(f.strict);
        assert_eq!(demux.probe(&data), f.probe, "{}: probe", f.name);

        let mut ctx = AVFormatContext::new(f.name);
        let mut io = MemoryIo::from_slice(&data);
        if let Err(e) = demux.read_header(&mut ctx, &mut io) {
            assert_eq!(Some(e), f.header_error, "{}: header error", f.name);
            assert_eq!(r.rc, 1, "{}: ffprobe should fail too", f.name);
            continue;
        }
        assert_eq!(
            f.header_error, None,
            "{}: unexpected header success",
            f.name
        );

        assert_eq!(ctx.format_name, "scd", "{}: format name", f.name);
        assert_eq!(
            ctx.format_long_name, "Square Enix SCD",
            "{}: long name",
            f.name
        );
        assert_eq!(
            r.format_field("format_name"),
            Some("scd"),
            "{}: ref format",
            f.name
        );
        assert_eq!(
            r.format_field("format_long_name"),
            Some("Square Enix SCD"),
            "{}: ref long",
            f.name
        );
        assert_eq!(
            r.format_field("probe_score"),
            Some(f.probe.to_string().as_str()),
            "{}: ref probe",
            f.name
        );

        assert_eq!(
            ctx.streams.len(),
            r.streams.len(),
            "{}: stream count",
            f.name
        );
        for (idx, st) in ctx.streams.iter().enumerate() {
            assert_eq!(st.index, idx as i32, "{}: st {idx} index", f.name);
            assert_eq!(
                r.stream_field(idx, "index"),
                Some(idx.to_string().as_str()),
                "{}: ref st {idx} index",
                f.name
            );
            assert_eq!(
                st.codecpar.codec_type, AVMEDIA_TYPE_AUDIO,
                "{}: st {idx} type",
                f.name
            );
            assert_eq!(
                r.stream_field(idx, "codec_type"),
                Some("audio"),
                "{}: ref st {idx} type",
                f.name
            );
            // All embedded fixtures carry PCM tracks only.
            assert_eq!(
                st.codecpar.codec_id, AV_CODEC_ID_PCM_S16BE,
                "{}: st {idx} codec",
                f.name
            );
            assert_eq!(
                r.stream_field(idx, "codec_name"),
                Some("pcm_s16be"),
                "{}: ref st {idx} codec",
                f.name
            );
            assert_eq!(st.codecpar.codec_tag, 0, "{}: st {idx} tag", f.name);
            assert_eq!(
                r.stream_field(idx, "codec_tag"),
                Some("0x0000"),
                "{}: ref st {idx} tag",
                f.name
            );
            assert_eq!(
                i64::from(st.codecpar.sample_rate),
                r.stream_i64(idx, "sample_rate").unwrap(),
                "{}: st {idx} rate",
                f.name
            );
            assert_eq!(
                i64::from(st.codecpar.ch_layout.nb_channels),
                r.stream_i64(idx, "channels").unwrap(),
                "{}: st {idx} channels",
                f.name
            );
            // scd.c assigns nb_channels directly, so the mask stays 0.
            assert_eq!(st.codecpar.ch_layout.mask, 0, "{}: st {idx} mask", f.name);
            assert_eq!(
                r.stream_field(idx, "channel_layout"),
                Some("unknown"),
                "{}: ref st {idx} layout",
                f.name
            );
            assert_eq!(
                st.codecpar.bits_per_coded_sample, 16,
                "{}: st {idx} bits",
                f.name
            );
            assert_eq!(
                st.codecpar.block_align,
                2 * st.codecpar.ch_layout.nb_channels,
                "{}: st {idx} block align",
                f.name
            );
            assert_eq!(
                st.time_base,
                r.time_base(idx),
                "{}: st {idx} time base",
                f.name
            );
            assert_eq!(st.start_time, 0, "{}: st {idx} start", f.name);
            assert_eq!(
                r.stream_i64(idx, "start_pts"),
                Some(0),
                "{}: ref st {idx} start",
                f.name
            );

            // TAG:start / TAG:loop_start / TAG:loop_end from st->metadata.
            assert_eq!(st.metadata.len(), 3, "{}: st {idx} metadata count", f.name);
            for (k, v) in &st.metadata {
                assert_eq!(
                    r.stream_field(idx, &format!("TAG:{k}")).map(str::to_string),
                    Some(v.clone()),
                    "{}: st {idx} tag {k}",
                    f.name
                );
            }
        }

        let mut packets = Vec::new();
        let end = loop {
            match demux.read_packet(&mut ctx, &mut io) {
                Ok(p) => packets.push(p),
                Err(e) => break e,
            }
        };
        assert_eq!(end, f.end, "{}: end of stream", f.name);
        assert_eq!(packets.len(), r.packets.len(), "{}: packet count", f.name);
        for (idx, (p, rp)) in packets.iter().zip(&r.packets).enumerate() {
            assert_eq!(
                p.stream_index, rp.stream_index,
                "{}: pkt {idx} stream",
                f.name
            );
            assert_eq!(p.size(), rp.size, "{}: pkt {idx} size", f.name);
            assert_eq!(Some(p.pos), rp.pos, "{}: pkt {idx} pos", f.name);
            assert_eq!(
                p.pts,
                rp.pts.unwrap_or(AV_NOPTS_VALUE),
                "{}: pkt {idx} pts",
                f.name
            );
            // dts is interpolated by compute_pkt_fields(), not set here.
            assert_eq!(p.dts, AV_NOPTS_VALUE, "{}: pkt {idx} dts", f.name);
            assert_eq!(
                Some(p.duration),
                rp.duration,
                "{}: pkt {idx} duration",
                f.name
            );
            assert_eq!(
                p.flags & pkt_flag::CORRUPT != 0,
                rp.flags.contains('C'),
                "{}: pkt {idx} corrupt",
                f.name
            );
            // KEY comes from demux.c for the intra-only PCM codec.
            assert!(rp.flags.contains('K'), "{}: ref pkt {idx} key", f.name);
            assert_eq!(
                p.flags & pkt_flag::KEY,
                0,
                "{}: pkt {idx} key left to demux.c",
                f.name
            );
            if let Some(hash) = &rp.data_hash {
                assert_eq!(md5_hex(p.data()), *hash, "{}: pkt {idx} md5", f.name);
            }
        }

        // read_seek only accepts pts 0; anything else is EINVAL.
        assert_eq!(
            demux.read_seek(&mut ctx, &mut io, 0, false),
            Ok(()),
            "{}: seek 0",
            f.name
        );
        assert_eq!(
            demux.read_seek(&mut ctx, &mut io, 5, false),
            Err(-22),
            "{}: seek 5",
            f.name
        );
        // After the reset packets are available again. The C seek does not
        // reset current_track, only bytes_read, so the next stream is the
        // round-robin position after all packets served so far.
        if !ctx.streams.is_empty() {
            let p = demux.read_packet(&mut ctx, &mut io).unwrap();
            assert_eq!(
                p.stream_index,
                (packets.len() % ctx.streams.len()) as i32,
                "{}: replay stream",
                f.name
            );
        }
    }
}

#[test]
fn scd_strict_default_matches_two_pcm_bytes() {
    // The refusal fixture is byte-identical to scd_two_pcm: the same data
    // demuxes once strict compliance is relaxed.
    assert_eq!(
        load_hex("tests/scd/scd_strict_default.scd.hex"),
        load_hex(TWO_PCM)
    );
    let data = load_hex(TWO_PCM);
    let mut demux = ScdDemuxer::with_strict(true);
    let mut ctx = AVFormatContext::new("strict");
    let mut io = MemoryIo::from_slice(&data);
    demux.read_header(&mut ctx, &mut io).unwrap();
    assert_eq!(ctx.streams.len(), 2);
    assert_eq!(ctx.streams[0].time_base, AVRational::new(1, 44100));
    assert_eq!(ctx.streams[1].time_base, AVRational::new(1, 8000));
}
