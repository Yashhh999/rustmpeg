//! Differential oracle tests against FFmpeg 9.1 (Gyan full build) for the
//! TiVo TY Stream demuxer (`libavformat/ty.c`, `ff_ty_demuxer`).
//!
//! Fixture bytes are embedded as hex under `tests/ty/`; the matching
//! `*.ffprobe.txt` files are real ffprobe 9.1 output captured by
//! `tests/ty/gen_fixtures.py` with
//!
//! ```text
//! ffprobe -v error -fflags +noparse -show_format -show_streams \
//!         -show_packets -show_data_hash md5 [-f ty] <file>
//! ```
//!
//! `-fflags +noparse` disables the `AVSTREAM_PARSE_FULL_RAW` parsers that
//! ty.c requests, so the reference packets are exactly the packets the
//! demuxer returns. `-f ty` is used for the fixture without a master
//! chunk (probe score 0).
//!
//! What the demuxer owns vs. what demux.c/find_stream_info adds:
//! * `pts` is set by the demuxer from the PES headers (or left NOPTS);
//!   `dts` is interpolated by demux.c from pts; `duration` stays 0
//!   (ffprobe prints N/A). The tests compare the demuxer's values.
//! * `pos` is never set (`av_new_packet` leaves -1; ffprobe prints N/A).
//! * `AV_PKT_FLAG_KEY` is added by demux.c for the audio stream; the port
//!   never sets any packet flag.
//! * width/height/sample_rate/channels stay 0 (the demuxer sets none and
//!   find_stream_info cannot extract them from the crafted payloads).
//!
//! Upstream quirks exercised: the short-PES `AVERROR_INVALIDDATA` path
//! returns without advancing `cur_chunk_pos`, so the next record reads
//! from the wrong offset (last packet of `ty_video_subrecs`); the S1
//! `pes_length` of 11 strips fewer bytes than the 14-byte SA PES header;
//! the audio continuation path's `pkt->pts` is discarded by
//! `av_new_packet`; S2 AC-3 packets over 1536 bytes lose 2 padding bytes.

mod common;

use common::{load_hex, Reference};
use rustmpeg_codec_core::codec_id::{
    AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_AC3, AV_CODEC_ID_MPEG2VIDEO,
    AV_CODEC_ID_MP2,
};
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_formats_raw::ty::TyDemuxer;
use rustmpeg_util::hashes::AvMd5;
use rustmpeg_util::{AV_NOPTS_VALUE, AVERROR_EOF, AVERROR_INVALIDDATA, AVRational};

fn md5_hex(data: &[u8]) -> String {
    use std::fmt::Write as _;
    let digest = AvMd5::digest(data);
    let mut s = String::with_capacity(32);
    for b in digest {
        let _ = write!(s, "{b:02x}");
    }
    s
}

struct TyFixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    /// Reference was captured with `-f ty` (probe score not meaningful).
    forced: bool,
    probe: i32,
    header_error: Option<i32>,
    end: i32,
    audio_ac3: bool,
}

const FIXTURES: &[TyFixture] = &[
    TyFixture {
        name: "ty_s1_sa_mpeg",
        input: "tests/ty/ty_s1_sa_mpeg.ty.hex",
        reference: "tests/ty/ty_s1_sa_mpeg.ty.ffprobe.txt",
        forced: false,
        probe: 100,
        header_error: None,
        end: AVERROR_EOF,
        audio_ac3: false,
    },
    TyFixture {
        name: "ty_s2_dtivo_ac3",
        input: "tests/ty/ty_s2_dtivo_ac3.ty.hex",
        reference: "tests/ty/ty_s2_dtivo_ac3.ty.ffprobe.txt",
        forced: false,
        probe: 100,
        header_error: None,
        end: AVERROR_EOF,
        audio_ac3: true,
    },
    TyFixture {
        name: "ty_s2_sa_mpeg",
        input: "tests/ty/ty_s2_sa_mpeg.ty.hex",
        reference: "tests/ty/ty_s2_sa_mpeg.ty.ffprobe.txt",
        forced: false,
        probe: 100,
        header_error: None,
        end: AVERROR_EOF,
        audio_ac3: false,
    },
    TyFixture {
        name: "ty_s1_dtivo_mpeg",
        input: "tests/ty/ty_s1_dtivo_mpeg.ty.hex",
        reference: "tests/ty/ty_s1_dtivo_mpeg.ty.ffprobe.txt",
        forced: false,
        probe: 100,
        header_error: None,
        end: AVERROR_EOF,
        audio_ac3: false,
    },
    TyFixture {
        name: "ty_audio_cont",
        input: "tests/ty/ty_audio_cont.ty.hex",
        reference: "tests/ty/ty_audio_cont.ty.ffprobe.txt",
        forced: false,
        probe: 100,
        header_error: None,
        end: AVERROR_EOF,
        audio_ac3: false,
    },
    TyFixture {
        name: "ty_s2_ac3_long",
        input: "tests/ty/ty_s2_ac3_long.ty.hex",
        reference: "tests/ty/ty_s2_ac3_long.ty.ffprobe.txt",
        forced: false,
        probe: 100,
        header_error: None,
        end: AVERROR_EOF,
        audio_ac3: true,
    },
    TyFixture {
        name: "ty_16bit",
        input: "tests/ty/ty_16bit.ty.hex",
        reference: "tests/ty/ty_16bit.ty.ffprobe.txt",
        forced: false,
        probe: 100,
        header_error: None,
        end: AVERROR_EOF,
        audio_ac3: false,
    },
    TyFixture {
        name: "ty_video_subrecs",
        input: "tests/ty/ty_video_subrecs.ty.hex",
        reference: "tests/ty/ty_video_subrecs.ty.ffprobe.txt",
        forced: false,
        probe: 100,
        header_error: None,
        end: AVERROR_EOF,
        audio_ac3: true,
    },
    TyFixture {
        name: "ty_extended",
        input: "tests/ty/ty_extended.ty.hex",
        reference: "tests/ty/ty_extended.ty.ffprobe.txt",
        forced: false,
        probe: 100,
        header_error: None,
        end: AVERROR_EOF,
        audio_ac3: false,
    },
    TyFixture {
        name: "ty_trunc",
        input: "tests/ty/ty_trunc.ty.hex",
        reference: "tests/ty/ty_trunc.ty.ffprobe.txt",
        forced: false,
        probe: 100,
        header_error: None,
        end: AVERROR_EOF,
        audio_ac3: false,
    },
    TyFixture {
        name: "ty_nomaster",
        input: "tests/ty/ty_nomaster.ty.hex",
        reference: "tests/ty/ty_nomaster.ty.ffprobe.txt",
        forced: true,
        probe: 0,
        header_error: None,
        end: AVERROR_EOF,
        audio_ac3: false,
    },
    TyFixture {
        name: "ty_badhdr",
        input: "tests/ty/ty_badhdr.ty.hex",
        reference: "tests/ty/ty_badhdr.ty.ffprobe.txt",
        forced: false,
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
        audio_ac3: false,
    },
    TyFixture {
        name: "ty_unrecognized",
        input: "tests/ty/ty_unrecognized.ty.hex",
        reference: "tests/ty/ty_unrecognized.ty.ffprobe.txt",
        forced: false,
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
        audio_ac3: false,
    },
    TyFixture {
        name: "ty_zerohdr",
        input: "tests/ty/ty_zerohdr.ty.hex",
        reference: "tests/ty/ty_zerohdr.ty.ffprobe.txt",
        forced: false,
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
        audio_ac3: false,
    },
];

#[test]
fn oracle_ty_demux() {
    for f in FIXTURES {
        let data = load_hex(f.input);
        let r = Reference::parse(f.reference);
        let mut demux = TyDemuxer::new();
        assert_eq!(demux.probe(&data), f.probe, "{}: probe", f.name);

        let mut ctx = AVFormatContext::new(f.name);
        let mut io = MemoryIo::from_slice(&data);
        if let Err(e) = demux.read_header(&mut ctx, &mut io) {
            assert_eq!(Some(e), f.header_error, "{}: header error", f.name);
            assert_eq!(r.rc, 1, "{}: ffprobe should fail too", f.name);
            assert!(r.packets.is_empty(), "{}: no packets", f.name);
            assert!(r.streams.is_empty(), "{}: no streams", f.name);
            continue;
        }
        assert_eq!(f.header_error, None, "{}: unexpected header success", f.name);
        assert_eq!(r.rc, 0, "{}: ffprobe rc", f.name);

        assert_eq!(ctx.format_name, "ty", "{}: format name", f.name);
        assert_eq!(ctx.format_long_name, "TiVo TY Stream", "{}: long name", f.name);
        assert_eq!(r.format_field("format_name"), Some("ty"), "{}: ref format", f.name);
        assert_eq!(
            r.format_field("format_long_name"),
            Some("TiVo TY Stream"),
            "{}: ref long name",
            f.name
        );
        if !f.forced {
            assert_eq!(
                r.format_field("probe_score"),
                Some(f.probe.to_string().as_str()),
                "{}: ref probe score",
                f.name
            );
        }

        assert_eq!(ctx.streams.len(), 2, "{}: stream count", f.name);
        assert_eq!(r.streams.len(), 2, "{}: ref stream count", f.name);
        {
            let st = &ctx.streams[0];
            assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_VIDEO, "{}: video type", f.name);
            assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_MPEG2VIDEO, "{}: video codec", f.name);
            assert_eq!(st.codecpar.codec_tag, 0, "{}: video tag", f.name);
            assert_eq!(st.codecpar.width, 0, "{}: video width", f.name);
            assert_eq!(st.codecpar.height, 0, "{}: video height", f.name);
            assert_eq!(st.time_base, AVRational::new(1, 90000), "{}: video tb", f.name);
            assert_eq!(st.time_base, r.time_base(0), "{}: ref video tb", f.name);
            assert_eq!(r.stream_field(0, "codec_name"), Some("mpeg2video"), "{}: ref video codec", f.name);
            assert_eq!(st.start_time, AV_NOPTS_VALUE, "{}: video start untouched", f.name);
            assert_eq!(st.duration, AV_NOPTS_VALUE, "{}: video duration untouched", f.name);
        }
        {
            let st = &ctx.streams[1];
            assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_AUDIO, "{}: audio type", f.name);
            let (codec_id, codec_name) = if f.audio_ac3 {
                (AV_CODEC_ID_AC3, "ac3")
            } else {
                (AV_CODEC_ID_MP2, "mp2")
            };
            assert_eq!(st.codecpar.codec_id, codec_id, "{}: audio codec", f.name);
            assert_eq!(st.codecpar.codec_tag, 0, "{}: audio tag", f.name);
            assert_eq!(st.codecpar.sample_rate, 0, "{}: audio rate", f.name);
            assert_eq!(st.codecpar.ch_layout.nb_channels, 0, "{}: audio channels", f.name);
            assert_eq!(st.time_base, AVRational::new(1, 90000), "{}: audio tb", f.name);
            assert_eq!(st.time_base, r.time_base(1), "{}: ref audio tb", f.name);
            assert_eq!(r.stream_field(1, "codec_name"), Some(codec_name), "{}: ref audio codec", f.name);
            assert_eq!(st.start_time, AV_NOPTS_VALUE, "{}: audio start untouched", f.name);
            assert_eq!(st.duration, AV_NOPTS_VALUE, "{}: audio duration untouched", f.name);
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
            assert_eq!(p.stream_index, rp.stream_index, "{}: pkt {idx} stream", f.name);
            assert_eq!(p.size(), rp.size, "{}: pkt {idx} size", f.name);
            // av_new_packet leaves pos -1; ffprobe prints N/A.
            assert_eq!(p.pos, -1, "{}: pkt {idx} pos", f.name);
            assert_eq!(rp.pos, None, "{}: pkt {idx} ref pos", f.name);
            assert_eq!(p.pts, rp.pts.unwrap_or(AV_NOPTS_VALUE), "{}: pkt {idx} pts", f.name);
            // dts is interpolated by demux.c from pts; the port never sets it.
            assert_eq!(p.dts, AV_NOPTS_VALUE, "{}: pkt {idx} dts", f.name);
            // duration is never set (0); ffprobe prints N/A.
            assert_eq!(p.duration, 0, "{}: pkt {idx} duration", f.name);
            // The port never sets packet flags; ffprobe's K comes from demux.c.
            assert_eq!(p.flags, 0, "{}: pkt {idx} flags", f.name);
            assert_eq!(p.time_base, AVRational::new(0, 1), "{}: pkt {idx} time base", f.name);
            if let Some(hash) = &rp.data_hash {
                assert_eq!(md5_hex(p.data()), *hash, "{}: pkt {idx} md5", f.name);
            }
        }
    }
}

#[test]
fn ty_probe_bytes_edges() {
    // Valid master chunk at offset 0 and at CHUNK_SIZE.
    let mut data = vec![0u8; 3 * 128 * 1024];
    for base in [0usize, 128 * 1024] {
        data[base..base + 4].copy_from_slice(&0xf546_7abdu32.to_be_bytes());
        data[base + 4..base + 8].copy_from_slice(&2u32.to_be_bytes());
        data[base + 8..base + 12].copy_from_slice(&(128 * 1024u32).to_be_bytes());
    }
    assert_eq!(TyDemuxer::probe_bytes(&data), 100);
    // Signature only at 2 * CHUNK_SIZE (third chunk) also scores.
    let mut data = vec![0u8; 3 * 128 * 1024];
    let base = 2 * 128 * 1024;
    data[base..base + 4].copy_from_slice(&0xf546_7abdu32.to_be_bytes());
    data[base + 4..base + 8].copy_from_slice(&2u32.to_be_bytes());
    data[base + 8..base + 12].copy_from_slice(&(128 * 1024u32).to_be_bytes());
    assert_eq!(TyDemuxer::probe_bytes(&data), 100);
    // Wrong version / chunk size / magic at offset 0.
    let mut ok = vec![0u8; 32];
    ok[0..4].copy_from_slice(&0xf546_7abdu32.to_be_bytes());
    ok[4..8].copy_from_slice(&2u32.to_be_bytes());
    ok[8..12].copy_from_slice(&(128 * 1024u32).to_be_bytes());
    assert_eq!(TyDemuxer::probe_bytes(&ok), 100);
    for patch in [(0usize, 0x1234_5678u32), (4usize, 3u32), (8usize, 0x20001u32)] {
        let mut bad = ok.clone();
        bad[patch.0..patch.0 + 4].copy_from_slice(&patch.1.to_be_bytes());
        assert_eq!(TyDemuxer::probe_bytes(&bad), 0);
    }
    // Too short to hold the 12-byte signature.
    assert_eq!(TyDemuxer::probe_bytes(&ok[..12]), 0);
    assert_eq!(TyDemuxer::probe_bytes(&[]), 0);
}
