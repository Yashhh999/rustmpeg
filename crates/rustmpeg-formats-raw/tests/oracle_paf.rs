//! Differential oracle test against FFmpeg 9.1 for the Packed Animation File
//! demuxer (`libavformat/paf.c`).
//!
//! Fixture bytes are embedded as hex under `tests/paf/`; the matching
//! `*.ffprobe.txt` files are real ffprobe 9.1 output captured at dev time
//! (`ffprobe -show_format -show_streams -show_packets -show_data_hash md5`,
//! forced with `-f paf` when the probe score is 0; see `gen_fixtures.py`).
//!
//! Compared: container name/long name/probe score, stream parameters the
//! demuxer owns (video geometry/nb_frames/duration/time base, audio rate,
//! layout, time base, stereo mask) and the packet list (stream, size, pos,
//! duration, KEY/CORRUPT flags, payload MD5). `pts`/`dts` are left to
//! `compute_pkt_fields()`.
//!
//! `paf_bad_magic` loses only the probe (the magic is not re-checked in
//! read_header). For the malformed-block fixtures ffprobe's find_stream_info
//! stage swallows the first error and retries once, so the packet collection
//! does one retry round; this is what surfaces the latched audio packet in
//! `paf_frame_off_over` / `paf_block_over`.

mod common;

use common::{Reference, load_hex};
use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_PAF_AUDIO, AV_CODEC_ID_PAF_VIDEO, AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_VIDEO,
};
use rustmpeg_codec_core::codec_par::ChannelLayout;
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_formats_raw::PafDemuxer;
use rustmpeg_util::{AV_NOPTS_VALUE, AVERROR_EOF, AVERROR_INVALIDDATA, pkt_flag};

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
        name: "paf_basic",
        input: "tests/paf/paf_basic.paf.hex",
        reference: "tests/paf/paf_basic.paf.ffprobe.txt",
        probe: 100,
        header_error: None,
        end: AVERROR_EOF,
    },
    Fixture {
        name: "paf_no_key",
        input: "tests/paf/paf_no_key.paf.hex",
        reference: "tests/paf/paf_no_key.paf.ffprobe.txt",
        probe: 100,
        header_error: None,
        end: AVERROR_EOF,
    },
    Fixture {
        name: "paf_framems",
        input: "tests/paf/paf_framems.paf.hex",
        reference: "tests/paf/paf_framems.paf.ffprobe.txt",
        probe: 100,
        header_error: None,
        end: AVERROR_EOF,
    },
    Fixture {
        name: "paf_tail",
        input: "tests/paf/paf_tail.paf.hex",
        reference: "tests/paf/paf_tail.paf.ffprobe.txt",
        probe: 100,
        header_error: None,
        end: AVERROR_EOF,
    },
    Fixture {
        name: "paf_bad_magic",
        input: "tests/paf/paf_bad_magic.paf.hex",
        reference: "tests/paf/paf_bad_magic.paf.ffprobe.txt",
        probe: 0,
        header_error: None,
        end: AVERROR_EOF,
    },
    Fixture {
        name: "paf_frame_off_over",
        input: "tests/paf/paf_frame_off_over.paf.hex",
        reference: "tests/paf/paf_frame_off_over.paf.ffprobe.txt",
        probe: 100,
        header_error: None,
        end: AVERROR_INVALIDDATA,
    },
    Fixture {
        name: "paf_block_over",
        input: "tests/paf/paf_block_over.paf.hex",
        reference: "tests/paf/paf_block_over.paf.ffprobe.txt",
        probe: 100,
        header_error: None,
        end: AVERROR_INVALIDDATA,
    },
    Fixture {
        name: "paf_video_off_over",
        input: "tests/paf/paf_video_off_over.paf.hex",
        reference: "tests/paf/paf_video_off_over.paf.ffprobe.txt",
        probe: 100,
        header_error: None,
        end: AVERROR_INVALIDDATA,
    },
    Fixture {
        name: "paf_audio_off_over",
        input: "tests/paf/paf_audio_off_over.paf.hex",
        reference: "tests/paf/paf_audio_off_over.paf.ffprobe.txt",
        probe: 100,
        header_error: None,
        end: AVERROR_INVALIDDATA,
    },
    Fixture {
        name: "paf_short",
        input: "tests/paf/paf_short.paf.hex",
        reference: "tests/paf/paf_short.paf.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
    },
    Fixture {
        name: "paf_trunc_table",
        input: "tests/paf/paf_trunc_table.paf.hex",
        reference: "tests/paf/paf_trunc_table.paf.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
    },
    Fixture {
        name: "paf_bad_frame_ms",
        input: "tests/paf/paf_bad_frame_ms.paf.hex",
        reference: "tests/paf/paf_bad_frame_ms.paf.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
    },
    Fixture {
        name: "paf_bad_buffer",
        input: "tests/paf/paf_bad_buffer.paf.hex",
        reference: "tests/paf/paf_bad_buffer.paf.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
    },
    Fixture {
        name: "paf_big_buffer",
        input: "tests/paf/paf_big_buffer.paf.hex",
        reference: "tests/paf/paf_big_buffer.paf.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
    },
    Fixture {
        name: "paf_bad_audio",
        input: "tests/paf/paf_bad_audio.paf.hex",
        reference: "tests/paf/paf_bad_audio.paf.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
    },
    Fixture {
        name: "paf_bad_video",
        input: "tests/paf/paf_bad_video.paf.hex",
        reference: "tests/paf/paf_bad_video.paf.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
    },
    Fixture {
        name: "paf_bad_frame_blks",
        input: "tests/paf/paf_bad_frame_blks.paf.hex",
        reference: "tests/paf/paf_bad_frame_blks.paf.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
    },
    Fixture {
        name: "paf_bad_frames",
        input: "tests/paf/paf_bad_frames.paf.hex",
        reference: "tests/paf/paf_bad_frames.paf.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
    },
    Fixture {
        name: "paf_bad_preload",
        input: "tests/paf/paf_bad_preload.paf.hex",
        reference: "tests/paf/paf_bad_preload.paf.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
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

/// Collect packets until an error, then retry once like ffprobe's
/// find_stream_info + packet-listing stages do.
fn demux_with_retry(
    demux: &mut dyn InputFormat,
    ctx: &mut AVFormatContext,
    io: &mut MemoryIo,
) -> (Vec<rustmpeg_util::AVPacket>, i32) {
    let mut packets = Vec::new();
    let mut end = 0;
    for _ in 0..2 {
        loop {
            match demux.read_packet(ctx, io) {
                Ok(p) => packets.push(p),
                Err(e) => {
                    end = e;
                    break;
                }
            }
        }
    }
    (packets, end)
}

#[test]
fn oracle_paf_demux() {
    for f in FIXTURES {
        let data = load_hex(f.input);
        let r = Reference::parse(f.reference);
        let mut demux = PafDemuxer::new();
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

        assert_eq!(ctx.format_name, "paf", "{}: format name", f.name);
        assert_eq!(
            ctx.format_long_name, "Amazing Studio Packed Animation File",
            "{}: long name",
            f.name
        );
        assert_eq!(
            r.format_field("format_name"),
            Some("paf"),
            "{}: ref format",
            f.name
        );
        assert_eq!(
            r.format_field("format_long_name"),
            Some("Amazing Studio Packed Animation File"),
            "{}: ref long",
            f.name
        );
        assert_eq!(
            r.format_field("probe_score"),
            Some(f.probe.to_string().as_str()),
            "{}: ref probe",
            f.name
        );

        assert_eq!(ctx.streams.len(), 2, "{}: stream count", f.name);
        assert_eq!(r.streams.len(), 2, "{}: ref stream count", f.name);
        for (idx, st) in ctx.streams.iter().enumerate() {
            assert_eq!(st.index, idx as i32, "{}: st {idx} index", f.name);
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
            match idx {
                0 => {
                    assert_eq!(
                        st.codecpar.codec_type, AVMEDIA_TYPE_VIDEO,
                        "{}: video type",
                        f.name
                    );
                    assert_eq!(
                        r.stream_field(idx, "codec_type"),
                        Some("video"),
                        "{}: ref video type",
                        f.name
                    );
                    assert_eq!(
                        st.codecpar.codec_id, AV_CODEC_ID_PAF_VIDEO,
                        "{}: video codec",
                        f.name
                    );
                    assert_eq!(
                        r.stream_field(idx, "codec_name"),
                        Some("paf_video"),
                        "{}: ref video codec",
                        f.name
                    );
                    assert_eq!(st.codecpar.codec_tag, 0, "{}: video tag", f.name);
                    assert_eq!(
                        i64::from(st.codecpar.width),
                        r.stream_i64(idx, "width").unwrap(),
                        "{}: width",
                        f.name
                    );
                    assert_eq!(
                        i64::from(st.codecpar.height),
                        r.stream_i64(idx, "height").unwrap(),
                        "{}: height",
                        f.name
                    );
                    assert_eq!(
                        st.nb_frames,
                        r.stream_i64(idx, "nb_frames").unwrap_or(AV_NOPTS_VALUE),
                        "{}: nb_frames",
                        f.name
                    );
                    assert_eq!(
                        st.duration,
                        r.stream_i64(idx, "duration_ts").unwrap_or(AV_NOPTS_VALUE),
                        "{}: duration",
                        f.name
                    );
                }
                1 => {
                    assert_eq!(
                        st.codecpar.codec_type, AVMEDIA_TYPE_AUDIO,
                        "{}: audio type",
                        f.name
                    );
                    assert_eq!(
                        r.stream_field(idx, "codec_type"),
                        Some("audio"),
                        "{}: ref audio type",
                        f.name
                    );
                    assert_eq!(
                        st.codecpar.codec_id, AV_CODEC_ID_PAF_AUDIO,
                        "{}: audio codec",
                        f.name
                    );
                    assert_eq!(
                        r.stream_field(idx, "codec_name"),
                        Some("paf_audio"),
                        "{}: ref audio codec",
                        f.name
                    );
                    assert_eq!(st.codecpar.codec_tag, 0, "{}: audio tag", f.name);
                    assert_eq!(st.codecpar.sample_rate, 22050, "{}: audio rate", f.name);
                    assert_eq!(
                        r.stream_i64(idx, "sample_rate"),
                        Some(22050),
                        "{}: ref audio rate",
                        f.name
                    );
                    assert_eq!(
                        st.codecpar.ch_layout,
                        ChannelLayout::from_mask(0x3),
                        "{}: audio layout",
                        f.name
                    );
                    assert_eq!(
                        r.stream_field(idx, "channel_layout"),
                        Some("stereo"),
                        "{}: ref audio layout",
                        f.name
                    );
                    // paf.c only sets nb_channels; the mask comes from the
                    // explicit AV_CHANNEL_LAYOUT_STEREO assignment upstream.
                    assert_eq!(
                        st.codecpar.ch_layout.nb_channels, 2,
                        "{}: audio channels",
                        f.name
                    );
                }
                _ => unreachable!(),
            }
        }

        let (packets, end) = demux_with_retry(&mut demux, &mut ctx, &mut io);
        assert_eq!(end, f.end, "{}: end error", f.name);
        assert_eq!(packets.len(), r.packets.len(), "{}: packet count", f.name);
        for (idx, (p, rp)) in packets.iter().zip(&r.packets).enumerate() {
            assert_eq!(
                p.stream_index, rp.stream_index,
                "{}: pkt {idx} stream",
                f.name
            );
            assert_eq!(p.size(), rp.size, "{}: pkt {idx} size", f.name);
            // av_new_packet leaves pos at -1, printed as N/A.
            assert_eq!(p.pos, rp.pos.unwrap_or(-1), "{}: pkt {idx} pos", f.name);
            assert_eq!(
                Some(p.duration),
                rp.duration,
                "{}: pkt {idx} duration",
                f.name
            );
            assert_eq!(
                p.flags & pkt_flag::KEY != 0,
                rp.flags.contains('K'),
                "{}: pkt {idx} key",
                f.name
            );
            assert_eq!(
                p.flags & pkt_flag::CORRUPT != 0,
                rp.flags.contains('C'),
                "{}: pkt {idx} corrupt",
                f.name
            );
            assert_eq!(p.pts, AV_NOPTS_VALUE, "{}: pkt {idx} pts", f.name);
            assert_eq!(p.dts, AV_NOPTS_VALUE, "{}: pkt {idx} dts", f.name);
            if let Some(hash) = &rp.data_hash {
                assert_eq!(md5_hex(p.data()), *hash, "{}: pkt {idx} md5", f.name);
            }
        }
    }
}

#[test]
fn paf_probe_heuristics() {
    let good = load_hex("tests/paf/paf_basic.paf.hex");
    assert_eq!(PafDemuxer::new().probe(&good), 100);
    // The magic is 55 bytes ("Packed Animation File V1.0\n(c) ... \x0a\x1a").
    assert_eq!(PafDemuxer::new().probe(&good[..54]), 0);
    let mut bad = good.clone();
    bad[0] = b'X';
    assert_eq!(PafDemuxer::new().probe(&bad), 0);
    assert_eq!(PafDemuxer::new().probe(&[]), 0);
}
