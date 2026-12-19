//! Differential oracle test against FFmpeg 9.1 for the Wing Commander III
//! movie demuxer (`libavformat/wc3movie.c`).
//!
//! Fixture bytes are embedded as hex under `tests/wc3movie/`; the matching
//! `*.ffprobe.txt` files are real ffprobe 9.1 output captured at dev time
//! (`ffprobe -show_format -show_streams -show_packets -show_data_hash md5`,
//! forced with `-f wc3movie` when the probe score is 0; see
//! `gen_fixtures.py`).
//!
//! `wc3movie.c` never returns AVERROR_EOF: at the end of the data it reads a
//! zero tag and returns AVERROR_INVALIDDATA once AVIO hits EOF. demux.c turns
//! that into EOF when `pb->eof_reached`, so ffprobe exits 0. The test drives
//! the demuxer directly and keeps that raw error; after a mid-stream error
//! ffprobe's find_stream_info stage retries once, so the packet collection
//! does one retry round (documented per fixture).
//!
//! Compared: container name/long name/probe score, title metadata, stream
//! parameters the demuxer owns, and the packet list (stream, size, pos, pts,
//! flags, payload MD5). `start_pts`, `dts`, `duration` and the KEY flag are
//! downstream (`avformat_find_stream_info`, `compute_pkt_fields`, demux.c).

mod common;

use common::{Reference, load_hex};
use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_PCM_S16LE, AV_CODEC_ID_XAN_WC3, AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_VIDEO,
};
use rustmpeg_codec_core::codec_par::ChannelLayout;
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_formats_raw::Wc3Demuxer;
use rustmpeg_util::{AV_NOPTS_VALUE, AVERROR_INVALIDDATA, pkt_flag};

struct Fixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    probe: i32,
    header_error: Option<i32>,
}

const FIXTURES: &[Fixture] = &[
    Fixture {
        name: "wc3_basic",
        input: "tests/wc3movie/wc3_basic.mve.hex",
        reference: "tests/wc3movie/wc3_basic.mve.ffprobe.txt",
        probe: 100,
        header_error: None,
    },
    Fixture {
        name: "wc3_vga_only",
        input: "tests/wc3movie/wc3_vga_only.mve.hex",
        reference: "tests/wc3movie/wc3_vga_only.mve.ffprobe.txt",
        probe: 100,
        header_error: None,
    },
    Fixture {
        name: "wc3_text",
        input: "tests/wc3movie/wc3_text.mve.hex",
        reference: "tests/wc3movie/wc3_text.mve.ffprobe.txt",
        probe: 100,
        header_error: None,
    },
    Fixture {
        name: "wc3_size",
        input: "tests/wc3movie/wc3_size.mve.hex",
        reference: "tests/wc3movie/wc3_size.mve.ffprobe.txt",
        probe: 100,
        header_error: None,
    },
    Fixture {
        name: "wc3_pc_chunk",
        input: "tests/wc3movie/wc3_pc_chunk.mve.hex",
        reference: "tests/wc3movie/wc3_pc_chunk.mve.ffprobe.txt",
        probe: 100,
        header_error: None,
    },
    Fixture {
        name: "wc3_empty",
        input: "tests/wc3movie/wc3_empty.mve.hex",
        reference: "tests/wc3movie/wc3_empty.mve.ffprobe.txt",
        probe: 100,
        header_error: None,
    },
    Fixture {
        name: "wc3_bad_text",
        input: "tests/wc3movie/wc3_bad_text.mve.hex",
        reference: "tests/wc3movie/wc3_bad_text.mve.ffprobe.txt",
        probe: 100,
        header_error: None,
    },
    Fixture {
        name: "wc3_text_big",
        input: "tests/wc3movie/wc3_text_big.mve.hex",
        reference: "tests/wc3movie/wc3_text_big.mve.ffprobe.txt",
        probe: 100,
        header_error: None,
    },
    Fixture {
        name: "wc3_bad_data_chunk",
        input: "tests/wc3movie/wc3_bad_data_chunk.mve.hex",
        reference: "tests/wc3movie/wc3_bad_data_chunk.mve.ffprobe.txt",
        probe: 100,
        header_error: None,
    },
    Fixture {
        name: "wc3_skip_chunks",
        input: "tests/wc3movie/wc3_skip_chunks.mve.hex",
        reference: "tests/wc3movie/wc3_skip_chunks.mve.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
    },
    Fixture {
        name: "wc3_unknown_chunk",
        input: "tests/wc3movie/wc3_unknown_chunk.mve.hex",
        reference: "tests/wc3movie/wc3_unknown_chunk.mve.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
    },
    Fixture {
        name: "wc3_bnam_short",
        input: "tests/wc3movie/wc3_bnam_short.mve.hex",
        reference: "tests/wc3movie/wc3_bnam_short.mve.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
    },
    Fixture {
        name: "wc3_bad_probe",
        input: "tests/wc3movie/wc3_bad_probe.mve.hex",
        reference: "tests/wc3movie/wc3_bad_probe.mve.ffprobe.txt",
        probe: 0,
        header_error: Some(AVERROR_INVALIDDATA),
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

/// Drive the demuxer the way ffprobe does: collect until the first error,
/// then retry once (find_stream_info consumes the error before the packet
/// listing starts).
fn demux_with_retry(
    demux: &mut dyn InputFormat,
    ctx: &mut AVFormatContext,
    io: &mut MemoryIo,
) -> (Vec<rustmpeg_util::AVPacket>, i32) {
    let mut packets = Vec::new();
    let mut end = 0;
    for round in 0..2 {
        loop {
            match demux.read_packet(ctx, io) {
                Ok(p) => packets.push(p),
                Err(e) => {
                    end = e;
                    break;
                }
            }
        }
        if round == 1 {
            break;
        }
    }
    (packets, end)
}

#[test]
fn oracle_wc3movie_demux() {
    for f in FIXTURES {
        let data = load_hex(f.input);
        let r = Reference::parse(f.reference);
        let mut demux = Wc3Demuxer::new();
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

        assert_eq!(ctx.format_name, "wc3movie", "{}: format name", f.name);
        assert_eq!(
            ctx.format_long_name, "Wing Commander III movie",
            "{}: long name",
            f.name
        );
        assert_eq!(
            r.format_field("format_name"),
            Some("wc3movie"),
            "{}: ref format",
            f.name
        );
        assert_eq!(
            r.format_field("format_long_name"),
            Some("Wing Commander III movie"),
            "{}: ref long",
            f.name
        );
        assert_eq!(
            r.format_field("probe_score"),
            Some(f.probe.to_string().as_str()),
            "{}: ref probe",
            f.name
        );
        // BNAM -> AVFormatContext.metadata "title".
        let title = ctx.metadata.as_ref().and_then(|m| {
            m.get("title", None, 0)
                .map(|e| e.value.clone().unwrap_or_default())
        });
        assert_eq!(
            title.as_deref(),
            r.format_field("TAG:title"),
            "{}: title",
            f.name
        );

        assert_eq!(ctx.streams.len(), 2, "{}: stream count", f.name);
        assert_eq!(r.streams.len(), 2, "{}: ref stream count", f.name);
        for (idx, st) in ctx.streams.iter().enumerate() {
            assert_eq!(st.index, idx as i32, "{}: st {idx} index", f.name);
            assert_eq!(st.pts_wrap_bits, 33, "{}: st {idx} pts wrap", f.name);
            assert_eq!(
                st.time_base,
                r.time_base(idx),
                "{}: st {idx} time base",
                f.name
            );
            // wc3movie.c never sets start_time; ffprobe's 0 comes from
            // avformat_find_stream_info.
            assert_eq!(st.start_time, AV_NOPTS_VALUE, "{}: st {idx} start", f.name);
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
                        st.codecpar.codec_id, AV_CODEC_ID_XAN_WC3,
                        "{}: video codec",
                        f.name
                    );
                    assert_eq!(
                        r.stream_field(idx, "codec_name"),
                        Some("xan_wc3"),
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
                        st.codecpar.codec_id, AV_CODEC_ID_PCM_S16LE,
                        "{}: audio codec",
                        f.name
                    );
                    assert_eq!(
                        r.stream_field(idx, "codec_name"),
                        Some("pcm_s16le"),
                        "{}: ref audio codec",
                        f.name
                    );
                    assert_eq!(st.codecpar.codec_tag, 1, "{}: audio tag", f.name);
                    assert_eq!(
                        r.stream_field(idx, "codec_tag"),
                        Some("0x0001"),
                        "{}: ref audio tag",
                        f.name
                    );
                    assert_eq!(st.codecpar.sample_rate, 22050, "{}: audio rate", f.name);
                    assert_eq!(
                        r.stream_i64(idx, "sample_rate"),
                        Some(22050),
                        "{}: ref audio rate",
                        f.name
                    );
                    assert_eq!(
                        st.codecpar.ch_layout,
                        ChannelLayout::from_mask(0x4),
                        "{}: audio layout",
                        f.name
                    );
                    assert_eq!(
                        r.stream_field(idx, "channel_layout"),
                        Some("mono"),
                        "{}: ref audio layout",
                        f.name
                    );
                    assert_eq!(
                        st.codecpar.bits_per_coded_sample, 16,
                        "{}: audio bits",
                        f.name
                    );
                    assert_eq!(
                        r.stream_i64(idx, "bits_per_sample"),
                        Some(16),
                        "{}: ref audio bits",
                        f.name
                    );
                    // wc3movie.c: block_align = 16 bits * channels (= 16).
                    assert_eq!(st.codecpar.block_align, 16, "{}: audio block align", f.name);
                    assert_eq!(st.codecpar.bit_rate, 352_800, "{}: audio bit rate", f.name);
                    assert_eq!(
                        r.stream_i64(idx, "bit_rate"),
                        Some(352_800),
                        "{}: ref audio bit rate",
                        f.name
                    );
                }
                _ => unreachable!(),
            }
        }

        let (packets, end) = demux_with_retry(&mut demux, &mut ctx, &mut io);
        assert_eq!(end, AVERROR_INVALIDDATA, "{}: end error", f.name);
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
            assert_eq!(
                p.flags & pkt_flag::CORRUPT != 0,
                rp.flags.contains('C'),
                "{}: pkt {idx} corrupt",
                f.name
            );
            // wc3movie.c never flags packets KEY; demux.c adds it for PCM.
            assert_eq!(p.flags & pkt_flag::KEY, 0, "{}: pkt {idx} key", f.name);
            // duration is interpolated by compute_pkt_fields().
            assert_eq!(p.duration, 0, "{}: pkt {idx} duration", f.name);
            assert_eq!(p.dts, AV_NOPTS_VALUE, "{}: pkt {idx} dts", f.name);
            if let Some(hash) = &rp.data_hash {
                assert_eq!(md5_hex(p.data()), *hash, "{}: pkt {idx} md5", f.name);
            }
        }
    }
}

#[test]
fn wc3_probe_heuristics() {
    let good = load_hex("tests/wc3movie/wc3_basic.mve.hex");
    assert_eq!(Wc3Demuxer::new().probe(&good), 100);
    assert_eq!(Wc3Demuxer::new().probe(&good[..11]), 0);
    // FORM at 0 but not MOVE at 8.
    let mut bad = good.clone();
    bad[8] = b'X';
    assert_eq!(Wc3Demuxer::new().probe(&bad), 0);
    assert_eq!(Wc3Demuxer::new().probe(&[]), 0);
}
