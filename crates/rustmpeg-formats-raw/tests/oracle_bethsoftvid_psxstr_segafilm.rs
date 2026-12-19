//! Differential oracle tests against FFmpeg 9.1 (Gyan full build) for three
//! small demuxers ported from release/9.1:
//!
//! * Bethesda Softworks VID (`libavformat/bethsoftvid.c`)
//! * Sony PlayStation STR (`libavformat/psxstr.c`)
//! * Sega FILM / CPK (`libavformat/segafilm.c`)
//!
//! Fixture bytes are embedded as hex under `tests/<fmt>/`; the matching
//! `*.ffprobe.txt` files are real ffprobe 9.1 output captured by each
//! directory's `gen_fixtures.py` (`ffprobe -v error -show_format
//! -show_streams -show_packets -show_data_hash md5`, then `[rc=N]` and the
//! stderr). None of the three formats has a muxer in FFmpeg 9.1, so there is
//! no byte-identical mux reference to produce.
//!
//! What is compared is only what the demuxer owns: header-created stream
//! fields, packet size/pos/payload hash and the timestamps each demuxer sets
//! itself. `demux.c` interpolates missing pts/dts/duration
//! (`compute_pkt_fields`) and adds the KEY flag for intra-only codecs
//! (`ff_is_intra_only`), so those downstream values are asserted to stay at
//! the AVPacket defaults (or checked against the port's own literal logic)
//! instead of against ffprobe.

mod common;

use common::{load_hex, Reference};
use rustmpeg_codec_core::codec_id::{
    AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_ADPCM_ADX, AV_CODEC_ID_ADPCM_XA,
    AV_CODEC_ID_BETHSOFTVID, AV_CODEC_ID_MDEC, AV_CODEC_ID_PCM_S16BE_PLANAR, AV_CODEC_ID_PCM_S8,
    AV_CODEC_ID_PCM_U8, AV_CODEC_ID_RAWVIDEO,
};
use rustmpeg_codec_core::codec_par::ChannelLayout;
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_formats_raw::{BethsoftVidDemuxer, SegafilmDemuxer, StrDemuxer};
use rustmpeg_util::hashes::AvMd5;
use rustmpeg_util::{pkt_flag, AVERROR_EOF, AVERROR_INVALIDDATA, AV_NOPTS_VALUE};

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
// bethsoftvid.c
// ---------------------------------------------------------------------------

struct BvFixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    probe: i32,
    header_error: Option<i32>,
    end: i32,
}

const BV_FIXTURES: &[BvFixture] = &[
    BvFixture {
        name: "bv_basic",
        input: "tests/bethsoftvid/bv_basic.vid.hex",
        reference: "tests/bethsoftvid/bv_basic.vid.ffprobe.txt",
        probe: 100,
        header_error: None,
        end: AVERROR_INVALIDDATA,
    },
    BvFixture {
        name: "bv_video_first",
        input: "tests/bethsoftvid/bv_video_first.vid.hex",
        reference: "tests/bethsoftvid/bv_video_first.vid.ffprobe.txt",
        probe: 100,
        header_error: None,
        end: AVERROR_INVALIDDATA,
    },
    BvFixture {
        name: "bv_bad_size",
        input: "tests/bethsoftvid/bv_bad_size.vid.hex",
        reference: "tests/bethsoftvid/bv_bad_size.vid.ffprobe.txt",
        probe: 100,
        header_error: Some(-22),
        end: 0,
    },
];

#[test]
fn oracle_bethsoftvid_demux() {
    for f in BV_FIXTURES {
        let data = load_hex(f.input);
        let r = Reference::parse(f.reference);
        let mut demux = BethsoftVidDemuxer::new();
        assert_eq!(demux.probe(&data), f.probe, "{}: probe", f.name);

        let mut ctx = AVFormatContext::new(f.name);
        let mut io = MemoryIo::from_slice(&data);
        if let Err(e) = demux.read_header(&mut ctx, &mut io) {
            assert_eq!(Some(e), f.header_error, "{}: header error", f.name);
            assert_eq!(r.rc, 1, "{}: ffprobe should fail too", f.name);
            continue;
        }
        assert_eq!(f.header_error, None, "{}: unexpected header success", f.name);

        assert_eq!(ctx.format_name, "bethsoftvid", "{}: format name", f.name);
        assert_eq!(
            ctx.format_long_name, "Bethesda Softworks VID",
            "{}: long name", f.name
        );
        assert_eq!(r.format_field("format_name"), Some("bethsoftvid"));
        assert_eq!(r.format_field("probe_score"), Some("100"));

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
            let pos = if p.pos == -1 { None } else { Some(p.pos) };
            assert_eq!(pos, rp.pos, "{}: pkt {idx} pos", f.name);
            assert_eq!(
                p.flags & pkt_flag::KEY != 0,
                rp.flags.contains('K'),
                "{}: pkt {idx} key",
                f.name
            );
            // The demuxer sets duration on every packet and never touches
            // pts/dts (demux.c interpolates them). A zero demuxer duration is
            // replaced by demux.c's guess, so only non-zero values are
            // comparable.
            if p.duration != 0 {
                assert_eq!(p.duration, rp.duration.unwrap_or(0), "{}: pkt {idx} duration", f.name);
            }
            assert_eq!(p.pts, AV_NOPTS_VALUE, "{}: pkt {idx} pts", f.name);
            assert_eq!(p.dts, AV_NOPTS_VALUE, "{}: pkt {idx} dts", f.name);
            if let Some(hash) = &rp.data_hash {
                assert_eq!(md5_hex(p.data()), *hash, "{}: pkt {idx} md5", f.name);
            }
            if rp.side_data.iter().any(|s| s == "Palette") {
                let pal = p
                    .side_data
                    .iter()
                    .find(|(t, _)| *t == rustmpeg_codec_core::avcodec::AV_PKT_DATA_PALETTE as i32)
                    .expect("palette side data");
                assert_eq!(pal.1.len(), 768, "{}: pkt {idx} palette size", f.name);
            }
        }

        // Streams are created lazily from the first packet of each kind
        // (AVFMTCTX_NOHEADER), so compare them only after the packet loop.
        assert_eq!(ctx.streams.len(), r.streams.len(), "{}: stream count", f.name);
        for (i, st) in ctx.streams.iter().enumerate() {
            let want_tb = r.time_base(i);
            assert_eq!(st.time_base, want_tb, "{}: stream {i} time base", f.name);
            match st.codecpar.codec_type {
                AVMEDIA_TYPE_AUDIO => {
                    assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_PCM_U8);
                    assert_eq!(r.stream_field(i, "codec_name"), Some("pcm_u8"));
                    assert_eq!(st.codecpar.ch_layout, ChannelLayout::from_mask(0x4));
                    assert_eq!(r.stream_field(i, "channel_layout"), Some("mono"));
                    assert_eq!(
                        st.codecpar.sample_rate,
                        r.stream_field(i, "sample_rate").unwrap().parse::<i32>().unwrap()
                    );
                    assert_eq!(st.codecpar.bits_per_coded_sample, 8);
                    assert_eq!(
                        st.codecpar.bit_rate,
                        r.stream_field(i, "bit_rate").unwrap().parse::<i64>().unwrap()
                    );
                    assert_eq!(st.start_time, 0, "{}: audio start time", f.name);
                }
                AVMEDIA_TYPE_VIDEO => {
                    assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_BETHSOFTVID);
                    assert_eq!(r.stream_field(i, "codec_name"), Some("bethsoftvid"));
                    assert_eq!(
                        st.codecpar.width,
                        r.stream_field(i, "width").unwrap().parse::<i32>().unwrap()
                    );
                    assert_eq!(
                        st.codecpar.height,
                        r.stream_field(i, "height").unwrap().parse::<i32>().unwrap()
                    );
                }
                other => panic!("{}: unexpected stream type {other}", f.name),
            }
        }
    }
}

// ---------------------------------------------------------------------------
// psxstr.c
// ---------------------------------------------------------------------------

struct StrFixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    probe: i32,
    end: i32,
}

const STR_FIXTURES: &[StrFixture] = &[
    StrFixture {
        name: "psx_basic",
        input: "tests/psxstr/psx_basic.str.hex",
        reference: "tests/psxstr/psx_basic.str.ffprobe.txt",
        probe: 50,
        end: AVERROR_EOF,
    },
    StrFixture {
        name: "psx_riff",
        input: "tests/psxstr/psx_riff.str.hex",
        reference: "tests/psxstr/psx_riff.str.ffprobe.txt",
        probe: 50,
        end: AVERROR_EOF,
    },
    StrFixture {
        name: "psx_trunc",
        input: "tests/psxstr/psx_trunc.str.hex",
        reference: "tests/psxstr/psx_trunc.str.ffprobe.txt",
        probe: 50,
        end: AVERROR_INVALIDDATA,
    },
];

#[test]
fn oracle_psxstr_demux() {
    for f in STR_FIXTURES {
        let data = load_hex(f.input);
        let r = Reference::parse(f.reference);
        let mut demux = StrDemuxer::new();
        assert_eq!(demux.probe(&data), f.probe, "{}: probe", f.name);

        let mut ctx = AVFormatContext::new(f.name);
        let mut io = MemoryIo::from_slice(&data);
        demux.read_header(&mut ctx, &mut io).unwrap();

        assert_eq!(ctx.format_name, "psxstr", "{}: format name", f.name);
        assert_eq!(ctx.format_long_name, "Sony Playstation STR");
        assert_eq!(r.format_field("format_name"), Some("psxstr"));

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
            let pos = if p.pos == -1 { None } else { Some(p.pos) };
            assert_eq!(pos, rp.pos, "{}: pkt {idx} pos", f.name);
            if let Some(hash) = &rp.data_hash {
                assert_eq!(md5_hex(p.data()), *hash, "{}: pkt {idx} md5", f.name);
            }
            // The demuxer never sets pts/dts/flags; only audio packets get
            // duration = 1. ffprobe's KEY flag and video duration come from
            // demux.c (intra-only codec + compute_pkt_fields).
            assert_eq!(p.pts, AV_NOPTS_VALUE, "{}: pkt {idx} pts", f.name);
            assert_eq!(p.dts, AV_NOPTS_VALUE, "{}: pkt {idx} dts", f.name);
            assert_eq!(p.flags & pkt_flag::KEY, 0, "{}: pkt {idx} flags", f.name);
            let is_audio = ctx.streams[p.stream_index as usize].codecpar.codec_type
                == AVMEDIA_TYPE_AUDIO;
            if is_audio {
                assert_eq!(p.duration, 1, "{}: pkt {idx} duration", f.name);
                assert_eq!(rp.duration, Some(1));
            } else {
                assert_eq!(p.duration, 0, "{}: pkt {idx} duration", f.name);
            }
        }

        // Streams are created lazily from the first packet of each kind
        // (AVFMTCTX_NOHEADER), so compare them only after the packet loop.
        assert_eq!(ctx.streams.len(), r.streams.len(), "{}: stream count", f.name);
        for (i, st) in ctx.streams.iter().enumerate() {
            assert_eq!(st.time_base, r.time_base(i), "{}: stream {i} time base", f.name);
            match st.codecpar.codec_type {
                AVMEDIA_TYPE_AUDIO => {
                    assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_ADPCM_XA);
                    assert_eq!(r.stream_field(i, "codec_name"), Some("adpcm_xa"));
                    assert_eq!(
                        st.codecpar.sample_rate,
                        r.stream_field(i, "sample_rate").unwrap().parse::<i32>().unwrap()
                    );
                    assert_eq!(
                        st.codecpar.ch_layout.nb_channels,
                        r.stream_field(i, "channels").unwrap().parse::<i32>().unwrap()
                    );
                    assert_eq!(st.codecpar.block_align, 128);
                    assert_eq!(st.codecpar.codec_tag, 0);
                    assert_eq!(st.start_time, 0, "{}: audio start time", f.name);
                }
                AVMEDIA_TYPE_VIDEO => {
                    assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_MDEC);
                    assert_eq!(r.stream_field(i, "codec_name"), Some("mdec"));
                    assert_eq!(
                        st.codecpar.width,
                        r.stream_field(i, "width").unwrap().parse::<i32>().unwrap()
                    );
                    assert_eq!(
                        st.codecpar.height,
                        r.stream_field(i, "height").unwrap().parse::<i32>().unwrap()
                    );
                    assert_eq!(st.codecpar.codec_tag, 0);
                }
                other => panic!("{}: unexpected stream type {other}", f.name),
            }
        }
    }
}

#[test]
fn psxstr_bad_frame_params_are_dropped() {
    let data = load_hex("tests/psxstr/psx_badframe.str.hex");
    let mut demux = StrDemuxer::new();
    // The probe rejects the file (one sector has frame_size > count * chunk),
    // so ffprobe never opens it; drive the demuxer directly.
    assert_eq!(demux.probe(&data), 0);
    let mut ctx = AVFormatContext::new("psx_badframe");
    let mut io = MemoryIo::from_slice(&data);
    demux.read_header(&mut ctx, &mut io).unwrap();
    let pkt = demux.read_packet(&mut ctx, &mut io).unwrap();
    assert_eq!(pkt.size(), 64, "valid frame after the dropped sector");
    assert_eq!(pkt.stream_index, 0);
    assert_eq!(demux.read_packet(&mut ctx, &mut io).unwrap_err(), AVERROR_EOF);
}

// ---------------------------------------------------------------------------
// segafilm.c
// ---------------------------------------------------------------------------

struct FilmFixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    probe: i32,
    header_error: Option<i32>,
    end: i32,
}

const FILM_FIXTURES: &[FilmFixture] = &[
    FilmFixture {
        name: "film_basic",
        input: "tests/segafilm/film_basic.cpk.hex",
        reference: "tests/segafilm/film_basic.cpk.ffprobe.txt",
        probe: 100,
        header_error: None,
        end: AVERROR_EOF,
    },
    FilmFixture {
        name: "film_lemmings",
        input: "tests/segafilm/film_lemmings.film.hex",
        reference: "tests/segafilm/film_lemmings.film.ffprobe.txt",
        probe: 100,
        header_error: None,
        end: AVERROR_EOF,
    },
    FilmFixture {
        name: "film_adx",
        input: "tests/segafilm/film_adx.cpk.hex",
        reference: "tests/segafilm/film_adx.cpk.ffprobe.txt",
        probe: 100,
        header_error: None,
        end: AVERROR_EOF,
    },
    FilmFixture {
        name: "film_badstab",
        input: "tests/segafilm/film_badstab.cpk.hex",
        reference: "tests/segafilm/film_badstab.cpk.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
    },
];

#[test]
fn oracle_segafilm_demux() {
    for f in FILM_FIXTURES {
        let data = load_hex(f.input);
        let r = Reference::parse(f.reference);
        let mut demux = SegafilmDemuxer::new();
        assert_eq!(demux.probe(&data), f.probe, "{}: probe", f.name);

        let mut ctx = AVFormatContext::new(f.name);
        let mut io = MemoryIo::from_slice(&data);
        if let Err(e) = demux.read_header(&mut ctx, &mut io) {
            assert_eq!(Some(e), f.header_error, "{}: header error", f.name);
            assert_eq!(r.rc, 1, "{}: ffprobe should fail too", f.name);
            continue;
        }
        assert_eq!(f.header_error, None, "{}: unexpected header success", f.name);

        assert_eq!(ctx.format_name, "film_cpk", "{}: format name", f.name);
        assert_eq!(ctx.format_long_name, "Sega FILM / CPK");
        assert_eq!(r.format_field("format_name"), Some("film_cpk"));

        assert_eq!(ctx.streams.len(), r.streams.len(), "{}: stream count", f.name);
        for (i, st) in ctx.streams.iter().enumerate() {
            assert_eq!(st.time_base, r.time_base(i), "{}: stream {i} time base", f.name);
            switch_stream(f.name, i, st, &r);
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
            let pos = if p.pos == -1 { None } else { Some(p.pos) };
            assert_eq!(pos, rp.pos, "{}: pkt {idx} pos", f.name);
            // pts/dts/duration are set by the demuxer from the sample table,
            // except the duration of the last packet of each stream: there is
            // no next sample, so the demuxer leaves it 0 and ffprobe's value
            // comes from compute_pkt_fields().
            assert_eq!(Some(p.pts), rp.pts, "{}: pkt {idx} pts", f.name);
            assert_eq!(Some(p.dts), rp.dts, "{}: pkt {idx} dts", f.name);
            let has_next_same = r.packets[idx + 1..]
                .iter()
                .any(|q| q.stream_index == rp.stream_index);
            if has_next_same {
                assert_eq!(p.duration, rp.duration.unwrap_or(0), "{}: pkt {idx} duration", f.name);
            } else {
                assert_eq!(p.duration, 0, "{}: pkt {idx} last duration", f.name);
            }
            if let Some(hash) = &rp.data_hash {
                assert_eq!(md5_hex(p.data()), *hash, "{}: pkt {idx} md5", f.name);
            }
        }

        // Keyframe bookkeeping is literal: the high timestamp bit clears it.
        // (demux.c adds KEY for the intra-only video codec, so ffprobe always
        // prints K and cannot be used for this assertion.)
        if f.name == "film_basic" {
            assert!(packets[0].flags & pkt_flag::KEY != 0);
            assert!(packets[2].flags & pkt_flag::KEY == 0);
            assert_eq!(ctx.streams[0].duration, 2);
            assert_eq!(ctx.streams[1].duration, 6);
        }
        if f.name == "film_lemmings" {
            assert_eq!(ctx.streams[1].duration, 8);
        }
        if f.name == "film_adx" {
            assert_eq!(ctx.streams[1].duration, 32);
        }
    }
}

fn switch_stream(
    name: &str,
    i: usize,
    st: &rustmpeg_format_core::context::AVStream,
    r: &Reference,
) {
    match st.codecpar.codec_type {
        AVMEDIA_TYPE_VIDEO => {
            assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_RAWVIDEO, "{name}: video id");
            assert_eq!(r.stream_field(i, "codec_name"), Some("rawvideo"));
            assert_eq!(st.codecpar.codec_tag, 0, "{name}: video tag");
            assert_eq!(
                st.codecpar.width,
                r.stream_field(i, "width").unwrap().parse::<i32>().unwrap(),
                "{name}: width"
            );
            assert_eq!(
                st.codecpar.height,
                r.stream_field(i, "height").unwrap().parse::<i32>().unwrap(),
                "{name}: height"
            );
            assert_eq!(st.codecpar.format, rustmpeg_util::pixfmt::AV_PIX_FMT_RGB24);
        }
        AVMEDIA_TYPE_AUDIO => {
            assert_eq!(st.codecpar.codec_tag, 1, "{name}: audio tag");
            assert_eq!(
                st.codecpar.ch_layout.nb_channels,
                r.stream_field(i, "channels").unwrap().parse::<i32>().unwrap(),
                "{name}: channels"
            );
            assert_eq!(
                st.codecpar.sample_rate,
                r.stream_field(i, "sample_rate").unwrap().parse::<i32>().unwrap(),
                "{name}: rate"
            );
            match st.codecpar.codec_id {
                AV_CODEC_ID_PCM_S16BE_PLANAR => {
                    assert_eq!(r.stream_field(i, "codec_name"), Some("pcm_s16be_planar"));
                    assert_eq!(st.codecpar.bits_per_coded_sample, 16);
                    assert_eq!(st.codecpar.block_align, 4);
                }
                AV_CODEC_ID_PCM_S8 => {
                    assert_eq!(r.stream_field(i, "codec_name"), Some("pcm_s8"));
                    assert_eq!(st.codecpar.bits_per_coded_sample, 8);
                    assert_eq!(st.codecpar.block_align, 1);
                }
                AV_CODEC_ID_ADPCM_ADX => {
                    assert_eq!(r.stream_field(i, "codec_name"), Some("adpcm_adx"));
                    assert_eq!(st.codecpar.bits_per_coded_sample, 4);
                    assert_eq!(st.codecpar.block_align, 36);
                }
                other => panic!("{name}: unexpected audio codec {other}"),
            }
            let want_rate = i64::from(st.codecpar.ch_layout.nb_channels)
                * i64::from(st.codecpar.sample_rate)
                * i64::from(st.codecpar.bits_per_coded_sample);
            assert_eq!(st.codecpar.bit_rate, want_rate, "{name}: bit rate");
        }
        other => panic!("{name}: unexpected stream type {other}"),
    }
}
