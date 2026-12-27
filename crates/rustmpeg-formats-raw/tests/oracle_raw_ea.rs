//! Differential oracle test against FFmpeg 9.1 (Gyan full build) for the
//! Electronic Arts Multimedia demuxer ported from release/9.1
//! (`libavformat/electronicarts.c`, `ff_ea_demuxer`).
//!
//! Fixture bytes are embedded as hex under `tests/ea/`; the matching
//! `*.ffprobe.txt` files are real ffprobe 9.1 output (`ffprobe -f ea
//! -show_format -show_streams -show_packets`) captured by `gen_fixtures.py`.
//! EA has no muxer in FFmpeg 9.1, so the files are crafted from the C header
//! logic.
//!
//! Field ownership (what the demuxer sets vs. what `avformat_find_stream_info`
//! / the decoders rewrite afterwards):
//!
//! * Compared against ffprobe: `codec_id`, `codec_tag`, `sample_rate`,
//!   `channels`, `bit_rate`, and `time_base` whenever the demuxer sets it and
//!   the decoder keeps it (all audio; CMV/MDEC/TGQ/TQI/VP6 video). Packets:
//!   `stream_index`, `size`, `pos`, the demuxer-owned `AV_PKT_FLAG_KEY`
//!   (video only; demux.c adds KEY to audio), `AV_PKT_FLAG_CORRUPT`, the
//!   demuxer-owned audio `duration`, and the packet time base. `pts`/`dts`
//!   are interpolated by demux.c, so the demuxer must leave them at
//!   `AV_NOPTS_VALUE`.
//! * TGV/MPEG-2 leave the video time base unset (0/1) and MAD's is rewritten
//!   by its decoder (51877/1000); MDEC's width/height and the ADPCM
//!   `bits_per_coded_sample` are likewise decoder-owned. Those are checked
//!   directly against the C values in `ea_demuxer_owned_fields`.
//!
//! `ea_two_segments` exercises the `AVERROR(EAGAIN)` return: the `SEND`
//! ending tag scans forward to the next `SCHl` and the caller retries.

mod common;

use common::{Reference, load_hex};
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_format_core::format::AVERROR_EAGAIN;
use rustmpeg_formats_raw::electronicarts::{EaDemuxer, probe_bytes};
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AV_NOPTS_VALUE, AVRational, pkt_flag};

struct Fixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    probe: i32,
    header_error: Option<i32>,
    /// Expected error after the last packet (successful headers).
    end: Option<i32>,
    /// Set the `merge_alpha` AVOption (VP6A).
    merge_alpha: bool,
}

const FIXTURES: &[Fixture] = &[
    Fixture { name: "ea_schl_pcm", input: "tests/ea/ea_schl_pcm.ea.hex", reference: "tests/ea/ea_schl_pcm.ea.ffprobe.txt", probe: 100, header_error: None, end: Some(AVERROR_EOF), merge_alpha: false },
    Fixture { name: "ea_schl_adpcm_r1", input: "tests/ea/ea_schl_adpcm_r1.ea.hex", reference: "tests/ea/ea_schl_adpcm_r1.ea.ffprobe.txt", probe: 100, header_error: None, end: Some(AVERROR_EOF), merge_alpha: false },
    Fixture { name: "ea_schl_adpcm_r2", input: "tests/ea/ea_schl_adpcm_r2.ea.hex", reference: "tests/ea/ea_schl_adpcm_r2.ea.ffprobe.txt", probe: 100, header_error: None, end: Some(AVERROR_EOF), merge_alpha: false },
    Fixture { name: "ea_schl_adpcm_r3", input: "tests/ea/ea_schl_adpcm_r3.ea.hex", reference: "tests/ea/ea_schl_adpcm_r3.ea.ffprobe.txt", probe: 100, header_error: None, end: Some(AVERROR_EOF), merge_alpha: false },
    Fixture { name: "ea_sead", input: "tests/ea/ea_sead.ea.hex", reference: "tests/ea/ea_sead.ea.ffprobe.txt", probe: 100, header_error: None, end: Some(AVERROR_EOF), merge_alpha: false },
    Fixture { name: "ea_eacs_pcm", input: "tests/ea/ea_eacs_pcm.ea.hex", reference: "tests/ea/ea_eacs_pcm.ea.ffprobe.txt", probe: 100, header_error: None, end: Some(AVERROR_EOF), merge_alpha: false },
    Fixture { name: "ea_eacs_adpcm", input: "tests/ea/ea_eacs_adpcm.ea.hex", reference: "tests/ea/ea_eacs_adpcm.ea.ffprobe.txt", probe: 100, header_error: None, end: Some(AVERROR_EOF), merge_alpha: false },
    Fixture { name: "ea_eacs_mulaw", input: "tests/ea/ea_eacs_mulaw.ea.hex", reference: "tests/ea/ea_eacs_mulaw.ea.ffprobe.txt", probe: 100, header_error: None, end: Some(AVERROR_EOF), merge_alpha: false },
    Fixture { name: "ea_cmv", input: "tests/ea/ea_cmv.ea.hex", reference: "tests/ea/ea_cmv.ea.ffprobe.txt", probe: 100, header_error: None, end: Some(AVERROR_EOF), merge_alpha: false },
    Fixture { name: "ea_tgv", input: "tests/ea/ea_tgv.ea.hex", reference: "tests/ea/ea_tgv.ea.ffprobe.txt", probe: 100, header_error: None, end: Some(AVERROR_EOF), merge_alpha: false },
    Fixture { name: "ea_mdec", input: "tests/ea/ea_mdec.ea.hex", reference: "tests/ea/ea_mdec.ea.ffprobe.txt", probe: 100, header_error: None, end: Some(AVERROR_EOF), merge_alpha: false },
    Fixture { name: "ea_mad", input: "tests/ea/ea_mad.ea.hex", reference: "tests/ea/ea_mad.ea.ffprobe.txt", probe: 100, header_error: None, end: Some(AVERROR_EOF), merge_alpha: false },
    Fixture { name: "ea_mpeg2", input: "tests/ea/ea_mpeg2.ea.hex", reference: "tests/ea/ea_mpeg2.ea.ffprobe.txt", probe: 100, header_error: None, end: Some(AVERROR_EOF), merge_alpha: false },
    // pQGT/pIQT are not in ea_probe's tag list (extension-detected formats).
    Fixture { name: "ea_tgq", input: "tests/ea/ea_tgq.ea.hex", reference: "tests/ea/ea_tgq.ea.ffprobe.txt", probe: 0, header_error: None, end: Some(AVERROR_EOF), merge_alpha: false },
    Fixture { name: "ea_tqi", input: "tests/ea/ea_tqi.ea.hex", reference: "tests/ea/ea_tqi.ea.ffprobe.txt", probe: 0, header_error: None, end: Some(AVERROR_EOF), merge_alpha: false },
    Fixture { name: "ea_vp6", input: "tests/ea/ea_vp6.ea.hex", reference: "tests/ea/ea_vp6.ea.ffprobe.txt", probe: 100, header_error: None, end: Some(AVERROR_EOF), merge_alpha: false },
    Fixture { name: "ea_vp6a_merge", input: "tests/ea/ea_vp6a_merge.ea.hex", reference: "tests/ea/ea_vp6a_merge.ea.ffprobe.txt", probe: 100, header_error: None, end: Some(AVERROR_EOF), merge_alpha: false },
    Fixture { name: "ea_av", input: "tests/ea/ea_av.ea.hex", reference: "tests/ea/ea_av.ea.ffprobe.txt", probe: 100, header_error: None, end: Some(AVERROR_EOF), merge_alpha: false },
    Fixture { name: "ea_big_endian", input: "tests/ea/ea_big_endian.ea.hex", reference: "tests/ea/ea_big_endian.ea.ffprobe.txt", probe: 100, header_error: None, end: Some(AVERROR_EOF), merge_alpha: false },
    Fixture { name: "ea_two_segments", input: "tests/ea/ea_two_segments.ea.hex", reference: "tests/ea/ea_two_segments.ea.ffprobe.txt", probe: 100, header_error: None, end: Some(AVERROR_EOF), merge_alpha: false },
    Fixture { name: "ea_trunc", input: "tests/ea/ea_trunc.ea.hex", reference: "tests/ea/ea_trunc.ea.ffprobe.txt", probe: 100, header_error: None, end: Some(AVERROR_EOF), merge_alpha: false },
    Fixture { name: "ea_bad_size", input: "tests/ea/ea_bad_size.ea.hex", reference: "tests/ea/ea_bad_size.ea.ffprobe.txt", probe: 0, header_error: Some(AVERROR_INVALIDDATA), end: None, merge_alpha: false },
    Fixture { name: "ea_badmagic", input: "tests/ea/ea_badmagic.ea.hex", reference: "tests/ea/ea_badmagic.ea.ffprobe.txt", probe: 0, header_error: Some(AVERROR_INVALIDDATA), end: None, merge_alpha: false },
    Fixture { name: "ea_empty", input: "tests/ea/ea_empty.ea.hex", reference: "tests/ea/ea_empty.ea.ffprobe.txt", probe: 0, header_error: Some(AVERROR_INVALIDDATA), end: None, merge_alpha: false },
    Fixture { name: "ea_nocodec", input: "tests/ea/ea_nocodec.ea.hex", reference: "tests/ea/ea_nocodec.ea.ffprobe.txt", probe: 0, header_error: Some(AVERROR_INVALIDDATA), end: None, merge_alpha: false },
];

fn codec_id_for_name(name: &str) -> i32 {
    match name {
        "pcm_s16le" => AV_CODEC_ID_PCM_S16LE,
        "pcm_mulaw" => AV_CODEC_ID_PCM_MULAW,
        "adpcm_ea_r1" => AV_CODEC_ID_ADPCM_EA_R1,
        "adpcm_ea_r2" => AV_CODEC_ID_ADPCM_EA_R2,
        "adpcm_ea_r3" => AV_CODEC_ID_ADPCM_EA_R3,
        "adpcm_ima_ea_sead" => AV_CODEC_ID_ADPCM_IMA_EA_SEAD,
        "adpcm_ima_ea_eacs" => AV_CODEC_ID_ADPCM_IMA_EA_EACS,
        "cmv" => AV_CODEC_ID_CMV,
        "tgv" => AV_CODEC_ID_TGV,
        "mdec" => AV_CODEC_ID_MDEC,
        "mad" => AV_CODEC_ID_MAD,
        "mpeg2video" => AV_CODEC_ID_MPEG2VIDEO,
        "tgq" => AV_CODEC_ID_TGQ,
        "tqi" => AV_CODEC_ID_TQI,
        "vp6" => AV_CODEC_ID_VP6,
        "vp6a" => AV_CODEC_ID_VP6A,
        other => panic!("unmapped oracle codec name {other}"),
    }
}

fn tag_from_ref(v: &str) -> u32 {
    u32::from_str_radix(v.trim_start_matches("0x"), 16).unwrap()
}

/// Open a fixture: build the demuxer (with `merge_alpha`), run `read_header`.
fn open(f: &Fixture, data: &[u8]) -> (EaDemuxer, AVFormatContext, MemoryIo) {
    let mut demux = EaDemuxer::new();
    demux.merge_alpha = f.merge_alpha;
    let mut ctx = AVFormatContext::new(f.name);
    let mut io = MemoryIo::from_slice(data);
    demux
        .read_header(&mut ctx, &mut io)
        .unwrap_or_else(|e| panic!("{}: read_header error {e}", f.name));
    (demux, ctx, io)
}

/// `ea_probe` / `ea_read_header` / `ea_read_packet` vs ffprobe 9.1.
#[test]
fn oracle_ea_demux() {
    for f in FIXTURES {
        let data = load_hex(f.input);
        let r = Reference::parse(f.reference);
        let mut demux = EaDemuxer::new();
        demux.merge_alpha = f.merge_alpha;
        assert_eq!(demux.probe(&data), f.probe, "{}: probe", f.name);
        assert_eq!(probe_bytes(&data), f.probe, "{}: probe_bytes", f.name);

        let mut ctx = AVFormatContext::new(f.name);
        let mut io = MemoryIo::from_slice(&data);
        if let Err(e) = demux.read_header(&mut ctx, &mut io) {
            assert_eq!(Some(e), f.header_error, "{}: header error", f.name);
            continue;
        }
        assert_eq!(f.header_error, None, "{}: unexpected header success", f.name);

        // ---- format-level fields owned by the demuxer
        assert_eq!(ctx.format_name, "ea", "{}: format name", f.name);
        assert_eq!(ctx.format_long_name, "Electronic Arts Multimedia", "{}: long name", f.name);
        assert_eq!(ctx.format_name, r.format_field("format_name").unwrap());
        assert_eq!(ctx.format_long_name, r.format_field("format_long_name").unwrap());
        assert_eq!(ctx.streams.len(), r.streams.len(), "{}: stream count", f.name);

        // ---- per-stream fields owned by the demuxer
        for (i, st) in ctx.streams.iter().enumerate() {
            let name = r.stream_field(i, "codec_name").unwrap();
            assert_eq!(st.codecpar.codec_id, codec_id_for_name(name), "{}: stream {i} codec id", f.name);
            assert_eq!(st.codecpar.codec_tag, 0, "{}: stream {i} codec tag", f.name);
            let tag = r.stream_field(i, "codec_tag").unwrap();
            assert_eq!(st.codecpar.codec_tag, tag_from_ref(tag), "{}: stream {i} codec tag ref", f.name);

            // time_base: demuxer-owned for audio and for CMV/MDEC/TGQ/TQI/VP6
            // video. TGV/MPEG-2 leave it 0/1. MAD re-parses its own mADk data
            // chunk as a header (video-only file), so both the demuxer and
            // ffprobe report the same deterministic {payload fps, 1000}.
            if st.time_base.num != 0 {
                assert_eq!(st.time_base, r.time_base(i), "{}: stream {i} tb", f.name);
            }

            if st.codecpar.codec_type == AVMEDIA_TYPE_AUDIO {
                assert_eq!(st.codecpar.sample_rate.to_string(), r.stream_field(i, "sample_rate").unwrap(), "{}: stream {i} sample rate", f.name);
                assert_eq!(st.codecpar.ch_layout.nb_channels.to_string(), r.stream_field(i, "channels").unwrap(), "{}: stream {i} channels", f.name);
                if let Some(br) = r.stream_field(i, "bit_rate") {
                    if br != "N/A" {
                        assert_eq!(st.codecpar.bit_rate.to_string(), br, "{}: stream {i} bit rate", f.name);
                    }
                }
            }
        }

        // ---- packets: demuxer-owned fields vs ffprobe
        let mut idx = 0usize;
        let mut retries = 0usize;
        loop {
            match demux.read_packet(&mut ctx, &mut io) {
                Ok(p) => {
                    let rp = &r.packets[idx];
                    let stream = &ctx.streams[p.stream_index as usize];
                    let is_video = stream.codecpar.codec_type == AVMEDIA_TYPE_VIDEO;
                    // KEY is demuxer-owned for the I-frame chunk tags; demux.c
                    // adds it to audio and to the intra-only MDEC codec (whose
                    // mTCD chunks are not in the demuxer's key list).
                    let key_owned = is_video && stream.codecpar.codec_id != AV_CODEC_ID_MDEC;
                    assert_eq!(p.stream_index, rp.stream_index, "{}: pkt {idx} ref stream", f.name);
                    assert_eq!(p.size(), rp.size, "{}: pkt {idx} ref size", f.name);
                    assert_eq!(p.pos, rp.pos.unwrap_or(-1), "{}: pkt {idx} pos", f.name);
                    assert_eq!(p.flags & pkt_flag::KEY != 0, rp.flags.contains('K') && key_owned, "{}: pkt {idx} key", f.name);
                    assert_eq!(p.flags & pkt_flag::CORRUPT != 0, rp.flags.contains('C'), "{}: pkt {idx} corrupt", f.name);
                    // Audio duration is demuxer-owned; video duration is demux.c's.
                    if !is_video {
                        assert_eq!(p.duration, rp.duration.unwrap_or(0), "{}: pkt {idx} duration", f.name);
                    }
                    // demux.c interpolates timestamps; the demuxer leaves them.
                    assert_eq!(p.pts, AV_NOPTS_VALUE, "{}: pkt {idx} pts", f.name);
                    assert_eq!(p.dts, AV_NOPTS_VALUE, "{}: pkt {idx} dts", f.name);
                    assert_eq!(p.time_base, stream.time_base, "{}: pkt {idx} time base", f.name);
                    idx += 1;
                    retries = 0;
                }
                Err(AVERROR_EAGAIN) => {
                    // Ending tag found a following segment; the caller retries.
                    retries += 1;
                    assert!(retries < 8, "{}: too many EAGAIN retries", f.name);
                }
                Err(e) => {
                    assert_eq!(Some(e), f.end, "{}: end error", f.name);
                    break;
                }
            }
        }
        assert_eq!(idx, r.packets.len(), "{}: packet count", f.name);
    }
}

/// Demuxer-owned codecpar fields that `avformat_find_stream_info` / the
/// decoders rewrite (so they cannot be compared against ffprobe).
#[test]
fn ea_demuxer_owned_fields() {
    // MDEC: the header carries width/height (the decoder resets them to 0).
    let data = load_hex("tests/ea/ea_mdec.ea.hex");
    let f = FIXTURES.iter().find(|f| f.name == "ea_mdec").unwrap();
    let (_demux, ctx, _io) = open(f, &data);
    assert_eq!(ctx.streams[0].codecpar.width, 32);
    assert_eq!(ctx.streams[0].codecpar.height, 24);
    assert_eq!(ctx.streams[0].time_base, AVRational::new(1, 15));
    assert_eq!(ctx.streams[0].r_frame_rate, AVRational::new(15, 1));
    assert_eq!(ctx.streams[0].avg_frame_rate, AVRational::new(15, 1));

    // ADPCM EA R2 stereo: bits_per_coded_sample = bytes * 8 = 16,
    // block_align = channels * bits = 32 (the decoder reports 0).
    let data = load_hex("tests/ea/ea_schl_adpcm_r2.ea.hex");
    let f = FIXTURES.iter().find(|f| f.name == "ea_schl_adpcm_r2").unwrap();
    let (_demux, ctx, _io) = open(f, &data);
    assert_eq!(ctx.streams[0].codecpar.bits_per_coded_sample, 16);
    assert_eq!(ctx.streams[0].codecpar.block_align, 32);
    assert_eq!(ctx.streams[0].codecpar.bit_rate, 176400);

    // PCM S16LE stereo: bits 16, block_align 32.
    let data = load_hex("tests/ea/ea_schl_pcm.ea.hex");
    let f = FIXTURES.iter().find(|f| f.name == "ea_schl_pcm").unwrap();
    let (_demux, ctx, _io) = open(f, &data);
    assert_eq!(ctx.streams[0].codecpar.bits_per_coded_sample, 16);
    assert_eq!(ctx.streams[0].codecpar.block_align, 32);

    // mu-law mono: EACS compression 1 forces bytes = 1 -> bits 8, align 8.
    let data = load_hex("tests/ea/ea_eacs_mulaw.ea.hex");
    let f = FIXTURES.iter().find(|f| f.name == "ea_eacs_mulaw").unwrap();
    let (_demux, ctx, _io) = open(f, &data);
    assert_eq!(ctx.streams[0].codecpar.bits_per_coded_sample, 8);
    assert_eq!(ctx.streams[0].codecpar.block_align, 8);
    assert_eq!(ctx.streams[0].codecpar.bit_rate, 44100);

    // TGV / MPEG-2: no video time base in the header -> 0/1, frame rates 0/0.
    for name in ["ea_tgv", "ea_mpeg2"] {
        let data = load_hex(&format!("tests/ea/{name}.ea.hex"));
        let f = FIXTURES.iter().find(|f| f.name == name).unwrap();
        let (_demux, ctx, _io) = open(f, &data);
        assert_eq!(ctx.streams[0].time_base, AVRational::new(0, 1), "{name} tb");
        assert_eq!(ctx.streams[0].r_frame_rate, AVRational::new(0, 0), "{name} r_frame_rate");
        assert_eq!(ctx.streams[0].avg_frame_rate, AVRational::new(0, 0), "{name} avg_frame_rate");
    }

    // MAD: the video-only file re-parses the mADk data chunk as a header, so
    // time_base = {payload bytes 6..8 LE, 1000} = 51877/1000 (the same value
    // ffprobe reports; checked in the oracle loop).

    // CMV: time_base = 1/fps, frame rates = fps.
    let data = load_hex("tests/ea/ea_cmv.ea.hex");
    let f = FIXTURES.iter().find(|f| f.name == "ea_cmv").unwrap();
    let (_demux, ctx, _io) = open(f, &data);
    assert_eq!(ctx.streams[0].time_base, AVRational::new(1, 30));
    assert_eq!(ctx.streams[0].r_frame_rate, AVRational::new(30, 1));
    assert_eq!(ctx.streams[0].avg_frame_rate, AVRational::new(30, 1));

    // VP6: time_base = {num, den} = 1/15, frame rates 15.
    let data = load_hex("tests/ea/ea_vp6.ea.hex");
    let f = FIXTURES.iter().find(|f| f.name == "ea_vp6").unwrap();
    let (_demux, ctx, _io) = open(f, &data);
    assert_eq!(ctx.streams[0].time_base, AVRational::new(1, 15));
    assert_eq!(ctx.streams[0].r_frame_rate, AVRational::new(15, 1));

    // Audio start_time is 0 (the only stream field the demuxer sets besides
    // codecpar/time_base).
    let data = load_hex("tests/ea/ea_schl_pcm.ea.hex");
    let f = FIXTURES.iter().find(|f| f.name == "ea_schl_pcm").unwrap();
    let (_demux, ctx, _io) = open(f, &data);
    assert_eq!(ctx.streams[0].start_time, 0);
}

/// `merge_alpha` AVOption: VP6 + VP6 alpha.
#[test]
fn ea_merge_alpha() {
    let data = load_hex("tests/ea/ea_vp6a_merge.ea.hex");

    // merge_alpha = 1: the alpha stream is folded into the main stream as
    // VP6A, so only one stream is created. The MV0K/MV0F chunks carry the
    // 24-bit BE size prefix (vp6a) and the following AV0K/AV0F alpha chunks
    // are appended, giving two packets.
    let f = Fixture { name: "ea_vp6a_merge", input: "", reference: "", probe: 100, header_error: None, end: None, merge_alpha: true };
    let (mut demux, mut ctx, mut io) = open(&f, &data);
    assert_eq!(ctx.streams.len(), 1);
    assert_eq!(ctx.streams[0].codecpar.codec_id, AV_CODEC_ID_VP6A);
    let mut sizes = Vec::new();
    let mut streams = Vec::new();
    let mut poss = Vec::new();
    loop {
        match demux.read_packet(&mut ctx, &mut io) {
            Ok(p) => {
                sizes.push(p.size());
                streams.push(p.stream_index);
                poss.push(p.pos);
            }
            Err(AVERROR_EOF) => break,
            Err(e) => panic!("vp6a merge: {e}"),
        }
    }
    assert_eq!(streams, vec![0, 0]);
    // MV0K: 3-byte BE size prefix + 20 payload = 23, + AV0K 12 = 35;
    // MV0F: 3 + 18 = 21, + AV0F 10 = 31. pos is 3 bytes before the payload.
    assert_eq!(sizes, vec![35, 31]);
    assert_eq!(poss, vec![69, 117]);

    // merge_alpha = 0: the alpha stream is kept separate (two VP6 streams).
    let f = Fixture { name: "ea_vp6a_merge", input: "", reference: "", probe: 100, header_error: None, end: None, merge_alpha: false };
    let (mut demux, mut ctx, mut io) = open(&f, &data);
    assert_eq!(ctx.streams.len(), 2);
    assert_eq!(ctx.streams[0].codecpar.codec_id, AV_CODEC_ID_VP6);
    assert_eq!(ctx.streams[1].codecpar.codec_id, AV_CODEC_ID_VP6);
    let mut streams = Vec::new();
    loop {
        match demux.read_packet(&mut ctx, &mut io) {
            Ok(p) => streams.push(p.stream_index),
            Err(AVERROR_EOF) => break,
            Err(e) => panic!("vp6 alpha: {e}"),
        }
    }
    assert_eq!(streams, vec![0, 1, 0, 1]);
}

/// The `SEND` ending tag followed by another segment header returns
/// `AVERROR(EAGAIN)`; the caller retries and gets the next segment.
#[test]
fn ea_eagain() {
    let data = load_hex("tests/ea/ea_two_segments.ea.hex");
    let f = FIXTURES.iter().find(|f| f.name == "ea_two_segments").unwrap();
    let (mut demux, mut ctx, mut io) = open(f, &data);

    let p1 = demux.read_packet(&mut ctx, &mut io).expect("segment 1 packet");
    assert_eq!(p1.size(), 16);
    assert_eq!(p1.pos, 39);
    let err = demux.read_packet(&mut ctx, &mut io).unwrap_err();
    assert_eq!(err, AVERROR_EAGAIN, "SEND before the next SCHl must yield EAGAIN");
    let p2 = demux.read_packet(&mut ctx, &mut io).expect("segment 2 packet");
    assert_eq!(p2.size(), 16);
    assert_eq!(p2.pos, 102);
    assert_eq!(demux.read_packet(&mut ctx, &mut io).unwrap_err(), AVERROR_EOF);
}

/// `ea_probe` heuristics.
#[test]
fn ea_probe_heuristics() {
    // SCHl + a valid little-endian size.
    let mut hdr = vec![0u8; 16];
    hdr[..4].copy_from_slice(b"SCHl");
    hdr[4..8].copy_from_slice(&32u32.to_le_bytes());
    assert_eq!(probe_bytes(&hdr), 100);

    // Every probe tag is accepted.
    for tag in [
        b"1SNh", b"SCHl", b"SEAD", b"SHEN", b"kVGT", b"MADk", b"MPCh", b"MVhd",
        b"MVIh", b"AVP6",
    ] {
        let mut h = hdr.clone();
        h[..4].copy_from_slice(tag);
        assert_eq!(probe_bytes(&h), 100, "{:?}", tag);
    }

    // Unknown tag.
    let mut bad = hdr.clone();
    bad[..4].copy_from_slice(b"XXXX");
    assert_eq!(probe_bytes(&bad), 0);

    // Size < 8.
    let mut bad = hdr.clone();
    bad[4..8].copy_from_slice(&4u32.to_le_bytes());
    assert_eq!(probe_bytes(&bad), 0);

    // Size > 0xfffff after the big-endian swap (0xFFFFFF00 LE > 0x000FFFFF
    // marks big-endian; swapping gives 0x00FFFFFF > 0xfffff).
    let mut bad = hdr.clone();
    bad[4..8].copy_from_slice(&0xFFFF_FF00u32.to_le_bytes());
    assert_eq!(probe_bytes(&bad), 0);

    // Big-endian size: 32 stored most-significant first.
    let mut be = hdr.clone();
    be[4..8].copy_from_slice(&32u32.to_be_bytes());
    assert_eq!(probe_bytes(&be), 100);

    // The probe buffer is zero-padded: a buffer with only the tag reads a
    // zero size (which is < 8).
    assert_eq!(probe_bytes(&hdr[..4]), 0);
    assert_eq!(probe_bytes(&[]), 0);
}
