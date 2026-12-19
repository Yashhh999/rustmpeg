//! Oracle tests for edit-list (`edts`/`elst`) application in the MOV demuxer
//! (`mov_fix_index()` and friends from `mov.c`, FFmpeg release/9.1), against
//! real files produced by the system FFmpeg 9.1.
//!
//! Fixtures (`tests/mov_extra7/`), all written by the system `ffmpeg` 9.1:
//! * `priming.m4a` – AAC with encoder priming: one edit with
//!   `media_time = 1024`, so the first packet is returned with
//!   `dts = pts = -1024`, `AV_PKT_FLAG_DISCARD` and `initial_padding = 1024`.
//! * `adelay.m4a` – AAC after `-af adelay=1000` (a longer edit range).
//! * `atrim.m4a` – AAC after `-af atrim`: two edit entries, an empty edit
//!   (`media_time = -1`) followed by a media edit starting at 0. The empty
//!   duration becomes the stream start time.
//! * `vedit.mp4` – MPEG-4 video with B-frames: one edit with
//!   `media_time = 1024`; `min_corrected_pts` shifts the whole index so the
//!   first PTS is zero (`dts` starts at -1024).
//! * `vneg.mp4` – MPEG-4 video with B-frames and `+negative_cts_offsets`:
//!   negative `ctts` entries set `dts_shift = 1024`, which is added to PTS and
//!   subtracted from the initial DTS.
//!
//! The `<fixture>.expected` files hold verbatim `ffprobe` 9.1 output
//! (`-show_streams -show_packets -of json`) reduced to:
//! `stream.<i>.{initial_padding,start_pts,duration_ts}` and
//! `packet.<n>=<pts>,<dts>,<duration>,<size>,<pos>,<flags>,<skip>,<discard>`
//! (the last two are the `AV_PKT_DATA_SKIP_SAMPLES` values that
//! `libavformat/demux.c` attaches from `mov.c`'s skip/discard bookkeeping).

use std::path::PathBuf;

use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_formats_mp4::mux::MovMode;
use rustmpeg_formats_mp4::{finish_buffer, MovDemuxer, MovMuxOptions, MovMuxer};
use rustmpeg_util::{pkt_flag, AVPacket, AV_NOPTS_VALUE, AVERROR_EOF};

fn fixture(name: &str) -> Vec<u8> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("mov_extra7")
        .join(name);
    std::fs::read(&path).unwrap_or_else(|e| panic!("missing fixture {}: {e}", path.display()))
}

fn expected(name: &str) -> Vec<String> {
    let stem = name.rsplit_once('.').map_or(name, |(s, _)| s);
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("mov_extra7")
        .join(format!("{stem}.expected"));
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("missing expectation {}: {e}", path.display()));
    text.lines().map(str::to_string).collect()
}

fn run(bytes: &[u8]) -> (AVFormatContext, Vec<AVPacket>) {
    let mut demux = MovDemuxer::new();
    let mut ctx = AVFormatContext::new("in.mp4");
    let mut io = MemoryIo::from_slice(bytes);
    demux.read_header(&mut ctx, &mut io).unwrap();
    let mut pkts = Vec::new();
    loop {
        match demux.read_packet(&mut ctx, &mut io) {
            Ok(p) => pkts.push(p),
            Err(e) => {
                assert_eq!(e, AVERROR_EOF);
                break;
            }
        }
    }
    (ctx, pkts)
}

/// ffprobe's three-character packet flag field (K, D, C order).
fn flags_string(flags: i32) -> String {
    let mut s = String::with_capacity(3);
    s.push(if flags & pkt_flag::KEY != 0 { 'K' } else { '_' });
    s.push(if flags & pkt_flag::DISCARD != 0 { 'D' } else { '_' });
    s.push(if flags & pkt_flag::CORRUPT != 0 { 'C' } else { '_' });
    s
}

/// The `AV_PKT_DATA_SKIP_SAMPLES` (skip, discard) pair of a packet.
fn skip_discard(p: &AVPacket) -> (u32, u32) {
    for (t, d) in &p.side_data {
        if *t == 11 && d.len() >= 8 {
            return (
                u32::from_le_bytes(d[0..4].try_into().unwrap()),
                u32::from_le_bytes(d[4..8].try_into().unwrap()),
            );
        }
    }
    (0, 0)
}

#[derive(Default)]
struct StreamExp {
    initial_padding: i32,
    start_pts: i64,
    duration_ts: i64,
}

fn check(name: &str) {
    let bytes = fixture(name);
    let (ctx, pkts) = run(&bytes);

    let mut streams: Vec<StreamExp> = Vec::new();
    let mut packets: Vec<(i64, i64, i64, i64, i64, String, u32, u32)> = Vec::new();
    for line in expected(name) {
        let (key, value) = line.split_once('=').expect("key=value");
        if let Some(rest) = key.strip_prefix("stream.") {
            let (idx, field) = rest.split_once('.').expect("stream.N.field");
            let idx: usize = idx.parse().expect("stream index");
            while streams.len() <= idx {
                streams.push(StreamExp::default());
            }
            let s = &mut streams[idx];
            match field {
                "initial_padding" => s.initial_padding = value.parse().unwrap(),
                "start_pts" => s.start_pts = value.parse().unwrap(),
                "duration_ts" => s.duration_ts = value.parse().unwrap(),
                other => panic!("unexpected stream field {other}"),
            }
        } else if let Some(rest) = key.strip_prefix("packet.") {
            let idx: usize = rest.parse().expect("packet index");
            assert_eq!(idx, packets.len(), "packet lines must be ordered");
            let f: Vec<&str> = value.split(',').collect();
            packets.push((
                f[0].parse().unwrap(),
                f[1].parse().unwrap(),
                f[2].parse().unwrap(),
                f[3].parse().unwrap(),
                f[4].parse().unwrap(),
                f[5].to_string(),
                f[6].parse().unwrap(),
                f[7].parse().unwrap(),
            ));
        } else {
            panic!("unexpected expectation line {line:?}");
        }
    }

    assert_eq!(ctx.streams.len(), streams.len(), "stream count of {name}");
    for (i, (st, w)) in ctx.streams.iter().zip(&streams).enumerate() {
        assert_eq!(
            st.codecpar.initial_padding, w.initial_padding,
            "stream {i} initial_padding of {name}"
        );
        assert_eq!(st.start_time, w.start_pts, "stream {i} start_time of {name}");
        assert_eq!(st.duration, w.duration_ts, "stream {i} duration of {name}");
    }

    assert_eq!(pkts.len(), packets.len(), "packet count of {name}");
    for (i, (p, w)) in pkts.iter().zip(&packets).enumerate() {
        let (skip, discard) = skip_discard(p);
        assert_eq!(
            (p.pts, p.dts, p.duration, p.size() as i64, p.pos),
            (w.0, w.1, w.2, w.3, w.4),
            "packet {i} fields of {name}"
        );
        assert_eq!(flags_string(p.flags), w.5, "packet {i} flags of {name}");
        assert_eq!(
            (skip, discard),
            (w.6, w.7),
            "packet {i} skip/discard of {name}"
        );
    }
    let _ = AV_NOPTS_VALUE;
}

#[test]
fn mov_elst_aac_priming_matches_ffprobe() {
    check("priming.m4a");
}

/// Demux with the edit list applied, mux the resulting packets again and
/// compare byte for byte with the reference produced by
/// `ffmpeg -i priming.m4a -c copy -fflags +bitexact priming_ref.m4a`.
/// The demuxer output (shifted timestamps, discard flag and
/// `AV_PKT_DATA_SKIP_SAMPLES`) is exactly what fftools hands to the muxer.
#[test]
fn mov_elst_remux_is_byte_identical() {
    let bytes = fixture("priming.m4a");
    let (ctx, pkts) = run(&bytes);
    let mut opts = MovMuxOptions::default();
    opts.mode = MovMode::Ipod;
    opts.iods_skip = true;
    let mut mux = MovMuxer::with_options(opts);
    let mut out_ctx = AVFormatContext::new("out.m4a");
    for st in &ctx.streams {
        let s = out_ctx.new_stream();
        s.codecpar = st.codecpar.clone();
        s.time_base = st.time_base;
        s.metadata = st.metadata.clone();
        s.disposition = st.disposition;
    }
    out_ctx.duration = ctx.duration;
    let mut io = MemoryIo::new_writable();
    mux.write_header(&mut out_ctx, &mut io).unwrap();
    for p in &pkts {
        mux.write_packet(&mut out_ctx, &mut io, p).unwrap();
    }
    mux.write_trailer(&mut out_ctx, &mut io).unwrap();
    let mut out = io.into_bytes();
    finish_buffer(&mut out, &out_ctx, &mux);
    assert_eq!(out, fixture("priming_ref.m4a"));
}

#[test]
fn mov_elst_aac_adelay_matches_ffprobe() {
    check("adelay.m4a");
}

#[test]
fn mov_elst_aac_atrim_two_edits_matches_ffprobe() {
    check("atrim.m4a");
}

#[test]
fn mov_elst_video_bframes_matches_ffprobe() {
    check("vedit.mp4");
}

#[test]
fn mov_elst_video_negative_ctts_matches_ffprobe() {
    check("vneg.mp4");
}
