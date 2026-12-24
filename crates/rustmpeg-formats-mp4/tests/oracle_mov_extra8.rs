//! Oracle tests for the MOV demuxer's remaining `mov.c` index-build pieces
//! (FFmpeg release/9.1), against files produced by the system FFmpeg 9.1.
//!
//! Implemented in `crates/rustmpeg-formats-mp4/src/demux.rs`:
//! * `mov_update_sample_durations()` – for VFR video with composition offsets,
//!   each sample's duration is derived from adjacent presentation timestamps
//!   (stored one-per-sample in `tts_data`).
//! * `mov_estimate_video_delay()` – H.264 reorder depth (`video_delay`)
//!   from the index DTS and merged CTTS offsets.
//! * The "old uncompressed audio chunk demuxing" branch of
//!   `mov_build_index()` plus audio stsd v1/v2 `samples_per_frame` /
//!   `bytes_per_frame` and `sc->sample_size`, so edit lists also apply to
//!   PCM tracks (previously left on the legacy cursor).
//! * `stps` (partial sync samples), `sbgp` grouping_type `rap ` and `sdtp`
//!   (sample dependency -> `AV_PKT_FLAG_DISPOSABLE`).
//!
//! Fixtures (`tests/mov_extra8/`), all produced by system FFmpeg 9.1:
//! * `vfr2.mp4` – 20-frame 64x64 H.264 VFR clip (first 10 frames at 40 ms,
//!   rest at 80 ms, B-frames). Its stts in decode order is
//!   `[(12,40),(7,80),(1,40)]`, while presentation order needs 80 at decode
//!   samples 10 and 11: `mov_update_sample_durations` supplies that.
//!   `ffmpeg -v debug` logs `Setting codecpar->delay to 1 for stream st: 0`
//!   from `mov_estimate_video_delay` (ffprobe's `has_b_frames` is later
//!   overwritten by the H.264 decoder to 2, hence the expected value is
//!   recorded from the demuxer's debug log).
//! * `pcm_neg.mov` – PCM s16le MOV with an edit list `media_time = 2205`:
//!   the first two packets are discarded, the first carries
//!   `skip_samples = 2205`. `pcm_neg_ref.mov` is the system ffmpeg remux
//!   (`ffmpeg -i pcm_neg.mov -c copy -fflags +bitexact pcm_neg_ref.mov`).
//! * `pcm_itsoff.mov` – PCM s16le MOV with an empty edit (start time 2205)
//!   followed by a media edit; the last packet's duration (628) comes from
//!   demux.c's `compute_frame_duration` for PCM.
//! * `mpg2.mov` – MPEG-2 video MOV where ffmpeg's muxer wrote both `stss`
//!   `[1]` and `stps` `[11,23]`; the partial sync samples must be KEY.
//! * `rap.mp4` – a system-ffmpeg H.264 MP4 whose `stbl` got an injected
//!   `sbgp` box with grouping_type `rap ` and entries
//!   `[(3,1),(2,0),(3,1),(2,0)]` (see MOV_EXTRA8.md); ffprobe with
//!   `-fflags +noparse` is the oracle.
//! * `sdtp_libx265.mp4` – HEVC MP4 whose `sdtp` marks samples 4,5,8,9,10
//!   as "is_depended_on = NO" (disposable). `sdtp_libx265_ref.mp4` is
//!   `ffmpeg -i sdtp_libx265.mp4 -c copy -fflags +bitexact`; its `sdtp`
//!   box is byte-identical to the source and must be reproduced by our
//!   demux+mux round trip.
//!
//! `<fixture>.expected` files hold verbatim `ffprobe` 9.1 output
//! (`-fflags +noparse -show_streams -show_packets -of json`) reduced to
//! `stream.<i>.{initial_padding,start_pts,duration_ts,video_delay}` and
//! `packet.<n>=<pts>,<dts>,<duration>,<size>,<pos>,<flags>,<skip>,<discard>`
//! (`skip`/`discard` are the `AV_PKT_DATA_SKIP_SAMPLES` values).

use std::path::PathBuf;

use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_formats_mp4::mux::{MovMode, MovMuxOptions};
use rustmpeg_formats_mp4::{finish_buffer, MovDemuxer, MovMuxer};
use rustmpeg_util::{pkt_flag, AVPacket, AV_NOPTS_VALUE, AVERROR_EOF};

fn fixture(name: &str) -> Vec<u8> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("mov_extra8")
        .join(name);
    std::fs::read(&path).unwrap_or_else(|e| panic!("missing fixture {}: {e}", path.display()))
}

fn expected(name: &str) -> Vec<String> {
    let stem = name.rsplit_once('.').map_or(name, |(s, _)| s);
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("mov_extra8")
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

fn be32(d: &[u8], p: usize) -> u32 {
    u32::from_be_bytes(d[p..p + 4].try_into().unwrap())
}

/// Find the first box of type `want` directly inside `[start, end)`.
fn find_child_box(d: &[u8], start: usize, end: usize, want: &[u8; 4]) -> Option<(usize, usize)> {
    let mut p = start;
    while p + 8 <= end {
        let mut sz = be32(d, p) as usize;
        let typ = &d[p + 4..p + 8];
        let mut hdr = 8usize;
        if sz == 1 {
            if p + 16 > end {
                return None;
            }
            sz = u64::from_be_bytes(d[p + 8..p + 16].try_into().unwrap()) as usize;
            hdr = 16;
        } else if sz == 0 {
            sz = end - p;
        }
        if sz < hdr || p + sz > end {
            return None;
        }
        if typ == want {
            return Some((p + hdr, p + sz));
        }
        p += sz;
    }
    None
}

/// Locate a child of `moov/trak/mdia/minf/stbl` and return its payload range
/// `(start, end)` (after the 8/16-byte box header).
fn find_stbl_box(d: &[u8], want: &[u8; 4]) -> Option<(usize, usize)> {
    let (mut s, mut e) = find_child_box(d, 0, d.len(), b"moov")?;
    for path in [b"trak", b"mdia", b"minf", b"stbl"] {
        let (ns, ne) = find_child_box(d, s, e, path)?;
        s = ns;
        e = ne;
    }
    find_child_box(d, s, e, want)
}

fn stts_entries(d: &[u8]) -> Vec<(u32, u32)> {
    let (s, e) = find_stbl_box(d, b"stts").expect("stts");
    let n = be32(d, s + 4) as usize;
    let mut out = Vec::new();
    for i in 0..n {
        if s + 8 + (i + 1) * 8 > e {
            break;
        }
        out.push((be32(d, s + 8 + i * 8), be32(d, s + 12 + i * 8)));
    }
    out
}

fn u32_table(d: &[u8], typ: &[u8; 4]) -> Vec<u32> {
    let (s, e) = find_stbl_box(d, typ).unwrap_or_else(|| panic!("no {:?}", typ));
    let n = be32(d, s + 4) as usize;
    let mut out = Vec::new();
    for i in 0..n {
        if s + 8 + (i + 1) * 4 > e {
            break;
        }
        out.push(be32(d, s + 8 + i * 4));
    }
    out
}

fn rap_group_entries(d: &[u8]) -> Vec<(u32, u32)> {
    let (s, e) = find_stbl_box(d, b"sbgp").expect("sbgp");
    assert_eq!(&d[s + 4..s + 8], b"rap ");
    let n = be32(d, s + 8) as usize;
    let mut out = Vec::new();
    for i in 0..n {
        if s + 12 + (i + 1) * 8 > e {
            break;
        }
        out.push((be32(d, s + 12 + i * 8), be32(d, s + 16 + i * 8)));
    }
    out
}

fn sdtp_bytes(d: &[u8]) -> Vec<u8> {
    let (s, e) = find_stbl_box(d, b"sdtp").expect("sdtp");
    d[s + 4..e].to_vec()
}

/// The complete `sdtp` box (header + payload) from a file.
fn sdtp_box(d: &[u8]) -> Vec<u8> {
    let (s, _e) = find_stbl_box(d, b"sdtp").expect("sdtp");
    // Header is always the 8-byte form for these small files.
    d[s - 8..s + 4 + sdtp_bytes(d).len()].to_vec()
}

struct StreamExp {
    initial_padding: i32,
    start_pts: i64,
    duration_ts: i64,
    video_delay: Option<i32>,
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
                streams.push(StreamExp {
                    initial_padding: 0,
                    start_pts: 0,
                    duration_ts: 0,
                    video_delay: None,
                });
            }
            let s = &mut streams[idx];
            match field {
                "initial_padding" => s.initial_padding = value.parse().unwrap(),
                "start_pts" => s.start_pts = value.parse().unwrap(),
                "duration_ts" => s.duration_ts = value.parse().unwrap(),
                "video_delay" => s.video_delay = Some(value.parse().unwrap()),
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
        if let Some(delay) = w.video_delay {
            assert_eq!(
                st.codecpar.video_delay, delay,
                "stream {i} video_delay of {name}"
            );
        }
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

fn remux(bytes: &[u8], mode: MovMode) -> Vec<u8> {
    let (ctx, pkts) = run(bytes);
    let mut opts = MovMuxOptions::default();
    opts.mode = mode;
    opts.iods_skip = true;
    let mut mux = MovMuxer::with_options(opts);
    let mut out_ctx = AVFormatContext::new("out.mp4");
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
    out
}

#[test]
fn mov_vfr_update_sample_durations_matches_ffprobe() {
    check("vfr2.mp4");
    let bytes = fixture("vfr2.mp4");
    let (_ctx, pkts) = run(&bytes);

    // Decode-order stts durations: 12 samples of 40, then 7 of 80, then 1 of
    // 40. Presentation order puts 80 on decode samples 10 and 11.
    let stts = stts_entries(&bytes);
    assert_eq!(stts, vec![(12, 40), (7, 80), (1, 40)]);
    assert_eq!(pkts[9].duration, 40);
    assert_eq!(pkts[10].duration, 80);
    assert_eq!(pkts[11].duration, 80);
    assert_eq!(pkts[12].duration, 80);
    assert_eq!(pkts[19].duration, 40);
}

#[test]
fn mov_vfr_estimate_video_delay_matches_ffmpeg_log() {
    let bytes = fixture("vfr2.mp4");
    let (ctx, _pkts) = run(&bytes);
    // System ffmpeg 9.1 debug log:
    // "[in#0 @ ...] Setting codecpar->delay to 1 for stream st: 0"
    assert_eq!(ctx.streams[0].codecpar.video_delay, 1);
}

#[test]
fn mov_pcm_editlist_media_time_matches_ffprobe() {
    check("pcm_neg.mov");
    let bytes = fixture("pcm_neg.mov");
    let (ctx, pkts) = run(&bytes);
    assert_eq!(pkts.len(), 11);
    assert_eq!(pkts[0].pts, -2205);
    assert_eq!(pkts[0].pts, pkts[0].dts);
    assert_eq!(skip_discard(&pkts[0]), (2205, 0));
    assert_eq!(pkts[0].flags & pkt_flag::DISCARD, pkt_flag::DISCARD);
    assert_eq!(pkts[1].flags & pkt_flag::DISCARD, pkt_flag::DISCARD);
    assert_eq!(pkts[2].flags & pkt_flag::DISCARD, 0);
    assert_eq!(pkts[10].duration, 785);
    assert_eq!(ctx.streams[0].start_time, 0);
    assert_eq!(ctx.streams[0].duration, 8820);
    assert_eq!(ctx.streams[0].codecpar.initial_padding, 2205);
}

#[test]
fn mov_pcm_editlist_remux_byte_identical() {
    let bytes = fixture("pcm_neg.mov");
    let out = remux(&bytes, MovMode::Mov);
    assert_eq!(out, fixture("pcm_neg_ref.mov"));
}

#[test]
fn mov_pcm_editlist_empty_edit_matches_ffprobe() {
    check("pcm_itsoff.mov");
    let bytes = fixture("pcm_itsoff.mov");
    let (ctx, pkts) = run(&bytes);
    assert_eq!(ctx.streams[0].start_time, 2205);
    assert_eq!(ctx.streams[0].duration, 8820);
    assert_eq!(pkts[0].dts, 2205);
    assert_eq!(pkts[8].dts, 10397);
    assert_eq!(pkts[8].duration, 628);
}

#[test]
fn mov_stps_partial_sync_matches_ffprobe() {
    check("mpg2.mov");
    let bytes = fixture("mpg2.mov");
    let stss = u32_table(&bytes, b"stss");
    let stps = u32_table(&bytes, b"stps");
    assert_eq!(stss, vec![1]);
    assert_eq!(stps, vec![11, 23]);
    let (_ctx, pkts) = run(&bytes);
    let key_indices: Vec<usize> = pkts
        .iter()
        .enumerate()
        .filter(|(_, p)| p.flags & pkt_flag::KEY != 0)
        .map(|(i, _)| i)
        .collect();
    assert_eq!(key_indices, vec![0, 10, 22]);
}

#[test]
fn mov_rap_group_matches_ffprobe() {
    check("rap.mp4");
    let bytes = fixture("rap.mp4");
    assert_eq!(
        rap_group_entries(&bytes),
        vec![(3, 1), (2, 0), (3, 1), (2, 0)]
    );
    let (_ctx, pkts) = run(&bytes);
    let key_pattern: Vec<bool> = pkts
        .iter()
        .map(|p| p.flags & pkt_flag::KEY != 0)
        .collect();
    assert_eq!(
        key_pattern,
        vec![true, true, true, false, false, true, true, true, false, false]
    );
}

#[test]
fn mov_sdtp_disposable_flags_match_box() {
    check("sdtp_libx265.mp4");
    let bytes = fixture("sdtp_libx265.mp4");
    let sdtp = sdtp_bytes(&bytes);
    assert_eq!(
        sdtp,
        vec![0x20, 0x10, 0x10, 0x18, 0x18, 0x10, 0x10, 0x18, 0x18, 0x18]
    );
    let (_ctx, pkts) = run(&bytes);
    assert_eq!(pkts.len(), sdtp.len());
    for (i, (p, &b)) in pkts.iter().zip(&sdtp).enumerate() {
        let expected_disposable = ((b >> 2) & 0x3) == 2;
        assert_eq!(
            p.flags & pkt_flag::DISPOSABLE != 0,
            expected_disposable,
            "packet {i} disposable"
        );
    }
    let disposable: Vec<usize> = pkts
        .iter()
        .enumerate()
        .filter(|(_, p)| p.flags & pkt_flag::DISPOSABLE != 0)
        .map(|(i, _)| i)
        .collect();
    assert_eq!(disposable, vec![3, 4, 7, 8, 9]);
}

#[test]
fn mov_sdtp_remux_preserves_box() {
    let bytes = fixture("sdtp_libx265.mp4");
    let out = remux(&bytes, MovMode::Mp4);
    let source_box = sdtp_box(&bytes);
    let ffmpeg_box = sdtp_box(&fixture("sdtp_libx265_ref.mp4"));
    let ours_box = sdtp_box(&out);
    assert_eq!(source_box, ffmpeg_box);
    assert_eq!(ours_box, ffmpeg_box);
}
