//! Oracle tests for the next MOV demuxer/muxer pieces from FFmpeg release/9.1:
//!
//! * Multiple `stsd` sample descriptions / `pseudo_stream_id`
//!   (`mov_read_stsd`, `ff_mov_read_stsd_entries`, `mov_skip_multiple_stsd`,
//!   `mov_finalize_packet`'s `mov_change_extradata`, and the primary-extradata
//!   selection in `mov_read_header`).
//! * `covr` muxing (`codec_cover_image_tags`, `is_cover_image`,
//!   `mov_write_covr`, `mov_write_packet`'s cover-image branch).
//!
//! All fixtures live in `tests/mov_extra9/`. The multiple-stsd fixtures are
//! built by `make_multi_stsd.py` from real FFmpeg 9.1 outputs (`base_aac.m4a`
//! / `base_v.mp4`): the single stsd entry is duplicated (optionally with the
//! 5-byte AAC ASC replaced by `12 08`), the single chunk is split into two
//! chunks of 5 samples, and stsc selects the second description for the second
//! chunk (`multi_stsd_first2.m4a` starts on description 2 instead). The
//! `<fixture>.expected` files are generated from system ffprobe 9.1 by
//! `make_expected.py`; `multi_stsd_alt_ref.m4a` and
//! `multi_stsd_first2_ref.m4a` are system FFmpeg 9.1 remuxes
//! (`ffmpeg -i <fixture> -map 0 -c copy -fflags +bitexact <ref>`).
//!
//! The `covr_*` files are system FFmpeg 9.1 outputs (the same tone + JPEG/PNG
//! attached-picture fixtures as `tests/mov_extra6`); the `*_ref.m4a` files are
//! `ffmpeg -i covr_*.m4a -map 0 -c copy -fflags +bitexact covr_*_ref.m4a`.

use std::path::PathBuf;

use rustmpeg_codec_core::avcodec_get_name;
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_formats_mp4::mux::{pkt_side_data, MovMode, MovMuxOptions};
use rustmpeg_formats_mp4::{finish_buffer, MovDemuxer, MovMuxer};
use rustmpeg_util::{pkt_flag, AVPacket, AVERROR_EOF};

fn fixture(name: &str) -> Vec<u8> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("mov_extra9")
        .join(name);
    std::fs::read(&path).unwrap_or_else(|e| panic!("missing fixture {}: {e}", path.display()))
}

fn expected(name: &str) -> Vec<String> {
    let stem = name.rsplit_once('.').map_or(name, |(s, _)| s);
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("mov_extra9")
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
        if *t == pkt_side_data::SKIP_SAMPLES && d.len() >= 8 {
            return (
                u32::from_le_bytes(d[0..4].try_into().unwrap()),
                u32::from_le_bytes(d[4..8].try_into().unwrap()),
            );
        }
    }
    (0, 0)
}

fn new_extradata(p: &AVPacket) -> Option<&[u8]> {
    p.side_data
        .iter()
        .find(|(t, _)| *t == pkt_side_data::NEW_EXTRADATA)
        .map(|(_, d)| d.as_slice())
}

fn to_hex(data: &[u8]) -> String {
    let mut s = String::with_capacity(data.len() * 2);
    for b in data {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

#[derive(Default)]
struct StreamExp {
    codec_name: String,
    extradata_size: usize,
    extradata: String,
}

struct PacketExp {
    pts: i64,
    dts: i64,
    duration: i64,
    size: i64,
    pos: i64,
    flags: String,
    skip: u32,
    discard: u32,
    new_extra: bool,
}

/// Compare one multi-stsd fixture against its ffprobe 9.1 expectation.
fn check_multi(name: &str) {
    let bytes = fixture(name);
    let (ctx, pkts) = run(&bytes);

    let mut streams: Vec<StreamExp> = Vec::new();
    let mut packets: Vec<PacketExp> = Vec::new();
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
                "codec_name" => s.codec_name = value.to_string(),
                "extradata_size" => s.extradata_size = value.parse().unwrap(),
                "extradata" => s.extradata = value.to_string(),
                other => panic!("unexpected stream field {other}"),
            }
        } else if let Some(rest) = key.strip_prefix("packet.") {
            let idx: usize = rest.parse().expect("packet index");
            assert_eq!(idx, packets.len(), "packet lines must be ordered");
            let f: Vec<&str> = value.split(',').collect();
            assert_eq!(f.len(), 9, "packet expectation has 9 fields");
            packets.push(PacketExp {
                pts: f[0].parse().unwrap(),
                dts: f[1].parse().unwrap(),
                duration: f[2].parse().unwrap(),
                size: f[3].parse().unwrap(),
                pos: f[4].parse().unwrap(),
                flags: f[5].to_string(),
                skip: f[6].parse().unwrap(),
                discard: f[7].parse().unwrap(),
                new_extra: f[8] == "1",
            });
        } else {
            panic!("unexpected expectation line {line:?}");
        }
    }

    assert_eq!(ctx.streams.len(), streams.len(), "stream count of {name}");
    for (i, (st, w)) in ctx.streams.iter().zip(&streams).enumerate() {
        assert_eq!(
            avcodec_get_name(st.codecpar.codec_id),
            w.codec_name,
            "stream {i} codec_name of {name}"
        );
        assert_eq!(
            st.codecpar.extradata.len(),
            w.extradata_size,
            "stream {i} extradata_size of {name}"
        );
        assert_eq!(
            to_hex(&st.codecpar.extradata),
            w.extradata,
            "stream {i} extradata of {name}"
        );
    }

    assert_eq!(pkts.len(), packets.len(), "packet count of {name}");
    for (i, (p, w)) in pkts.iter().zip(&packets).enumerate() {
        let (skip, discard) = skip_discard(p);
        assert_eq!(
            (p.pts, p.dts, p.duration, p.size() as i64, p.pos),
            (w.pts, w.dts, w.duration, w.size, w.pos),
            "packet {i} fields of {name}"
        );
        assert_eq!(flags_string(p.flags), w.flags, "packet {i} flags of {name}");
        assert_eq!(
            (skip, discard),
            (w.skip, w.discard),
            "packet {i} skip/discard of {name}"
        );
        assert_eq!(
            new_extradata(p).is_some(),
            w.new_extra,
            "packet {i} NEW_EXTRADATA presence of {name}"
        );
    }
}

fn remux_with_attached(bytes: &[u8], mode: MovMode) -> Vec<u8> {
    let (ctx, pkts) = run(bytes);
    let mut opts = MovMuxOptions::default();
    opts.mode = mode;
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

    // avformat_queue_attached_pictures(): attached pictures are queued as
    // packets before the demuxed packets; mov_write_packet stores them in
    // track->cover_image without writing anything to mdat.
    for st in &ctx.streams {
        if let Some(pic) = &st.attached_pic {
            let mut p = pic.clone();
            p.stream_index = st.index;
            mux.write_packet(&mut out_ctx, &mut io, &p).unwrap();
        }
    }
    for p in &pkts {
        mux.write_packet(&mut out_ctx, &mut io, p).unwrap();
    }
    mux.write_trailer(&mut out_ctx, &mut io).unwrap();
    let mut out = io.into_bytes();
    finish_buffer(&mut out, &out_ctx, &mux);
    out
}

#[test]
fn mov_multi_stsd_audio_matches_ffprobe() {
    check_multi("multi_stsd.m4a");
    check_multi("multi_stsd_alt.m4a");
}

#[test]
fn mov_multi_stsd_primary_extradata_matches_ffprobe() {
    check_multi("multi_stsd_first2.m4a");
}

#[test]
fn mov_multi_stsd_video_matches_ffprobe() {
    // base_v.mp4 has no edit list, so this fixture exercises the legacy
    // sample cursor path in read_packet.
    let base = fixture("base_v.mp4");
    assert!(!base.windows(4).any(|w| w == b"elst"));
    check_multi("multi_stsd_video.mp4");
}

#[test]
fn mov_multi_stsd_new_extradata_payloads() {
    let asc5 = [0x12u8, 0x08, 0x56, 0xe5, 0x00];
    let asc2 = [0x12u8, 0x08];

    // multi_stsd_alt: description 0 carries the 5-byte ASC, description 1 the
    // 2-byte ASC; the switch happens at the first sample of chunk 2 (packet 5).
    let (ctx, pkts) = run(&fixture("multi_stsd_alt.m4a"));
    assert_eq!(ctx.streams[0].codecpar.extradata, asc5);
    for (i, p) in pkts.iter().enumerate() {
        if i == 5 {
            assert_eq!(new_extradata(p), Some(asc2.as_slice()));
        } else {
            assert_eq!(new_extradata(p), None, "packet {i}");
        }
    }

    // multi_stsd_first2: the first sample references description 2, so the
    // primary extradata is entry 1 (2-byte ASC); packet 5 switches back to
    // entry 0 and gets its 5-byte ASC as NEW_EXTRADATA.
    let (ctx, pkts) = run(&fixture("multi_stsd_first2.m4a"));
    assert_eq!(ctx.streams[0].codecpar.extradata, asc2);
    for (i, p) in pkts.iter().enumerate() {
        if i == 5 {
            assert_eq!(new_extradata(p), Some(asc5.as_slice()));
        } else {
            assert_eq!(new_extradata(p), None, "packet {i}");
        }
    }

    // multi_stsd_video: identical duplicated avcC entries still produce a
    // NEW_EXTRADATA side data on the description switch.
    let (ctx, pkts) = run(&fixture("multi_stsd_video.mp4"));
    assert_eq!(ctx.streams[0].codecpar.extradata.len(), 45);
    assert_eq!(new_extradata(&pkts[5]), Some(ctx.streams[0].codecpar.extradata.as_slice()));
    assert!(pkts.iter().enumerate().all(|(i, p)| {
        (i == 5) == new_extradata(p).is_some()
    }));
}

#[test]
fn mov_multi_stsd_remux_byte_identical() {
    // Both fixtures reference two descriptions with different AAC extradata,
    // so FFmpeg's muxer preserves two stsd entries and the remux is fully
    // deterministic.
    for (name, reference) in [
        ("multi_stsd_alt.m4a", "multi_stsd_alt_ref.m4a"),
        ("multi_stsd_first2.m4a", "multi_stsd_first2_ref.m4a"),
    ] {
        let out = remux_with_attached(&fixture(name), MovMode::Ipod);
        assert_eq!(
            out,
            fixture(reference),
            "remux of {name} must be byte-identical to {reference}"
        );
    }
}

#[test]
fn mov_covr_jpeg_remux_byte_identical() {
    let out = remux_with_attached(&fixture("covr_jpg.m4a"), MovMode::Ipod);
    assert_eq!(out, fixture("covr_jpg_ref.m4a"));
    // The covr data atom carries MJPEG's tag 0xD and the exact image bytes.
    let covr = find_box(&out, b"covr").expect("covr box");
    assert_eq!(&covr[12..16], b"data");
    assert_eq!(u32::from_be_bytes(covr[16..20].try_into().unwrap()), 0xD);
    assert_eq!(&covr[24..], &fixture("covr.jpg")[..]);
}

#[test]
fn mov_covr_png_remux_byte_identical() {
    let out = remux_with_attached(&fixture("covr_png.m4a"), MovMode::Ipod);
    assert_eq!(out, fixture("covr_png_ref.m4a"));
    let covr = find_box(&out, b"covr").expect("covr box");
    assert_eq!(&covr[12..16], b"data");
    assert_eq!(u32::from_be_bytes(covr[16..20].try_into().unwrap()), 0xE);
    assert_eq!(&covr[24..], &fixture("covr.png")[..]);
}

/// Second cover packet for the same stream is ignored (upstream logs
/// "Got more than one picture in stream ... ignoring" and returns 0).
#[test]
fn mov_covr_ignores_second_picture() {
    let bytes = fixture("covr_jpg.m4a");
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
    let pic = ctx.streams[1].attached_pic.as_ref().expect("attached pic");
    for _ in 0..2 {
        let mut p = pic.clone();
        p.stream_index = 1;
        mux.write_packet(&mut out_ctx, &mut io, &p).unwrap();
    }
    for p in &pkts {
        mux.write_packet(&mut out_ctx, &mut io, p).unwrap();
    }
    mux.write_trailer(&mut out_ctx, &mut io).unwrap();
    let mut out = io.into_bytes();
    finish_buffer(&mut out, &out_ctx, &mux);
    assert_eq!(out, fixture("covr_jpg_ref.m4a"));
}

/// Return the payload of the first `covr` box (starting at its size field).
fn find_box(data: &[u8], want: &[u8; 4]) -> Option<Vec<u8>> {
    fn walk(data: &[u8], start: usize, end: usize, want: &[u8; 4]) -> Option<(usize, usize)> {
        let mut p = start;
        while p + 8 <= end {
            let sz = u32::from_be_bytes(data[p..p + 4].try_into().unwrap()) as usize;
            if sz < 8 || p + sz > end {
                return None;
            }
            if &data[p + 4..p + 8] == want {
                return Some((p, p + sz));
            }
            if matches!(&data[p + 4..p + 8], b"moov" | b"udta" | b"ilst") {
                if let Some(r) = walk(data, p + 8, p + sz, want) {
                    return Some(r);
                }
            } else if &data[p + 4..p + 8] == b"meta" {
                if let Some(r) = walk(data, p + 12, p + sz, want) {
                    return Some(r);
                }
            }
            p += sz;
        }
        None
    }
    let (s, e) = walk(data, 0, data.len(), want)?;
    Some(data[s..e].to_vec())
}
