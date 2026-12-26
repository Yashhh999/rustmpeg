//! Oracle tests for the next MOV demuxer pieces from FFmpeg release/9.1:
//!
//! * `AVFormatContext.video_codec_id` in `mov_skip_multiple_stsd()`, the
//!   duplicate-`stsd` rejection in `mov_read_stsd()` and `stsd_version`.
//! * HEVC open-GOP key points: `mov_read_sgpd()` (`sync` grouping),
//!   `mov_read_sbgp()` (`sync` table), `build_open_gop_key_points()`,
//!   `is_open_key_sample()`, `can_seek_to_key_sample()`, and the
//!   `mov_seek_stream()` / `mov_read_seek()` / `mov_get_skip_samples()` seek
//!   path exposed as [`MovDemuxer::read_seek_stream`] and
//!   [`MovDemuxer::read_seek_file`].
//!
//! All fixtures live in `tests/mov_extra10/` and are built from system FFmpeg
//! 9.1 output:
//!
//! * `hevc_base.mp4` - 30-frame 64x64 HEVC clip with B-frames, an edit list
//!   and CRA keyframes at samples 3, 8, 13, 18, 23 (`stss` 1,4,9,14,19,24).
//! * `hevc_open_gop.mp4` - the same file with an injected `sgpd` `sync` box
//!   (NAL unit type 21 = `HEVC_NAL_CRA_NUT`) and `sbgp` `sync` box marking
//!   those CRA samples as open-GOP key points.
//! * `hevc_sync_idr.mp4` - the same injection but with NAL unit type 19
//!   (`IDR_W_RADL`), so no open-GOP key points are found.
//! * `multi_tag.mp4` - a real FFmpeg H.264 MP4 whose single `stsd` entry is
//!   duplicated with the second entry's fourcc changed to `hev1`.
//! * `dup_stsd.m4a` - a real FFmpeg AAC M4A with a duplicated `stsd` box.
//!
//! The expected outputs (`multi_tag.expected`, `hevc_seek.expected`,
//! `dup_stsd.expected`) are generated from system FFmpeg 9.1 by
//! `make_expected.py`:
//!
//! ```text
//! ffmpeg -hide_banner -v info [-vcodec hevc] -i multi_tag.mp4 -map 0 -c copy
//!        -frames:v 1 -f framemd5 -
//! ffmpeg -hide_banner -v trace -ss <t> -i <fixture> -map 0 -c copy -copyinkf
//!        -t 0.01 -f null -
//! ffmpeg -hide_banner -v error -ss <t> -i <fixture> -map 0 -c copy -copyinkf
//!        -frames:v 1 -f framemd5 -
//! ffmpeg -hide_banner -v error -i dup_stsd.m4a -f null -
//! ```
//!
//! `multi_tag.expected` stores the codec name, fourcc, width/height and
//! `#extradata` size:md5 from the first command. `hevc_seek.expected` stores
//! `fixture,ts_us,found_sample,size,md5` where `found_sample` is parsed from
//! the `stream 0, found sample N` trace line and `size`/`md5` come from the
//! `framemd5` line of the first packet after the seek.

use std::collections::BTreeMap;
use std::path::PathBuf;

use rustmpeg_codec_core::avcodec_get_name;
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::{MemoryIo, AVSEEK_FLAG_BACKWARD};
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_formats_mp4::{MovDemuxOptions, MovDemuxer};
use rustmpeg_util::{av_md5_digest, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};

fn fixture(name: &str) -> Vec<u8> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("mov_extra10")
        .join(name);
    std::fs::read(&path).unwrap_or_else(|e| panic!("missing fixture {}: {e}", path.display()))
}

fn expected_lines(name: &str) -> Vec<String> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("mov_extra10")
        .join(name);
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("missing expectation {}: {e}", path.display()));
    text.lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
        .map(str::to_string)
        .collect()
}

fn md5_hex(data: &[u8]) -> String {
    let d = av_md5_digest(data);
    let mut s = String::with_capacity(32);
    for b in d {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

fn demux_all_with_options(
    bytes: &[u8],
    opts: MovDemuxOptions,
) -> Result<(AVFormatContext, Vec<AVPacket>), i32> {
    let mut demux = MovDemuxer::with_options(opts);
    let mut ctx = AVFormatContext::new("in.mp4");
    let mut io = MemoryIo::from_slice(bytes);
    demux.read_header(&mut ctx, &mut io)?;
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
    Ok((ctx, pkts))
}

#[test]
fn mov_video_codec_id_multi_stsd_matches_ffmpeg() {
    let mut exp: BTreeMap<String, String> = BTreeMap::new();
    for line in expected_lines("multi_tag.expected") {
        let (k, v) = line.split_once('=').expect("key=value");
        exp.insert(k.to_string(), v.to_string());
    }

    let bytes = fixture("multi_tag.mp4");
    let default_extradata = {
        let (ctx, _) = demux_all_with_options(&bytes, MovDemuxOptions::default()).unwrap();
        ctx.streams[0].codecpar.extradata.clone()
    };

    for (label, video_codec_id) in [
        ("default", AV_CODEC_ID_NONE),
        ("h264", AV_CODEC_ID_H264),
        ("hevc", AV_CODEC_ID_HEVC),
    ] {
        let opts = MovDemuxOptions {
            video_codec_id,
            ..MovDemuxOptions::default()
        };
        let (ctx, _) = demux_all_with_options(&bytes, opts).unwrap();
        assert_eq!(ctx.streams.len(), 1, "{label}: stream count");
        let st = &ctx.streams[0];
        let tag = String::from_utf8_lossy(&st.codecpar.codec_tag.to_le_bytes()).into_owned();
        let ext = &st.codecpar.extradata;
        assert_eq!(
            avcodec_get_name(st.codecpar.codec_id),
            exp[&format!("{label}.codec")],
            "{label}: codec_name"
        );
        assert_eq!(tag, exp[&format!("{label}.tag")], "{label}: codec_tag");
        assert_eq!(
            st.codecpar.width.to_string(),
            exp[&format!("{label}.width")],
            "{label}: width"
        );
        assert_eq!(
            st.codecpar.height.to_string(),
            exp[&format!("{label}.height")],
            "{label}: height"
        );
        assert_eq!(
            format!("{}:{}", ext.len(), md5_hex(ext)),
            exp[&format!("{label}.extradata")],
            "{label}: extradata size:md5"
        );
        assert_eq!(
            ext, &default_extradata,
            "{label}: primary extradata is entry 0"
        );
    }

    // A video_codec_id that matches neither stsd entry still skips the second
    // one (ff_codec_get_id(movvideo_tags, 'hev1') == HEVC != MPEG4).
    let opts = MovDemuxOptions {
        video_codec_id: AV_CODEC_ID_MPEG4,
        ..MovDemuxOptions::default()
    };
    let (ctx, _) = demux_all_with_options(&bytes, opts).unwrap();
    assert_eq!(ctx.streams[0].codecpar.codec_id, AV_CODEC_ID_H264);
    assert_eq!(
        ctx.streams[0].codecpar.codec_tag,
        u32::from_le_bytes(*b"avc1")
    );
}

#[test]
fn mov_video_codec_id_preserves_packets() {
    let bytes = fixture("multi_tag.mp4");
    let (ctx0, pkts0) = demux_all_with_options(&bytes, MovDemuxOptions::default()).unwrap();
    assert_eq!(pkts0.len(), 10);

    for video_codec_id in [AV_CODEC_ID_H264, AV_CODEC_ID_HEVC, AV_CODEC_ID_MPEG4] {
        let opts = MovDemuxOptions {
            video_codec_id,
            ..MovDemuxOptions::default()
        };
        let (ctx, pkts) = demux_all_with_options(&bytes, opts).unwrap();
        assert_eq!(pkts.len(), pkts0.len());
        assert_eq!(
            ctx.streams[0].codecpar.extradata,
            ctx0.streams[0].codecpar.extradata
        );
        for (i, (a, b)) in pkts.iter().zip(&pkts0).enumerate() {
            assert_eq!(a.data(), b.data(), "packet {i} payload");
            assert_eq!(a.pos, b.pos, "packet {i} pos");
            assert_eq!((a.pts, a.dts, a.duration), (b.pts, b.dts, b.duration));
            assert!(a
                .side_data
                .iter()
                .all(|(t, _)| *t != rustmpeg_formats_mp4::mux::pkt_side_data::NEW_EXTRADATA));
        }
    }
}

#[test]
fn mov_seek_legacy_cursor_matches_index() {
    // multi_tag.mp4 has no edit list, so it exercises the legacy stsz/stsc
    // cursor path; seeking must reposition that cursor to the same sample.
    let bytes = fixture("multi_tag.mp4");
    assert!(!bytes.windows(4).any(|w| w == b"elst"));
    let (_, full) = demux_all_with_options(&bytes, MovDemuxOptions::default()).unwrap();
    assert_eq!(full.len(), 10);
    for (ts, want_sample) in [(0i64, 0usize), (1536, 0), (2560, 5), (4096, 5)] {
        let mut demux = MovDemuxer::new();
        let mut ctx = AVFormatContext::new("in.mp4");
        let mut io = MemoryIo::from_slice(&bytes);
        demux.read_header(&mut ctx, &mut io).unwrap();
        demux
            .read_seek_stream(&mut ctx, &mut io, 0, ts, AVSEEK_FLAG_BACKWARD)
            .unwrap();
        let first = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(first.pos, full[want_sample].pos, "ts={ts}");
        assert_eq!(first.data(), full[want_sample].data(), "ts={ts}");
        assert_eq!(first.pts, full[want_sample].pts, "ts={ts}");
    }
}

#[test]
fn mov_duplicate_stsd_matches_ffmpeg_error() {
    let mut exp_error = 0i32;
    for line in expected_lines("dup_stsd.expected") {
        if let Some(v) = line.strip_prefix("error_code=") {
            exp_error = v.parse().unwrap();
        }
    }
    assert_eq!(exp_error, AVERROR_INVALIDDATA);
    let bytes = fixture("dup_stsd.m4a");
    let err = demux_all_with_options(&bytes, MovDemuxOptions::default()).unwrap_err();
    assert_eq!(err, exp_error);
}

#[test]
fn mov_hevc_open_gop_seek_file_matches_ffmpeg() {
    let mut all_packets: BTreeMap<String, Vec<AVPacket>> = BTreeMap::new();
    for line in expected_lines("hevc_seek.expected") {
        let f: Vec<&str> = line.split(',').collect();
        assert_eq!(f.len(), 5, "expected line: {line}");
        let fixture_name = f[0];
        let ts_us: i64 = f[1].parse().unwrap();
        let found_sample: usize = f[2].parse().unwrap();
        let size: usize = f[3].parse().unwrap();
        let md5 = f[4];

        if !all_packets.contains_key(fixture_name) {
            let bytes = fixture(fixture_name);
            let (_, pkts) = demux_all_with_options(&bytes, MovDemuxOptions::default()).unwrap();
            assert_eq!(pkts.len(), 30, "{fixture_name}: packet count");
            all_packets.insert(fixture_name.to_string(), pkts);
        }
        let full = &all_packets[fixture_name];

        let bytes = fixture(fixture_name);
        let mut demux = MovDemuxer::new();
        let mut ctx = AVFormatContext::new("in.mp4");
        let mut io = MemoryIo::from_slice(&bytes);
        demux.read_header(&mut ctx, &mut io).unwrap();
        // ffmpeg -ss <t> -i <fixture>:
        // avformat_seek_file(ic, -1, INT64_MIN, ts, ts, 0)
        demux
            .read_seek_file(&mut ctx, &mut io, -1, i64::MIN, ts_us, ts_us, 0)
            .unwrap_or_else(|e| panic!("{fixture_name} ts={ts_us}: seek failed {e}"));
        let first = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(first.stream_index, 0);
        assert_eq!(
            first.pos, full[found_sample].pos,
            "{fixture_name} ts={ts_us}: pos of first packet after seek"
        );
        assert_eq!(
            first.data(),
            full[found_sample].data(),
            "{fixture_name} ts={ts_us}: payload of first packet after seek"
        );
        assert_eq!(first.size(), size, "{fixture_name} ts={ts_us}: size");
        assert_eq!(md5_hex(first.data()), md5, "{fixture_name} ts={ts_us}: md5");
    }
}

#[test]
fn mov_hevc_open_gop_seek_stream_and_flags() {
    let open = fixture("hevc_open_gop.mp4");
    let base = fixture("hevc_base.mp4");
    let idr = fixture("hevc_sync_idr.mp4");

    // (fixture, stream timestamp, flags, expected first packet pos)
    let cases: &[(&[u8], i64, i32, i64)] = &[
        // 1536 ticks (0.12 s): base/idr select CRA sample 3; open-GOP rejects it
        // and falls back to sample 0.
        (&base, 1536, AVSEEK_FLAG_BACKWARD, 666),
        (&idr, 1536, AVSEEK_FLAG_BACKWARD, 666),
        (&open, 1536, AVSEEK_FLAG_BACKWARD, 44),
        // 4096 ticks (0.32 s): base/idr select CRA sample 8; open-GOP falls
        // back to the previous CRA (sample 3) which is acceptable at 4096.
        (&base, 4096, AVSEEK_FLAG_BACKWARD, 1358),
        (&idr, 4096, AVSEEK_FLAG_BACKWARD, 1358),
        (&open, 4096, AVSEEK_FLAG_BACKWARD, 666),
    ];
    for &(bytes, ts, flags, want_pos) in cases {
        let mut demux = MovDemuxer::new();
        let mut ctx = AVFormatContext::new("in.mp4");
        let mut io = MemoryIo::from_slice(bytes);
        demux.read_header(&mut ctx, &mut io).unwrap();
        demux
            .read_seek_stream(&mut ctx, &mut io, 0, ts, flags)
            .unwrap();
        let first = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(first.pos, want_pos, "ts={ts} flags={flags}");
    }

    // The trait read_seek() uses the local first-stream timebase convention.
    let mut demux = MovDemuxer::new();
    let mut ctx = AVFormatContext::new("in.mp4");
    let mut io = MemoryIo::from_slice(&open);
    demux.read_header(&mut ctx, &mut io).unwrap();
    demux.read_seek(&mut ctx, &mut io, 4096, false).unwrap();
    assert_eq!(demux.read_packet(&mut ctx, &mut io).unwrap().pos, 666);
    assert_eq!(demux.read_seek(&mut ctx, &mut io, 4096, true), Err(-1));

    // seek_streams_individually = false walks the global sample order until
    // it reaches the target sample.
    let opts = MovDemuxOptions {
        seek_streams_individually: false,
        ..MovDemuxOptions::default()
    };
    let mut demux = MovDemuxer::with_options(opts);
    let mut ctx = AVFormatContext::new("in.mp4");
    let mut io = MemoryIo::from_slice(&open);
    demux.read_header(&mut ctx, &mut io).unwrap();
    demux
        .read_seek_stream(&mut ctx, &mut io, 0, 4096, AVSEEK_FLAG_BACKWARD)
        .unwrap();
    assert_eq!(demux.read_packet(&mut ctx, &mut io).unwrap().pos, 666);

    // avformat_seek_file validation.
    let mut demux = MovDemuxer::new();
    let mut ctx = AVFormatContext::new("in.mp4");
    let mut io = MemoryIo::from_slice(&open);
    demux.read_header(&mut ctx, &mut io).unwrap();
    assert_eq!(
        demux.read_seek_file(&mut ctx, &mut io, -1, 10, 5, 0, 0),
        Err(-1)
    );
    assert_eq!(
        demux.read_seek_file(&mut ctx, &mut io, 1, 0, 0, 0, 0),
        Err(-22)
    );
}
