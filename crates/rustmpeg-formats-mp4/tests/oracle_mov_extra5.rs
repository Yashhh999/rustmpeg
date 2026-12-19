//! Oracle tests for two `mov.c` metadata features (FFmpeg release/9.1)
//! against real files produced by the system FFmpeg 9.1:
//!
//! * `mov_metadata_creation_time()` – `mvhd`/`mdhd` creation time
//!   (`ff_dict_set_timestamp` formatting, the pre-1970 heuristic and the
//!   version 0/1 layouts).
//! * `mov_read_chpl()` – Nero chapter atom (`avpriv_new_chapter`), with the
//!   `end` values ffprobe reports coming from `compute_chapters_end()` in
//!   `avformat_find_stream_info()` rather than from `mov.c`.
//!
//! Fixtures (`tests/mov_extra5/`), all written by the system `ffmpeg` 9.1
//! from `tests/tone_oracle.m4a`:
//! * `creation_time_v1.m4a` – `-metadata creation_time=2021-03-04T05:06:07Z`
//!   (the 1904-based value exceeds INT32_MAX, so `mvhd`/`mdhd` are version 1).
//! * `creation_time_v0.m4a` – `-metadata creation_time=1968-05-06T07:08:09Z`
//!   (version 0). Upstream's "before 1970" heuristic treats the 1904-based
//!   value as a Unix timestamp, so ffprobe reports 2034-05-07T07:08:09Z –
//!   the quirk this port must reproduce.
//! * `chpl.m4a` – the tone muxed with a two-chapter FFMETADATA file, then the
//!   `tref` child fourcc `chap` patched to `junk` so the QuickTime chapter
//!   *track* is not read and the `udta/chpl` atom is the only chapter source.
//!
//! The `.expected` files hold verbatim `ffprobe` 9.1 output:
//! `format.<tag>=<value>` / `stream.<idx>.<tag>=<value>` for metadata and
//! `chapter.<n>.<field>=<value>` for chapters.

use std::path::PathBuf;

use rustmpeg_format_core::avformat::AVChapter;
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, AV_TIME_BASE_Q};
use rustmpeg_formats_mp4::MovDemuxer;
use rustmpeg_util::{av_compare_ts, av_rescale_q, AVPacket, AV_NOPTS_VALUE, AVERROR_EOF};

fn fixture(name: &str) -> Vec<u8> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("mov_extra5")
        .join(name);
    std::fs::read(&path).unwrap_or_else(|e| panic!("missing fixture {}: {e}", path.display()))
}

fn expected(name: &str) -> Vec<String> {
    let stem = name.rsplit_once('.').map_or(name, |(s, _)| s);
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("mov_extra5")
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

fn dict_entries(d: &Option<rustmpeg_util::opt::AVDictionary>) -> Vec<(String, String)> {
    d.as_ref()
        .map(|d| {
            d.entries()
                .iter()
                .map(|e| (e.key.clone(), e.value.clone().unwrap_or_default()))
                .collect()
        })
        .unwrap_or_default()
}

/// Compare demuxed metadata against the ffprobe expectation file.
#[test]
fn mov_creation_time_matches_ffprobe() {
    for name in ["creation_time_v1.m4a", "creation_time_v0.m4a"] {
        let bytes = fixture(name);
        let (ctx, _) = run(&bytes);
        let mut want_format: Vec<(String, String)> = Vec::new();
        let mut want_streams: Vec<Vec<(String, String)>> = vec![Vec::new(); ctx.streams.len()];
        for line in expected(name) {
            if let Some(rest) = line.strip_prefix("format.") {
                let (k, v) = rest.split_once('=').expect("key=value");
                want_format.push((k.to_string(), v.to_string()));
            } else if let Some(rest) = line.strip_prefix("stream.") {
                let (idx, kv) = rest.split_once('.').expect("stream.N.key=value");
                let (k, v) = kv.split_once('=').expect("key=value");
                let idx: usize = idx.parse().expect("stream index");
                assert!(
                    idx < want_streams.len(),
                    "expectation for stream {idx} of {name}"
                );
                want_streams[idx].push((k.to_string(), v.to_string()));
            }
        }
        assert_eq!(
            dict_entries(&ctx.metadata),
            want_format,
            "format metadata of {name}"
        );
        for (i, st) in ctx.streams.iter().enumerate() {
            assert_eq!(
                st.metadata, want_streams[i],
                "stream {i} metadata of {name}"
            );
        }
    }
}

/// `compute_chapters_end()` (libavformat/demux.c), applied by
/// `avformat_find_stream_info()` after the demuxer returns. The mov demuxer
/// leaves `end` at `AV_NOPTS_VALUE`; this is the post-processing ffprobe
/// output reflects, so the test applies it before comparing.
fn compute_chapters_end(chapters: &mut [AVChapter], duration: i64, start_time: i64) {
    if chapters.is_empty() {
        return;
    }
    let max_time = if duration > 0 && start_time < i64::MAX - duration {
        duration + if start_time == AV_NOPTS_VALUE { 0 } else { start_time }
    } else {
        0
    };
    let mut order: Vec<usize> = (0..chapters.len()).collect();
    order.sort_by(|&a, &b| {
        let ca = &chapters[a];
        let cb = &chapters[b];
        let delta = av_compare_ts(ca.start, ca.time_base, cb.start, cb.time_base);
        if delta != 0 {
            delta.cmp(&0)
        } else {
            ca.id.cmp(&cb.id)
        }
    });
    for (pos, &i) in order.iter().enumerate() {
        if chapters[i].end != AV_NOPTS_VALUE {
            continue;
        }
        let (start, time_base) = (chapters[i].start, chapters[i].time_base);
        let mut end = if max_time != 0 {
            av_rescale_q(max_time, AV_TIME_BASE_Q, time_base)
        } else {
            i64::MAX
        };
        if pos + 1 < order.len() {
            let next = &chapters[order[pos + 1]];
            let next_start = av_rescale_q(next.start, next.time_base, time_base);
            if next_start > start && next_start < end {
                end = next_start;
            }
        }
        let ch = &mut chapters[i];
        ch.end = if end == i64::MAX || end < ch.start {
            ch.start
        } else {
            end
        };
    }
}

/// `chpl` chapters: id, 1/10000000 time base, start and title straight from
/// the atom; `end` is `AV_NOPTS_VALUE` until `compute_chapters_end()`.
#[test]
fn mov_chpl_chapters_match_ffprobe() {
    let bytes = fixture("chpl.m4a");
    let (ctx, _) = run(&bytes);

    // mov.c itself never sets an end.
    assert_eq!(ctx.chapters.len(), 2);
    for ch in &ctx.chapters {
        assert_eq!(ch.end, AV_NOPTS_VALUE, "mov_read_chpl leaves end unset");
    }

    let mut our: Vec<(i64, String, i64, i64, String)> = ctx
        .chapters
        .iter()
        .map(|c| {
            (
                c.id,
                format!("{}/{}", c.time_base.num, c.time_base.den),
                c.start,
                c.end,
                c.metadata
                    .iter()
                    .find(|(k, _)| k == "title")
                    .map(|(_, v)| v.clone())
                    .unwrap_or_default(),
            )
        })
        .collect();

    let mut with_end = ctx.chapters.clone();
    compute_chapters_end(&mut with_end, ctx.duration, ctx.start_time);
    for (dst, c) in our.iter_mut().zip(&with_end) {
        dst.3 = c.end;
    }

    let mut want: Vec<(i64, String, i64, i64, String)> = Vec::new();
    let mut cur: Option<(i64, String, i64, i64, String)> = None;
    for line in expected("chpl.m4a") {
        let rest = line.strip_prefix("chapter.").expect("chapter line");
        let (idx, kv) = rest.split_once('.').expect("chapter.N.field=value");
        let (k, v) = kv.split_once('=').expect("key=value");
        let idx: usize = idx.parse().expect("chapter index");
        assert_eq!(idx, want.len(), "chapter lines must be ordered");
        if cur.is_none() {
            cur = Some((0, String::new(), 0, 0, String::new()));
        }
        let c = cur.as_mut().unwrap();
        match k {
            "id" => c.0 = v.parse().unwrap(),
            "time_base" => c.1 = v.to_string(),
            "start" => c.2 = v.parse().unwrap(),
            "end" => c.3 = v.parse().unwrap(),
            "title" => {
                c.4 = v.to_string();
                want.push(cur.take().unwrap());
            }
            other => panic!("unexpected chapter field {other}"),
        }
    }
    assert_eq!(our, want, "chapters of chpl.m4a");
}
