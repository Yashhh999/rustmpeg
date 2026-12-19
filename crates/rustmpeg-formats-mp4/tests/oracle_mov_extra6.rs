//! Oracle tests for the `mov.c` demux features added in this wave (FFmpeg
//! release/9.1) against real files produced by the system FFmpeg 9.1:
//!
//! * `mov_read_covr()` – cover art (`covr`) becomes an attached-picture
//!   stream (`AV_DISPOSITION_ATTACHED_PIC`, `AVStream.attached_pic`), with the
//!   codec id from the `data` atom type and the PNG/JPEG magic sniffing.
//! * `mov_metadata_loci()` – 3GPP `loci` location atom -> `location` /
//!   `location-<lang>` metadata.
//! * `mov_metadata_hmmt()` – QuickTime `HMMT` chapter moments -> chapters.
//! * `mov_read_custom()` – the `----` freeform atom (`mean`/`name`/`data`):
//!   `DISCSUBTITLE` mirroring, generic keys and `iTunSMPB` gapless priming.
//!
//! Fixtures (`tests/mov_extra6/`) come from `tests/tone_oracle.m4a`:
//! * `covr_png.m4a` / `covr_jpg.m4a` – the tone muxed with an attached PNG /
//!   JPEG picture (`covr.png` / `covr.jpg` are the pictures extracted again
//!   by the system ffmpeg and are compared byte for byte).
//! * `loci.m4a` – `-metadata location=+37.7749-122.4194/`.
//! * `loci2.m4a` – `-metadata location=... -metadata location-fra=...` with
//!   an altitude and a place name (exercises `location-fra`, `%+f` and the
//!   place suffix).
//! * `custom.m4a` – `-metadata disc_subtitle=Bonus disc` (the muxer writes a
//!   `----`/`DISCSUBTITLE` freeform atom).
//! * `custom_generic.m4a` / `custom_smpb.m4a` – the tone with a hand-built
//!   `----` atom appended to `ilst` (`com.example:TESTKEY=hello` and
//!   `com.apple.iTunes:iTunSMPB=...`), since ffmpeg's muxer only writes the
//!   `DISCSUBTITLE` freeform tag.
//! * `hmmt.m4a` – the tone with a hand-built `HMMT` atom appended to
//!   `moov/udta` (ffmpeg's muxer never writes `HMMT`).
//!
//! The `<fixture>.expected` files are derived from verbatim `ffprobe` 9.1
//! output (`-show_streams -show_format -show_chapters -show_packets -of
//! json`) and use:
//! `format.<tag>=<value>`, `stream.<i>.{codec_type,codec_name,id,time_base,
//! disposition,attached_pic_size,attached_pic_pos}`, `stream.<i>.meta.<tag>=
//! <value>` and `chapter.<n>.{id,time_base,start,end}`. Only fields the
//! demuxer itself produces are listed – ffprobe's decoder- and
//! `avformat_find_stream_info()`-derived stream fields (width/height/pix_fmt
//! of the attached picture, `initial_padding` from edit lists, estimated
//! durations, frame rates) are not part of this oracle.

use std::path::PathBuf;

use rustmpeg_codec_core::avcodec_get_name;
use rustmpeg_codec_core::codec_id::{
    AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_DATA, AVMEDIA_TYPE_VIDEO,
};
use rustmpeg_format_core::avformat::AVChapter;
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{
    disposition, AVFormatContext, InputFormat, AV_TIME_BASE_Q,
};
use rustmpeg_formats_mp4::MovDemuxer;
use rustmpeg_util::{
    av_compare_ts, av_rescale_q, AVPacket, AV_NOPTS_VALUE, AVERROR_EOF,
};

fn fixture(name: &str) -> Vec<u8> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("mov_extra6")
        .join(name);
    std::fs::read(&path).unwrap_or_else(|e| panic!("missing fixture {}: {e}", path.display()))
}

fn expected(name: &str) -> Vec<String> {
    let stem = name.rsplit_once('.').map_or(name, |(s, _)| s);
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("mov_extra6")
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

fn media_type_name(t: i32) -> &'static str {
    match t {
        AVMEDIA_TYPE_VIDEO => "video",
        AVMEDIA_TYPE_AUDIO => "audio",
        AVMEDIA_TYPE_DATA => "data",
        _ => "other",
    }
}

/// `AV_DISPOSITION_*` names in ffprobe's order.
fn disposition_names(d: i32) -> String {
    const NON_DIEGETIC: i32 = 1 << 12;
    let table: [(&str, i32); 19] = [
        ("default", disposition::DEFAULT),
        ("dub", disposition::DUB),
        ("original", disposition::ORIGINAL),
        ("comment", disposition::COMMENT),
        ("lyrics", disposition::LYRICS),
        ("karaoke", disposition::KARAOKE),
        ("forced", disposition::FORCED),
        ("hearing_impaired", disposition::HEARING_IMPAIRED),
        ("visual_impaired", disposition::VISUAL_IMPAIRED),
        ("clean_effects", disposition::CLEAN_EFFECTS),
        ("attached_pic", disposition::ATTACHED_PIC),
        ("timed_thumbnails", disposition::TIMED_THUMBNAILS),
        ("non_diegetic", NON_DIEGETIC),
        ("captions", disposition::CAPTIONS),
        ("descriptions", disposition::DESCRIPTIONS),
        ("metadata", disposition::METADATA),
        ("dependent", disposition::DEPENDENT),
        ("still_image", disposition::STILL_IMAGE),
        ("multilayer", disposition::MULTILAYER),
    ];
    let names: Vec<&str> = table
        .iter()
        .filter(|(_, bit)| d & bit != 0)
        .map(|(n, _)| *n)
        .collect();
    if names.is_empty() {
        "none".to_string()
    } else {
        names.join(",")
    }
}

#[derive(Default)]
struct StreamExp {
    codec_type: Option<String>,
    codec_name: Option<String>,
    id: Option<i32>,
    time_base: Option<String>,
    disposition: Option<String>,
    attached_pic_size: Option<i64>,
    attached_pic_pos: Option<i64>,
    meta: Vec<(String, String)>,
}

#[derive(Default)]
struct ChapterExp {
    id: i64,
    time_base: String,
    start: i64,
    end: i64,
}

fn parse_expected(name: &str) -> (Vec<(String, String)>, Vec<StreamExp>, Vec<ChapterExp>) {
    let mut format_meta = Vec::new();
    let mut streams: Vec<StreamExp> = Vec::new();
    let mut chapters: Vec<ChapterExp> = Vec::new();
    let ensure = |streams: &mut Vec<StreamExp>, idx: usize| {
        while streams.len() <= idx {
            streams.push(StreamExp::default());
        }
    };
    for line in expected(name) {
        let (key, value) = line.split_once('=').expect("key=value");
        if let Some(rest) = key.strip_prefix("format.") {
            format_meta.push((rest.to_string(), value.to_string()));
        } else if let Some(rest) = key.strip_prefix("stream.") {
            let (idx, field) = rest.split_once('.').expect("stream.N.field");
            let idx: usize = idx.parse().expect("stream index");
            ensure(&mut streams, idx);
            let s = &mut streams[idx];
            match field {
                "codec_type" => s.codec_type = Some(value.to_string()),
                "codec_name" => s.codec_name = Some(value.to_string()),
                "id" => s.id = Some(value.parse().expect("stream id")),
                "time_base" => s.time_base = Some(value.to_string()),
                "disposition" => s.disposition = Some(value.to_string()),
                "attached_pic_size" => {
                    s.attached_pic_size = Some(value.parse().expect("pic size"));
                }
                "attached_pic_pos" => {
                    s.attached_pic_pos = Some(value.parse().expect("pic pos"));
                }
                f if f.starts_with("meta.") => {
                    s.meta.push((f["meta.".len()..].to_string(), value.to_string()));
                }
                other => panic!("unexpected stream field {other} in {name}"),
            }
        } else if let Some(rest) = key.strip_prefix("chapter.") {
            let (idx, field) = rest.split_once('.').expect("chapter.N.field");
            let idx: usize = idx.parse().expect("chapter index");
            while chapters.len() <= idx {
                chapters.push(ChapterExp::default());
            }
            let c = &mut chapters[idx];
            match field {
                "id" => c.id = value.parse().expect("chapter id"),
                "time_base" => c.time_base = value.to_string(),
                "start" => c.start = value.parse().expect("chapter start"),
                "end" => c.end = value.parse().expect("chapter end"),
                other => panic!("unexpected chapter field {other} in {name}"),
            }
        } else {
            panic!("unexpected expectation line {line:?} in {name}");
        }
    }
    (format_meta, streams, chapters)
}

/// `compute_chapters_end()` (libavformat/demux.c), applied by
/// `avformat_find_stream_info()` after the demuxer returns. The mov demuxer
/// leaves `end` at `AV_NOPTS_VALUE`; ffprobe reports the post-processed ends.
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

/// Compare one fixture's demuxed metadata/streams/chapters with its ffprobe
/// expectation file.
fn check(name: &str) {
    let bytes = fixture(name);
    let (ctx, _) = run(&bytes);
    let (want_format, want_streams, want_chapters) = parse_expected(name);

    assert_eq!(
        dict_entries(&ctx.metadata),
        want_format,
        "format metadata of {name}"
    );

    assert_eq!(
        ctx.streams.len(),
        want_streams.len(),
        "stream count of {name}"
    );
    for (i, st) in ctx.streams.iter().enumerate() {
        let w = &want_streams[i];
        if let Some(t) = &w.codec_type {
            assert_eq!(
                media_type_name(st.codecpar.codec_type),
                t,
                "stream {i} codec_type of {name}"
            );
        }
        if let Some(n) = &w.codec_name {
            assert_eq!(
                avcodec_get_name(st.codecpar.codec_id),
                n,
                "stream {i} codec_name of {name}"
            );
        }
        if let Some(id) = w.id {
            assert_eq!(st.id, id, "stream {i} id of {name}");
        }
        if let Some(tb) = &w.time_base {
            assert_eq!(
                format!("{}/{}", st.time_base.num, st.time_base.den),
                *tb,
                "stream {i} time_base of {name}"
            );
        }
        if let Some(d) = &w.disposition {
            assert_eq!(
                disposition_names(st.disposition),
                *d,
                "stream {i} disposition of {name}"
            );
        }
        if let Some(sz) = w.attached_pic_size {
            assert_eq!(
                st.attached_pic.as_ref().expect("attached pic").size() as i64,
                sz,
                "stream {i} attached pic size of {name}"
            );
        }
        if let Some(pos) = w.attached_pic_pos {
            assert_eq!(
                st.attached_pic.as_ref().expect("attached pic").pos,
                pos,
                "stream {i} attached pic pos of {name}"
            );
        }
        assert_eq!(st.metadata, w.meta, "stream {i} metadata of {name}");
    }

    if want_chapters.is_empty() {
        assert!(ctx.chapters.is_empty(), "unexpected chapters in {name}");
    } else {
        let mut chapters = ctx.chapters.clone();
        compute_chapters_end(&mut chapters, ctx.duration, ctx.start_time);
        assert_eq!(
            chapters.len(),
            want_chapters.len(),
            "chapter count of {name}"
        );
        for (i, (c, w)) in chapters.iter().zip(&want_chapters).enumerate() {
            assert_eq!(c.id, w.id, "chapter {i} id of {name}");
            assert_eq!(
                format!("{}/{}", c.time_base.num, c.time_base.den),
                w.time_base,
                "chapter {i} time_base of {name}"
            );
            assert_eq!(c.start, w.start, "chapter {i} start of {name}");
            assert_eq!(c.end, w.end, "chapter {i} end of {name}");
        }
    }
}

#[test]
fn mov_covr_png_matches_ffprobe() {
    check("covr_png.m4a");
}

#[test]
fn mov_covr_jpg_matches_ffprobe() {
    check("covr_jpg.m4a");
}

#[test]
fn mov_loci_matches_ffprobe() {
    check("loci.m4a");
    check("loci2.m4a");
}

#[test]
fn mov_hmmt_matches_ffprobe() {
    check("hmmt.m4a");
}

#[test]
fn mov_custom_freeform_matches_ffprobe() {
    check("custom.m4a");
    check("custom_generic.m4a");
    check("custom_smpb.m4a");
}

/// The attached picture payload is exactly the image the system ffmpeg
/// extracts from the stream again; it is never returned by `read_packet`
/// (upstream queues it from `avformat_find_stream_info()` via
/// `avformat_queue_attached_pictures()`, a layer above `mov_read_packet`).
#[test]
fn mov_covr_payload_and_packets() {
    for (name, pic) in [("covr_png.m4a", "covr.png"), ("covr_jpg.m4a", "covr.jpg")] {
        let bytes = fixture(name);
        let (ctx, pkts) = run(&bytes);
        let st = &ctx.streams[1];
        assert_eq!(
            st.attached_pic.as_ref().expect("attached pic").data(),
            &fixture(pic)[..],
            "attached picture payload of {name}"
        );
        assert!(
            pkts.iter().all(|p| p.stream_index != 1),
            "{name}: attached pictures are not read packets"
        );
    }
}

/// `iTunSMPB` priming: ffprobe reports `initial_padding=2112` for
/// `custom_smpb.m4a`; edit lists are not applied by this port so no other
/// stream has a non-zero `initial_padding`.
#[test]
fn mov_itunsmpb_sets_initial_padding() {
    let bytes = fixture("custom_smpb.m4a");
    let (ctx, _) = run(&bytes);
    assert_eq!(ctx.streams[0].codecpar.initial_padding, 2112);
}
