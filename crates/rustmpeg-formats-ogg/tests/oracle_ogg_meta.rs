//! Oracle test for ReplayGain export and OGM chapters in the Vorbis comment
//! path (`ff_replaygain_export` in `vorbis_header`, `ogm_chapter` in
//! `ff_vorbis_comment`) plus the chapter trailer of `ff_vorbiscomment_write`.
//!
//! The two embedded fixtures were produced with the Gyan FFmpeg 9.1; see
//! `tests/fixtures/ogg_meta_oracle.txt` for the exact generation and oracle
//! commands. The test compares the demuxed streams, stream tags, chapters
//! and the Vorbis ReplayGain side-data payload against the ffprobe 9.1
//! record, then remuxes each fixture bitexactly (`-fflags +bitexact
//! -serial_offset 0`) and checks the MD5 of the reference Ogg muxer output.
//!
//! `compute_chapters_end()` (libavformat/demux.c) is the
//! `avformat_find_stream_info` step after the demuxer: ffprobe's chapter
//! `end` values come from it while `ogm_chapter` leaves `end =
//! AV_NOPTS_VALUE`, so it is replicated here (like the FLAC/MP4 oracle
//! tests do).

use std::path::PathBuf;

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avformat::AVChapter;
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, AVStream, InputFormat, OutputFormat, flags};
use rustmpeg_format_core::replaygain::AVReplayGain;
use rustmpeg_formats_ogg::{OggDemuxer, OggMuxer};
use rustmpeg_util::{AV_NOPTS_VALUE, AVERROR_EOF, AVPacket, AVRational, av_rescale_q};

fn fixture_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn hex_bytes(s: &str) -> Vec<u8> {
    let digits: Vec<u8> = s.bytes().filter(|b| b.is_ascii_hexdigit()).collect();
    assert!(digits.len() % 2 == 0, "odd hex digit count");
    digits
        .chunks(2)
        .map(|pair| {
            let hi = (pair[0] as char).to_digit(16).expect("hex digit");
            let lo = (pair[1] as char).to_digit(16).expect("hex digit");
            (hi * 16 + lo) as u8
        })
        .collect()
}

fn fixture_bytes(name: &str) -> Vec<u8> {
    let p = fixture_dir().join(name);
    if name.ends_with(".hex") {
        let text =
            std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("read {}: {e}", p.display()));
        hex_bytes(&text)
    } else {
        std::fs::read(&p).unwrap_or_else(|e| panic!("read {}: {e}", p.display()))
    }
}

fn md5_hex(data: &[u8]) -> String {
    rustmpeg_util::av_md5_digest(data)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct StreamRec {
    index: i32,
    codec: String,
    codec_type: String,
    sample_rate: i32,
    channels: i32,
    time_base: String,
    start_pts: Option<i64>,
    duration_ts: Option<i64>,
    extradata_size: usize,
    side_data: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ChapterRec {
    id: i64,
    time_base: String,
    start: i64,
    end: i64,
    title: String,
}

#[derive(Debug, Clone, Default)]
struct FileRec {
    name: String,
    streams: Vec<StreamRec>,
    tags: Vec<(String, String)>,
    chapters: Vec<ChapterRec>,
    remux: Option<(String, usize)>,
}

fn fields(line: &str) -> Vec<(&str, &str)> {
    line.split('|')
        .skip(1)
        .map(|f| f.split_once('=').expect("key=value"))
        .collect()
}

fn field<'a>(fields: &[(&'a str, &'a str)], key: &str) -> &'a str {
    fields
        .iter()
        .find(|(k, _)| *k == key)
        .unwrap_or_else(|| panic!("missing field {key}"))
        .1
}

fn opt_i64(s: &str) -> Option<i64> {
    if s == "N" || s.is_empty() {
        None
    } else {
        Some(s.parse().expect("timestamp"))
    }
}

fn load_oracle() -> Vec<FileRec> {
    let text =
        std::fs::read_to_string(fixture_dir().join("ogg_meta_oracle.txt")).expect("oracle text");
    let mut out: Vec<FileRec> = Vec::new();
    for line in text.lines() {
        if line.is_empty() || line.starts_with('#') || line == "END" {
            continue;
        }
        let kind = line.split('|').next().unwrap();
        if kind == "FILE" {
            out.push(FileRec {
                name: field(&fields(line), "name").to_string(),
                ..Default::default()
            });
            continue;
        }
        if kind == "TAG" {
            let rest = line.strip_prefix("TAG|").unwrap();
            let (k, v) = rest.split_once('=').expect("tag key=value");
            out.last_mut()
                .expect("FILE first")
                .tags
                .push((k.to_string(), v.to_string()));
            continue;
        }
        let f = fields(line);
        let cur = out.last_mut().expect("FILE first");
        match kind {
            "STREAM" => cur.streams.push(StreamRec {
                index: field(&f, "index").parse().unwrap(),
                codec: field(&f, "codec").to_string(),
                codec_type: field(&f, "type").to_string(),
                sample_rate: field(&f, "sample_rate").parse().unwrap(),
                channels: field(&f, "channels").parse().unwrap(),
                time_base: field(&f, "time_base").to_string(),
                start_pts: opt_i64(field(&f, "start_pts")),
                duration_ts: opt_i64(field(&f, "duration_ts")),
                extradata_size: field(&f, "extradata_size").parse().unwrap(),
                side_data: field(&f, "side_data").to_string(),
            }),
            "CHAPTER" => cur.chapters.push(ChapterRec {
                id: field(&f, "id").parse().unwrap(),
                time_base: field(&f, "time_base").to_string(),
                start: field(&f, "start").parse().unwrap(),
                end: field(&f, "end").parse().unwrap(),
                title: field(&f, "title").to_string(),
            }),
            "REMUX" => {
                cur.remux = Some((
                    field(&f, "md5").to_string(),
                    field(&f, "size").parse().unwrap(),
                ));
            }
            other => panic!("unknown oracle record {other}"),
        }
    }
    out
}

fn codec_name(id: i32) -> &'static str {
    match id {
        AV_CODEC_ID_VORBIS => "vorbis",
        AV_CODEC_ID_OPUS => "opus",
        _ => "none",
    }
}

fn media_type_name(t: i32) -> &'static str {
    match t {
        AVMEDIA_TYPE_AUDIO => "audio",
        AVMEDIA_TYPE_VIDEO => "video",
        _ => "unknown",
    }
}

fn tb_string(tb: AVRational) -> String {
    format!("{}/{}", tb.num, tb.den)
}

struct Demuxed {
    demux: OggDemuxer,
    ctx: AVFormatContext,
    packets: Vec<AVPacket>,
}

fn demux_all(name: &str, data: &[u8]) -> Demuxed {
    let mut io = MemoryIo::from_slice(data);
    let mut demux = OggDemuxer::new();
    let mut ctx = AVFormatContext::new(name);
    demux
        .read_header(&mut ctx, &mut io)
        .unwrap_or_else(|e| panic!("{name}: read_header failed with {e}"));
    let mut packets = Vec::new();
    loop {
        match demux.read_packet(&mut ctx, &mut io) {
            Ok(p) => packets.push(p),
            Err(e) => {
                assert_eq!(e, AVERROR_EOF, "{name}: expected clean EOF, got {e}");
                break;
            }
        }
    }
    Demuxed {
        demux,
        ctx,
        packets,
    }
}

/// `compute_chapters_end()` (libavformat/demux.c).
fn compute_chapters_end(chapters: &mut [AVChapter], duration: i64, start_time: i64) {
    if chapters.is_empty() {
        return;
    }
    let mut max_time = 0i64;
    if duration > 0 && start_time < i64::MAX - duration {
        max_time = duration
            + if start_time == AV_NOPTS_VALUE {
                0
            } else {
                start_time
            };
    }
    let mut order: Vec<usize> = (0..chapters.len()).collect();
    order.sort_by_key(|&i| chapters[i].start);
    for (k, &i) in order.iter().enumerate() {
        if chapters[i].end != AV_NOPTS_VALUE {
            continue;
        }
        let tb = chapters[i].time_base;
        let mut end = if max_time != 0 {
            av_rescale_q(max_time, AVRational::new(1, 1_000_000), tb)
        } else {
            i64::MAX
        };
        if k + 1 < order.len() {
            let next = &chapters[order[k + 1]];
            let next_start = av_rescale_q(next.start, next.time_base, tb);
            if next_start > chapters[i].start && next_start < end {
                end = next_start;
            }
        }
        chapters[i].end = if end == i64::MAX || end < chapters[i].start {
            chapters[i].start
        } else {
            end
        };
    }
}

#[test]
fn replaygain_and_chapters_match_ffprobe_oracle() {
    let oracle = load_oracle();
    assert_eq!(oracle.len(), 2, "expected both oracle files");
    for f in &oracle {
        let data = fixture_bytes(&f.name);
        let Demuxed { demux, ctx, .. } = demux_all(&f.name, &data);

        // --- streams ---
        assert_eq!(
            ctx.streams.len(),
            f.streams.len(),
            "{}: stream count",
            f.name
        );
        for (exp, st) in f.streams.iter().zip(ctx.streams.iter()) {
            let s = format!("{}: stream {}", f.name, exp.index);
            assert_eq!(st.index, exp.index, "{s}: index");
            assert_eq!(codec_name(st.codecpar.codec_id), exp.codec, "{s}: codec");
            assert_eq!(
                media_type_name(st.codecpar.codec_type),
                exp.codec_type,
                "{s}: type"
            );
            assert_eq!(st.codecpar.sample_rate, exp.sample_rate, "{s}: sample rate");
            assert_eq!(
                st.codecpar.ch_layout.nb_channels, exp.channels,
                "{s}: channels"
            );
            assert_eq!(tb_string(st.time_base), exp.time_base, "{s}: time base");
            assert_eq!(
                st.duration,
                exp.duration_ts.unwrap_or(AV_NOPTS_VALUE),
                "{s}: duration"
            );
            assert_eq!(
                st.codecpar.extradata.len(),
                exp.extradata_size,
                "{s}: extradata size"
            );
            // The Vorbis/Opus mappings set start_time from the first granule.
            assert_eq!(
                st.start_time,
                exp.start_pts.unwrap_or(AV_NOPTS_VALUE),
                "{s}: start pts"
            );

            // SIDE_DATA: only the Vorbis mapping runs ff_replaygain_export.
            let ours = if demux.streams[exp.index as usize].replaygain.is_some() {
                "Replay Gain"
            } else {
                ""
            };
            assert_eq!(ours, exp.side_data, "{s}: side data");
        }

        // --- stream tags (CHAPTERxxx tags are consumed, ReplayGain is not) ---
        assert_eq!(ctx.streams[0].metadata, f.tags, "{}: stream tags", f.name);

        // --- chapters, as avpriv_new_chapter() stores them ---
        assert_eq!(ctx.chapters.len(), f.chapters.len(), "{}: chapters", f.name);
        for (exp, ch) in f.chapters.iter().zip(ctx.chapters.iter()) {
            let s = format!("{}: chapter id {}", f.name, exp.id);
            assert_eq!(ch.id, exp.id, "{s}: id");
            assert_eq!(tb_string(ch.time_base), exp.time_base, "{s}: time base");
            assert_eq!(ch.start, exp.start, "{s}: start");
            // avpriv_new_chapter() stores end = AV_NOPTS_VALUE.
            assert_eq!(ch.end, AV_NOPTS_VALUE, "{s}: raw end");
            let title = ch
                .metadata
                .iter()
                .find(|(k, _)| k == "title")
                .map_or("", |(_, v)| v.as_str());
            assert_eq!(title, exp.title, "{s}: title");
        }

        // --- chapter ends computed by avformat_find_stream_info ---
        let mut with_end = ctx.chapters.clone();
        let mut ctx = ctx;
        ctx.deduce_timing();
        compute_chapters_end(&mut with_end, ctx.duration, ctx.start_time);
        for (exp, ch) in f.chapters.iter().zip(with_end.iter()) {
            assert_eq!(ch.end, exp.end, "{}: chapter {} end", f.name, exp.id);
        }
    }
}

/// The ReplayGain payload attached by the Vorbis comment header: exact
/// microbels and peaks parsed from the TAG lines.
#[test]
fn replaygain_values_match_the_tags() {
    let data = fixture_bytes("meta_vorbis.ogg.hex");
    let Demuxed { demux, .. } = demux_all("meta_vorbis.ogg", &data);
    assert_eq!(
        demux.streams[0].replaygain,
        Some(AVReplayGain {
            track_gain: -723_000, // "-7.23 dB"
            track_peak: 50_000,   // "0.5"
            album_gain: -650_000, // "-6.50 dB"
            album_peak: 90_000,   // "0.9"
        })
    );

    // The Opus mapping only parses the comment; no ReplayGain side data.
    let data = fixture_bytes("meta_opus.ogg.hex");
    let Demuxed { demux, .. } = demux_all("meta_opus.ogg", &data);
    assert_eq!(demux.streams[0].replaygain, None);
}

/// Build the mux-side context from a demuxed one, mirroring the ffmpeg CLI:
/// codec parameters, time base and metadata are copied, and the chapters are
/// transferred (`copy_chapters`, no time offset for these fixtures).
fn mux_ctx_from(demuxed: &AVFormatContext) -> AVFormatContext {
    let mut ctx = AVFormatContext::new("mux.ogg");
    for st in &demuxed.streams {
        let mut n = AVStream::new(st.index);
        n.id = st.id;
        n.codecpar = st.codecpar.clone();
        n.time_base = st.time_base;
        n.sample_aspect_ratio = st.sample_aspect_ratio;
        n.r_frame_rate = st.r_frame_rate;
        n.metadata.clone_from(&st.metadata);
        ctx.streams.push(n);
    }
    ctx.chapters = demuxed.chapters.clone();
    ctx
}

#[test]
fn meta_fixtures_remux_byte_identical() {
    for f in load_oracle() {
        let Some((md5, size)) = &f.remux else {
            continue;
        };
        let data = fixture_bytes(&f.name);
        let Demuxed { ctx, packets, .. } = demux_all(&f.name, &data);
        let mut mctx = mux_ctx_from(&ctx);
        mctx.flags |= flags::BITEXACT;
        let mut muxer = OggMuxer::new();
        muxer.set_serial_offset(0);
        let mut out = MemoryIo::new_writable();
        muxer.write_header(&mut mctx, &mut out).unwrap();
        for p in &packets {
            muxer.write_packet(&mut mctx, &mut out, p).unwrap();
        }
        muxer.write_trailer(&mut mctx, &mut out).unwrap();
        let bytes = out.into_bytes();
        assert_eq!(bytes.len(), *size, "{}: remux size", f.name);
        assert_eq!(md5_hex(&bytes), *md5, "{}: remux bytes", f.name);
    }
}
