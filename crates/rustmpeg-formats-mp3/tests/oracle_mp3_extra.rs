//! Oracle differential for the MP3 demuxer extensions and the ID3v2 test
//! programs.
//!
//! `tests/mp3_extra/*.mp3` are real files produced by the reference build
//! (`ffmpeg version 9.1-full_build-www.gyan.dev`, libavformat 63.16.100);
//! `*.ffprobe.txt` is verbatim selected `ffprobe -show_streams -show_format`
//! output from the same build, so it encodes exactly what libavformat's
//! mp3dec/ID3v2 code produced.
//!
//! The fixture families cover the release/9.1 demuxer features that were
//! missing from the first port:
//! - `vbri.mp3`: a VBRI header (`mp3_parse_vbri_tag`) supplies frames/size;
//! - `itunes.mp3`: an iTunSMPB `TXXX` comment (`mp3_parse_itunes_smpb` +
//!   `ff_itunes_parse_smpb`) supplies gapless info when there is no LAME tag;
//! - `xing_info.mp3`: a CBR "Info" tag (`is_cbr` keeps the header bitrate);
//! - `xing_bad_size.mp3`: the Xing size is smaller than the file, so the
//!   frame count is dropped (concatenated-file detection) and the duration is
//!   estimated from the bitrate;
//! - `itunes_hex.mp3`: iTunSMPB fields with signs and `0x`/`0X` prefixes
//!   (` -0x0 +0x840 0X1C0 0x1F40`), exercising libc `sscanf` `%16llx`
//!   semantics;
//! - `ffmpeg_h_demuxer_mp3.txt`: verbatim `ffmpeg -h demuxer=mp3` output for
//!   the `mp3dec.c` `demuxer_class` AVOption table (`usetoc`).
//!
//! The ID3v2 tests at the end port `libavformat/tests/id3v2enc.c` and
//! `libavformat/tests/id3v2chap.c` (chapter size ambiguity and subframe
//! mutations); `libavformat/tests/id3v2.c`'s read-and-print harness is
//! already covered by `oracle_id3v2.rs`.

use std::process::Command;

use rustmpeg_format_core::InputFormat;
use rustmpeg_format_core::avio::{AVSEEK_FLAG_BACKWARD, MemoryIo};
use rustmpeg_format_core::context::{AV_TIME_BASE_Q, AVFormatContext, flags as fmt_flags};
use rustmpeg_formats_mp3::id3v2::{
    ID3V2_DEFAULT_MAGIC, ID3V2_HEADER_SIZE, Id3v2Chapter, Metadata, id3v2_parse_chapters,
    id3v2_read_dict, id3v2_tag_len,
};
use rustmpeg_formats_mp3::id3v2enc::{
    Id3v2ChapterInput, Id3v2EncContext, Id3v2Writer, id3v2_finish, id3v2_start,
};
use rustmpeg_formats_mp3::{
    Mp3Demuxer, mp3_demuxer_class, mp3_demuxer_options,
};
use rustmpeg_util::error::AVERROR_OPTION_NOT_FOUND;
use rustmpeg_util::opt::av_opt_show2;
use rustmpeg_util::{AVERROR_EOF, AVRational};
use rustmpeg_util::{av_rescale, av_rescale_q};

fn load(name: &str) -> Vec<u8> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/mp3_extra")
        .join(name);
    std::fs::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

#[derive(Default, Debug)]
struct PExpect {
    stream: Vec<(String, String)>,
    format: Vec<(String, String)>,
}

fn parse_expect(name: &str) -> PExpect {
    let text = String::from_utf8(load(&format!("{name}.ffprobe.txt"))).unwrap();
    let mut e = PExpect::default();
    let mut section = "";
    for line in text.lines() {
        match line {
            "[STREAM]" => {
                section = "stream";
                continue;
            }
            "[/STREAM]" => {
                section = "";
                continue;
            }
            "[FORMAT]" => {
                section = "format";
                continue;
            }
            "[/FORMAT]" => {
                section = "";
                continue;
            }
            _ => {}
        }
        let (k, v) = line.split_once('=').unwrap_or((line, ""));
        match section {
            "stream" => e.stream.push((k.into(), v.into())),
            "format" => e.format.push((k.into(), v.into())),
            _ => {}
        }
    }
    e
}

fn demux(name: &str) -> (AVFormatContext, Vec<rustmpeg_util::AVPacket>) {
    demux_data(&load(name), name)
}

fn demux_data(data: &[u8], name: &str) -> (AVFormatContext, Vec<rustmpeg_util::AVPacket>) {
    let mut io = MemoryIo::from_slice(data);
    let mut ctx = AVFormatContext::new(name);
    let mut d = Mp3Demuxer::new();
    d.read_header(&mut ctx, &mut io).unwrap();
    let mut pkts = Vec::new();
    loop {
        match d.read_packet(&mut ctx, &mut io) {
            Ok(p) => pkts.push(p),
            Err(c) if c == AVERROR_EOF => break,
            Err(c) => panic!("{name}: packet error {c}"),
        }
    }
    (ctx, pkts)
}

fn seconds(ts: i64, tb: AVRational) -> String {
    format!("{:.6}", ts as f64 * f64::from(tb.num) / f64::from(tb.den))
}

/// Compare the demuxer-observable stream/format fields with the reference.
fn check_fixture(name: &str, check_format_duration: bool) {
    let exp = parse_expect(name);
    let (ctx, pkts) = demux(name);
    assert!(!pkts.is_empty(), "{name}: no packets");
    let st = &ctx.streams[0];
    let tb = st.time_base;
    for (k, v) in &exp.stream {
        match k.as_str() {
            "sample_rate" => assert_eq!(st.codecpar.sample_rate.to_string(), *v, "{name}: {k}"),
            "channels" => assert_eq!(
                st.codecpar.ch_layout.nb_channels.to_string(),
                *v,
                "{name}: {k}"
            ),
            "time_base" => assert_eq!(format!("{}/{}", tb.num, tb.den), *v, "{name}: {k}"),
            "start_pts" => assert_eq!(st.start_time.to_string(), *v, "{name}: {k}"),
            "start_time" => assert_eq!(seconds(st.start_time, tb), *v, "{name}: {k}"),
            "duration_ts" => assert_eq!(st.duration.to_string(), *v, "{name}: {k}"),
            "duration" => assert_eq!(seconds(st.duration, tb), *v, "{name}: {k}"),
            "bit_rate" => assert_eq!(st.codecpar.bit_rate.to_string(), *v, "{name}: {k}"),
            // codec_name is always mp3 for these fixtures
            _ => {}
        }
    }
    for (k, v) in &exp.format {
        match k.as_str() {
            "format_name" => assert_eq!(ctx.format_name, *v, "{name}: {k}"),
            "start_time" => assert_eq!(
                format!("{:.6}", ctx.start_time as f64 / 1e6),
                *v,
                "{name}: {k}"
            ),
            "duration" if check_format_duration => {
                assert_eq!(
                    format!("{:.6}", ctx.duration as f64 / 1e6),
                    *v,
                    "{name}: {k}"
                );
            }
            "bit_rate" => assert_eq!(ctx.bit_rate.to_string(), *v, "{name}: {k}"),
            "size" => assert_eq!(load(name).len().to_string(), *v, "{name}: {k}"),
            _ => {}
        }
    }
}

#[test]
fn vbri_tag_oracle() {
    check_fixture("vbri.mp3", true);
    let (ctx, pkts) = demux("vbri.mp3");
    // The VBR tag frame is not delivered as a packet (upstream seeks over it).
    assert!(pkts[0].pos > 0, "first packet must be after the tag frame");
    assert_eq!(ctx.streams[0].codecpar.initial_padding, 0);
    // pts are contiguous whole frames in 1/14112000
    assert_eq!(
        pkts[1].pts - pkts[0].pts,
        pkts[0].duration,
        "packet pts step = frame duration"
    );
}

#[test]
fn itunes_smpb_oracle() {
    check_fixture("itunes.mp3", true);
    let (ctx, pkts) = demux("itunes.mp3");
    let st = &ctx.streams[0];
    // priming 0x840 samples (2112), remainder 0x1C0 (448), samples 0x1F40 (8000)
    assert_eq!(st.codecpar.initial_padding, 0x840);
    assert_eq!(st.codecpar.trailing_padding, 0x1C0);
    assert_eq!(st.start_time, 0x840 * 320);
    assert_eq!(st.duration, 0x1F40 * 320);
    // no Xing/VBRI tag frame is skipped: the first packet is the first audio
    // frame, right after the leading ID3v2 tag.
    let tag_len = id3v2_tag_len(&load("itunes.mp3"));
    assert_eq!(pkts[0].pos, i64::from(tag_len));
}

/// `replaygain_tags.mp3` is `seek_cbr.mp3` remuxed by the reference build
/// with four `REPLAYGAIN_*` metadata entries written as `TXXX` frames.
/// ffprobe 9.1 reports a Replay Gain side-data entry; our demuxer must run
/// `ff_replaygain_export(st, s->metadata)` and expose the parsed values.
#[test]
fn replaygain_metadata_export_oracle() {
    use rustmpeg_format_core::replaygain::AVReplayGain;

    check_fixture("replaygain_tags.mp3", true);
    let text = String::from_utf8(load("replaygain_tags.mp3.ffprobe.txt")).unwrap();
    assert!(text.contains("side_data_type=Replay Gain"));

    let data = load("replaygain_tags.mp3");
    let mut io = MemoryIo::from_slice(&data);
    let mut ctx = AVFormatContext::new("replaygain_tags.mp3");
    let mut d = Mp3Demuxer::new();
    d.read_header(&mut ctx, &mut io).unwrap();
    // ff_replaygain_export(): parse_value("-7.23 dB", INT32_MIN),
    // parse_value("0.986", 0), parse_value("+3.4 dB", INT32_MIN),
    // parse_value("1.15", 0) with 100000 = 1 dB / full scale.
    let expected = AVReplayGain {
        track_gain: -723_000,
        track_peak: 98_600,
        album_gain: 340_000,
        album_peak: 115_000,
    };
    assert_eq!(d.replaygain(), Some(expected));
    assert_eq!(d.replaygain_entries(), &[expected]);
}

#[test]
fn xing_info_cbr_keeps_header_bitrate() {
    check_fixture("xing_info.mp3", true);
    let (ctx, _) = demux("xing_info.mp3");
    // Info tag = CBR: the header bitrate is not replaced by the
    // stream-size/frame-count estimate.
    assert_eq!(ctx.streams[0].codecpar.bit_rate, 128_000);
    // LAME delay 576 + decoder delay 529
    assert_eq!(ctx.streams[0].codecpar.initial_padding, 1105);
}

#[test]
fn lame_gapless_from_existing_fixture() {
    // Reference ffprobe 9.1 on tests/id3v2/ff_v24_all_bx.mp3:
    //   start_pts=353600 duration_ts=7056000 bit_rate=128000
    let path =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/id3v2/ff_v24_all_bx.mp3");
    let data = std::fs::read(&path).unwrap();
    let (ctx, _) = demux_data(&data, "ff_v24_all_bx.mp3");
    let st = &ctx.streams[0];
    assert_eq!(st.time_base, AVRational::new(1, 14_112_000));
    assert_eq!(st.start_time, 353_600);
    assert_eq!(st.duration, 7_056_000);
    assert_eq!(st.codecpar.bit_rate, 128_000);
    assert_eq!(st.codecpar.initial_padding, 1105);
}

#[test]
fn concatenated_file_drops_xing_frame_count() {
    check_fixture("xing_bad_size.mp3", true);
    // The Xing size field was patched to a quarter of the real file size, so
    // mp3dec drops the frame count and estimates the duration from the
    // bitrate over the bytes left after the tag frame.
    let (ctx, _) = demux("xing_bad_size.mp3");
    let st = &ctx.streams[0];
    assert_eq!(st.duration, 1_842_498); // ffprobe duration_ts
    // 2089 bytes (file minus the 417-byte tag frame) at 128 kbit/s.
    assert_eq!(
        st.duration,
        ((2089i128 * 8 * 14_112_000 + 64_000) / 128_000) as i64
    );
    // AV_TIME_BASE duration, rounded like av_rescale_q: 0.130563 s (the exact
    // stream value is 1842498/14112000 = 0.1305619...).
    assert_eq!(ctx.duration, 130_563);
}

// ---------------------------------------------------------------------------
// mp3_seek / mp3_sync / read_xing_toc
// ---------------------------------------------------------------------------

/// Expected first demuxed packet pts after
/// `ffmpeg -ss <ss> [-usetoc 1 | -fflags +fastseek] -i <file>`, captured from
/// the reference build (`ffmpeg version 9.1-full_build-www.gyan.dev`,
/// libavformat 63.16.100) with `-debug_ts` (`demuxer -> ist_index` lines).
/// `None` means the reference run logged "Could not seek to ...", i.e.
/// mp3_sync hit EOF (`CHECK_SEEK_FAILED` -> `AVERROR(EINVAL)`).
///
/// The target timestamp is the one fftools computes:
/// `av_rescale_q(ss + ctx.start_time, AV_TIME_BASE_Q, st.time_base)` and
/// `avformat_seek_file(..., INT64_MIN, ts, ts, 0)` ends up passing
/// `AVSEEK_FLAG_BACKWARD` for positive timestamps (the C overflow check
/// wraps; the reference build behaves backward). `usetoc`/`fastseek` are
/// open-time options, so they are set before `read_header`.
struct SeekCase {
    file: &'static str,
    usetoc: bool,
    fast_seek: bool,
    /// `-ss` in microseconds.
    ss_us: i64,
    expect_pts: Option<i64>,
}

const SEEK_CASES: &[SeekCase] = &[
    // xing_info.mp3 (CBR "Info" tag, 5 frames)
    SeekCase {
        file: "xing_info.mp3",
        usetoc: true,
        fast_seek: false,
        ss_us: 1_000,
        expect_pts: Some(350_208),
    },
    SeekCase {
        file: "xing_info.mp3",
        usetoc: true,
        fast_seek: false,
        ss_us: 5_000,
        expect_pts: Some(423_936),
    },
    SeekCase {
        file: "xing_info.mp3",
        usetoc: true,
        fast_seek: false,
        ss_us: 10_000,
        expect_pts: Some(479_232),
    },
    SeekCase {
        file: "xing_info.mp3",
        usetoc: true,
        fast_seek: false,
        ss_us: 20_000,
        expect_pts: Some(626_688),
    },
    SeekCase {
        file: "xing_info.mp3",
        usetoc: true,
        fast_seek: false,
        ss_us: 30_000,
        expect_pts: None,
    },
    SeekCase {
        file: "xing_info.mp3",
        usetoc: false,
        fast_seek: true,
        ss_us: 1_000,
        expect_pts: Some(368_640),
    },
    SeekCase {
        file: "xing_info.mp3",
        usetoc: false,
        fast_seek: true,
        ss_us: 5_000,
        expect_pts: Some(368_640),
    },
    SeekCase {
        file: "xing_info.mp3",
        usetoc: false,
        fast_seek: true,
        ss_us: 10_000,
        expect_pts: Some(737_280),
    },
    SeekCase {
        file: "xing_info.mp3",
        usetoc: false,
        fast_seek: true,
        ss_us: 20_000,
        expect_pts: Some(737_280),
    },
    SeekCase {
        file: "xing_info.mp3",
        usetoc: false,
        fast_seek: true,
        ss_us: 30_000,
        expect_pts: None,
    },
    // seek_cbr.mp3 (0.5 s CBR "Info", 21 frames): TOC path and scaling path.
    SeekCase {
        file: "seek_cbr.mp3",
        usetoc: true,
        fast_seek: false,
        ss_us: 50_000,
        expect_pts: Some(1_006_387),
    },
    SeekCase {
        file: "seek_cbr.mp3",
        usetoc: true,
        fast_seek: false,
        ss_us: 100_000,
        expect_pts: Some(1_703_117),
    },
    SeekCase {
        file: "seek_cbr.mp3",
        usetoc: true,
        fast_seek: false,
        ss_us: 250_000,
        expect_pts: Some(3_870_720),
    },
    SeekCase {
        file: "seek_cbr.mp3",
        usetoc: true,
        fast_seek: false,
        ss_us: 400_000,
        expect_pts: Some(5_960_909),
    },
    SeekCase {
        file: "seek_cbr.mp3",
        usetoc: false,
        fast_seek: true,
        ss_us: 50_000,
        expect_pts: Some(1_105_920),
    },
    SeekCase {
        file: "seek_cbr.mp3",
        usetoc: false,
        fast_seek: true,
        ss_us: 100_000,
        expect_pts: Some(1_843_200),
    },
    SeekCase {
        file: "seek_cbr.mp3",
        usetoc: false,
        fast_seek: true,
        ss_us: 250_000,
        expect_pts: Some(4_055_040),
    },
    SeekCase {
        file: "seek_cbr.mp3",
        usetoc: false,
        fast_seek: true,
        ss_us: 400_000,
        expect_pts: Some(6_266_880),
    },
    // seek_vbr.mp3 (0.5 s VBR Xing, 21 frames): fastseek also takes the TOC
    // path because the file is not CBR.
    SeekCase {
        file: "seek_vbr.mp3",
        usetoc: true,
        fast_seek: false,
        ss_us: 50_000,
        expect_pts: Some(1_006_387),
    },
    SeekCase {
        file: "seek_vbr.mp3",
        usetoc: true,
        fast_seek: false,
        ss_us: 200_000,
        expect_pts: Some(3_173_990),
    },
    SeekCase {
        file: "seek_vbr.mp3",
        usetoc: false,
        fast_seek: true,
        ss_us: 50_000,
        expect_pts: Some(1_006_387),
    },
    SeekCase {
        file: "seek_vbr.mp3",
        usetoc: false,
        fast_seek: true,
        ss_us: 200_000,
        expect_pts: Some(3_173_990),
    },
];

#[test]
fn seek_fixtures_header_fields() {
    check_fixture("seek_cbr.mp3", true);
    check_fixture("seek_vbr.mp3", true);
}

#[test]
fn seek_matches_reference() {
    for c in SEEK_CASES {
        let data = load(c.file);
        let mut io = MemoryIo::from_slice(&data);
        let mut ctx = AVFormatContext::new(c.file);
        if c.fast_seek {
            ctx.flags |= fmt_flags::FAST_SEEK;
        }
        let mut d = Mp3Demuxer::new();
        d.usetoc = c.usetoc;
        d.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(
            d.xing_toc(),
            !d.index_entries().is_empty(),
            "{}: xing_toc flag",
            c.file
        );
        let tb = ctx.streams[0].time_base;
        let ts = av_rescale_q(c.ss_us + ctx.start_time, AV_TIME_BASE_Q, tb);
        match d.mp3_seek(ts, AVSEEK_FLAG_BACKWARD, c.fast_seek) {
            Ok(()) => {
                let pkt = d.read_packet(&mut ctx, &mut io).unwrap();
                assert_eq!(
                    Some(pkt.pts),
                    c.expect_pts,
                    "{} usetoc={} fastseek={} ss={}us: first packet pts",
                    c.file,
                    c.usetoc,
                    c.fast_seek,
                    c.ss_us
                );
            }
            Err(e) => {
                assert_eq!(
                    c.expect_pts, None,
                    "{} usetoc={} fastseek={} ss={}us: seek failed with {e}",
                    c.file, c.usetoc, c.fast_seek, c.ss_us
                );
                assert_eq!(e, -22, "{}: mp3_sync EOF is AVERROR(EINVAL)", c.file);
            }
        }
    }
}

/// The `InputFormat::read_seek` glue forwards timestamp seeks to `mp3_seek`
/// with `AVSEEK_FLAG_BACKWARD` (the direction avformat_seek_file resolves to)
/// and clamps byte seeks to the payload.
#[test]
fn read_seek_glue() {
    let data = load("seek_cbr.mp3");
    let mut io = MemoryIo::from_slice(&data);
    let mut ctx = AVFormatContext::new("seek_cbr.mp3");
    let mut d = Mp3Demuxer::new();
    d.usetoc = true;
    d.read_header(&mut ctx, &mut io).unwrap();
    let tb = ctx.streams[0].time_base;
    let ts = av_rescale_q(100_000 + ctx.start_time, AV_TIME_BASE_Q, tb);
    d.read_seek(&mut ctx, &mut io, ts, false).unwrap();
    assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap().pts, 1_703_117);
    // AVSEEK_FLAG_BYTE: reposition without touching the frame index.
    d.read_seek(&mut ctx, &mut io, 1000, true).unwrap();
    let pkt = d.read_packet(&mut ctx, &mut io).unwrap();
    assert!(pkt.pos >= 1000, "resynced after the byte position");
}

/// The TOC is only turned into index entries when `usetoc`/`fastseek` was set
/// at open time (`fill_index`), and every entry is shifted by the audio start
/// (`mp3_read_header`). 21 frames of 1152 samples at 44100 Hz give a TOC
/// timestamp step of `av_rescale(i, 21*1152*14112000/44100, 100)`.
#[test]
fn xing_toc_index_entries() {
    let data = load("seek_cbr.mp3");
    let mut io = MemoryIo::from_slice(&data);
    let mut ctx = AVFormatContext::new("seek_cbr.mp3");
    let mut d = Mp3Demuxer::new();
    d.read_header(&mut ctx, &mut io).unwrap();
    // Without the usetoc/fastseek option upstream leaves the index empty.
    assert!(!d.xing_toc());
    assert!(d.index_entries().is_empty());

    let mut io = MemoryIo::from_slice(&data);
    let mut ctx = AVFormatContext::new("seek_cbr.mp3");
    let mut d = Mp3Demuxer::new();
    d.usetoc = true;
    d.read_header(&mut ctx, &mut io).unwrap();
    assert!(d.xing_toc());
    assert_eq!(d.index_entries().len(), 100);
    let audio_start = 462; // ID3v2 tag (45) + the 417-byte Xing frame
    let xing_size = u32::from_be_bytes(data[93..97].try_into().unwrap()) as i64;
    assert_eq!(xing_size, 9194);
    let duration = av_rescale_q(
        21i64 * 1152,
        rustmpeg_util::AVRational::new(1, 44_100),
        rustmpeg_util::AVRational::new(1, 14_112_000),
    );
    let toc: &[u8] = &data[97..197];
    for (i, e) in d.index_entries().iter().enumerate() {
        assert_eq!(
            e.pos,
            av_rescale(toc[i] as i64, xing_size, 256) + audio_start
        );
        assert_eq!(e.timestamp, av_rescale(i as i64, duration, 100));
        assert_eq!(e.flags & 1, 1, "AVINDEX_KEYFRAME");
    }
}

// ---------------------------------------------------------------------------
// ID3v1 tail (ff_id3v1_read in mp3_read_header)
// ---------------------------------------------------------------------------

fn demux_named(dir: &str, name: &str) -> (AVFormatContext, Vec<rustmpeg_util::AVPacket>) {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join(dir)
        .join(name);
    let data = std::fs::read(&path).unwrap();
    demux_data(&data, name)
}

fn metadata_pairs(ctx: &AVFormatContext) -> Vec<(String, String)> {
    ctx.metadata
        .as_ref()
        .map(|d| {
            d.entries()
                .iter()
                .map(|e| (e.key.clone(), e.value.clone().unwrap_or_default()))
                .collect()
        })
        .unwrap_or_default()
}

#[test]
fn id3v1_tail_metadata_oracle() {
    // Reference ffprobe 9.1 format tags of c_v1_only.mp3 (stored in
    // c_v1_only.mp3.ffprobe.txt): the demuxer reads the trailing ID3v1 tag
    // because there is no ID3v2 metadata.
    let (ctx, _) = demux_named("id3v2", "c_v1_only.mp3");
    assert_eq!(
        metadata_pairs(&ctx),
        [
            ("title".to_string(), "Title One".to_string()),
            ("artist".to_string(), "Artist One".to_string()),
            ("album".to_string(), "Album One".to_string()),
            ("date".to_string(), "1999".to_string()),
            ("comment".to_string(), "Comment One".to_string()),
            ("track".to_string(), "7".to_string()),
            ("genre".to_string(), "Rock".to_string()),
        ]
    );
}

/// The trailing ID3v1 tag is never delivered as audio: the whole-frame model
/// stops at EOF after the last frame, like the parser that drops the tag.
/// Reference `ffprobe -show_entries packet=size,pos`: 417/418/418 at
/// 417, 834, 1252.
#[test]
fn id3v1_tail_is_not_delivered_as_audio() {
    let (_, pkts) = demux_named("id3v2", "c_v1_only.mp3");
    let sizes: Vec<usize> = pkts.iter().map(|p| p.data().len()).collect();
    let poss: Vec<i64> = pkts.iter().map(|p| p.pos).collect();
    assert_eq!(sizes, [417, 418, 418]);
    assert_eq!(poss, [417, 834, 1252]);
}

#[test]
fn id3v2_metadata_wins_over_id3v1() {
    // Prepending an ID3v2 tag to a file with an ID3v1 tail must keep the
    // ID3v2 dictionary (av_dict_count > 0 skips ff_id3v1_read). Reference
    // ffprobe 9.1 on this crafted file prints exactly the ID3v2 tags:
    // genre=Rock title=Hello World artist=Alice album=Album X date=...
    // comment=... track=7 (never the ID3v1 "Title One" set).
    let v2 = std::fs::read(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/id3v2/ff_v24_all_bx.mp3"),
    )
    .unwrap();
    let v1 = std::fs::read(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/id3v2/c_v1_only.mp3"),
    )
    .unwrap();
    let tag_len = id3v2_tag_len(&v2) as usize;
    let mut data = v2[..tag_len].to_vec();
    data.extend_from_slice(&v1);
    let (ctx, _) = demux_data(&data, "v24_then_v1.mp3");
    assert_eq!(
        metadata_pairs(&ctx),
        [
            ("genre".to_string(), "Rock".to_string()),
            ("title".to_string(), "Hello World".to_string()),
            ("artist".to_string(), "Alice".to_string()),
            ("album".to_string(), "Album X".to_string()),
            ("date".to_string(), "2004-05-06".to_string()),
            ("comment".to_string(), "Nice track".to_string()),
            ("track".to_string(), "7".to_string()),
        ]
    );
}

#[test]
fn empty_id3v2_falls_back_to_id3v1() {
    // A 10-byte empty ID3v2 header leaves the dictionary empty, so
    // ff_id3v1_read still runs (av_dict_count == 0). Reference ffprobe 9.1:
    // the ID3v1 tags are shown.
    let v1 = std::fs::read(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/id3v2/c_v1_only.mp3"),
    )
    .unwrap();
    let mut data = b"ID3\x04\x00\x00\x00\x00\x00\x00".to_vec();
    data.extend_from_slice(&v1);
    let (ctx, _) = demux_data(&data, "empty_v2_then_v1.mp3");
    let md = metadata_pairs(&ctx);
    assert_eq!(md.len(), 7, "{md:?}");
    assert_eq!(md[0], ("title".to_string(), "Title One".to_string()));
    assert_eq!(md[6], ("genre".to_string(), "Rock".to_string()));
}

// ---------------------------------------------------------------------------
// libavformat/tests/id3v2enc.c
// ---------------------------------------------------------------------------

#[test]
fn id3v2_read_harness_port() {
    // libavformat/tests/id3v2.c reads a tag and prints `key=value` for every
    // dictionary entry (its AV_FDEBUG_ID3V2 debug log is below the default
    // log level, and this port has no logging). Reference ffprobe 9.1 shows
    // the same entries for tests/id3v2/ff_v24_all_bx.mp3.
    let path =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/id3v2/ff_v24_all_bx.mp3");
    let data = std::fs::read(&path).unwrap();
    let mut io = MemoryIo::from_slice(&data);
    let res = id3v2_read_dict(&mut io, ID3V2_DEFAULT_MAGIC);
    let printed: Vec<String> = res
        .metadata
        .iter()
        .map(|(k, v)| format!("{k}={v}"))
        .collect();
    assert_eq!(
        printed,
        [
            "genre=Rock",
            "title=Hello World",
            "artist=Alice",
            "album=Album X",
            "date=2004-05-06",
            "comment=Nice track",
            "track=7",
        ]
    );
}

#[test]
fn id3v2enc_context_reuse_port() {
    let mut out = String::new();
    for version in 3..=4 {
        let mut id3 = Id3v2EncContext::default();
        for tag in 0..3 {
            // Test zeroed, reused, and explicitly nonzero contexts.
            if tag == 2 {
                id3.len = 123;
            }
            let mut buf = Vec::new();
            id3v2_start(&mut id3, &mut buf, version, ID3V2_DEFAULT_MAGIC);
            let initial_len = id3.len;
            id3v2_finish(&mut id3, &mut buf, 10);
            assert!(buf.len() >= ID3V2_HEADER_SIZE as usize);
            out.push_str(&format!(
                "version={version} tag={tag} initial_len={initial_len} declared={} actual={}\n",
                id3v2_tag_len(&buf),
                buf.len()
            ));
        }
    }
    // Reference stdout of the C program: ff_id3v2_start always resets len.
    let mut expected = String::new();
    for version in 3..=4 {
        for tag in 0..3 {
            expected.push_str(&format!(
                "version={version} tag={tag} initial_len=0 declared=20 actual=20\n"
            ));
        }
    }
    assert_eq!(out, expected);
}

// ---------------------------------------------------------------------------
// libavformat/tests/id3v2chap.c
// ---------------------------------------------------------------------------

fn read_chapters(buf: &[u8]) -> Vec<Id3v2Chapter> {
    let mut io = MemoryIo::from_slice(buf);
    let res = id3v2_read_dict(&mut io, ID3V2_DEFAULT_MAGIC);
    id3v2_parse_chapters(&res.extra_meta)
}

fn chap_roundtrip(version: i32, ambiguous: bool) {
    let title_len = if ambiguous { 224 } else { 150 };
    let long_title = "L".repeat(title_len);
    let mut chapters = vec![
        Id3v2ChapterInput {
            start: 0,
            end: 1000,
            time_base: AVRational::new(1, 1000),
            metadata: vec![("title".to_string(), long_title.clone())],
        },
        Id3v2ChapterInput {
            start: 1000,
            end: 2000,
            time_base: AVRational::new(1, 1000),
            metadata: vec![("title".to_string(), "End".to_string())],
        },
    ];
    let mut md: Metadata = Vec::new();
    let mut w = Id3v2Writer::start(version, ID3V2_DEFAULT_MAGIC);
    w.write_metadata(&mut md, &mut chapters).unwrap();
    w.finish(if ambiguous { 300 } else { 10 });
    let mut buf = w.into_bytes();
    assert!(buf.len() >= ID3V2_HEADER_SIZE as usize);
    assert_eq!(
        id3v2_tag_len(&buf),
        buf.len() as i32,
        "v{version}: declared tag size"
    );

    let chap_pos = (0..=buf.len() - 10)
        .find(|&i| &buf[i..i + 4] == b"CHAP")
        .expect("CHAP frame");
    assert_eq!(&buf[chap_pos..chap_pos + 4], b"CHAP");

    let chaps = read_chapters(&buf);
    assert_eq!(chaps.len(), 2, "v{version}: chapters");
    assert_eq!(
        chaps[0].metadata,
        vec![("title".to_string(), long_title.clone())]
    );
    assert_eq!(
        chaps[1].metadata,
        vec![("title".to_string(), "End".to_string())]
    );
    assert_eq!((chaps[0].start, chaps[0].end), (0, 1000));
    assert_eq!((chaps[1].start, chaps[1].end), (1000, 2000));

    if ambiguous {
        // A 224-byte title makes the CHAP payload 256 bytes. First test a
        // valid synchsafe 256-byte CHAP (00 00 02 00, raw 512) followed by an
        // empty TPE1 frame and a TALB frame inside the padding area, so
        // check_tag() must accept nlen == 0 at the 256-byte boundary rather
        // than falling through to the raw 512-byte offset in zero padding.
        // Then test the non-conforming plain size 00 00 01 00, whose high
        // bits are clear so the synchsafe candidate at 128 bytes must be
        // rejected by checking the oversized LLLL frame header inside the
        // title.
        assert!(chap_pos + 10 + 256 + 45 + 27 <= buf.len());
        let ch1_copy: Vec<u8> = buf[chap_pos + 10 + 256..chap_pos + 10 + 256 + 45].to_vec();
        buf[chap_pos + 10 + 256..chap_pos + 10 + 266]
            .copy_from_slice(b"TPE1\x00\x00\x00\x00\x00\x00");
        buf[chap_pos + 10 + 266..chap_pos + 10 + 283]
            .copy_from_slice(b"TALB\x00\x00\x00\x07\x00\x00\x03World\x00");
        buf[chap_pos + 10 + 283..chap_pos + 10 + 283 + 45].copy_from_slice(&ch1_copy);
        assert_eq!(read_chapters(&buf).len(), 2, "empty next frame");
        buf[chap_pos + 10 + 256..chap_pos + 10 + 256 + 45].copy_from_slice(&ch1_copy);
        for b in &mut buf[chap_pos + 10 + 301..chap_pos + 10 + 301 + 27] {
            *b = 0;
        }
        buf[chap_pos + 6] = 0x01;
        buf[chap_pos + 7] = 0x00;
        assert_eq!(read_chapters(&buf).len(), 2, "ambiguous plain CHAP");
        return;
    }

    // Non-conforming v2.4 CHAP with a plain 32-bit size (0x000000b6) whose
    // high bit is set and whose payload contains uppercase ASCII at the
    // stripped offset (0x36). Also zero the 4 size bytes after "LLLL" at
    // offset 0x36 once to verify that is_syncsafe() rejects the 0x36
    // candidate even when check_tag() would accept an empty frame header.
    if version == 4 {
        buf[chap_pos + 6] = 0x00;
        buf[chap_pos + 7] = 0xb6;
        assert_eq!(read_chapters(&buf).len(), 2, "non-synchsafe CHAP");
        let p = chap_pos + 10 + 0x36 + 4;
        let saved: Vec<u8> = buf[p..p + 4].to_vec();
        for b in &mut buf[p..p + 4] {
            *b = 0;
        }
        assert_eq!(read_chapters(&buf).len(), 2, "high-bit plain CHAP");
        buf[p..p + 4].copy_from_slice(&saved);
        buf[chap_pos + 6] = 0x01;
        buf[chap_pos + 7] = 0x36;
    }

    // Split the TIT2 subframe into a TPE1 subframe with unread trailing bytes
    // after its first NUL terminator, followed by a TIT2 subframe, then test
    // an oversized subframe length.
    let mut found = false;
    for i in chap_pos + 10..=buf.len() - 33 {
        if &buf[i..i + 4] != b"TIT2" {
            continue;
        }
        let enc = buf[i + 10];
        buf[i..i + 4].copy_from_slice(b"TPE1");
        buf[i + 6] = 0;
        buf[i + 7] = 12;
        buf[i + 13] = 0;
        buf[i + 22..i + 28].copy_from_slice(b"TIT2\x00\x00");
        buf[i + 28] = if version == 4 { 0x01 } else { 0x00 };
        buf[i + 29] = if version == 4 { 0x02 } else { 0x82 };
        buf[i + 30] = 0;
        buf[i + 31] = 0;
        buf[i + 32] = enc;
        assert_eq!(
            read_chapters(&buf).len(),
            2,
            "v{version}: trailing text subframe"
        );

        buf[i..i + 4].copy_from_slice(b"TIT2");
        for b in &mut buf[i + 4..i + 8] {
            *b = 0x7f;
        }
        assert_eq!(read_chapters(&buf).len(), 2, "v{version}: invalid subframe");
        found = true;
        break;
    }
    assert!(found, "v{version}: nested TIT2 frame");
}

#[test]
fn id3v2chap_roundtrip_v3() {
    chap_roundtrip(3, false);
}

#[test]
fn id3v2chap_roundtrip_v4() {
    chap_roundtrip(4, false);
}

#[test]
fn id3v2chap_ambiguous_v4() {
    chap_roundtrip(4, true);
}

/// `iTunSMPB` values go through libc `sscanf("%16" SCNx64"%n ...")`:
/// optional sign (`+`/`-`, negatives wrap as unsigned 64-bit) and optional
/// `0x`/`0X` prefixes are accepted, with the 16-character width covering
/// sign, prefix and digits. `itunes_hex.mp3` was produced by the reference
/// build with
/// `-metadata "iTunSMPB= -0x0 +0x840 0X1C0 0x1F40"`; ffprobe 9.1 reports
/// start_pts=675840 (0x840*320), duration_ts=2560000 (0x1F40*320), stored in
/// `itunes_hex.mp3.ffprobe.txt`.
#[test]
fn itunes_smpb_sscanf_sign_and_0x_forms_oracle() {
    check_fixture("itunes_hex.mp3", true);
    let (ctx, pkts) = demux("itunes_hex.mp3");
    assert!(!pkts.is_empty(), "itunes_hex.mp3: no packets");
    let st = &ctx.streams[0];
    assert_eq!(st.codecpar.initial_padding, 0x840);
    assert_eq!(st.codecpar.trailing_padding, 0x1C0);
    assert_eq!(st.start_time, 0x840 * 320);
    assert_eq!(st.duration, 0x1F40 * 320);
}

/// Locate a system tool. Cargo prepends the workspace `target/debug`
/// directory (which may contain this project's own `ffmpeg`/`ffprobe`
/// shims) to PATH, so scan PATH and keep the first candidate whose
/// `-version` output is not the rustmpeg build.
fn system_tool(name: &str) -> Option<std::path::PathBuf> {
    let exe = if cfg!(windows) {
        format!("{name}.exe")
    } else {
        name.to_string()
    };
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        let cand = dir.join(&exe);
        if !cand.is_file() {
            continue;
        }
        let Ok(out) = Command::new(&cand).arg("-version").output() else {
            continue;
        };
        let text = String::from_utf8_lossy(&out.stdout);
        if text.contains(&format!("{name} version")) && !text.contains("rustmpeg") {
            return Some(cand);
        }
    }
    None
}

fn system_ffmpeg_demuxer_mp3_help() -> Option<String> {
    let ffmpeg = system_tool("ffmpeg")?;
    let out = Command::new(ffmpeg)
        .args(["-hide_banner", "-h", "demuxer=mp3"])
        .output()
        .ok()?;
    // ffmpeg -h writes to stdout; accept stderr as well for odd builds.
    let text = String::from_utf8_lossy(&out.stdout).replace("\r\n", "\n");
    if text.trim().is_empty() {
        Some(String::from_utf8_lossy(&out.stderr).replace("\r\n", "\n"))
    } else {
        Some(text)
    }
}

/// The `mp3dec.c` AVOption table/class against the reference
/// `ffmpeg -h demuxer=mp3` output (stored verbatim in
/// `ffmpeg_h_demuxer_mp3.txt`), plus the `av_opt_set` bridge into the
/// demuxer's `usetoc` field and the observable TOC seek it enables.
#[test]
fn usetoc_avoption_table_and_bridge_oracle() {
    // Table shape: one AV_OPT_TYPE_BOOL option at offsetof(MP3DecContext,
    // usetoc) == 28, default 0, range 0..1, AV_OPT_FLAG_DECODING_PARAM.
    let opts = mp3_demuxer_options();
    assert_eq!(opts.len(), 1);
    let o = &opts[0];
    assert_eq!(o.name, "usetoc");
    assert_eq!(o.help, "use table of contents");
    assert_eq!(o.offset, 28);
    assert_eq!(o.type_, rustmpeg_util::opt::AVOptionType::BOOL);
    assert_eq!(o.default_val, rustmpeg_util::opt::OptDefaultValue::Int(0));
    assert_eq!((o.min, o.max), (0.0, 1.0));
    assert_eq!(o.flags, rustmpeg_util::opt::AV_OPT_FLAG_DECODING_PARAM);
    assert!(o.unit.is_none());

    let class = mp3_demuxer_class();
    assert_eq!(class.class_name, "mp3");
    assert_eq!(class.category, rustmpeg_util::opt::class_category::DEMUXER);
    assert_eq!(class.version, rustmpeg_util::LIBAVUTIL_VERSION_INT);
    assert_eq!(class.default_item_name(), "mp3");

    // ffmpeg -h demuxer=mp3 (reference 9.1 build):
    //   mp3 AVOptions:
    //     -usetoc            <boolean>    .D......... use table of contents (default false)
    let expected_help = String::from_utf8(load("ffmpeg_h_demuxer_mp3.txt"))
        .unwrap()
        .replace("\r\n", "\n");
    if let Some(live) = system_ffmpeg_demuxer_mp3_help() {
        assert_eq!(live, expected_help, "live ffmpeg -h demuxer=mp3");
    }
    let option_lines: Vec<&str> = expected_help
        .lines()
        .skip_while(|l| *l != "mp3 AVOptions:")
        .skip(1)
        .take_while(|l| l.starts_with(' '))
        .collect();
    assert_eq!(
        option_lines,
        ["  -usetoc            <boolean>    .D......... use table of contents (default false)"]
    );
    let mut ours = String::new();
    av_opt_show2(&Mp3Demuxer::new().option_object(), &mut ours, 3, 0);
    assert_eq!(
        ours,
        format!("mp3 AVOptions:\n{}\n", option_lines.join("\n"))
    );

    let data = load("seek_cbr.mp3");
    let mut d = Mp3Demuxer::new();
    assert!(!d.usetoc);
    assert_eq!(d.get_option("usetoc").unwrap(), "false");
    d.set_option("usetoc", Some("1")).unwrap();
    assert!(d.usetoc);
    assert_eq!(d.get_option("usetoc").unwrap(), "true");

    let mut io = MemoryIo::from_slice(&data);
    let mut ctx = AVFormatContext::new("seek_cbr.mp3");
    d.read_header(&mut ctx, &mut io).unwrap();
    // Same TOC index as setting the public field directly.
    assert!(d.xing_toc());
    assert_eq!(d.index_entries().len(), 100);
    let tb = ctx.streams[0].time_base;
    let ts = av_rescale_q(50_000 + ctx.start_time, AV_TIME_BASE_Q, tb);
    d.mp3_seek(ts, AVSEEK_FLAG_BACKWARD, false).unwrap();
    let pkt = d.read_packet(&mut ctx, &mut io).unwrap();
    assert_eq!(pkt.pts, 1_006_387);

    // Invalid value: BOOL range 0..1 -> AVERROR(EINVAL) = -22, unchanged.
    assert_eq!(d.set_option("usetoc", Some("2")), Err(-22));
    assert!(d.usetoc);
    assert_eq!(
        d.set_option("unknown", Some("1")),
        Err(AVERROR_OPTION_NOT_FOUND)
    );
    assert!(d.usetoc);
    // The option object also accepts the textual spelling and reads it back.
    d.set_option("usetoc", Some("false")).unwrap();
    assert!(!d.usetoc);
    assert_eq!(d.get_option("usetoc").unwrap(), "false");
}

// ---------------------------------------------------------------------------
// mp3_read_probe
// ---------------------------------------------------------------------------

/// The probe tiers of `mp3_read_probe` on a real file. `probe_input_format_
/// internal` strips the ID3v2 tag before `read_probe`, so the audio starts at
/// the Xing frame and the frame chain gives the extension score + 2. On the
/// raw tagged file the chain starts at offset 0 inside the tag, so the lower
/// max-frames tier applies instead.
#[test]
fn probe_real_file_tiers() {
    let data = load("seek_cbr.mp3");
    let tag = id3v2_tag_len(&data) as usize;
    assert_eq!(rustmpeg_formats_mp3::probe_bytes(&data[tag..]), 52);
    assert_eq!(rustmpeg_formats_mp3::probe_bytes(&data), 25);
}
