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
//!   estimated from the bitrate.
//!
//! The ID3v2 tests at the end port `libavformat/tests/id3v2enc.c` and
//! `libavformat/tests/id3v2chap.c` (chapter size ambiguity and subframe
//! mutations); `libavformat/tests/id3v2.c`'s read-and-print harness is
//! already covered by `oracle_id3v2.rs`.

use rustmpeg_format_core::InputFormat;
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::AVFormatContext;
use rustmpeg_formats_mp3::Mp3Demuxer;
use rustmpeg_formats_mp3::id3v2::{
    ID3V2_DEFAULT_MAGIC, ID3V2_HEADER_SIZE, Id3v2Chapter, Metadata, id3v2_parse_chapters,
    id3v2_read_dict, id3v2_tag_len,
};
use rustmpeg_formats_mp3::id3v2enc::{
    Id3v2ChapterInput, Id3v2EncContext, Id3v2Writer, id3v2_finish, id3v2_start,
};
use rustmpeg_util::{AVERROR_EOF, AVRational};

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
