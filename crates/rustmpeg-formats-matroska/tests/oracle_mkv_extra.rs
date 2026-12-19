//! Oracle differential for Matroska chapters (matroskadec.c chapter
//! parsing + matroskaenc.c `mkv_write_chapters`).
//!
//! Fixture: `tests/chapters/chapters.mkv`, produced by ffmpeg 9.1 from the
//! crate's `av_oracle.mkv` (rawvideo yuv420p 64x48 + pcm_s16le) with
//! `tests/chapters/chapters.txt` as ffmetadata:
//!
//! ```text
//! ffmpeg -i av_oracle.mkv -i chapters.txt -map 0 -map_metadata 1 \
//!        -map_chapters 1 -c copy chapters.mkv
//! ```
//!
//! `tests/chapters/ffprobe.json` is the matching
//! `ffprobe -show_chapters -of json` output; the expected values below are
//! taken from it (id, time_base 1/1000000000, start/end in ns, title).
//!
//! Limits: chapter tags (mkv_write_tag / matroska_convert_tags) are not
//! ported, so only ChapterDisplay/ChapString supplies titles; the muxer's
//! output is not byte-identical to matroskaenc.c (EBML layout, CRC-32,
//! segment UID and MuxingApp differ), it is validated through our demuxer
//! and ffprobe.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avformat::AVChapter;
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_formats_matroska::mux::finish_buffer;
use rustmpeg_formats_matroska::{MatroskaDemuxer, MatroskaMuxer};
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AVRational};

/// Chapter fields comparable across runs: id, time base, start, end, title.
#[derive(Debug, PartialEq, Eq)]
struct ChapterSpec {
    id: i64,
    time_base: (i32, i32),
    start: i64,
    end: i64,
    title: Option<String>,
}

fn spec(c: &AVChapter) -> ChapterSpec {
    ChapterSpec {
        id: c.id,
        time_base: (c.time_base.num, c.time_base.den),
        start: c.start,
        end: c.end,
        title: c
            .metadata
            .iter()
            .find(|(k, _)| k == "title")
            .map(|(_, v)| v.clone()),
    }
}

fn chapter(id: i64, start: i64, end: i64, title: Option<&str>) -> AVChapter {
    AVChapter {
        id,
        time_base: AVRational::new(1, 1000),
        start,
        end,
        metadata: title
            .map(|t| vec![("title".to_string(), t.to_string())])
            .unwrap_or_default(),
    }
}

fn demux_chapters(data: &[u8]) -> AVFormatContext {
    let mut demux = MatroskaDemuxer::new();
    let mut ctx = AVFormatContext::new("chapters.mkv");
    let mut io = MemoryIo::from_slice(data);
    demux.read_header(&mut ctx, &mut io).expect("read_header");
    ctx
}

fn stream_ctx() -> (AVFormatContext, rustmpeg_util::AVPacket) {
    let mut ctx = AVFormatContext::new("out.mkv");
    {
        let st = ctx.new_stream();
        st.codecpar.codec_id = AV_CODEC_ID_RAWVIDEO;
        st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        st.codecpar.format = rustmpeg_util::AV_PIX_FMT_YUV420P;
        st.codecpar.width = 4;
        st.codecpar.height = 4;
        st.time_base = AVRational::new(1, 10);
    }
    let mut pkt = rustmpeg_util::AVPacket::new(&vec![1u8; 24]);
    pkt.stream_index = 0;
    pkt.pts = 0;
    pkt.time_base = AVRational::new(1, 10);
    pkt.flags = rustmpeg_util::pkt_flag::KEY;
    (ctx, pkt)
}

fn mux_bytes(chapters: Vec<AVChapter>) -> Result<Vec<u8>, i32> {
    let mut io = MemoryIo::new_writable();
    let mut mux = MatroskaMuxer::new();
    let (mut ctx, pkt) = stream_ctx();
    ctx.chapters = chapters;
    mux.write_header(&mut ctx, &mut io)?;
    mux.write_packet(&mut ctx, &mut io, &pkt)?;
    mux.write_trailer(&mut ctx, &mut io)?;
    let mut bytes = io.into_bytes();
    finish_buffer(&mut bytes, &mux, 100.0);
    Ok(bytes)
}

/// Find a level-1 element by id, checking that its first child id follows
/// the size vint (so SeekID copies of the same bytes are skipped).
fn level1_pos(bytes: &[u8], id: u32, first_child: u32) -> usize {
    let pat = id.to_be_bytes();
    let idlen = 4 - id.leading_zeros() as usize / 8;
    let child = first_child.to_be_bytes();
    let childlen = 4 - first_child.leading_zeros() as usize / 8;
    for i in 0..bytes.len().saturating_sub(idlen) {
        if bytes[i..i + idlen] == pat[4 - idlen..] {
            for szn in 1..=8usize {
                let c = i + idlen + szn;
                if c + childlen <= bytes.len()
                    && bytes[c..c + childlen] == child[4 - childlen..]
                {
                    return i;
                }
            }
        }
    }
    panic!(
        "element {id:#x} not found (len {}, head {:02x?})",
        bytes.len(),
        &bytes[..bytes.len().min(160)]
    );
}

#[test]
fn demux_oracle_chapters() {
    let data = std::fs::read("tests/chapters/chapters.mkv").expect("fixture");
    let ctx = demux_chapters(&data);
    assert_eq!(ctx.streams.len(), 2, "chapters do not add streams");
    let got: Vec<ChapterSpec> = ctx.chapters.iter().map(spec).collect();
    assert_eq!(
        got,
        vec![
            ChapterSpec {
                id: 1,
                time_base: (1, 1_000_000_000),
                start: 0,
                end: 200_000_000,
                title: Some("Intro".to_string()),
            },
            ChapterSpec {
                id: 2,
                time_base: (1, 1_000_000_000),
                start: 200_000_000,
                end: 400_000_000,
                title: Some("Main Part".to_string()),
            },
            // No ChapterDisplay for this atom: no title metadata.
            ChapterSpec {
                id: 3,
                time_base: (1, 1_000_000_000),
                start: 400_000_000,
                end: 500_000_000,
                title: None,
            },
        ]
    );
}

#[test]
fn demux_oracle_chapters_keeps_packets() {
    let data = std::fs::read("tests/chapters/chapters.mkv").expect("fixture");
    let mut demux = MatroskaDemuxer::new();
    let mut ctx = AVFormatContext::new("chapters.mkv");
    let mut io = MemoryIo::from_slice(&data);
    demux.read_header(&mut ctx, &mut io).expect("read_header");
    let mut packets = 0;
    loop {
        match demux.read_packet(&mut ctx, &mut io) {
            Ok(_) => packets += 1,
            Err(e) => {
                assert_eq!(e, AVERROR_EOF);
                break;
            }
        }
    }
    assert!(packets >= 6, "packets: {packets}");
}

#[test]
fn mux_chapters_roundtrip() {
    let chapters = vec![
        chapter(7, 0, 250, Some("A")),
        chapter(9, 250, 500, Some("B")),
    ];
    let bytes = mux_bytes(chapters).expect("mux");
    // Chapters are written after Tracks and before the first Cluster
    // (mkv_write_header order).
    let chapter_pos = level1_pos(&bytes, 0x1043_A770, 0x45B9);
    let cluster_pos = level1_pos(&bytes, 0x1F43_B675, 0xE7);
    assert!(chapter_pos < cluster_pos, "Chapters before Cluster");

    let ctx = demux_chapters(&bytes);
    let got: Vec<ChapterSpec> = ctx.chapters.iter().map(spec).collect();
    assert_eq!(
        got,
        vec![
            ChapterSpec {
                id: 7,
                time_base: (1, 1_000_000_000),
                start: 0,
                end: 250_000_000,
                title: Some("A".to_string()),
            },
            ChapterSpec {
                id: 9,
                time_base: (1, 1_000_000_000),
                start: 250_000_000,
                end: 500_000_000,
                title: Some("B".to_string()),
            },
        ]
    );
}

#[test]
fn mux_regenerates_chapter_ids() {
    // id 0 and a duplicate id force `mkv_new_chapter_ids_needed()`: the
    // muxer writes i + 1 instead.
    let chapters = vec![
        chapter(0, 100, 200, Some("first")),
        chapter(0, 200, 300, None),
    ];
    let bytes = mux_bytes(chapters).expect("mux");
    let ctx = demux_chapters(&bytes);
    let got: Vec<ChapterSpec> = ctx.chapters.iter().map(spec).collect();
    assert_eq!(
        got,
        vec![
            ChapterSpec {
                id: 1,
                time_base: (1, 1_000_000_000),
                start: 100_000_000,
                end: 200_000_000,
                title: Some("first".to_string()),
            },
            ChapterSpec {
                id: 2,
                time_base: (1, 1_000_000_000),
                start: 200_000_000,
                end: 300_000_000,
                title: None,
            },
        ]
    );
}

#[test]
fn mux_chapters_added_after_header_go_to_trailer() {
    // mkv_write_trailer() calls mkv_write_chapters() again: chapters that
    // only appear after write_header are written at the end, once. DASH
    // mode is used so the Cluster gets a known size and the linear demuxer
    // can reach the trailer Chapters (upstream finds them through SeekHead).
    let mut io = MemoryIo::new_writable();
    let mut mux = MatroskaMuxer::new();
    mux.set_dash(true);
    let (mut ctx, pkt) = stream_ctx();
    mux.write_header(&mut ctx, &mut io).expect("header");
    mux.write_packet(&mut ctx, &mut io, &pkt).expect("packet");
    ctx.chapters = vec![chapter(4, 0, 100, Some("late"))];
    mux.write_trailer(&mut ctx, &mut io).expect("trailer");
    let mut bytes = io.into_bytes();
    finish_buffer(&mut bytes, &mux, 100.0);
    let cluster_pos = level1_pos(&bytes, 0x1F43_B675, 0xE7);
    let chapter_pos = level1_pos(&bytes, 0x1043_A770, 0x45B9);
    assert!(chapter_pos > cluster_pos, "Chapters after the Cluster");
    let ctx = demux_chapters(&bytes);
    let got: Vec<ChapterSpec> = ctx.chapters.iter().map(spec).collect();
    assert_eq!(
        got,
        vec![ChapterSpec {
            id: 4,
            time_base: (1, 1_000_000_000),
            start: 0,
            end: 100_000_000,
            title: Some("late".to_string()),
        }]
    );
}

#[test]
fn mux_rejects_invalid_chapter_range() {
    let err = mux_bytes(vec![chapter(1, 500, 400, Some("bad"))]).expect_err("end before start");
    assert_eq!(err, AVERROR_INVALIDDATA);
}
