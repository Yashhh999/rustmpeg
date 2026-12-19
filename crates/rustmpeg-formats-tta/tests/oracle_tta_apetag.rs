//! Oracle differential for the `APEv2` tag path of the TTA demuxer/muxer
//! (`libavformat/apetag.c` as used by `tta.c` / `ttaenc.c`).
//!
//! Fixtures were produced by system ffmpeg 9.1:
//! * `apetag/tagged.tta`: `ffmpeg -i tta_mono.tta -c copy
//!   -metadata title=Hello -metadata artist=World -fflags +bitexact`
//! * `apetag/creation.tta`: the same remux with
//!   `-metadata creation_time=2020-01-01T00:00:00Z` (the tag writer
//!   canonicalises it to `2020-01-01T00:00:00.000000Z`).
//!
//! ffprobe 9.1 reports `TAG:title=Hello`, `TAG:artist=World` (and
//! `TAG:creation_time=2020-01-01T00:00:00.000000Z`).  The demuxer must expose
//! the same dictionary and the muxer must reproduce the ffmpeg bytes exactly.

use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_PNG, AV_CODEC_ID_TTA, AVMEDIA_TYPE_ATTACHMENT, AVMEDIA_TYPE_VIDEO,
};
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{disposition, AVFormatContext, InputFormat as _, OutputFormat as _};
use rustmpeg_formats_tta::{TtaDemuxer, TtaMuxer};
use rustmpeg_util::AVERROR_EOF;
use rustmpeg_util::opt::{AVDictionary, av_dict_set};

const MONO: &[u8] = include_bytes!("data/tta_mono.tta");
const TAGGED: &[u8] = include_bytes!("apetag/tagged.tta");
const CREATION: &[u8] = include_bytes!("apetag/creation.tta");
// tta_mono.tta + an APEv2 tag with a text item, a `cover.png` binary item and
// a `notes.txt` binary item (crafted; ffmpeg's TTA muxer writes text only).
const BINARY: &[u8] = include_bytes!("apetag/binary.tta");
// The same APE tag followed by an ID3v1 tag / preceded by one: only the tag
// at EOF is visible to the demuxer, exactly like upstream.
const APE_THEN_ID3V1: &[u8] = include_bytes!("apetag/ape_then_id3v1.tta");
const ID3V1_THEN_APE: &[u8] = include_bytes!("apetag/id3v1_then_ape.tta");

/// Payload of the `Cover` binary item embedded in `binary.tta`.
const PNG: &[u8] = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x06\x00\x00\x00fakepngdata";
/// Payload of the `Data` binary item embedded in `binary.tta`.
const NOTES: &[u8] = b"hello attachment";

fn open(data: &[u8]) -> (TtaDemuxer, AVFormatContext, MemoryIo) {
    let mut demux = TtaDemuxer::new();
    let mut ctx = AVFormatContext::new("in.tta");
    let mut io = MemoryIo::from_slice(data);
    demux.read_header(&mut ctx, &mut io).unwrap();
    (demux, ctx, io)
}

fn tag_entries(ctx: &AVFormatContext) -> Vec<(String, String)> {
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

fn dict(pairs: &[(&str, &str)]) -> Option<AVDictionary> {
    let mut d = None;
    for (k, v) in pairs {
        av_dict_set(&mut d, Some(k), Some(v), 0);
    }
    d
}

/// Demux `input`, optionally replace the metadata, and mux it back.
fn remux(input: &[u8], metadata: Option<AVDictionary>) -> Vec<u8> {
    let (mut demux, mut dctx, mut io) = open(input);
    let metadata = metadata.or_else(|| dctx.metadata.clone());
    let mut mux = TtaMuxer::new();
    let mut mctx = AVFormatContext::new("out.tta");
    mctx.streams = dctx.streams.clone();
    mctx.metadata = metadata;
    let mut out = MemoryIo::new_writable();
    mux.write_header(&mut mctx, &mut out).unwrap();
    loop {
        match demux.read_packet(&mut dctx, &mut io) {
            Ok(p) => mux.write_packet(&mut mctx, &mut out, &p).unwrap(),
            Err(e) if e == AVERROR_EOF => break,
            Err(e) => panic!("demux error {e}"),
        }
    }
    mux.write_trailer(&mut mctx, &mut out).unwrap();
    out.into_bytes()
}

#[test]
fn tta_ape_text_tags_match_ffprobe() {
    let (_, ctx, _) = open(TAGGED);
    assert_eq!(
        tag_entries(&ctx),
        vec![
            ("title".to_string(), "Hello".to_string()),
            ("artist".to_string(), "World".to_string())
        ]
    );
    // ffprobe: duration=0.400000, bit_rate=153900, stream duration_ts=17640.
    // The format bit rate includes the trailing tag bytes, as in upstream.
    assert_eq!(ctx.duration, 400_000);
    assert_eq!(ctx.bit_rate, 153_900);
    assert_eq!(ctx.streams[0].duration, 17_640);
}

#[test]
fn tta_ape_creation_time_matches_ffprobe() {
    let (_, ctx, _) = open(CREATION);
    assert_eq!(
        tag_entries(&ctx),
        vec![(
            "creation_time".to_string(),
            "2020-01-01T00:00:00.000000Z".to_string()
        )]
    );
}

#[test]
fn tta_ape_tag_does_not_disturb_packets() {
    fn packets(data: &[u8]) -> Vec<(i64, i64, usize, i64, Vec<u8>)> {
        let (mut demux, mut ctx, mut io) = open(data);
        let mut out = Vec::new();
        loop {
            match demux.read_packet(&mut ctx, &mut io) {
                Ok(p) => out.push((p.pts, p.duration, p.size(), p.pos, p.data().to_vec())),
                Err(e) if e == AVERROR_EOF => break,
                Err(e) => panic!("demux error {e}"),
            }
        }
        out
    }
    let plain = packets(MONO);
    assert!(!plain.is_empty());
    assert_eq!(packets(TAGGED), plain);
}

#[test]
fn tta_untagged_has_no_metadata() {
    let (_, ctx, _) = open(MONO);
    assert!(ctx.metadata.is_none());
}

#[test]
fn tta_ape_remux_is_byte_identical() {
    assert_eq!(remux(TAGGED, None), TAGGED);
}

#[test]
fn tta_ape_creation_remux_is_byte_identical() {
    assert_eq!(remux(CREATION, None), CREATION);
}

#[test]
fn tta_ape_mux_metadata_matches_ffmpeg() {
    let meta = dict(&[("title", "Hello"), ("artist", "World")]);
    assert_eq!(remux(MONO, meta), TAGGED);
}

#[test]
fn tta_ape_mux_raw_creation_time_matches_ffmpeg() {
    // ffmpeg canonicalises creation_time while writing the tag.
    let meta = dict(&[("creation_time", "2020-01-01T00:00:00Z")]);
    assert_eq!(remux(MONO, meta), CREATION);
}

#[test]
fn tta_ape_binary_items_become_streams() {
    let (_, ctx, _) = open(BINARY);
    assert_eq!(
        tag_entries(&ctx),
        vec![("title".to_string(), "WithPic".to_string())]
    );
    assert_eq!(ctx.streams.len(), 3);
    // ffprobe: duration=0.400000, bit_rate=155600 (file size includes the tag).
    assert_eq!(ctx.duration, 400_000);
    assert_eq!(ctx.bit_rate, 155_600);

    // 0: the TTA audio stream.
    assert_eq!(ctx.streams[0].codecpar.codec_id, AV_CODEC_ID_TTA);

    // 1: `Cover` / cover.png -> attached picture stream.
    let pic = &ctx.streams[1];
    assert_eq!(pic.index, 1);
    assert_eq!(pic.codecpar.codec_id, AV_CODEC_ID_PNG);
    assert_eq!(pic.codecpar.codec_type, AVMEDIA_TYPE_VIDEO);
    assert_eq!(
        pic.disposition & disposition::ATTACHED_PIC,
        disposition::ATTACHED_PIC
    );
    assert_eq!(
        pic.metadata,
        vec![("Cover".to_string(), "cover.png".to_string())]
    );
    let attached = pic.attached_pic.as_ref().expect("attached picture");
    assert_eq!(attached.data(), PNG);
    assert_eq!(attached.stream_index, 1);
    assert_ne!(attached.flags & rustmpeg_util::pkt_flag::KEY, 0);

    // 2: `Data` / notes.txt -> attachment stream with extradata payload.
    let att = &ctx.streams[2];
    assert_eq!(att.codecpar.codec_type, AVMEDIA_TYPE_ATTACHMENT);
    assert_eq!(att.codecpar.extradata, NOTES);
    assert_eq!(
        att.metadata,
        vec![("Data".to_string(), "notes.txt".to_string())]
    );
    assert!(att.attached_pic.is_none());
}

#[test]
fn tta_ape_binary_does_not_disturb_packets() {
    fn packets(data: &[u8]) -> Vec<(i64, i64, usize, i64, Vec<u8>)> {
        let (mut demux, mut ctx, mut io) = open(data);
        let mut out = Vec::new();
        loop {
            match demux.read_packet(&mut ctx, &mut io) {
                Ok(p) => out.push((p.pts, p.duration, p.size(), p.pos, p.data().to_vec())),
                Err(e) if e == AVERROR_EOF => break,
                Err(e) => panic!("demux error {e}"),
            }
        }
        out
    }
    let plain = packets(MONO);
    assert!(!plain.is_empty());
    assert_eq!(packets(BINARY), plain);
}

#[test]
fn tta_id3v1_after_ape_hides_the_ape_tag() {
    // ff_id3v1_read looks at the last 128 bytes (the ID3v1 tag), and the APE
    // footer is no longer at EOF, so ff_ape_parse_tag rejects the file:
    // no APE metadata and no attachment streams.
    let (_, ctx, _) = open(APE_THEN_ID3V1);
    assert_eq!(
        tag_entries(&ctx),
        vec![
            ("title".to_string(), "ID3 Title".to_string()),
            ("artist".to_string(), "ID3 Artist".to_string()),
            ("album".to_string(), "ID3 Album".to_string()),
            ("date".to_string(), "1999".to_string()),
            ("comment".to_string(), "ID3 Comment".to_string()),
            ("track".to_string(), "7".to_string()),
            ("genre".to_string(), "Rock".to_string()),
        ]
    );
    assert_eq!(ctx.streams.len(), 1);
}

#[test]
fn tta_ape_after_id3v1_hides_the_id3v1_tag() {
    // The ID3v1 tag is not at EOF, so get_string never sees "TAG"; the APE
    // tag at EOF wins and creates the attachment streams.
    let (_, ctx, _) = open(ID3V1_THEN_APE);
    assert_eq!(
        tag_entries(&ctx),
        vec![("title".to_string(), "WithPic".to_string())]
    );
    assert_eq!(ctx.streams.len(), 3);
    assert_eq!(
        ctx.streams[1].metadata,
        vec![("Cover".to_string(), "cover.png".to_string())]
    );
}
