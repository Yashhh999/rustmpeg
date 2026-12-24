//! Oracle differential for the `AVIO_SEEKABLE_NORMAL` gate of the TTA demuxer
//! (`tta_read_header`: `ff_id3v1_read` and `ff_ape_parse_tag` only run when
//! the input is seekable).
//!
//! ffprobe 9.1 on the same files through a pipe (`type file | ffprobe -`):
//! * `apetag/tagged.tta`: only stream 0, no `TAG:` lines.
//! * `id3v1/tta_mono_id3v1.tta`: only stream 0, no `TAG:` lines.
//! * `id3v2/tta_id3v2_then_id3v1.tta`: the leading `ID3v2` tag is still read
//!   (it is consumed sequentially by `avformat_open_input`), so ffprobe shows
//!   `title=Id3 Title`, `artist=Id3 Artist`, `album=Id3 Album`,
//!   `genre=Rock`, `track=7`, `date=2024-03-15`; the trailing `ID3v1` tag is
//!   never read.
//! * `id3v2/tta_id3v2_then_ape.tta`: the same `ID3v2` fields; the trailing APE
//!   tag is never read.
//!
//! `TtaDemuxer::set_seekable(false)` models that pipe IO.

use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat as _};
use rustmpeg_formats_tta::TtaDemuxer;
use rustmpeg_util::AVERROR_EOF;

const MONO: &[u8] = include_bytes!("data/tta_mono.tta");
const TAGGED: &[u8] = include_bytes!("apetag/tagged.tta");
const ID3V1: &[u8] = include_bytes!("id3v1/tta_mono_id3v1.tta");
const ID3V2_THEN_ID3V1: &[u8] = include_bytes!("id3v2/tta_id3v2_then_id3v1.tta");
const ID3V2_THEN_APE: &[u8] = include_bytes!("id3v2/tta_id3v2_then_ape.tta");

fn open(data: &[u8], seekable: bool) -> (TtaDemuxer, AVFormatContext, MemoryIo) {
    let mut demux = TtaDemuxer::new();
    assert!(demux.seekable());
    demux.set_seekable(seekable);
    assert_eq!(demux.seekable(), seekable);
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

fn pairs(v: &[(&str, &str)]) -> Vec<(String, String)> {
    v.iter()
        .map(|(k, x)| ((*k).to_string(), (*x).to_string()))
        .collect()
}

fn packets(data: &[u8], seekable: bool) -> Vec<(i64, i64, usize, i64, Vec<u8>)> {
    let (mut demux, mut ctx, mut io) = open(data, seekable);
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

#[test]
fn tta_ape_tag_not_read_when_not_seekable() {
    let (_, ctx, _) = open(TAGGED, false);
    assert!(ctx.metadata.is_none());
    assert_eq!(ctx.streams.len(), 1);
    assert_eq!(packets(TAGGED, false), packets(MONO, true));
    // The same file on a seekable input still yields the tag.
    let (_, seekable, _) = open(TAGGED, true);
    assert_eq!(
        tag_entries(&seekable),
        pairs(&[("title", "Hello"), ("artist", "World")])
    );
}

#[test]
fn tta_id3v1_tag_not_read_when_not_seekable() {
    let (_, ctx, _) = open(ID3V1, false);
    assert!(ctx.metadata.is_none());
    assert_eq!(ctx.streams.len(), 1);
    assert_eq!(packets(ID3V1, false), packets(MONO, true));
}

#[test]
fn tta_leading_id3v2_still_read_when_not_seekable() {
    let expected = pairs(&[
        ("title", "Id3 Title"),
        ("artist", "Id3 Artist"),
        ("album", "Id3 Album"),
        ("genre", "Rock"),
        ("track", "7"),
        ("date", "2024-03-15"),
    ]);
    for data in [ID3V2_THEN_ID3V1, ID3V2_THEN_APE] {
        let (_, ctx, _) = open(data, false);
        assert_eq!(tag_entries(&ctx), expected);
        assert!(ctx.id3v2_meta.is_none());
        assert_eq!(ctx.streams.len(), 1);
    }
}
