//! Oracle differential for the ID3v1 path of the TTA demuxer
//! (`ff_id3v1_read` at the start of `tta_read_header`).
//!
//! Fixtures are `tests/data/tta_mono.tta` with a handcrafted 128-byte ID3v1
//! trailer appended (upstream reads the tag from the last 128 bytes of the
//! file):
//! * `id3v1/tta_mono_id3v1.tta`: every field set, `track` byte pair
//!   (`125 == 0`, `126 == 7`) and genre 17 (Rock).
//! * `id3v1/tta_mono_id3v1_spaces.tta`: trailing spaces in `title`/`artist`,
//!   a full 30-byte comment, no track and genre 255 (out of range, dropped).
//!
//! ffprobe 9.1 reports:
//! * `tta_mono_id3v1.tta`: `TAG:title=ID3 Title`, `TAG:artist=ID3 Artist`,
//!   `TAG:album=ID3 Album`, `TAG:date=1999`, `TAG:comment=ID3 Comment`,
//!   `TAG:track=7`, `TAG:genre=Rock`.
//! * `tta_mono_id3v1_spaces.tta`: `TAG:title=Spaced Title`,
//!   `TAG:artist=A  B`, `TAG:comment=cccc...` (30 c's; no genre).
//!
//! `id3v1/remux_tta_mono_id3v1.tta` is the system ffmpeg 9.1 output of
//! `ffmpeg -i tta_mono_id3v1.tta -c copy -fflags +bitexact`: the TTA muxer has
//! no ID3v1 writer, so the metadata is re-emitted as an APEv2 tag.  The Rust
//! demux -> mux roundtrip must reproduce those bytes exactly.

use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat as _, OutputFormat as _};
use rustmpeg_formats_tta::{TtaDemuxer, TtaMuxer};
use rustmpeg_util::AVERROR_EOF;

const MONO: &[u8] = include_bytes!("data/tta_mono.tta");
const ID3V1: &[u8] = include_bytes!("id3v1/tta_mono_id3v1.tta");
const SPACES: &[u8] = include_bytes!("id3v1/tta_mono_id3v1_spaces.tta");
const REMUX: &[u8] = include_bytes!("id3v1/remux_tta_mono_id3v1.tta");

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

fn pairs(v: &[(&str, &str)]) -> Vec<(String, String)> {
    v.iter()
        .map(|(k, x)| ((*k).to_string(), (*x).to_string()))
        .collect()
}

/// Demux `input` and mux it back (streams + metadata carried over).
fn remux(input: &[u8]) -> Vec<u8> {
    let (mut demux, mut dctx, mut io) = open(input);
    let mut mux = TtaMuxer::new();
    let mut mctx = AVFormatContext::new("out.tta");
    mctx.streams = dctx.streams.clone();
    mctx.metadata = dctx.metadata.clone();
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
fn tta_id3v1_all_fields_match_ffprobe() {
    let (_, ctx, _) = open(ID3V1);
    assert_eq!(
        tag_entries(&ctx),
        pairs(&[
            ("title", "ID3 Title"),
            ("artist", "ID3 Artist"),
            ("album", "ID3 Album"),
            ("date", "1999"),
            ("comment", "ID3 Comment"),
            ("track", "7"),
            ("genre", "Rock"),
        ])
    );
    // The trailing tag does not change the audio stream properties.
    assert_eq!(ctx.streams.len(), 1);
    assert_eq!(ctx.streams[0].duration, 17_640);
    // ffprobe: duration=0.400000, bit_rate=154400 (file size includes the tag).
    assert_eq!(ctx.duration, 400_000);
    assert_eq!(ctx.bit_rate, 154_400);
}

#[test]
fn tta_id3v1_space_trimming_matches_ffprobe() {
    let (_, ctx, _) = open(SPACES);
    assert_eq!(
        tag_entries(&ctx),
        pairs(&[
            ("title", "Spaced Title"),
            ("artist", "A  B"),
            ("comment", "cccccccccccccccccccccccccccccc"),
        ])
    );
}

#[test]
fn tta_id3v1_does_not_disturb_packets() {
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
    assert_eq!(packets(ID3V1), plain);
}

#[test]
fn tta_untagged_still_has_no_metadata() {
    let (_, ctx, _) = open(MONO);
    assert!(ctx.metadata.is_none());
}

#[test]
fn tta_id3v1_remux_matches_ffmpeg_bytes() {
    assert_eq!(remux(ID3V1), REMUX);
}
