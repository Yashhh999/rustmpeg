//! Oracle differential for the ID3v2 path of the TTA demuxer
//! (`FF_INFMT_FLAG_ID3V2_AUTO` plus the post-`read_header` rules of
//! `avformat_open_input`).
//!
//! Fixtures under `tests/id3v2/` are produced by `tests/id3v2/generate.rs`
//! (handcrafted ID3v2 tags prepended to the existing TTA fixtures), except
//! `remux_tta_mono_id3v2.tta`, which is system ffmpeg 9.1's
//! `ffmpeg -i tta_mono_id3v2.tta -c copy -fflags +bitexact`.
//!
//! ffprobe 9.1 reference metadata (`-show_entries format_tags`):
//! * `tta_mono_id3v2.tta`: `title=Id3 Title`, `artist=Id3 Artist`,
//!   `album=Id3 Album`, `genre=Rock`, `track=7`, `date=2024-03-15`.
//! * `tta_mono_id3v2_rich.tta`: `title=Rich Title`, `artist=Rich Artist`,
//!   `id3v2_priv.owner1=hello\x00world`; stream 1 is an attached PNG
//!   (`title=cover desc`, `comment=Cover (front)`); chapter 0 covers
//!   0..500 ms with `title=Chapter One`.
//! * `tta_id3v2_then_id3v1.tta`: the ID3v1 fields (the ID3v2 tags are
//!   discarded because the demuxer produced metadata).
//! * `tta_id3v2_then_ape.tta`: `title=Hello`, `artist=World` (same rule).
//! * `tta_mono_id3v2_v24_footer.tta`: `title=Utf16 Title`, `KEY=val`.
//! * `tta_mono_id3v2_x2.tta`: two consecutive tags, merged.
//!
//! The attached picture is exposed as `AVStream::attached_pic`; upstream
//! additionally queues it as the first packet (`avformat_queue_attached_pictures`),
//! which the TTA port does not model (same as the APE attached-picture path),
//! so only the audio packets are compared.

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_PNG, AV_CODEC_ID_TTA, AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_VIDEO};
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{disposition, AVFormatContext, InputFormat as _, OutputFormat as _};
use rustmpeg_formats_tta::{probe_bytes, TtaDemuxer, TtaMuxer};
use rustmpeg_util::{AVERROR_EOF, AVRational};

const PLAIN: &[u8] = include_bytes!("data/tta_mono.tta");
const ID3V2: &[u8] = include_bytes!("id3v2/tta_mono_id3v2.tta");
const RICH: &[u8] = include_bytes!("id3v2/tta_mono_id3v2_rich.tta");
const ID3V2_ID3V1: &[u8] = include_bytes!("id3v2/tta_id3v2_then_id3v1.tta");
const ID3V2_APE: &[u8] = include_bytes!("id3v2/tta_id3v2_then_ape.tta");
const V24_FOOTER: &[u8] = include_bytes!("id3v2/tta_mono_id3v2_v24_footer.tta");
const TWO_TAGS: &[u8] = include_bytes!("id3v2/tta_mono_id3v2_x2.tta");
const REMUX: &[u8] = include_bytes!("id3v2/remux_tta_mono_id3v2.tta");
const REMUX_ID3V1: &[u8] = include_bytes!("id3v1/remux_tta_mono_id3v1.tta");
const APE_TAGGED: &[u8] = include_bytes!("apetag/tagged.tta");

/// Payload of the APIC frame in `tta_mono_id3v2_rich.tta`.
const PNG: &[u8] = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x06\x00\x00\x00fakepngdata";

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

/// `(pts, duration, size, pos, data)` of every audio packet.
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
fn tta_probe_strips_id3v2() {
    assert_eq!(probe_bytes(PLAIN), 80);
    assert_eq!(probe_bytes(ID3V2), 80);
    // A tag with nothing usable behind it is not a TTA file.
    assert_eq!(probe_bytes(&ID3V2[..128]), 0);
    assert_eq!(probe_bytes(&[0u8; 32]), 0);
}

#[test]
fn tta_id3v2_metadata_matches_ffprobe() {
    let (_, ctx, _) = open(ID3V2);
    assert_eq!(
        tag_entries(&ctx),
        pairs(&[
            ("title", "Id3 Title"),
            ("artist", "Id3 Artist"),
            ("album", "Id3 Album"),
            ("genre", "Rock"),
            ("track", "7"),
            ("date", "2024-03-15"),
        ])
    );
    // The tag metadata is consumed by the avformat_open_input merge.
    assert!(ctx.id3v2_meta.is_none());
    assert_eq!(ctx.streams.len(), 1);
    assert_eq!(ctx.streams[0].codecpar.codec_id, AV_CODEC_ID_TTA);
    assert_eq!(ctx.streams[0].codecpar.codec_type, AVMEDIA_TYPE_AUDIO);
    // ffprobe: duration=0.400000, bit_rate=154400 (whole file incl. tag).
    assert_eq!(ctx.duration, 400_000);
    assert_eq!(ctx.bit_rate, 154_400);
}

#[test]
fn tta_id3v2_does_not_disturb_packets() {
    let plain = packets(PLAIN);
    let tagged = packets(ID3V2);
    assert!(!plain.is_empty());
    assert_eq!(plain.len(), tagged.len());
    for (a, b) in plain.iter().zip(&tagged) {
        assert_eq!(a.0, b.0, "pts");
        assert_eq!(a.1, b.1, "duration");
        assert_eq!(a.2, b.2, "size");
        // The packet cursor starts after the 128-byte tag.
        assert_eq!(b.3, a.3 + 128, "pos");
        assert_eq!(a.4, b.4, "payload");
    }
}

#[test]
fn tta_id3v2_extra_matches_ffprobe() {
    let (_, ctx, _) = open(RICH);
    assert_eq!(
        tag_entries(&ctx),
        pairs(&[
            ("title", "Rich Title"),
            ("artist", "Rich Artist"),
            ("id3v2_priv.owner1", "hello\\x00world"),
        ])
    );
    // APIC -> an attached-picture stream after the audio stream.
    assert_eq!(ctx.streams.len(), 2);
    let st = &ctx.streams[1];
    assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_PNG);
    assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_VIDEO);
    assert_eq!(st.disposition & disposition::ATTACHED_PIC, disposition::ATTACHED_PIC);
    assert_eq!(
        st.metadata,
        pairs(&[("title", "cover desc"), ("comment", "Cover (front)")])
    );
    let pic = st.attached_pic.as_ref().expect("attached picture");
    assert_eq!(pic.data(), PNG);
    assert_eq!(pic.stream_index, 1);
    assert_ne!(pic.flags & rustmpeg_util::pkt_flag::KEY, 0);
    // CHAP -> a 1/1000 chapter.
    assert_eq!(ctx.chapters.len(), 1);
    let ch = &ctx.chapters[0];
    assert_eq!(ch.id, 0);
    assert_eq!(ch.time_base, AVRational::new(1, 1000));
    assert_eq!((ch.start, ch.end), (0, 500));
    assert_eq!(ch.metadata, pairs(&[("title", "Chapter One")]));
}

#[test]
fn tta_id3v2_discarded_when_id3v1_present() {
    let (_, ctx, _) = open(ID3V2_ID3V1);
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
    assert!(ctx.id3v2_meta.is_none());
    assert_eq!(ctx.streams.len(), 1);
}

#[test]
fn tta_id3v2_discarded_when_ape_present() {
    let (_, ctx, _) = open(ID3V2_APE);
    assert_eq!(
        tag_entries(&ctx),
        pairs(&[("title", "Hello"), ("artist", "World")])
    );
    assert!(ctx.id3v2_meta.is_none());
    assert_eq!(ctx.streams.len(), 1);
}

#[test]
fn tta_id3v2_v24_footer_is_skipped() {
    let (_, ctx, _) = open(V24_FOOTER);
    assert_eq!(
        tag_entries(&ctx),
        pairs(&[("title", "Utf16 Title"), ("KEY", "val")])
    );
    // The footer is 10 bytes after the frames: first packet at 73 + 30.
    let tagged = packets(V24_FOOTER);
    assert_eq!(tagged[0].3, 103);
    assert_eq!(tagged[0].4, packets(PLAIN)[0].4);
}

#[test]
fn tta_id3v2_reads_consecutive_tags() {
    let (_, ctx, _) = open(TWO_TAGS);
    assert_eq!(
        tag_entries(&ctx),
        pairs(&[
            ("title", "Id3 Title"),
            ("artist", "Id3 Artist"),
            ("album", "Id3 Album"),
            ("KEY", "val"),
            ("genre", "Rock"),
            ("track", "7"),
            ("date", "2024-03-15"),
        ])
    );
}

#[test]
fn tta_id3v2_remux_is_byte_identical() {
    assert_eq!(remux(ID3V2), REMUX);
}

#[test]
fn tta_id3v2_then_id3v1_remux_matches_ffmpeg() {
    // The ID3v2 tags are discarded, so the remux equals ffmpeg's remux of the
    // plain ID3v1 file.
    assert_eq!(remux(ID3V2_ID3V1), REMUX_ID3V1);
}

#[test]
fn tta_id3v2_then_ape_remux_matches_ffmpeg() {
    // The APE tag wins; ffmpeg's remux of the plain APE file is `tagged.tta`.
    assert_eq!(remux(ID3V2_APE), APE_TAGGED);
}
