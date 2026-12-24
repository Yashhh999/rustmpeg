//! Oracle differential for TTA seeking (`tta_read_seek`).
//!
//! `tests/seek/tta_seek.tta` was produced by system ffmpeg 9.1
//! (`-f lavfi -i sine=frequency=330:sample_rate=44100:duration=3.5 -ac 2
//! -c:a tta -bitexact`) and `tests/seek/packets.csv` is the matching
//! ffprobe 9.1 packet listing
//! (`-show_entries packet=pts,duration,size,pos -of csv=p=0`).
//!
//! The demuxer must reproduce that metadata both sequentially and after
//! `read_seek(ts)` to every frame timestamp; payloads are cross-checked
//! against the file bytes at ffprobe's `pos`. The local `InputFormat`
//! trait has no seek flags, so the search follows
//! `ff_index_search_timestamp` with `flags == 0` (no
//! `AVSEEK_FLAG_BACKWARD`): the first index entry with
//! `timestamp >= ts` wins, and `by_bytes` is ignored just like
//! `tta_read_seek` ignores the `AVSEEK_FLAG_BYTE` bit.

use rustmpeg_format_core::avio::{MemoryIo, AVSEEK_FLAG_BACKWARD, AVSEEK_FLAG_BYTE};
use rustmpeg_format_core::context::{AVFormatContext, InputFormat as _};
use rustmpeg_formats_tta::TtaDemuxer;
use rustmpeg_util::{AVPacket, AVERROR_EOF};

const TTA: &[u8] = include_bytes!("seek/tta_seek.tta");
const PACKETS: &str = include_str!("seek/packets.csv");

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Ref {
    pts: i64,
    duration: i64,
    size: usize,
    pos: usize,
}

/// Parse ffprobe's `pts,duration,size,pos` CSV.
fn reference() -> Vec<Ref> {
    PACKETS
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let f: Vec<i64> = l.split(',').map(|x| x.trim().parse().unwrap()).collect();
            assert_eq!(f.len(), 4, "bad ffprobe line: {l}");
            Ref {
                pts: f[0],
                duration: f[1],
                size: f[2] as usize,
                pos: f[3] as usize,
            }
        })
        .collect()
}

fn open() -> (TtaDemuxer, AVFormatContext, MemoryIo) {
    let mut demux = TtaDemuxer::new();
    let mut ctx = AVFormatContext::new("seek.tta");
    let mut io = MemoryIo::from_slice(TTA);
    demux.read_header(&mut ctx, &mut io).unwrap();
    (demux, ctx, io)
}

fn check_packet(pkt: &AVPacket, r: &Ref, what: &str) {
    assert_eq!(pkt.pts, r.pts, "{what}: pts");
    // tta_read_packet sets dts from the index entry; the demuxer sets pts to
    // the same value (compute_pkt_fields fills pts = dts, no reordering).
    assert_eq!(pkt.dts, r.pts, "{what}: dts");
    assert_eq!(pkt.duration, r.duration, "{what}: duration");
    assert_eq!(pkt.size(), r.size, "{what}: size");
    assert_eq!(pkt.pos, r.pos as i64, "{what}: pos");
    assert_eq!(
        pkt.data(),
        &TTA[r.pos..r.pos + r.size],
        "{what}: payload bytes at pos"
    );
}

#[test]
fn tta_sequential_packets_match_ffprobe() {
    let refs = reference();
    let (mut demux, mut ctx, mut io) = open();
    for r in &refs {
        let pkt = demux.read_packet(&mut ctx, &mut io).unwrap();
        check_packet(&pkt, r, "sequential");
    }
    assert_eq!(demux.read_packet(&mut ctx, &mut io).unwrap_err(), AVERROR_EOF);
}

#[test]
fn tta_seek_to_every_frame_matches_ffprobe() {
    let refs = reference();
    for r in &refs {
        let (mut demux, mut ctx, mut io) = open();
        demux.read_seek(&mut ctx, &mut io, r.pts, false).unwrap();
        let pkt = demux.read_packet(&mut ctx, &mut io).unwrap();
        check_packet(&pkt, r, &format!("seek to {}", r.pts));
    }
}

#[test]
fn tta_seek_then_read_to_end() {
    let refs = reference();
    let (mut demux, mut ctx, mut io) = open();
    demux.read_seek(&mut ctx, &mut io, refs[2].pts, false).unwrap();
    for r in &refs[2..] {
        let pkt = demux.read_packet(&mut ctx, &mut io).unwrap();
        check_packet(&pkt, r, "after seek");
    }
    assert_eq!(demux.read_packet(&mut ctx, &mut io).unwrap_err(), AVERROR_EOF);
}

#[test]
fn tta_seek_between_frames_selects_next_entry() {
    let refs = reference();
    // flags == 0: ff_index_search_timestamp returns the first entry with
    // timestamp >= wanted, so a timestamp inside frame 1 selects frame 2.
    let (mut demux, mut ctx, mut io) = open();
    demux
        .read_seek(&mut ctx, &mut io, refs[1].pts + 1, false)
        .unwrap();
    let pkt = demux.read_packet(&mut ctx, &mut io).unwrap();
    check_packet(&pkt, &refs[2], "between frames");
}

#[test]
fn tta_seek_negative_clamps_to_first_entry() {
    let refs = reference();
    let (mut demux, mut ctx, mut io) = open();
    demux.read_seek(&mut ctx, &mut io, -1, false).unwrap();
    let pkt = demux.read_packet(&mut ctx, &mut io).unwrap();
    check_packet(&pkt, &refs[0], "negative ts");
}

#[test]
fn tta_seek_past_end_fails() {
    let refs = reference();
    let (mut demux, mut ctx, mut io) = open();
    let last = refs.last().unwrap();
    assert_eq!(
        demux.read_seek(&mut ctx, &mut io, last.pts + 1, false),
        Err(-1)
    );
}

#[test]
fn tta_seek_by_bytes_is_ignored() {
    let refs = reference();
    // tta_read_seek hands AVSEEK_FLAG_BYTE to av_index_search_timestamp,
    // which only looks at BACKWARD/ANY: the timestamp is still the target.
    let (mut demux, mut ctx, mut io) = open();
    demux
        .read_seek(&mut ctx, &mut io, refs[1].pts, true)
        .unwrap();
    let pkt = demux.read_packet(&mut ctx, &mut io).unwrap();
    check_packet(&pkt, &refs[1], "by_bytes");
}

#[test]
fn tta_read_seek_flags_backward_selects_previous_entry() {
    let refs = reference();
    // One tick into frame 2 (between frame 2 and frame 3): forward selects
    // frame 3, backward selects frame 2.
    let (mut demux, mut ctx, mut io) = open();
    demux.read_seek_flags(&mut io, refs[2].pts + 1, 0).unwrap();
    let pkt = demux.read_packet(&mut ctx, &mut io).unwrap();
    check_packet(&pkt, &refs[3], "forward between frames");

    let (mut demux, mut ctx, mut io) = open();
    demux
        .read_seek_flags(&mut io, refs[2].pts + 1, AVSEEK_FLAG_BACKWARD)
        .unwrap();
    let pkt = demux.read_packet(&mut ctx, &mut io).unwrap();
    check_packet(&pkt, &refs[2], "backward between frames");

    // BYTE is ignored by the search, BACKWARD is honoured.
    let (mut demux, mut ctx, mut io) = open();
    demux
        .read_seek_flags(
            &mut io,
            refs[2].pts + 1,
            AVSEEK_FLAG_BACKWARD | AVSEEK_FLAG_BYTE,
        )
        .unwrap();
    let pkt = demux.read_packet(&mut ctx, &mut io).unwrap();
    check_packet(&pkt, &refs[2], "backward+byte between frames");

    // Before the first frame: backward has no entry -> -1.
    let (mut demux, mut ctx, mut io) = open();
    assert_eq!(
        demux.read_seek_flags(&mut io, -1, AVSEEK_FLAG_BACKWARD),
        Err(-1)
    );
}
