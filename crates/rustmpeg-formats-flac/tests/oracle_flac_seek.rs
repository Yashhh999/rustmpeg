//! Oracle differential for `flac_read_timestamp()` (`libavformat/flacdec.c`)
//! and its FLAC parser (`libavcodec/flac_parser.c`).
//!
//! `tests/seeking/stereo_44100.flac` is a real 3-second stereo 44.1 kHz FLAC
//! produced by system ffmpeg 9.1. The `*.ffprobe.txt` files are verbatim
//! `ffprobe 9.1` packet lists (`pos,size,pts,duration`):
//!
//! * `full.ffprobe.txt`: the whole file without seeking;
//! * `seek_0.25/0.75/2.5.ffprobe.txt`: the first 5 packets after
//!   `ffprobe -read_intervals "<sec>%+#5"`;
//! * `seektable_fastseek_0.5.ffprobe.txt`: the fast-seek oracle for
//!   `metadata/seektable.flac` (`-fflags +fastseek`), where `flac_seek`
//!   succeeds instead of `flac_read_timestamp`.
//!
//! `ffprobe -read_intervals` calls
//! `avformat_seek_file(fmt_ctx, -1, -INT64_MAX, target, INT64_MAX, 0)`; for a
//! FLAC without SEEKTABLE (or without `AVFMT_FLAG_FAST_SEEK`) `flac_seek()`
//! fails and `ff_seek_frame_binary()` drives `flac_read_timestamp()`. The
//! tests compare both the direct `read_timestamp()` result for every frame
//! position and the packet list after the full seek path with the ffprobe
//! oracle.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{InputFormat, AVFormatContext};
use rustmpeg_formats_flac::{FlacDemuxer, RAW_PACKET_SIZE};
use rustmpeg_util::{AVERROR_EOF, AV_NOPTS_VALUE};

const FLAC: &[u8] = include_bytes!("seeking/stereo_44100.flac");
const FULL_FFPROBE: &str = include_str!("seeking/full.ffprobe.txt");
const SEEK_025_FFPROBE: &str = include_str!("seeking/seek_0.25.ffprobe.txt");
const SEEK_075_FFPROBE: &str = include_str!("seeking/seek_0.75.ffprobe.txt");
const SEEK_25_FFPROBE: &str = include_str!("seeking/seek_2.5.ffprobe.txt");
const SEEKTABLE_FLAC: &[u8] = include_bytes!("metadata/seektable.flac");
const SEEKTABLE_FASTSEEK_05_FFPROBE: &str =
    include_str!("seeking/seektable_fastseek_0.5.ffprobe.txt");

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Pkt {
    pos: i64,
    size: usize,
    pts: i64,
    duration: i64,
}

/// Parse the default-writer key/value packet records (`pts=`, `duration=`,
/// `size=`, `pos=`) in whatever order ffprobe prints them.
fn parse_packets(text: &str) -> Vec<Pkt> {
    let mut out = Vec::new();
    let (mut pos, mut size, mut pts, mut duration) = (-1i64, 0usize, 0i64, 0i64);
    let mut have = 0u8;
    for line in text.lines() {
        if let Some(v) = line.strip_prefix("pos=") {
            pos = v.trim().parse().unwrap();
            have |= 1;
        } else if let Some(v) = line.strip_prefix("size=") {
            size = v.trim().parse().unwrap();
            have |= 2;
        } else if let Some(v) = line.strip_prefix("pts=") {
            pts = v.trim().parse().unwrap();
            have |= 4;
        } else if let Some(v) = line.strip_prefix("duration=") {
            duration = v.trim().parse().unwrap();
            have |= 8;
        }
        if have == 0xf {
            out.push(Pkt {
                pos,
                size,
                pts,
                duration,
            });
            have = 0;
        }
    }
    assert!(have == 0, "incomplete packet record");
    out
}

fn open_flac(data: &[u8]) -> (AVFormatContext, FlacDemuxer, MemoryIo) {
    let mut io = MemoryIo::from_slice(data);
    let mut demux = FlacDemuxer::new();
    let mut ctx = AVFormatContext::new("stereo_44100.flac");
    demux.read_header(&mut ctx, &mut io).unwrap();
    (ctx, demux, io)
}

fn pkt_of(pkt: &rustmpeg_util::AVPacket) -> Pkt {
    Pkt {
        pos: pkt.pos,
        size: pkt.data().len(),
        pts: pkt.pts,
        duration: pkt.duration,
    }
}

/// `flac_read_timestamp()` at every frame start returns that frame's pts/pos,
/// exactly as in ffprobe's full packet list, and reuses `parser_dec`.
#[test]
fn read_timestamp_matches_ffprobe_packet_list() {
    let full = parse_packets(FULL_FFPROBE);
    assert_eq!(full.len(), 130);
    assert_eq!(full[0].pts, 0);
    assert_eq!(full[0].pos, 8288);

    let (mut ctx, mut demux, mut io) = open_flac(FLAC);
    assert_eq!(demux.data_offset, full[0].pos);
    assert_eq!(demux.raw_packet_size, RAW_PACKET_SIZE);
    assert!(demux.parser_dec().is_none());

    let mut pos = full[0].pos;
    let ts = demux.read_timestamp(&mut ctx, &mut io, 0, &mut pos, i64::MAX);
    assert_eq!(ts, full[0].pts);
    assert_eq!(pos, full[0].pos);
    {
        let dec = demux.parser_dec().expect("parser_dec allocated");
        assert_eq!(dec.codec_id, AV_CODEC_ID_FLAC);
        assert_eq!(dec.sample_rate(), 44100);
        assert_eq!(dec.extradata_size, 34);
        assert_eq!(dec.extradata(), &ctx.streams[0].codecpar.extradata[..]);
    }
    let dec_ptr = demux.parser_dec().unwrap() as *const _;

    // Every frame start but the last: for fixed-blocksize headers C's
    // get_best_header() only sets pc->pts when there is a best_child (the
    // following frame), so the lone final header has no timestamp.
    for p in &full[..full.len() - 1] {
        let mut pos = p.pos;
        let ts = demux.read_timestamp(&mut ctx, &mut io, 0, &mut pos, i64::MAX);
        assert_eq!((ts, pos), (p.pts, p.pos), "frame at pos {}", p.pos);
    }
    assert_eq!(
        demux.parser_dec().unwrap() as *const _,
        dec_ptr,
        "parser_dec is allocated once and reused"
    );

    let last = full.last().unwrap();
    let mut pos = last.pos;
    assert_eq!(
        demux.read_timestamp(&mut ctx, &mut io, 0, &mut pos, i64::MAX),
        AV_NOPTS_VALUE
    );

    // Starting inside a frame (not at a frame start) finds the next frame and
    // moves *ppos to its start.
    let target = &full[5];
    let mut pos = target.pos + 100;
    let ts = demux.read_timestamp(&mut ctx, &mut io, 0, &mut pos, i64::MAX);
    assert_eq!(ts, full[6].pts);
    assert_eq!(pos, full[6].pos);

    // Starting inside the metadata still finds the first audio frame.
    let mut pos = 4;
    let ts = demux.read_timestamp(&mut ctx, &mut io, 0, &mut pos, i64::MAX);
    assert_eq!(ts, full[0].pts);
    assert_eq!(pos, full[0].pos);

    // Past EOF: no timestamp, *ppos unchanged.
    let eof_pos = FLAC.len() as i64 + 1000;
    let mut pos = eof_pos;
    assert_eq!(
        demux.read_timestamp(&mut ctx, &mut io, 0, &mut pos, i64::MAX),
        AV_NOPTS_VALUE
    );
    assert_eq!(pos, eof_pos);
}

/// `flac_read_timestamp` allocates `parser_dec`, then `av_parser_init` fails
/// for a codec without a registered parser and returns `AV_NOPTS_VALUE`.
#[test]
fn read_timestamp_without_parser_returns_nopts() {
    let (mut ctx, mut demux, mut io) = open_flac(FLAC);
    ctx.streams[0].codecpar.codec_id = AV_CODEC_ID_MP3;
    let mut pos = 0;
    assert_eq!(
        demux.read_timestamp(&mut ctx, &mut io, 0, &mut pos, i64::MAX),
        AV_NOPTS_VALUE
    );
    assert_eq!(pos, 0);
    assert!(demux.parser_dec().is_some());
    // Invalid stream index: C would index out of bounds; the port returns
    // AV_NOPTS_VALUE.
    let mut pos = 0;
    assert_eq!(
        demux.read_timestamp(&mut ctx, &mut io, 1, &mut pos, i64::MAX),
        AV_NOPTS_VALUE
    );
}

/// The `raw_packet_size` reads of `ff_raw_read_partial_packet` only chunk the
/// input: the same frame start is found and reported for every size.
#[test]
fn read_timestamp_is_independent_of_raw_packet_size() {
    let full = parse_packets(FULL_FFPROBE);
    for size in [1i32, 17, 1024, 8192] {
        let (mut ctx, mut demux, mut io) = open_flac(FLAC);
        demux.raw_packet_size = size;
        let mut pos = full[10].pos + 37; // inside frame 10 -> frame 11
        let ts = demux.read_timestamp(&mut ctx, &mut io, 0, &mut pos, i64::MAX);
        assert_eq!(
            (ts, pos),
            (full[11].pts, full[11].pos),
            "raw_packet_size {size}"
        );
        let mut pos = full[0].pos;
        let ts = demux.read_timestamp(&mut ctx, &mut io, 0, &mut pos, i64::MAX);
        assert_eq!((ts, pos), (full[0].pts, full[0].pos), "raw_packet_size {size} start");
    }
}

/// Full `avformat_seek_file(fmt_ctx, -1, -INT64_MAX, target, INT64_MAX, 0)`
/// path (ffprobe `-read_intervals`) through `FlacSeekFormat`: the packets read
/// after the seek match ffprobe's first packets byte position/pts/size/duration.
#[test]
fn seek_file_packet_lists_match_ffprobe() {
    for (target_us, text) in [
        (250_000i64, SEEK_025_FFPROBE),
        (750_000i64, SEEK_075_FFPROBE),
        (2_500_000i64, SEEK_25_FFPROBE),
    ] {
        let oracle = parse_packets(text);
        assert_eq!(oracle.len(), 5);
        let (mut ctx, mut demux, mut io) = open_flac(FLAC);
        demux
            .seek_file(
                &mut ctx,
                &mut io,
                -1,
                -i64::MAX,
                target_us,
                i64::MAX,
                0,
            )
            .unwrap_or_else(|e| panic!("seek to {target_us}: {e}"));

        for (i, expected) in oracle.iter().enumerate() {
            let pkt = demux.read_packet(&mut ctx, &mut io).unwrap();
            assert_eq!(pkt_of(&pkt), *expected, "seek {target_us}, packet {i}");
        }
    }
}

/// Raw FLAC (no `fLaC` marker: frame bytes only) also works: the read_header
/// no-marker branch sets the time base from `sr_table`, and the parser finds
/// the first frame at offset 0.
#[test]
fn read_timestamp_works_on_raw_flac_frames() {
    let full = parse_packets(FULL_FFPROBE);
    let frames = &FLAC[full[0].pos as usize..];
    let (mut ctx, mut demux, mut io) = open_flac(frames);
    assert_eq!(demux.data_offset, 0);
    assert_eq!(ctx.streams[0].time_base, rustmpeg_util::AVRational::new(1, 44100));
    let mut pos = 0;
    let ts = demux.read_timestamp(&mut ctx, &mut io, 0, &mut pos, i64::MAX);
    assert_eq!((ts, pos), (0, 0));
    let frame5 = &full[5];
    let mut pos = frame5.pos - full[0].pos + 100;
    let ts = demux.read_timestamp(&mut ctx, &mut io, 0, &mut pos, i64::MAX);
    assert_eq!(ts, full[6].pts);
    assert_eq!(pos, full[6].pos - full[0].pos);
}

/// With `AVFMT_FLAG_FAST_SEEK` and a SEEKTABLE the demuxer's `flac_seek`
/// succeeds instead of `flac_read_timestamp`; `FlacSeekFormat::read_seek`
/// selects the same packet as `ffprobe -fflags +fastseek`.
#[test]
fn seek_file_fastseek_uses_seektable_and_matches_ffprobe() {
    let oracle = parse_packets(SEEKTABLE_FASTSEEK_05_FFPROBE);
    assert_eq!(oracle.len(), 3);
    let mut io = MemoryIo::from_slice(SEEKTABLE_FLAC);
    let mut demux = FlacDemuxer::new();
    let mut ctx = AVFormatContext::new("seektable.flac");
    ctx.flags |= rustmpeg_format_core::context::flags::FAST_SEEK;
    demux.read_header(&mut ctx, &mut io).unwrap();
    demux
        .seek_file(&mut ctx, &mut io, -1, -i64::MAX, 500_000, i64::MAX, 0)
        .unwrap();
    for (i, expected) in oracle.iter().enumerate() {
        let pkt = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(pkt_of(&pkt), *expected, "fastseek packet {i}");
    }
}

/// After `seek_file` the demuxer continues to the end without error.
#[test]
fn seek_file_then_read_to_eof() {
    let full = parse_packets(FULL_FFPROBE);
    let (mut ctx, mut demux, mut io) = open_flac(FLAC);
    demux
        .seek_file(&mut ctx, &mut io, -1, -i64::MAX, 750_000, i64::MAX, 0)
        .unwrap();
    let mut count = 0usize;
    loop {
        match demux.read_packet(&mut ctx, &mut io) {
            Ok(p) => {
                if count == 0 {
                    let start = full.iter().position(|x| x.pos == p.pos).unwrap();
                    assert_eq!(p.pts, full[start].pts);
                }
                count += 1;
            }
            Err(e) => {
                assert_eq!(e, AVERROR_EOF);
                break;
            }
        }
    }
    let start = full.iter().position(|x| x.pos == 31627).unwrap();
    assert_eq!(count, full.len() - start);
}
