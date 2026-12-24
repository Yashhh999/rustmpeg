//! Full `av_seek_frame` / `avformat_seek_file` flow for APE through the
//! literal `libavformat/seek.c` port (`rustmpeg_format_core::seek`): the
//! `AVSEEK_FLAG_BACKWARD` and `AVSEEK_FLAG_BYTE` handling that the local
//! `InputFormat::read_seek` signature (only `by_bytes`) cannot express,
//! interval resolution of `avformat_seek_file`, error paths, and attached
//! picture queueing.

mod common;

use common::fixture;
use rustmpeg_format_core::avio::{
    AVSEEK_FLAG_ANY, AVSEEK_FLAG_BACKWARD, AVSEEK_FLAG_BYTE, AvioRead, MemoryIo,
};
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_format_core::seek::av_seek_frame;
use rustmpeg_formats_ape::{ApeDemuxer, ApeSeekFormat, AvioSeek};
use rustmpeg_util::{AVERROR_EOF, pkt_flag};

fn open(data: &[u8]) -> (ApeDemuxer, AVFormatContext, MemoryIo) {
    let mut demux = ApeDemuxer::new();
    let mut ctx = AVFormatContext::new("test.ape");
    let mut io = MemoryIo::from_slice(data);
    demux.read_header(&mut ctx, &mut io).unwrap();
    (demux, ctx, io)
}

fn open_extra(name: &str) -> (ApeDemuxer, AVFormatContext, MemoryIo) {
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/ape_tag_extra")
        .join(name);
    let data = std::fs::read(&p).unwrap_or_else(|e| panic!("read {}: {e}", p.display()));
    open(&data)
}

#[test]
fn read_seek_frame_forwards_all_flags() {
    let data = fixture("multi4.ape");
    let (mut demux, mut ctx, mut io) = open(&data);
    assert_eq!(demux.data_offset(), 0);

    // No BACKWARD: first index entry with pts >= timestamp (41 -> 60).
    demux
        .read_seek_frame(&mut ctx, &mut io, 0, 41, 0)
        .unwrap();
    assert_eq!(demux.current_frame(), 3);
    assert_eq!(demux.read_packet(&mut ctx, &mut io).unwrap().pts, 60);

    // BACKWARD: last index entry with pts <= timestamp (41 -> 40).
    demux
        .read_seek_frame(&mut ctx, &mut io, 0, 41, AVSEEK_FLAG_BACKWARD)
        .unwrap();
    assert_eq!(demux.current_frame(), 2);
    assert_eq!(demux.read_packet(&mut ctx, &mut io).unwrap().pts, 40);

    // AVSEEK_FLAG_ANY is a no-op for an all-keyframe index.
    demux
        .read_seek_frame(
            &mut ctx,
            &mut io,
            0,
            41,
            AVSEEK_FLAG_BACKWARD | AVSEEK_FLAG_ANY,
        )
        .unwrap();
    assert_eq!(demux.current_frame(), 2);

    // stream_index == -1: timestamp is in AV_TIME_BASE units and is rescaled
    // to the stream time base inside seek_frame_internal. 500us * 44100 /
    // 1e6 = 22.05 -> 22 stream ticks; BACKWARD -> frame 1 (pts 20).
    demux
        .read_seek_frame(&mut ctx, &mut io, -1, 500, AVSEEK_FLAG_BACKWARD)
        .unwrap();
    assert_eq!(demux.current_frame(), 1);
    let mut got = Vec::new();
    loop {
        match demux.read_packet(&mut ctx, &mut io) {
            Ok(p) => got.push(p.pts),
            Err(e) => {
                assert_eq!(e, AVERROR_EOF);
                break;
            }
        }
    }
    assert_eq!(got, vec![20, 40, 60]);

    // 430us * 44100 / 1e6 = 18.963 -> 19 -> BACKWARD lands on frame 0.
    demux
        .read_seek_frame(&mut ctx, &mut io, -1, 430, AVSEEK_FLAG_BACKWARD)
        .unwrap();
    assert_eq!(demux.current_frame(), 0);
}

#[test]
fn read_seek_frame_error_paths_match_seek_c() {
    // Before read_header there are no streams.
    let mut demux = ApeDemuxer::new();
    let mut ctx = AVFormatContext::new("test.ape");
    let mut io = MemoryIo::from_slice(&fixture("multi4.ape"));
    assert_eq!(
        demux.read_seek_frame(&mut ctx, &mut io, 0, 0, 0),
        Err(-22)
    );
    assert_eq!(
        demux.read_seek_frame(&mut ctx, &mut io, -1, 0, 0),
        Err(-1)
    );

    let (mut demux, mut ctx, mut io) = open(&fixture("multi4.ape"));
    // av_seek_frame bounds check -> AVERROR(EINVAL).
    assert_eq!(
        demux.read_seek_frame(&mut ctx, &mut io, 1, 0, 0),
        Err(-22)
    );
    // Timestamp past the last entry without AVSEEK_FLAG_BACKWARD: read_seek
    // returns -1 and the generic fallback also fails.
    assert_eq!(
        demux.read_seek_frame(&mut ctx, &mut io, 0, 1000, 0),
        Err(-1)
    );
    // Before the first entry with AVSEEK_FLAG_BACKWARD: generic fallback
    // gives up at once (timestamp < first index timestamp).
    assert_eq!(
        demux.read_seek_frame(&mut ctx, &mut io, 0, -1, AVSEEK_FLAG_BACKWARD),
        Err(-1)
    );
}

#[test]
fn read_seek_file_interval_resolution() {
    let data = fixture("multi4.ape");
    let (mut demux, mut ctx, mut io) = open(&data);

    // ts closer to max_ts: avformat_seek_file computes dir = BACKWARD.
    // 500000us -> 22050 ticks, past the last pts -> frame 3.
    demux
        .read_seek_file(&mut ctx, &mut io, -1, 0, 500_000, 600_000, 0)
        .unwrap();
    assert_eq!(demux.current_frame(), 3);
    assert_eq!(demux.read_packet(&mut ctx, &mut io).unwrap().pts, 60);

    // Invalid intervals are rejected with -1 before any state change.
    assert_eq!(
        demux.read_seek_file(&mut ctx, &mut io, -1, 10, 5, 20, 0),
        Err(-1)
    );
    assert_eq!(
        demux.read_seek_file(&mut ctx, &mut io, -1, 10, 5, 4, 0),
        Err(-1)
    );
    // Invalid stream index -> AVERROR(EINVAL).
    assert_eq!(
        demux.read_seek_file(&mut ctx, &mut io, 1, 0, 0, 100, 0),
        Err(-22)
    );

    // Degenerate interval with ts before the end: dir = 0, forward search
    // from 40 -> frame 2 (pts 40).
    let (mut demux, mut ctx, mut io) = open(&data);
    demux
        .read_seek_file(&mut ctx, &mut io, -1, 900, 907, 907, 0)
        .unwrap();
    assert_eq!(demux.current_frame(), 2);
    assert_eq!(demux.read_packet(&mut ctx, &mut io).unwrap().pts, 40);
}

#[test]
fn byte_seek_takes_seek_frame_byte_path() {
    let data = fixture("multi4.ape");
    let size = data.len() as i64;
    let (mut demux, mut ctx, mut io) = open(&data);

    // Byte seek forwards/interprets the position directly; ape_read_seek is
    // not called, so currentframe is unchanged.
    demux
        .read_seek_frame(&mut ctx, &mut io, -1, 123, AVSEEK_FLAG_BYTE)
        .unwrap();
    assert_eq!(io.avio_tell(), 123);
    assert_eq!(demux.current_frame(), 0);

    // Clamped to [data_offset, io.size() - 1] by seek_frame_byte().
    demux
        .read_seek_frame(&mut ctx, &mut io, -1, -100, AVSEEK_FLAG_BYTE)
        .unwrap();
    assert_eq!(io.avio_tell(), 0);
    demux
        .read_seek_frame(&mut ctx, &mut io, -1, size + 100, AVSEEK_FLAG_BYTE)
        .unwrap();
    assert_eq!(io.avio_tell(), size - 1);

    // The APE packet reader always seeks to the current frame's position, so
    // the next packet is still frame 0.
    assert_eq!(demux.read_packet(&mut ctx, &mut io).unwrap().pts, 0);

    // Stream index validation still applies before the byte-seek path.
    assert_eq!(
        demux.read_seek_frame(&mut ctx, &mut io, 1, 0, AVSEEK_FLAG_BYTE),
        Err(-22)
    );
}

#[test]
fn seek_context_mirrors_frame_table_and_queues_attached_pictures() {
    let data = fixture("multi4.ape");
    let (demux, ctx, _io) = open(&data);
    let sc = demux.seek_context(&ctx);
    assert_eq!(sc.streams.len(), 1);
    let st = &sc.streams[0];
    assert_eq!(st.nb_index_entries, 4);
    let pts: Vec<i64> = st.index_entries.iter().map(|e| e.timestamp).collect();
    assert_eq!(pts, vec![0, 20, 40, 60]);
    let pos: Vec<i64> = st.index_entries.iter().map(|e| e.pos).collect();
    assert_eq!(pos, vec![120, 228, 336, 444]);
    assert!(st.index_entries.iter().all(|e| e.flags & 1 != 0)); // KEYFRAME
    assert!(st.index_entries.iter().all(|e| e.size == 0));

    // cover_png.ape has an attached picture stream created by the APE tag.
    let (mut demux, mut ctx, mut io) = open_extra("cover_png.ape");
    assert_eq!(ctx.streams.len(), 2);
    let mut sc = demux.seek_context(&ctx);
    assert_eq!(sc.streams.len(), 2);
    assert_eq!(sc.streams[1].nb_index_entries, 0);
    assert_eq!(sc.streams[1].attached_pic.size(), 73);

    let ret = {
        let mut io_adapter = AvioSeek { io: &mut io };
        let mut fmt = ApeSeekFormat {
            demux: &mut demux,
            ctx: &mut ctx,
        };
        av_seek_frame(&mut sc, -1, 0, 0, &mut io_adapter, &mut fmt)
    };
    assert_eq!(ret, 0);
    // avformat_queue_attached_pictures() queued the picture packet.
    assert_eq!(sc.raw_packet_buffer.len(), 1);
    let pic = sc.raw_packet_buffer.front().unwrap();
    assert_eq!(pic.stream_index, 1);
    assert_eq!(pic.size(), 73);
    assert_ne!(pic.flags & pkt_flag::KEY, 0);
}
