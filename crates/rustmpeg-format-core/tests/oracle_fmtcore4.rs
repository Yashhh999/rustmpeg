//! Oracle tests for the fourth wave of `libavformat` core ports in
//! `rustmpeg-format-core`: `avformat.c` (context/program/chapter/stream-group
//! lifetime and selection helpers), `packet_list.c` and `rawutils.c`.
//!
//! Expected values follow the unmodified release/9.1 C sources: each case was
//! derived by executing the C semantics by hand (or, for the CLI-observable
//! stream specifier behavior, by comparing against the installed FFmpeg 9.1
//! `ffprobe -select_streams`, which calls `avformat_match_stream_specifier()`).

use std::process::Command;

use rustmpeg_format_core::avformat::{
    AVChapter, AVProgram, AVStreamGroup, AVStreamGroupEntry, AVStreamGroupTileGrid,
    AVStreamGroupTileGridOffset, StreamGroupParams, av_find_best_stream,
    av_find_default_stream_index, av_find_program_from_stream, av_guess_frame_rate,
    av_guess_sample_aspect_ratio, av_new_program, av_program_add_stream_index,
    av_program_add_stream_index2, av_program_copy, avformat_free_context,
    avformat_match_stream_specifier, avformat_stream_group_name, avpriv_set_pts_info,
    ff_copy_whiteblacklists, ff_flush_packet_queue, ff_format_set_url, ff_free_stream,
    ff_free_stream_group, ff_is_intra_only, ff_remove_stream, ff_remove_stream_group,
    ff_stream_clone, progcopy, stream_group_entry_type, stream_group_params,
};
use rustmpeg_format_core::context::{AVFormatContext, AVStream, discard, disposition};
use rustmpeg_format_core::format::media_type;
use rustmpeg_format_core::packet_list::{
    FF_PACKETLIST_FLAG_PREPEND, PacketList, ff_packet_list_free, ff_packet_list_get,
    ff_packet_list_put,
};
use rustmpeg_format_core::rawutils::{
    AVPALETTE_COUNT, AVPALETTE_SIZE, CONTAINS_PAL, ff_get_packet_palette, ff_reshuffle_raw_rgb,
};

use rustmpeg_codec_core::avcodec::AV_PKT_DATA_PALETTE;
use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_AAC, AV_CODEC_ID_BIN_DATA, AV_CODEC_ID_H264, AV_CODEC_ID_LCEVC, AV_CODEC_ID_MJPEG,
    AV_CODEC_ID_MP3, AV_CODEC_ID_MPEG2VIDEO, AV_CODEC_ID_PCM_S16LE, AV_CODEC_ID_PNG,
    AV_CODEC_ID_SUBRIP, AV_CODEC_ID_TTF,
};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::packet::{
    av_new_packet, av_packet_add_side_data, av_packet_alloc, av_packet_get_side_data,
};
use rustmpeg_util::error::{AVERROR_INVALIDDATA, AVERROR_STREAM_NOT_FOUND, averror};
use rustmpeg_util::frame::pkt_flag;
use rustmpeg_util::opt::{AVDictionary, av_dict_set};
use rustmpeg_util::pixfmt::AV_PIX_FMT_NONE;
use rustmpeg_util::samplefmt::AV_SAMPLE_FMT_NONE;
use rustmpeg_util::{AV_NOPTS_VALUE, AVPacket, AVRational};

// ===========================================================================
// helpers
// ===========================================================================

/// Append a stream and configure it through `f`; returns its index.
fn add_stream(ctx: &mut AVFormatContext, f: impl FnOnce(&mut AVStream)) -> usize {
    ctx.new_stream();
    let idx = ctx.streams.len() - 1;
    f(&mut ctx.streams[idx]);
    idx
}

/// A packet with payload `data`, PTS `pts` and flags `flags`.
fn packet(data: &[u8], pts: i64, flags: i32) -> AVPacket {
    let mut pkt = AVPacket::new(data);
    pkt.pts = pts;
    pkt.flags = flags;
    pkt
}

/// `ff_packet_list_put()` without a copy callback.
fn put(list: &mut PacketList, pkt: &mut AVPacket, flags: i32) -> i32 {
    ff_packet_list_put(
        list,
        pkt,
        None::<fn(&mut AVPacket, &AVPacket) -> i32>,
        flags,
    )
}

/// An `AVDictionary` from string pairs.
fn dict(pairs: &[(&str, &str)]) -> Option<AVDictionary> {
    let mut d = None;
    for &(k, v) in pairs {
        assert_eq!(av_dict_set(&mut d, Some(k), Some(v), 0), 0);
    }
    d
}

/// A program with `id` and member streams.
fn program_with(id: i32, streams: &[u32]) -> AVProgram {
    let mut p = AVProgram::default();
    p.id = id;
    p.stream_index = streams.to_vec();
    p
}

/// Locate a system tool, skipping this workspace's own CLI shims.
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

// ===========================================================================
// packet_list.c
// ===========================================================================

#[test]
fn packet_list_put_get_matches_c() {
    let mut list = PacketList::new();
    let mut a = packet(b"abc", 10, pkt_flag::KEY);
    a.dts = 5;
    a.pos = 42;
    a.time_base = AVRational::new(1, 1000);
    let mut b = packet(b"def", 20, 0);

    assert_eq!(put(&mut list, &mut a, 0), 0);
    // av_packet_move_ref() leaves the source as a fresh defaults packet.
    assert_eq!(a.pts, AV_NOPTS_VALUE);
    assert_eq!(a.dts, AV_NOPTS_VALUE);
    assert_eq!(a.pos, -1);
    assert_eq!(a.time_base, AVRational::new(0, 1));
    assert_eq!(a.size(), 0);

    assert_eq!(put(&mut list, &mut b, 0), 0);
    assert_eq!(list.len(), 2);
    assert!(!list.is_empty());
    assert_eq!(list.front().unwrap().data(), b"abc");
    assert_eq!(list.front().unwrap().pts, 10);
    assert_eq!(list.back().unwrap().data(), b"def");

    let mut out = av_packet_alloc();
    assert_eq!(ff_packet_list_get(&mut list, &mut out), 0);
    assert_eq!(out.data(), b"abc");
    assert_eq!(out.pts, 10);
    assert_eq!(out.dts, 5);
    assert_eq!(out.pos, 42);
    assert_eq!(out.time_base, AVRational::new(1, 1000));
    assert_eq!(out.flags, pkt_flag::KEY);

    assert_eq!(ff_packet_list_get(&mut list, &mut out), 0);
    assert_eq!(out.data(), b"def");
    assert_eq!(out.pts, 20);

    // AVERROR(EAGAIN) == -EAGAIN == -11
    assert_eq!(ff_packet_list_get(&mut list, &mut out), -11);
    assert!(list.is_empty());
}

#[test]
fn packet_list_prepend_matches_c() {
    let mut list = PacketList::new();
    let mut a = packet(b"a", 1, 0);
    let mut b = packet(b"b", 2, 0);
    let mut c = packet(b"c", 3, 0);

    assert_eq!(put(&mut list, &mut a, 0), 0);
    assert_eq!(put(&mut list, &mut b, FF_PACKETLIST_FLAG_PREPEND), 0);
    assert_eq!(put(&mut list, &mut c, FF_PACKETLIST_FLAG_PREPEND), 0);

    // head: c, b, a -- tail is still a (PREPEND does not update the end point).
    assert_eq!(list.front().unwrap().data(), b"c");
    assert_eq!(list.back().unwrap().data(), b"a");
    let mut out = av_packet_alloc();
    for expect in [b"c", b"b", b"a"] {
        assert_eq!(ff_packet_list_get(&mut list, &mut out), 0);
        assert_eq!(out.data(), expect);
    }
    assert_eq!(ff_packet_list_get(&mut list, &mut out), -11);

    // PREPEND on an empty list still sets head and tail.
    let mut only = packet(b"x", 1, 0);
    assert_eq!(put(&mut list, &mut only, FF_PACKETLIST_FLAG_PREPEND), 0);
    assert_eq!(list.front().unwrap().data(), b"x");
    assert_eq!(list.back().unwrap().data(), b"x");
}

#[test]
fn packet_list_copy_callback_matches_c() {
    let mut list = PacketList::new();
    let mut src = packet(b"xyz", 7, 0);

    let mut saw_defaults = false;
    let ret = ff_packet_list_put(
        &mut list,
        &mut src,
        Some(|dst: &mut AVPacket, s: &AVPacket| {
            saw_defaults = dst.pts == AV_NOPTS_VALUE
                && dst.dts == AV_NOPTS_VALUE
                && dst.pos == -1
                && dst.time_base == AVRational::new(0, 1)
                && dst.size() == 0;
            dst.buf = s.buf.clone();
            dst.offset = s.offset;
            dst.pts = s.pts + 100;
            0
        }),
        0,
    );
    assert_eq!(ret, 0);
    assert!(saw_defaults);
    // The source packet is untouched by the copy path.
    assert_eq!(src.pts, 7);
    assert_eq!(src.data(), b"xyz");
    assert_eq!(list.front().unwrap().pts, 107);
    assert_eq!(list.front().unwrap().data(), b"xyz");

    // A failing copy leaves both the list and the packet unchanged.
    let len_before = list.len();
    let mut src2 = packet(b"fail", 9, 0);
    let ret = ff_packet_list_put(
        &mut list,
        &mut src2,
        Some(|_dst: &mut AVPacket, _s: &AVPacket| -22),
        0,
    );
    assert_eq!(ret, -22);
    assert_eq!(list.len(), len_before);
    assert_eq!(src2.pts, 9);
    assert_eq!(src2.data(), b"fail");
}

#[test]
fn packet_list_free_matches_c() {
    let mut list = PacketList::new();
    let mut a = packet(b"1", 1, 0);
    let mut b = packet(b"2", 2, 0);
    assert_eq!(put(&mut list, &mut a, 0), 0);
    assert_eq!(put(&mut list, &mut b, FF_PACKETLIST_FLAG_PREPEND), 0);
    ff_packet_list_free(&mut list);
    assert!(list.is_empty());
    assert_eq!(list.len(), 0);
    assert!(list.front().is_none());
    assert!(list.back().is_none());
    let mut out = av_packet_alloc();
    assert_eq!(ff_packet_list_get(&mut list, &mut out), -11);
}

// ===========================================================================
// rawutils.c
// ===========================================================================

fn raw_par(width: i32, height: i32, bits_per_coded_sample: i32) -> AVCodecParameters {
    let mut par = AVCodecParameters::default();
    par.width = width;
    par.height = height;
    par.bits_per_coded_sample = bits_per_coded_sample;
    par
}

#[test]
fn reshuffle_raw_rgb_matches_c() {
    let mut ctx = AVFormatContext::new("raw");

    // 2x2 rgb24: min_stride = 6, packet stride = 6, wanted stride = 8.
    let par = raw_par(2, 2, 24);
    let src: Vec<u8> = (0u8..12).collect();
    let mut pkt = AVPacket::new(&src);
    pkt.pts = 5;
    pkt.flags = pkt_flag::KEY;
    assert_eq!(ff_reshuffle_raw_rgb(&mut ctx, &mut pkt, &par, 8), 1);
    assert_eq!(pkt.size(), 16);
    assert_eq!(
        pkt.data(),
        &[0, 1, 2, 3, 4, 5, 0, 0, 6, 7, 8, 9, 10, 11, 0, 0]
    );
    // av_packet_copy_props() carried the timestamps/flags to the new packet.
    assert_eq!(pkt.pts, 5);
    assert_eq!(pkt.flags, pkt_flag::KEY);

    // Already at the wanted stride: no new packet (returns 0).
    let src2: Vec<u8> = (0u8..16).collect();
    let mut pkt2 = AVPacket::new(&src2);
    assert_eq!(ff_reshuffle_raw_rgb(&mut ctx, &mut pkt2, &par, 8), 0);
    assert_eq!(pkt2.data(), &src2[..]);

    // size % height != 0: no new packet.
    let mut pkt3 = AVPacket::new(&[1, 2, 3, 4, 5]);
    assert_eq!(ff_reshuffle_raw_rgb(&mut ctx, &mut pkt3, &par, 8), 0);
    assert_eq!(pkt3.size(), 5);

    // bits_per_coded_sample == 15 is treated as 16 for min_stride; the
    // slice stride still comes from the packet size (4 / 2 = 2).
    let par16 = raw_par(2, 2, 15);
    let mut pkt4 = AVPacket::new(&[1, 2, 3, 4]);
    assert_eq!(ff_reshuffle_raw_rgb(&mut ctx, &mut pkt4, &par16, 6), 1);
    assert_eq!(pkt4.size(), 12);
    assert_eq!(pkt4.data(), &[1, 2, 0, 0, 0, 0, 3, 4, 0, 0, 0, 0]);
}

#[test]
fn reshuffle_raw_rgb_contains_palette_matches_c() {
    let mut ctx = AVFormatContext::new("raw");
    let par = raw_par(2, 2, 8); // min_stride = 2, with_pal_size = 2*2 + 1024

    let mut src = vec![1u8, 2, 3, 4];
    src.extend((0..1024).map(|i| (i % 251) as u8));
    assert_eq!(src.len(), 4 + 1024);

    let mut pkt = AVPacket::new(&src);
    assert_eq!(
        ff_reshuffle_raw_rgb(&mut ctx, &mut pkt, &par, 4),
        CONTAINS_PAL
    );
    // The palette is stripped: only the image rows, padded to stride 4.
    assert_eq!(pkt.size(), 8);
    assert_eq!(pkt.data(), &[1, 2, 0, 0, 3, 4, 0, 0]);

    // bits_per_coded_sample == 15 becomes 16, so the bpc == 8 palette
    // heuristic no longer fires for the same 1028-byte packet.
    let mut pkt15 = AVPacket::new(&src);
    assert_eq!(
        ff_reshuffle_raw_rgb(&mut ctx, &mut pkt15, &raw_par(2, 2, 15), 8),
        1
    );

    // pkt->size == expected_stride * height short-circuits before the
    // palette handling: with stride 514 the 1028-byte packet is "already
    // right" and is returned unchanged.
    let mut pkt2 = AVPacket::new(&src);
    assert_eq!(ff_reshuffle_raw_rgb(&mut ctx, &mut pkt2, &par, 514), 0);
    assert_eq!(pkt2.size(), src.len());
}

#[test]
fn reshuffle_raw_rgb_invalid_matches_c() {
    let mut ctx = AVFormatContext::new("raw");
    let mut pkt = AVPacket::new(&[1, 2, 3, 4]);

    // height <= 0
    assert_eq!(
        ff_reshuffle_raw_rgb(&mut ctx, &mut pkt, &raw_par(2, 0, 24), 4),
        averror(22)
    );
    // expected_stride <= 0
    assert_eq!(
        ff_reshuffle_raw_rgb(&mut ctx, &mut pkt, &raw_par(2, 2, 24), 0),
        averror(22)
    );
    // min_stride > (INT_MAX - 1024) / height
    assert_eq!(
        ff_reshuffle_raw_rgb(&mut ctx, &mut pkt, &raw_par(i32::MAX, 2, 24), 4),
        averror(22)
    );
    // expected_stride > (INT_MAX - padding) / height
    assert_eq!(
        ff_reshuffle_raw_rgb(&mut ctx, &mut pkt, &raw_par(2, 2, 24), i32::MAX),
        averror(22)
    );
    // width == 0 -> min_stride == 0
    assert_eq!(
        ff_reshuffle_raw_rgb(&mut ctx, &mut pkt, &raw_par(0, 2, 24), 4),
        averror(22)
    );
}

#[test]
fn get_packet_palette_matches_c() {
    let mut ctx = AVFormatContext::new("raw");

    // Side data path (memcpy into uint32_t, native byte order).
    let sd: Vec<u8> = (0..AVPALETTE_SIZE).map(|i| (i % 253) as u8).collect();
    let mut pkt = av_packet_alloc();
    assert_eq!(
        av_packet_add_side_data(&mut pkt, AV_PKT_DATA_PALETTE as i32, sd.clone()),
        0
    );
    let mut palette = [0u32; AVPALETTE_COUNT];
    assert_eq!(ff_get_packet_palette(&mut ctx, &pkt, 0, &mut palette), 1);
    for (i, v) in palette.iter().enumerate() {
        assert_eq!(
            *v,
            u32::from_ne_bytes([sd[4 * i], sd[4 * i + 1], sd[4 * i + 2], sd[4 * i + 3]])
        );
    }

    // Invalid side data size: AVERROR_INVALIDDATA, palette untouched.
    let mut pkt_bad = av_packet_alloc();
    assert_eq!(
        av_packet_add_side_data(&mut pkt_bad, AV_PKT_DATA_PALETTE as i32, vec![7; 100]),
        0
    );
    let mut palette_bad = [0xAAu32; AVPALETTE_COUNT];
    assert_eq!(
        ff_get_packet_palette(&mut ctx, &pkt_bad, 0, &mut palette_bad),
        AVERROR_INVALIDDATA
    );
    assert_eq!(palette_bad, [0xAAu32; AVPALETTE_COUNT]);

    // CONTAINS_PAL path: palette appended to the packet, little-endian words.
    let mut data = vec![0u8; AVPALETTE_SIZE];
    for (i, b) in data.iter_mut().enumerate() {
        *b = (i % 241) as u8;
    }
    let pkt_pal = AVPacket::new(&data);
    let mut palette2 = [0u32; AVPALETTE_COUNT];
    assert_eq!(
        ff_get_packet_palette(&mut ctx, &pkt_pal, CONTAINS_PAL, &mut palette2),
        1
    );
    for (i, v) in palette2.iter().enumerate() {
        assert_eq!(
            *v,
            u32::from_le_bytes([
                data[4 * i],
                data[4 * i + 1],
                data[4 * i + 2],
                data[4 * i + 3]
            ])
        );
    }

    // No side data and ret != CONTAINS_PAL: 0.
    let pkt_none = av_packet_alloc();
    assert_eq!(
        ff_get_packet_palette(&mut ctx, &pkt_none, 0, &mut palette2),
        0
    );

    // The side-data lookup is the same helper the C code calls.
    assert!(av_packet_get_side_data(&pkt, AV_PKT_DATA_PALETTE as i32).is_some());
}

// ===========================================================================
// avformat.c: stream groups
// ===========================================================================

#[test]
fn stream_group_name_matches_c() {
    let cases: &[(i32, Option<&str>)] = &[
        (stream_group_params::NONE, None),
        (
            stream_group_params::IAMF_AUDIO_ELEMENT,
            Some("IAMF Audio Element"),
        ),
        (
            stream_group_params::IAMF_MIX_PRESENTATION,
            Some("IAMF Mix Presentation"),
        ),
        (stream_group_params::TILE_GRID, Some("Tile Grid")),
        (
            stream_group_params::LCEVC,
            Some("LCEVC (Split video and enhancement)"),
        ),
        (stream_group_params::TREF, Some("Track Reference")),
        (
            stream_group_params::DOLBY_VISION,
            Some("Dolby Vision (Split base and enhancement layer)"),
        ),
        (
            stream_group_params::GAIN_MAP,
            Some("Gain Map (Split base rendition and gain map)"),
        ),
        (
            stream_group_params::ALPHA,
            Some("Alpha (Split color and alpha channels)"),
        ),
        (9, None),
        (-1, None),
    ];
    for &(type_, expected) in cases {
        assert_eq!(avformat_stream_group_name(type_), expected, "type {type_}");
    }
}

#[test]
fn stream_group_entry_type_matches_c() {
    assert_eq!(
        AVStreamGroupEntry::Stream(3).type_(),
        stream_group_entry_type::STREAM
    );
    assert_eq!(
        AVStreamGroupEntry::StreamGroup(1).type_(),
        stream_group_entry_type::STREAM_GROUP
    );
    assert_eq!(stream_group_entry_type::STREAM, 0);
    assert_eq!(stream_group_entry_type::STREAM_GROUP, 1);
}

// ===========================================================================
// avformat.c: programs
// ===========================================================================

#[test]
fn new_program_matches_c() {
    let mut ctx = AVFormatContext::new("t");

    {
        let p = av_new_program(&mut ctx, 5).unwrap();
        assert_eq!(p.id, 5);
        // av_new_program sets exactly these fields on the zeroed struct.
        assert_eq!(p.discard, discard::NONE);
        assert_eq!(p.pmt_version, -1);
        assert_eq!(p.pts_wrap_reference, AV_NOPTS_VALUE);
        assert_eq!(p.pts_wrap_behavior, 0);
        assert_eq!(p.start_time, AV_NOPTS_VALUE);
        assert_eq!(p.end_time, AV_NOPTS_VALUE);
        assert!(p.stream_index.is_empty());
        assert_eq!(p.flags, 0);
        assert_eq!(p.program_num, 0);
        assert_eq!(p.pmt_pid, 0);
        assert_eq!(p.pcr_pid, 0);
    }
    // First program switches the monotonic flag on.
    assert!(ctx.program_ids_monotonic);
    assert_eq!(ctx.programs.len(), 1);

    // Increasing id while monotonic: new program, flag stays set.
    av_new_program(&mut ctx, 7).unwrap();
    assert!(ctx.program_ids_monotonic);
    assert_eq!(ctx.programs.len(), 2);

    // Lower id: search finds nothing, so monotonic is cleared and a new
    // program is appended.
    av_new_program(&mut ctx, 6).unwrap();
    assert!(!ctx.program_ids_monotonic);
    assert_eq!(ctx.programs.len(), 3);
    assert_eq!(ctx.programs[2].id, 6);

    // Existing id: returned in place, no new program.
    let p = av_new_program(&mut ctx, 5).unwrap();
    assert_eq!(p.id, 5);
    assert_eq!(ctx.programs.len(), 3);

    // Same id as the last while still monotonic also reuses the entry.
    let mut ctx2 = AVFormatContext::new("t");
    av_new_program(&mut ctx2, 10).unwrap();
    av_new_program(&mut ctx2, 10).unwrap();
    assert!(ctx2.program_ids_monotonic);
    assert_eq!(ctx2.programs.len(), 1);
}

#[test]
fn program_add_stream_index_matches_c() {
    let mut ctx = AVFormatContext::new("t");
    for _ in 0..3 {
        ctx.new_stream();
    }
    av_new_program(&mut ctx, 1).unwrap();

    assert_eq!(av_program_add_stream_index2(&mut ctx, 1, 2), 0);
    assert_eq!(ctx.programs[0].stream_index, vec![2]);
    // Adding the same index is a no-op that still returns 0.
    assert_eq!(av_program_add_stream_index2(&mut ctx, 1, 2), 0);
    assert_eq!(ctx.programs[0].stream_index, vec![2]);
    assert_eq!(av_program_add_stream_index2(&mut ctx, 1, 0), 0);
    assert_eq!(ctx.programs[0].stream_index, vec![2, 0]);

    // idx >= nb_streams: AVERROR(EINVAL).
    assert_eq!(av_program_add_stream_index2(&mut ctx, 1, 3), averror(22));
    assert_eq!(ctx.programs[0].stream_index, vec![2, 0]);

    // Unknown program id: AVERROR(EINVAL).
    assert_eq!(av_program_add_stream_index2(&mut ctx, 2, 0), averror(22));

    // The void wrapper ignores the error.
    av_program_add_stream_index(&mut ctx, 2, 0);
    av_program_add_stream_index(&mut ctx, 1, 1);
    assert_eq!(ctx.programs[0].stream_index, vec![2, 0, 1]);
}

#[test]
fn find_program_from_stream_matches_c() {
    let mut ctx = AVFormatContext::new("t");
    ctx.programs.push(program_with(1, &[0, 1]));
    ctx.programs.push(program_with(2, &[2]));
    ctx.programs.push(program_with(3, &[1, 2]));

    // First program containing the stream.
    assert_eq!(av_find_program_from_stream(&ctx, None, 2), Some(1));
    assert_eq!(av_find_program_from_stream(&ctx, None, 1), Some(0));
    assert_eq!(av_find_program_from_stream(&ctx, None, 9), None);

    // Starting after `last`: the program at that index is skipped.
    assert_eq!(av_find_program_from_stream(&ctx, Some(0), 1), Some(2));
    assert_eq!(av_find_program_from_stream(&ctx, Some(1), 2), Some(2));
    assert_eq!(av_find_program_from_stream(&ctx, Some(2), 1), None);
    // A `last` pointing past the list is non-NULL, so every program is
    // skipped (the C pointer never compares equal).
    assert_eq!(av_find_program_from_stream(&ctx, Some(9), 0), None);
}

#[test]
fn program_copy_matches_c() {
    fn make_src() -> AVFormatContext {
        let mut src = AVFormatContext::new("src");
        for id in [100, 200, 300] {
            add_stream(&mut src, |st| st.id = id);
        }
        let mut prog = program_with(7, &[0, 2]);
        prog.flags = 1;
        prog.discard = discard::NONKEY;
        prog.program_num = 3;
        prog.pmt_pid = 1000;
        prog.pcr_pid = 1001;
        prog.pmt_version = 4;
        prog.metadata.push(("service_name".into(), "Main".into()));
        src.programs.push(prog);
        src
    }

    fn make_dst(ids: &[i32]) -> AVFormatContext {
        let mut dst = AVFormatContext::new("dst");
        for &id in ids {
            add_stream(&mut dst, |st| st.id = id);
        }
        dst
    }

    // MATCH_BY_INDEX: stream indexes are copied verbatim.
    let src = make_src();
    let mut dst = make_dst(&[100, 200, 300]);
    assert_eq!(
        av_program_copy(&mut dst, &src, 7, progcopy::MATCH_BY_INDEX),
        0
    );
    assert_eq!(dst.programs.len(), 1);
    let p = &dst.programs[0];
    assert_eq!(p.id, 7);
    assert_eq!(p.stream_index, vec![0, 2]);
    assert_eq!(p.flags, 1);
    assert_eq!(p.discard, discard::NONKEY);
    assert_eq!(p.program_num, 3);
    assert_eq!(p.pmt_pid, 1000);
    assert_eq!(p.pcr_pid, 1001);
    assert_eq!(p.pmt_version, 4);
    assert_eq!(
        p.metadata,
        vec![("service_name".to_string(), "Main".to_string())]
    );

    // Existing program without OVERWRITE: AVERROR(EEXIST) == -17.
    assert_eq!(
        av_program_copy(&mut dst, &src, 7, progcopy::MATCH_BY_INDEX),
        -17
    );

    // MATCH_BY_ID with a permuted destination: src ids 100 and 300 map to
    // destination indexes 1 and 0 (the loop visits destination streams in
    // order).
    let mut dst = make_dst(&[300, 100, 200]);
    assert_eq!(av_program_copy(&mut dst, &src, 7, progcopy::MATCH_BY_ID), 0);
    assert_eq!(dst.programs[0].stream_index, vec![0, 1]);

    // No MATCH flag: source ids are unique and non-zero, so matching falls
    // back to stream ids (MATCH_BY_ID behavior).
    let mut dst = make_dst(&[300, 100, 200]);
    assert_eq!(av_program_copy(&mut dst, &src, 7, 0), 0);
    assert_eq!(dst.programs[0].stream_index, vec![0, 1]);

    // A source stream with id 0 forces index matching.
    let mut src0 = make_src();
    src0.streams[0].id = 0;
    let mut dst = make_dst(&[300, 100, 200]);
    assert_eq!(av_program_copy(&mut dst, &src0, 7, 0), 0);
    assert_eq!(dst.programs[0].stream_index, vec![0, 2]);

    // Duplicate source stream ids also force index matching.
    let mut srcdup = make_src();
    srcdup.streams[1].id = 100;
    let mut dst = make_dst(&[300, 100, 200]);
    assert_eq!(av_program_copy(&mut dst, &srcdup, 7, 0), 0);
    assert_eq!(dst.programs[0].stream_index, vec![0, 2]);

    // OVERWRITE clears the old stream list and metadata first.
    let src2 = {
        let mut s = make_src();
        s.programs[0].stream_index = vec![1];
        s.programs[0].metadata = vec![("service_name".into(), "Other".into())];
        s
    };
    assert_eq!(
        av_program_copy(
            &mut dst,
            &src2,
            7,
            progcopy::MATCH_BY_INDEX | progcopy::OVERWRITE
        ),
        0
    );
    assert_eq!(dst.programs.len(), 1);
    assert_eq!(dst.programs[0].stream_index, vec![1]);
    assert_eq!(
        dst.programs[0].metadata,
        vec![("service_name".to_string(), "Other".to_string())]
    );

    // MATCH_BY_ID | MATCH_BY_INDEX: AVERROR(EINVAL).
    assert_eq!(
        av_program_copy(
            &mut dst,
            &src,
            7,
            progcopy::MATCH_BY_ID | progcopy::MATCH_BY_INDEX
        ),
        averror(22)
    );

    // Missing source program: AVERROR(EINVAL).
    assert_eq!(
        av_program_copy(&mut dst, &src, 8, progcopy::MATCH_BY_INDEX),
        averror(22)
    );

    // Ambiguous source program id: AVERROR(EINVAL).
    let mut src_amb = make_src();
    src_amb.programs.push(program_with(7, &[1]));
    let mut dst = make_dst(&[100, 200, 300]);
    assert_eq!(
        av_program_copy(&mut dst, &src_amb, 7, progcopy::MATCH_BY_INDEX),
        averror(22)
    );

    // Ambiguous destination program id: AVERROR(EINVAL).
    let mut dst_amb = make_dst(&[100, 200, 300]);
    dst_amb.programs.push(program_with(7, &[0]));
    dst_amb.programs.push(program_with(7, &[1]));
    assert_eq!(
        av_program_copy(&mut dst_amb, &src, 7, progcopy::MATCH_BY_INDEX),
        averror(22)
    );

    // No destination stream matches: the program is still created, empty.
    let mut dst_empty = AVFormatContext::new("dst");
    assert_eq!(
        av_program_copy(&mut dst_empty, &src, 7, progcopy::MATCH_BY_ID),
        0
    );
    assert_eq!(dst_empty.programs.len(), 1);
    assert!(dst_empty.programs[0].stream_index.is_empty());
}

// ===========================================================================
// avformat.c: stream selection
// ===========================================================================

#[test]
fn find_default_stream_index_matches_c() {
    let mut ctx = AVFormatContext::new("t");
    assert_eq!(av_find_default_stream_index(&ctx), -1);

    // audio: 50 + 200 = 250
    add_stream(&mut ctx, |st| {
        st.codecpar.codec_type = media_type::AUDIO;
        st.codecpar.sample_rate = 44100;
    });
    // video with dimensions: 50 + 25 + 200 = 275
    add_stream(&mut ctx, |st| {
        st.codecpar.codec_type = media_type::VIDEO;
        st.codecpar.width = 320;
        st.codecpar.height = 240;
    });
    // attached pic without dimensions: -400 + 25 + 200 = -175
    add_stream(&mut ctx, |st| {
        st.codecpar.codec_type = media_type::VIDEO;
        st.disposition = disposition::ATTACHED_PIC;
    });
    assert_eq!(av_find_default_stream_index(&ctx), 1);

    // codec_info_nb_frames: audio 250 + 12 = 262, still below video 275.
    ctx.streams[0].codec_info_nb_frames = 30;
    assert_eq!(av_find_default_stream_index(&ctx), 1);

    // Discarding the video drops it to 75: audio wins.
    ctx.streams[1].discard = discard::ALL;
    assert_eq!(av_find_default_stream_index(&ctx), 0);

    // Ties keep the first stream (strict >).
    let mut tie = AVFormatContext::new("t");
    for _ in 0..2 {
        add_stream(&mut tie, |st| {
            st.codecpar.codec_type = media_type::AUDIO;
            st.codecpar.sample_rate = 8000;
        });
    }
    assert_eq!(av_find_default_stream_index(&tie), 0);
}

#[test]
fn find_best_stream_matches_c() {
    let mut ctx = AVFormatContext::new("t");
    assert_eq!(
        av_find_best_stream(&ctx, media_type::AUDIO, -1, -1),
        AVERROR_STREAM_NOT_FOUND
    );

    // 0: audio, not default, 200k, count 2
    // 1: audio, default,     100k, count 1
    // 2: video, default,     1M,   count 5
    // 3: audio, invalid (sample rate 0)
    // 4: subtitle
    // 5: video enhancement-only codec (skipped)
    add_stream(&mut ctx, |st| {
        st.codecpar.codec_type = media_type::AUDIO;
        st.codecpar.codec_id = AV_CODEC_ID_MP3;
        st.codecpar.sample_rate = 44100;
        st.codecpar.ch_layout.nb_channels = 2;
        st.codecpar.bit_rate = 200_000;
        st.codec_info_nb_frames = 2;
    });
    add_stream(&mut ctx, |st| {
        st.codecpar.codec_type = media_type::AUDIO;
        st.codecpar.codec_id = AV_CODEC_ID_MP3;
        st.codecpar.sample_rate = 44100;
        st.codecpar.ch_layout.nb_channels = 2;
        st.codecpar.bit_rate = 100_000;
        st.disposition = disposition::DEFAULT;
        st.codec_info_nb_frames = 1;
    });
    add_stream(&mut ctx, |st| {
        st.codecpar.codec_type = media_type::VIDEO;
        st.codecpar.codec_id = AV_CODEC_ID_H264;
        st.codecpar.bit_rate = 1_000_000;
        st.disposition = disposition::DEFAULT;
        st.codec_info_nb_frames = 5;
    });
    add_stream(&mut ctx, |st| {
        st.codecpar.codec_type = media_type::AUDIO;
        st.codecpar.codec_id = AV_CODEC_ID_MP3;
        st.codecpar.sample_rate = 0;
        st.codecpar.ch_layout.nb_channels = 2;
    });
    add_stream(&mut ctx, |st| {
        st.codecpar.codec_type = media_type::SUBTITLE;
        st.codecpar.codec_id = AV_CODEC_ID_SUBRIP;
    });
    add_stream(&mut ctx, |st| {
        st.codecpar.codec_type = media_type::VIDEO;
        st.codecpar.codec_id = AV_CODEC_ID_LCEVC;
        st.codecpar.bit_rate = 9_000_000;
        st.disposition = disposition::DEFAULT;
        st.codec_info_nb_frames = 9;
    });

    // Disposition dominates bitrate: stream 1 (default) beats stream 0.
    assert_eq!(av_find_best_stream(&ctx, media_type::AUDIO, -1, -1), 1);
    assert_eq!(av_find_best_stream(&ctx, media_type::VIDEO, -1, -1), 2);
    assert_eq!(av_find_best_stream(&ctx, media_type::SUBTITLE, -1, -1), 4);
    // Invalid audio stream is skipped, not returned.
    assert_eq!(
        av_find_best_stream(&ctx, media_type::DATA, -1, -1),
        AVERROR_STREAM_NOT_FOUND
    );

    // wanted_stream_nb restricts the search.
    assert_eq!(av_find_best_stream(&ctx, media_type::AUDIO, 0, -1), 0);
    assert_eq!(
        av_find_best_stream(&ctx, media_type::AUDIO, 9, -1),
        AVERROR_STREAM_NOT_FOUND
    );

    // Same disposition and bitrate: higher multiframe wins.
    let mut mf = AVFormatContext::new("t");
    for count in [3, 10] {
        add_stream(&mut mf, |st| {
            st.codecpar.codec_type = media_type::AUDIO;
            st.codecpar.codec_id = AV_CODEC_ID_MP3;
            st.codecpar.sample_rate = 44100;
            st.codecpar.ch_layout.nb_channels = 2;
            st.codecpar.bit_rate = 128_000;
            st.codec_info_nb_frames = count;
        });
    }
    assert_eq!(av_find_best_stream(&mf, media_type::AUDIO, -1, -1), 1);

    // Equal multiframe/bitrate: the earlier stream wins (best_count >= count).
    let mut tie = AVFormatContext::new("t");
    for count in [10, 5] {
        add_stream(&mut tie, |st| {
            st.codecpar.codec_type = media_type::AUDIO;
            st.codecpar.codec_id = AV_CODEC_ID_MP3;
            st.codecpar.sample_rate = 44100;
            st.codecpar.ch_layout.nb_channels = 2;
            st.codecpar.bit_rate = 128_000;
            st.codec_info_nb_frames = count;
        });
    }
    assert_eq!(av_find_best_stream(&tie, media_type::AUDIO, -1, -1), 0);

    // Hearing/visual impaired streams lose the first disposition point.
    let mut imp = AVFormatContext::new("t");
    add_stream(&mut imp, |st| {
        st.codecpar.codec_type = media_type::AUDIO;
        st.codecpar.sample_rate = 44100;
        st.codecpar.ch_layout.nb_channels = 2;
        st.disposition = disposition::HEARING_IMPAIRED;
    });
    add_stream(&mut imp, |st| {
        st.codecpar.codec_type = media_type::AUDIO;
        st.codecpar.sample_rate = 44100;
        st.codecpar.ch_layout.nb_channels = 2;
    });
    assert_eq!(av_find_best_stream(&imp, media_type::AUDIO, -1, -1), 1);

    // related_stream restricts the search to that stream's program when
    // wanted_stream_nb < 0.
    let mut rel = AVFormatContext::new("t");
    for _ in 0..4 {
        add_stream(&mut rel, |st| {
            st.codecpar.codec_type = media_type::AUDIO;
            st.codecpar.codec_id = AV_CODEC_ID_MP3;
            st.codecpar.sample_rate = 44100;
            st.codecpar.ch_layout.nb_channels = 2;
        });
    }
    rel.streams[3].codecpar.bit_rate = 999_000;
    rel.programs.push(program_with(1, &[1, 3]));
    // Without the program, stream 3 wins on bitrate.
    assert_eq!(av_find_best_stream(&rel, media_type::AUDIO, -1, -1), 3);
    // With the program, only streams 1 and 3 are considered: 3 still wins.
    assert_eq!(av_find_best_stream(&rel, media_type::AUDIO, -1, 1), 3);
    rel.programs[0].stream_index = vec![1];
    // Now only stream 1 is considered.
    assert_eq!(av_find_best_stream(&rel, media_type::AUDIO, -1, 1), 1);
    // A non-negative wanted stream disables the program restriction.
    assert_eq!(av_find_best_stream(&rel, media_type::AUDIO, 0, 1), 0);
}

// ===========================================================================
// avformat.c: stream specifiers
// ===========================================================================

/// A context with one stream per media type plus program/group wiring.
fn specifier_ctx() -> AVFormatContext {
    let mut ctx = AVFormatContext::new("t");

    // 0: video h264, id 10, language=eng
    add_stream(&mut ctx, |st| {
        st.codecpar.codec_type = media_type::VIDEO;
        st.codecpar.codec_id = AV_CODEC_ID_H264;
        st.codecpar.width = 640;
        st.codecpar.height = 480;
        st.id = 10;
        st.metadata.push(("language".into(), "eng".into()));
    });
    // 1: audio aac, id 20, title=song
    add_stream(&mut ctx, |st| {
        st.codecpar.codec_type = media_type::AUDIO;
        st.codecpar.codec_id = AV_CODEC_ID_AAC;
        st.codecpar.sample_rate = 44100;
        st.codecpar.ch_layout.nb_channels = 2;
        st.codecpar.format = 1;
        st.id = 20;
        st.metadata.push(("title".into(), "song".into()));
    });
    // 2: video mjpeg, id 30, attached picture
    add_stream(&mut ctx, |st| {
        st.codecpar.codec_type = media_type::VIDEO;
        st.codecpar.codec_id = AV_CODEC_ID_MJPEG;
        st.id = 30;
        st.disposition = disposition::ATTACHED_PIC;
    });
    // 3: subtitle subrip, id 0
    add_stream(&mut ctx, |st| {
        st.codecpar.codec_type = media_type::SUBTITLE;
        st.codecpar.codec_id = AV_CODEC_ID_SUBRIP;
        st.id = 0;
    });
    // 4: data bin_data, id 5
    add_stream(&mut ctx, |st| {
        st.codecpar.codec_type = media_type::DATA;
        st.codecpar.codec_id = AV_CODEC_ID_BIN_DATA;
        st.id = 5;
    });
    // 5: attachment ttf, id 7
    add_stream(&mut ctx, |st| {
        st.codecpar.codec_type = media_type::ATTACHMENT;
        st.codecpar.codec_id = AV_CODEC_ID_TTF;
        st.id = 7;
    });
    // 6: audio aac, id 40, invalid sample rate
    add_stream(&mut ctx, |st| {
        st.codecpar.codec_type = media_type::AUDIO;
        st.codecpar.codec_id = AV_CODEC_ID_AAC;
        st.codecpar.format = 1;
        st.id = 40;
    });

    ctx.programs.push(program_with(3, &[0, 1]));
    ctx.programs.push(program_with(4, &[2]));

    let mut group = AVStreamGroup::default();
    group.id = 9;
    group.type_ = stream_group_params::TILE_GRID;
    group.entries = vec![
        AVStreamGroupEntry::Stream(0),
        AVStreamGroupEntry::StreamGroup(0),
        AVStreamGroupEntry::Stream(2),
    ];
    ctx.stream_groups.push(group);
    ctx
}

#[test]
fn match_stream_specifier_matches_c() {
    let mut ctx = specifier_ctx();

    // (stream index, specifier, expected)
    let cases: &[(usize, &str, i32)] = &[
        // type specifiers
        (0, "v", 1),
        (1, "v", 0),
        (2, "v", 1),
        (3, "v", 0),
        (2, "V", 0), // attached picture is excluded by 'V'
        (0, "V", 1),
        (1, "a", 1),
        (0, "a", 0),
        (5, "a", 0),
        // type:index
        (1, "a:0", 1),
        (0, "a:0", 0),
        (1, "a:1", 0),
        (6, "a:1", 1),
        (0, "v:0", 1),
        (2, "v:0", 0),
        (2, "v:1", 1),
        // bare index
        (0, "0", 1),
        (1, "0", 0),
        (2, "2", 1),
        // stream id
        (0, "#10", 1),
        (1, "#10", 0),
        (1, "#0x14", 1),
        (1, "#020", 0), // base 0: octal 020 == 16, not the stream id 20
        (1, "#024", 1), // octal 024 == 20
        (1, "i:20", 1),
        (3, "#0", 1),
        (3, "i:0", 1),
        (0, "i:10", 1),
        // metadata
        (0, "m:language", 1),
        (1, "m:language", 0),
        (0, "m:LANGUAGE:eng", 1),
        (0, "m:language:fra", 0),
        (1, "m:title:song", 1),
        (1, "m:title:SONG", 0), // value comparison is case sensitive
        (1, "m:ti", 0),         // no AV_DICT_IGNORE_SUFFIX
        (0, "m:l", 0),
        // program
        (0, "p:3", 1),
        (1, "p:3", 1),
        (2, "p:3", 0),
        (0, "p:0x3", 1),
        (2, "p:4", 1),
        (0, "p:4", 0),
        (0, "p:4:0", 0),
        (2, "p:4:0", 1),
        // stream group
        (0, "g:0", 1),
        (1, "g:0", 0),
        (0, "g:#9", 1),
        (2, "g:#9", 1),
        (2, "g:0:1", 1),
        (0, "g:0:1", 0),
        (2, "g:0:2", 0), // entry 1 is a stream group and is skipped, but index 2 exceeds
        (1, "g:1", averror(22)),
        (1, "v:g:1", 0), // match already failed: no range error
        // unusable streams
        (0, "u", 1),
        (1, "u", 1),
        (2, "u", 0), // video without dimensions
        (6, "u", 0), // audio without sample rate
        (3, "u", 1),
        (5, "u", 1),
        // malformed
        (0, "x", averror(22)),
        (0, "v:z", averror(22)),
        (0, "v:0x", averror(22)),
        (0, "#", averror(22)),
        (0, "#10x", averror(22)),
        (0, "p:", averror(22)),
        (0, "g:", averror(22)),
        // empty specifier matches everything
        (0, "", 1),
        (4, "", 1),
        // trailing colon is consumed and the loop ends
        (0, "v:", 1),
        (1, "v:", 0),
    ];

    for &(idx, spec, expected) in cases {
        let st = &ctx.streams[idx];
        assert_eq!(
            avformat_match_stream_specifier(&ctx, st, spec),
            expected,
            "stream {idx} specifier {spec:?}"
        );
    }

    // format == AV_PIX_FMT_NONE / AV_SAMPLE_FMT_NONE makes 'u' fail.
    ctx.streams[0].codecpar.format = AV_PIX_FMT_NONE;
    assert_eq!(
        avformat_match_stream_specifier(&ctx, &ctx.streams[0], "u"),
        0
    );
    ctx.streams[1].codecpar.format = AV_SAMPLE_FMT_NONE;
    assert_eq!(
        avformat_match_stream_specifier(&ctx, &ctx.streams[1], "u"),
        0
    );
}

// ===========================================================================
// avformat.c: aspect ratio / frame rate / time base
// ===========================================================================

#[test]
fn guess_sample_aspect_ratio_matches_c() {
    let mut st = AVStream::new(0);
    // No stream and no frame: undefined.
    assert_eq!(
        av_guess_sample_aspect_ratio(None, None),
        AVRational::new(0, 1)
    );

    st.sample_aspect_ratio = AVRational::new(4, 3);
    assert_eq!(
        av_guess_sample_aspect_ratio(Some(&st), None),
        AVRational::new(4, 3)
    );

    // Reduced with av_reduce.
    st.sample_aspect_ratio = AVRational::new(32, 18);
    assert_eq!(
        av_guess_sample_aspect_ratio(Some(&st), None),
        AVRational::new(16, 9)
    );

    // Stream SAR invalid -> codecpar SAR (no frame).
    st.sample_aspect_ratio = AVRational::new(0, 1);
    st.codecpar.sample_aspect_ratio = AVRational::new(16, 9);
    assert_eq!(
        av_guess_sample_aspect_ratio(Some(&st), None),
        AVRational::new(16, 9)
    );

    // A frame SAR overrides the codecpar fallback.
    assert_eq!(
        av_guess_sample_aspect_ratio(Some(&st), Some(AVRational::new(5, 4))),
        AVRational::new(5, 4)
    );

    // Negative stream SAR is rejected, falling back to the frame/codecpar.
    st.sample_aspect_ratio = AVRational::new(-4, 3);
    assert_eq!(
        av_guess_sample_aspect_ratio(Some(&st), None),
        AVRational::new(16, 9)
    );

    // Everything invalid -> undefined.
    st.codecpar.sample_aspect_ratio = AVRational::new(0, 0);
    assert_eq!(
        av_guess_sample_aspect_ratio(Some(&st), Some(AVRational::new(0, 0))),
        AVRational::new(0, 1)
    );

    // A valid stream SAR wins over the frame SAR.
    st.sample_aspect_ratio = AVRational::new(4, 3);
    assert_eq!(
        av_guess_sample_aspect_ratio(Some(&st), Some(AVRational::new(5, 4))),
        AVRational::new(4, 3)
    );
}

#[test]
fn guess_frame_rate_matches_c() {
    let mut st = AVStream::new(0);
    st.codecpar.codec_id = AV_CODEC_ID_MPEG2VIDEO; // has AV_CODEC_PROP_FIELDS

    st.r_frame_rate = AVRational::new(25, 1);
    assert_eq!(av_guess_frame_rate(&st), AVRational::new(25, 1));

    // avg < 70 and r > 210: prefer avg.
    st.r_frame_rate = AVRational::new(240, 1);
    st.avg_frame_rate = AVRational::new(25, 1);
    st.codec_framerate = AVRational::new(0, 1);
    assert_eq!(av_guess_frame_rate(&st), AVRational::new(25, 1));

    // avg < 70 but r <= 210: keep r.
    st.r_frame_rate = AVRational::new(25, 1);
    st.avg_frame_rate = AVRational::new(30, 1);
    assert_eq!(av_guess_frame_rate(&st), AVRational::new(25, 1));

    // FIELDS codec: codec framerate replaces r when it is much lower and
    // avg differs from r by more than 10%.
    st.codec_framerate = AVRational::new(12, 1);
    assert_eq!(av_guess_frame_rate(&st), AVRational::new(12, 1));

    // avg == r: no replacement.
    st.avg_frame_rate = AVRational::new(25, 1);
    assert_eq!(av_guess_frame_rate(&st), AVRational::new(25, 1));

    // codec framerate not lower enough (< 0.7 * r): no replacement.
    st.avg_frame_rate = AVRational::new(30, 1);
    st.codec_framerate = AVRational::new(20, 1);
    assert_eq!(av_guess_frame_rate(&st), AVRational::new(25, 1));

    // r == 0: any valid codec framerate is taken for a FIELDS codec.
    st.r_frame_rate = AVRational::new(0, 1);
    st.codec_framerate = AVRational::new(50, 1);
    assert_eq!(av_guess_frame_rate(&st), AVRational::new(50, 1));

    // Non-FIELDS codec: codec framerate is ignored.
    st.codecpar.codec_id = AV_CODEC_ID_MJPEG;
    st.r_frame_rate = AVRational::new(25, 1);
    st.avg_frame_rate = AVRational::new(30, 1);
    st.codec_framerate = AVRational::new(12, 1);
    assert_eq!(av_guess_frame_rate(&st), AVRational::new(25, 1));
}

#[test]
fn set_pts_info_matches_c() {
    let mut st = AVStream::new(0);
    assert_eq!(st.pts_wrap_bits, 33);

    avpriv_set_pts_info(&mut st, 31, 1, 48000);
    assert_eq!(st.time_base, AVRational::new(1, 48000));
    assert_eq!(st.pts_wrap_bits, 31);

    avpriv_set_pts_info(&mut st, 33, 90000, 1);
    assert_eq!(st.time_base, AVRational::new(90000, 1));
    assert_eq!(st.pts_wrap_bits, 33);

    // Reduced.
    avpriv_set_pts_info(&mut st, 40, 2, 4);
    assert_eq!(st.time_base, AVRational::new(1, 2));
    avpriv_set_pts_info(&mut st, 41, 1001, 30000);
    assert_eq!(st.time_base, AVRational::new(1001, 30000));

    // Invalid time bases are ignored (including pts_wrap_bits).
    avpriv_set_pts_info(&mut st, 45, 1, 0);
    assert_eq!(st.time_base, AVRational::new(1001, 30000));
    assert_eq!(st.pts_wrap_bits, 41);
    avpriv_set_pts_info(&mut st, 46, 0, 1);
    assert_eq!(st.time_base, AVRational::new(1001, 30000));
    assert_eq!(st.pts_wrap_bits, 41);

    // Too-large timebase: av_reduce bounds it to INT_MAX.
    let (num, den, _) = rustmpeg_util::av_reduce(i64::from(u32::MAX), 1, i64::from(i32::MAX));
    avpriv_set_pts_info(&mut st, 47, u32::MAX, 1);
    assert_eq!(st.time_base, AVRational::new(num, den));
    assert_eq!(st.pts_wrap_bits, 47);
}

// ===========================================================================
// avformat.c: misc helpers
// ===========================================================================

#[test]
fn is_intra_only_matches_c() {
    // Descriptor-driven; note PNG is reported non-intra-only upstream
    // because its descriptor lacks AV_CODEC_PROP_INTRA_ONLY.
    assert_eq!(ff_is_intra_only(AV_CODEC_ID_H264), 0);
    assert_eq!(ff_is_intra_only(AV_CODEC_ID_MJPEG), 1);
    assert_eq!(ff_is_intra_only(AV_CODEC_ID_PNG), 0);
    assert_eq!(ff_is_intra_only(AV_CODEC_ID_PCM_S16LE), 1);
    assert_eq!(ff_is_intra_only(AV_CODEC_ID_AAC), 0);
    assert_eq!(ff_is_intra_only(AV_CODEC_ID_MP3), 1);
    assert_eq!(ff_is_intra_only(AV_CODEC_ID_SUBRIP), 1);
    assert_eq!(ff_is_intra_only(AV_CODEC_ID_TTF), 1);
    assert_eq!(ff_is_intra_only(999_999), 0);
    assert_eq!(ff_is_intra_only(0), 0);
}

#[test]
fn copy_whiteblacklists_matches_c() {
    let mut src = AVFormatContext::new("src");
    src.codec_whitelist = Some("c".into());
    src.format_whitelist = Some("f".into());
    src.protocol_whitelist = Some("p".into());
    src.protocol_blacklist = Some("b".into());
    src.recursion_limit = 5;

    let mut dst = AVFormatContext::new("dst");
    assert_eq!(dst.recursion_limit, 10);
    assert_eq!(ff_copy_whiteblacklists(&mut dst, &src), 0);
    assert_eq!(dst.codec_whitelist.as_deref(), Some("c"));
    assert_eq!(dst.format_whitelist.as_deref(), Some("f"));
    assert_eq!(dst.protocol_whitelist.as_deref(), Some("p"));
    assert_eq!(dst.protocol_blacklist.as_deref(), Some("b"));
    assert_eq!(dst.recursion_limit, 4);

    // Exhausted recursion: the whitelists are copied first, then the
    // function fails with AVERROR_INVALIDDATA and leaves the limit alone.
    src.recursion_limit = 0;
    let mut dst2 = AVFormatContext::new("dst");
    assert_eq!(
        ff_copy_whiteblacklists(&mut dst2, &src),
        AVERROR_INVALIDDATA
    );
    assert_eq!(dst2.codec_whitelist.as_deref(), Some("c"));
    assert_eq!(dst2.recursion_limit, 10);

    // Limit 1 -> 0.
    src.recursion_limit = 1;
    let mut dst3 = AVFormatContext::new("dst");
    assert_eq!(ff_copy_whiteblacklists(&mut dst3, &src), 0);
    assert_eq!(dst3.recursion_limit, 0);

    // NULL source strings leave the destination untouched.
    let src_none = AVFormatContext::new("src");
    let mut dst4 = AVFormatContext::new("dst");
    assert_eq!(ff_copy_whiteblacklists(&mut dst4, &src_none), 0);
    assert!(dst4.codec_whitelist.is_none());
    assert_eq!(dst4.recursion_limit, 9);
}

#[test]
#[should_panic]
fn copy_whiteblacklists_asserts_empty_dst() {
    let src = AVFormatContext::new("src");
    let mut dst = AVFormatContext::new("dst");
    dst.codec_whitelist = Some("already".into());
    let _ = ff_copy_whiteblacklists(&mut dst, &src);
}

#[test]
fn format_set_url_matches_c() {
    let mut ctx = AVFormatContext::new("old");
    ff_format_set_url(&mut ctx, "new".to_string());
    assert_eq!(ctx.url, "new");
    ff_format_set_url(&mut ctx, String::new());
    assert_eq!(ctx.url, "");
}

// ===========================================================================
// avformat.c: stream cloning / removal / context freeing
// ===========================================================================

#[test]
fn stream_clone_matches_c() {
    let mut dst = AVFormatContext::new("dst");

    let mut src = AVStream::new(7);
    src.id = 42;
    src.time_base = AVRational::new(1, 1000);
    src.start_time = 5;
    src.duration = 50;
    src.nb_frames = 3;
    src.disposition = disposition::DEFAULT | disposition::FORCED;
    src.discard = discard::NONKEY;
    src.sample_aspect_ratio = AVRational::new(4, 3);
    src.avg_frame_rate = AVRational::new(30, 1);
    src.r_frame_rate = AVRational::new(25, 1);
    src.event_flags = 2;
    src.pts_wrap_bits = 40;
    src.metadata.push(("title".into(), "t".into()));
    src.codecpar.codec_type = media_type::AUDIO;
    src.codecpar.codec_id = AV_CODEC_ID_MP3;
    src.codecpar.sample_rate = 44100;
    src.codecpar.ch_layout.nb_channels = 2;
    src.codecpar.bit_rate = 128_000;
    let mut pic = av_packet_alloc();
    assert_eq!(av_new_packet(&mut pic, 4), 0);
    pic.make_writable().copy_from_slice(b"pic!");
    pic.pts = 9;
    src.attached_pic = Some(pic);

    let idx = ff_stream_clone(&mut dst, &src).expect("clone");
    assert_eq!(idx, 0);
    let st = &dst.streams[0];
    // The index is assigned by avformat_new_stream(), not copied.
    assert_eq!(st.index, 0);
    assert_eq!(st.id, 42);
    assert_eq!(st.time_base, AVRational::new(1, 1000));
    assert_eq!(st.start_time, 5);
    assert_eq!(st.duration, 50);
    assert_eq!(st.nb_frames, 3);
    assert_eq!(st.disposition, disposition::DEFAULT | disposition::FORCED);
    assert_eq!(st.discard, discard::NONKEY);
    assert_eq!(st.sample_aspect_ratio, AVRational::new(4, 3));
    assert_eq!(st.avg_frame_rate, AVRational::new(30, 1));
    assert_eq!(st.r_frame_rate, AVRational::new(25, 1));
    assert_eq!(st.event_flags, 2);
    assert_eq!(st.pts_wrap_bits, 40);
    assert_eq!(st.metadata, vec![("title".to_string(), "t".to_string())]);
    assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_MP3);
    assert_eq!(st.codecpar.sample_rate, 44100);
    assert_eq!(st.codecpar.ch_layout.nb_channels, 2);
    assert_eq!(st.codecpar.bit_rate, 128_000);

    // attached_pic is referenced, not copied: the buffer is shared.
    let dst_pic = st.attached_pic.as_ref().unwrap();
    assert_eq!(dst_pic.data(), b"pic!");
    assert_eq!(dst_pic.pts, 9);
    assert!(!dst_pic.buf.as_ref().unwrap().is_writable());

    // Copy-on-write: mutating the clone leaves the source intact.
    let dst_pic = dst.streams[0].attached_pic.as_mut().unwrap();
    dst_pic.make_writable()[0] = b'P';
    assert_eq!(
        dst.streams[0].attached_pic.as_ref().unwrap().data(),
        b"Pic!"
    );
    assert_eq!(src.attached_pic.as_ref().unwrap().data(), b"pic!");

    // ff_remove_stream() clears the stream and shrinks the array.
    let removed = ff_remove_stream(&mut dst, 0);
    assert!(removed.metadata.is_empty());
    assert_eq!(removed.codecpar.codec_id, 0);
    assert!(removed.attached_pic.is_none());
    assert!(dst.streams.is_empty());
}

#[test]
#[should_panic]
fn remove_stream_asserts_last() {
    let mut ctx = AVFormatContext::new("t");
    ctx.new_stream();
    ctx.new_stream();
    let _ = ff_remove_stream(&mut ctx, 0);
}

#[test]
#[should_panic]
fn remove_stream_asserts_nonempty() {
    let mut ctx = AVFormatContext::new("t");
    let _ = ff_remove_stream(&mut ctx, 0);
}

#[test]
fn free_stream_matches_c() {
    let mut st = AVStream::new(0);
    st.metadata.push(("k".into(), "v".into()));
    st.codecpar.codec_id = AV_CODEC_ID_MP3;
    st.attached_pic = Some(av_packet_alloc());
    ff_free_stream(&mut st);
    assert!(st.metadata.is_empty());
    assert_eq!(st.codecpar.codec_id, 0);
    assert!(st.attached_pic.is_none());
}

#[test]
fn free_stream_group_matches_c() {
    // Tile grid payload.
    let mut stg = AVStreamGroup::default();
    stg.entries.push(AVStreamGroupEntry::Stream(0));
    stg.coded_side_data.push((0, vec![1, 2]));
    stg.metadata.push(("k".into(), "v".into()));
    stg.priv_data = vec![9];
    stg.params = StreamGroupParams::TileGrid(AVStreamGroupTileGrid {
        nb_tiles: 1,
        offsets: vec![AVStreamGroupTileGridOffset {
            idx: 0,
            horizontal: 1,
            vertical: 2,
        }],
        coded_side_data: vec![(0, vec![3])],
        ..Default::default()
    });
    ff_free_stream_group(&mut stg);
    assert!(stg.entries.is_empty());
    assert!(stg.coded_side_data.is_empty());
    assert!(stg.metadata.is_empty());
    assert!(stg.priv_data.is_empty());
    assert!(matches!(stg.params, StreamGroupParams::None));

    // Other params variants are released too.
    for params in [
        StreamGroupParams::LayeredVideo(Default::default()),
        StreamGroupParams::Tref(Default::default()),
        StreamGroupParams::IamfAudioElement,
        StreamGroupParams::IamfMixPresentation,
        StreamGroupParams::None,
    ] {
        let mut stg = AVStreamGroup::default();
        stg.params = params;
        ff_free_stream_group(&mut stg);
        assert!(matches!(stg.params, StreamGroupParams::None));
    }
}

#[test]
fn remove_stream_group_matches_c() {
    let mut ctx = AVFormatContext::new("t");
    let mut group = AVStreamGroup::default();
    group.index = 0;
    group.type_ = stream_group_params::TREF;
    group.entries.push(AVStreamGroupEntry::StreamGroup(0));
    group.metadata.push(("k".into(), "v".into()));
    group.coded_side_data.push((0, vec![1]));
    group.priv_data = vec![2];
    group.params = StreamGroupParams::Tref(Default::default());
    ctx.stream_groups.push(group);

    let removed = ff_remove_stream_group(&mut ctx, 0);
    assert!(removed.entries.is_empty());
    assert!(removed.metadata.is_empty());
    assert!(removed.coded_side_data.is_empty());
    assert!(removed.priv_data.is_empty());
    assert!(matches!(removed.params, StreamGroupParams::None));
    assert!(ctx.stream_groups.is_empty());
}

#[test]
#[should_panic]
fn remove_stream_group_asserts_last() {
    let mut ctx = AVFormatContext::new("t");
    ctx.stream_groups.push(AVStreamGroup::default());
    ctx.stream_groups.push(AVStreamGroup::default());
    let _ = ff_remove_stream_group(&mut ctx, 0);
}

#[test]
fn flush_packet_queue_matches_c() {
    let mut ctx = AVFormatContext::new("t");
    let mut a = packet(b"a", 1, 0);
    let mut b = packet(b"b", 2, 0);
    let mut c = packet(b"c", 3, 0);
    assert_eq!(put(&mut ctx.packet_buffer, &mut a, 0), 0);
    assert_eq!(put(&mut ctx.parse_queue, &mut b, 0), 0);
    assert_eq!(put(&mut ctx.raw_packet_buffer, &mut c, 0), 0);
    ctx.raw_packet_buffer_size = 123;

    ff_flush_packet_queue(&mut ctx);
    assert!(ctx.packet_buffer.is_empty());
    assert!(ctx.parse_queue.is_empty());
    assert!(ctx.raw_packet_buffer.is_empty());
    assert_eq!(ctx.raw_packet_buffer_size, 0);
}

#[test]
fn free_context_matches_c() {
    let mut ctx = AVFormatContext::new("file://x");
    ctx.metadata = dict(&[("title", "t")]);
    ctx.id3v2_meta = dict(&[("id3", "m")]);
    ctx.pkt = Some(av_packet_alloc());
    ctx.parse_pkt = Some(av_packet_alloc());
    ctx.priv_data = vec![1, 2, 3];

    add_stream(&mut ctx, |st| {
        st.metadata.push(("language".into(), "eng".into()));
        st.codecpar.codec_id = AV_CODEC_ID_MP3;
        st.attached_pic = Some(av_packet_alloc());
    });

    ctx.chapters.push(AVChapter {
        id: 1,
        start: 0,
        end: 10,
        metadata: vec![("k".into(), "v".into())],
        ..Default::default()
    });

    let mut prog = program_with(3, &[0]);
    prog.metadata.push(("p".into(), "q".into()));
    ctx.programs.push(prog);

    let mut group = AVStreamGroup::default();
    group.type_ = stream_group_params::TILE_GRID;
    group.metadata.push(("g".into(), "h".into()));
    group.entries.push(AVStreamGroupEntry::Stream(0));
    group.coded_side_data.push((0, vec![1]));
    group.priv_data = vec![9];
    group.params = StreamGroupParams::TileGrid(AVStreamGroupTileGrid {
        nb_tiles: 1,
        offsets: vec![AVStreamGroupTileGridOffset::default()],
        ..Default::default()
    });
    ctx.stream_groups.push(group);

    let mut a = packet(b"a", 1, 0);
    let mut b = packet(b"b", 2, 0);
    let mut c = packet(b"c", 3, 0);
    assert_eq!(put(&mut ctx.packet_buffer, &mut a, 0), 0);
    assert_eq!(put(&mut ctx.parse_queue, &mut b, 0), 0);
    assert_eq!(put(&mut ctx.raw_packet_buffer, &mut c, 0), 0);
    ctx.raw_packet_buffer_size = 77;

    avformat_free_context(&mut ctx);

    assert!(ctx.streams.is_empty());
    assert!(ctx.programs.is_empty());
    assert!(ctx.chapters.is_empty());
    assert!(ctx.stream_groups.is_empty());
    assert!(ctx.metadata.is_none());
    assert!(ctx.id3v2_meta.is_none());
    assert!(ctx.pkt.is_none());
    assert!(ctx.parse_pkt.is_none());
    assert!(ctx.priv_data.is_empty());
    assert!(ctx.packet_buffer.is_empty());
    assert!(ctx.parse_queue.is_empty());
    assert!(ctx.raw_packet_buffer.is_empty());
    assert_eq!(ctx.raw_packet_buffer_size, 0);
    assert_eq!(ctx.url, "");
}

// ===========================================================================
// CLI oracle: avformat_match_stream_specifier() via ffprobe
// ===========================================================================

#[test]
fn oracle_cli_stream_specifier() {
    let (Some(ffmpeg), Some(ffprobe)) = (system_tool("ffmpeg"), system_tool("ffprobe")) else {
        eprintln!("ffmpeg/ffprobe not on PATH; skipping CLI oracle");
        return;
    };

    let dir = std::env::temp_dir().join(format!("rustmpeg_fmtcore4_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("spec.avi");

    let status = Command::new(&ffmpeg)
        .args([
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=1:size=32x32:rate=5",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=1",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=880:duration=1",
            "-map",
            "0:v",
            "-map",
            "1:a",
            "-map",
            "2:a",
            "-c:v",
            "mpeg4",
            "-c:a",
            "pcm_s16le",
        ])
        .arg(&file)
        .status();
    if !status.is_ok_and(|s| s.success()) {
        eprintln!("ffmpeg could not write the AVI test file; skipping");
        return;
    }

    // Rebuild the stream list from ffprobe (index + codec_type).
    let out = Command::new(&ffprobe)
        .args([
            "-v",
            "error",
            "-show_entries",
            "stream=index,codec_type",
            "-of",
            "compact=p=0:nk=0",
        ])
        .arg(&file)
        .output()
        .unwrap();
    let text = String::from_utf8_lossy(&out.stdout);
    let mut ctx = AVFormatContext::new("spec.avi");
    let mut count = 0;
    for line in text.lines() {
        let mut has_index = false;
        let mut codec_type = None;
        for field in line.split('|') {
            if let Some(v) = field.strip_prefix("index=") {
                has_index = v.parse::<i32>().is_ok();
            }
            if let Some(v) = field.strip_prefix("codec_type=") {
                codec_type = Some(v.to_string());
            }
        }
        if let (true, Some(t)) = (has_index, codec_type) {
            let ct = match t.as_str() {
                "video" => media_type::VIDEO,
                "audio" => media_type::AUDIO,
                "subtitle" => media_type::SUBTITLE,
                "data" => media_type::DATA,
                "attachment" => media_type::ATTACHMENT,
                _ => media_type::UNKNOWN,
            };
            ctx.new_stream().codecpar.codec_type = ct;
            count += 1;
        }
    }
    assert!(count >= 3, "expected at least 3 streams, got {count}");
    assert!(
        ctx.streams
            .iter()
            .filter(|st| st.codecpar.codec_type == media_type::AUDIO)
            .count()
            >= 2,
        "expected at least 2 audio streams"
    );

    for spec in ["v", "a", "a:0", "a:1", "a:2", "0", "v:0", "s"] {
        let out = Command::new(&ffprobe)
            .args([
                "-v",
                "error",
                "-select_streams",
                spec,
                "-show_entries",
                "stream=index",
                "-of",
                "csv=p=0",
            ])
            .arg(&file)
            .output()
            .unwrap();
        let mut expected: Vec<i32> = String::from_utf8_lossy(&out.stdout)
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| l.trim().parse::<i32>().unwrap())
            .collect();
        expected.sort_unstable();

        let mut ours: Vec<i32> = ctx
            .streams
            .iter()
            .filter(|st| avformat_match_stream_specifier(&ctx, st, spec) > 0)
            .map(|st| st.index)
            .collect();
        ours.sort_unstable();

        assert_eq!(ours, expected, "stream specifier {spec:?}");
    }

    let _ = std::fs::remove_dir_all(&dir);
}
