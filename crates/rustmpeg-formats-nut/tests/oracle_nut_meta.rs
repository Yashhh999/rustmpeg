//! Oracle tests for NUT stream/chapter metadata, subtitle streams, empty
//! (header-only) files and the SM_DATA side-data type mapping against
//! fixtures produced by FFmpeg 9.1.
//!
//! Fixture generation (system FFmpeg 9.1 on PATH, from the existing
//! `av.nut` fixture unless noted):
//!
//! ```text
//! ; ffmetadata for meta_src.nut: title/artist + two chapters (1/1000 s)
//! ffmpeg -i av.nut -i meta.txt -map 0 -map_metadata 1 -map_chapters 1 \
//!        -c copy -disposition:v default -metadata:s:a language=eng \
//!        -f nut meta_src.nut
//! ffmpeg -i meta_src.nut -map 0 -c copy -fflags +bitexact -f nut meta_ref.nut
//!
//! ffmpeg -i av.nut -i sub.srt -map 0 -map 1 -c copy -c:s text \
//!        -f nut subs_src.nut
//! ffmpeg -i subs_src.nut -map 0 -c copy -fflags +bitexact -f nut subs_ref.nut
//!
//! # ctime_src.nut is an FFmpeg NUT with its global creation_time value
//! # binary-patched (same length, CRC fixed) to "2020-01-02 03:04:05.000000Z";
//! # the muxer must canonicalise it to "2020-01-02T03:04:05.000000Z".
//! ffmpeg -i ctime_src.nut -map 0 -map_metadata 0 -c copy -fflags +bitexact \
//!        -f nut ctime_ref.nut
//!
//! ffmpeg -f lavfi -i "sine=frequency=440:sample_rate=44100" -c:a pcm_s16le \
//!        -t 0 -fflags +bitexact -f nut empty.nut   # 208-byte header-only file
//! ```
//!
//! `meta_ref.nut` and `subs_ref.nut` must be reproduced byte-identically by
//! demuxing the `*_src` fixture and muxing it back; `empty.nut` by muxing a
//! single PCM stream with no packets.

use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::AVFormatContext;
use rustmpeg_format_core::context::{InputFormat, OutputFormat};
use rustmpeg_formats_nut::nut;
use rustmpeg_formats_nut::nutdec::NutDemuxer;
use rustmpeg_formats_nut::nutenc::NutMuxer;
use rustmpeg_util::{AVERROR_EOF, AVPacket, AVRational};

const META_SRC: &[u8] = include_bytes!("fixtures/meta_src.nut");
const META_REF: &[u8] = include_bytes!("fixtures/meta_ref.nut");
const SUBS_SRC: &[u8] = include_bytes!("fixtures/subs_src.nut");
const SUBS_REF: &[u8] = include_bytes!("fixtures/subs_ref.nut");
const CTIME_SRC: &[u8] = include_bytes!("fixtures/ctime_src.nut");
const CTIME_REF: &[u8] = include_bytes!("fixtures/ctime_ref.nut");
const EMPTY: &[u8] = include_bytes!("fixtures/empty.nut");

const COMPLIANCE_EXPERIMENTAL: i32 = -2;

fn demux_all(bytes: &[u8]) -> (AVFormatContext, NutDemuxer, Vec<AVPacket>) {
    let mut d = NutDemuxer::new();
    let mut ctx = AVFormatContext::new("in.nut");
    let mut io = MemoryIo::from_slice(bytes);
    d.read_header(&mut ctx, &mut io).expect("read_header");
    let mut pkts = Vec::new();
    loop {
        match d.read_packet(&mut ctx, &mut io) {
            Ok(p) => pkts.push(p),
            Err(e) if e == AVERROR_EOF => break,
            Err(e) => panic!("read_packet error {e}"),
        }
    }
    (ctx, d, pkts)
}

/// Demux `input`, then mux it back like the reference runs (chapters and
/// metadata included, `encoder` global entry dropped by `-fflags +bitexact`).
fn remux(input: &[u8], bit_rates: &[i64]) -> Vec<u8> {
    let (in_ctx, demux, pkts) = demux_all(input);
    let mut out_ctx = AVFormatContext::new("out.nut");
    for (i, st) in in_ctx.streams.iter().enumerate() {
        let mut st = st.clone();
        st.codecpar.bit_rate = bit_rates[i];
        if st.codecpar.block_align == 0 {
            st.codecpar.block_align = st.codecpar.ch_layout.nb_channels
                * rustmpeg_formats_nut::codec_utils::av_get_bits_per_sample(st.codecpar.codec_id)
                >> 3;
        }
        out_ctx.streams.push(st);
    }
    let mut mux = NutMuxer::new();
    let mut meta = demux.metadata.clone();
    meta.retain(|(k, _)| k != "encoder" && !k.starts_with("encoder-"));
    mux.set_metadata(meta);
    for ch in demux.chapters.clone() {
        mux.add_chapter(ch);
    }
    let mut out = MemoryIo::new_writable();
    mux.write_header(&mut out_ctx, &mut out).unwrap();
    for p in &pkts {
        mux.write_packet(&mut out_ctx, &mut out, p).unwrap();
    }
    mux.write_trailer(&mut out_ctx, &mut out).unwrap();
    out.into_bytes()
}

fn assert_same_bytes(got: &[u8], want: &[u8], label: &str) {
    if got != want {
        let off = got
            .iter()
            .zip(want)
            .position(|(a, b)| a != b)
            .unwrap_or(got.len().min(want.len()));
        let lo = off.saturating_sub(16);
        let hi = (off + 16).min(want.len());
        panic!(
            "{label} differs at byte {off} (len {} vs {})\n got: {:02x?}\nwant: {:02x?}",
            got.len(),
            want.len(),
            &got[lo..hi.min(got.len())],
            &want[lo..hi]
        );
    }
}

fn pcm_ctx() -> AVFormatContext {
    let mut ctx = AVFormatContext::new("o.nut");
    let st = ctx.new_stream();
    st.codecpar.codec_type = 1; // audio
    st.codecpar.codec_id = 278; // pcm_s16le
    st.codecpar.codec_tag = u32::from_le_bytes([b'P', b'S', b'D', 16]);
    st.codecpar.sample_rate = 44100;
    st.codecpar.ch_layout.nb_channels = 1;
    st.codecpar.block_align = 2;
    st.codecpar.bit_rate = 705_600;
    ctx
}

// ---------------------------------------------------------------------------
// Chapters + stream metadata (disposition, language, r_frame_rate)
// ---------------------------------------------------------------------------

#[test]
fn chapters_and_stream_metadata_demuxed() {
    let (ctx, d, pkts) = demux_all(META_REF);
    assert_eq!(ctx.streams.len(), 2);
    assert_eq!(pkts.len(), 13);

    // The video stream carries the default disposition; the NUT info packet
    // stores it as "Disposition"/"default" and decode_info_header maps it
    // back through ff_nut_dispositions.
    assert_ne!(
        ctx.streams[0].disposition & rustmpeg_format_core::context::disposition::DEFAULT,
        0
    );
    assert_eq!(
        ctx.streams[1].metadata,
        vec![
            ("encoder".to_string(), "Lavc63.24.100 mp2".to_string()),
            ("language".to_string(), "eng".to_string())
        ]
    );
    // nutdec sets AVSTREAM_EVENT_FLAG_METADATA_UPDATED alongside stream metadata.
    assert_ne!(
        ctx.streams[1].event_flags
            & rustmpeg_formats_nut::nut::AVSTREAM_EVENT_FLAG_METADATA_UPDATED,
        0
    );

    // Global metadata went through ff_nut_metadata_conv twice (mux
    // generic->native "artist"->"Author", demux native->generic).
    assert_eq!(
        d.metadata,
        vec![
            ("title".to_string(), "Chaptered".to_string()),
            ("artist".to_string(), "Alice".to_string())
        ]
    );

    assert_eq!(d.chapters.len(), 2);
    assert_eq!(d.chapters[0].id, 1);
    assert_eq!(d.chapters[0].time_base, AVRational::new(1, 1000));
    assert_eq!((d.chapters[0].start, d.chapters[0].end), (0, 100));
    assert_eq!(
        d.chapters[0].metadata,
        vec![("title".to_string(), "Intro".to_string())]
    );
    assert_eq!(d.chapters[1].id, 2);
    assert_eq!((d.chapters[1].start, d.chapters[1].end), (100, 183));
    assert_eq!(
        d.chapters[1].metadata,
        vec![("title".to_string(), "Main".to_string())]
    );
}

#[test]
fn chapters_and_stream_metadata_remux_byte_identical() {
    assert_same_bytes(&remux(META_SRC, &[0, 384_000]), META_REF, "meta");
}

// ---------------------------------------------------------------------------
// Subtitle streams (class 2)
// ---------------------------------------------------------------------------

#[test]
fn subtitle_stream_demuxed() {
    let (ctx, _, pkts) = demux_all(SUBS_REF);
    assert_eq!(ctx.streams.len(), 3);
    let st = &ctx.streams[2];
    assert_eq!(
        st.codecpar.codec_type,
        rustmpeg_codec_core::codec_id::AVMEDIA_TYPE_SUBTITLE
    );
    assert_eq!(
        st.codecpar.codec_id,
        rustmpeg_codec_core::codec_id::AV_CODEC_ID_TEXT
    );
    assert_eq!(st.codecpar.codec_tag, u32::from_le_bytes(*b"UTF8"));
    assert_eq!(st.time_base, AVRational::new(1, 1_000_000));
    assert!(pkts.iter().any(|p| p.stream_index == 2));
}

#[test]
fn subtitle_stream_remux_byte_identical() {
    assert_same_bytes(&remux(SUBS_SRC, &[0, 384_000, 0]), SUBS_REF, "subs");
}

// ---------------------------------------------------------------------------
// creation_time standardization (ff_standardize_creation_time)
// ---------------------------------------------------------------------------

#[test]
fn creation_time_is_standardized_byte_identical() {
    // ctime_src stores "2020-01-02 03:04:05.000000Z"; the muxer rewrites it
    // as "2020-01-02T03:04:05.000000Z" before writing the info packet.
    assert_same_bytes(&remux(CTIME_SRC, &[0, 384_000]), CTIME_REF, "ctime");
}

#[test]
fn creation_time_bad_value_is_kept() {
    let mut ctx = pcm_ctx();
    let mut mux = NutMuxer::new();
    mux.set_metadata(vec![(
        "creation_time".to_string(),
        "not a timestamp".to_string(),
    )]);
    let mut out = MemoryIo::new_writable();
    mux.write_header(&mut ctx, &mut out).unwrap();
    mux.write_trailer(&mut ctx, &mut out).unwrap();
    let bytes = out.into_bytes();
    assert!(
        bytes
            .windows("not a timestamp".len())
            .any(|w| w == b"not a timestamp"),
        "unparseable creation_time must be written unchanged"
    );
}

// ---------------------------------------------------------------------------
// Header-only output (no packets, no index)
// ---------------------------------------------------------------------------

#[test]
fn empty_file_mux_byte_identical() {
    let mut ctx = pcm_ctx();
    ctx.streams[0].metadata = vec![("encoder".to_string(), "Lavc pcm_s16le".to_string())];
    let mut mux = NutMuxer::new();
    let mut out = MemoryIo::new_writable();
    mux.write_header(&mut ctx, &mut out).unwrap();
    mux.write_trailer(&mut ctx, &mut out).unwrap();
    assert_same_bytes(&out.into_bytes(), EMPTY, "empty");
}

// ---------------------------------------------------------------------------
// SM_DATA side-data type mapping
// ---------------------------------------------------------------------------

#[test]
fn sm_data_unmapped_side_data_types_are_skipped() {
    let mut ctx = pcm_ctx();
    let mut mux = NutMuxer::new();
    mux.set_flags(nut::NUT_PIPE);
    mux.set_strict_std_compliance(COMPLIANCE_EXPERIMENTAL);
    let mut out = MemoryIo::new_writable();
    mux.write_header(&mut ctx, &mut out).unwrap();

    let mut pkt = AVPacket::new(&[0u8; 8]);
    pkt.stream_index = 0;
    pkt.pts = 0;
    pkt.dts = 0;
    pkt.flags = rustmpeg_util::pkt_flag::KEY;
    // QUALITY_STATS and the IAMF side-data types have no NUT mapping
    // (upstream `break`s instead of storing them as user data) ...
    pkt.side_data
        .push((nut::side_data::QUALITY_STATS, vec![1, 2, 3]));
    pkt.side_data
        .push((nut::side_data::IAMF_MIX_GAIN_PARAM, vec![4, 5]));
    // ... while METADATA_UPDATE is stored in the meta SM_DATA section.
    pkt.side_data
        .push((nut::side_data::METADATA_UPDATE, b"k\0v\0".to_vec()));
    mux.write_packet(&mut ctx, &mut out, &pkt).unwrap();
    mux.write_trailer(&mut ctx, &mut out).unwrap();
    let bytes = out.into_bytes();

    assert!(
        !bytes.windows(8).any(|w| w == b"UserData"),
        "unmapped side data must not be stored as user data"
    );
    let mut entry = Vec::new();
    nut::put_v(&mut entry, 1); // meta SM_DATA count
    nut::put_str(&mut entry, "k");
    nut::put_s(&mut entry, -1);
    nut::put_str(&mut entry, "v");
    assert!(
        bytes.windows(entry.len()).any(|w| w == entry),
        "metadata update entry missing from the frame header"
    );

    // The demuxer rebuilds no side data from those entries.
    let (_, _, pkts) = demux_all(&bytes);
    assert_eq!(pkts.len(), 1);
    assert!(pkts[0].side_data.is_empty());
}

#[test]
fn sm_data_quality_stats_alone_writes_no_user_data() {
    let mut ctx = pcm_ctx();
    let mut mux = NutMuxer::new();
    mux.set_flags(nut::NUT_PIPE);
    mux.set_strict_std_compliance(COMPLIANCE_EXPERIMENTAL);
    let mut out = MemoryIo::new_writable();
    mux.write_header(&mut ctx, &mut out).unwrap();
    let mut pkt = AVPacket::new(&[0u8; 8]);
    pkt.stream_index = 0;
    pkt.pts = 0;
    pkt.dts = 0;
    pkt.flags = rustmpeg_util::pkt_flag::KEY;
    pkt.side_data
        .push((nut::side_data::QUALITY_STATS, vec![9, 9, 9, 9]));
    mux.write_packet(&mut ctx, &mut out, &pkt).unwrap();
    mux.write_trailer(&mut ctx, &mut out).unwrap();
    assert!(!out.into_bytes().windows(8).any(|w| w == b"UserData"));
}
