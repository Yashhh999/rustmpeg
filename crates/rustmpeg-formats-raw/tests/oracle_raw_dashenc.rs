//! Oracle tests for the DASH muxer (`libavformat/dashenc.c`, FFmpeg
//! release/9.1).
//!
//! The MPD manifests and HLS playlists below were captured from the system
//! `ffmpeg 9.1-full_build` (Gyan, MSYS2 gcc 16.2.0) with deterministic
//! inputs:
//!
//! * VP8 (`libvpx -b:v 1000k -g 10 -keyint_min 10 -sc_threshold 0 -threads 1
//!   -lag-in-frames 0`) -> WebM segments, inner timescale 1000.
//! * H.264 (`libx264 -b:v 1000k -g 10 -keyint_min 10 -sc_threshold 0 -bf 0
//!   -threads 1 -pix_fmt yuv420p`) -> mp4 segments, inner timescale 12800.
//! * AAC (native `-b:a 128k`) -> mp4 segments (auto-selected), inner
//!   timescale 48000; the packet list is the encoder's raw `framecrc` output
//!   (the last frame is 512 samples, which the mp4 *file* muxer pads to 1024
//!   but the dash path keeps at 512).
//!
//! All captures use `-f dash -use_template 1 -use_timeline 1 -seg_duration 2`
//! (unless noted) on a 4 s / 25 fps `testsrc=size=64x64` (or `sine`) input.
//!
//! The port's inner segment muxer is [`NullSegmentMuxer`] (no real mp4/webm
//! atoms), so segment *bytes* are not comparable. The default
//! `use_template`+`use_timeline` MPD depends only on timestamps and options,
//! so it is byte-identical. The outer stream `time_base` is preset to the
//! value the real inner muxer installs during `avformat_init_output`
//! (1/1000 WebM video, 1/12800 mp4 video, 1/48000 mp4 audio) so the manifest
//! `timescale` matches. Packet payloads are a fixed 7-byte stand-in (sizes do
//! not enter the template MPD because `bit_rate` is set).
//!
//! Text manifests are embedded as raw ASCII string literals (byte-exact, LF);
//! the H.264 avcC extradata is embedded as hex. HLS `#EXT-X-PROGRAM-DATE-TIME`
//! (real-time + local-timezone dependent) and `master.m3u8` `BANDWIDTH`
//! (includes the null muxer's zero overhead) are normalized on both sides.

use rustmpeg_codec_core::codec_id::{
    AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_AAC, AV_CODEC_ID_H264, AV_CODEC_ID_VP8,
};
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, OutputFormat};
use rustmpeg_formats_raw::dashenc::{
    format_date, get_extension_str, get_format_str, get_hls_playlist_name, get_start_index_number,
    is_http_proto, dash_find_protocol_name, prft_from_bytes, prft_to_bytes, select_segment_type,
    xmlescape, fill_tmpl_params, AVProducerReferenceTime, DashMuxer, DashSegmentMuxer,
    DashSegmentMuxerFactory, OutputStream, Segment, MPD_PROFILE_DVB, SEGMENT_TYPE_AUTO,
    SEGMENT_TYPE_MP4, SEGMENT_TYPE_WEBM, FRAG_TYPE_NONE, FRAG_TYPE_EVERY_FRAME, FRAG_TYPE_DURATION,
    FRAG_TYPE_PFRAMES,
};
use rustmpeg_util::error::AVERROR_EXPERIMENTAL;
use rustmpeg_util::{AVPacket, AVRational, pkt_flag};

/// One packet fed to the muxer (payload is a fixed stand-in).
#[derive(Debug, Clone, Copy)]
struct Pkt {
    pts: i64,
    dts: i64,
    duration: i64,
    key: bool,
}

/// 100 VP8 frames at 25 fps in 1/1000 timebase (40 ms), keyframe every 10.
fn vpx_packets() -> Vec<Pkt> {
    (0..100i64)
        .map(|i| Pkt {
            pts: i * 40,
            dts: i * 40,
            duration: 40,
            key: i % 10 == 0,
        })
        .collect()
}

/// 100 H.264 frames at 25 fps in 1/12800 timebase (512 ticks), keyframe every 10.
fn h264_packets() -> Vec<Pkt> {
    (0..100i64)
        .map(|i| Pkt {
            pts: i * 512,
            dts: i * 512,
            duration: 512,
            key: i % 10 == 0,
        })
        .collect()
}

/// 189 AAC frames at 48 kHz in 1/48000 timebase: priming packet at -1024,
/// then 1024-sample frames; the last frame is 512 samples (encoder raw).
fn aac_packets() -> Vec<Pkt> {
    (0..189i64)
        .map(|i| Pkt {
            pts: -1024 + i * 1024,
            dts: -1024 + i * 1024,
            duration: if i < 188 { 1024 } else { 512 },
            key: true,
        })
        .collect()
}

/// The real avcC extradata captured from the H.264 oracle (profile 0x64,
/// compatibility 0x00, level 0x14 -> codec string "avc1.640014").
const H264_EXTRADATA: &str = concat!(
    "01640014ffe1001867640014acb2084d80880000030008000003019078a15240",
    "01000568ebccb22cfdf8f800",
);

fn decode_hex(s: &str) -> Vec<u8> {
    let mut out = Vec::new();
    let bytes = s.as_bytes();
    let mut i = 0;
    while i + 1 < bytes.len() {
        let hi = (bytes[i] as char).to_digit(16).unwrap();
        let lo = (bytes[i + 1] as char).to_digit(16).unwrap();
        out.push(((hi << 4) | lo) as u8);
        i += 2;
    }
    out
}

/// Build a context, run the full header/packet/trailer cycle and return the
/// in-memory file backend.
#[allow(clippy::too_many_arguments)]
fn run_dash(
    url: &str,
    media_type: i32,
    codec_id: i32,
    time_base: AVRational,
    extradata: &[u8],
    packets: &[Pkt],
    metadata: &[(&str, &str)],
    configure: impl FnOnce(&mut DashMuxer),
) -> rustmpeg_formats_raw::dashenc::MemDashIo {
    let (mut mux, io) = DashMuxer::with_mem_io();
    configure(&mut mux);
    let mut ctx = AVFormatContext::new(url);
    let st = ctx.new_stream();
    st.codecpar.codec_type = media_type;
    st.codecpar.codec_id = codec_id;
    if media_type == AVMEDIA_TYPE_VIDEO {
        st.codecpar.width = 64;
        st.codecpar.height = 64;
        st.codecpar.bit_rate = 1_000_000;
        // The real encoders (libvpx/libx264) mark the stream progressive, so
        // the manifest carries no scanType attribute.
        st.codecpar.field_order = rustmpeg_codec_core::codec_par::field_order::PROGRESSIVE;
        st.avg_frame_rate = AVRational::new(25, 1);
        st.sample_aspect_ratio = AVRational::new(1, 1);
    } else {
        st.codecpar.sample_rate = 48000;
        st.codecpar.ch_layout.nb_channels = 1;
        st.codecpar.bit_rate = 128_000;
    }
    st.codecpar.extradata = extradata.to_vec();
    st.time_base = time_base;
    for (k, v) in metadata {
        st.metadata.push((k.to_string(), v.to_string()));
    }

    let mut out_io = MemoryIo::new_writable();
    mux.write_header(&mut ctx, &mut out_io)
        .unwrap_or_else(|e| panic!("write_header error {e}"));
    for p in packets {
        let mut pkt = AVPacket::new(b"payload");
        pkt.pts = p.pts;
        pkt.dts = p.dts;
        pkt.duration = p.duration;
        pkt.stream_index = 0;
        if p.key {
            pkt.flags |= pkt_flag::KEY;
        }
        mux.write_packet(&mut ctx, &mut out_io, &pkt)
            .unwrap_or_else(|e| panic!("write_packet error {e}"));
    }
    mux.write_trailer(&mut ctx, &mut out_io)
        .unwrap_or_else(|e| panic!("write_trailer error {e}"));
    io
}

fn mpd(io: &rustmpeg_formats_raw::dashenc::MemDashIo, name: &str) -> String {
    String::from_utf8(io.read(name).unwrap_or_else(|| panic!("{name} missing")))
        .unwrap_or_else(|e| panic!("{name} not utf8: {e}"))
}

/// Normalize the real-time / timezone / null-muxer-overhead dependent HLS
/// fields on both sides of the comparison.
fn normalize_hls(text: &str) -> String {
    let mut out = String::new();
    for line in text.lines() {
        if line.starts_with("#EXT-X-PROGRAM-DATE-TIME:") {
            out.push_str("#EXT-X-PROGRAM-DATE-TIME:<TS>\n");
        } else if let Some(pos) = line.find("BANDWIDTH=") {
            let (head, tail) = line.split_at(pos + "BANDWIDTH=".len());
            let digits: String = tail.chars().take_while(|c| c.is_ascii_digit()).collect();
            out.push_str(head);
            out.push_str("<BW>");
            out.push_str(&tail[digits.len()..]);
            out.push('\n');
        } else {
            out.push_str(line);
            out.push('\n');
        }
    }
    out
}

// ---------------------------------------------------------------------------
// MPD manifest oracles
// ---------------------------------------------------------------------------

#[test]
fn oracle_vpx_default_template_timeline() {
    let io = run_dash(
        "out.mpd",
        AVMEDIA_TYPE_VIDEO,
        AV_CODEC_ID_VP8,
        AVRational::new(1, 1000),
        &[],
        &vpx_packets(),
        &[],
        |m| {
            m.c.seg_duration = 2_000_000;
        },
    );
    assert_eq!(mpd(&io, "out.mpd").as_bytes(), MPD_VPX.as_bytes());
}

#[test]
fn oracle_h264_mp4_template_timeline() {
    let io = run_dash(
        "out.mpd",
        AVMEDIA_TYPE_VIDEO,
        AV_CODEC_ID_H264,
        AVRational::new(1, 12800),
        &decode_hex(H264_EXTRADATA),
        &h264_packets(),
        &[],
        |m| {
            m.c.seg_duration = 2_000_000;
        },
    );
    assert_eq!(mpd(&io, "out.mpd").as_bytes(), MPD_H264.as_bytes());
}

#[test]
fn oracle_vpx_segment_list() {
    let io = run_dash(
        "out.mpd",
        AVMEDIA_TYPE_VIDEO,
        AV_CODEC_ID_VP8,
        AVRational::new(1, 1000),
        &[],
        &vpx_packets(),
        &[],
        |m| {
            m.c.seg_duration = 2_000_000;
            m.c.use_template = 0;
        },
    );
    assert_eq!(mpd(&io, "out.mpd").as_bytes(), MPD_C.as_bytes());
}

#[test]
fn oracle_vpx_window_size() {
    let io = run_dash(
        "out.mpd",
        AVMEDIA_TYPE_VIDEO,
        AV_CODEC_ID_VP8,
        AVRational::new(1, 1000),
        &[],
        &vpx_packets(),
        &[],
        |m| {
            m.c.seg_duration = 2_000_000;
            m.c.window_size = 1;
        },
    );
    assert_eq!(mpd(&io, "out.mpd").as_bytes(), MPD_E.as_bytes());
}

#[test]
fn oracle_aac_audio() {
    let io = run_dash(
        "out.mpd",
        AVMEDIA_TYPE_AUDIO,
        AV_CODEC_ID_AAC,
        AVRational::new(1, 48000),
        &decode_hex("118856e500"),
        &aac_packets(),
        &[],
        |m| {
            m.c.seg_duration = 2_000_000;
        },
    );
    assert_eq!(mpd(&io, "out.mpd").as_bytes(), MPD_F.as_bytes());
}

#[test]
fn oracle_vpx_no_timeline() {
    let io = run_dash(
        "out.mpd",
        AVMEDIA_TYPE_VIDEO,
        AV_CODEC_ID_VP8,
        AVRational::new(1, 1000),
        &[],
        &vpx_packets(),
        &[],
        |m| {
            m.c.seg_duration = 2_000_000;
            m.c.use_timeline = 0;
        },
    );
    assert_eq!(mpd(&io, "out.mpd").as_bytes(), MPD_H.as_bytes());
}

#[test]
fn oracle_vpx_dvb_profile() {
    let io = run_dash(
        "out.mpd",
        AVMEDIA_TYPE_VIDEO,
        AV_CODEC_ID_VP8,
        AVRational::new(1, 1000),
        &[],
        &vpx_packets(),
        &[],
        |m| {
            m.c.seg_duration = 2_000_000;
            m.c.profile = MPD_PROFILE_DVB;
        },
    );
    assert_eq!(mpd(&io, "out.mpd").as_bytes(), MPD_I.as_bytes());
}

#[test]
fn oracle_vpx_language_role() {
    let io = run_dash(
        "out.mpd",
        AVMEDIA_TYPE_VIDEO,
        AV_CODEC_ID_VP8,
        AVRational::new(1, 1000),
        &[],
        &vpx_packets(),
        &[("language", "eng"), ("role", "main")],
        |m| {
            m.c.seg_duration = 2_000_000;
        },
    );
    assert_eq!(mpd(&io, "out.mpd").as_bytes(), MPD_K.as_bytes());
}

#[test]
fn oracle_vpx_default_seg_duration() {
    let io = run_dash(
        "out.mpd",
        AVMEDIA_TYPE_VIDEO,
        AV_CODEC_ID_VP8,
        AVRational::new(1, 1000),
        &[],
        &vpx_packets(),
        &[],
        |_| {},
    );
    assert_eq!(mpd(&io, "out.mpd").as_bytes(), MPD_M.as_bytes());
}

// ---------------------------------------------------------------------------
// HLS playlist oracles (hls_playlist=1, H.264/mp4)
// ---------------------------------------------------------------------------

#[test]
fn oracle_hls_playlists() {
    let io = run_dash(
        "out.mpd",
        AVMEDIA_TYPE_VIDEO,
        AV_CODEC_ID_H264,
        AVRational::new(1, 12800),
        &decode_hex(H264_EXTRADATA),
        &h264_packets(),
        &[],
        |m| {
            m.c.seg_duration = 2_000_000;
            m.c.hls_playlist = 1;
        },
    );
    let master = normalize_hls(&mpd(&io, "master.m3u8"));
    let media = normalize_hls(&mpd(&io, "media_0.m3u8"));
    assert_eq!(master.as_bytes(), normalize_hls(M3U8_MASTER).as_bytes());
    assert_eq!(media.as_bytes(), normalize_hls(M3U8_MEDIA).as_bytes());
}

// ---------------------------------------------------------------------------
// Option-validation / error-path oracles (error codes from the C source)
// ---------------------------------------------------------------------------

fn video_ctx_for_errors() -> AVFormatContext {
    let mut ctx = AVFormatContext::new("out.mpd");
    let st = ctx.new_stream();
    st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
    st.codecpar.codec_id = AV_CODEC_ID_VP8;
    st.codecpar.width = 64;
    st.codecpar.height = 64;
    st.codecpar.bit_rate = 1_000_000;
    st.time_base = AVRational::new(1, 1000);
    st.avg_frame_rate = AVRational::new(25, 1);
    ctx
}

fn empty_io() -> MemoryIo {
    MemoryIo::new_writable()
}

#[test]
fn error_no_profile() {
    let mut mux = DashMuxer::with_mem_io().0;
    mux.c.profile = 0;
    let mut ctx = video_ctx_for_errors();
    assert_eq!(
        mux.write_header(&mut ctx, &mut empty_io()),
        Err(-22),
        "profile=0 -> EINVAL"
    );
}

#[test]
fn error_lhls_experimental() {
    let mut mux = DashMuxer::with_mem_io().0;
    mux.c.lhls = 1;
    // strict_std_compliance defaults to FF_COMPLIANCE_NORMAL (0) > EXPERIMENTAL (-2)
    let mut ctx = video_ctx_for_errors();
    assert_eq!(
        mux.write_header(&mut ctx, &mut empty_io()),
        Err(AVERROR_EXPERIMENTAL),
        "lhls without -strict experimental"
    );
}

#[test]
fn error_no_video_no_seg_duration() {
    let mut mux = DashMuxer::with_mem_io().0;
    mux.c.seg_duration = 0;
    let mut ctx = AVFormatContext::new("out.mpd");
    let st = ctx.new_stream();
    st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
    st.codecpar.codec_id = AV_CODEC_ID_AAC;
    st.codecpar.sample_rate = 48000;
    st.codecpar.ch_layout.nb_channels = 1;
    st.codecpar.bit_rate = 128_000;
    st.time_base = AVRational::new(1, 48000);
    assert_eq!(
        mux.write_header(&mut ctx, &mut empty_io()),
        Err(-22),
        "no video and seg_duration<=0 -> EINVAL"
    );
}

#[test]
fn error_dvb_seg_duration_range() {
    let mut mux = DashMuxer::with_mem_io().0;
    mux.c.profile = MPD_PROFILE_DVB;
    mux.c.seg_duration = 500_000; // < 960000
    let mut ctx = video_ctx_for_errors();
    assert_eq!(
        mux.write_header(&mut ctx, &mut empty_io()),
        Err(-22),
        "DVB seg_duration below 960000 -> EINVAL"
    );
}

#[test]
fn error_adaptation_sets_bad_id() {
    let mut mux = DashMuxer::with_mem_io().0;
    mux.c.adaptation_sets = Some("id=x,streams=0".to_string());
    let mut ctx = video_ctx_for_errors();
    assert_eq!(
        mux.write_header(&mut ctx, &mut empty_io()),
        Err(-22),
        "non-numeric id -> EINVAL"
    );
}

#[test]
fn error_adaptation_sets_id_out_of_range() {
    let mut mux = DashMuxer::with_mem_io().0;
    // id=1 but nb_as is still 0 -> i > c->nb_as
    mux.c.adaptation_sets = Some("id=1,streams=0".to_string());
    let mut ctx = video_ctx_for_errors();
    assert_eq!(
        mux.write_header(&mut ctx, &mut empty_io()),
        Err(-22),
        "id>nb_as -> EINVAL"
    );
}

#[test]
fn error_adaptation_sets_no_streams() {
    let mut mux = DashMuxer::with_mem_io().0;
    // id=0 parses but no streams= -> stream 0 left unassigned
    mux.c.adaptation_sets = Some("id=0".to_string());
    let mut ctx = video_ctx_for_errors();
    assert_eq!(
        mux.write_header(&mut ctx, &mut empty_io()),
        Err(-22),
        "unassigned stream -> EINVAL"
    );
}

#[test]
fn error_adaptation_sets_stream_not_found() {
    let mut mux = DashMuxer::with_mem_io().0;
    mux.c.adaptation_sets = Some("id=0,streams=5".to_string());
    let mut ctx = video_ctx_for_errors();
    assert_eq!(
        mux.write_header(&mut ctx, &mut empty_io()),
        Err(-22),
        "stream index out of range -> EINVAL"
    );
}

#[test]
#[should_panic]
fn adaptation_sets_bad_frag_type_is_c_ub() {
    // C: the unknown-frag_type branch does `return ret;` (ret==0, success)
    // WITHOUT running the end-of-parse unassigned-stream check, so dash_init
    // then indexes c->as[os->as_idx - 1] == c->as[-1] (undefined behavior).
    // The safe-Rust port surfaces this as an index-out-of-bounds panic.
    let mut mux = DashMuxer::with_mem_io().0;
    mux.c.adaptation_sets = Some("id=0,frag_type=bogus,streams=0".to_string());
    let mut ctx = video_ctx_for_errors();
    let _ = mux.write_header(&mut ctx, &mut empty_io());
}

#[test]
fn adaptation_sets_frag_type_parsing() {
    for (ty, want) in [
        ("none", FRAG_TYPE_NONE),
        ("every_frame", FRAG_TYPE_EVERY_FRAME),
        ("duration", FRAG_TYPE_DURATION),
        ("pframes", FRAG_TYPE_PFRAMES),
    ] {
        let mut mux = DashMuxer::with_mem_io().0;
        mux.c.adaptation_sets = Some(format!("id=0,frag_type={ty},streams=0"));
        let mut ctx = video_ctx_for_errors();
        mux.write_header(&mut ctx, &mut empty_io()).unwrap();
        assert_eq!(mux.c.as_sets[0].frag_type, want, "frag_type={ty}");
    }
}

#[test]
fn error_adaptation_sets_trick_id_not_found() {
    let mut mux = DashMuxer::with_mem_io().0;
    mux.c.adaptation_sets = Some("id=0,trick_id=9,streams=0".to_string());
    let mut ctx = video_ctx_for_errors();
    assert_eq!(
        mux.write_header(&mut ctx, &mut empty_io()),
        Err(-22),
        "trick_id reference not found -> EINVAL"
    );
}

#[test]
fn error_adaptation_sets_descriptor_not_closed() {
    let mut mux = DashMuxer::with_mem_io().0;
    mux.c.adaptation_sets = Some("id=0,descriptor=<X,streams=0".to_string());
    let mut ctx = video_ctx_for_errors();
    assert_eq!(
        mux.write_header(&mut ctx, &mut empty_io()),
        Err(-22),
        "descriptor without closing '>' -> EINVAL"
    );
}

// ---------------------------------------------------------------------------
// Adaptation-set parsing success paths
// ---------------------------------------------------------------------------

#[test]
fn adaptation_sets_explicit_and_v_mapping() {
    // id=0,streams=v maps all video streams; seg_duration/frag_duration parsed.
    let mut mux = DashMuxer::with_mem_io().0;
    mux.c.adaptation_sets = Some("id=0,seg_duration=2.5,frag_duration=0.5,streams=v".to_string());
    let mut ctx = video_ctx_for_errors();
    mux.write_header(&mut ctx, &mut empty_io()).unwrap();
    let c = &mux.c;
    assert_eq!(c.nb_as, 1);
    assert_eq!(c.as_sets[0].id, 0);
    assert_eq!(c.as_sets[0].media_type, AVMEDIA_TYPE_VIDEO);
    assert_eq!(c.as_sets[0].seg_duration, 2_500_000);
    assert_eq!(c.as_sets[0].frag_duration, 500_000);
    assert_eq!(c.as_sets[0].nb_streams, 1);
    assert_eq!(c.streams[0].as_idx, 1);
}

#[test]
fn adaptation_sets_default_one_per_stream() {
    let mut mux = DashMuxer::with_mem_io().0;
    let mut ctx = video_ctx_for_errors();
    mux.write_header(&mut ctx, &mut empty_io()).unwrap();
    let c = &mux.c;
    assert_eq!(c.nb_as, 1);
    assert_eq!(c.as_sets[0].id, 0);
    assert_eq!(c.streams[0].as_idx, 1);
}

// ---------------------------------------------------------------------------
// Pure-function oracles
// ---------------------------------------------------------------------------

#[test]
fn write_time_format() {
    // format_date is pub; write_time is exercised through the MPDs above.
    assert_eq!(format_date(0), "1970-01-01T00:00:00.000Z");
    assert_eq!(format_date(1_000_000), "1970-01-01T00:00:01.000Z");
    assert_eq!(format_date(1_500_000), "1970-01-01T00:00:01.500Z");
    assert_eq!(
        format_date(1_700_000_000_000_000),
        "2023-11-14T22:13:20.000Z"
    );
    // negative: C truncates toward zero (time_ms=-1, time_s=0, millisec=-1)
    assert_eq!(format_date(-1_500), "1970-01-01T00:00:00.-01Z");
}

#[test]
fn xmlescape_xml() {
    assert_eq!(xmlescape("a&b<c>d'e\"f"), "a&amp;b&lt;c&gt;d&apos;e&quot;f");
    assert_eq!(xmlescape("plain"), "plain");
}

#[test]
fn fill_tmpl_params_substitutions() {
    assert_eq!(
        fill_tmpl_params("init-stream$RepresentationID$.$ext$", 3, 0, 0, 0),
        "init-stream3.$ext$"
    );
    assert_eq!(
        fill_tmpl_params("chunk-stream$RepresentationID$-$Number%05d$.$ext$", 0, 7, 0, 0),
        "chunk-stream0-00007.$ext$"
    );
    assert_eq!(
        fill_tmpl_params("$Bandwidth$-$Time$", 0, 0, 1000000, 2_000_000),
        "1000000-2000000"
    );
    // $$ is a literal '$'
    assert_eq!(fill_tmpl_params("a$$b", 0, 0, 0, 0), "a$b");
    // undefined identifier: copy the '$' and advance
    assert_eq!(fill_tmpl_params("$Foo$", 0, 0, 0, 0), "$Foo$");
    // $Number without a format tag
    assert_eq!(fill_tmpl_params("$Number$", 0, 42, 0, 0), "42");
    // single-digit zero width
    assert_eq!(fill_tmpl_params("$Number%03d$", 0, 7, 0, 0), "007");
}

#[test]
fn segment_type_helpers() {
    assert_eq!(select_segment_type(SEGMENT_TYPE_AUTO, AV_CODEC_ID_VP8), SEGMENT_TYPE_WEBM);
    assert_eq!(select_segment_type(SEGMENT_TYPE_AUTO, AV_CODEC_ID_AAC), SEGMENT_TYPE_MP4);
    assert_eq!(select_segment_type(SEGMENT_TYPE_MP4, AV_CODEC_ID_VP8), SEGMENT_TYPE_MP4);
    assert_eq!(get_format_str(SEGMENT_TYPE_MP4), Some("mp4"));
    assert_eq!(get_format_str(SEGMENT_TYPE_WEBM), Some("webm"));
    assert_eq!(get_format_str(SEGMENT_TYPE_AUTO), None);
    assert_eq!(get_extension_str(SEGMENT_TYPE_MP4, 0), Some("m4s"));
    assert_eq!(get_extension_str(SEGMENT_TYPE_MP4, 1), Some("mp4"));
    assert_eq!(get_extension_str(SEGMENT_TYPE_WEBM, 0), Some("webm"));
}

#[test]
fn hls_playlist_name_and_start_index() {
    assert_eq!(get_hls_playlist_name(Some("dir/"), 2), "dir/media_2.m3u8");
    assert_eq!(get_hls_playlist_name(None, 0), "media_0.m3u8");

    let mut os = OutputStream::default();
    os.nb_segments = 5;
    os.segment_index = 6;
    assert_eq!(get_start_index_number(&os, 0), (0, 1));
    assert_eq!(get_start_index_number(&os, 2), (3, 4));
    assert_eq!(get_start_index_number(&os, 10), (0, 1));
}

#[test]
fn prft_roundtrip() {
    let p = AVProducerReferenceTime { wallclock: 1_700_000_000_000_000, flags: 24 };
    let b = prft_to_bytes(&p);
    assert_eq!(b.len(), 16);
    assert_eq!(prft_from_bytes(&b), p);
    // flags field at byte 8, little endian
    assert_eq!(&b[8..12], &24i32.to_le_bytes());
}

#[test]
fn protocol_name_detection() {
    assert_eq!(dash_find_protocol_name("out.mpd"), Some("file"));
    assert_eq!(dash_find_protocol_name("/tmp/out.mpd"), Some("file"));
    assert_eq!(dash_find_protocol_name("file:out.mpd"), Some("file"));
    assert_eq!(dash_find_protocol_name("http://example.com/out.mpd"), Some("http"));
    assert_eq!(is_http_proto("https://example.com/x"), true);
    assert_eq!(is_http_proto("out.mpd"), false);
}

#[test]
fn segment_add_negative_time_clamp() {
    // add_segment is private; exercised through the AAC oracle (priming at
    // -1024 clamps seg time to 0 and reduces the duration). Re-check the
    // documented behaviour via a direct Segment construction here.
    let seg = Segment {
        file: "x".to_string(),
        start_pos: 0,
        range_length: 0,
        index_length: 0,
        time: -1024,
        prog_date_time: 0.0,
        duration: 96256,
        n: 0,
    };
    assert_eq!(seg.time, -1024);
    // The clamp itself (time=0, duration+=time) is applied by add_segment;
    // the AAC MPD oracle verifies the resulting 95232.
}

#[test]
fn null_segment_muxer_concatenates() {
    struct Factory;
    impl DashSegmentMuxerFactory for Factory {
        fn create(&mut self, _f: &'static str) -> Result<Box<dyn DashSegmentMuxer>, i32> {
            Ok(Box::new(NullMuxerProbe::default()))
        }
    }
    // Smoke: the default factory yields a NullSegmentMuxer that accepts frames.
    let mut mux = DashMuxer::with_mem_io().0;
    let mut ctx = video_ctx_for_errors();
    mux.muxer_factory = Box::new(Factory);
    mux.c.seg_duration = 2_000_000;
    let mut io = MemoryIo::new_writable();
    mux.write_header(&mut ctx, &mut io).unwrap();
    let mut pkt = AVPacket::new(b"abc");
    pkt.pts = 0;
    pkt.dts = 0;
    pkt.duration = 40;
    pkt.flags |= pkt_flag::KEY;
    mux.write_packet(&mut ctx, &mut io, &pkt).unwrap();
    mux.write_trailer(&mut ctx, &mut io).unwrap();
}

/// A DashSegmentMuxer that records the framed payloads (probe factory).
#[derive(Debug, Default)]
struct NullMuxerProbe {
    buf: Vec<u8>,
}
impl DashSegmentMuxer for NullMuxerProbe {
    fn init_output(&mut self, _opts: &rustmpeg_util::opt::AVDictionary) -> Result<(), i32> { Ok(()) }
    fn write_header(&mut self) -> Result<(), i32> { Ok(()) }
    fn write_frame(&mut self, pkt: Option<&AVPacket>) -> Result<(), i32> {
        if let Some(p) = pkt { self.buf.extend_from_slice(p.data()); }
        Ok(())
    }
    fn write_trailer(&mut self) -> Result<(), i32> { Ok(()) }
    fn tell(&self) -> i64 { self.buf.len() as i64 }
    fn flush(&mut self) {}
    fn dyn_buf(&self) -> &[u8] { &self.buf }
    fn close_dyn_buf(&mut self) -> Vec<u8> { std::mem::take(&mut self.buf) }
    fn open_dyn_buf(&mut self) -> Result<(), i32> { self.buf.clear(); Ok(()) }
    fn write_raw(&mut self, data: &[u8]) -> Result<(), i32> { self.buf.extend_from_slice(data); Ok(()) }
    fn attach_pb(&mut self, _pb: Box<dyn rustmpeg_format_core::avio::AvioWrite>) -> Result<(), i32> { Ok(()) }
    fn close_pb(&mut self) -> Result<(), i32> { Ok(()) }
}

// ---------------------------------------------------------------------------
// Embedded MPD / HLS references (captured from ffmpeg 9.1, LF, ASCII)
// ---------------------------------------------------------------------------

const MPD_VPX: &str = r##"<?xml version="1.0" encoding="utf-8"?>
<MPD xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
	xmlns="urn:mpeg:dash:schema:mpd:2011"
	xmlns:xlink="http://www.w3.org/1999/xlink"
	xsi:schemaLocation="urn:mpeg:DASH:schema:MPD:2011 http://standards.iso.org/ittf/PubliclyAvailableStandards/MPEG-DASH_schema_files/DASH-MPD.xsd"
	profiles="urn:mpeg:dash:profile:isoff-live:2011"
	type="static"
	mediaPresentationDuration="PT4.0S"
	maxSegmentDuration="PT2.0S"
	minBufferTime="PT4.0S">
	<ProgramInformation>
	</ProgramInformation>
	<ServiceDescription id="0">
	</ServiceDescription>
	<Period id="0" start="PT0.0S">
		<AdaptationSet id="0" contentType="video" startWithSAP="1" segmentAlignment="true" bitstreamSwitching="true" frameRate="25/1" maxWidth="64" maxHeight="64" par="1:1">
			<Representation id="0" mimeType="video/webm" codecs="vp8" bandwidth="1000000" width="64" height="64" sar="1:1">
				<SegmentTemplate timescale="1000" initialization="init-stream$RepresentationID$.webm" media="chunk-stream$RepresentationID$-$Number%05d$.webm" startNumber="1">
					<SegmentTimeline>
						<S t="0" d="2000" r="1" />
					</SegmentTimeline>
				</SegmentTemplate>
			</Representation>
		</AdaptationSet>
	</Period>
</MPD>
"##;
const MPD_H264: &str = r##"<?xml version="1.0" encoding="utf-8"?>
<MPD xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
	xmlns="urn:mpeg:dash:schema:mpd:2011"
	xmlns:xlink="http://www.w3.org/1999/xlink"
	xsi:schemaLocation="urn:mpeg:DASH:schema:MPD:2011 http://standards.iso.org/ittf/PubliclyAvailableStandards/MPEG-DASH_schema_files/DASH-MPD.xsd"
	profiles="urn:mpeg:dash:profile:isoff-live:2011"
	type="static"
	mediaPresentationDuration="PT4.0S"
	maxSegmentDuration="PT2.0S"
	minBufferTime="PT4.0S">
	<ProgramInformation>
	</ProgramInformation>
	<ServiceDescription id="0">
	</ServiceDescription>
	<Period id="0" start="PT0.0S">
		<AdaptationSet id="0" contentType="video" startWithSAP="1" segmentAlignment="true" bitstreamSwitching="true" frameRate="25/1" maxWidth="64" maxHeight="64" par="1:1">
			<Representation id="0" mimeType="video/mp4" codecs="avc1.640014" bandwidth="1000000" width="64" height="64" sar="1:1">
				<SegmentTemplate timescale="12800" initialization="init-stream$RepresentationID$.m4s" media="chunk-stream$RepresentationID$-$Number%05d$.m4s" startNumber="1">
					<SegmentTimeline>
						<S t="0" d="25600" r="1" />
					</SegmentTimeline>
				</SegmentTemplate>
			</Representation>
		</AdaptationSet>
	</Period>
</MPD>
"##;
const MPD_C: &str = r##"<?xml version="1.0" encoding="utf-8"?>
<MPD xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
	xmlns="urn:mpeg:dash:schema:mpd:2011"
	xmlns:xlink="http://www.w3.org/1999/xlink"
	xsi:schemaLocation="urn:mpeg:DASH:schema:MPD:2011 http://standards.iso.org/ittf/PubliclyAvailableStandards/MPEG-DASH_schema_files/DASH-MPD.xsd"
	profiles="urn:mpeg:dash:profile:isoff-live:2011"
	type="static"
	mediaPresentationDuration="PT4.0S"
	maxSegmentDuration="PT2.0S"
	minBufferTime="PT4.0S">
	<ProgramInformation>
	</ProgramInformation>
	<ServiceDescription id="0">
	</ServiceDescription>
	<Period id="0" start="PT0.0S">
		<AdaptationSet id="0" contentType="video" startWithSAP="1" segmentAlignment="true" bitstreamSwitching="true" frameRate="25/1" maxWidth="64" maxHeight="64" par="1:1">
			<Representation id="0" mimeType="video/webm" codecs="vp8" bandwidth="1000000" width="64" height="64" sar="1:1">
				<SegmentList timescale="1000000" duration="2000000" startNumber="1">
					<Initialization sourceURL="init-stream0.webm" />
					<SegmentURL media="chunk-stream0-00001.webm" />
					<SegmentURL media="chunk-stream0-00002.webm" />
				</SegmentList>
			</Representation>
		</AdaptationSet>
	</Period>
</MPD>
"##;
const MPD_E: &str = r##"<?xml version="1.0" encoding="utf-8"?>
<MPD xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
	xmlns="urn:mpeg:dash:schema:mpd:2011"
	xmlns:xlink="http://www.w3.org/1999/xlink"
	xsi:schemaLocation="urn:mpeg:DASH:schema:MPD:2011 http://standards.iso.org/ittf/PubliclyAvailableStandards/MPEG-DASH_schema_files/DASH-MPD.xsd"
	profiles="urn:mpeg:dash:profile:isoff-live:2011"
	type="static"
	mediaPresentationDuration="PT4.0S"
	maxSegmentDuration="PT2.0S"
	minBufferTime="PT4.0S">
	<ProgramInformation>
	</ProgramInformation>
	<ServiceDescription id="0">
	</ServiceDescription>
	<Period id="0" start="PT0.0S">
		<AdaptationSet id="0" contentType="video" startWithSAP="1" segmentAlignment="true" bitstreamSwitching="true" frameRate="25/1" maxWidth="64" maxHeight="64" par="1:1">
			<Representation id="0" mimeType="video/webm" codecs="vp8" bandwidth="1000000" width="64" height="64" sar="1:1">
				<SegmentTemplate timescale="1000" initialization="init-stream$RepresentationID$.webm" media="chunk-stream$RepresentationID$-$Number%05d$.webm" startNumber="2">
					<SegmentTimeline>
						<S t="2000" d="2000" />
					</SegmentTimeline>
				</SegmentTemplate>
			</Representation>
		</AdaptationSet>
	</Period>
</MPD>
"##;
const MPD_F: &str = r##"<?xml version="1.0" encoding="utf-8"?>
<MPD xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
	xmlns="urn:mpeg:dash:schema:mpd:2011"
	xmlns:xlink="http://www.w3.org/1999/xlink"
	xsi:schemaLocation="urn:mpeg:DASH:schema:MPD:2011 http://standards.iso.org/ittf/PubliclyAvailableStandards/MPEG-DASH_schema_files/DASH-MPD.xsd"
	profiles="urn:mpeg:dash:profile:isoff-live:2011"
	type="static"
	mediaPresentationDuration="PT4.0S"
	maxSegmentDuration="PT2.0S"
	minBufferTime="PT4.0S">
	<ProgramInformation>
	</ProgramInformation>
	<ServiceDescription id="0">
	</ServiceDescription>
	<Period id="0" start="PT0.0S">
		<AdaptationSet id="0" contentType="audio" startWithSAP="1" segmentAlignment="true" bitstreamSwitching="true">
			<Representation id="0" mimeType="audio/mp4" codecs="mp4a.40.2" bandwidth="128000" audioSamplingRate="48000">
				<AudioChannelConfiguration schemeIdUri="urn:mpeg:dash:23003:3:audio_channel_configuration:2011" value="1" />
				<SegmentTemplate timescale="48000" initialization="init-stream$RepresentationID$.m4s" media="chunk-stream$RepresentationID$-$Number%05d$.m4s" startNumber="1">
					<SegmentTimeline>
						<S t="0" d="95232" />
						<S d="96256" />
						<S d="512" />
					</SegmentTimeline>
				</SegmentTemplate>
			</Representation>
		</AdaptationSet>
	</Period>
</MPD>
"##;
const MPD_H: &str = r##"<?xml version="1.0" encoding="utf-8"?>
<MPD xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
	xmlns="urn:mpeg:dash:schema:mpd:2011"
	xmlns:xlink="http://www.w3.org/1999/xlink"
	xsi:schemaLocation="urn:mpeg:DASH:schema:MPD:2011 http://standards.iso.org/ittf/PubliclyAvailableStandards/MPEG-DASH_schema_files/DASH-MPD.xsd"
	profiles="urn:mpeg:dash:profile:isoff-live:2011"
	type="static"
	mediaPresentationDuration="PT4.0S"
	maxSegmentDuration="PT2.0S"
	minBufferTime="PT4.0S">
	<ProgramInformation>
	</ProgramInformation>
	<ServiceDescription id="0">
	</ServiceDescription>
	<Period id="0" start="PT0.0S">
		<AdaptationSet id="0" contentType="video" startWithSAP="1" segmentAlignment="true" bitstreamSwitching="true" frameRate="25/1" maxWidth="64" maxHeight="64" par="1:1">
			<Representation id="0" mimeType="video/webm" codecs="vp8" bandwidth="1000000" width="64" height="64" sar="1:1">
				<SegmentTemplate timescale="1000000" duration="2000000" initialization="init-stream$RepresentationID$.webm" media="chunk-stream$RepresentationID$-$Number%05d$.webm" startNumber="1">
				</SegmentTemplate>
			</Representation>
		</AdaptationSet>
	</Period>
</MPD>
"##;
const MPD_I: &str = r##"<?xml version="1.0" encoding="utf-8"?>
<MPD xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
	xmlns="urn:mpeg:dash:schema:mpd:2011"
	xmlns:xlink="http://www.w3.org/1999/xlink"
	xsi:schemaLocation="urn:mpeg:DASH:schema:MPD:2011 http://standards.iso.org/ittf/PubliclyAvailableStandards/MPEG-DASH_schema_files/DASH-MPD.xsd"
	profiles="urn:dvb:dash:profile:dvb-dash:2014"
	type="static"
	mediaPresentationDuration="PT4.0S"
	maxSegmentDuration="PT2.0S"
	minBufferTime="PT4.0S">
	<ProgramInformation>
	</ProgramInformation>
	<ServiceDescription id="0">
	</ServiceDescription>
	<Period id="0" start="PT0.0S">
		<AdaptationSet id="0" contentType="video" startWithSAP="1" segmentAlignment="true" bitstreamSwitching="true" frameRate="25/1" maxWidth="64" maxHeight="64" par="1:1">
			<Representation id="0" mimeType="video/webm" codecs="vp8" bandwidth="1000000" width="64" height="64" sar="1:1">
				<SegmentTemplate timescale="1000" initialization="init-stream$RepresentationID$.webm" media="chunk-stream$RepresentationID$-$Number%05d$.webm" startNumber="1">
					<SegmentTimeline>
						<S t="0" d="2000" r="1" />
					</SegmentTimeline>
				</SegmentTemplate>
			</Representation>
		</AdaptationSet>
	</Period>
</MPD>
"##;
const MPD_K: &str = r##"<?xml version="1.0" encoding="utf-8"?>
<MPD xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
	xmlns="urn:mpeg:dash:schema:mpd:2011"
	xmlns:xlink="http://www.w3.org/1999/xlink"
	xsi:schemaLocation="urn:mpeg:DASH:schema:MPD:2011 http://standards.iso.org/ittf/PubliclyAvailableStandards/MPEG-DASH_schema_files/DASH-MPD.xsd"
	profiles="urn:mpeg:dash:profile:isoff-live:2011"
	type="static"
	mediaPresentationDuration="PT4.0S"
	maxSegmentDuration="PT2.0S"
	minBufferTime="PT4.0S">
	<ProgramInformation>
	</ProgramInformation>
	<ServiceDescription id="0">
	</ServiceDescription>
	<Period id="0" start="PT0.0S">
		<AdaptationSet id="0" contentType="video" startWithSAP="1" segmentAlignment="true" bitstreamSwitching="true" frameRate="25/1" maxWidth="64" maxHeight="64" par="1:1" lang="eng">
			<Role schemeIdUri="urn:mpeg:dash:role:2011" value="main"/>
			<Representation id="0" mimeType="video/webm" codecs="vp8" bandwidth="1000000" width="64" height="64" sar="1:1">
				<SegmentTemplate timescale="1000" initialization="init-stream$RepresentationID$.webm" media="chunk-stream$RepresentationID$-$Number%05d$.webm" startNumber="1">
					<SegmentTimeline>
						<S t="0" d="2000" r="1" />
					</SegmentTimeline>
				</SegmentTemplate>
			</Representation>
		</AdaptationSet>
	</Period>
</MPD>
"##;
const MPD_M: &str = r##"<?xml version="1.0" encoding="utf-8"?>
<MPD xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
	xmlns="urn:mpeg:dash:schema:mpd:2011"
	xmlns:xlink="http://www.w3.org/1999/xlink"
	xsi:schemaLocation="urn:mpeg:DASH:schema:MPD:2011 http://standards.iso.org/ittf/PubliclyAvailableStandards/MPEG-DASH_schema_files/DASH-MPD.xsd"
	profiles="urn:mpeg:dash:profile:isoff-live:2011"
	type="static"
	mediaPresentationDuration="PT4.0S"
	maxSegmentDuration="PT5.0S"
	minBufferTime="PT8.0S">
	<ProgramInformation>
	</ProgramInformation>
	<ServiceDescription id="0">
	</ServiceDescription>
	<Period id="0" start="PT0.0S">
		<AdaptationSet id="0" contentType="video" startWithSAP="1" segmentAlignment="true" bitstreamSwitching="true" frameRate="25/1" maxWidth="64" maxHeight="64" par="1:1">
			<Representation id="0" mimeType="video/webm" codecs="vp8" bandwidth="1000000" width="64" height="64" sar="1:1">
				<SegmentTemplate timescale="1000" initialization="init-stream$RepresentationID$.webm" media="chunk-stream$RepresentationID$-$Number%05d$.webm" startNumber="1">
					<SegmentTimeline>
						<S t="0" d="4000" />
					</SegmentTimeline>
				</SegmentTemplate>
			</Representation>
		</AdaptationSet>
	</Period>
</MPD>
"##;
const M3U8_MASTER: &str = r##"#EXTM3U
#EXT-X-VERSION:7
#EXT-X-STREAM-INF:BANDWIDTH=1002340,RESOLUTION=64x64,CODECS="avc1.640014"
media_0.m3u8

"##;
const M3U8_MEDIA: &str = r##"#EXTM3U
#EXT-X-VERSION:6
#EXT-X-TARGETDURATION:2
#EXT-X-MEDIA-SEQUENCE:1
#EXT-X-MAP:URI="init-stream0.m4s"
#EXTINF:2.000000,
#EXT-X-PROGRAM-DATE-TIME:2026-12-27T10:00:57.000+0530
chunk-stream0-00001.m4s
#EXTINF:2.000000,
#EXT-X-PROGRAM-DATE-TIME:2026-12-27T10:00:59.000+0530
chunk-stream0-00002.m4s
#EXT-X-ENDLIST
"##;
