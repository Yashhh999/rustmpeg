//! Differential oracle tests against system FFmpeg 9.1 (Gyan full build)
//! for:
//!
//! * the SBG (SBaGen) demuxer (`libavformat/sbgdec.c`, PENDING in
//!   PROGRESS.json), including the sine / beat / noise / bell interval
//!   generators and script expansion;
//! * the remaining release/9.1 subtitle format options that were not
//!   exposed by the crate: WebVTT `kind`, MicroDVD `subfps` and ASS muxer
//!   `ignore_readorder`.
//!
//! Fixture bytes are embedded as hex under `tests/sbg` and `tests/options`.
//! Expected values were read from system ffprobe 9.1:
//!
//! ```text
//! ffprobe -v error -show_data -show_data_hash CRC32 \
//!         -show_streams -show_packets -show_format in.sbg
//! ffprobe -v error -kind captions -show_streams kind.vtt
//! ffprobe -v error -subfps 30000/1001 -show_streams -show_packets nofps.sub
//! ffmpeg -i patched.mkv -c:s copy [-ignore_readorder 1] -f ass out.ass
//! ```
//!
//! The ASS packets used for the `ignore_readorder` test are the payloads of
//! an MKV whose two ASS blocks were patched to ReadOrder 1 then 0 (the ASS
//! demuxer itself always renumbers sequentially, so a real ffmpeg run needs
//! a Matroska/ASS stream to observe out-of-order ReadOrders). The two
//! expected `.ass` outputs are the byte-exact ffmpeg 9.1 outputs with the
//! option off and on.

use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_ASS, AV_CODEC_ID_FFWAVESYNTH, AV_CODEC_ID_MICRODVD, AVMEDIA_TYPE_AUDIO,
    AVMEDIA_TYPE_SUBTITLE,
};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::aviobuf::ff_crcEDB88320_update;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat, disposition};
use rustmpeg_formats_subs::ass::{AssDemuxer, AssMuxer};
use rustmpeg_formats_subs::microdvd::MicroDvdDemuxer;
use rustmpeg_formats_subs::sbg::{SbgDemuxer, sbg_probe};
use rustmpeg_formats_subs::webvtt::WebVttDemuxer;
use rustmpeg_util::{AV_NOPTS_VALUE, AVERROR_EOF, AVPacket, AVRational, pkt_flag};

/// ffprobe's `data_hash=CRC32` (AV_CRC_32_IEEE, init/final xor).
fn crc32(data: &[u8]) -> u32 {
    ff_crcEDB88320_update(u32::MAX, data) ^ u32::MAX
}

fn load_hex(path: &str) -> Vec<u8> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    text.split_whitespace()
        .map(|tok| u8::from_str_radix(tok, 16).unwrap_or_else(|e| panic!("{path}: {tok:?}: {e}")))
        .collect()
}

// ---------------------------------------------------------------------------
// SBG
// ---------------------------------------------------------------------------

struct SbgFixture {
    name: &'static str,
    hex: &'static str,
    start_time: i64,
    duration: i64,
    extradata_len: usize,
    extradata_crc: u32,
    /// ffprobe `data_hash=CRC32:` for every packet, in order.
    packet_crcs: &'static [u32],
}

const SBG: &[SbgFixture] = &[
    // 10 packets of 800 samples at 1/8000: pts 8000..15200.
    SbgFixture {
        name: "basic.sbg",
        hex: "tests/sbg/basic.sbg.hex",
        start_time: 8000,
        duration: 8000,
        extradata_len: 48,
        extradata_crc: 0xd01e_40da,
        packet_crcs: &[
            0xd4cc_50f5,
            0x2f03_8d16,
            0x4ead_9b7d,
            0x9d08_0d82,
            0x2cb8_078b,
            0x45de_7031,
            0xa9a7_25d5,
            0x98ad_ebae,
            0x7b6b_caa1,
            0xfab8_7758,
        ],
    },
    // Two sine intervals (left/right) from carrier 220 with beat -4.
    SbgFixture {
        name: "beat.sbg",
        hex: "tests/sbg/beat.sbg.hex",
        start_time: 8000,
        duration: 8000,
        extradata_len: 92,
        extradata_crc: 0x0ef4_d901,
        packet_crcs: &[
            0xd4cc_50f5,
            0x2f03_8d16,
            0x4ead_9b7d,
            0x9d08_0d82,
            0x2cb8_078b,
            0x45de_7031,
            0xa9a7_25d5,
            0x98ad_ebae,
            0x7b6b_caa1,
            0xfab8_7758,
        ],
    },
    // Pink noise interval (32-byte extradata entry).
    SbgFixture {
        name: "noise.sbg",
        hex: "tests/sbg/noise.sbg.hex",
        start_time: 8000,
        duration: 8000,
        extradata_len: 36,
        extradata_crc: 0x946d_60c1,
        packet_crcs: &[
            0xd4cc_50f5,
            0x2f03_8d16,
            0x4ead_9b7d,
            0x9d08_0d82,
            0x2cb8_078b,
            0x45de_7031,
            0xa9a7_25d5,
            0x98ad_ebae,
            0x7b6b_caa1,
            0xfab8_7758,
        ],
    },
    // Bell: 13 sine intervals approximating the exponential decay.
    SbgFixture {
        name: "bell.sbg",
        hex: "tests/sbg/bell.sbg.hex",
        start_time: 8000,
        duration: 8000,
        extradata_len: 620,
        extradata_crc: 0x9bd5_dabb,
        packet_crcs: &[
            0xd4cc_50f5,
            0x2f03_8d16,
            0x4ead_9b7d,
            0x9d08_0d82,
            0x2cb8_078b,
            0x45de_7031,
            0xa9a7_25d5,
            0x98ad_ebae,
            0x7b6b_caa1,
            0xfab8_7758,
        ],
    },
    // Two tone-sets at 0s and 1s with the default SAME fade, -L 2s:
    // 8 intervals in 356 bytes of extradata, 20 packets from pts 0.
    SbgFixture {
        name: "events.sbg",
        hex: "tests/sbg/events.sbg.hex",
        start_time: 0,
        duration: 16000,
        extradata_len: 356,
        extradata_crc: 0xac5b_b4e4,
        packet_crcs: &[
            0xd9a1_d708,
            0x5872_6af1,
            0x0177_aabb,
            0x8abe_8585,
            0xb37c_2a2f,
            0x32af_97d6,
            0x7f9f_7212,
            0x4e95_bc69,
            0x0c1a_2d46,
            0x657c_5afc,
            0xd4cc_50f5,
            0x2f03_8d16,
            0x4ead_9b7d,
            0x9d08_0d82,
            0x2cb8_078b,
            0x45de_7031,
            0xa9a7_25d5,
            0x98ad_ebae,
            0x7b6b_caa1,
            0xfab8_7758,
        ],
    },
];

fn check_sbg(f: &SbgFixture) {
    let data = load_hex(f.hex);
    assert_eq!(sbg_probe(&data), 33, "{} probe", f.name);

    let mut demux = SbgDemuxer::new();
    let mut ctx = AVFormatContext::new(f.name);
    let mut io = MemoryIo::from_slice(&data);
    demux
        .read_header(&mut ctx, &mut io)
        .unwrap_or_else(|e| panic!("{} header: {e}", f.name));

    assert_eq!(ctx.format_name, "sbg", "{} format", f.name);
    assert_eq!(
        ctx.format_long_name, "SBaGen binaural beats script",
        "{} long name",
        f.name
    );
    // The container start/duration are derived later by
    // avformat_find_stream_info; read_header leaves them NOPTS.
    assert_eq!(ctx.start_time, AV_NOPTS_VALUE, "{} container start", f.name);
    assert_eq!(
        ctx.duration, AV_NOPTS_VALUE,
        "{} container duration",
        f.name
    );
    assert_eq!(ctx.streams.len(), 1, "{} streams", f.name);
    let st = &ctx.streams[0];
    assert_eq!(
        st.codecpar.codec_type, AVMEDIA_TYPE_AUDIO,
        "{} type",
        f.name
    );
    assert_eq!(
        st.codecpar.codec_id, AV_CODEC_ID_FFWAVESYNTH,
        "{} codec",
        f.name
    );
    assert_eq!(st.codecpar.sample_rate, 8000, "{} sample_rate", f.name);
    assert_eq!(st.codecpar.frame_size, 800, "{} frame_size", f.name);
    assert_eq!(st.codecpar.ch_layout.mask, 3, "{} ch mask", f.name);
    assert_eq!(st.codecpar.ch_layout.nb_channels, 2, "{} channels", f.name);
    assert_eq!(
        st.time_base,
        AVRational::new(1, 8000),
        "{} time_base",
        f.name
    );
    assert_eq!(st.pts_wrap_bits, 64, "{} pts_wrap_bits", f.name);
    assert_eq!(st.start_time, f.start_time, "{} start_time", f.name);
    assert_eq!(st.duration, f.duration, "{} duration", f.name);
    assert_eq!(
        st.codecpar.extradata.len(),
        f.extradata_len,
        "{} extradata len",
        f.name
    );
    assert_eq!(
        crc32(&st.codecpar.extradata),
        f.extradata_crc,
        "{} extradata crc",
        f.name
    );

    for (i, &expected_crc) in f.packet_crcs.iter().enumerate() {
        let p = demux
            .read_packet(&mut ctx, &mut io)
            .unwrap_or_else(|e| panic!("{} pkt {i}: {e}", f.name));
        let ts = f.start_time + (i as i64) * 800;
        assert_eq!(p.size(), 12, "{} pkt {i} size", f.name);
        assert_eq!(p.pts, ts, "{} pkt {i} pts", f.name);
        assert_eq!(p.dts, ts, "{} pkt {i} dts", f.name);
        assert_eq!(p.duration, 800, "{} pkt {i} duration", f.name);
        assert_eq!(p.pos, -1, "{} pkt {i} pos", f.name);
        assert_eq!(p.flags, pkt_flag::KEY, "{} pkt {i} flags", f.name);
        assert_eq!(p.stream_index, 0, "{} pkt {i} stream", f.name);
        assert_eq!(
            &p.data()[..8],
            &ts.to_le_bytes(),
            "{} pkt {i} ts bytes",
            f.name
        );
        assert_eq!(
            &p.data()[8..],
            &800u32.to_le_bytes(),
            "{} pkt {i} duration bytes",
            f.name
        );
        assert_eq!(crc32(p.data()), expected_crc, "{} pkt {i} crc", f.name);
    }
    assert_eq!(
        demux.read_packet(&mut ctx, &mut io).unwrap_err(),
        AVERROR_EOF,
        "{} eof",
        f.name
    );
}

#[test]
fn oracle_sbg() {
    for f in SBG {
        check_sbg(f);
    }
}

/// SBG AVOptions `sample_rate` / `frame_size` / `max_file_size`, matching
/// ffprobe 9.1 (`ffprobe -sample_rate 16000 -frame_size 1000 ...` reports
/// time_base 1/16000, start_pts 16000, 1000-sample packets; an equal-sized
/// `max_file_size` fails with "File too large" = AVERROR(EFBIG)).
#[test]
fn oracle_sbg_options() {
    let data = load_hex("tests/sbg/basic.sbg.hex");
    let mut demux = SbgDemuxer::new();
    demux.sample_rate = 16_000;
    demux.frame_size = 1000;
    let mut ctx = AVFormatContext::new("basic.sbg");
    let mut io = MemoryIo::from_slice(&data);
    demux.read_header(&mut ctx, &mut io).unwrap();
    assert_eq!(ctx.streams[0].codecpar.sample_rate, 16_000);
    assert_eq!(ctx.streams[0].codecpar.frame_size, 1000);
    assert_eq!(ctx.streams[0].time_base, AVRational::new(1, 16_000));
    assert_eq!(ctx.streams[0].start_time, 16_000);
    assert_eq!(ctx.streams[0].duration, 16_000);
    for i in 0..16u32 {
        let p = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.pts, 16_000 + i64::from(i) * 1000);
        assert_eq!(p.duration, 1000);
        assert_eq!(p.size(), 12);
    }
    assert_eq!(demux.read_packet(&mut ctx, &mut io).unwrap_err(), AVERROR_EOF);

    // File size == max_file_size: upstream's eof_reached check returns EFBIG.
    let mut demux = SbgDemuxer::new();
    demux.max_file_size = data.len() as i32;
    let mut ctx = AVFormatContext::new("basic.sbg");
    let mut io = MemoryIo::from_slice(&data);
    assert_eq!(
        demux.read_header(&mut ctx, &mut io).unwrap_err(),
        rustmpeg_util::error::averror(27),
        "AVERROR(EFBIG)"
    );
}

/// sbg_read_packet's end cap: with `-L` the last packet is truncated to
/// `start_time + duration`.
#[test]
fn oracle_sbg_packet_clamp() {
    // 110 ms at 8000 Hz = 880 samples: one full 800-sample packet followed by
    // a 80-sample packet clamped to start_time + duration = 8880.
    let script = b"-r 8000 -S -L 0:00:00.110\nS: 440/50\n0:00:01 S\n";
    let mut d = SbgDemuxer::new();
    let mut ctx = AVFormatContext::new("clamp.sbg");
    let mut io = MemoryIo::from_slice(script);
    d.read_header(&mut ctx, &mut io).unwrap();
    assert_eq!(ctx.streams[0].start_time, 8000);
    assert_eq!(ctx.streams[0].duration, 880);
    let p1 = d.read_packet(&mut ctx, &mut io).unwrap();
    assert_eq!((p1.pts, p1.duration), (8000, 800));
    let p2 = d.read_packet(&mut ctx, &mut io).unwrap();
    assert_eq!((p2.pts, p2.duration), (8800, 80));
    assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap_err(), AVERROR_EOF);
}

// ---------------------------------------------------------------------------
// WebVTT `kind` option
// ---------------------------------------------------------------------------

#[test]
fn oracle_webvtt_kind_option() {
    let data = load_hex("tests/options/kind.vtt.hex");
    for (kind, expected_disposition) in [
        (0, 0),
        (disposition::CAPTIONS, 0x0001_0000),
        (disposition::DESCRIPTIONS, 0x0002_0000),
        (disposition::METADATA, 0x0004_0000),
    ] {
        let mut demux = WebVttDemuxer::new();
        demux.kind = kind;
        let mut ctx = AVFormatContext::new("kind.vtt");
        let mut io = MemoryIo::from_slice(&data);
        demux.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(ctx.streams[0].disposition, expected_disposition);
        assert_eq!(ctx.streams[0].codecpar.codec_type, AVMEDIA_TYPE_SUBTITLE);
        let p = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.pts, 1000);
        assert_eq!(p.duration, 1000);
        assert_eq!(p.data(), b"Hello");
        assert_eq!(
            demux.read_packet(&mut ctx, &mut io).unwrap_err(),
            AVERROR_EOF
        );
    }
}

// ---------------------------------------------------------------------------
// MicroDVD `subfps` option
// ---------------------------------------------------------------------------

fn demux_microdvd(data: &[u8], fps: Option<AVRational>) -> (AVFormatContext, Vec<AVPacket>) {
    let mut demux = MicroDvdDemuxer::new();
    if let Some(fps) = fps {
        demux = demux.with_frame_rate(fps);
    }
    let mut ctx = AVFormatContext::new("in.sub");
    let mut io = MemoryIo::from_slice(data);
    demux.read_header(&mut ctx, &mut io).unwrap();
    let mut packets = Vec::new();
    loop {
        match demux.read_packet(&mut ctx, &mut io) {
            Ok(p) => packets.push(p),
            Err(e) => {
                assert_eq!(e, AVERROR_EOF);
                break;
            }
        }
    }
    (ctx, packets)
}

#[test]
fn oracle_microdvd_subfps_option() {
    let data = load_hex("tests/options/subfps.sub.hex");
    let expected_packets: &[(i64, i64, i64, &[u8])] = &[
        (25, 25, 0, b"Hi"),
        (125, 25, 11, b"Bye"),
        (225, 25, 25, b"End"),
    ];
    // (subfps option, resulting stream time_base) as reported by ffprobe 9.1.
    let cases: &[(Option<AVRational>, AVRational)] = &[
        (None, AVRational::new(125, 2997)), // default 23.976
        (
            Some(AVRational::new(30000, 1001)),
            AVRational::new(1001, 30000),
        ),
        (Some(AVRational::new(25, 1)), AVRational::new(1, 25)),
        (Some(AVRational::new(10, 1)), AVRational::new(1, 10)),
    ];
    for (fps, expected_tb) in cases {
        let (ctx, packets) = demux_microdvd(&data, *fps);
        assert_eq!(ctx.streams[0].time_base, *expected_tb, "fps {fps:?}");
        assert_eq!(ctx.streams[0].codecpar.codec_id, AV_CODEC_ID_MICRODVD);
        assert_eq!(packets.len(), expected_packets.len());
        for (i, (p, (pts, duration, pos, payload))) in
            packets.iter().zip(expected_packets).enumerate()
        {
            assert_eq!(p.pts, *pts, "fps {fps:?} pkt {i} pts");
            assert_eq!(p.duration, *duration, "fps {fps:?} pkt {i} duration");
            assert_eq!(p.pos, *pos, "fps {fps:?} pkt {i} pos");
            assert_eq!(p.data(), *payload, "fps {fps:?} pkt {i} data");
        }
    }

    // A file with a leading fps line ignores the subfps fallback.
    let fps_data = load_hex("tests/fixtures/microdvd_fps.sub.hex");
    let (ctx, _) = demux_microdvd(&fps_data, Some(AVRational::new(10, 1)));
    assert_eq!(ctx.streams[0].time_base, AVRational::new(125, 2997));
}

// ---------------------------------------------------------------------------
// ASS muxer `ignore_readorder` option
// ---------------------------------------------------------------------------

const ASS_EXTRADATA: &[u8] = b"[Script Info]\nScriptType: v4.00+\n\n[V4+ Styles]\nFormat: Name, Fontname, Fontsize\nStyle: Default,Arial,20\n\n[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n";

fn mux_ass_packets(ignore_readorder: bool) -> Vec<u8> {
    let mut mux = AssMuxer::new();
    mux.ignore_readorder = ignore_readorder;
    let mut ctx = AVFormatContext::new("out.ass");
    {
        let st = ctx.new_stream();
        st.codecpar = AVCodecParameters::new(AVMEDIA_TYPE_SUBTITLE, AV_CODEC_ID_ASS);
        st.codecpar.extradata = ASS_EXTRADATA.to_vec();
    }
    let mut io = MemoryIo::new_writable();
    mux.write_header(&mut ctx, &mut io).unwrap();

    // Oracle packets from the patched MKV: ReadOrder 1 first, ReadOrder 0
    // second (ASS packets carry their own ReadOrder, unlike the ASS file
    // demuxer which renumbers sequentially).
    let mut p1 = AVPacket::new(b"1,0,Default,,0,0,0,,First");
    p1.pts = 100;
    p1.duration = 100;
    mux.write_packet(&mut ctx, &mut io, &p1).unwrap();
    let mut p2 = AVPacket::new(b"0,0,Default,,0,0,0,,Second");
    p2.pts = 300;
    p2.duration = 100;
    mux.write_packet(&mut ctx, &mut io, &p2).unwrap();
    mux.write_trailer(&mut ctx, &mut io).unwrap();
    io.into_bytes()
}

#[test]
fn oracle_ass_ignore_readorder_option() {
    let expected_off = load_hex("tests/options/ass_ignore_readorder_off.ass.hex");
    let expected_on = load_hex("tests/options/ass_ignore_readorder_on.ass.hex");

    let off = mux_ass_packets(false);
    assert_eq!(
        off, expected_off,
        "default (cached, ReadOrder sorted) output must match ffmpeg 9.1"
    );
    let on = mux_ass_packets(true);
    assert_eq!(
        on, expected_on,
        "ignore_readorder=1 (immediate) output must match ffmpeg 9.1"
    );

    // Sanity: both differ and the first packet appears first only with the
    // option enabled.
    assert_ne!(off, on);
    let off_text = String::from_utf8(off).unwrap();
    let on_text = String::from_utf8(on).unwrap();
    assert!(off_text.find("Second").unwrap() < off_text.find("First").unwrap());
    assert!(on_text.find("First").unwrap() < on_text.find("Second").unwrap());

    // The demuxer round-trips the default output.
    let mut d = AssDemuxer::new();
    let mut ctx = AVFormatContext::new("x.ass");
    let mut io = MemoryIo::from_slice(&expected_off);
    d.read_header(&mut ctx, &mut io).unwrap();
    assert_eq!(ctx.streams[0].codecpar.codec_id, AV_CODEC_ID_ASS);
}
