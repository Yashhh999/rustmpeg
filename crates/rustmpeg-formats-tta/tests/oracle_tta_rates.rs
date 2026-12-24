//! Oracle differential for TTA across sample rates, channel counts and
//! sample depths.
//!
//! Every fixture under `tests/rates/` was produced by system ffmpeg 9.1 and
//! its expected fields/packets are the exact ffprobe 9.1 output recorded in
//! `tests/rates/README.md`.  For every file the test checks:
//! * header / stream / format fields,
//! * every packet (pts, dts, duration, size, pos, KEY flag, payload),
//! * `probe_bytes() == 80`,
//! * the demux -> mux roundtrip is byte-identical to the ffmpeg file,
//! * `read_seek_flags()` selects the right frame with and without
//!   `AVSEEK_FLAG_BACKWARD`.

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_TTA, AVMEDIA_TYPE_AUDIO};
use rustmpeg_format_core::avio::{MemoryIo, AVSEEK_FLAG_ANY, AVSEEK_FLAG_BACKWARD};
use rustmpeg_format_core::context::{AVFormatContext, InputFormat as _, OutputFormat as _};
use rustmpeg_formats_tta::{probe_bytes, TtaDemuxer, TtaMuxer};
use rustmpeg_util::{
    pkt_flag, AVPacket, AVERROR_EOF, AVRational, AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_S32,
    AV_SAMPLE_FMT_U8,
};

struct Case {
    name: &'static str,
    data: &'static [u8],
    sample_rate: i32,
    channels: i32,
    layout_mask: u64,
    bits: i32,
    sample_fmt: i32,
    duration_ts: i64,
    duration_us: i64,
    bit_rate: i64,
    packets: &'static [(i64, i64, usize, i64)],
}

const CASES: &[Case] = &[
    Case {
        name: "tta_8000_mono.tta",
        data: include_bytes!("rates/tta_8000_mono.tta"),
        sample_rate: 8000,
        channels: 1,
        layout_mask: 0,
        bits: 16,
        sample_fmt: AV_SAMPLE_FMT_S16,
        duration_ts: 4000,
        duration_us: 500_000,
        bit_rate: 37_456,
        packets: &[(0, 4000, 2311, 30)],
    },
    Case {
        name: "tta_22050_mono.tta",
        data: include_bytes!("rates/tta_22050_mono.tta"),
        sample_rate: 22050,
        channels: 1,
        layout_mask: 0,
        bits: 16,
        sample_fmt: AV_SAMPLE_FMT_S16,
        duration_ts: 33075,
        duration_us: 1_500_000,
        bit_rate: 69_946,
        packets: &[(0, 23040, 8997, 34), (23040, 10035, 4084, 9031)],
    },
    Case {
        name: "tta_32000_stereo.tta",
        data: include_bytes!("rates/tta_32000_stereo.tta"),
        sample_rate: 32000,
        channels: 2,
        layout_mask: 0x3,
        bits: 16,
        sample_fmt: AV_SAMPLE_FMT_S16,
        duration_ts: 16000,
        duration_us: 500_000,
        bit_rate: 128_544,
        packets: &[(0, 16000, 8004, 30)],
    },
    Case {
        name: "tta_96000_6ch.tta",
        data: include_bytes!("rates/tta_96000_6ch.tta"),
        sample_rate: 96000,
        channels: 6,
        layout_mask: 0x3F,
        bits: 16,
        sample_fmt: AV_SAMPLE_FMT_S16,
        duration_ts: 48000,
        duration_us: 500_000,
        bit_rate: 853_168,
        packets: &[(0, 48000, 53293, 30)],
    },
    Case {
        name: "tta_u8_mono.tta",
        data: include_bytes!("rates/tta_u8_mono.tta"),
        sample_rate: 44100,
        channels: 1,
        layout_mask: 0,
        bits: 8,
        sample_fmt: AV_SAMPLE_FMT_U8,
        duration_ts: 13230,
        duration_us: 300_000,
        bit_rate: 75_520,
        packets: &[(0, 13230, 2802, 30)],
    },
    Case {
        name: "tta_s32_mono.tta",
        data: include_bytes!("rates/tta_s32_mono.tta"),
        sample_rate: 44100,
        channels: 1,
        layout_mask: 0,
        bits: 24,
        sample_fmt: AV_SAMPLE_FMT_S32,
        duration_ts: 13230,
        duration_us: 300_000,
        bit_rate: 468_560,
        packets: &[(0, 13230, 17541, 30)],
    },
];

fn open(data: &[u8]) -> (TtaDemuxer, AVFormatContext, MemoryIo) {
    let mut demux = TtaDemuxer::new();
    let mut ctx = AVFormatContext::new("in.tta");
    let mut io = MemoryIo::from_slice(data);
    demux.read_header(&mut ctx, &mut io).unwrap();
    (demux, ctx, io)
}

fn check_packet(pkt: &AVPacket, case: &Case, exp: (i64, i64, usize, i64), what: &str) {
    let (pts, duration, size, pos) = exp;
    let pos = usize::try_from(pos).unwrap();
    assert_eq!(pkt.pts, pts, "{} {what}: pts", case.name);
    assert_eq!(pkt.dts, pts, "{} {what}: dts", case.name);
    assert_eq!(pkt.duration, duration, "{} {what}: duration", case.name);
    assert_eq!(pkt.size(), size, "{} {what}: size", case.name);
    assert_eq!(pkt.pos, i64::try_from(pos).unwrap(), "{} {what}: pos", case.name);
    assert_ne!(pkt.flags & pkt_flag::KEY, 0, "{} {what}: KEY", case.name);
    assert_eq!(
        pkt.data(),
        &case.data[pos..pos + size],
        "{} {what}: payload",
        case.name
    );
}

fn remux(input: &[u8]) -> Vec<u8> {
    let (mut demux, mut dctx, mut io) = open(input);
    let mut mux = TtaMuxer::new();
    let mut mctx = AVFormatContext::new("out.tta");
    mctx.streams.clone_from(&dctx.streams);
    mctx.metadata.clone_from(&dctx.metadata);
    let mut out = MemoryIo::new_writable();
    mux.write_header(&mut mctx, &mut out).unwrap();
    loop {
        match demux.read_packet(&mut dctx, &mut io) {
            Ok(p) => mux.write_packet(&mut mctx, &mut out, &p).unwrap(),
            Err(e) if e == AVERROR_EOF => break,
            Err(e) => panic!("remux: demux error {e}"),
        }
    }
    mux.write_trailer(&mut mctx, &mut out).unwrap();
    out.into_bytes()
}

#[test]
fn tta_rate_fixtures_header_and_stream_match_ffprobe() {
    for case in CASES {
        assert_eq!(probe_bytes(case.data), 80, "{}: probe", case.name);
        let (_, ctx, _) = open(case.data);
        assert_eq!(ctx.format_name, "tta", "{}: format_name", case.name);
        assert_eq!(
            ctx.format_long_name, "TTA (True Audio)",
            "{}: format_long_name",
            case.name
        );
        assert_eq!(ctx.start_time, 0, "{}: format start_time", case.name);
        assert_eq!(ctx.duration, case.duration_us, "{}: duration", case.name);
        assert_eq!(ctx.bit_rate, case.bit_rate, "{}: bit_rate", case.name);
        assert!(ctx.metadata.is_none(), "{}: metadata", case.name);
        assert_eq!(ctx.streams.len(), 1, "{}: streams", case.name);
        let st = &ctx.streams[0];
        assert_eq!(st.index, 0);
        assert_eq!(
            st.time_base,
            AVRational::new(1, case.sample_rate),
            "{}: time_base",
            case.name
        );
        assert_eq!(st.pts_wrap_bits, 64, "{}: pts_wrap_bits", case.name);
        assert_eq!(st.start_time, 0, "{}: stream start_time", case.name);
        assert_eq!(st.duration, case.duration_ts, "{}: duration_ts", case.name);
        let par = &st.codecpar;
        assert_eq!(par.codec_type, AVMEDIA_TYPE_AUDIO);
        assert_eq!(par.codec_id, AV_CODEC_ID_TTA);
        assert_eq!(par.sample_rate, case.sample_rate, "{}: sample_rate", case.name);
        assert_eq!(par.ch_layout.nb_channels, case.channels, "{}: channels", case.name);
        assert_eq!(par.ch_layout.mask, case.layout_mask, "{}: layout mask", case.name);
        assert_eq!(par.bits_per_coded_sample, case.bits, "{}: bits coded", case.name);
        assert_eq!(par.bits_per_raw_sample, case.bits, "{}: bits raw", case.name);
        assert_eq!(par.format, case.sample_fmt, "{}: sample fmt", case.name);
        assert_eq!(par.extradata, &case.data[..22], "{}: extradata", case.name);
    }
}

#[test]
fn tta_rate_fixtures_packets_match_ffprobe() {
    for case in CASES {
        let (mut demux, mut ctx, mut io) = open(case.data);
        for &exp in case.packets {
            let pkt = demux.read_packet(&mut ctx, &mut io).unwrap();
            check_packet(&pkt, case, exp, "sequential");
        }
        assert_eq!(
            demux.read_packet(&mut ctx, &mut io).unwrap_err(),
            AVERROR_EOF,
            "{}: EOF",
            case.name
        );
    }
}

#[test]
fn tta_rate_fixtures_remux_byte_identical() {
    for case in CASES {
        assert_eq!(remux(case.data), case.data, "{}: remux", case.name);
    }
}

#[test]
fn tta_read_seek_flags_forward_and_backward_match_ffprobe() {
    for case in CASES {
        let last = *case.packets.last().unwrap();
        for (i, &exp) in case.packets.iter().enumerate() {
            // Forward seek to the exact frame timestamp selects that frame.
            let (mut demux, mut ctx, mut io) = open(case.data);
            demux.read_seek_flags(&mut io, exp.0, 0).unwrap();
            let pkt = demux.read_packet(&mut ctx, &mut io).unwrap();
            check_packet(&pkt, case, exp, "forward exact");

            // Backward seek to the exact frame timestamp selects that frame.
            let (mut demux, mut ctx, mut io) = open(case.data);
            demux
                .read_seek_flags(&mut io, exp.0, AVSEEK_FLAG_BACKWARD)
                .unwrap();
            let pkt = demux.read_packet(&mut ctx, &mut io).unwrap();
            check_packet(&pkt, case, exp, "backward exact");

            if i > 0 {
                let prev = case.packets[i - 1];
                // One tick before a frame: forward selects this frame,
                // backward selects the previous one.
                let (mut demux, mut ctx, mut io) = open(case.data);
                demux.read_seek_flags(&mut io, exp.0 - 1, 0).unwrap();
                let pkt = demux.read_packet(&mut ctx, &mut io).unwrap();
                check_packet(&pkt, case, exp, "forward inside previous frame");

                let (mut demux, mut ctx, mut io) = open(case.data);
                demux
                    .read_seek_flags(
                        &mut io,
                        exp.0 - 1,
                        AVSEEK_FLAG_BACKWARD | AVSEEK_FLAG_ANY,
                    )
                    .unwrap();
                let pkt = demux.read_packet(&mut ctx, &mut io).unwrap();
                check_packet(&pkt, case, prev, "backward inside previous frame");
            }
        }

        // Past the last entry: forward fails, backward clamps to the last.
        let (mut demux, _ctx, mut io) = open(case.data);
        assert_eq!(
            demux.read_seek_flags(&mut io, last.0 + 1, 0),
            Err(-1),
            "{}: forward past end",
            case.name
        );
        let (mut demux, mut ctx, mut io) = open(case.data);
        demux
            .read_seek_flags(&mut io, last.0 + 1, AVSEEK_FLAG_BACKWARD)
            .unwrap();
        let pkt = demux.read_packet(&mut ctx, &mut io).unwrap();
        check_packet(&pkt, case, last, "backward past end");

        // Before the first entry: forward clamps to the first, backward fails.
        let (mut demux, mut ctx, mut io) = open(case.data);
        demux.read_seek_flags(&mut io, -1, 0).unwrap();
        let pkt = demux.read_packet(&mut ctx, &mut io).unwrap();
        check_packet(&pkt, case, case.packets[0], "forward before start");
        let (mut demux, _ctx, mut io) = open(case.data);
        assert_eq!(
            demux.read_seek_flags(&mut io, -1, AVSEEK_FLAG_BACKWARD),
            Err(-1),
            "{}: backward before start",
            case.name
        );
    }
}
