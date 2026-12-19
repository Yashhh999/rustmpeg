//! Differential oracle tests against FFmpeg 9.1 (Gyan full build) for the
//! AC-3/E-AC-3 raw demuxer/muxer, the AC-3 channel layout table and the
//! RFC 4184 RTP depacketizer.
//!
//! Fixture bytes are embedded as hex under `tests/ac3` and `tests/eac3` and
//! were produced at dev time with:
//!
//! ```text
//! ffmpeg -f lavfi -i "sine=frequency=440:sample_rate=48000:duration=0.2" \
//!        -ac 2 -c:a ac3 -b:a 192k stereo_ac3.ac3
//! ffmpeg -f lavfi -i "sine=frequency=440:sample_rate=48000:duration=0.2" \
//!        -ac 6 -c:a ac3 -b:a 384k surround_ac3.ac3
//! ffmpeg -f lavfi -i "sine=frequency=440:sample_rate=48000:duration=0.2" \
//!        -ac 2 -c:a eac3 -b:a 192k stereo_eac3.eac3
//! ffmpeg -f lavfi -i "sine=frequency=440:sample_rate=48000:duration=0.2" \
//!        -ac 6 -c:a eac3 -b:a 384k surround_eac3.eac3
//! ```
//!
//! Expected stream/format/packet values are ffprobe 9.1 output
//! (`-show_streams -show_format -show_packets`). `ffmpeg -i <in> -c copy
//! -fflags +bitexact -f <ac3|eac3>` is byte-identical to every input, so the
//! passthrough muxer must reproduce the embedded file exactly.

#![allow(clippy::unreadable_literal)]

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_formats_ac3::{
    AC3_CHANNEL_LAYOUT_TAB, AVERROR_EAGAIN, Ac3Demuxer, Ac3Muxer, Ac3RtpPayloadContext,
    RTP_FLAG_MARKER,
};
use rustmpeg_util::{AV_SAMPLE_FMT_FLTP, AVERROR_EOF, AVRational, pkt_flag};

/// (size, pts, duration, pos) - dts == pts and every packet is a whole
/// syncframe, exactly as the AC-3/E-AC-3 parser reports them.
type Pkt = (usize, i64, i64, i64);

struct Fixture {
    name: &'static str,
    hex: &'static str,
    format_name: &'static str,
    format_long_name: &'static str,
    codec_id: i32,
    sample_rate: i32,
    channels: i32,
    layout_mask: u64,
    bit_rate: i64,
    /// `st->duration` in the 1/90000 stream time base.
    duration_ts: i64,
    /// `AVFormatContext.duration` in microseconds.
    duration_us: i64,
    packets: &'static [Pkt],
}

const FIXTURES: &[Fixture] = &[
    Fixture {
        name: "stereo.ac3",
        hex: "tests/ac3/stereo.ac3.hex",
        format_name: "ac3",
        format_long_name: "raw AC-3",
        codec_id: AV_CODEC_ID_AC3,
        sample_rate: 48000,
        channels: 2,
        layout_mask: 0x3,
        bit_rate: 192000,
        duration_ts: 20160,
        duration_us: 224000,
        packets: &[
            (768, 0, 2880, 0),
            (768, 2880, 2880, 768),
            (768, 5760, 2880, 1536),
            (768, 8640, 2880, 2304),
            (768, 11520, 2880, 3072),
            (768, 14400, 2880, 3840),
            (768, 17280, 2880, 4608),
        ],
    },
    Fixture {
        name: "surround51.ac3",
        hex: "tests/ac3/surround51.ac3.hex",
        format_name: "ac3",
        format_long_name: "raw AC-3",
        codec_id: AV_CODEC_ID_AC3,
        sample_rate: 48000,
        channels: 6,
        // AV_CH_LAYOUT_5POINT0 | LFE = 5.1(side).
        layout_mask: 0x60F,
        bit_rate: 384000,
        duration_ts: 20160,
        duration_us: 224000,
        packets: &[
            (1536, 0, 2880, 0),
            (1536, 2880, 2880, 1536),
            (1536, 5760, 2880, 3072),
            (1536, 8640, 2880, 4608),
            (1536, 11520, 2880, 6144),
            (1536, 14400, 2880, 7680),
            (1536, 17280, 2880, 9216),
        ],
    },
    Fixture {
        name: "stereo.eac3",
        hex: "tests/eac3/stereo.eac3.hex",
        format_name: "eac3",
        format_long_name: "raw E-AC-3",
        codec_id: AV_CODEC_ID_EAC3,
        sample_rate: 48000,
        channels: 2,
        layout_mask: 0x3,
        bit_rate: 192000,
        duration_ts: 20160,
        duration_us: 224000,
        packets: &[
            (768, 0, 2880, 0),
            (768, 2880, 2880, 768),
            (768, 5760, 2880, 1536),
            (768, 8640, 2880, 2304),
            (768, 11520, 2880, 3072),
            (768, 14400, 2880, 3840),
            (768, 17280, 2880, 4608),
        ],
    },
    Fixture {
        name: "surround51.eac3",
        hex: "tests/eac3/surround51.eac3.hex",
        format_name: "eac3",
        format_long_name: "raw E-AC-3",
        codec_id: AV_CODEC_ID_EAC3,
        sample_rate: 48000,
        channels: 6,
        layout_mask: 0x60F,
        bit_rate: 384000,
        duration_ts: 20160,
        duration_us: 224000,
        packets: &[
            (1536, 0, 2880, 0),
            (1536, 2880, 2880, 1536),
            (1536, 5760, 2880, 3072),
            (1536, 8640, 2880, 4608),
            (1536, 11520, 2880, 6144),
            (1536, 14400, 2880, 7680),
            (1536, 17280, 2880, 9216),
        ],
    },
];

fn load_hex(path: &str) -> Vec<u8> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    text.split_whitespace()
        .map(|tok| u8::from_str_radix(tok, 16).unwrap_or_else(|e| panic!("{path}: {tok:?}: {e}")))
        .collect()
}

fn check(f: &Fixture) {
    let data = load_hex(f.hex);
    assert_eq!(Ac3Demuxer::probe_bytes(&data), 52, "{} probe", f.name);

    let mut d = Ac3Demuxer::new();
    let mut ctx = AVFormatContext::new(f.name);
    let mut io = MemoryIo::from_slice(&data);
    d.read_header(&mut ctx, &mut io)
        .unwrap_or_else(|e| panic!("{} header: {e}", f.name));

    assert_eq!(ctx.format_name, f.format_name, "{} fmt name", f.name);
    assert_eq!(
        ctx.format_long_name, f.format_long_name,
        "{} fmt long",
        f.name
    );
    assert_eq!(ctx.start_time, 0, "{} ctx start", f.name);
    assert_eq!(ctx.duration, f.duration_us, "{} ctx duration", f.name);
    assert_eq!(ctx.bit_rate, f.bit_rate, "{} ctx bitrate", f.name);

    let st = &ctx.streams[0];
    assert_eq!(st.codecpar.codec_id, f.codec_id, "{} codec", f.name);
    assert_eq!(
        st.codecpar.codec_type, AVMEDIA_TYPE_AUDIO,
        "{} type",
        f.name
    );
    assert_eq!(st.codecpar.sample_rate, f.sample_rate, "{} rate", f.name);
    assert_eq!(
        st.codecpar.ch_layout.nb_channels, f.channels,
        "{} ch",
        f.name
    );
    assert_eq!(st.codecpar.ch_layout.mask, f.layout_mask, "{} mask", f.name);
    assert_eq!(st.codecpar.format, AV_SAMPLE_FMT_FLTP, "{} fmt", f.name);
    assert_eq!(st.codecpar.bit_rate, f.bit_rate, "{} st bitrate", f.name);
    assert_eq!(st.time_base, AVRational::new(1, 90000), "{} tb", f.name);
    assert_eq!(st.start_time, 0, "{} start", f.name);
    assert_eq!(st.duration, f.duration_ts, "{} duration_ts", f.name);

    let mut packets = Vec::new();
    for (i, &(size, pts, dur, pos)) in f.packets.iter().enumerate() {
        let p = d
            .read_packet(&mut ctx, &mut io)
            .unwrap_or_else(|e| panic!("{} pkt {i}: {e}", f.name));
        assert_eq!(p.size(), size, "{} pkt {i} size", f.name);
        assert_eq!(p.pts, pts, "{} pkt {i} pts", f.name);
        assert_eq!(p.dts, pts, "{} pkt {i} dts", f.name);
        assert_eq!(p.duration, dur, "{} pkt {i} duration", f.name);
        assert_eq!(p.pos, pos, "{} pkt {i} pos", f.name);
        assert_eq!(p.flags, pkt_flag::KEY, "{} pkt {i} flags", f.name);
        assert_eq!(p.stream_index, 0, "{} pkt {i} stream", f.name);
        assert_eq!(
            p.time_base,
            AVRational::new(1, 90000),
            "{} pkt {i} tb",
            f.name
        );
        assert_eq!(
            p.data(),
            &data[pos as usize..pos as usize + size],
            "{} pkt {i} data",
            f.name
        );
        packets.push(p);
    }
    assert_eq!(
        d.read_packet(&mut ctx, &mut io).unwrap_err(),
        AVERROR_EOF,
        "{} eof",
        f.name
    );

    // Raw muxer is a passthrough: the ffmpeg 9.1 remux of these files is
    // byte-identical to the input, so the output must equal the fixture.
    let mut out = MemoryIo::new_writable();
    let mut mux = Ac3Muxer::new();
    let mut mctx = AVFormatContext::new("out.ac3");
    mctx.new_stream().codecpar = ctx.streams[0].codecpar.clone();
    mux.write_header(&mut mctx, &mut out).unwrap();
    for p in &packets {
        mux.write_packet(&mut mctx, &mut out, p).unwrap();
    }
    mux.write_trailer(&mut mctx, &mut out).unwrap();
    assert_eq!(out.into_bytes(), data, "{} remux", f.name);
}

#[test]
fn oracle_ac3_stereo() {
    check(&FIXTURES[0]);
}

#[test]
fn oracle_ac3_surround51() {
    check(&FIXTURES[1]);
}

#[test]
fn oracle_eac3_stereo() {
    check(&FIXTURES[2]);
}

#[test]
fn oracle_eac3_surround51() {
    check(&FIXTURES[3]);
}

/// ac3dec.c registers `ac3` and `eac3` as separate demuxers whose probes share
/// `ac3_eac3_probe()` but filter on the expected codec id.
#[test]
fn probe_matches_upstream_dual_demuxers() {
    for f in FIXTURES {
        let data = load_hex(f.hex);
        assert_eq!(Ac3Demuxer::probe_bytes(&data), 52, "{} combined", f.name);
        if f.codec_id == AV_CODEC_ID_AC3 {
            assert_eq!(Ac3Demuxer::probe_ac3_bytes(&data), 52, "{} ac3", f.name);
            assert_eq!(Ac3Demuxer::probe_eac3_bytes(&data), 0, "{} eac3", f.name);
        } else {
            assert_eq!(Ac3Demuxer::probe_ac3_bytes(&data), 0, "{} ac3", f.name);
            assert_eq!(Ac3Demuxer::probe_eac3_bytes(&data), 52, "{} eac3", f.name);
        }
    }
}

/// `ac3_eac3_probe()` prefix handling: a 16-byte MPEG info block is skipped by
/// the chain loop (+16 before parsing), while arbitrary junk at offset 0 makes
/// the first chain fail, so `first_frames` stays 0 and only the
/// `max_frames >= 4` tier applies (AVPROBE_SCORE_EXTENSION / 2).
#[test]
fn probe_prefix_semantics() {
    let data = load_hex(FIXTURES[0].hex);
    let mut info = vec![0x01u8, 0x10];
    info.extend_from_slice(&[0u8; 14]);
    info.extend_from_slice(&data);
    assert_eq!(Ac3Demuxer::probe_bytes(&info), 52);

    let mut junk = vec![0x55u8; 8];
    junk.extend_from_slice(&data);
    assert_eq!(Ac3Demuxer::probe_bytes(&junk), 25);

    // The demuxer itself resyncs to the first syncword, so packets start at
    // the junk-adjusted offset with unchanged timestamps.
    let mut d = Ac3Demuxer::new();
    let mut ctx = AVFormatContext::new("junk.ac3");
    let mut io = MemoryIo::from_slice(&junk);
    d.read_header(&mut ctx, &mut io).unwrap();
    let p = d.read_packet(&mut ctx, &mut io).unwrap();
    assert_eq!(p.pos, 8);
    assert_eq!(p.pts, 0);
    assert_eq!(p.size(), 768);
}

/// RFC 4184 depacketizer over real frames: complete-frame payloads
/// (frame_type 0) pass through unchanged, and two-fragment payloads
/// (frame_type 1 then 3) reassemble the whole elementary stream.
#[test]
fn rtp_depacketizer_real_ac3_frames() {
    let f = &FIXTURES[0];
    let data = load_hex(f.hex);

    let mut c = Ac3RtpPayloadContext::new();
    let mut ts = 0u32;
    for &(size, _, _, pos) in f.packets {
        let frame = &data[pos as usize..pos as usize + size];
        let mut payload = vec![0u8, 1u8];
        payload.extend_from_slice(frame);
        assert_eq!(
            c.handle_packet(&mut ts, &payload, RTP_FLAG_MARKER)
                .unwrap()
                .as_deref(),
            Some(frame)
        );
    }

    let mut c = Ac3RtpPayloadContext::new();
    let mut reassembled = Vec::new();
    for (i, &(size, _, _, pos)) in f.packets.iter().enumerate() {
        let frame = &data[pos as usize..pos as usize + size];
        let (head, tail) = frame.split_at(size / 2);
        let mut ts = i as u32 * 2880;
        let mut first = vec![1u8, 2u8]; // frame_type 1, two fragments
        first.extend_from_slice(head);
        assert_eq!(
            c.handle_packet(&mut ts, &first, 0).unwrap_err(),
            AVERROR_EAGAIN
        );
        let mut last = vec![3u8, 2u8]; // continuation, marker
        last.extend_from_slice(tail);
        let out = c
            .handle_packet(&mut ts, &last, RTP_FLAG_MARKER)
            .unwrap()
            .unwrap();
        assert_eq!(out, frame);
        reassembled.extend_from_slice(&out);
    }
    assert_eq!(reassembled, data);
}

/// The table is the literal `ff_ac3_channel_layout_tab` (uint16_t values).
#[test]
fn channel_layout_table_literal() {
    assert_eq!(
        AC3_CHANNEL_LAYOUT_TAB,
        [0x3, 0x4, 0x3, 0x7, 0x103, 0x107, 0x603, 0x607]
    );
}
