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
//!
//! The VBR fixtures under `tests/vbr` are chains of real frames with mixed
//! bit rates (four 192 kbit/s frames, then three 384 kbit/s frames) built by
//! concatenating the first frames of the two stereo fixtures. They pin
//! the `avformat_find_stream_info()` bit-rate/duration chain: AC-3 averages
//! the parser bit rates (256000 here, over all frames but the last), E-AC-3
//! keeps the first frame's rate (192000), and the duration is estimated from
//! the file size and that rate.
//!
//! `tests/ac3/swapped.ac3.hex` is every 16-bit word of `stereo.ac3` swapped
//! (0x770B syncword). ffprobe 9.1 reports the same stream/format fields as for
//! the unswapped file, and `ffmpeg -c copy` remuxes it byte-identically.

#![allow(clippy::unreadable_literal)]

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_formats_ac3::{
    AC3_CHANNEL_LAYOUT_TAB, AVERROR_EAGAIN, Ac3Demuxer, Ac3Muxer, Ac3RtpPayloadContext, Eac3Muxer,
    RTP_FLAG_MARKER,
};
use rustmpeg_util::{AV_NOPTS_VALUE, AV_SAMPLE_FMT_FLTP, AVERROR_EOF, AVRational, pkt_flag};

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
    Fixture {
        // 4 x 192 kbit/s stereo frames + 3 x 384 kbit/s stereo frames.
        // Parser average over the first 6 frames: 256000; duration
        // 7680 * 8 * 90000 / 256000 = 21600 (0.24 s).
        name: "vbr.ac3",
        hex: "tests/vbr/vbr.ac3.hex",
        format_name: "ac3",
        format_long_name: "raw AC-3",
        codec_id: AV_CODEC_ID_AC3,
        sample_rate: 48000,
        channels: 2,
        layout_mask: 0x3,
        bit_rate: 256000,
        duration_ts: 21600,
        duration_us: 240000,
        packets: &[
            (768, 0, 2880, 0),
            (768, 2880, 2880, 768),
            (768, 5760, 2880, 1536),
            (768, 8640, 2880, 2304),
            (1536, 11520, 2880, 3072),
            (1536, 14400, 2880, 4608),
            (1536, 17280, 2880, 6144),
        ],
    },
    Fixture {
        // Same frame mix in E-AC-3: the parser does not average, so the
        // first frame's 192000 drives the duration 7680 * 8 * 90000 /
        // 192000 = 28800 (0.32 s).
        name: "vbr.eac3",
        hex: "tests/vbr/vbr.eac3.hex",
        format_name: "eac3",
        format_long_name: "raw E-AC-3",
        codec_id: AV_CODEC_ID_EAC3,
        sample_rate: 48000,
        channels: 2,
        layout_mask: 0x3,
        bit_rate: 192000,
        duration_ts: 28800,
        duration_us: 320000,
        packets: &[
            (768, 0, 2880, 0),
            (768, 2880, 2880, 768),
            (768, 5760, 2880, 1536),
            (768, 8640, 2880, 2304),
            (1536, 11520, 2880, 3072),
            (1536, 14400, 2880, 4608),
            (1536, 17280, 2880, 6144),
        ],
    },
    Fixture {
        // Every 16-bit word of stereo.ac3 swapped (0x770B syncword). The
        // probe and the parser's ac3_sync() detect the word order, but the
        // parser's parameter block uses avpriv_ac3_parse_header() (big-endian
        // only) so nothing ever commits; the probe decoder byte-swaps the
        // frame before decoding, which leaves the same stream fields as
        // stereo.ac3. ffprobe 9.1 reports identical values for the swapped
        // file and the passthrough remux is byte-identical.
        name: "swapped.ac3",
        hex: "tests/ac3/swapped.ac3.hex",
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
    let mut mctx = AVFormatContext::new("out.ac3");
    mctx.new_stream().codecpar = ctx.streams[0].codecpar.clone();
    let mut mux: Box<dyn OutputFormat> = if f.codec_id == AV_CODEC_ID_EAC3 {
        Box::new(Eac3Muxer::new())
    } else {
        Box::new(Ac3Muxer::new())
    };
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

/// Mixed-bit-rate chain: AC-3 averages the parser bit rates, E-AC-3 keeps
/// the first frame's, and the duration comes from the file size / bit rate
/// (not from the frame durations).
#[test]
fn oracle_ac3_vbr_bit_rate() {
    check(&FIXTURES[4]);
}

#[test]
fn oracle_eac3_vbr_bit_rate() {
    check(&FIXTURES[5]);
}

/// Byte-swapped AC-3: the probe parser and the parser's sync search accept
/// the 0x770B word order, the parameter block never commits, and the probe
/// decoder byte-swaps before decoding. ffprobe 9.1 reports the same stream
/// fields as for stereo.ac3 and `-c copy` remuxes the file unchanged.
#[test]
fn oracle_ac3_byte_swapped() {
    check(&FIXTURES[6]);
}

/// Expected stream/format/context fields of a mixed-chain file.
struct Mixed {
    format_name: &'static str,
    codec_id: i32,
    sample_rate: i32,
    channels: i32,
    layout_mask: u64,
    bit_rate: i64,
    duration_ts: i64,
    duration_us: i64,
    sizes: &'static [usize],
    durations: &'static [i64],
}

/// Build the (size, pts, duration, pos) packet list from the per-frame sizes
/// and durations (pts is the running sum, exactly as the parser emits them).
fn packet_list(sizes: &[usize], durations: &[i64]) -> Vec<Pkt> {
    let mut pts = 0i64;
    let mut pos = 0i64;
    sizes
        .iter()
        .zip(durations)
        .map(|(&size, &duration)| {
            let p = (size, pts, duration, pos);
            pts += duration;
            pos += size as i64;
            p
        })
        .collect()
}

fn check_mixed(name: &str, data: &[u8], f: &Mixed) {
    assert_eq!(Ac3Demuxer::probe_bytes(data), 52, "{name} probe");
    // The probe latch selects the raw demuxer: E-AC-3 wins whenever a chain
    // contains one E-AC-3 frame, even if the file starts with AC-3.
    let expect_eac3 = f.codec_id == AV_CODEC_ID_EAC3;
    assert_eq!(
        Ac3Demuxer::probe_eac3_bytes(data) != 0,
        expect_eac3,
        "{name} eac3 probe"
    );
    assert_eq!(
        Ac3Demuxer::probe_ac3_bytes(data) != 0,
        !expect_eac3,
        "{name} ac3 probe"
    );

    let mut d = Ac3Demuxer::new();
    let mut ctx = AVFormatContext::new(name);
    let mut io = MemoryIo::from_slice(data);
    d.read_header(&mut ctx, &mut io)
        .unwrap_or_else(|e| panic!("{name} header: {e}"));

    assert_eq!(ctx.format_name, f.format_name, "{name} fmt name");
    assert_eq!(ctx.start_time, 0, "{name} ctx start");
    assert_eq!(ctx.duration, f.duration_us, "{name} ctx duration");
    assert_eq!(ctx.bit_rate, f.bit_rate, "{name} ctx bitrate");

    let st = &ctx.streams[0];
    assert_eq!(st.codecpar.codec_id, f.codec_id, "{name} codec");
    assert_eq!(st.codecpar.sample_rate, f.sample_rate, "{name} rate");
    assert_eq!(st.codecpar.ch_layout.nb_channels, f.channels, "{name} ch");
    assert_eq!(st.codecpar.ch_layout.mask, f.layout_mask, "{name} mask");
    assert_eq!(st.codecpar.bit_rate, f.bit_rate, "{name} st bitrate");
    assert_eq!(st.duration, f.duration_ts, "{name} duration_ts");

    let mut packets = Vec::new();
    for (i, &(size, pts, dur, pos)) in packet_list(f.sizes, f.durations).iter().enumerate() {
        let p = d
            .read_packet(&mut ctx, &mut io)
            .unwrap_or_else(|e| panic!("{name} pkt {i}: {e}"));
        assert_eq!(p.size(), size, "{name} pkt {i} size");
        assert_eq!(p.pts, pts, "{name} pkt {i} pts");
        assert_eq!(p.dts, pts, "{name} pkt {i} dts");
        assert_eq!(p.duration, dur, "{name} pkt {i} duration");
        assert_eq!(p.pos, pos, "{name} pkt {i} pos");
        assert_eq!(
            p.data(),
            &data[pos as usize..pos as usize + size],
            "{name} pkt {i} data"
        );
        packets.push(p);
    }
    assert_eq!(
        d.read_packet(&mut ctx, &mut io).unwrap_err(),
        AVERROR_EOF,
        "{name} eof"
    );

    // Passthrough muxer: the ffmpeg 9.1 remux is byte-identical.
    let mut out = MemoryIo::new_writable();
    let mut mctx = AVFormatContext::new("out");
    mctx.new_stream().codecpar = ctx.streams[0].codecpar.clone();
    let mut mux: Box<dyn OutputFormat> = if expect_eac3 {
        Box::new(Eac3Muxer::new())
    } else {
        Box::new(Ac3Muxer::new())
    };
    mux.write_header(&mut mctx, &mut out).unwrap();
    for p in &packets {
        mux.write_packet(&mut mctx, &mut out, p).unwrap();
    }
    mux.write_trailer(&mut mctx, &mut out).unwrap();
    assert_eq!(out.into_bytes(), data, "{name} remux");
}

/// Mixed chains built from the embedded frames. Upstream probes the whole
/// file and latches E-AC-3 as soon as a chain contains one E-AC-3 frame, so a
/// file starting with AC-3 can still open as the `eac3` demuxer. The stream
/// fields then come from different frames:
/// * `sample_rate` - the last parser-committed frame (all but the final
///   flushed one);
/// * `ch_layout` - the last committed frame for AC-3 (the parser sets it) but
///   the first decoded frame for E-AC-3 (the parser skips it; the probe
///   decoder stops once the parameters are complete);
/// * `bit_rate` - the AC-3 parser average, or the first decoded frame's rate
///   for E-AC-3 (the parser skips the average).
///
/// Values are ffprobe 9.1 output for the composed bytes.
#[test]
fn oracle_mixed_chains() {
    const ST_PKTS: &[usize] = &[768, 768, 768, 768, 1536, 1536, 1536];
    const SU_PKTS: &[usize] = &[1536, 1536, 1536, 1536, 768, 768, 768];
    const RATE_PKTS: &[usize] = &[768, 768, 768, 768, 836, 836, 836];
    const D_48K: &[i64] = &[2880, 2880, 2880, 2880, 2880, 2880, 2880];
    const D_MIXED: &[i64] = &[2880, 2880, 2880, 2880, 3134, 3134, 3134];

    let plain_stereo = load_hex("tests/ac3/stereo.ac3.hex");
    let plain_surround = load_hex("tests/ac3/surround51.ac3.hex");
    let enhanced_stereo = load_hex("tests/eac3/stereo.eac3.hex");
    let enhanced_surround = load_hex("tests/eac3/surround51.eac3.hex");
    let f441 = load_hex("tests/mixed/frame_44100.ac3.hex");

    let mut layout = plain_stereo[..4 * 768].to_vec();
    layout.extend_from_slice(&plain_surround[..3 * 1536]);
    let mut layout_rev = plain_surround[..4 * 1536].to_vec();
    layout_rev.extend_from_slice(&plain_stereo[..3 * 768]);
    let mut rate = plain_stereo[..4 * 768].to_vec();
    for _ in 0..3 {
        rate.extend_from_slice(&f441);
    }
    let mut ac3_eac3 = plain_stereo[..4 * 768].to_vec();
    ac3_eac3.extend_from_slice(&enhanced_surround[..3 * 1536]);
    let mut ac3_eac3_rev = plain_surround[..4 * 1536].to_vec();
    ac3_eac3_rev.extend_from_slice(&enhanced_stereo[..3 * 768]);

    let cases: Vec<(&str, Vec<u8>, Mixed)> = vec![
        (
            "mix_layout.ac3",
            layout,
            Mixed {
                format_name: "ac3",
                codec_id: AV_CODEC_ID_AC3,
                sample_rate: 48000,
                channels: 6,
                layout_mask: 0x60F,
                bit_rate: 256000,
                duration_ts: 21600,
                duration_us: 240000,
                sizes: ST_PKTS,
                durations: D_48K,
            },
        ),
        (
            "mix_layout_rev.ac3",
            layout_rev,
            Mixed {
                format_name: "ac3",
                codec_id: AV_CODEC_ID_AC3,
                sample_rate: 48000,
                channels: 2,
                layout_mask: 0x3,
                bit_rate: 320000,
                duration_ts: 19008,
                duration_us: 211200,
                sizes: SU_PKTS,
                durations: D_48K,
            },
        ),
        (
            "mix_rate.ac3",
            rate,
            Mixed {
                format_name: "ac3",
                codec_id: AV_CODEC_ID_AC3,
                sample_rate: 44100,
                channels: 2,
                layout_mask: 0x3,
                bit_rate: 192000,
                duration_ts: 20925,
                duration_us: 232500,
                sizes: RATE_PKTS,
                durations: D_MIXED,
            },
        ),
        (
            "mix_ac3_eac3.bin",
            ac3_eac3,
            Mixed {
                format_name: "eac3",
                codec_id: AV_CODEC_ID_EAC3,
                sample_rate: 48000,
                channels: 2,
                layout_mask: 0x3,
                bit_rate: 192000,
                duration_ts: 28800,
                duration_us: 320000,
                sizes: ST_PKTS,
                durations: D_48K,
            },
        ),
        (
            "mix_ac3_eac3_rev.bin",
            ac3_eac3_rev,
            Mixed {
                format_name: "eac3",
                codec_id: AV_CODEC_ID_EAC3,
                sample_rate: 48000,
                channels: 6,
                layout_mask: 0x60F,
                bit_rate: 384000,
                duration_ts: 15840,
                duration_us: 176000,
                sizes: SU_PKTS,
                durations: D_48K,
            },
        ),
        // E-AC-3 stream with a sample-rate change: the parser still updates
        // avctx->sample_rate on every committed frame (48 kHz frames, then
        // 44.1 kHz AC-3 ones), while layout and bit rate stay from frame 0.
        (
            "mix_eac3_ac3_rate.bin",
            {
                let mut d = enhanced_stereo[..4 * 768].to_vec();
                for _ in 0..3 {
                    d.extend_from_slice(&f441);
                }
                d
            },
            Mixed {
                format_name: "eac3",
                codec_id: AV_CODEC_ID_EAC3,
                sample_rate: 44100,
                channels: 2,
                layout_mask: 0x3,
                bit_rate: 192000,
                duration_ts: 20925,
                duration_us: 232500,
                sizes: RATE_PKTS,
                durations: D_MIXED,
            },
        ),
    ];

    for (name, data, f) in &cases {
        check_mixed(name, data, f);
    }
}

/// Parser commit quirks, verified with ffprobe 9.1 on one-frame files: a
/// single frame ending exactly at EOF is accounted (the parse call that
/// finds its sync also flushes it), while trailing bytes make the parser
/// bail before committing the header, so no bit rate or duration is set.
#[test]
fn single_frame_bit_rate_matches_parser_quirks() {
    let data = load_hex(FIXTURES[0].hex); // stereo.ac3
    let frame = &data[..768];

    let mut d = Ac3Demuxer::new();
    let mut ctx = AVFormatContext::new("one.ac3");
    let mut io = MemoryIo::from_slice(frame);
    d.read_header(&mut ctx, &mut io).unwrap();
    assert_eq!(ctx.streams[0].codecpar.bit_rate, 192000);
    assert_eq!(ctx.streams[0].codecpar.sample_rate, 48000);
    assert_eq!(ctx.streams[0].codecpar.ch_layout.nb_channels, 2);
    assert_eq!(ctx.streams[0].codecpar.ch_layout.mask, 0x3);
    assert_eq!(ctx.streams[0].duration, 2880);
    assert_eq!(ctx.duration, 32000);
    assert_eq!(ctx.bit_rate, 192000);

    let mut padded = frame.to_vec();
    padded.extend_from_slice(&[0u8; 100]);
    let mut d = Ac3Demuxer::new();
    let mut ctx = AVFormatContext::new("one_pad.ac3");
    let mut io = MemoryIo::from_slice(&padded);
    d.read_header(&mut ctx, &mut io).unwrap();
    // The frame is never committed (trailing bytes) and the probe decoder
    // fails after setting only the layout, so ffprobe 9.1 shows sample_rate 0,
    // stereo, no bit rate and no duration.
    assert_eq!(ctx.streams[0].codecpar.bit_rate, 0);
    assert_eq!(ctx.streams[0].codecpar.sample_rate, 0);
    assert_eq!(ctx.streams[0].codecpar.ch_layout.nb_channels, 2);
    assert_eq!(ctx.streams[0].codecpar.ch_layout.mask, 0x3);
    assert_eq!(ctx.streams[0].duration, AV_NOPTS_VALUE);
    assert_eq!(ctx.duration, AV_NOPTS_VALUE);
    assert_eq!(ctx.bit_rate, 0);
}

/// Upstream has separate `ac3` and `eac3` raw muxers, each restricted to its
/// own codec (`FF_OFMT_FLAG_ONLY_DEFAULT_CODECS`). ffmpeg 9.1 rejects the
/// mismatch with `AVERROR(EINVAL)`: "ac3 muxer supports only codec ac3 for
/// type audio" / "eac3 muxer supports only codec eac3 for type audio", then
/// "Could not write header (incorrect codec parameters ?): Invalid argument".
#[test]
fn muxer_codec_restriction_matches_upstream() {
    for (codec, ac3_ok, eac3_ok) in [
        (AV_CODEC_ID_AC3, true, false),
        (AV_CODEC_ID_EAC3, false, true),
    ] {
        let mut out = MemoryIo::new_writable();

        let mut mctx = AVFormatContext::new("out.ac3");
        mctx.new_stream().codecpar.codec_id = codec;
        let mut m = Ac3Muxer::new();
        let r = m.write_header(&mut mctx, &mut out);
        if ac3_ok {
            r.unwrap();
            assert_eq!(mctx.format_name, "ac3");
            assert_eq!(mctx.format_long_name, "raw AC-3");
        } else {
            assert_eq!(r.unwrap_err(), -22, "ac3 muxer must reject codec {codec}");
        }

        let mut mctx = AVFormatContext::new("out.eac3");
        mctx.new_stream().codecpar.codec_id = codec;
        let mut m = Eac3Muxer::new();
        let r = m.write_header(&mut mctx, &mut out);
        if eac3_ok {
            r.unwrap();
            assert_eq!(mctx.format_name, "eac3");
            assert_eq!(mctx.format_long_name, "raw E-AC-3");
        } else {
            assert_eq!(r.unwrap_err(), -22, "eac3 muxer must reject codec {codec}");
        }
    }

    // p.mime_type / p.extensions (libavformat/rawenc.c).
    assert_eq!(Ac3Muxer::MIME_TYPE, "audio/x-ac3");
    assert_eq!(Ac3Muxer::EXTENSIONS, "ac3");
    assert_eq!(Eac3Muxer::MIME_TYPE, "audio/x-eac3");
    assert_eq!(Eac3Muxer::EXTENSIONS, "eac3,ec3");

    // write_packet before write_header is rejected as well.
    let mut out = MemoryIo::new_writable();
    let mut mctx = AVFormatContext::new("out.eac3");
    let pkt = rustmpeg_util::AVPacket::new(&[0u8; 16]);
    assert_eq!(
        Eac3Muxer::new()
            .write_packet(&mut mctx, &mut out, &pkt)
            .unwrap_err(),
        -22
    );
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

/// A demuxer case whose probe score is not the full extension score, with
/// every expected value taken from ffprobe 9.1.
struct ProbeCase {
    name: &'static str,
    hex: &'static str,
    /// `ac3_eac3_probe()` score for the combined single demuxer.
    probe: i32,
    format_name: &'static str,
    codec_id: i32,
    sample_rate: i32,
    channels: i32,
    layout_mask: u64,
    /// `AVCodecParameters.bit_rate` (N/A -> 0).
    bit_rate: i64,
    /// `AVFormatContext.bit_rate` after `update_stream_timings()`.
    format_bit_rate: i64,
    duration_ts: i64,
    duration_us: i64,
    packets: &'static [Pkt],
}

fn check_with_probe(f: &ProbeCase) {
    let data = load_hex(f.hex);
    assert_eq!(Ac3Demuxer::probe_bytes(&data), f.probe, "{} probe", f.name);

    let mut d = Ac3Demuxer::new();
    let mut ctx = AVFormatContext::new(f.name);
    let mut io = MemoryIo::from_slice(&data);
    d.read_header(&mut ctx, &mut io)
        .unwrap_or_else(|e| panic!("{} header: {e}", f.name));

    assert_eq!(ctx.format_name, f.format_name, "{} fmt name", f.name);
    assert_eq!(ctx.start_time, 0, "{} ctx start", f.name);
    assert_eq!(ctx.duration, f.duration_us, "{} ctx duration", f.name);
    assert_eq!(ctx.bit_rate, f.format_bit_rate, "{} ctx bitrate", f.name);

    let st = &ctx.streams[0];
    assert_eq!(st.codecpar.codec_id, f.codec_id, "{} codec", f.name);
    assert_eq!(st.codecpar.sample_rate, f.sample_rate, "{} rate", f.name);
    assert_eq!(
        st.codecpar.ch_layout.nb_channels, f.channels,
        "{} ch",
        f.name
    );
    assert_eq!(st.codecpar.ch_layout.mask, f.layout_mask, "{} mask", f.name);
    assert_eq!(st.codecpar.bit_rate, f.bit_rate, "{} st bitrate", f.name);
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

    // The packets tile the whole input, so the passthrough muxer reproduces
    // the file byte for byte (ffmpeg 9.1 `-c copy`).
    let mut out = MemoryIo::new_writable();
    let mut mctx = AVFormatContext::new("out");
    mctx.new_stream().codecpar = ctx.streams[0].codecpar.clone();
    let mut mux: Box<dyn OutputFormat> = if f.codec_id == AV_CODEC_ID_EAC3 {
        Box::new(Eac3Muxer::new())
    } else {
        Box::new(Ac3Muxer::new())
    };
    mux.write_header(&mut mctx, &mut out).unwrap();
    for p in &packets {
        mux.write_packet(&mut mctx, &mut out, p).unwrap();
    }
    mux.write_trailer(&mut mctx, &mut out).unwrap();
    assert_eq!(out.into_bytes(), data, "{} remux", f.name);
}

/// Parser packet assembly: dependent E-AC-3 substreams are folded into their
/// independent frame's packet, and everything after the last frame ends up in
/// the final flushed packet.
///
/// * `super_two` - two `[independent + dependent]` superframes: no packet can
///   be committed (the parameter block stops at the dependent header), so
///   sample rate and bit rate stay unset and every packet has no timestamp.
/// * `super_plain` - a superframe then a plain frame: the plain frame is only
///   flushed at EOF, so nothing is committed either, but the probe decoder
///   decodes it and leaves its sample rate / bit rate.
/// * `super_surround` - the channel layout comes from the independent frame
///   (5.1), not from the mono dependent substreams, with no sample rate.
/// * `one_junk` - the single packet is the frame plus trailing junk; the
///   probe decoder fails on the junk, leaving only the layout.
/// * `two_junk` - the second packet is the last frame plus junk and keeps the
///   previous packet's duration; the duration estimate uses the file size.
/// * `frame_junk_frame` - junk between frames: the first packet holds
///   `frame + junk` and neither commits, but the probe decoder accepts the
///   first frame (the 16-byte tail is padding) so the 1536-sample fallback
///   duration is used for both packets.
/// * `trunc` - a truncated final frame is flushed with its real size and the
///   previous duration.
///
/// All values are ffprobe 9.1 output for the composed bytes.
#[test]
fn oracle_superframes_and_trailing_junk() {
    const SUPER_TWO: &[(usize, i64, i64, i64)] =
        &[(832, AV_NOPTS_VALUE, 0, 0), (832, AV_NOPTS_VALUE, 0, 832)];
    const SUPER_PLAIN: &[(usize, i64, i64, i64)] =
        &[(832, AV_NOPTS_VALUE, 0, 0), (768, AV_NOPTS_VALUE, 0, 832)];
    const SUPER_SURROUND: &[(usize, i64, i64, i64)] = &[
        (1600, AV_NOPTS_VALUE, 0, 0),
        (1600, AV_NOPTS_VALUE, 0, 1600),
    ];
    const ONE_JUNK: &[(usize, i64, i64, i64)] = &[(868, AV_NOPTS_VALUE, 0, 0)];
    const TWO_JUNK: &[(usize, i64, i64, i64)] = &[(768, 0, 2880, 0), (868, 2880, 2880, 768)];
    const FRAME_JUNK_FRAME: &[(usize, i64, i64, i64)] =
        &[(784, 0, 2880, 0), (768, 2880, 2880, 784)];
    const TRUNC: &[(usize, i64, i64, i64)] = &[(768, 0, 2880, 0), (500, 2880, 2880, 768)];

    let cases = [
        ProbeCase {
            name: "super_two.eac3",
            hex: "tests/super/super_two.eac3.hex",
            probe: 1,
            format_name: "eac3",
            codec_id: AV_CODEC_ID_EAC3,
            sample_rate: 0,
            channels: 2,
            layout_mask: 0x3,
            bit_rate: 0,
            format_bit_rate: 0,
            duration_ts: AV_NOPTS_VALUE,
            duration_us: AV_NOPTS_VALUE,
            packets: SUPER_TWO,
        },
        ProbeCase {
            name: "super_plain.eac3",
            hex: "tests/super/super_plain.eac3.hex",
            probe: 1,
            format_name: "eac3",
            codec_id: AV_CODEC_ID_EAC3,
            sample_rate: 48000,
            channels: 2,
            layout_mask: 0x3,
            bit_rate: 192000,
            format_bit_rate: 191999,
            duration_ts: 6000,
            duration_us: 66667,
            packets: SUPER_PLAIN,
        },
        ProbeCase {
            name: "super_surround.eac3",
            hex: "tests/super/super_surround.eac3.hex",
            probe: 1,
            format_name: "eac3",
            codec_id: AV_CODEC_ID_EAC3,
            sample_rate: 0,
            channels: 6,
            layout_mask: 0x60F,
            bit_rate: 0,
            format_bit_rate: 0,
            duration_ts: AV_NOPTS_VALUE,
            duration_us: AV_NOPTS_VALUE,
            packets: SUPER_SURROUND,
        },
        ProbeCase {
            name: "one_junk.ac3",
            hex: "tests/junk/one_junk.ac3.hex",
            probe: 1,
            format_name: "ac3",
            codec_id: AV_CODEC_ID_AC3,
            sample_rate: 0,
            channels: 2,
            layout_mask: 0x3,
            bit_rate: 0,
            format_bit_rate: 0,
            duration_ts: AV_NOPTS_VALUE,
            duration_us: AV_NOPTS_VALUE,
            packets: ONE_JUNK,
        },
        ProbeCase {
            name: "two_junk.ac3",
            hex: "tests/junk/two_junk.ac3.hex",
            probe: 1,
            format_name: "ac3",
            codec_id: AV_CODEC_ID_AC3,
            sample_rate: 48000,
            channels: 2,
            layout_mask: 0x3,
            bit_rate: 192000,
            format_bit_rate: 191999,
            duration_ts: 6135,
            duration_us: 68167,
            packets: TWO_JUNK,
        },
        ProbeCase {
            name: "frame_junk_frame.ac3",
            hex: "tests/junk/frame_junk_frame.ac3.hex",
            probe: 1,
            format_name: "ac3",
            codec_id: AV_CODEC_ID_AC3,
            sample_rate: 48000,
            channels: 2,
            layout_mask: 0x3,
            bit_rate: 192000,
            format_bit_rate: 191999,
            duration_ts: 5820,
            duration_us: 64667,
            packets: FRAME_JUNK_FRAME,
        },
        ProbeCase {
            name: "trunc.ac3",
            hex: "tests/junk/trunc.ac3.hex",
            probe: 1,
            format_name: "ac3",
            codec_id: AV_CODEC_ID_AC3,
            sample_rate: 48000,
            channels: 2,
            layout_mask: 0x3,
            bit_rate: 192000,
            format_bit_rate: 192001,
            duration_ts: 4755,
            duration_us: 52833,
            packets: TRUNC,
        },
    ];
    for f in &cases {
        check_with_probe(f);
    }
}
