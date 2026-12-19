//! Differential oracle tests against `FFmpeg` 9.1 (Gyan full build).
//!
//! Fixture bytes are embedded as hex under `tests/fixtures` and were produced
//! at dev time with (scratch dir, then converted to hex):
//!
//! ```text
//! # raw encoder output
//! ffmpeg -f lavfi -i "color=c=black:size=720x480:rate=30000/1001:duration=0.04" -c:v mpeg2video -f gxf raw.gxf
//! # (PAL: size=720x576 rate=25, MJPEG: -c:v mjpeg, MPEG-1: -c:v mpeg1video,
//! #  audio-only: sine 48000 Hz -> -ac 1 -c:a pcm_s16le,
//! #  A/V: both inputs, video first,
//! #  timecode: -metadata timecode=01:02:03:04)
//! # one remux so the muxer's bit_rate-derived "Br" field is 0 ...
//! ffmpeg -i raw.gxf -c copy -f gxf fixture.gxf
//! # ... and the fixture is a remux fixed point:
//! ffmpeg -i fixture.gxf -c copy -f gxf check.gxf   # check.gxf == fixture.gxf
//! # creation_time (the demuxer does not recover it, so the oracle test
//! # supplies it again; output path after the last '/' must match):
//! ffmpeg -i raw.gxf -c copy -metadata creation_time=2020-01-01T00:00:00Z -f gxf gxf_creation_time.gxf
//! ffmpeg -i in/gxf_creation_time.gxf -c copy -metadata creation_time=2020-01-01T00:00:00Z -f gxf chk/gxf_creation_time.gxf
//! ```
//!
//! Expected stream values below are ffprobe 9.1 output for those files (the
//! `StreamExpect` fields are exactly the ones `gxf_read_header`/`get_sindex`
//! can produce). Since each fixture is a remux fixed point, the mux
//! assertions compare our output against the embedded fixture bytes directly
//! (`ffmpeg -i fixture -c copy -f gxf out.gxf` with `out.gxf` named like the
//! fixture reproduces it byte for byte).
//!
//! Deliberate demuxer expectations that differ from ffprobe's display:
//! - `pts` is always `AV_NOPTS_VALUE` and `duration` is 0 (except DV): the
//!   values ffprobe shows (`pts`, `duration`, keyframe flags) are produced by
//!   the MPEG/JPEG parser and `compute_pkt_fields`, which are outside this
//!   crate. `gxf_packet` itself only sets `dts`, `stream_index` and the
//!   payload (see the crate docs).
//! - `width`/`height` are parser-derived too; the muxer needs `height`, so the
//!   oracle value is supplied to it explicitly in [`remux`].

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_formats_gxf::{GxfDemuxer, GxfInterleaver, GxfMuxer};
use rustmpeg_util::{av_dict_set, AVPacket, AVRational, AV_NOPTS_VALUE, AVERROR_EOF};

/// One expected `AVStream` as far as the GXF demuxer fills it.
#[derive(Clone, Copy)]
struct StreamExpect {
    codec_type: i32,
    codec_id: i32,
    time_base: AVRational,
    start_time: i64,
    duration: i64,
    sample_rate: i32,
    channels: i32,
    bits_per_coded_sample: i32,
    bit_rate: i64,
    block_align: i32,
}

impl StreamExpect {
    const fn new(codec_type: i32, codec_id: i32, time_base: AVRational) -> Self {
        Self {
            codec_type,
            codec_id,
            time_base,
            start_time: AV_NOPTS_VALUE,
            duration: AV_NOPTS_VALUE,
            sample_rate: 0,
            channels: 0,
            bits_per_coded_sample: 0,
            bit_rate: 0,
            block_align: 0,
        }
    }

    const fn timing(mut self, start_time: i64, duration: i64) -> Self {
        self.start_time = start_time;
        self.duration = duration;
        self
    }

    const fn audio(
        mut self,
        sample_rate: i32,
        channels: i32,
        bits: i32,
        bit_rate: i64,
        block_align: i32,
    ) -> Self {
        self.sample_rate = sample_rate;
        self.channels = channels;
        self.bits_per_coded_sample = bits;
        self.bit_rate = bit_rate;
        self.block_align = block_align;
        self
    }
}

/// `(stream_index, size, dts, pos)` - the fields `gxf_packet` sets.
type Pkt = (i32, usize, i64, i64);

struct Fixture {
    name: &'static str,
    hex: &'static str,
    /// Decoder/parser-derived geometry (see the module docs); used when
    /// re-muxing.
    height: i32,
    /// Parser/`avformat_find_stream_info`-derived video bit rate, which the
    /// GXF demuxer itself never sets but `gxfenc` writes into its MPEG
    /// auxiliary data (`Br`); 0 when the oracle muxer saw none.
    video_bit_rate: i64,
    /// `creation_time` metadata handed to the muxer (the GXF demuxer, like
    /// upstream, does not recover it from the UMF packet).
    creation_time: Option<&'static str>,
    streams: &'static [StreamExpect],
    packets: &'static [Pkt],
    timecode: Option<&'static str>,
    timecode_at_mark_in: Option<&'static str>,
    timecode_at_mark_out: Option<&'static str>,
}

const FIXTURES: &[Fixture] = &[
    Fixture {
        name: "gxf_ntsc_1f.gxf",
        hex: "tests/fixtures/gxf_ntsc_1f.gxf.hex",
        height: 480,
        video_bit_rate: 0,
        streams: &[
            StreamExpect::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_MPEG2VIDEO, AVRational::new(1001, 60000)).timing(0, 4),
            StreamExpect::new(AVMEDIA_TYPE_DATA, AV_CODEC_ID_NONE, AVRational::new(1001, 60000)).timing(0, 4),
        ],
        packets: &[(0, 5300, 0, 4796), (0, 288, 2, 10128)],
        creation_time: None,
        timecode: Some("00:00:00:00"),
        timecode_at_mark_in: Some("00:00:00:00"),
        timecode_at_mark_out: Some("00:00:00:02"),
    },
    Fixture {
        name: "gxf_pal_2f.gxf",
        hex: "tests/fixtures/gxf_pal_2f.gxf.hex",
        height: 576,
        video_bit_rate: 0,
        streams: &[
            StreamExpect::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_MPEG2VIDEO, AVRational::new(1, 50)).timing(0, 4),
            StreamExpect::new(AVMEDIA_TYPE_DATA, AV_CODEC_ID_NONE, AVRational::new(1, 50)).timing(0, 4),
        ],
        packets: &[(0, 6348, 0, 4796), (0, 344, 2, 11176)],
        creation_time: None,
        timecode: Some("00:00:00:00"),
        timecode_at_mark_in: Some("00:00:00:00"),
        timecode_at_mark_out: Some("00:00:00:02"),
    },
    Fixture {
        name: "gxf_mjpeg.gxf",
        hex: "tests/fixtures/gxf_mjpeg.gxf.hex",
        height: 480,
        video_bit_rate: 0,
        streams: &[
            StreamExpect::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_MJPEG, AVRational::new(1001, 60000)).timing(0, 4),
            StreamExpect::new(AVMEDIA_TYPE_DATA, AV_CODEC_ID_NONE, AVRational::new(1001, 60000)).timing(0, 4),
        ],
        packets: &[(0, 2248, 0, 4692), (0, 2248, 2, 6972)],
        creation_time: None,
        timecode: Some("00:00:00:00"),
        timecode_at_mark_in: Some("00:00:00:00"),
        timecode_at_mark_out: Some("00:00:00:02"),
    },
    Fixture {
        name: "gxf_mpeg1.gxf",
        hex: "tests/fixtures/gxf_mpeg1.gxf.hex",
        height: 480,
        video_bit_rate: 104_857_200,
        streams: &[
            StreamExpect::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_MPEG1VIDEO, AVRational::new(1001, 60000)).timing(0, 4),
            StreamExpect::new(AVMEDIA_TYPE_DATA, AV_CODEC_ID_NONE, AVRational::new(1001, 60000)).timing(0, 4),
        ],
        packets: &[(0, 5196, 0, 4804), (0, 184, 2, 10032)],
        creation_time: None,
        timecode: Some("00:00:00:00"),
        timecode_at_mark_in: Some("00:00:00:00"),
        timecode_at_mark_out: Some("00:00:00:02"),
    },
    Fixture {
        name: "gxf_audio.gxf",
        hex: "tests/fixtures/gxf_audio.gxf.hex",
        height: 0,
        video_bit_rate: 0,
        streams: &[
            StreamExpect::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S16LE, AVRational::new(1, 100))
                .timing(0, 0)
                .audio(48000, 1, 16, 768000, 2),
            StreamExpect::new(AVMEDIA_TYPE_UNKNOWN, AV_CODEC_ID_NONE, AVRational::new(1, 100)).timing(0, 0),
        ],
        packets: &[(0, 65536, 0, 4724)],
        creation_time: None,
        timecode: None,
        timecode_at_mark_in: Some("00:00:00:00"),
        timecode_at_mark_out: Some("00:00:00:00"),
    },
    Fixture {
        name: "gxf_av.gxf",
        hex: "tests/fixtures/gxf_av.gxf.hex",
        height: 480,
        video_bit_rate: 0,
        streams: &[
            StreamExpect::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_MPEG2VIDEO, AVRational::new(1001, 60000)).timing(0, 6),
            StreamExpect::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S16LE, AVRational::new(1001, 60000))
                .timing(0, 6)
                .audio(48000, 1, 16, 768000, 2),
            StreamExpect::new(AVMEDIA_TYPE_DATA, AV_CODEC_ID_NONE, AVRational::new(1001, 60000)).timing(0, 6),
        ],
        packets: &[
            (1, 65536, 0, 5020),
            (0, 5300, 0, 70588),
            (0, 288, 2, 75920),
            (0, 288, 4, 76240),
        ],
        creation_time: None,
        timecode: Some("00:00:00:00"),
        timecode_at_mark_in: Some("00:00:00:00"),
        timecode_at_mark_out: Some("00:00:00:03"),
    },
    Fixture {
        name: "gxf_timecode.gxf",
        hex: "tests/fixtures/gxf_timecode.gxf.hex",
        height: 480,
        video_bit_rate: 0,
        streams: &[
            StreamExpect::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_MPEG2VIDEO, AVRational::new(1001, 60000)).timing(0, 4),
            StreamExpect::new(AVMEDIA_TYPE_DATA, AV_CODEC_ID_NONE, AVRational::new(1001, 60000)).timing(0, 4),
        ],
        packets: &[(0, 5300, 0, 4800), (0, 288, 2, 10132)],
        creation_time: None,
        timecode: Some("01:02:03:04"),
        timecode_at_mark_in: Some("01:02:03:04"),
        timecode_at_mark_out: Some("01:02:03:06"),
    },
    Fixture {
        // `ffmpeg -i raw.gxf -c copy -metadata creation_time=2020-01-01T00:00:00Z -f gxf gxf_creation_time.gxf`
        // (then a fixed-point remux with the same -metadata; the GXF demuxer
        // does not recover creation_time, so the oracle test supplies it).
        name: "gxf_creation_time.gxf",
        hex: "tests/fixtures/gxf_creation_time.gxf.hex",
        height: 480,
        video_bit_rate: 0,
        creation_time: Some("2020-01-01T00:00:00Z"),
        streams: &[
            StreamExpect::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_MPEG2VIDEO, AVRational::new(1001, 60000)).timing(0, 4),
            StreamExpect::new(AVMEDIA_TYPE_DATA, AV_CODEC_ID_NONE, AVRational::new(1001, 60000)).timing(0, 4),
        ],
        packets: &[(0, 5300, 0, 4804), (0, 288, 2, 10136)],
        timecode: Some("00:00:00:00"),
        timecode_at_mark_in: Some("00:00:00:00"),
        timecode_at_mark_out: Some("00:00:00:02"),
    },
    Fixture {
        // `ffmpeg ... -metadata timecode=01:02:03;04 ... -f gxf gxf_timecode_drop.gxf`
        // (drop-frame timecode: the `;` separator sets the drop bit, and the
        // UMF mark-out is computed from the resulting field count).
        name: "gxf_timecode_drop.gxf",
        hex: "tests/fixtures/gxf_timecode_drop.gxf.hex",
        height: 480,
        video_bit_rate: 0,
        creation_time: None,
        streams: &[
            StreamExpect::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_MPEG2VIDEO, AVRational::new(1001, 60000)).timing(0, 4),
            StreamExpect::new(AVMEDIA_TYPE_DATA, AV_CODEC_ID_NONE, AVRational::new(1001, 60000)).timing(0, 4),
        ],
        packets: &[(0, 5300, 0, 4804), (0, 288, 2, 10136)],
        timecode: Some("01:02:03;04"),
        timecode_at_mark_in: Some("01:02:03;04"),
        timecode_at_mark_out: Some("01:02:03;06"),
    },
];

/// `ffmpeg -f s16le -ar 48000 -ac 1 -i pcm_ramp.raw -c:a copy -f gxf
/// gxf_audio_rechunk.gxf` for 40000 samples of the s16le ramp
/// `(i * 37) & 0xffff`: the muxer's `pcm_rechunk` BSF re-chunks to 32768
/// samples and pads the 7232-sample tail with zeros. Kept out of
/// [`FIXTURES`]: [`oracle_gxf_interleave`] compares the interleaver's dts
/// (audio samples) with the file's field number, which only coincide while
/// every audio packet is the first one (dts 0).
const AUDIO_RECHUNK: Fixture = Fixture {
    name: "gxf_audio_rechunk.gxf",
    hex: "tests/fixtures/gxf_audio_rechunk.gxf.hex",
    height: 0,
    video_bit_rate: 0,
    creation_time: None,
    streams: &[
        StreamExpect::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S16LE, AVRational::new(1, 100))
            .timing(0, 0)
            .audio(48000, 1, 16, 768000, 2),
        StreamExpect::new(AVMEDIA_TYPE_UNKNOWN, AV_CODEC_ID_NONE, AVRational::new(1, 100)).timing(0, 0),
    ],
    packets: &[(0, 65536, 0, 4732), (0, 65536, 0, 70300)],
    timecode: None,
    timecode_at_mark_in: Some("00:00:00:00"),
    timecode_at_mark_out: Some("00:00:00:00"),
};

fn load_hex(path: &str) -> Vec<u8> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    text.split_whitespace()
        .map(|tok| u8::from_str_radix(tok, 16).unwrap_or_else(|e| panic!("{path}: {tok:?}: {e}")))
        .collect()
}

fn diff_report(name: &str, ours: &[u8], oracle: &[u8]) -> String {
    let at = ours
        .iter()
        .zip(oracle)
        .position(|(a, b)| a != b)
        .unwrap_or(ours.len().min(oracle.len()));
    format!(
        "{name} mux mismatch: len {} vs {}, first diff at {}: ours {:02x?} oracle {:02x?}",
        ours.len(),
        oracle.len(),
        at,
        &ours[at.saturating_sub(8)..(at + 8).min(ours.len())],
        &oracle[at.saturating_sub(8)..(at + 8).min(oracle.len())]
    )
}

fn demux(f: &Fixture, data: &[u8]) -> (AVFormatContext, GxfDemuxer, Vec<AVPacket>) {
    let mut ctx = AVFormatContext::new(f.name);
    let mut io = MemoryIo::from_slice(data);
    let mut demux = GxfDemuxer::new();
    demux
        .read_header(&mut ctx, &mut io)
        .unwrap_or_else(|e| panic!("{} header: {e}", f.name));
    let mut packets = Vec::new();
    loop {
        match demux.read_packet(&mut ctx, &mut io) {
            Ok(p) => packets.push(p),
            Err(e) if e == AVERROR_EOF => break,
            Err(e) => panic!("{} packet {}: {e}", f.name, packets.len()),
        }
    }
    (ctx, demux, packets)
}

/// The mux context ffmpeg's default stream selection would produce:
/// codec-less tracks (the timecode/data "none" streams) are dropped and the
/// GXF muxer re-creates its own timecode track. Kept stream indices are
/// unchanged because those tracks always come last in the fixtures.
fn mux_context(f: &Fixture, ctx: &AVFormatContext) -> AVFormatContext {
    let mut mctx = AVFormatContext::new(f.name);
    for st in &ctx.streams {
        if st.codecpar.codec_id == AV_CODEC_ID_NONE {
            continue;
        }
        let nst = mctx.new_stream();
        nst.codecpar = st.codecpar.clone();
        if nst.codecpar.codec_type == AVMEDIA_TYPE_VIDEO {
            // width/height/bit_rate are filled by the parser/decoder
            // upstream, not by the GXF demuxer; the muxer requires the height
            // and writes bit_rate into its MPEG auxiliary data.
            nst.codecpar.height = f.height;
            nst.codecpar.bit_rate = f.video_bit_rate;
        }
    }
    mctx
}

/// Re-mux the demuxed packets and return the finished (patched) bytes.
fn remux(f: &Fixture, ctx: &AVFormatContext, packets: &[AVPacket]) -> Vec<u8> {
    let mut mctx = mux_context(f, ctx);
    // ffmpeg copies input metadata to the output context: the muxer reads
    // "timecode" from it (upstream's primary source) and "creation_time"
    // through ff_parse_creation_time_metadata. The GXF demuxer does not
    // recover creation_time from the UMF packet, so it comes from the
    // fixture description.
    mctx.metadata = ctx.metadata.clone();
    if let Some(ct) = f.creation_time {
        av_dict_set(&mut mctx.metadata, Some("creation_time"), Some(ct), 0);
    }
    let mut mux = GxfMuxer::new();
    let mut out = MemoryIo::new_writable();
    mux.write_header(&mut mctx, &mut out)
        .unwrap_or_else(|e| panic!("{} mux header: {e}", f.name));
    for p in packets {
        mux.write_packet(&mut mctx, &mut out, p)
            .unwrap_or_else(|e| panic!("{} mux pkt: {e}", f.name));
    }
    mux.write_trailer(&mut mctx, &mut out)
        .unwrap_or_else(|e| panic!("{} mux trailer: {e}", f.name));
    let mut bytes = out.into_bytes();
    mux.patch(&mut bytes);
    bytes
}

fn check(f: &Fixture) {
    let data = load_hex(f.hex);

    // --- probe
    assert_eq!(GxfDemuxer::probe_bytes(&data), 100, "{} probe", f.name);

    // --- demux header + streams
    let (ctx, demux, packets) = demux(f, &data);
    assert_eq!(ctx.streams.len(), f.streams.len(), "{} stream count", f.name);
    for (i, (st, exp)) in ctx.streams.iter().zip(f.streams).enumerate() {
        assert_eq!(st.index, i as i32, "{} st {i} index", f.name);
        assert_eq!(st.codecpar.codec_type, exp.codec_type, "{} st {i} type", f.name);
        assert_eq!(st.codecpar.codec_id, exp.codec_id, "{} st {i} codec", f.name);
        assert_eq!(st.time_base, exp.time_base, "{} st {i} tb", f.name);
        assert_eq!(st.pts_wrap_bits, 32, "{} st {i} pts_wrap_bits", f.name);
        assert_eq!(st.start_time, exp.start_time, "{} st {i} start", f.name);
        assert_eq!(st.duration, exp.duration, "{} st {i} duration", f.name);
        assert_eq!(st.codecpar.sample_rate, exp.sample_rate, "{} st {i} rate", f.name);
        assert_eq!(st.codecpar.ch_layout.nb_channels, exp.channels, "{} st {i} ch", f.name);
        assert_eq!(
            st.codecpar.bits_per_coded_sample, exp.bits_per_coded_sample,
            "{} st {i} bits", f.name
        );
        assert_eq!(st.codecpar.bit_rate, exp.bit_rate, "{} st {i} bit_rate", f.name);
        assert_eq!(st.codecpar.block_align, exp.block_align, "{} st {i} block_align", f.name);
    }

    // --- timecode metadata: the demuxer fills AVFormatContext.metadata
    // exactly like upstream's add_timecode_metadata calls; the mirror fields
    // agree.
    let meta = |key: &str| {
        ctx.metadata
            .as_ref()
            .and_then(|m| m.get(key, None, 0))
            .and_then(|e| e.value.clone())
    };
    assert_eq!(meta("timecode").as_deref(), f.timecode, "{} metadata timecode", f.name);
    assert_eq!(
        meta("timecode_at_mark_in").as_deref(),
        f.timecode_at_mark_in,
        "{} metadata timecode_at_mark_in",
        f.name
    );
    assert_eq!(
        meta("timecode_at_mark_out").as_deref(),
        f.timecode_at_mark_out,
        "{} metadata timecode_at_mark_out",
        f.name
    );
    assert_eq!(demux.timecode.as_deref(), f.timecode, "{} timecode", f.name);
    assert_eq!(
        demux.timecode_at_mark_in.as_deref(),
        f.timecode_at_mark_in,
        "{} timecode_at_mark_in",
        f.name
    );
    assert_eq!(
        demux.timecode_at_mark_out.as_deref(),
        f.timecode_at_mark_out,
        "{} timecode_at_mark_out",
        f.name
    );

    // --- packets (size/dts/pos; pts and duration are parser territory)
    assert_eq!(packets.len(), f.packets.len(), "{} packet count", f.name);
    for (i, (p, &(stream, size, dts, pos))) in packets.iter().zip(f.packets).enumerate() {
        assert_eq!(p.stream_index, stream, "{} pkt {i} stream", f.name);
        assert_eq!(p.data().len(), size, "{} pkt {i} size", f.name);
        assert_eq!(p.pts, AV_NOPTS_VALUE, "{} pkt {i} pts", f.name);
        assert_eq!(p.dts, dts, "{} pkt {i} dts", f.name);
        // gxf_packet never sets a duration (DV streams get fields_per_frame).
        assert_eq!(p.duration, 0, "{} pkt {i} duration", f.name);
        assert_eq!(p.pos, pos, "{} pkt {i} pos", f.name);
        // Only a short read sets AV_PKT_FLAG_CORRUPT; no keyframe flag.
        assert_eq!(p.flags, 0, "{} pkt {i} flags", f.name);
        let tb = ctx.streams[stream as usize].time_base;
        assert_eq!(p.time_base, tb, "{} pkt {i} tb", f.name);
    }

    // --- mux; each fixture is a remux fixed point of the oracle
    let bytes = remux(f, &ctx, &packets);
    assert!(bytes == data, "{}", diff_report(f.name, &bytes, &data));
}

#[test]
fn oracle_gxf_ntsc() {
    check(&FIXTURES[0]);
}

#[test]
fn oracle_gxf_pal() {
    check(&FIXTURES[1]);
}

#[test]
fn oracle_gxf_mjpeg() {
    check(&FIXTURES[2]);
}

#[test]
fn oracle_gxf_mpeg1() {
    check(&FIXTURES[3]);
}

#[test]
fn oracle_gxf_audio_only() {
    check(&FIXTURES[4]);
}

#[test]
fn oracle_gxf_audio_video() {
    check(&FIXTURES[5]);
}

#[test]
fn oracle_gxf_timecode() {
    check(&FIXTURES[6]);
}

#[test]
fn oracle_gxf_creation_time() {
    check(&FIXTURES[7]);
}

#[test]
fn oracle_gxf_timecode_drop() {
    check(&FIXTURES[8]);
}

/// The `pcm_rechunk` BSF `gxf_write_header` installs (`n=32768`): the source
/// PCM is re-chunked into 32768-sample packets with a zero-padded tail before
/// the muxer pads each packet to `GXF_AUDIO_PACKET_SIZE`.
#[test]
fn oracle_gxf_audio_rechunk() {
    let f = &AUDIO_RECHUNK;
    // The usual demux assertions and the plain remux fixed point.
    check(f);
    let data = load_hex(f.hex);
    let (ctx, _dmx, packets) = demux(f, &data);

    // The source PCM is the fixture's audio payload without the last
    // packet's zero padding (2 * 32768 samples stored, 40000 are real).
    let mut stored = Vec::new();
    for p in &packets {
        stored.extend_from_slice(p.data());
    }
    let pcm = stored[..40000 * 2].to_vec();
    // Sanity: it is the (i * 37) & 0xffff ramp the oracle was made from.
    for (i, s) in pcm.chunks_exact(2).enumerate() {
        assert_eq!(
            u16::from_le_bytes([s[0], s[1]]) as usize,
            (i * 37) & 0xffff,
            "pcm sample {i}"
        );
    }

    // Feed it in odd-sized packets through the filter GXF installs.
    let mut bsf = GxfMuxer::audio_rechunker(&ctx.streams[0].codecpar).unwrap();
    let mut rechunked = Vec::new();
    let sizes = [1usize, 17, 999, 1000, 4096];
    let (mut off, mut pts, mut k) = (0usize, 0i64, 0usize);
    while off < pcm.len() {
        let n = (sizes[k % sizes.len()] * 2).min(pcm.len() - off);
        k += 1;
        let mut p = AVPacket::new(&pcm[off..off + n]);
        p.pts = pts;
        p.dts = pts;
        p.time_base = AVRational::new(1, 48000);
        bsf.send_packet(p).unwrap();
        loop {
            match bsf.receive_packet() {
                Ok(o) => rechunked.push(o),
                Err(_) => break,
            }
        }
        off += n;
        pts += (n / 2) as i64;
    }
    bsf.send_eof();
    loop {
        match bsf.receive_packet() {
            Ok(o) => rechunked.push(o),
            Err(_) => break,
        }
    }
    assert_eq!(rechunked.len(), 2);
    assert!(rechunked.iter().all(|p| p.size() == 65536));
    // The tail is padded: 7232 real samples then s16le silence.
    assert!(rechunked[1].data()[7232 * 2..].iter().all(|&b| b == 0));

    // Muxing the rechunked packets is byte-identical to the oracle file.
    let bytes = remux(f, &ctx, &rechunked);
    assert!(bytes == data, "{}", diff_report(f.name, &bytes, &data));

    // With pad=0 the tail stays short (the muxer pads it on its own). Drain
    // between packets: C's av_bsf_get_packet_ref returns EOF before a still
    // queued packet once av_bsf_send_packet(NULL) has been called.
    let mut bsf = GxfMuxer::audio_rechunker(&ctx.streams[0].codecpar).unwrap();
    bsf.pad = false;
    bsf.send_packet(AVPacket::new(&pcm)).unwrap();
    let mut short = Vec::new();
    loop {
        match bsf.receive_packet() {
            Ok(o) => short.push(o),
            Err(_) => break,
        }
    }
    bsf.send_eof();
    loop {
        match bsf.receive_packet() {
            Ok(o) => short.push(o),
            Err(_) => break,
        }
    }
    let sizes: Vec<usize> = short.iter().map(AVPacket::size).collect();
    assert_eq!(sizes, [65536, 7232 * 2]);
}

#[test]
fn oracle_gxf_read_timestamp() {
    for f in FIXTURES {
        let data = load_hex(f.hex);
        let mut ctx = AVFormatContext::new(f.name);
        let mut io = MemoryIo::from_slice(&data);
        let mut demux = GxfDemuxer::new();
        demux.read_header(&mut ctx, &mut io).unwrap();

        // From the start, the callback finds the first media packet and
        // leaves the IO at its packet header.
        let (ts, pos) = demux.read_timestamp(&mut io, 0, data.len() as i64);
        assert_eq!(ts, f.packets[0].2, "{} first field", f.name);
        assert!(pos > 0 && pos < f.packets[0].3, "{} pos {pos}", f.name);
        let p = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.stream_index, f.packets[0].0, "{} first stream", f.name);
        assert_eq!(p.dts, f.packets[0].2, "{} first dts", f.name);
        assert_eq!(p.data().len(), f.packets[0].1, "{} first size", f.name);

        // Starting inside the first packet, it resyncs on the next one.
        if f.packets.len() > 1 {
            let (ts, _) = demux.read_timestamp(&mut io, pos + 40, data.len() as i64);
            assert_eq!(ts, f.packets[1].2, "{} second field", f.name);
        }

        // An interval shorter than a packet header finds nothing.
        let (ts, _) = demux.read_timestamp(&mut io, 0, 8);
        assert_eq!(ts, AV_NOPTS_VALUE, "{} short limit", f.name);
    }
}

#[test]
fn oracle_gxf_interleave() {
    for f in FIXTURES {
        let data = load_hex(f.hex);
        let (ctx, dmx, packets) = demux(f, &data);

        let mut mctx = mux_context(f, &ctx);
        let mut mux = GxfMuxer::new();
        mux.timecode = dmx.timecode.clone();
        if let Some(ct) = f.creation_time {
            av_dict_set(&mut mctx.metadata, Some("creation_time"), Some(ct), 0);
        }
        let mut out = MemoryIo::new_writable();
        mux.write_header(&mut mctx, &mut out).unwrap();
        let mut il = GxfInterleaver::new(&mux.streams, mux.time_base);

        // Feed packets grouped by stream, highest stream index first: a
        // different arrival order than the file, but per-stream order kept.
        let kept: Vec<&AVPacket> = packets
            .iter()
            .filter(|p| (p.stream_index as usize) < mctx.streams.len())
            .collect();
        assert_eq!(kept.len(), packets.len(), "{} packet on dropped stream", f.name);
        let mut scrambled: Vec<AVPacket> = Vec::new();
        for si in (0..mctx.streams.len() as i32).rev() {
            scrambled.extend(kept.iter().filter(|p| p.stream_index == si).map(|p| (*p).clone()));
        }

        let mut ordered = Vec::new();
        for p in scrambled {
            il.interleave(Some(p), false, &mut ordered);
        }
        il.interleave(None, true, &mut ordered);

        // The queue reproduces the file's packet order and field numbers.
        assert_eq!(ordered.len(), f.packets.len(), "{} interleaved count", f.name);
        for (i, (p, &(stream, size, dts, _pos))) in ordered.iter().zip(f.packets).enumerate() {
            assert_eq!(p.stream_index, stream, "{} il pkt {i} stream", f.name);
            assert_eq!(p.data().len(), size, "{} il pkt {i} size", f.name);
            assert_eq!(p.dts, dts, "{} il pkt {i} dts", f.name);
        }

        // Writing the interleaved packets reproduces the fixture exactly.
        for p in &ordered {
            mux.write_packet(&mut mctx, &mut out, p).unwrap();
        }
        mux.write_trailer(&mut mctx, &mut out).unwrap();
        let mut bytes = out.into_bytes();
        mux.patch(&mut bytes);
        assert!(bytes == data, "{}", diff_report(f.name, &bytes, &data));
    }
}

#[test]
fn oracle_gxf_seek() {
    // Seeking uses the FLT-built index of stream 0 and gxf_resync_media; it
    // must land on the media packet carrying the requested field number.
    let f = &FIXTURES[0];
    let data = load_hex(f.hex);
    let mut ctx = AVFormatContext::new(f.name);
    let mut io = MemoryIo::from_slice(&data);
    let mut demux = GxfDemuxer::new();
    demux.read_header(&mut ctx, &mut io).unwrap();
    demux.read_seek(&mut ctx, &mut io, 2, false).unwrap();
    let p = demux.read_packet(&mut ctx, &mut io).unwrap();
    assert_eq!(p.dts, 2);
    assert_eq!(p.pos, 10128);
}
