//! Differential oracle tests for the LXF demuxer (`libavformat/lxfdec.c`,
//! FFmpeg release/9.1) against ffprobe 9.1.
//!
//! LXF has no muxer in FFmpeg 9.1, so every fixture is crafted from the
//! header logic of `lxfdec.c` by `tests/lxf/gen_fixtures.py`. The matching
//! `*.ffprobe.txt` files are real ffprobe 9.1 output captured at dev time
//! (`ffprobe -fflags noparse -show_format -show_streams -show_packets
//! -show_data_hash md5`, with `-f lxf` when the probe cannot identify the
//! file). `-fflags noparse` keeps the packet list the demuxer's raw output:
//! the MPEG-1/2 parser would otherwise rewrite the first video packet's
//! DTS.
//!
//! What the demuxer owns vs. what demux.c adds:
//! * Video packets carry `dts = frame_number++` and the KEY flag for
//!   closed/open I pictures (`((video_format >> 22) & 3) < 2`); `pts` stays
//!   `AV_NOPTS_VALUE` (ffprobe copies DTS into PTS downstream).
//! * Audio packets carry no timestamps at all; ffprobe fills PTS/DTS and
//!   the PCM frame duration downstream, and adds the KEY flag for the
//!   intra-only PCM codecs.
//! * `pos` is never set (ffprobe prints `N/A`).
//! * The video stream time base is only set when an audio packet header is
//!   parsed (NTSC 1001/30000 for 8008 samples, PAL 1/25 otherwise); with no
//!   audio packet it stays at the `0/1` default while ffprobe shows the
//!   codec default 1/90000. The audio stream always gets 1/48000.
//! * `r_frame_rate`, `avg_frame_rate`, `start_time` and the audio
//!   `bits_per_sample` display are produced by
//!   `avformat_find_stream_info()`, not by the demuxer.
//!
//! `tag_raw` is the one fixture where ffprobe itself fails (rc=1: the
//! rawvideo decoder cannot open without a pixel format); the Rust
//! demuxer still parses the header and the streams are asserted directly.

use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_DVVIDEO, AV_CODEC_ID_MPEG1VIDEO, AV_CODEC_ID_MPEG2VIDEO, AV_CODEC_ID_MJPEG,
    AV_CODEC_ID_NONE, AV_CODEC_ID_PCM_LXF, AV_CODEC_ID_PCM_S16LE_PLANAR,
    AV_CODEC_ID_PCM_S24LE_PLANAR, AV_CODEC_ID_PCM_S32LE_PLANAR, AV_CODEC_ID_RAWVIDEO,
    AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_VIDEO,
};
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_formats_raw::lxfdec::{LxfDemuxer, codec_get_id, probe_bytes, LXF_TAGS};
use rustmpeg_util::hashes::AvMd5;
use rustmpeg_util::{
    AV_NOPTS_VALUE, AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, AVRational, pkt_flag,
};

fn load_hex(path: &str) -> Vec<u8> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let mut out = Vec::new();
    for tok in text.split_whitespace() {
        out.push(u8::from_str_radix(tok, 16).unwrap_or_else(|e| panic!("{path}: {tok}: {e}")));
    }
    out
}

fn md5_hex(data: &[u8]) -> String {
    use std::fmt::Write as _;
    let digest = AvMd5::digest(data);
    let mut s = String::with_capacity(32);
    for b in digest {
        let _ = write!(s, "{b:02x}");
    }
    s
}

fn codec_id_from_name(name: &str) -> i32 {
    match name {
        "mjpeg" => AV_CODEC_ID_MJPEG,
        "mpeg1video" => AV_CODEC_ID_MPEG1VIDEO,
        "mpeg2video" => AV_CODEC_ID_MPEG2VIDEO,
        "dvvideo" => AV_CODEC_ID_DVVIDEO,
        "rawvideo" => AV_CODEC_ID_RAWVIDEO,
        "pcm_s16le_planar" => AV_CODEC_ID_PCM_S16LE_PLANAR,
        "pcm_lxf" => AV_CODEC_ID_PCM_LXF,
        "pcm_s24le_planar" => AV_CODEC_ID_PCM_S24LE_PLANAR,
        "pcm_s32le_planar" => AV_CODEC_ID_PCM_S32LE_PLANAR,
        "unknown" => AV_CODEC_ID_NONE,
        other => panic!("unmapped codec name {other}"),
    }
}

// ---------------------------------------------------------------------------
// ffprobe reference parsing
// ---------------------------------------------------------------------------

#[derive(Debug, Default, Clone)]
struct RefPacket {
    stream_index: i32,
    pts: Option<i64>,
    dts: Option<i64>,
    duration: Option<i64>,
    size: usize,
    pos: Option<i64>,
    flags: String,
    data_hash: Option<String>,
}

#[derive(Debug, Default)]
struct Reference {
    packets: Vec<RefPacket>,
    streams: Vec<Vec<(String, String)>>,
    format: Vec<(String, String)>,
    stderr: String,
    rc: i32,
}

fn parse_num(v: &str) -> Option<i64> {
    if v == "N/A" {
        None
    } else {
        Some(v.parse().unwrap_or_else(|e| panic!("{v}: {e}")))
    }
}

/// ffprobe prints `codec_tag` as hex (`0x0001`).
fn parse_hex_num(v: &str) -> Option<i64> {
    if v == "N/A" {
        None
    } else if let Some(hex) = v.strip_prefix("0x") {
        Some(i64::from_str_radix(hex, 16).unwrap_or_else(|e| panic!("{v}: {e}")))
    } else {
        Some(v.parse().unwrap_or_else(|e| panic!("{v}: {e}")))
    }
}

fn parse_reference(path: &str) -> Reference {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let mut r = Reference::default();
    #[derive(PartialEq)]
    enum Mode {
        None,
        Packet,
        Stream,
        Format,
        Stderr,
    }
    let mut mode = Mode::None;
    let mut pkt = RefPacket::default();
    let mut stream: Vec<(String, String)> = Vec::new();
    for line in text.lines() {
        match line {
            "[PACKET]" => {
                pkt = RefPacket::default();
                mode = Mode::Packet;
            }
            "[/PACKET]" => {
                r.packets.push(std::mem::take(&mut pkt));
                mode = Mode::None;
            }
            "[STREAM]" => {
                stream.clear();
                mode = Mode::Stream;
            }
            "[/STREAM]" => {
                r.streams.push(std::mem::take(&mut stream));
                mode = Mode::None;
            }
            "[FORMAT]" => mode = Mode::Format,
            "[/FORMAT]" => mode = Mode::None,
            "[stderr]" => mode = Mode::Stderr,
            _ if line.starts_with("[rc=") => {
                r.rc = line[4..line.len() - 1].parse().unwrap();
            }
            _ => {
                if let Some((k, v)) = line.split_once('=') {
                    match mode {
                        Mode::Packet => match k {
                            "stream_index" => pkt.stream_index = v.parse().unwrap(),
                            "pts" => pkt.pts = parse_num(v),
                            "dts" => pkt.dts = parse_num(v),
                            "duration" => pkt.duration = parse_num(v),
                            "size" => pkt.size = v.parse().unwrap(),
                            "pos" => pkt.pos = parse_num(v),
                            "flags" => pkt.flags = v.to_string(),
                            "data_hash" => {
                                pkt.data_hash = v.strip_prefix("MD5:").map(str::to_string);
                            }
                            _ => {}
                        },
                        Mode::Stream => stream.push((k.to_string(), v.to_string())),
                        Mode::Format => r.format.push((k.to_string(), v.to_string())),
                        Mode::None | Mode::Stderr => {}
                    }
                } else if mode == Mode::Stderr {
                    r.stderr.push_str(line);
                    r.stderr.push('\n');
                }
            }
        }
    }
    r
}

impl Reference {
    fn stream_field(&self, idx: usize, key: &str) -> Option<&str> {
        self.streams
            .get(idx)?
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    }

    fn stream_field_i64(&self, idx: usize, key: &str) -> Option<i64> {
        self.stream_field(idx, key).and_then(parse_num)
    }

    fn stream_field_hex(&self, idx: usize, key: &str) -> Option<i64> {
        self.stream_field(idx, key).and_then(parse_hex_num)
    }

    fn format_field(&self, key: &str) -> Option<&str> {
        self.format
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    }
}

// ---------------------------------------------------------------------------
// Fixture harness
// ---------------------------------------------------------------------------

struct Fixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    probe: i32,
    /// ffprobe was invoked with `-f lxf`, so `probe_score` is 0 in the
    /// reference and not comparable with the read_probe result.
    forced: bool,
    /// read_header error (None = the header parses).
    header_error: Option<i32>,
    /// Error of the first read_packet after the last returned packet.
    end: i32,
    /// ffprobe's exit code (find_stream_info can fail after a good header).
    reference_rc: i32,
    /// Rust packet count when ffprobe's packet list is not comparable
    /// (tag_raw: ffprobe aborts in find_stream_info because the rawvideo
    /// decoder cannot open without a pixel format, so it prints no packets
    /// while the demuxer still returns them).
    rust_packets: Option<usize>,
}

/// One LXF fixture: embedded input + captured ffprobe reference, every
/// demuxer-owned field cross-checked.
fn run_fixtures(
    fixtures: &[Fixture],
    make: fn() -> Box<dyn InputFormat>,
    format_name: &str,
    format_long_name: &str,
    verify_streams: fn(&str, &AVFormatContext, &Reference),
) {
    for f in fixtures {
        let data = load_hex(f.input);
        let r = parse_reference(f.reference);
        let mut demux = make();

        assert_eq!(demux.probe(&data), f.probe, "{}: probe", f.name);

        let mut ctx = AVFormatContext::new(f.name);
        let mut io = MemoryIo::from_slice(&data);
        match demux.read_header(&mut ctx, &mut io) {
            Err(e) => {
                assert_eq!(Some(e), f.header_error, "{}: header error", f.name);
                assert_eq!(r.rc, f.reference_rc, "{}: ffprobe rc", f.name);
                continue;
            }
            Ok(()) => assert_eq!(
                f.header_error, None,
                "{}: unexpected header success",
                f.name
            ),
        }

        assert_eq!(ctx.format_name, format_name, "{}: format name", f.name);
        assert_eq!(
            ctx.format_long_name, format_long_name,
            "{}: format long name",
            f.name
        );
        if let Some(name) = r.format_field("format_name") {
            assert_eq!(name, format_name, "{}: ffprobe format name", f.name);
        }
        if !f.forced
            && f.probe > 0
            && let Some(score) = r.format_field("probe_score")
        {
            assert_eq!(
                score.parse::<i32>().unwrap(),
                f.probe,
                "{}: ffprobe probe score",
                f.name
            );
        }

        let mut packets = Vec::new();
        let end = loop {
            match demux.read_packet(&mut ctx, &mut io) {
                Ok(p) => packets.push(p),
                Err(e) => break e,
            }
        };
        assert_eq!(end, f.end, "{}: end of stream", f.name);
        assert_eq!(r.rc, f.reference_rc, "{}: ffprobe rc", f.name);

        verify_streams(f.name, &ctx, &r);

        if let Some(n) = f.rust_packets {
            // ffprobe's packet list is not comparable (see Fixture).
            assert_eq!(packets.len(), n, "{}: packet count", f.name);
            for (idx, p) in packets.iter().enumerate() {
                assert_eq!(p.stream_index, 0, "{}: pkt {idx} stream index", f.name);
                assert_eq!(p.size(), 12, "{}: pkt {idx} size", f.name);
                assert_eq!(p.dts, i64::from(idx as i32), "{}: pkt {idx} dts", f.name);
                assert_eq!(
                    p.flags & pkt_flag::KEY,
                    pkt_flag::KEY,
                    "{}: pkt {idx} key flag",
                    f.name
                );
            }
            continue;
        }

        assert_eq!(
            packets.len(),
            r.packets.len(),
            "{}: packet count",
            f.name
        );
        for (idx, (p, rp)) in packets.iter().zip(&r.packets).enumerate() {
            assert_eq!(
                p.stream_index, rp.stream_index,
                "{}: pkt {idx} stream index",
                f.name
            );
            assert_eq!(p.size(), rp.size, "{}: pkt {idx} size", f.name);
            match rp.pos {
                Some(pos) => assert_eq!(p.pos, pos, "{}: pkt {idx} pos", f.name),
                None => assert_eq!(p.pos, -1, "{}: pkt {idx} pos (ffprobe N/A)", f.name),
            }
            if let Some(hash) = &rp.data_hash {
                assert_eq!(md5_hex(p.data()), *hash, "{}: pkt {idx} md5", f.name);
            }
            // KEY can also be added downstream by compute_pkt_fields() for
            // intra-only codecs (the PCM audio streams), so only check the
            // demuxer's direction; for video the flag is exactly the
            // demuxer's (no parser with -fflags noparse).
            if p.flags & pkt_flag::KEY != 0 {
                assert!(
                    rp.flags.contains('K'),
                    "{}: pkt {idx} demuxer key flag missing in ffprobe ({})",
                    f.name,
                    rp.flags
                );
            }
            if p.stream_index == 0 {
                assert_eq!(
                    p.flags & pkt_flag::KEY != 0,
                    rp.flags.contains('K'),
                    "{}: pkt {idx} video key flag (ffprobe {})",
                    f.name,
                    rp.flags
                );
            }
            assert_eq!(
                p.flags & pkt_flag::CORRUPT != 0,
                rp.flags.contains('C'),
                "{}: pkt {idx} corrupt flag (ffprobe {})",
                f.name,
                rp.flags
            );
            assert_eq!(
                p.flags & !(pkt_flag::KEY | pkt_flag::CORRUPT),
                0,
                "{}: pkt {idx} only KEY/CORRUPT can be set",
                f.name
            );
            // The demuxer sets dts only for video packets (frame_number).
            if p.stream_index == 0 {
                assert_eq!(Some(p.dts), rp.dts, "{}: pkt {idx} dts", f.name);
            } else {
                assert_eq!(
                    p.dts, AV_NOPTS_VALUE,
                    "{}: pkt {idx} dts default",
                    f.name
                );
            }
            assert_eq!(
                p.pts, AV_NOPTS_VALUE,
                "{}: pkt {idx} pts default",
                f.name
            );
            assert_eq!(
                p.duration, 0,
                "{}: pkt {idx} duration default",
                f.name
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Stream expectations
// ---------------------------------------------------------------------------

/// `(video codec, video tag, video time base, audio channels, audio codec,
/// audio bits_per_coded_sample)` produced by the demuxer.
struct Expected {
    video_codec: i32,
    video_tag: u32,
    video_tb: AVRational,
    audio_channels: i32,
    audio_codec: i32,
    audio_bits: i32,
}

const TB_NTSC: AVRational = AVRational::new(1001, 30000);
const TB_PAL: AVRational = AVRational::new(1, 25);
const TB_UNSET: AVRational = AVRational::new(0, 1);

fn expected(name: &str) -> Expected {
    let mpeg1 = |tb| Expected {
        video_codec: AV_CODEC_ID_MPEG1VIDEO,
        video_tag: 1,
        video_tb: tb,
        audio_channels: 2,
        audio_codec: AV_CODEC_ID_PCM_S16LE_PLANAR,
        audio_bits: 16,
    };
    let no_audio = |codec, tag| Expected {
        video_codec: codec,
        video_tag: tag,
        video_tb: TB_UNSET,
        audio_channels: 2,
        audio_codec: AV_CODEC_ID_NONE,
        audio_bits: 0,
    };
    match name {
        "basic" | "version1" | "version2" | "audio_first" | "vbi_metadata" => {
            mpeg1(TB_NTSC)
        }
        "pal" | "audio_odd_samples" | "audio_empty" | "audio_overflow" => mpeg1(TB_PAL),
        "four_channel" => Expected {
            audio_channels: 4,
            ..mpeg1(TB_PAL)
        },
        "pcm24" => Expected {
            audio_codec: AV_CODEC_ID_PCM_S24LE_PLANAR,
            audio_bits: 24,
            ..mpeg1(TB_PAL)
        },
        "pcm20" => Expected {
            audio_codec: AV_CODEC_ID_PCM_LXF,
            audio_bits: 20,
            ..mpeg1(TB_PAL)
        },
        "pcm32" => Expected {
            audio_codec: AV_CODEC_ID_PCM_S32LE_PLANAR,
            audio_bits: 32,
            ..mpeg1(TB_PAL)
        },
        "tag_mjpeg" => no_audio(AV_CODEC_ID_MJPEG, 0),
        "tag_mpeg2" => no_audio(AV_CODEC_ID_MPEG2VIDEO, 2),
        "tag_mpeg2cbp" => no_audio(AV_CODEC_ID_MPEG2VIDEO, 9),
        "tag_dv" => no_audio(AV_CODEC_ID_DVVIDEO, 4),
        "tag_raw" => no_audio(AV_CODEC_ID_RAWVIDEO, 7),
        "tag_unknown" => no_audio(AV_CODEC_ID_NONE, 15),
        "vbi_flag" | "checksum" | "trunc" | "hdr_only" | "illegal_stream"
        | "extended_size" | "ident_offset" => no_audio(AV_CODEC_ID_MPEG1VIDEO, 1),
        "not_tightly_packed" => Expected {
            audio_bits: 17,
            ..no_audio(AV_CODEC_ID_MPEG1VIDEO, 1)
        },
        "bad_bits" => Expected {
            audio_bits: 12,
            ..no_audio(AV_CODEC_ID_MPEG1VIDEO, 1)
        },
        other => panic!("no stream expectations for fixture {other}"),
    }
}

fn verify_lxf_streams(name: &str, ctx: &AVFormatContext, r: &Reference) {
    let e = expected(name);
    assert_eq!(ctx.streams.len(), 2, "{name}: stream count");

    let v = &ctx.streams[0];
    assert_eq!(v.codecpar.codec_type, AVMEDIA_TYPE_VIDEO, "{name}: video type");
    assert_eq!(v.codecpar.codec_id, e.video_codec, "{name}: video codec");
    assert_eq!(v.codecpar.codec_tag, e.video_tag, "{name}: video tag");
    assert_eq!(v.codecpar.bit_rate, 10_000_000, "{name}: video bit rate");
    assert_eq!(v.duration, 0, "{name}: video duration");
    assert_eq!(v.codecpar.width, 0, "{name}: video width");
    assert_eq!(v.codecpar.height, 0, "{name}: video height");
    assert!(v.codecpar.extradata.is_empty(), "{name}: video extradata");
    assert_eq!(v.time_base, e.video_tb, "{name}: video time base");

    let a = &ctx.streams[1];
    assert_eq!(a.codecpar.codec_type, AVMEDIA_TYPE_AUDIO, "{name}: audio type");
    assert_eq!(a.codecpar.sample_rate, 48000, "{name}: audio sample rate");
    assert_eq!(
        a.codecpar.ch_layout.nb_channels, e.audio_channels,
        "{name}: audio channels"
    );
    assert_eq!(
        a.codecpar.codec_id, e.audio_codec,
        "{name}: audio codec"
    );
    assert_eq!(
        a.codecpar.bits_per_coded_sample, e.audio_bits,
        "{name}: audio bits per coded sample"
    );
    assert_eq!(a.time_base, AVRational::new(1, 48000), "{name}: audio tb");
    assert_eq!(a.pts_wrap_bits, 64, "{name}: audio wrap bits");
    assert!(a.codecpar.extradata.is_empty(), "{name}: audio extradata");

    // Cross-check the demuxer-owned fields against ffprobe. tag_raw is the
    // one fixture where ffprobe itself failed to open the rawvideo codec
    // (rc=1) and prints no streams at all.
    if r.streams.len() != 2 {
        assert_eq!(name, "tag_raw", "{name}: unexpected ffprobe stream count");
        assert_eq!(r.rc, 1, "{name}: ffprobe rc");
        return;
    }
    assert_eq!(
        r.stream_field(0, "codec_name").map(codec_id_from_name),
        Some(e.video_codec),
        "{name}: ffprobe video codec"
    );
    assert_eq!(
        r.stream_field_hex(0, "codec_tag"),
        Some(i64::from(e.video_tag)),
        "{name}: ffprobe video tag"
    );
    assert_eq!(
        r.stream_field_i64(0, "bit_rate"),
        Some(10_000_000),
        "{name}: ffprobe video bit rate"
    );
    assert_eq!(
        r.stream_field(1, "codec_name").map(codec_id_from_name),
        Some(e.audio_codec),
        "{name}: ffprobe audio codec"
    );
    assert_eq!(
        r.stream_field_i64(1, "sample_rate"),
        Some(48000),
        "{name}: ffprobe audio sample rate"
    );
    assert_eq!(
        r.stream_field_i64(1, "channels"),
        Some(i64::from(e.audio_channels)),
        "{name}: ffprobe audio channels"
    );
    // The video time base is only visible in ffprobe when the demuxer set
    // it (an audio packet header was parsed); otherwise ffprobe shows the
    // codec default 1/90000.
    if e.video_tb != TB_UNSET {
        let (n, d) = r
            .stream_field(0, "time_base")
            .unwrap()
            .split_once('/')
            .unwrap();
        assert_eq!(
            AVRational::new(n.parse().unwrap(), d.parse().unwrap()),
            e.video_tb,
            "{name}: ffprobe video time base"
        );
    } else {
        assert_eq!(
            r.stream_field(0, "time_base"),
            Some("1/90000"),
            "{name}: ffprobe video default time base"
        );
    }
    let (n, d) = r
        .stream_field(1, "time_base")
        .unwrap()
        .split_once('/')
        .unwrap();
    assert_eq!(
        AVRational::new(n.parse().unwrap(), d.parse().unwrap()),
        AVRational::new(1, 48000),
        "{name}: ffprobe audio time base"
    );
}

const LXF_FIXTURES: &[Fixture] = &[
    Fixture {
        name: "basic",
        input: "tests/lxf/basic.lxf.hex",
        reference: "tests/lxf/basic.lxf.ffprobe.txt",
        probe: 100,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        reference_rc: 0,
        rust_packets: None,
    },
    Fixture {
        name: "pal",
        input: "tests/lxf/pal.lxf.hex",
        reference: "tests/lxf/pal.lxf.ffprobe.txt",
        probe: 100,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        reference_rc: 0,
        rust_packets: None,
    },
    Fixture {
        name: "version1",
        input: "tests/lxf/version1.lxf.hex",
        reference: "tests/lxf/version1.lxf.ffprobe.txt",
        probe: 100,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        reference_rc: 0,
        rust_packets: None,
    },
    Fixture {
        name: "version2",
        input: "tests/lxf/version2.lxf.hex",
        reference: "tests/lxf/version2.lxf.ffprobe.txt",
        probe: 100,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        reference_rc: 0,
        rust_packets: None,
    },
    Fixture {
        name: "four_channel",
        input: "tests/lxf/four_channel.lxf.hex",
        reference: "tests/lxf/four_channel.lxf.ffprobe.txt",
        probe: 100,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        reference_rc: 0,
        rust_packets: None,
    },
    Fixture {
        name: "pcm24",
        input: "tests/lxf/pcm24.lxf.hex",
        reference: "tests/lxf/pcm24.lxf.ffprobe.txt",
        probe: 100,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        reference_rc: 0,
        rust_packets: None,
    },
    Fixture {
        name: "pcm20",
        input: "tests/lxf/pcm20.lxf.hex",
        reference: "tests/lxf/pcm20.lxf.ffprobe.txt",
        probe: 100,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        reference_rc: 0,
        rust_packets: None,
    },
    Fixture {
        name: "pcm32",
        input: "tests/lxf/pcm32.lxf.hex",
        reference: "tests/lxf/pcm32.lxf.ffprobe.txt",
        probe: 100,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        reference_rc: 0,
        rust_packets: None,
    },
    Fixture {
        name: "tag_mjpeg",
        input: "tests/lxf/tag_mjpeg.lxf.hex",
        reference: "tests/lxf/tag_mjpeg.lxf.ffprobe.txt",
        probe: 100,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        reference_rc: 0,
        rust_packets: None,
    },
    Fixture {
        name: "tag_mpeg2",
        input: "tests/lxf/tag_mpeg2.lxf.hex",
        reference: "tests/lxf/tag_mpeg2.lxf.ffprobe.txt",
        probe: 100,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        reference_rc: 0,
        rust_packets: None,
    },
    Fixture {
        name: "tag_dv",
        input: "tests/lxf/tag_dv.lxf.hex",
        reference: "tests/lxf/tag_dv.lxf.ffprobe.txt",
        probe: 100,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        reference_rc: 0,
        rust_packets: None,
    },
    Fixture {
        name: "tag_raw",
        input: "tests/lxf/tag_raw.lxf.hex",
        reference: "tests/lxf/tag_raw.lxf.ffprobe.txt",
        probe: 100,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        reference_rc: 1,
        rust_packets: Some(1),
    },
    Fixture {
        name: "tag_mpeg2cbp",
        input: "tests/lxf/tag_mpeg2cbp.lxf.hex",
        reference: "tests/lxf/tag_mpeg2cbp.lxf.ffprobe.txt",
        probe: 100,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        reference_rc: 0,
        rust_packets: None,
    },
    Fixture {
        name: "tag_unknown",
        input: "tests/lxf/tag_unknown.lxf.hex",
        reference: "tests/lxf/tag_unknown.lxf.ffprobe.txt",
        probe: 100,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        reference_rc: 0,
        rust_packets: None,
    },
    Fixture {
        name: "vbi_flag",
        input: "tests/lxf/vbi_flag.lxf.hex",
        reference: "tests/lxf/vbi_flag.lxf.ffprobe.txt",
        probe: 100,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        reference_rc: 0,
        rust_packets: None,
    },
    Fixture {
        name: "checksum",
        input: "tests/lxf/checksum.lxf.hex",
        reference: "tests/lxf/checksum.lxf.ffprobe.txt",
        probe: 100,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        reference_rc: 0,
        rust_packets: None,
    },
    Fixture {
        name: "bad_headersize",
        input: "tests/lxf/bad_headersize.lxf.hex",
        reference: "tests/lxf/bad_headersize.lxf.ffprobe.txt",
        probe: 100,
        forced: false,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
        reference_rc: 1,
        rust_packets: None,
    },
    Fixture {
        name: "big_headersize",
        input: "tests/lxf/big_headersize.lxf.hex",
        reference: "tests/lxf/big_headersize.lxf.ffprobe.txt",
        probe: 100,
        forced: false,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
        reference_rc: 1,
        rust_packets: None,
    },
    Fixture {
        name: "small_headersize",
        input: "tests/lxf/small_headersize.lxf.hex",
        reference: "tests/lxf/small_headersize.lxf.ffprobe.txt",
        probe: 100,
        forced: false,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
        reference_rc: 1,
        rust_packets: None,
    },
    Fixture {
        name: "bad_payload_size",
        input: "tests/lxf/bad_payload_size.lxf.hex",
        reference: "tests/lxf/bad_payload_size.lxf.ffprobe.txt",
        probe: 100,
        forced: false,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
        reference_rc: 1,
        rust_packets: None,
    },
    Fixture {
        name: "trunc",
        input: "tests/lxf/trunc.lxf.hex",
        reference: "tests/lxf/trunc.lxf.ffprobe.txt",
        probe: 100,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        reference_rc: 0,
        rust_packets: None,
    },
    Fixture {
        name: "trunc_header",
        input: "tests/lxf/trunc_header.lxf.hex",
        reference: "tests/lxf/trunc_header.lxf.ffprobe.txt",
        probe: 100,
        forced: false,
        header_error: Some(AVERROR_EOF),
        end: 0,
        reference_rc: 1,
        rust_packets: None,
    },
    Fixture {
        name: "hdr_only",
        input: "tests/lxf/hdr_only.lxf.hex",
        reference: "tests/lxf/hdr_only.lxf.ffprobe.txt",
        probe: 100,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        reference_rc: 0,
        rust_packets: None,
    },
    Fixture {
        name: "illegal_stream",
        input: "tests/lxf/illegal_stream.lxf.hex",
        reference: "tests/lxf/illegal_stream.lxf.ffprobe.txt",
        probe: 100,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        reference_rc: 0,
        rust_packets: None,
    },
    Fixture {
        name: "extended_size",
        input: "tests/lxf/extended_size.lxf.hex",
        reference: "tests/lxf/extended_size.lxf.ffprobe.txt",
        probe: 100,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        reference_rc: 0,
        rust_packets: None,
    },
    Fixture {
        name: "not_tightly_packed",
        input: "tests/lxf/not_tightly_packed.lxf.hex",
        reference: "tests/lxf/not_tightly_packed.lxf.ffprobe.txt",
        probe: 100,
        forced: false,
        header_error: None,
        end: AVERROR_PATCHWELCOME,
        reference_rc: 0,
        rust_packets: None,
    },
    Fixture {
        name: "bad_bits",
        input: "tests/lxf/bad_bits.lxf.hex",
        reference: "tests/lxf/bad_bits.lxf.ffprobe.txt",
        probe: 100,
        forced: false,
        header_error: None,
        end: AVERROR_PATCHWELCOME,
        reference_rc: 0,
        rust_packets: None,
    },
    Fixture {
        name: "audio_overflow",
        input: "tests/lxf/audio_overflow.lxf.hex",
        reference: "tests/lxf/audio_overflow.lxf.ffprobe.txt",
        probe: 100,
        forced: false,
        header_error: None,
        end: AVERROR_INVALIDDATA,
        reference_rc: 0,
        rust_packets: None,
    },
    Fixture {
        name: "audio_odd_samples",
        input: "tests/lxf/audio_odd_samples.lxf.hex",
        reference: "tests/lxf/audio_odd_samples.lxf.ffprobe.txt",
        probe: 100,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        reference_rc: 0,
        rust_packets: None,
    },
    Fixture {
        name: "audio_first",
        input: "tests/lxf/audio_first.lxf.hex",
        reference: "tests/lxf/audio_first.lxf.ffprobe.txt",
        probe: 100,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        reference_rc: 0,
        rust_packets: None,
    },
    Fixture {
        name: "audio_empty",
        input: "tests/lxf/audio_empty.lxf.hex",
        reference: "tests/lxf/audio_empty.lxf.ffprobe.txt",
        probe: 100,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        reference_rc: 0,
        rust_packets: None,
    },
    Fixture {
        name: "vbi_metadata",
        input: "tests/lxf/vbi_metadata.lxf.hex",
        reference: "tests/lxf/vbi_metadata.lxf.ffprobe.txt",
        probe: 100,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        reference_rc: 0,
        rust_packets: None,
    },
    Fixture {
        name: "ident_offset",
        input: "tests/lxf/ident_offset.lxf.hex",
        reference: "tests/lxf/ident_offset.lxf.ffprobe.txt",
        probe: 0,
        forced: true,
        header_error: None,
        end: AVERROR_EOF,
        reference_rc: 0,
        rust_packets: None,
    },
    Fixture {
        name: "ident_only",
        input: "tests/lxf/ident_only.lxf.hex",
        reference: "tests/lxf/ident_only.lxf.ffprobe.txt",
        probe: 100,
        forced: false,
        header_error: Some(AVERROR_EOF),
        end: 0,
        reference_rc: 1,
        rust_packets: None,
    },
    Fixture {
        name: "wrong_ident",
        input: "tests/lxf/wrong_ident.lxf.hex",
        reference: "tests/lxf/wrong_ident.lxf.ffprobe.txt",
        probe: 0,
        forced: true,
        header_error: Some(AVERROR_EOF),
        end: 0,
        reference_rc: 1,
        rust_packets: None,
    },
];

#[test]
fn oracle_lxf_demux() {
    run_fixtures(
        LXF_FIXTURES,
        || Box::new(LxfDemuxer::new()),
        "lxf",
        "VR native stream (LXF)",
        verify_lxf_streams,
    );
}

// ---------------------------------------------------------------------------
// Probe heuristics
// ---------------------------------------------------------------------------

#[test]
fn lxf_probe_heuristics() {
    let probe = |data: &[u8]| probe_bytes(data);
    assert_eq!(probe(&[]), 0);
    assert_eq!(probe(b"LEITCH\0\0"), 100);
    // The C probe buffer is zero-padded, so a short ident still matches.
    assert_eq!(probe(b"LEITCH"), 100);
    assert_eq!(probe(b"LEITCHE"), 0);
    assert_eq!(probe(b"LEITCH\x00\x01"), 0);
    assert_eq!(probe(b"leitch\0\0"), 0);
    assert_eq!(probe(b"LEITCH\0\0rest"), 100);
    // The full tag table is exact-match only.
    assert_eq!(codec_get_id(&LXF_TAGS, 0), AV_CODEC_ID_MJPEG);
    assert_eq!(codec_get_id(&LXF_TAGS, 9), AV_CODEC_ID_MPEG2VIDEO);
    assert_eq!(codec_get_id(&LXF_TAGS, 10), AV_CODEC_ID_NONE);
}
