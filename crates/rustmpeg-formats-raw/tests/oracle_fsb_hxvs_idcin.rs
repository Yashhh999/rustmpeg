//! Differential oracle tests against FFmpeg 9.1 (Gyan full build) for three
//! small demuxers newly ported from release/9.1 into this crate:
//! FSB (`fsb.c`), HXVS (`hxvs.c`) and id CIN (`idcin.c`).
//!
//! Fixture bytes are embedded as hex under `tests/fsb/`, `tests/hxvs/` and
//! `tests/idcin/`; the matching `*.ffprobe.txt` files are real ffprobe 9.1
//! output captured at dev time with
//!
//! ```text
//! ffprobe -hide_banner -fflags +noparse+nofillin \
//!         -show_format -show_streams -show_packets -show_data_hash md5 \
//!         -of default=noprint_wrappers=0 [-f <fmt>] <file>
//! ```
//!
//! `+noparse+nofillin` turns off the demux-core packet rewrites (parser
//! merging, timestamp interpolation, KEY flags for intra-only codecs), so the
//! reference packet list is exactly what the C demuxer returns. Every fixture
//! is demuxed by the Rust port and compared field by field against that
//! reference: container name, the stream fields the demuxer owns, and the
//! packet list (stream, size, pos, duration, flags, payload MD5, palette side
//! data).
//!
//! What the demuxer owns vs. what demux.c/find_stream_info adds:
//! * FSB sets no packet timestamps or durations; the reference prints N/A.
//! * HXVS sets `pts` on every packet and `AV_PKT_FLAG_KEY` on video frames
//!   whose flag word is 1. The demux-core additionally copies video pts into
//!   dts and fills the audio stream start/duration from the packets.
//! * id CIN sets `duration` (1 for video, samples for audio) and the KEY flag
//!   plus palette side data for palette-carrying video packets. PTS/DTS stay
//!   unset.
//! * No FSB, HXVS or CIN muxer exists in FFmpeg 9.1, so there is no byte-exact
//!   mux replay to check; the fixtures are crafted from the C header logic.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::{AvioRead, MemoryIo};
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_formats_raw::{FsbDemuxer, HxvsDemuxer, IdcinDemuxer};
use rustmpeg_util::hashes::AvMd5;
use rustmpeg_util::{
    AV_NOPTS_VALUE, AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, AVRational, pkt_flag,
};

// ---------------------------------------------------------------------------
// Fixture loading
// ---------------------------------------------------------------------------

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
    side_data_types: Vec<String>,
}

impl RefPacket {
    fn corrupt(&self) -> bool {
        self.flags.contains('C')
    }

    fn key(&self) -> bool {
        self.flags.contains('K')
    }
}

#[derive(Debug, Default)]
struct Reference {
    packets: Vec<RefPacket>,
    streams: Vec<Vec<(String, String)>>,
    format: Vec<(String, String)>,
    rc: i32,
}

fn parse_num(v: &str) -> Option<i64> {
    if v == "N/A" {
        None
    } else {
        Some(v.parse().unwrap_or_else(|e| panic!("{v}: {e}")))
    }
}

fn parse_rational(v: &str) -> AVRational {
    let (n, d) = v.split_once('/').unwrap_or_else(|| panic!("rational {v}"));
    AVRational::new(n.parse().unwrap(), d.parse().unwrap())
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
    }
    let mut mode = Mode::None;
    let mut pkt = RefPacket::default();
    let mut stream: Vec<(String, String)> = Vec::new();
    for line in text.lines() {
        let line = line.trim_end_matches('\r');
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
                            "side_data_type" => pkt.side_data_types.push(v.to_string()),
                            _ => {}
                        },
                        Mode::Stream => stream.push((k.to_string(), v.to_string())),
                        Mode::Format => r.format.push((k.to_string(), v.to_string())),
                        Mode::None => {}
                    }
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

    fn stream_i64(&self, idx: usize, key: &str) -> Option<i64> {
        self.stream_field(idx, key).and_then(parse_num)
    }

    fn stream_rational(&self, idx: usize, key: &str) -> AVRational {
        parse_rational(self.stream_field(idx, key).unwrap())
    }

    fn format_field(&self, key: &str) -> Option<&str> {
        self.format
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    }
}

// ---------------------------------------------------------------------------
// Shared demux driver
// ---------------------------------------------------------------------------

fn demux_all(
    label: &str,
    demux: &mut dyn InputFormat,
    data: &[u8],
) -> (AVFormatContext, Vec<rustmpeg_util::AVPacket>, i32) {
    let mut ctx = AVFormatContext::new(label);
    let mut io = MemoryIo::from_slice(data);
    demux
        .read_header(&mut ctx, &mut io)
        .unwrap_or_else(|e| panic!("{label}: header error {e}"));
    let mut packets = Vec::new();
    let end = loop {
        match demux.read_packet(&mut ctx, &mut io) {
            Ok(p) => packets.push(p),
            Err(e) => break e,
        }
    };
    (ctx, packets, end)
}

fn compare_format(label: &str, r: &Reference, ctx: &AVFormatContext, name: &str, long: &str) {
    assert_eq!(ctx.format_name, name, "{label}: format name");
    assert_eq!(ctx.format_long_name, long, "{label}: long name");
    assert_eq!(
        r.format_field("format_name"),
        Some(name),
        "{label}: ref format name"
    );
    assert_eq!(
        r.format_field("format_long_name"),
        Some(long),
        "{label}: ref long name"
    );
}

fn compare_probe(label: &str, r: &Reference, probe: i32) {
    let want = probe.to_string();
    assert_eq!(
        r.format_field("probe_score"),
        Some(want.as_str()),
        "{label}: probe score"
    );
}

fn compare_payload(label: &str, idx: usize, p: &rustmpeg_util::AVPacket, rp: &RefPacket) {
    if let Some(hash) = &rp.data_hash {
        assert_eq!(md5_hex(p.data()), *hash, "{label}: pkt {idx} md5");
    }
}

// ---------------------------------------------------------------------------
// FSB (demux only; no muxer upstream)
// ---------------------------------------------------------------------------

struct FsbFixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    probe: i32,
    header_error: Option<i32>,
    end: i32,
    codec_id: i32,
    codec_name: &'static str,
    block_align: i32,
}

const FSB_FIXTURES: &[FsbFixture] = &[
    FsbFixture {
        name: "fsb3_pcm_mono",
        input: "tests/fsb/fsb3_pcm_mono.fsb.hex",
        reference: "tests/fsb/fsb3_pcm_mono.fsb.ffprobe.txt",
        probe: 100,
        header_error: None,
        end: AVERROR_EOF,
        codec_id: AV_CODEC_ID_PCM_S16LE,
        codec_name: "pcm_s16le",
        block_align: 4096,
    },
    FsbFixture {
        name: "fsb3_adpcm_psx_mono",
        input: "tests/fsb/fsb3_adpcm_psx_mono.fsb.hex",
        reference: "tests/fsb/fsb3_adpcm_psx_mono.fsb.ffprobe.txt",
        probe: 100,
        header_error: None,
        end: AVERROR_EOF,
        codec_id: AV_CODEC_ID_ADPCM_PSX,
        codec_name: "adpcm_psx",
        block_align: 16,
    },
    FsbFixture {
        name: "fsb3_ima_stereo",
        input: "tests/fsb/fsb3_ima_stereo.fsb.hex",
        reference: "tests/fsb/fsb3_ima_stereo.fsb.ffprobe.txt",
        probe: 100,
        header_error: None,
        end: AVERROR_EOF,
        codec_id: AV_CODEC_ID_ADPCM_IMA_WAV,
        codec_name: "adpcm_ima_wav",
        block_align: 72,
    },
    FsbFixture {
        name: "fsb3_thp_stereo",
        input: "tests/fsb/fsb3_thp_stereo.fsb.hex",
        reference: "tests/fsb/fsb3_thp_stereo.fsb.ffprobe.txt",
        probe: 100,
        header_error: None,
        end: AVERROR_EOF,
        codec_id: AV_CODEC_ID_ADPCM_THP,
        codec_name: "adpcm_thp",
        block_align: 16,
    },
    FsbFixture {
        name: "fsb4_thp_stereo",
        input: "tests/fsb/fsb4_thp_stereo.fsb.hex",
        reference: "tests/fsb/fsb4_thp_stereo.fsb.ffprobe.txt",
        probe: 100,
        header_error: None,
        end: AVERROR_EOF,
        codec_id: AV_CODEC_ID_ADPCM_THP,
        codec_name: "adpcm_thp",
        block_align: 16,
    },
    FsbFixture {
        name: "fsb_bad_version",
        input: "tests/fsb/fsb_bad_version.fsb.hex",
        reference: "tests/fsb/fsb_bad_version.fsb.ffprobe.txt",
        probe: 0,
        header_error: Some(AVERROR_PATCHWELCOME),
        end: 0,
        codec_id: 0,
        codec_name: "",
        block_align: 0,
    },
    FsbFixture {
        name: "fsb_bad_format",
        input: "tests/fsb/fsb_bad_format.fsb.hex",
        reference: "tests/fsb/fsb_bad_format.fsb.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_PATCHWELCOME),
        end: 0,
        codec_id: 0,
        codec_name: "",
        block_align: 0,
    },
    FsbFixture {
        name: "fsb_bad_rate",
        input: "tests/fsb/fsb_bad_rate.fsb.hex",
        reference: "tests/fsb/fsb_bad_rate.fsb.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
        codec_id: 0,
        codec_name: "",
        block_align: 0,
    },
    FsbFixture {
        name: "fsb_truncated",
        input: "tests/fsb/fsb_truncated.fsb.hex",
        reference: "tests/fsb/fsb_truncated.fsb.ffprobe.txt",
        probe: 100,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
        codec_id: 0,
        codec_name: "",
        block_align: 0,
    },
];

#[test]
fn oracle_fsb_demux() {
    for f in FSB_FIXTURES {
        let data = load_hex(f.input);
        let r = parse_reference(f.reference);
        let mut demux = FsbDemuxer::new();
        assert_eq!(demux.probe(&data), f.probe, "{}: probe", f.name);

        let mut ctx = AVFormatContext::new(f.name);
        let mut io = MemoryIo::from_slice(&data);
        if let Err(e) = demux.read_header(&mut ctx, &mut io) {
            assert_eq!(Some(e), f.header_error, "{}: header error", f.name);
            assert_eq!(r.rc, 1, "{}: ffprobe should fail too", f.name);
            continue;
        }
        assert_eq!(
            f.header_error, None,
            "{}: unexpected header success",
            f.name
        );

        compare_format(f.name, &r, &ctx, "fsb", "FMOD Sample Bank");
        compare_probe(f.name, &r, f.probe);
        assert_eq!(ctx.streams.len(), 1, "{}: stream count", f.name);
        assert_eq!(r.streams.len(), 1, "{}: ref stream count", f.name);

        let st = &ctx.streams[0];
        assert_eq!(
            st.codecpar.codec_type, AVMEDIA_TYPE_AUDIO,
            "{}: codec type",
            f.name
        );
        assert_eq!(
            r.stream_field(0, "codec_type"),
            Some("audio"),
            "{}: ref codec type",
            f.name
        );
        assert_eq!(st.codecpar.codec_id, f.codec_id, "{}: codec id", f.name);
        assert_eq!(
            r.stream_field(0, "codec_name"),
            Some(f.codec_name),
            "{}: ref codec",
            f.name
        );
        assert_eq!(st.codecpar.codec_tag, 0, "{}: codec tag", f.name);
        assert_eq!(
            st.codecpar.block_align, f.block_align,
            "{}: block align",
            f.name
        );
        assert_eq!(
            r.stream_i64(0, "sample_rate"),
            Some(i64::from(st.codecpar.sample_rate)),
            "{}: sample rate",
            f.name
        );
        assert_eq!(
            r.stream_i64(0, "channels"),
            Some(i64::from(st.codecpar.ch_layout.nb_channels)),
            "{}: channels",
            f.name
        );
        // fsb.c only sets nb_channels, so the layout mask stays 0.
        assert_eq!(st.codecpar.ch_layout.mask, 0, "{}: channel mask", f.name);
        assert_eq!(
            r.stream_field(0, "channel_layout"),
            Some("unknown"),
            "{}: ref layout",
            f.name
        );
        assert_eq!(
            r.stream_rational(0, "time_base"),
            st.time_base,
            "{}: time base",
            f.name
        );
        assert_eq!(
            r.stream_i64(0, "duration_ts"),
            Some(st.duration),
            "{}: stream duration",
            f.name
        );
        assert_eq!(
            st.start_time, AV_NOPTS_VALUE,
            "{}: start time untouched",
            f.name
        );
        assert_eq!(
            r.stream_i64(0, "start_pts"),
            None,
            "{}: ref start pts N/A",
            f.name
        );
        if let Some(hash) = r.stream_field(0, "extradata_hash") {
            assert_eq!(
                md5_hex(&st.codecpar.extradata),
                *hash.strip_prefix("MD5:").unwrap(),
                "{}: extradata md5",
                f.name
            );
            assert_eq!(
                r.stream_i64(0, "extradata_size"),
                Some(st.codecpar.extradata.len() as i64),
                "{}: extradata size",
                f.name
            );
        }

        let (_ctx, packets, end) = demux_all(f.name, &mut demux, &data);
        assert_eq!(end, f.end, "{}: end of stream", f.name);
        assert_eq!(packets.len(), r.packets.len(), "{}: packet count", f.name);
        for (idx, (p, rp)) in packets.iter().zip(&r.packets).enumerate() {
            assert_eq!(
                p.stream_index, rp.stream_index,
                "{}: pkt {idx} stream",
                f.name
            );
            assert_eq!(p.size(), rp.size, "{}: pkt {idx} size", f.name);
            assert_eq!(Some(p.pos), rp.pos, "{}: pkt {idx} pos", f.name);
            assert_eq!(p.pts, AV_NOPTS_VALUE, "{}: pkt {idx} pts", f.name);
            assert_eq!(p.dts, AV_NOPTS_VALUE, "{}: pkt {idx} dts", f.name);
            assert_eq!(p.duration, 0, "{}: pkt {idx} duration", f.name);
            assert_eq!(p.flags, 0, "{}: pkt {idx} flags", f.name);
            assert!(!rp.key(), "{}: pkt {idx} ref key", f.name);
            assert!(!rp.corrupt(), "{}: pkt {idx} ref corrupt", f.name);
            compare_payload(f.name, idx, p, rp);
        }
    }
}

// ---------------------------------------------------------------------------
// HXVS (demux only; no muxer upstream)
// ---------------------------------------------------------------------------

struct HxvsFixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    /// Score of the full-buffer probe (the C logic on the whole file).
    probe_full: i32,
    /// Whether ffprobe's probe_score is comparable (the probe window ffmpeg
    /// uses may stop before the trailing HXFI table).
    check_ref_probe: bool,
    header_error: Option<i32>,
    end: i32,
    width: i32,
    height: i32,
    video_codec_id: i32,
    video_codec_name: &'static str,
    video_start_time: i64,
    video_duration: i64,
}

const HXVS_FIXTURES: &[HxvsFixture] = &[
    HxvsFixture {
        name: "hxvs_full",
        input: "tests/hxvs/hxvs_full.h264.hex",
        reference: "tests/hxvs/hxvs_full.h264.ffprobe.txt",
        probe_full: 100,
        check_ref_probe: false,
        header_error: None,
        end: AVERROR_EOF,
        width: 320,
        height: 240,
        video_codec_id: AV_CODEC_ID_H264,
        video_codec_name: "h264",
        video_start_time: 1000,
        video_duration: 250,
    },
    HxvsFixture {
        name: "hxvs_video_only",
        input: "tests/hxvs/hxvs_video_only.h264.hex",
        reference: "tests/hxvs/hxvs_video_only.h264.ffprobe.txt",
        probe_full: 52,
        check_ref_probe: true,
        header_error: None,
        end: AVERROR_EOF,
        width: 64,
        height: 48,
        video_codec_id: AV_CODEC_ID_HEVC,
        video_codec_name: "hevc",
        video_start_time: AV_NOPTS_VALUE,
        video_duration: AV_NOPTS_VALUE,
    },
    HxvsFixture {
        name: "hxvs_audio_only",
        input: "tests/hxvs/hxvs_audio_only.h264.hex",
        reference: "tests/hxvs/hxvs_audio_only.h264.ffprobe.txt",
        probe_full: 0,
        check_ref_probe: false,
        header_error: None,
        end: AVERROR_EOF,
        width: 320,
        height: 240,
        video_codec_id: AV_CODEC_ID_H264,
        video_codec_name: "h264",
        video_start_time: AV_NOPTS_VALUE,
        video_duration: AV_NOPTS_VALUE,
    },
    HxvsFixture {
        name: "hxvs_bad_index",
        input: "tests/hxvs/hxvs_bad_index.h264.hex",
        reference: "tests/hxvs/hxvs_bad_index.h264.ffprobe.txt",
        probe_full: 100,
        check_ref_probe: false,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
        width: 0,
        height: 0,
        video_codec_id: 0,
        video_codec_name: "",
        video_start_time: 0,
        video_duration: 0,
    },
    HxvsFixture {
        name: "hxvs_truncated",
        input: "tests/hxvs/hxvs_truncated.h264.hex",
        reference: "tests/hxvs/hxvs_truncated.h264.ffprobe.txt",
        probe_full: 0,
        check_ref_probe: false,
        header_error: None,
        end: AVERROR_EOF,
        width: 0,
        height: 0,
        video_codec_id: AV_CODEC_ID_H264,
        video_codec_name: "h264",
        video_start_time: AV_NOPTS_VALUE,
        video_duration: AV_NOPTS_VALUE,
    },
];

#[test]
fn oracle_hxvs_demux() {
    for f in HXVS_FIXTURES {
        let data = load_hex(f.input);
        let r = parse_reference(f.reference);
        let mut demux = HxvsDemuxer::new();
        assert_eq!(
            demux.probe(&data),
            f.probe_full,
            "{}: full-buffer probe",
            f.name
        );

        let mut ctx = AVFormatContext::new(f.name);
        let mut io = MemoryIo::from_slice(&data);
        if let Err(e) = demux.read_header(&mut ctx, &mut io) {
            assert_eq!(Some(e), f.header_error, "{}: header error", f.name);
            assert_eq!(r.rc, 1, "{}: ffprobe should fail too", f.name);
            continue;
        }
        assert_eq!(
            f.header_error, None,
            "{}: unexpected header success",
            f.name
        );

        compare_format(f.name, &r, &ctx, "hxvs", "HXVF/HXVS IP camera format");
        if f.check_ref_probe {
            compare_probe(f.name, &r, f.probe_full);
        }
        assert_eq!(ctx.streams.len(), 2, "{}: stream count", f.name);
        assert_eq!(r.streams.len(), 2, "{}: ref stream count", f.name);

        let vst = &ctx.streams[0];
        assert_eq!(
            vst.codecpar.codec_type, AVMEDIA_TYPE_VIDEO,
            "{}: video type",
            f.name
        );
        assert_eq!(
            vst.codecpar.codec_id, f.video_codec_id,
            "{}: video codec id",
            f.name
        );
        assert_eq!(
            r.stream_field(0, "codec_name"),
            Some(f.video_codec_name),
            "{}: ref video codec",
            f.name
        );
        assert_eq!(vst.codecpar.width, f.width, "{}: width", f.name);
        assert_eq!(
            r.stream_i64(0, "width"),
            Some(i64::from(f.width)),
            "{}: ref width",
            f.name
        );
        assert_eq!(vst.codecpar.height, f.height, "{}: height", f.name);
        assert_eq!(
            vst.time_base,
            AVRational::new(1, 1000),
            "{}: video time base",
            f.name
        );
        assert_eq!(
            r.stream_rational(0, "time_base"),
            vst.time_base,
            "{}: ref video time base",
            f.name
        );
        assert_eq!(
            vst.start_time, f.video_start_time,
            "{}: video start time",
            f.name
        );
        if f.video_start_time != AV_NOPTS_VALUE {
            assert_eq!(
                r.stream_i64(0, "start_pts"),
                Some(f.video_start_time),
                "{}: ref video start",
                f.name
            );
        }
        assert_eq!(vst.duration, f.video_duration, "{}: video duration", f.name);
        if f.video_duration != AV_NOPTS_VALUE {
            assert_eq!(
                r.stream_i64(0, "duration_ts"),
                Some(f.video_duration),
                "{}: ref video duration",
                f.name
            );
        }

        let ast = &ctx.streams[1];
        assert_eq!(ast.id, 1, "{}: audio id", f.name);
        assert_eq!(
            ast.codecpar.codec_type, AVMEDIA_TYPE_AUDIO,
            "{}: audio type",
            f.name
        );
        assert_eq!(
            ast.codecpar.codec_id, AV_CODEC_ID_PCM_ALAW,
            "{}: audio codec",
            f.name
        );
        assert_eq!(
            r.stream_field(1, "codec_name"),
            Some("pcm_alaw"),
            "{}: ref audio codec",
            f.name
        );
        assert_eq!(ast.codecpar.sample_rate, 8000, "{}: audio rate", f.name);
        assert_eq!(
            r.stream_i64(1, "sample_rate"),
            Some(8000),
            "{}: ref audio rate",
            f.name
        );
        assert_eq!(
            ast.codecpar.ch_layout.nb_channels, 1,
            "{}: audio channels",
            f.name
        );
        assert_eq!(ast.codecpar.ch_layout.mask, 0x4, "{}: audio mask", f.name);
        assert_eq!(
            r.stream_field(1, "channel_layout"),
            Some("mono"),
            "{}: ref audio layout",
            f.name
        );
        assert_eq!(
            ast.time_base,
            AVRational::new(1, 1000),
            "{}: audio time base",
            f.name
        );
        // hxvs.c never touches the audio stream timing; ffprobe's values come
        // from avformat_find_stream_info.
        assert_eq!(
            ast.start_time, AV_NOPTS_VALUE,
            "{}: audio start time",
            f.name
        );
        assert_eq!(ast.duration, AV_NOPTS_VALUE, "{}: audio duration", f.name);

        let (_ctx, packets, end) = demux_all(f.name, &mut demux, &data);
        assert_eq!(end, f.end, "{}: end of stream", f.name);
        assert_eq!(packets.len(), r.packets.len(), "{}: packet count", f.name);
        for (idx, (p, rp)) in packets.iter().zip(&r.packets).enumerate() {
            assert_eq!(
                p.stream_index, rp.stream_index,
                "{}: pkt {idx} stream",
                f.name
            );
            assert_eq!(p.size(), rp.size, "{}: pkt {idx} size", f.name);
            assert_eq!(Some(p.pos), rp.pos, "{}: pkt {idx} pos", f.name);
            assert_eq!(rp.pts, Some(p.pts), "{}: pkt {idx} pts", f.name);
            assert_eq!(p.duration, 0, "{}: pkt {idx} duration", f.name);
            assert_eq!(rp.duration, None, "{}: pkt {idx} ref duration", f.name);
            assert_eq!(
                p.flags & pkt_flag::KEY != 0,
                rp.key(),
                "{}: pkt {idx} key",
                f.name
            );
            assert!(!rp.corrupt(), "{}: pkt {idx} ref corrupt", f.name);
            assert_eq!(
                p.flags & pkt_flag::CORRUPT,
                0,
                "{}: pkt {idx} corrupt",
                f.name
            );
            // The demuxer never sets dts; demux.c copies video pts into dts.
            assert_eq!(p.dts, AV_NOPTS_VALUE, "{}: pkt {idx} dts", f.name);
            compare_payload(f.name, idx, p, rp);
        }
    }
}

// ---------------------------------------------------------------------------
// id CIN (demux only; no muxer upstream)
// ---------------------------------------------------------------------------

struct IdcinFixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    probe: i32,
    header_error: Option<i32>,
    end: i32,
}

const IDCIN_FIXTURES: &[IdcinFixture] = &[
    IdcinFixture {
        name: "idcin_video_only",
        input: "tests/idcin/idcin_video_only.cin.hex",
        reference: "tests/idcin/idcin_video_only.cin.ffprobe.txt",
        probe: 50,
        header_error: None,
        end: AVERROR_EOF,
    },
    IdcinFixture {
        name: "idcin_av_palette",
        input: "tests/idcin/idcin_av_palette.cin.hex",
        reference: "tests/idcin/idcin_av_palette.cin.ffprobe.txt",
        probe: 50,
        header_error: None,
        end: AVERROR_EOF,
    },
    IdcinFixture {
        name: "idcin_u8_mono",
        input: "tests/idcin/idcin_u8_mono.cin.hex",
        reference: "tests/idcin/idcin_u8_mono.cin.ffprobe.txt",
        probe: 50,
        header_error: None,
        end: AVERROR_EOF,
    },
    IdcinFixture {
        name: "idcin_bad_command",
        input: "tests/idcin/idcin_bad_command.cin.hex",
        reference: "tests/idcin/idcin_bad_command.cin.ffprobe.txt",
        probe: 50,
        header_error: None,
        end: AVERROR_INVALIDDATA,
    },
    IdcinFixture {
        name: "idcin_short_chunk",
        input: "tests/idcin/idcin_short_chunk.cin.hex",
        reference: "tests/idcin/idcin_short_chunk.cin.ffprobe.txt",
        probe: 50,
        header_error: None,
        end: AVERROR_INVALIDDATA,
    },
    IdcinFixture {
        name: "idcin_bad_rate",
        input: "tests/idcin/idcin_bad_rate.cin.hex",
        reference: "tests/idcin/idcin_bad_rate.cin.ffprobe.txt",
        probe: 0,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
    },
    IdcinFixture {
        name: "idcin_bad_channels",
        input: "tests/idcin/idcin_bad_channels.cin.hex",
        reference: "tests/idcin/idcin_bad_channels.cin.ffprobe.txt",
        probe: 0,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
    },
    IdcinFixture {
        name: "idcin_zero_size",
        input: "tests/idcin/idcin_zero_size.cin.hex",
        reference: "tests/idcin/idcin_zero_size.cin.ffprobe.txt",
        probe: 0,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
    },
    IdcinFixture {
        name: "idcin_truncated",
        input: "tests/idcin/idcin_truncated.cin.hex",
        reference: "tests/idcin/idcin_truncated.cin.ffprobe.txt",
        probe: 0,
        header_error: Some(AVERROR_EOF),
        end: 0,
    },
];

#[test]
fn oracle_idcin_demux() {
    for f in IDCIN_FIXTURES {
        let data = load_hex(f.input);
        let r = parse_reference(f.reference);
        let mut demux = IdcinDemuxer::new();
        assert_eq!(demux.probe(&data), f.probe, "{}: probe", f.name);

        let mut ctx = AVFormatContext::new(f.name);
        let mut io = MemoryIo::from_slice(&data);
        if let Err(e) = demux.read_header(&mut ctx, &mut io) {
            assert_eq!(Some(e), f.header_error, "{}: header error", f.name);
            assert_eq!(r.rc, 1, "{}: ffprobe should fail too", f.name);
            continue;
        }
        assert_eq!(
            f.header_error, None,
            "{}: unexpected header success",
            f.name
        );

        compare_format(f.name, &r, &ctx, "idcin", "id Cinematic");
        compare_probe(f.name, &r, f.probe);
        assert_eq!(
            ctx.streams.len(),
            r.streams.len(),
            "{}: stream count",
            f.name
        );

        for (idx, st) in ctx.streams.iter().enumerate() {
            assert_eq!(st.start_time, 0, "{}: stream {idx} start time", f.name);
            assert_eq!(
                r.stream_i64(idx, "start_pts"),
                Some(0),
                "{}: ref stream {idx} start",
                f.name
            );
            assert_eq!(
                r.stream_rational(idx, "time_base"),
                st.time_base,
                "{}: stream {idx} time base",
                f.name
            );
            match r.stream_field(idx, "extradata_hash") {
                Some(hash) => assert_eq!(
                    md5_hex(&st.codecpar.extradata),
                    *hash.strip_prefix("MD5:").unwrap(),
                    "{}: stream {idx} extradata md5",
                    f.name
                ),
                None => assert!(
                    st.codecpar.extradata.is_empty(),
                    "{}: stream {idx} extradata",
                    f.name
                ),
            }
            match st.codecpar.codec_id {
                AV_CODEC_ID_IDCIN => {
                    assert_eq!(
                        st.codecpar.codec_type, AVMEDIA_TYPE_VIDEO,
                        "{}: video type",
                        f.name
                    );
                    assert_eq!(
                        r.stream_field(idx, "codec_name"),
                        Some("idcin"),
                        "{}: ref video codec",
                        f.name
                    );
                    assert_eq!(st.codecpar.codec_tag, 0, "{}: video tag", f.name);
                    assert_eq!(
                        r.stream_i64(idx, "width"),
                        Some(i64::from(st.codecpar.width)),
                        "{}: width",
                        f.name
                    );
                    assert_eq!(
                        r.stream_i64(idx, "height"),
                        Some(i64::from(st.codecpar.height)),
                        "{}: height",
                        f.name
                    );
                }
                AV_CODEC_ID_PCM_S16LE | AV_CODEC_ID_PCM_U8 => {
                    let want = if st.codecpar.codec_id == AV_CODEC_ID_PCM_U8 {
                        "pcm_u8"
                    } else {
                        "pcm_s16le"
                    };
                    assert_eq!(
                        st.codecpar.codec_type, AVMEDIA_TYPE_AUDIO,
                        "{}: audio type",
                        f.name
                    );
                    assert_eq!(
                        r.stream_field(idx, "codec_name"),
                        Some(want),
                        "{}: ref audio codec",
                        f.name
                    );
                    assert_eq!(st.codecpar.codec_tag, 1, "{}: audio tag", f.name);
                    assert_eq!(
                        r.stream_i64(idx, "sample_rate"),
                        Some(i64::from(st.codecpar.sample_rate)),
                        "{}: audio rate",
                        f.name
                    );
                    assert_eq!(
                        r.stream_i64(idx, "channels"),
                        Some(i64::from(st.codecpar.ch_layout.nb_channels)),
                        "{}: audio channels",
                        f.name
                    );
                    let layout = r.stream_field(idx, "channel_layout").unwrap();
                    let want_mask = match layout {
                        "mono" => 0x4,
                        "stereo" => 0x3,
                        other => panic!("{}: unmapped layout {other}", f.name),
                    };
                    assert_eq!(
                        st.codecpar.ch_layout.mask, want_mask,
                        "{}: audio mask",
                        f.name
                    );
                    assert_eq!(
                        r.stream_i64(idx, "bits_per_sample"),
                        Some(i64::from(st.codecpar.bits_per_coded_sample)),
                        "{}: bits per coded sample",
                        f.name
                    );
                    assert_eq!(
                        st.codecpar.block_align,
                        st.codecpar.ch_layout.nb_channels * (st.codecpar.bits_per_coded_sample / 8),
                        "{}: block align",
                        f.name
                    );
                }
                other => panic!("{}: unexpected codec {other}", f.name),
            }
        }

        let (_ctx, packets, end) = demux_all(f.name, &mut demux, &data);
        assert_eq!(end, f.end, "{}: end of stream", f.name);
        assert_eq!(packets.len(), r.packets.len(), "{}: packet count", f.name);
        for (idx, (p, rp)) in packets.iter().zip(&r.packets).enumerate() {
            assert_eq!(
                p.stream_index, rp.stream_index,
                "{}: pkt {idx} stream",
                f.name
            );
            assert_eq!(p.size(), rp.size, "{}: pkt {idx} size", f.name);
            assert_eq!(Some(p.pos), rp.pos, "{}: pkt {idx} pos", f.name);
            assert_eq!(
                rp.duration,
                Some(p.duration),
                "{}: pkt {idx} duration",
                f.name
            );
            assert_eq!(p.pts, AV_NOPTS_VALUE, "{}: pkt {idx} pts", f.name);
            assert_eq!(p.dts, AV_NOPTS_VALUE, "{}: pkt {idx} dts", f.name);
            assert_eq!(rp.pts, None, "{}: pkt {idx} ref pts", f.name);
            assert_eq!(rp.dts, None, "{}: pkt {idx} ref dts", f.name);
            // Only palette-carrying video packets are flagged KEY by the
            // demuxer; demux.c adds the rest for intra-only codecs, but with
            // +noparse+nofillin the reference matches the demuxer directly.
            assert_eq!(
                p.flags & pkt_flag::KEY != 0,
                rp.key(),
                "{}: pkt {idx} key",
                f.name
            );
            assert!(!rp.corrupt(), "{}: pkt {idx} ref corrupt", f.name);
            assert_eq!(
                p.flags & pkt_flag::CORRUPT,
                0,
                "{}: pkt {idx} corrupt",
                f.name
            );
            let have_palette = p.side_data.iter().any(|(t, d)| *t == 0 && d.len() == 1024);
            assert_eq!(
                have_palette,
                rp.side_data_types.iter().any(|t| t == "Palette"),
                "{}: pkt {idx} palette side data",
                f.name
            );
            compare_payload(f.name, idx, p, rp);
        }

        // read_seek returns to first_pkt_pos (right after the Huffman table).
        let mut d2 = IdcinDemuxer::new();
        let mut c2 = AVFormatContext::new(f.name);
        let mut io2 = MemoryIo::from_slice(&data);
        d2.read_header(&mut c2, &mut io2).unwrap();
        d2.read_seek(&mut c2, &mut io2, 0, false).unwrap();
        assert_eq!(io2.avio_tell(), 20 + 65536, "{}: seek position", f.name);
    }
}
