//! Differential oracle tests for the Magic Lantern Video (MLV) demuxer
//! (`rustmpeg_formats_raw::mlvdec`), ported from `libavformat/mlvdec.c`
//! (FFmpeg release/9.1).
//!
//! Fixtures are embedded as hex; the references are real ffprobe 9.1
//! (Gyan 9.1-full build) output captured at dev time with
//! `-fflags noparse -show_format -show_streams -show_packets
//! -show_data_hash md5` (`-f mlv` for the probe-negative fixtures).
//!
//! What the demuxer owns vs. what demux.c/find_stream_info adds:
//! * read_header owns the stream codec parameters, the video time base
//!   (1/fps, from the swapped fps num/den), pts_wrap_bits 64, the frame
//!   count, duration (= index length) and the metadata dictionary.
//! * read_packet owns pts (= the round-robin frame counter), stream_index,
//!   size, pos (av_get_packet) and the CORRUPT flag on short reads. dts
//!   stays AV_NOPTS_VALUE and duration 0 (compute_pkt_fields fills them
//!   downstream); the KEY flag is added downstream for intra-only codecs
//!   (rawvideo/pcm), so only the demuxer->ffprobe direction is checked.
//! * The audio time base stays at the 0/1 default: avpriv_set_pts_info
//!   (ast, 33, 1, sample_rate=0) is a no-op (the WAVI block is parsed
//!   after the stream is created); ffprobe's 1/90000 comes from
//!   find_stream_info.
//! * yuv: the demuxer writes codec_tag 0; ffprobe's I420 tag is set by
//!   find_stream_info's rawvideo probe, so the tag is asserted directly.
//! * Empty packets (bits_per_coded_sample == 0, e.g. yuv/jpeg/h264) get
//!   pos = -1 upstream (av_packet_unref); the shared av_get_packet helper
//!   keeps the tell, so pos is not compared for size-0 packets.
//! * delta/lzma classes: read_packet returns AVERROR_PATCHWELCOME before
//!   emitting any packet (ffprobe reports no packets).
//! * Secondary MLV parts (<name>00 .. <name>99) are not opened: the local
//!   InputFormat has no io_open callback (see the module docs).

use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_ADPCM_MS, AV_CODEC_ID_H264, AV_CODEC_ID_MJPEG, AV_CODEC_ID_NONE,
    AV_CODEC_ID_PCM_S16LE, AV_CODEC_ID_RAWVIDEO, AV_CODEC_ID_TIFF, AVMEDIA_TYPE_AUDIO,
    AVMEDIA_TYPE_VIDEO,
};
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_formats_raw::mlvdec::{probe_bytes, MlvDemuxer};
use rustmpeg_util::hashes::AvMd5;
use rustmpeg_util::{
    AV_NOPTS_VALUE, AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, AVRational,
    pkt_flag,
};

fn decode_hex(s: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(s.len() / 2);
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

fn md5_hex(data: &[u8]) -> String {
    use std::fmt::Write as _;
    let digest = AvMd5::digest(data);
    let mut s = String::with_capacity(32);
    for b in digest {
        let _ = write!(s, "{b:02x}");
    }
    s
}

fn parse_rational(s: &str) -> AVRational {
    let (n, d) = s.split_once('/').unwrap_or_else(|| panic!("rational {s}"));
    AVRational::new(n.parse().unwrap(), d.parse().unwrap())
}

fn parse_codec_tag(s: &str) -> u32 {
    let hex = s.strip_prefix("0x").unwrap_or(s);
    u32::from_str_radix(hex, 16).unwrap_or_else(|e| panic!("{s}: {e}"))
}

fn codec_id_from_name(name: &str) -> i32 {
    match name {
        "rawvideo" => AV_CODEC_ID_RAWVIDEO,
        "tiff" => AV_CODEC_ID_TIFF,
        "mjpeg" => AV_CODEC_ID_MJPEG,
        "h264" => AV_CODEC_ID_H264,
        "pcm_s16le" => AV_CODEC_ID_PCM_S16LE,
        "adpcm_ms" => AV_CODEC_ID_ADPCM_MS,
        "unknown" => AV_CODEC_ID_NONE,
        other => panic!("unmapped codec name {other}"),
    }
}

#[derive(Debug, Default, Clone)]
struct RefPacket {
    stream_index: i32,
    pts: Option<i64>,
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
    rc: i32,
}

fn parse_num(v: &str) -> Option<i64> {
    if v == "N/A" {
        None
    } else {
        Some(v.parse().unwrap_or_else(|e| panic!("{v}: {e}")))
    }
}

fn parse_reference(text: &str) -> Reference {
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
            "[/FORMAT]" | "[stderr]" => mode = Mode::None,
            _ if line.starts_with("[rc=") => {
                r.rc = line[4..line.len() - 1].parse().unwrap();
            }
            _ => {
                if let Some((k, v)) = line.split_once('=') {
                    match mode {
                        Mode::Packet => match k {
                            "stream_index" => pkt.stream_index = v.parse().unwrap(),
                            "pts" => pkt.pts = parse_num(v),
                            "size" => pkt.size = v.parse().unwrap(),
                            "pos" => pkt.pos = parse_num(v),
                            "flags" => pkt.flags = v.to_string(),
                            "data_hash" => {
                                pkt.data_hash = v.strip_prefix("MD5:").map(str::to_string)
                            }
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

    fn stream_num(&self, idx: usize, key: &str) -> i64 {
        self.stream_i64(idx, key).unwrap_or(0)
    }

    fn format_field(&self, key: &str) -> Option<&str> {
        self.format
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    }
}

struct Fixture {
    name: &'static str,
    hex: &'static str,
    reference: &'static str,
    probe: i32,
    forced: bool,
    header_error: Option<i32>,
    end: i32,
    reference_rc: i32,
}

fn metadata_get(ctx: &AVFormatContext, key: &str) -> Option<String> {
    rustmpeg_util::opt::av_dict_get(ctx.metadata.as_ref(), key, None, 0)
        .and_then(|e| e.value.clone())
}

fn verify_streams(name: &str, ctx: &AVFormatContext, r: &Reference) {
    assert_eq!(ctx.streams.len(), r.streams.len(), "{name}: stream count");
    for (i, st) in ctx.streams.iter().enumerate() {
        let rf = |k: &str| r.stream_field(i, k);
        let codec_type = match st.codecpar.codec_type {
            AVMEDIA_TYPE_VIDEO => "video",
            AVMEDIA_TYPE_AUDIO => "audio",
            other => panic!("{name}: unmapped media type {other}"),
        };
        assert_eq!(rf("codec_type"), Some(codec_type), "{name}: stream {i} codec type");
        assert_eq!(
            codec_id_from_name(rf("codec_name").unwrap()),
            st.codecpar.codec_id,
            "{name}: stream {i} codec id"
        );
        // yuv: find_stream_info overwrites the demuxer's codec_tag 0 with I420.
        if rf("pix_fmt") != Some("yuv420p") {
            assert_eq!(
                parse_codec_tag(rf("codec_tag").unwrap()),
                st.codecpar.codec_tag,
                "{name}: stream {i} codec tag"
            );
        } else {
            assert_eq!(st.codecpar.codec_tag, 0, "{name}: stream {i} yuv codec tag");
        }
        if st.codecpar.codec_type == AVMEDIA_TYPE_VIDEO {
            assert_eq!(
                parse_rational(rf("time_base").unwrap()),
                st.time_base,
                "{name}: stream {i} time base"
            );
            assert_eq!(st.pts_wrap_bits, 64, "{name}: stream {i} wrap bits");
        } else {
            // avpriv_set_pts_info(ast, 33, 1, 0) is a no-op upstream.
            assert_eq!(st.time_base, AVRational::new(0, 1), "{name}: stream {i} audio tb");
            assert_eq!(st.pts_wrap_bits, 33, "{name}: stream {i} audio wrap bits");
        }
        assert_eq!(st.start_time, AV_NOPTS_VALUE, "{name}: stream {i} start time");
        assert_eq!(
            r.stream_i64(i, "duration_ts").unwrap(),
            st.duration,
            "{name}: stream {i} duration"
        );
        assert_eq!(r.stream_num(i, "nb_frames"), st.nb_frames, "{name}: stream {i} nb_frames");
        if let Some(w) = r.stream_i64(i, "width") {
            assert_eq!(w, i64::from(st.codecpar.width), "{name}: stream {i} width");
        }
        if let Some(h) = r.stream_i64(i, "height") {
            assert_eq!(h, i64::from(st.codecpar.height), "{name}: stream {i} height");
        }
        if st.codecpar.codec_type == AVMEDIA_TYPE_AUDIO {
            assert_eq!(
                r.stream_num(i, "sample_rate"),
                i64::from(st.codecpar.sample_rate),
                "{name}: stream {i} sample rate"
            );
            assert_eq!(
                r.stream_num(i, "channels"),
                i64::from(st.codecpar.ch_layout.nb_channels),
                "{name}: stream {i} channels"
            );
            assert_eq!(r.stream_num(i, "bit_rate"), st.codecpar.bit_rate, "{name}: stream {i} bit rate");
        }
        // find_stream_info guesses the frame rates; the demuxer leaves 0/0.
        assert_eq!(st.avg_frame_rate, AVRational::new(0, 1), "{name}: stream {i} avg fps");
        assert_eq!(st.r_frame_rate, AVRational::new(0, 1), "{name}: stream {i} r fps");
    }
}

fn verify_metadata(name: &str, ctx: &AVFormatContext, r: &Reference) {
    let mut seen = 0;
    for (k, v) in &r.format {
        if let Some(key) = k.strip_prefix("TAG:") {
            seen += 1;
            assert_eq!(metadata_get(ctx, key), Some(v.to_string()),
                "{name}: metadata {key}");
        }
    }
    // every Rust metadata entry must be visible in ffprobe too
    let mut rust_count = 0;
    if let Some(dict) = ctx.metadata.as_ref() {
        for e in dict.entries() {
            rust_count += 1;
            assert_eq!(r.format_field(&format!("TAG:{}", e.key)), e.value.as_deref(),
                "{name}: extra metadata {}", e.key);
        }
    }
    assert_eq!(seen, rust_count, "{name}: metadata count");
}

fn run_fixtures(fixtures: &[Fixture]) {
    for f in fixtures {
        let data = decode_hex(f.hex);
        let r = parse_reference(f.reference);
        let mut demux = MlvDemuxer::new();

        assert_eq!(demux.probe(&data), f.probe, "{}: probe", f.name);
        assert_eq!(probe_bytes(&data), f.probe, "{}: probe_bytes", f.name);
        if !f.forced {
            if let Some(score) = r.format_field("probe_score") {
                assert_eq!(score.parse::<i32>().unwrap(), f.probe, "{}: ffprobe probe score", f.name);
            }
        }

        let mut ctx = AVFormatContext::new(f.name);
        let mut io = MemoryIo::from_slice(&data);
        match demux.read_header(&mut ctx, &mut io) {
            Err(e) => {
                assert_eq!(Some(e), f.header_error, "{}: header error", f.name);
                assert_eq!(r.rc, f.reference_rc, "{}: ffprobe rc", f.name);
                continue;
            }
            Ok(()) => assert_eq!(f.header_error, None, "{}: unexpected header success", f.name),
        }

        assert_eq!(ctx.format_name, "mlv", "{}: format name", f.name);
        assert_eq!(ctx.format_long_name, "Magic Lantern Video (MLV)", "{}: format long name", f.name);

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
        verify_metadata(f.name, &ctx, &r);

        assert_eq!(packets.len(), r.packets.len(), "{}: packet count", f.name);
        for (idx, (p, rp)) in packets.iter().zip(&r.packets).enumerate() {
            assert_eq!(p.stream_index, rp.stream_index, "{}: pkt {idx} stream index", f.name);
            assert_eq!(p.size(), rp.size, "{}: pkt {idx} size", f.name);
            if p.size() > 0 {
                match rp.pos {
                    Some(pos) => assert_eq!(p.pos, pos, "{}: pkt {idx} pos", f.name),
                    None => assert_eq!(p.pos, -1, "{}: pkt {idx} pos (ffprobe N/A)", f.name),
                }
            }
            if let Some(hash) = &rp.data_hash {
                assert_eq!(md5_hex(p.data()), *hash, "{}: pkt {idx} md5", f.name);
            }
            if p.flags & pkt_flag::KEY != 0 {
                assert!(rp.flags.contains('K'), "{}: pkt {idx} demuxer key flag missing in ffprobe ({})", f.name, rp.flags);
            }
            assert_eq!(p.flags & pkt_flag::CORRUPT != 0, rp.flags.contains('C'), "{}: pkt {idx} corrupt flag (ffprobe {})", f.name, rp.flags);
            assert_eq!(p.dts, AV_NOPTS_VALUE, "{}: pkt {idx} dts default", f.name);
            assert_eq!(p.duration, 0, "{}: pkt {idx} duration default", f.name);
            assert_eq!(p.flags & !(pkt_flag::KEY | pkt_flag::CORRUPT), 0, "{}: pkt {idx} only KEY/CORRUPT can be set", f.name);
            assert_eq!(Some(p.pts), rp.pts, "{}: pkt {idx} pts", f.name);
        }
    }
}

static FIXTURES: &[Fixture] = &[
    Fixture {
        name: "basic_video",
        hex: BASIC_VIDEO_HEX,
        reference: BASIC_VIDEO_REF,
        probe: 100,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        reference_rc: 0,
    },
    Fixture {
        name: "video_audio",
        hex: VIDEO_AUDIO_HEX,
        reference: VIDEO_AUDIO_REF,
        probe: 100,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        reference_rc: 0,
    },
    Fixture {
        name: "metadata",
        hex: METADATA_HEX,
        reference: METADATA_REF,
        probe: 100,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        reference_rc: 0,
    },
    Fixture {
        name: "lj92",
        hex: LJ92_HEX,
        reference: LJ92_REF,
        probe: 100,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        reference_rc: 0,
    },
    Fixture {
        name: "audio_only",
        hex: AUDIO_ONLY_HEX,
        reference: AUDIO_ONLY_REF,
        probe: 100,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        reference_rc: 0,
    },
    Fixture {
        name: "yuv",
        hex: YUV_HEX,
        reference: YUV_REF,
        probe: 100,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        reference_rc: 0,
    },
    Fixture {
        name: "jpeg",
        hex: JPEG_HEX,
        reference: JPEG_REF,
        probe: 100,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        reference_rc: 0,
    },
    Fixture {
        name: "h264",
        hex: H264_HEX,
        reference: H264_REF,
        probe: 100,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        reference_rc: 0,
    },
    Fixture {
        name: "no_streams",
        hex: NO_STREAMS_HEX,
        reference: NO_STREAMS_REF,
        probe: 100,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        reference_rc: 0,
    },
    Fixture {
        name: "unknown_class",
        hex: UNKNOWN_CLASS_HEX,
        reference: UNKNOWN_CLASS_REF,
        probe: 100,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        reference_rc: 0,
    },
    Fixture {
        name: "delta_class",
        hex: DELTA_CLASS_HEX,
        reference: DELTA_CLASS_REF,
        probe: 100,
        forced: false,
        header_error: None,
        end: AVERROR_PATCHWELCOME,
        reference_rc: 0,
    },
    Fixture {
        name: "lzma_class",
        hex: LZMA_CLASS_HEX,
        reference: LZMA_CLASS_REF,
        probe: 100,
        forced: false,
        header_error: None,
        end: AVERROR_PATCHWELCOME,
        reference_rc: 0,
    },
    Fixture {
        name: "wavi_adpcm",
        hex: WAVI_ADPCM_HEX,
        reference: WAVI_ADPCM_REF,
        probe: 100,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        reference_rc: 0,
    },
    Fixture {
        name: "info_empty",
        hex: INFO_EMPTY_HEX,
        reference: INFO_EMPTY_REF,
        probe: 100,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        reference_rc: 0,
    },
    Fixture {
        name: "rtci_weird",
        hex: RTCI_WEIRD_HEX,
        reference: RTCI_WEIRD_REF,
        probe: 100,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        reference_rc: 0,
    },
    Fixture {
        name: "rtci_max_valid",
        hex: RTCI_MAX_VALID_HEX,
        reference: RTCI_MAX_VALID_REF,
        probe: 100,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        reference_rc: 0,
    },
    Fixture {
        name: "rtci_year_10000",
        hex: RTCI_YEAR_10000_HEX,
        reference: RTCI_YEAR_10000_REF,
        probe: 100,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        reference_rc: 0,
    },
    Fixture {
        name: "trunc_block",
        hex: TRUNC_BLOCK_HEX,
        reference: TRUNC_BLOCK_REF,
        probe: 100,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        reference_rc: 0,
    },
    Fixture {
        name: "bad_header",
        hex: BAD_HEADER_HEX,
        reference: BAD_HEADER_REF,
        probe: 0,
        forced: false,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
        reference_rc: 1,
    },
    Fixture {
        name: "no_index",
        hex: NO_INDEX_HEX,
        reference: NO_INDEX_REF,
        probe: 100,
        forced: false,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
        reference_rc: 1,
    },
    Fixture {
        name: "bad_bits",
        hex: BAD_BITS_HEX,
        reference: BAD_BITS_REF,
        probe: 100,
        forced: false,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
        reference_rc: 1,
    },
    Fixture {
        name: "bad_dims",
        hex: BAD_DIMS_HEX,
        reference: BAD_DIMS_REF,
        probe: 100,
        forced: false,
        header_error: Some(-22),
        end: 0,
        reference_rc: 1,
    },
    Fixture {
        name: "wavi_bad_rate",
        hex: WAVI_BAD_RATE_HEX,
        reference: WAVI_BAD_RATE_REF,
        probe: 100,
        forced: false,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
        reference_rc: 1,
    },
    Fixture {
        name: "vers_huge",
        hex: VERS_HUGE_HEX,
        reference: VERS_HUGE_REF,
        probe: 100,
        forced: false,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
        reference_rc: 1,
    },
    Fixture {
        name: "probe_bad_magic",
        hex: PROBE_BAD_MAGIC_HEX,
        reference: PROBE_BAD_MAGIC_REF,
        probe: 0,
        forced: true,
        header_error: None,
        end: AVERROR_EOF,
        reference_rc: 0,
    },
    Fixture {
        name: "probe_bad_version",
        hex: PROBE_BAD_VERSION_HEX,
        reference: PROBE_BAD_VERSION_REF,
        probe: 0,
        forced: true,
        header_error: None,
        end: AVERROR_EOF,
        reference_rc: 0,
    },
    Fixture {
        name: "probe_small_size",
        hex: PROBE_SMALL_SIZE_HEX,
        reference: PROBE_SMALL_SIZE_REF,
        probe: 0,
        forced: true,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
        reference_rc: 1,
    },
];

#[test]
fn oracle_mlv_demux() {
    run_fixtures(FIXTURES);
}

const BASIC_VIDEO_HEX: &str = "4d4c56493400000076322e30000000008877665544332211000001000000000001000000030000000000000030750000e903000052415749b40000000000000000000000400020000100000000000000000000000000000000000000000000001000000000000000ffff0000000000000000000000000000000000000000000000000000000000000000000000000000000000000001010200000000010000000000000000000000010000000000000000000000000000000000000001000000000000000000000000000000000000000000000000000000010000000000000000000000000000005649444620100000000000000000000000000000000000000000000000000000030a11181f262d343b424950575e656c737a81888f969da4abb2b9c0c7ced5dce3eaf1f8ff060d141b222930373e454c535a61686f767d848b9299a0a7aeb5bcc3cad1d8dfe6edf4fb020910171e252c333a41484f565d646b727980878e959ca3aab1b8bfc6cdd4dbe2e9f0f7fe050c131a21282f363d444b525960676e757c838a91989fa6adb4bbc2c9d0d7dee5ecf3fa01080f161d242b323940474e555c636a71787f868d949ba2a9b0b7bec5ccd3dae1e8eff6fd040b121920272e353c434a51585f666d747b828990979ea5acb3bac1c8cfd6dde4ebf2f900070e151c232a31383f464d545b626970777e858c939aa1a8afb6bdc4cbd2d9e0e7eef5fc030a11181f262d343b424950575e656c737a81888f969da4abb2b9c0c7ced5dce3eaf1f8ff060d141b222930373e454c535a61686f767d848b9299a0a7aeb5bcc3cad1d8dfe6edf4fb020910171e252c333a41484f565d646b727980878e959ca3aab1b8bfc6cdd4dbe2e9f0f7fe050c131a21282f363d444b525960676e757c838a91989fa6adb4bbc2c9d0d7dee5ecf3fa01080f161d242b323940474e555c636a71787f868d949ba2a9b0b7bec5ccd3dae1e8eff6fd040b121920272e353c434a51585f666d747b828990979ea5acb3bac1c8cfd6dde4ebf2f900070e151c232a31383f464d545b626970777e858c939aa1a8afb6bdc4cbd2d9e0e7eef5fc030a11181f262d343b424950575e656c737a81888f969da4abb2b9c0c7ced5dce3eaf1f8ff060d141b222930373e454c535a61686f767d848b9299a0a7aeb5bcc3cad1d8dfe6edf4fb020910171e252c333a41484f565d646b727980878e959ca3aab1b8bfc6cdd4dbe2e9f0f7fe050c131a21282f363d444b525960676e757c838a91989fa6adb4bbc2c9d0d7dee5ecf3fa01080f161d242b323940474e555c636a71787f868d949ba2a9b0b7bec5ccd3dae1e8eff6fd040b121920272e353c434a51585f666d747b828990979ea5acb3bac1c8cfd6dde4ebf2f900070e151c232a31383f464d545b626970777e858c939aa1a8afb6bdc4cbd2d9e0e7eef5fc030a11181f262d343b424950575e656c737a81888f969da4abb2b9c0c7ced5dce3eaf1f8ff060d141b222930373e454c535a61686f767d848b9299a0a7aeb5bcc3cad1d8dfe6edf4fb020910171e252c333a41484f565d646b727980878e959ca3aab1b8bfc6cdd4dbe2e9f0f7fe050c131a21282f363d444b525960676e757c838a91989fa6adb4bbc2c9d0d7dee5ecf3fa01080f161d242b323940474e555c636a71787f868d949ba2a9b0b7bec5ccd3dae1e8eff6fd040b121920272e353c434a51585f666d747b828990979ea5acb3bac1c8cfd6dde4ebf2f900070e151c232a31383f464d545b626970777e858c939aa1a8afb6bdc4cbd2d9e0e7eef5fc030a11181f262d343b424950575e656c737a81888f969da4abb2b9c0c7ced5dce3eaf1f8ff060d141b222930373e454c535a61686f767d848b9299a0a7aeb5bcc3cad1d8dfe6edf4fb020910171e252c333a41484f565d646b727980878e959ca3aab1b8bfc6cdd4dbe2e9f0f7fe050c131a21282f363d444b525960676e757c838a91989fa6adb4bbc2c9d0d7dee5ecf3fa01080f161d242b323940474e555c636a71787f868d949ba2a9b0b7bec5ccd3dae1e8eff6fd040b121920272e353c434a51585f666d747b828990979ea5acb3bac1c8cfd6dde4ebf2f900070e151c232a31383f464d545b626970777e858c939aa1a8afb6bdc4cbd2d9e0e7eef5fc030a11181f262d343b424950575e656c737a81888f969da4abb2b9c0c7ced5dce3eaf1f8ff060d141b222930373e454c535a61686f767d848b9299a0a7aeb5bcc3cad1d8dfe6edf4fb020910171e252c333a41484f565d646b727980878e959ca3aab1b8bfc6cdd4dbe2e9f0f7fe050c131a21282f363d444b525960676e757c838a91989fa6adb4bbc2c9d0d7dee5ecf3fa01080f161d242b323940474e555c636a71787f868d949ba2a9b0b7bec5ccd3dae1e8eff6fd040b121920272e353c434a51585f666d747b828990979ea5acb3bac1c8cfd6dde4ebf2f900070e151c232a31383f464d545b626970777e858c939aa1a8afb6bdc4cbd2d9e0e7eef5fc030a11181f262d343b424950575e656c737a81888f969da4abb2b9c0c7ced5dce3eaf1f8ff060d141b222930373e454c535a61686f767d848b9299a0a7aeb5bcc3cad1d8dfe6edf4fb020910171e252c333a41484f565d646b727980878e959ca3aab1b8bfc6cdd4dbe2e9f0f7fe050c131a21282f363d444b525960676e757c838a91989fa6adb4bbc2c9d0d7dee5ecf3fa01080f161d242b323940474e555c636a71787f868d949ba2a9b0b7bec5ccd3dae1e8eff6fd040b121920272e353c434a51585f666d747b828990979ea5acb3bac1c8cfd6dde4ebf2f900070e151c232a31383f464d545b626970777e858c939aa1a8afb6bdc4cbd2d9e0e7eef5fc030a11181f262d343b424950575e656c737a81888f969da4abb2b9c0c7ced5dce3eaf1f8ff060d141b222930373e454c535a61686f767d848b9299a0a7aeb5bcc3cad1d8dfe6edf4fb020910171e252c333a41484f565d646b727980878e959ca3aab1b8bfc6cdd4dbe2e9f0f7fe050c131a21282f363d444b525960676e757c838a91989fa6adb4bbc2c9d0d7dee5ecf3fa01080f161d242b323940474e555c636a71787f868d949ba2a9b0b7bec5ccd3dae1e8eff6fd040b121920272e353c434a51585f666d747b828990979ea5acb3bac1c8cfd6dde4ebf2f900070e151c232a31383f464d545b626970777e858c939aa1a8afb6bdc4cbd2d9e0e7eef5fc030a11181f262d343b424950575e656c737a81888f969da4abb2b9c0c7ced5dce3eaf1f8ff060d141b222930373e454c535a61686f767d848b9299a0a7aeb5bcc3cad1d8dfe6edf4fb020910171e252c333a41484f565d646b727980878e959ca3aab1b8bfc6cdd4dbe2e9f0f7fe050c131a21282f363d444b525960676e757c838a91989fa6adb4bbc2c9d0d7dee5ecf3fa01080f161d242b323940474e555c636a71787f868d949ba2a9b0b7bec5ccd3dae1e8eff6fd040b121920272e353c434a51585f666d747b828990979ea5acb3bac1c8cfd6dde4ebf2f900070e151c232a31383f464d545b626970777e858c939aa1a8afb6bdc4cbd2d9e0e7eef5fc030a11181f262d343b424950575e656c737a81888f969da4abb2b9c0c7ced5dce3eaf1f8ff060d141b222930373e454c535a61686f767d848b9299a0a7aeb5bcc3cad1d8dfe6edf4fb020910171e252c333a41484f565d646b727980878e959ca3aab1b8bfc6cdd4dbe2e9f0f7fe050c131a21282f363d444b525960676e757c838a91989fa6adb4bbc2c9d0d7dee5ecf3fa01080f161d242b323940474e555c636a71787f868d949ba2a9b0b7bec5ccd3dae1e8eff6fd040b121920272e353c434a51585f666d747b828990979ea5acb3bac1c8cfd6dde4ebf2f900070e151c232a31383f464d545b626970777e858c939aa1a8afb6bdc4cbd2d9e0e7eef5fc030a11181f262d343b424950575e656c737a81888f969da4abb2b9c0c7ced5dce3eaf1f8ff060d141b222930373e454c535a61686f767d848b9299a0a7aeb5bcc3cad1d8dfe6edf4fb020910171e252c333a41484f565d646b727980878e959ca3aab1b8bfc6cdd4dbe2e9f0f7fe050c131a21282f363d444b525960676e757c838a91989fa6adb4bbc2c9d0d7dee5ecf3fa01080f161d242b323940474e555c636a71787f868d949ba2a9b0b7bec5ccd3dae1e8eff6fd040b121920272e353c434a51585f666d747b828990979ea5acb3bac1c8cfd6dde4ebf2f900070e151c232a31383f464d545b626970777e858c939aa1a8afb6bdc4cbd2d9e0e7eef5fc030a11181f262d343b424950575e656c737a81888f969da4abb2b9c0c7ced5dce3eaf1f8ff060d141b222930373e454c535a61686f767d848b9299a0a7aeb5bcc3cad1d8dfe6edf4fb020910171e252c333a41484f565d646b727980878e959ca3aab1b8bfc6cdd4dbe2e9f0f7fe050c131a21282f363d444b525960676e757c838a91989fa6adb4bbc2c9d0d7dee5ecf3fa01080f161d242b323940474e555c636a71787f868d949ba2a9b0b7bec5ccd3dae1e8eff6fd040b121920272e353c434a51585f666d747b828990979ea5acb3bac1c8cfd6dde4ebf2f900070e151c232a31383f464d545b626970777e858c939aa1a8afb6bdc4cbd2d9e0e7eef5fc030a11181f262d343b424950575e656c737a81888f969da4abb2b9c0c7ced5dce3eaf1f8ff060d141b222930373e454c535a61686f767d848b9299a0a7aeb5bcc3cad1d8dfe6edf4fb020910171e252c333a41484f565d646b727980878e959ca3aab1b8bfc6cdd4dbe2e9f0f7fe050c131a21282f363d444b525960676e757c838a91989fa6adb4bbc2c9d0d7dee5ecf3fa01080f161d242b323940474e555c636a71787f868d949ba2a9b0b7bec5ccd3dae1e8eff6fd040b121920272e353c434a51585f666d747b828990979ea5acb3bac1c8cfd6dde4ebf2f900070e151c232a31383f464d545b626970777e858c939aa1a8afb6bdc4cbd2d9e0e7eef5fc030a11181f262d343b424950575e656c737a81888f969da4abb2b9c0c7ced5dce3eaf1f8ff060d141b222930373e454c535a61686f767d848b9299a0a7aeb5bcc3cad1d8dfe6edf4fb020910171e252c333a41484f565d646b727980878e959ca3aab1b8bfc6cdd4dbe2e9f0f7fe050c131a21282f363d444b525960676e757c838a91989fa6adb4bbc2c9d0d7dee5ecf3fa01080f161d242b323940474e555c636a71787f868d949ba2a9b0b7bec5ccd3dae1e8eff6fd040b121920272e353c434a51585f666d747b828990979ea5acb3bac1c8cfd6dde4ebf2f900070e151c232a31383f464d545b626970777e858c939aa1a8afb6bdc4cbd2d9e0e7eef5fc030a11181f262d343b424950575e656c737a81888f969da4abb2b9c0c7ced5dce3eaf1f8ff060d141b222930373e454c535a61686f767d848b9299a0a7aeb5bcc3cad1d8dfe6edf4fb020910171e252c333a41484f565d646b727980878e959ca3aab1b8bfc6cdd4dbe2e9f0f7fe050c131a21282f363d444b525960676e757c838a91989fa6adb4bbc2c9d0d7dee5ecf3fa01080f161d242b323940474e555c636a71787f868d949ba2a9b0b7bec5ccd3dae1e8eff6fd040b121920272e353c434a51585f666d747b828990979ea5acb3bac1c8cfd6dde4ebf2f900070e151c232a31383f464d545b626970777e858c939aa1a8afb6bdc4cbd2d9e0e7eef5fc030a11181f262d343b424950575e656c737a81888f969da4abb2b9c0c7ced5dce3eaf1f8ff060d141b222930373e454c535a61686f767d848b9299a0a7aeb5bcc3cad1d8dfe6edf4fb020910171e252c333a41484f565d646b727980878e959ca3aab1b8bfc6cdd4dbe2e9f0f7fe050c131a21282f363d444b525960676e757c838a91989fa6adb4bbc2c9d0d7dee5ecf3fa01080f161d242b323940474e555c636a71787f868d949ba2a9b0b7bec5ccd3dae1e8eff6fd040b121920272e353c434a51585f666d747b828990979ea5acb3bac1c8cfd6dde4ebf2f900070e151c232a31383f464d545b626970777e858c939aa1a8afb6bdc4cbd2d9e0e7eef5fc5649444620100000010000000000000001000000000000000000000000000000030a11181f262d343b424950575e656c737a81888f969da4abb2b9c0c7ced5dce3eaf1f8ff060d141b222930373e454c535a61686f767d848b9299a0a7aeb5bcc3cad1d8dfe6edf4fb020910171e252c333a41484f565d646b727980878e959ca3aab1b8bfc6cdd4dbe2e9f0f7fe050c131a21282f363d444b525960676e757c838a91989fa6adb4bbc2c9d0d7dee5ecf3fa01080f161d242b323940474e555c636a71787f868d949ba2a9b0b7bec5ccd3dae1e8eff6fd040b121920272e353c434a51585f666d747b828990979ea5acb3bac1c8cfd6dde4ebf2f900070e151c232a31383f464d545b626970777e858c939aa1a8afb6bdc4cbd2d9e0e7eef5fc030a11181f262d343b424950575e656c737a81888f969da4abb2b9c0c7ced5dce3eaf1f8ff060d141b222930373e454c535a61686f767d848b9299a0a7aeb5bcc3cad1d8dfe6edf4fb020910171e252c333a41484f565d646b727980878e959ca3aab1b8bfc6cdd4dbe2e9f0f7fe050c131a21282f363d444b525960676e757c838a91989fa6adb4bbc2c9d0d7dee5ecf3fa01080f161d242b323940474e555c636a71787f868d949ba2a9b0b7bec5ccd3dae1e8eff6fd040b121920272e353c434a51585f666d747b828990979ea5acb3bac1c8cfd6dde4ebf2f900070e151c232a31383f464d545b626970777e858c939aa1a8afb6bdc4cbd2d9e0e7eef5fc030a11181f262d343b424950575e656c737a81888f969da4abb2b9c0c7ced5dce3eaf1f8ff060d141b222930373e454c535a61686f767d848b9299a0a7aeb5bcc3cad1d8dfe6edf4fb020910171e252c333a41484f565d646b727980878e959ca3aab1b8bfc6cdd4dbe2e9f0f7fe050c131a21282f363d444b525960676e757c838a91989fa6adb4bbc2c9d0d7dee5ecf3fa01080f161d242b323940474e555c636a71787f868d949ba2a9b0b7bec5ccd3dae1e8eff6fd040b121920272e353c434a51585f666d747b828990979ea5acb3bac1c8cfd6dde4ebf2f900070e151c232a31383f464d545b626970777e858c939aa1a8afb6bdc4cbd2d9e0e7eef5fc030a11181f262d343b424950575e656c737a81888f969da4abb2b9c0c7ced5dce3eaf1f8ff060d141b222930373e454c535a61686f767d848b9299a0a7aeb5bcc3cad1d8dfe6edf4fb020910171e252c333a41484f565d646b727980878e959ca3aab1b8bfc6cdd4dbe2e9f0f7fe050c131a21282f363d444b525960676e757c838a91989fa6adb4bbc2c9d0d7dee5ecf3fa01080f161d242b323940474e555c636a71787f868d949ba2a9b0b7bec5ccd3dae1e8eff6fd040b121920272e353c434a51585f666d747b828990979ea5acb3bac1c8cfd6dde4ebf2f900070e151c232a31383f464d545b626970777e858c939aa1a8afb6bdc4cbd2d9e0e7eef5fc030a11181f262d343b424950575e656c737a81888f969da4abb2b9c0c7ced5dce3eaf1f8ff060d141b222930373e454c535a61686f767d848b9299a0a7aeb5bcc3cad1d8dfe6edf4fb020910171e252c333a41484f565d646b727980878e959ca3aab1b8bfc6cdd4dbe2e9f0f7fe050c131a21282f363d444b525960676e757c838a91989fa6adb4bbc2c9d0d7dee5ecf3fa01080f161d242b323940474e555c636a71787f868d949ba2a9b0b7bec5ccd3dae1e8eff6fd040b121920272e353c434a51585f666d747b828990979ea5acb3bac1c8cfd6dde4ebf2f900070e151c232a31383f464d545b626970777e858c939aa1a8afb6bdc4cbd2d9e0e7eef5fc030a11181f262d343b424950575e656c737a81888f969da4abb2b9c0c7ced5dce3eaf1f8ff060d141b222930373e454c535a61686f767d848b9299a0a7aeb5bcc3cad1d8dfe6edf4fb020910171e252c333a41484f565d646b727980878e959ca3aab1b8bfc6cdd4dbe2e9f0f7fe050c131a21282f363d444b525960676e757c838a91989fa6adb4bbc2c9d0d7dee5ecf3fa01080f161d242b323940474e555c636a71787f868d949ba2a9b0b7bec5ccd3dae1e8eff6fd040b121920272e353c434a51585f666d747b828990979ea5acb3bac1c8cfd6dde4ebf2f900070e151c232a31383f464d545b626970777e858c939aa1a8afb6bdc4cbd2d9e0e7eef5fc030a11181f262d343b424950575e656c737a81888f969da4abb2b9c0c7ced5dce3eaf1f8ff060d141b222930373e454c535a61686f767d848b9299a0a7aeb5bcc3cad1d8dfe6edf4fb020910171e252c333a41484f565d646b727980878e959ca3aab1b8bfc6cdd4dbe2e9f0f7fe050c131a21282f363d444b525960676e757c838a91989fa6adb4bbc2c9d0d7dee5ecf3fa01080f161d242b323940474e555c636a71787f868d949ba2a9b0b7bec5ccd3dae1e8eff6fd040b121920272e353c434a51585f666d747b828990979ea5acb3bac1c8cfd6dde4ebf2f900070e151c232a31383f464d545b626970777e858c939aa1a8afb6bdc4cbd2d9e0e7eef5fc030a11181f262d343b424950575e656c737a81888f969da4abb2b9c0c7ced5dce3eaf1f8ff060d141b222930373e454c535a61686f767d848b9299a0a7aeb5bcc3cad1d8dfe6edf4fb020910171e252c333a41484f565d646b727980878e959ca3aab1b8bfc6cdd4dbe2e9f0f7fe050c131a21282f363d444b525960676e757c838a91989fa6adb4bbc2c9d0d7dee5ecf3fa01080f161d242b323940474e555c636a71787f868d949ba2a9b0b7bec5ccd3dae1e8eff6fd040b121920272e353c434a51585f666d747b828990979ea5acb3bac1c8cfd6dde4ebf2f900070e151c232a31383f464d545b626970777e858c939aa1a8afb6bdc4cbd2d9e0e7eef5fc030a11181f262d343b424950575e656c737a81888f969da4abb2b9c0c7ced5dce3eaf1f8ff060d141b222930373e454c535a61686f767d848b9299a0a7aeb5bcc3cad1d8dfe6edf4fb020910171e252c333a41484f565d646b727980878e959ca3aab1b8bfc6cdd4dbe2e9f0f7fe050c131a21282f363d444b525960676e757c838a91989fa6adb4bbc2c9d0d7dee5ecf3fa01080f161d242b323940474e555c636a71787f868d949ba2a9b0b7bec5ccd3dae1e8eff6fd040b121920272e353c434a51585f666d747b828990979ea5acb3bac1c8cfd6dde4ebf2f900070e151c232a31383f464d545b626970777e858c939aa1a8afb6bdc4cbd2d9e0e7eef5fc030a11181f262d343b424950575e656c737a81888f969da4abb2b9c0c7ced5dce3eaf1f8ff060d141b222930373e454c535a61686f767d848b9299a0a7aeb5bcc3cad1d8dfe6edf4fb020910171e252c333a41484f565d646b727980878e959ca3aab1b8bfc6cdd4dbe2e9f0f7fe050c131a21282f363d444b525960676e757c838a91989fa6adb4bbc2c9d0d7dee5ecf3fa01080f161d242b323940474e555c636a71787f868d949ba2a9b0b7bec5ccd3dae1e8eff6fd040b121920272e353c434a51585f666d747b828990979ea5acb3bac1c8cfd6dde4ebf2f900070e151c232a31383f464d545b626970777e858c939aa1a8afb6bdc4cbd2d9e0e7eef5fc030a11181f262d343b424950575e656c737a81888f969da4abb2b9c0c7ced5dce3eaf1f8ff060d141b222930373e454c535a61686f767d848b9299a0a7aeb5bcc3cad1d8dfe6edf4fb020910171e252c333a41484f565d646b727980878e959ca3aab1b8bfc6cdd4dbe2e9f0f7fe050c131a21282f363d444b525960676e757c838a91989fa6adb4bbc2c9d0d7dee5ecf3fa01080f161d242b323940474e555c636a71787f868d949ba2a9b0b7bec5ccd3dae1e8eff6fd040b121920272e353c434a51585f666d747b828990979ea5acb3bac1c8cfd6dde4ebf2f900070e151c232a31383f464d545b626970777e858c939aa1a8afb6bdc4cbd2d9e0e7eef5fc030a11181f262d343b424950575e656c737a81888f969da4abb2b9c0c7ced5dce3eaf1f8ff060d141b222930373e454c535a61686f767d848b9299a0a7aeb5bcc3cad1d8dfe6edf4fb020910171e252c333a41484f565d646b727980878e959ca3aab1b8bfc6cdd4dbe2e9f0f7fe050c131a21282f363d444b525960676e757c838a91989fa6adb4bbc2c9d0d7dee5ecf3fa01080f161d242b323940474e555c636a71787f868d949ba2a9b0b7bec5ccd3dae1e8eff6fd040b121920272e353c434a51585f666d747b828990979ea5acb3bac1c8cfd6dde4ebf2f900070e151c232a31383f464d545b626970777e858c939aa1a8afb6bdc4cbd2d9e0e7eef5fc030a11181f262d343b424950575e656c737a81888f969da4abb2b9c0c7ced5dce3eaf1f8ff060d141b222930373e454c535a61686f767d848b9299a0a7aeb5bcc3cad1d8dfe6edf4fb020910171e252c333a41484f565d646b727980878e959ca3aab1b8bfc6cdd4dbe2e9f0f7fe050c131a21282f363d444b525960676e757c838a91989fa6adb4bbc2c9d0d7dee5ecf3fa01080f161d242b323940474e555c636a71787f868d949ba2a9b0b7bec5ccd3dae1e8eff6fd040b121920272e353c434a51585f666d747b828990979ea5acb3bac1c8cfd6dde4ebf2f900070e151c232a31383f464d545b626970777e858c939aa1a8afb6bdc4cbd2d9e0e7eef5fc030a11181f262d343b424950575e656c737a81888f969da4abb2b9c0c7ced5dce3eaf1f8ff060d141b222930373e454c535a61686f767d848b9299a0a7aeb5bcc3cad1d8dfe6edf4fb020910171e252c333a41484f565d646b727980878e959ca3aab1b8bfc6cdd4dbe2e9f0f7fe050c131a21282f363d444b525960676e757c838a91989fa6adb4bbc2c9d0d7dee5ecf3fa01080f161d242b323940474e555c636a71787f868d949ba2a9b0b7bec5ccd3dae1e8eff6fd040b121920272e353c434a51585f666d747b828990979ea5acb3bac1c8cfd6dde4ebf2f900070e151c232a31383f464d545b626970777e858c939aa1a8afb6bdc4cbd2d9e0e7eef5fc030a11181f262d343b424950575e656c737a81888f969da4abb2b9c0c7ced5dce3eaf1f8ff060d141b222930373e454c535a61686f767d848b9299a0a7aeb5bcc3cad1d8dfe6edf4fb020910171e252c333a41484f565d646b727980878e959ca3aab1b8bfc6cdd4dbe2e9f0f7fe050c131a21282f363d444b525960676e757c838a91989fa6adb4bbc2c9d0d7dee5ecf3fa01080f161d242b323940474e555c636a71787f868d949ba2a9b0b7bec5ccd3dae1e8eff6fd040b121920272e353c434a51585f666d747b828990979ea5acb3bac1c8cfd6dde4ebf2f900070e151c232a31383f464d545b626970777e858c939aa1a8afb6bdc4cbd2d9e0e7eef5fc030a11181f262d343b424950575e656c737a81888f969da4abb2b9c0c7ced5dce3eaf1f8ff060d141b222930373e454c535a61686f767d848b9299a0a7aeb5bcc3cad1d8dfe6edf4fb020910171e252c333a41484f565d646b727980878e959ca3aab1b8bfc6cdd4dbe2e9f0f7fe050c131a21282f363d444b525960676e757c838a91989fa6adb4bbc2c9d0d7dee5ecf3fa01080f161d242b323940474e555c636a71787f868d949ba2a9b0b7bec5ccd3dae1e8eff6fd040b121920272e353c434a51585f666d747b828990979ea5acb3bac1c8cfd6dde4ebf2f900070e151c232a31383f464d545b626970777e858c939aa1a8afb6bdc4cbd2d9e0e7eef5fc5649444620100000020000000000000002000000000000000000000000000000030a11181f262d343b424950575e656c737a81888f969da4abb2b9c0c7ced5dce3eaf1f8ff060d141b222930373e454c535a61686f767d848b9299a0a7aeb5bcc3cad1d8dfe6edf4fb020910171e252c333a41484f565d646b727980878e959ca3aab1b8bfc6cdd4dbe2e9f0f7fe050c131a21282f363d444b525960676e757c838a91989fa6adb4bbc2c9d0d7dee5ecf3fa01080f161d242b323940474e555c636a71787f868d949ba2a9b0b7bec5ccd3dae1e8eff6fd040b121920272e353c434a51585f666d747b828990979ea5acb3bac1c8cfd6dde4ebf2f900070e151c232a31383f464d545b626970777e858c939aa1a8afb6bdc4cbd2d9e0e7eef5fc030a11181f262d343b424950575e656c737a81888f969da4abb2b9c0c7ced5dce3eaf1f8ff060d141b222930373e454c535a61686f767d848b9299a0a7aeb5bcc3cad1d8dfe6edf4fb020910171e252c333a41484f565d646b727980878e959ca3aab1b8bfc6cdd4dbe2e9f0f7fe050c131a21282f363d444b525960676e757c838a91989fa6adb4bbc2c9d0d7dee5ecf3fa01080f161d242b323940474e555c636a71787f868d949ba2a9b0b7bec5ccd3dae1e8eff6fd040b121920272e353c434a51585f666d747b828990979ea5acb3bac1c8cfd6dde4ebf2f900070e151c232a31383f464d545b626970777e858c939aa1a8afb6bdc4cbd2d9e0e7eef5fc030a11181f262d343b424950575e656c737a81888f969da4abb2b9c0c7ced5dce3eaf1f8ff060d141b222930373e454c535a61686f767d848b9299a0a7aeb5bcc3cad1d8dfe6edf4fb020910171e252c333a41484f565d646b727980878e959ca3aab1b8bfc6cdd4dbe2e9f0f7fe050c131a21282f363d444b525960676e757c838a91989fa6adb4bbc2c9d0d7dee5ecf3fa01080f161d242b323940474e555c636a71787f868d949ba2a9b0b7bec5ccd3dae1e8eff6fd040b121920272e353c434a51585f666d747b828990979ea5acb3bac1c8cfd6dde4ebf2f900070e151c232a31383f464d545b626970777e858c939aa1a8afb6bdc4cbd2d9e0e7eef5fc030a11181f262d343b424950575e656c737a81888f969da4abb2b9c0c7ced5dce3eaf1f8ff060d141b222930373e454c535a61686f767d848b9299a0a7aeb5bcc3cad1d8dfe6edf4fb020910171e252c333a41484f565d646b727980878e959ca3aab1b8bfc6cdd4dbe2e9f0f7fe050c131a21282f363d444b525960676e757c838a91989fa6adb4bbc2c9d0d7dee5ecf3fa01080f161d242b323940474e555c636a71787f868d949ba2a9b0b7bec5ccd3dae1e8eff6fd040b121920272e353c434a51585f666d747b828990979ea5acb3bac1c8cfd6dde4ebf2f900070e151c232a31383f464d545b626970777e858c939aa1a8afb6bdc4cbd2d9e0e7eef5fc030a11181f262d343b424950575e656c737a81888f969da4abb2b9c0c7ced5dce3eaf1f8ff060d141b222930373e454c535a61686f767d848b9299a0a7aeb5bcc3cad1d8dfe6edf4fb020910171e252c333a41484f565d646b727980878e959ca3aab1b8bfc6cdd4dbe2e9f0f7fe050c131a21282f363d444b525960676e757c838a91989fa6adb4bbc2c9d0d7dee5ecf3fa01080f161d242b323940474e555c636a71787f868d949ba2a9b0b7bec5ccd3dae1e8eff6fd040b121920272e353c434a51585f666d747b828990979ea5acb3bac1c8cfd6dde4ebf2f900070e151c232a31383f464d545b626970777e858c939aa1a8afb6bdc4cbd2d9e0e7eef5fc030a11181f262d343b424950575e656c737a81888f969da4abb2b9c0c7ced5dce3eaf1f8ff060d141b222930373e454c535a61686f767d848b9299a0a7aeb5bcc3cad1d8dfe6edf4fb020910171e252c333a41484f565d646b727980878e959ca3aab1b8bfc6cdd4dbe2e9f0f7fe050c131a21282f363d444b525960676e757c838a91989fa6adb4bbc2c9d0d7dee5ecf3fa01080f161d242b323940474e555c636a71787f868d949ba2a9b0b7bec5ccd3dae1e8eff6fd040b121920272e353c434a51585f666d747b828990979ea5acb3bac1c8cfd6dde4ebf2f900070e151c232a31383f464d545b626970777e858c939aa1a8afb6bdc4cbd2d9e0e7eef5fc030a11181f262d343b424950575e656c737a81888f969da4abb2b9c0c7ced5dce3eaf1f8ff060d141b222930373e454c535a61686f767d848b9299a0a7aeb5bcc3cad1d8dfe6edf4fb020910171e252c333a41484f565d646b727980878e959ca3aab1b8bfc6cdd4dbe2e9f0f7fe050c131a21282f363d444b525960676e757c838a91989fa6adb4bbc2c9d0d7dee5ecf3fa01080f161d242b323940474e555c636a71787f868d949ba2a9b0b7bec5ccd3dae1e8eff6fd040b121920272e353c434a51585f666d747b828990979ea5acb3bac1c8cfd6dde4ebf2f900070e151c232a31383f464d545b626970777e858c939aa1a8afb6bdc4cbd2d9e0e7eef5fc030a11181f262d343b424950575e656c737a81888f969da4abb2b9c0c7ced5dce3eaf1f8ff060d141b222930373e454c535a61686f767d848b9299a0a7aeb5bcc3cad1d8dfe6edf4fb020910171e252c333a41484f565d646b727980878e959ca3aab1b8bfc6cdd4dbe2e9f0f7fe050c131a21282f363d444b525960676e757c838a91989fa6adb4bbc2c9d0d7dee5ecf3fa01080f161d242b323940474e555c636a71787f868d949ba2a9b0b7bec5ccd3dae1e8eff6fd040b121920272e353c434a51585f666d747b828990979ea5acb3bac1c8cfd6dde4ebf2f900070e151c232a31383f464d545b626970777e858c939aa1a8afb6bdc4cbd2d9e0e7eef5fc030a11181f262d343b424950575e656c737a81888f969da4abb2b9c0c7ced5dce3eaf1f8ff060d141b222930373e454c535a61686f767d848b9299a0a7aeb5bcc3cad1d8dfe6edf4fb020910171e252c333a41484f565d646b727980878e959ca3aab1b8bfc6cdd4dbe2e9f0f7fe050c131a21282f363d444b525960676e757c838a91989fa6adb4bbc2c9d0d7dee5ecf3fa01080f161d242b323940474e555c636a71787f868d949ba2a9b0b7bec5ccd3dae1e8eff6fd040b121920272e353c434a51585f666d747b828990979ea5acb3bac1c8cfd6dde4ebf2f900070e151c232a31383f464d545b626970777e858c939aa1a8afb6bdc4cbd2d9e0e7eef5fc030a11181f262d343b424950575e656c737a81888f969da4abb2b9c0c7ced5dce3eaf1f8ff060d141b222930373e454c535a61686f767d848b9299a0a7aeb5bcc3cad1d8dfe6edf4fb020910171e252c333a41484f565d646b727980878e959ca3aab1b8bfc6cdd4dbe2e9f0f7fe050c131a21282f363d444b525960676e757c838a91989fa6adb4bbc2c9d0d7dee5ecf3fa01080f161d242b323940474e555c636a71787f868d949ba2a9b0b7bec5ccd3dae1e8eff6fd040b121920272e353c434a51585f666d747b828990979ea5acb3bac1c8cfd6dde4ebf2f900070e151c232a31383f464d545b626970777e858c939aa1a8afb6bdc4cbd2d9e0e7eef5fc030a11181f262d343b424950575e656c737a81888f969da4abb2b9c0c7ced5dce3eaf1f8ff060d141b222930373e454c535a61686f767d848b9299a0a7aeb5bcc3cad1d8dfe6edf4fb020910171e252c333a41484f565d646b727980878e959ca3aab1b8bfc6cdd4dbe2e9f0f7fe050c131a21282f363d444b525960676e757c838a91989fa6adb4bbc2c9d0d7dee5ecf3fa01080f161d242b323940474e555c636a71787f868d949ba2a9b0b7bec5ccd3dae1e8eff6fd040b121920272e353c434a51585f666d747b828990979ea5acb3bac1c8cfd6dde4ebf2f900070e151c232a31383f464d545b626970777e858c939aa1a8afb6bdc4cbd2d9e0e7eef5fc030a11181f262d343b424950575e656c737a81888f969da4abb2b9c0c7ced5dce3eaf1f8ff060d141b222930373e454c535a61686f767d848b9299a0a7aeb5bcc3cad1d8dfe6edf4fb020910171e252c333a41484f565d646b727980878e959ca3aab1b8bfc6cdd4dbe2e9f0f7fe050c131a21282f363d444b525960676e757c838a91989fa6adb4bbc2c9d0d7dee5ecf3fa01080f161d242b323940474e555c636a71787f868d949ba2a9b0b7bec5ccd3dae1e8eff6fd040b121920272e353c434a51585f666d747b828990979ea5acb3bac1c8cfd6dde4ebf2f900070e151c232a31383f464d545b626970777e858c939aa1a8afb6bdc4cbd2d9e0e7eef5fc030a11181f262d343b424950575e656c737a81888f969da4abb2b9c0c7ced5dce3eaf1f8ff060d141b222930373e454c535a61686f767d848b9299a0a7aeb5bcc3cad1d8dfe6edf4fb020910171e252c333a41484f565d646b727980878e959ca3aab1b8bfc6cdd4dbe2e9f0f7fe050c131a21282f363d444b525960676e757c838a91989fa6adb4bbc2c9d0d7dee5ecf3fa01080f161d242b323940474e555c636a71787f868d949ba2a9b0b7bec5ccd3dae1e8eff6fd040b121920272e353c434a51585f666d747b828990979ea5acb3bac1c8cfd6dde4ebf2f900070e151c232a31383f464d545b626970777e858c939aa1a8afb6bdc4cbd2d9e0e7eef5fc030a11181f262d343b424950575e656c737a81888f969da4abb2b9c0c7ced5dce3eaf1f8ff060d141b222930373e454c535a61686f767d848b9299a0a7aeb5bcc3cad1d8dfe6edf4fb020910171e252c333a41484f565d646b727980878e959ca3aab1b8bfc6cdd4dbe2e9f0f7fe050c131a21282f363d444b525960676e757c838a91989fa6adb4bbc2c9d0d7dee5ecf3fa01080f161d242b323940474e555c636a71787f868d949ba2a9b0b7bec5ccd3dae1e8eff6fd040b121920272e353c434a51585f666d747b828990979ea5acb3bac1c8cfd6dde4ebf2f900070e151c232a31383f464d545b626970777e858c939aa1a8afb6bdc4cbd2d9e0e7eef5fc030a11181f262d343b424950575e656c737a81888f969da4abb2b9c0c7ced5dce3eaf1f8ff060d141b222930373e454c535a61686f767d848b9299a0a7aeb5bcc3cad1d8dfe6edf4fb020910171e252c333a41484f565d646b727980878e959ca3aab1b8bfc6cdd4dbe2e9f0f7fe050c131a21282f363d444b525960676e757c838a91989fa6adb4bbc2c9d0d7dee5ecf3fa01080f161d242b323940474e555c636a71787f868d949ba2a9b0b7bec5ccd3dae1e8eff6fd040b121920272e353c434a51585f666d747b828990979ea5acb3bac1c8cfd6dde4ebf2f900070e151c232a31383f464d545b626970777e858c939aa1a8afb6bdc4cbd2d9e0e7eef5fc030a11181f262d343b424950575e656c737a81888f969da4abb2b9c0c7ced5dce3eaf1f8ff060d141b222930373e454c535a61686f767d848b9299a0a7aeb5bcc3cad1d8dfe6edf4fb020910171e252c333a41484f565d646b727980878e959ca3aab1b8bfc6cdd4dbe2e9f0f7fe050c131a21282f363d444b525960676e757c838a91989fa6adb4bbc2c9d0d7dee5ecf3fa01080f161d242b323940474e555c636a71787f868d949ba2a9b0b7bec5ccd3dae1e8eff6fd040b121920272e353c434a51585f666d747b828990979ea5acb3bac1c8cfd6dde4ebf2f900070e151c232a31383f464d545b626970777e858c939aa1a8afb6bdc4cbd2d9e0e7eef5fc";

const BASIC_VIDEO_REF: &str = r#"[PACKET]
codec_type=video
stream_index=0
pts=0
pts_time=0.000000
dts=0
dts_time=0.000000
duration=1
duration_time=0.033367
size=4096
pos=264
flags=K__
data_hash=MD5:d105289f5617c241f52a191c6b2fc809
[/PACKET]
[PACKET]
codec_type=video
stream_index=0
pts=1
pts_time=0.033367
dts=1
dts_time=0.033367
duration=1
duration_time=0.033367
size=4096
pos=4392
flags=K__
data_hash=MD5:d105289f5617c241f52a191c6b2fc809
[/PACKET]
[PACKET]
codec_type=video
stream_index=0
pts=2
pts_time=0.066733
dts=2
dts_time=0.066733
duration=1
duration_time=0.033367
size=4096
pos=8520
flags=K__
data_hash=MD5:d105289f5617c241f52a191c6b2fc809
[/PACKET]
[STREAM]
index=0
codec_name=rawvideo
codec_long_name=raw video
profile=unknown
level=-99
codec_type=video
codec_tag_string=BIT[16]
codec_tag=0x10544942
width=64
height=32
coded_width=64
coded_height=32
has_b_frames=0
sample_aspect_ratio=N/A
display_aspect_ratio=N/A
pix_fmt=bayer_rggb16le
color_range=unknown
color_space=unknown
color_transfer=unknown
color_primaries=unknown
chroma_location=unspecified
field_order=unknown
id=N/A
r_frame_rate=30000/1001
avg_frame_rate=0/0
time_base=1001/30000
start_pts=0
start_time=0.000000
duration_ts=3
duration=0.100100
bit_rate=N/A
max_bit_rate=N/A
bits_per_raw_sample=N/A
nb_frames=3
nb_read_frames=N/A
nb_read_packets=3
DISPOSITION:default=0
DISPOSITION:dub=0
DISPOSITION:original=0
DISPOSITION:comment=0
DISPOSITION:lyrics=0
DISPOSITION:karaoke=0
DISPOSITION:forced=0
DISPOSITION:hearing_impaired=0
DISPOSITION:visual_impaired=0
DISPOSITION:clean_effects=0
DISPOSITION:attached_pic=0
DISPOSITION:timed_thumbnails=0
DISPOSITION:non_diegetic=0
DISPOSITION:captions=0
DISPOSITION:descriptions=0
DISPOSITION:metadata=0
DISPOSITION:dependent=0
DISPOSITION:still_image=0
DISPOSITION:multilayer=0
[/STREAM]
[FORMAT]
filename=C:\Users\gupta\AppData\Local\Temp\opencode\w337_mlv\fixtures\basic_video.mlv
nb_streams=1
nb_programs=0
nb_stream_groups=0
format_name=mlv
format_long_name=Magic Lantern Video (MLV)
start_time=0.000000
duration=0.100100
size=12616
bit_rate=1008271
probe_score=100
TAG:guid=0x1122334455667788
[/FORMAT]
[stderr]
[mlv @ 00000158645eb400] Opening 'C:\Users\gupta\AppData\Local\Temp\opencode\w337_mlv\fixtures\basic_video.m00' for reading
Input #0, mlv, from 'C:\Users\gupta\AppData\Local\Temp\opencode\w337_mlv\fixtures\basic_video.mlv':
  Metadata:
    guid            : 0x1122334455667788
  Duration: 00:00:00.10, start: 0.000000, bitrate: 1008 kb/s
  Stream #0:0: Video: rawvideo (BIT[16] / 0x10544942), bayer_rggb16le, 64x32, 29.97 tbr, 29.97 tbn
[rc=0]
"#;

const VIDEO_AUDIO_HEX: &str = "4d4c56493400000076322e300000000088776655443322110000010000000000010001000200000002000000190000000100000052415749b40000000000000000000000100010000100000000000000000000000000000000000000000000001000000000000000ffff000000000000000000000000000000000000000000000000000000000000000000000000000000000000000101020000000001000000000000000000000001000000000000000000000000000000000000000100000000000000000000000000000000000000000000000000000001000000000000000000000000000000574156492000000000000000000000000100020080bb000000ee020004001000564944462002000000000000000000000000000000000000000000000000000001060b10151a1f24292e33383d42474c51565b60656a6f74797e83888d92979ca1a6abb0b5babfc4c9ced3d8dde2e7ecf1f6fb00050a0f14191e23282d32373c41464b50555a5f64696e73787d82878c91969ba0a5aaafb4b9bec3c8cdd2d7dce1e6ebf0f5faff04090e13181d22272c31363b40454a4f54595e63686d72777c81868b90959a9fa4a9aeb3b8bdc2c7ccd1d6dbe0e5eaeff4f9fe03080d12171c21262b30353a3f44494e53585d62676c71767b80858a8f94999ea3a8adb2b7bcc1c6cbd0d5dadfe4e9eef3f8fd02070c11161b20252a2f34393e43484d52575c61666b70757a7f84898e93989da2a7acb1b6bbc0c5cacfd4d9dee3e8edf2f7fc01060b10151a1f24292e33383d42474c51565b60656a6f74797e83888d92979ca1a6abb0b5babfc4c9ced3d8dde2e7ecf1f6fb00050a0f14191e23282d32373c41464b50555a5f64696e73787d82878c91969ba0a5aaafb4b9bec3c8cdd2d7dce1e6ebf0f5faff04090e13181d22272c31363b40454a4f54595e63686d72777c81868b90959a9fa4a9aeb3b8bdc2c7ccd1d6dbe0e5eaeff4f9fe03080d12171c21262b30353a3f44494e53585d62676c71767b80858a8f94999ea3a8adb2b7bcc1c6cbd0d5dadfe4e9eef3f8fd02070c11161b20252a2f34393e43484d52575c61666b70757a7f84898e93989da2a7acb1b6bbc0c5cacfd4d9dee3e8edf2f7fc415544461c00000000000000000000000000000000000000070a0d10564944462002000001000000000000000100000000000000000000000000000001060b10151a1f24292e33383d42474c51565b60656a6f74797e83888d92979ca1a6abb0b5babfc4c9ced3d8dde2e7ecf1f6fb00050a0f14191e23282d32373c41464b50555a5f64696e73787d82878c91969ba0a5aaafb4b9bec3c8cdd2d7dce1e6ebf0f5faff04090e13181d22272c31363b40454a4f54595e63686d72777c81868b90959a9fa4a9aeb3b8bdc2c7ccd1d6dbe0e5eaeff4f9fe03080d12171c21262b30353a3f44494e53585d62676c71767b80858a8f94999ea3a8adb2b7bcc1c6cbd0d5dadfe4e9eef3f8fd02070c11161b20252a2f34393e43484d52575c61666b70757a7f84898e93989da2a7acb1b6bbc0c5cacfd4d9dee3e8edf2f7fc01060b10151a1f24292e33383d42474c51565b60656a6f74797e83888d92979ca1a6abb0b5babfc4c9ced3d8dde2e7ecf1f6fb00050a0f14191e23282d32373c41464b50555a5f64696e73787d82878c91969ba0a5aaafb4b9bec3c8cdd2d7dce1e6ebf0f5faff04090e13181d22272c31363b40454a4f54595e63686d72777c81868b90959a9fa4a9aeb3b8bdc2c7ccd1d6dbe0e5eaeff4f9fe03080d12171c21262b30353a3f44494e53585d62676c71767b80858a8f94999ea3a8adb2b7bcc1c6cbd0d5dadfe4e9eef3f8fd02070c11161b20252a2f34393e43484d52575c61666b70757a7f84898e93989da2a7acb1b6bbc0c5cacfd4d9dee3e8edf2f7fc415544461c00000001000000000000000100000000000000070a0d104e554c4c100000000000000000000000";

const VIDEO_AUDIO_REF: &str = r#"[PACKET]
codec_type=video
stream_index=0
pts=0
pts_time=0.000000
dts=0
dts_time=0.000000
duration=1
duration_time=0.040000
size=512
pos=296
flags=K__
data_hash=MD5:830e1f59b9875e50faf69d1b175ecaef
[/PACKET]
[PACKET]
codec_type=audio
stream_index=1
pts=0
pts_time=0.000000
dts=0
dts_time=0.000000
duration=5
duration_time=0.000056
size=12
pos=832
flags=K__
data_hash=MD5:6335720e248313ff074a919abeae46bc
[/PACKET]
[PACKET]
codec_type=video
stream_index=0
pts=1
pts_time=0.040000
dts=1
dts_time=0.040000
duration=1
duration_time=0.040000
size=512
pos=868
flags=K__
data_hash=MD5:830e1f59b9875e50faf69d1b175ecaef
[/PACKET]
[PACKET]
codec_type=audio
stream_index=1
pts=1
pts_time=0.000011
dts=1
dts_time=0.000011
duration=5
duration_time=0.000056
size=12
pos=1404
flags=K__
data_hash=MD5:bb2495f4ee67ae5b3f03c85595f737ca
[/PACKET]
[STREAM]
index=0
codec_name=rawvideo
codec_long_name=raw video
profile=unknown
level=-99
codec_type=video
codec_tag_string=BIT[16]
codec_tag=0x10544942
width=16
height=16
coded_width=16
coded_height=16
has_b_frames=0
sample_aspect_ratio=N/A
display_aspect_ratio=N/A
pix_fmt=bayer_rggb16le
color_range=unknown
color_space=unknown
color_transfer=unknown
color_primaries=unknown
chroma_location=unspecified
field_order=unknown
id=N/A
r_frame_rate=25/1
avg_frame_rate=0/0
time_base=1/25
start_pts=0
start_time=0.000000
duration_ts=2
duration=0.080000
bit_rate=N/A
max_bit_rate=N/A
bits_per_raw_sample=N/A
nb_frames=2
nb_read_frames=N/A
nb_read_packets=2
DISPOSITION:default=0
DISPOSITION:dub=0
DISPOSITION:original=0
DISPOSITION:comment=0
DISPOSITION:lyrics=0
DISPOSITION:karaoke=0
DISPOSITION:forced=0
DISPOSITION:hearing_impaired=0
DISPOSITION:visual_impaired=0
DISPOSITION:clean_effects=0
DISPOSITION:attached_pic=0
DISPOSITION:timed_thumbnails=0
DISPOSITION:non_diegetic=0
DISPOSITION:captions=0
DISPOSITION:descriptions=0
DISPOSITION:metadata=0
DISPOSITION:dependent=0
DISPOSITION:still_image=0
DISPOSITION:multilayer=0
[/STREAM]
[STREAM]
index=1
codec_name=pcm_s16le
codec_long_name=PCM signed 16-bit little-endian
profile=unknown
level=-99
codec_type=audio
codec_tag_string=[1][0][0][0]
codec_tag=0x0001
sample_fmt=s16
sample_rate=48000
channels=2
channel_layout=unknown
bits_per_sample=16
initial_padding=0
seek_preroll=0
id=N/A
r_frame_rate=0/0
avg_frame_rate=0/0
time_base=1/90000
start_pts=0
start_time=0.000000
duration_ts=2
duration=0.000022
bit_rate=1536000
max_bit_rate=N/A
bits_per_raw_sample=N/A
nb_frames=2
nb_read_frames=N/A
nb_read_packets=2
DISPOSITION:default=0
DISPOSITION:dub=0
DISPOSITION:original=0
DISPOSITION:comment=0
DISPOSITION:lyrics=0
DISPOSITION:karaoke=0
DISPOSITION:forced=0
DISPOSITION:hearing_impaired=0
DISPOSITION:visual_impaired=0
DISPOSITION:clean_effects=0
DISPOSITION:attached_pic=0
DISPOSITION:timed_thumbnails=0
DISPOSITION:non_diegetic=0
DISPOSITION:captions=0
DISPOSITION:descriptions=0
DISPOSITION:metadata=0
DISPOSITION:dependent=0
DISPOSITION:still_image=0
DISPOSITION:multilayer=0
[/STREAM]
[FORMAT]
filename=C:\Users\gupta\AppData\Local\Temp\opencode\w337_mlv\fixtures\video_audio.mlv
nb_streams=2
nb_programs=0
nb_stream_groups=0
format_name=mlv
format_long_name=Magic Lantern Video (MLV)
start_time=0.000000
duration=0.080000
size=1424
bit_rate=142400
probe_score=100
TAG:guid=0x1122334455667788
[/FORMAT]
[stderr]
Ignoring attempt to set invalid timebase 1/0 for st:1
[mlv @ 000001a3990fabc0] Opening 'C:\Users\gupta\AppData\Local\Temp\opencode\w337_mlv\fixtures\video_audio.m00' for reading
Input #0, mlv, from 'C:\Users\gupta\AppData\Local\Temp\opencode\w337_mlv\fixtures\video_audio.mlv':
  Metadata:
    guid            : 0x1122334455667788
  Duration: 00:00:00.08, start: 0.000000, bitrate: 142 kb/s
  Stream #0:0: Video: rawvideo (BIT[16] / 0x10544942), bayer_rggb16le, 16x16, 25 tbr, 25 tbn
  Stream #0:1: Audio: pcm_s16le ([1][0][0][0] / 0x0001), 48000 Hz, 2 channels, s16, 1536 kb/s
[rc=0]
"#;

const METADATA_HEX: &str = "4d4c56493400000076322e3000000000887766554433221100000100000000000100000001000000000000001e0000000100000052415749b40000000000000000000000080008000100000000000000000000000000000000000000000000001000000000000000ffff000000000000000000000000000000000000000000000000000000000000000000000000000000000000000101020000000001000000000000000000000001000000000000000000000000000000000000000100000000000000000000000000000000000000000000000000000001000000000000000000000000000000494e464f1b000000000000000000000068656c6c6f20776f726c6449444e545400000000000000000000005465737443616d000000000000000000000000000000000000000000000000003412000053455231323300000000000000000000000000000000000000000000000000004c454e536000000000000000000000003200ffff1c0001000300000000010000546573744c656e730000000000000000000000000000000000000000000000004c534552393900000000000000000000000000000000000000000000000000005742414c2c000000000000000000000001000000020000000300000004000000050000000600000007000000525443492400000000000000000000001e000f000c000f000500720000000000000000004558504f2800000000000000000000000100000064000000640000000004000010270000000000005354594c34000000000000000000000001000000000000000000000000000000000000005374616e646172640000000000000000564552531700000000000000000000000300000061626356494446a000000000000000000000000000000000000000000000000000000005101b26313c47525d68737e89949faab5c0cbd6e1ecf7020d18232e39444f5a65707b86919ca7b2bdc8d3dee9f4ff0a15202b36414c57626d78838e99a4afbac5d0dbe6f1fc07121d28333e49545f6a75808b96a1acb7c2cdd8e3eef9040f1a25303b46515c67727d88939ea9b4bfcad5e0ebf6010c17222d38434e59646f7a";

const METADATA_REF: &str = r#"[PACKET]
codec_type=video
stream_index=0
pts=0
pts_time=0.000000
dts=0
dts_time=0.000000
duration=1
duration_time=0.033333
size=128
pos=666
flags=K__
data_hash=MD5:c8691034ea5338846e917a9700db3309
[/PACKET]
[STREAM]
index=0
codec_name=rawvideo
codec_long_name=raw video
profile=unknown
level=-99
codec_type=video
codec_tag_string=BIT[16]
codec_tag=0x10544942
width=8
height=8
coded_width=8
coded_height=8
has_b_frames=0
sample_aspect_ratio=N/A
display_aspect_ratio=N/A
pix_fmt=bayer_rggb16le
color_range=unknown
color_space=unknown
color_transfer=unknown
color_primaries=unknown
chroma_location=unspecified
field_order=unknown
id=N/A
r_frame_rate=30/1
avg_frame_rate=0/0
time_base=1/30
start_pts=0
start_time=0.000000
duration_ts=1
duration=0.033333
bit_rate=N/A
max_bit_rate=N/A
bits_per_raw_sample=N/A
nb_frames=1
nb_read_frames=N/A
nb_read_packets=1
DISPOSITION:default=0
DISPOSITION:dub=0
DISPOSITION:original=0
DISPOSITION:comment=0
DISPOSITION:lyrics=0
DISPOSITION:karaoke=0
DISPOSITION:forced=0
DISPOSITION:hearing_impaired=0
DISPOSITION:visual_impaired=0
DISPOSITION:clean_effects=0
DISPOSITION:attached_pic=0
DISPOSITION:timed_thumbnails=0
DISPOSITION:non_diegetic=0
DISPOSITION:captions=0
DISPOSITION:descriptions=0
DISPOSITION:metadata=0
DISPOSITION:dependent=0
DISPOSITION:still_image=0
DISPOSITION:multilayer=0
[/STREAM]
[FORMAT]
filename=C:\Users\gupta\AppData\Local\Temp\opencode\w337_mlv\fixtures\metadata.mlv
nb_streams=1
nb_programs=0
nb_stream_groups=0
format_name=mlv
format_long_name=Magic Lantern Video (MLV)
start_time=0.000000
duration=0.033333
size=794
bit_rate=190561
probe_score=100
TAG:guid=0x1122334455667788
TAG:info=hello world
TAG:cameraName=TestCam
TAG:cameraModel=4660
TAG:cameraSerial=SER123
TAG:focalLength=50
TAG:focalDist=65535
TAG:aperture=28
TAG:stabilizerMode=1
TAG:autofocusMode=0
TAG:flags=3
TAG:lensID=256
TAG:lensName=TestLens
TAG:lensSerial=LSER99
TAG:wb_mode=1
TAG:kelvin=2
TAG:wbgain_r=3
TAG:wbgain_g=4
TAG:wbgain_b=5
TAG:wbs_gm=6
TAG:wbs_ba=7
TAG:time=2014-06-15 12:15:30
TAG:isoMode=auto
TAG:isoValue=100
TAG:isoAnalog=100
TAG:digitalGain=1024
TAG:shutterValue=10000
TAG:picStyleId=1
TAG:contrast=0
TAG:sharpness=0
TAG:saturation=0
TAG:colortone=0
TAG:picStyleName=Standard
TAG:version=abc
[/FORMAT]
[stderr]
[mlv @ 000002ca13819800] Opening 'C:\Users\gupta\AppData\Local\Temp\opencode\w337_mlv\fixtures\metadata.m00' for reading
Input #0, mlv, from 'C:\Users\gupta\AppData\Local\Temp\opencode\w337_mlv\fixtures\metadata.mlv':
  Metadata:
    guid            : 0x1122334455667788
    info            : hello world
    cameraName      : TestCam
    cameraModel     : 4660
    cameraSerial    : SER123
    focalLength     : 50
    focalDist       : 65535
    aperture        : 28
    stabilizerMode  : 1
    autofocusMode   : 0
    flags           : 3
    lensID          : 256
    lensName        : TestLens
    lensSerial      : LSER99
    wb_mode         : 1
    kelvin          : 2
    wbgain_r        : 3
    wbgain_g        : 4
    wbgain_b        : 5
    wbs_gm          : 6
    wbs_ba          : 7
    time            : 2014-06-15 12:15:30
    isoMode         : auto
    isoValue        : 100
    isoAnalog       : 100
    digitalGain     : 1024
    shutterValue    : 10000
    picStyleId      : 1
    contrast        : 0
    sharpness       : 0
    saturation      : 0
    colortone       : 0
    picStyleName    : Standard
    version         : abc
  Duration: 00:00:00.03, start: 0.000000, bitrate: 190 kb/s
  Stream #0:0: Video: rawvideo (BIT[16] / 0x10544942), bayer_rggb16le, 8x8, 30 tbr, 30 tbn
[rc=0]
"#;

const LJ92_HEX: &str = "4d4c56493400000076322e3000000000887766554433221100000100000000002100000001000000000000001e0000000100000052415749b40000000000000000000000100010000100000000000000000000000000000000000000000000001000000010000000ff0f0000000000000000000000000000000000000000000000000000000000000000000000000000000000000001010200000000010000000000000000000000010000000000000000000000000000000000000001000000000000000000000000000000000000000000000000000000010000000000000000000000000000005649444620020000000000000000000000000000000000000000000000000000091623303d4a5764717e8b98a5b2bfccd9e6f3000d1a2734414e5b6875828f9ca9b6c3d0ddeaf704111e2b3845525f6c798693a0adbac7d4e1eefb0815222f3c495663707d8a97a4b1becbd8e5f2ff0c192633404d5a6774818e9ba8b5c2cfdce9f603101d2a3744515e6b7885929facb9c6d3e0edfa0714212e3b4855626f7c8996a3b0bdcad7e4f1fe0b1825323f4c596673808d9aa7b4c1cedbe8f5020f1c293643505d6a7784919eabb8c5d2dfecf90613202d3a4754616e7b8895a2afbcc9d6e3f0fd0a1724313e4b5865727f8c99a6b3c0cddae7f4010e1b2835424f5c697683909daab7c4d1deebf805121f2c394653606d7a8794a1aebbc8d5e2effc091623303d4a5764717e8b98a5b2bfccd9e6f3000d1a2734414e5b6875828f9ca9b6c3d0ddeaf704111e2b3845525f6c798693a0adbac7d4e1eefb0815222f3c495663707d8a97a4b1becbd8e5f2ff0c192633404d5a6774818e9ba8b5c2cfdce9f603101d2a3744515e6b7885929facb9c6d3e0edfa0714212e3b4855626f7c8996a3b0bdcad7e4f1fe0b1825323f4c596673808d9aa7b4c1cedbe8f5020f1c293643505d6a7784919eabb8c5d2dfecf90613202d3a4754616e7b8895a2afbcc9d6e3f0fd0a1724313e4b5865727f8c99a6b3c0cddae7f4010e1b2835424f5c697683909daab7c4d1deebf805121f2c394653606d7a8794a1aebbc8d5e2effc4e554c4c100000000000000000000000";

const LJ92_REF: &str = r#"[PACKET]
codec_type=video
stream_index=0
pts=0
pts_time=0.000000
dts=0
dts_time=0.000000
duration=1
duration_time=0.033333
size=826
pos=N/A
flags=K__
data_hash=MD5:cfea553e7906eda77d18c427ce8c0063
[/PACKET]
[STREAM]
index=0
codec_name=tiff
codec_long_name=TIFF image
profile=unknown
level=-99
codec_type=video
codec_tag_string=BIT[16]
codec_tag=0x10544942
width=16
height=16
coded_width=16
coded_height=16
has_b_frames=0
sample_aspect_ratio=N/A
display_aspect_ratio=N/A
pix_fmt=bayer_rggb16le
color_range=unknown
color_space=unknown
color_transfer=unknown
color_primaries=unknown
chroma_location=unspecified
field_order=unknown
id=N/A
r_frame_rate=30/1
avg_frame_rate=0/0
time_base=1/30
start_pts=0
start_time=0.000000
duration_ts=1
duration=0.033333
bit_rate=N/A
max_bit_rate=N/A
bits_per_raw_sample=N/A
nb_frames=1
nb_read_frames=N/A
nb_read_packets=1
DISPOSITION:default=0
DISPOSITION:dub=0
DISPOSITION:original=0
DISPOSITION:comment=0
DISPOSITION:lyrics=0
DISPOSITION:karaoke=0
DISPOSITION:forced=0
DISPOSITION:hearing_impaired=0
DISPOSITION:visual_impaired=0
DISPOSITION:clean_effects=0
DISPOSITION:attached_pic=0
DISPOSITION:timed_thumbnails=0
DISPOSITION:non_diegetic=0
DISPOSITION:captions=0
DISPOSITION:descriptions=0
DISPOSITION:metadata=0
DISPOSITION:dependent=0
DISPOSITION:still_image=0
DISPOSITION:multilayer=0
[/STREAM]
[FORMAT]
filename=C:\Users\gupta\AppData\Local\Temp\opencode\w337_mlv\fixtures\lj92.mlv
nb_streams=1
nb_programs=0
nb_stream_groups=0
format_name=mlv
format_long_name=Magic Lantern Video (MLV)
start_time=0.000000
duration=0.033333
size=792
bit_rate=190081
probe_score=100
TAG:guid=0x1122334455667788
[/FORMAT]
[stderr]
[mlv @ 0000024ebda0b040] Opening 'C:\Users\gupta\AppData\Local\Temp\opencode\w337_mlv\fixtures\lj92.m00' for reading
Input #0, mlv, from 'C:\Users\gupta\AppData\Local\Temp\opencode\w337_mlv\fixtures\lj92.mlv':
  Metadata:
    guid            : 0x1122334455667788
  Duration: 00:00:00.03, start: 0.000000, bitrate: 190 kb/s
  Stream #0:0: Video: tiff (BIT[16] / 0x10544942), bayer_rggb16le, 16x16, 30 tbr, 30 tbn
[rc=0]
"#;

const AUDIO_ONLY_HEX: &str = "4d4c56493400000076322e3000000000887766554433221100000100000000000000010000000000020000000100000001000000574156492000000000000000000000000100020080bb000000ee020004001000415544461c00000000000000000000000000000000000000070a0d10415544461c00000001000000000000000100000000000000070a0d104e554c4c100000000000000000000000";

const AUDIO_ONLY_REF: &str = r#"[PACKET]
codec_type=audio
stream_index=0
pts=0
pts_time=0.000000
dts=0
dts_time=0.000000
duration=5
duration_time=0.000056
size=12
pos=108
flags=K__
data_hash=MD5:25b96b551fdf6d303467a77fa4c34b53
[/PACKET]
[PACKET]
codec_type=audio
stream_index=0
pts=1
pts_time=0.000011
dts=1
dts_time=0.000011
duration=5
duration_time=0.000056
size=12
pos=136
flags=K__
data_hash=MD5:bb2495f4ee67ae5b3f03c85595f737ca
[/PACKET]
[STREAM]
index=0
codec_name=pcm_s16le
codec_long_name=PCM signed 16-bit little-endian
profile=unknown
level=-99
codec_type=audio
codec_tag_string=[1][0][0][0]
codec_tag=0x0001
sample_fmt=s16
sample_rate=48000
channels=2
channel_layout=unknown
bits_per_sample=16
initial_padding=0
seek_preroll=0
id=N/A
r_frame_rate=0/0
avg_frame_rate=0/0
time_base=1/90000
start_pts=0
start_time=0.000000
duration_ts=2
duration=0.000022
bit_rate=1536000
max_bit_rate=N/A
bits_per_raw_sample=N/A
nb_frames=2
nb_read_frames=N/A
nb_read_packets=2
DISPOSITION:default=0
DISPOSITION:dub=0
DISPOSITION:original=0
DISPOSITION:comment=0
DISPOSITION:lyrics=0
DISPOSITION:karaoke=0
DISPOSITION:forced=0
DISPOSITION:hearing_impaired=0
DISPOSITION:visual_impaired=0
DISPOSITION:clean_effects=0
DISPOSITION:attached_pic=0
DISPOSITION:timed_thumbnails=0
DISPOSITION:non_diegetic=0
DISPOSITION:captions=0
DISPOSITION:descriptions=0
DISPOSITION:metadata=0
DISPOSITION:dependent=0
DISPOSITION:still_image=0
DISPOSITION:multilayer=0
[/STREAM]
[FORMAT]
filename=C:\Users\gupta\AppData\Local\Temp\opencode\w337_mlv\fixtures\audio_only.mlv
nb_streams=1
nb_programs=0
nb_stream_groups=0
format_name=mlv
format_long_name=Magic Lantern Video (MLV)
start_time=0.000000
duration=0.000022
size=156
bit_rate=56727272
probe_score=100
TAG:guid=0x1122334455667788
[/FORMAT]
[stderr]
Ignoring attempt to set invalid timebase 1/0 for st:0
[mlv @ 000001a66b776280] Opening 'C:\Users\gupta\AppData\Local\Temp\opencode\w337_mlv\fixtures\audio_only.m00' for reading
Input #0, mlv, from 'C:\Users\gupta\AppData\Local\Temp\opencode\w337_mlv\fixtures\audio_only.mlv':
  Metadata:
    guid            : 0x1122334455667788
  Duration: 00:00:00.00, start: 0.000000, bitrate: 56727 kb/s
  Stream #0:0: Audio: pcm_s16le ([1][0][0][0] / 0x0001), 48000 Hz, 2 channels, s16, 1536 kb/s
[rc=0]
"#;

const YUV_HEX: &str = "4d4c56493400000076322e3000000000887766554433221100000100000000000200000001000000000000001e00000001000000564944466000000000000000000000000000000000000000000000000000000011111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111";

const YUV_REF: &str = r#"[PACKET]
codec_type=video
stream_index=0
pts=0
pts_time=0.000000
dts=0
dts_time=0.000000
duration=1
duration_time=0.033333
size=0
pos=N/A
flags=K__
data_hash=MD5:d41d8cd98f00b204e9800998ecf8427e
[/PACKET]
[STREAM]
index=0
codec_name=rawvideo
codec_long_name=raw video
profile=unknown
level=-99
codec_type=video
codec_tag_string=I420
codec_tag=0x30323449
width=0
height=0
coded_width=0
coded_height=0
has_b_frames=0
sample_aspect_ratio=N/A
display_aspect_ratio=N/A
pix_fmt=yuv420p
color_range=unknown
color_space=unknown
color_transfer=unknown
color_primaries=unknown
chroma_location=unspecified
field_order=unknown
id=N/A
r_frame_rate=30/1
avg_frame_rate=0/0
time_base=1/30
start_pts=0
start_time=0.000000
duration_ts=1
duration=0.033333
bit_rate=N/A
max_bit_rate=N/A
bits_per_raw_sample=N/A
nb_frames=1
nb_read_frames=N/A
nb_read_packets=1
DISPOSITION:default=0
DISPOSITION:dub=0
DISPOSITION:original=0
DISPOSITION:comment=0
DISPOSITION:lyrics=0
DISPOSITION:karaoke=0
DISPOSITION:forced=0
DISPOSITION:hearing_impaired=0
DISPOSITION:visual_impaired=0
DISPOSITION:clean_effects=0
DISPOSITION:attached_pic=0
DISPOSITION:timed_thumbnails=0
DISPOSITION:non_diegetic=0
DISPOSITION:captions=0
DISPOSITION:descriptions=0
DISPOSITION:metadata=0
DISPOSITION:dependent=0
DISPOSITION:still_image=0
DISPOSITION:multilayer=0
[/STREAM]
[FORMAT]
filename=C:\Users\gupta\AppData\Local\Temp\opencode\w337_mlv\fixtures\yuv.mlv
nb_streams=1
nb_programs=0
nb_stream_groups=0
format_name=mlv
format_long_name=Magic Lantern Video (MLV)
start_time=0.000000
duration=0.033333
size=148
bit_rate=35520
probe_score=100
TAG:guid=0x1122334455667788
[/FORMAT]
[stderr]
[mlv @ 000001b184cfac40] Opening 'C:\Users\gupta\AppData\Local\Temp\opencode\w337_mlv\fixtures\yuv.m00' for reading
[mlv @ 000001b184cfac40] Could not find codec parameters for stream 0 (Video: rawvideo (I420 / 0x30323449), yuv420p): unspecified size
Consider increasing the value for the 'analyzeduration' (0) and 'probesize' (5000000) options
Input #0, mlv, from 'C:\Users\gupta\AppData\Local\Temp\opencode\w337_mlv\fixtures\yuv.mlv':
  Metadata:
    guid            : 0x1122334455667788
  Duration: 00:00:00.03, start: 0.000000, bitrate: 35 kb/s
  Stream #0:0: Video: rawvideo (I420 / 0x30323449), yuv420p, 30 tbr, 30 tbn
[rc=0]
"#;

const JPEG_HEX: &str = "4d4c56493400000076322e3000000000887766554433221100000100000000000300000001000000000000001e000000010000005649444660000000000000000000000000000000000000000000000000000000ffd8ffe0000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000";

const JPEG_REF: &str = r#"[PACKET]
codec_type=video
stream_index=0
pts=0
pts_time=0.000000
dts=0
dts_time=0.000000
duration=1
duration_time=0.033333
size=0
pos=N/A
flags=K__
data_hash=MD5:d41d8cd98f00b204e9800998ecf8427e
[/PACKET]
[STREAM]
index=0
codec_name=mjpeg
codec_long_name=Motion JPEG
profile=unknown
level=-99
codec_type=video
codec_tag_string=[0][0][0][0]
codec_tag=0x0000
width=0
height=0
coded_width=0
coded_height=0
has_b_frames=0
sample_aspect_ratio=N/A
display_aspect_ratio=N/A
pix_fmt=unknown
color_range=unknown
color_space=bt470bg
color_transfer=unknown
color_primaries=unknown
chroma_location=center
field_order=unknown
id=N/A
r_frame_rate=30/1
avg_frame_rate=0/0
time_base=1/30
start_pts=0
start_time=0.000000
duration_ts=1
duration=0.033333
bit_rate=N/A
max_bit_rate=N/A
bits_per_raw_sample=N/A
nb_frames=1
nb_read_frames=N/A
nb_read_packets=1
DISPOSITION:default=0
DISPOSITION:dub=0
DISPOSITION:original=0
DISPOSITION:comment=0
DISPOSITION:lyrics=0
DISPOSITION:karaoke=0
DISPOSITION:forced=0
DISPOSITION:hearing_impaired=0
DISPOSITION:visual_impaired=0
DISPOSITION:clean_effects=0
DISPOSITION:attached_pic=0
DISPOSITION:timed_thumbnails=0
DISPOSITION:non_diegetic=0
DISPOSITION:captions=0
DISPOSITION:descriptions=0
DISPOSITION:metadata=0
DISPOSITION:dependent=0
DISPOSITION:still_image=0
DISPOSITION:multilayer=0
[/STREAM]
[FORMAT]
filename=C:\Users\gupta\AppData\Local\Temp\opencode\w337_mlv\fixtures\jpeg.mlv
nb_streams=1
nb_programs=0
nb_stream_groups=0
format_name=mlv
format_long_name=Magic Lantern Video (MLV)
start_time=0.000000
duration=0.033333
size=148
bit_rate=35520
probe_score=100
TAG:guid=0x1122334455667788
[/FORMAT]
[stderr]
[mlv @ 000001d489b65c80] Opening 'C:\Users\gupta\AppData\Local\Temp\opencode\w337_mlv\fixtures\jpeg.m00' for reading
[mlv @ 000001d489b65c80] Could not find codec parameters for stream 0 (Video: mjpeg, none(bt470bg/unknown/unknown)): unspecified size
Consider increasing the value for the 'analyzeduration' (0) and 'probesize' (5000000) options
Input #0, mlv, from 'C:\Users\gupta\AppData\Local\Temp\opencode\w337_mlv\fixtures\jpeg.mlv':
  Metadata:
    guid            : 0x1122334455667788
  Duration: 00:00:00.03, start: 0.000000, bitrate: 35 kb/s
  Stream #0:0: Video: mjpeg, none(bt470bg/unknown/unknown), 30 tbr, 30 tbn
[rc=0]
"#;

const H264_HEX: &str = "4d4c56493400000076322e3000000000887766554433221100000100000000000400000001000000000000001e00000001000000564944466000000000000000000000000000000000000000000000000000000000000001670000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000";

const H264_REF: &str = r#"[PACKET]
codec_type=video
stream_index=0
pts=0
pts_time=0.000000
dts=0
dts_time=0.000000
duration=1
duration_time=0.033333
size=0
pos=N/A
flags=___
data_hash=MD5:d41d8cd98f00b204e9800998ecf8427e
[/PACKET]
[STREAM]
index=0
codec_name=h264
codec_long_name=H.264 / AVC / MPEG-4 AVC / MPEG-4 part 10
profile=unknown
level=-99
codec_type=video
codec_tag_string=[0][0][0][0]
codec_tag=0x0000
width=0
height=0
coded_width=0
coded_height=0
has_b_frames=0
sample_aspect_ratio=N/A
display_aspect_ratio=N/A
pix_fmt=unknown
color_range=unknown
color_space=unknown
color_transfer=unknown
color_primaries=unknown
chroma_location=unspecified
field_order=unknown
is_avc=false
nal_length_size=0
id=N/A
r_frame_rate=30/1
avg_frame_rate=0/0
time_base=1/30
start_pts=N/A
start_time=N/A
duration_ts=1
duration=0.033333
bit_rate=N/A
max_bit_rate=N/A
bits_per_raw_sample=N/A
nb_frames=1
nb_read_frames=N/A
nb_read_packets=1
DISPOSITION:default=0
DISPOSITION:dub=0
DISPOSITION:original=0
DISPOSITION:comment=0
DISPOSITION:lyrics=0
DISPOSITION:karaoke=0
DISPOSITION:forced=0
DISPOSITION:hearing_impaired=0
DISPOSITION:visual_impaired=0
DISPOSITION:clean_effects=0
DISPOSITION:attached_pic=0
DISPOSITION:timed_thumbnails=0
DISPOSITION:non_diegetic=0
DISPOSITION:captions=0
DISPOSITION:descriptions=0
DISPOSITION:metadata=0
DISPOSITION:dependent=0
DISPOSITION:still_image=0
DISPOSITION:multilayer=0
[/STREAM]
[FORMAT]
filename=C:\Users\gupta\AppData\Local\Temp\opencode\w337_mlv\fixtures\h264.mlv
nb_streams=1
nb_programs=0
nb_stream_groups=0
format_name=mlv
format_long_name=Magic Lantern Video (MLV)
start_time=N/A
duration=0.033333
size=148
bit_rate=35520
probe_score=100
TAG:guid=0x1122334455667788
[/FORMAT]
[stderr]
[mlv @ 0000024de4c4b040] Opening 'C:\Users\gupta\AppData\Local\Temp\opencode\w337_mlv\fixtures\h264.m00' for reading
[mlv @ 0000024de4c4b040] Could not find codec parameters for stream 0 (Video: h264, none): unspecified size
Consider increasing the value for the 'analyzeduration' (0) and 'probesize' (5000000) options
Input #0, mlv, from 'C:\Users\gupta\AppData\Local\Temp\opencode\w337_mlv\fixtures\h264.mlv':
  Metadata:
    guid            : 0x1122334455667788
  Duration: 00:00:00.03, bitrate: 35 kb/s
  Stream #0:0: Video: h264, none, 30 tbr, 30 tbn
[rc=0]
"#;

const NO_STREAMS_HEX: &str = "4d4c56493400000076322e3000000000887766554433221100000100000000000000000000000000000000000100000001000000";

const NO_STREAMS_REF: &str = r#"[FORMAT]
filename=C:\Users\gupta\AppData\Local\Temp\opencode\w337_mlv\fixtures\no_streams.mlv
nb_streams=0
nb_programs=0
nb_stream_groups=0
format_name=mlv
format_long_name=Magic Lantern Video (MLV)
start_time=N/A
duration=N/A
size=52
bit_rate=N/A
probe_score=100
TAG:guid=0x1122334455667788
[/FORMAT]
[stderr]
[mlv @ 000001f95ebd3940] Opening 'C:\Users\gupta\AppData\Local\Temp\opencode\w337_mlv\fixtures\no_streams.m00' for reading
Input #0, mlv, from 'C:\Users\gupta\AppData\Local\Temp\opencode\w337_mlv\fixtures\no_streams.mlv':
  Metadata:
    guid            : 0x1122334455667788
  Duration: N/A, bitrate: N/A
[rc=0]
"#;

const UNKNOWN_CLASS_HEX: &str = "4d4c56493400000076322e3000000000887766554433221100000100000000000500000001000000000000001e0000000100000056494446400000000000000000000000000000000000000000000000000000002222222222222222222222222222222222222222222222222222222222222222";

const UNKNOWN_CLASS_REF: &str = r#"[PACKET]
codec_type=video
stream_index=0
pts=0
pts_time=0.000000
dts=0
dts_time=0.000000
duration=1
duration_time=0.033333
size=0
pos=N/A
flags=___
data_hash=MD5:d41d8cd98f00b204e9800998ecf8427e
[/PACKET]
[STREAM]
index=0
codec_name=unknown
codec_long_name=unknown
profile=unknown
level=-99
codec_type=video
codec_tag_string=[0][0][0][0]
codec_tag=0x0000
width=0
height=0
has_b_frames=0
sample_aspect_ratio=N/A
display_aspect_ratio=N/A
pix_fmt=unknown
color_range=unknown
color_space=unknown
color_transfer=unknown
color_primaries=unknown
chroma_location=unspecified
field_order=unknown
id=N/A
r_frame_rate=30/1
avg_frame_rate=0/0
time_base=1/30
start_pts=0
start_time=0.000000
duration_ts=1
duration=0.033333
bit_rate=N/A
max_bit_rate=N/A
bits_per_raw_sample=N/A
nb_frames=1
nb_read_frames=N/A
nb_read_packets=1
DISPOSITION:default=0
DISPOSITION:dub=0
DISPOSITION:original=0
DISPOSITION:comment=0
DISPOSITION:lyrics=0
DISPOSITION:karaoke=0
DISPOSITION:forced=0
DISPOSITION:hearing_impaired=0
DISPOSITION:visual_impaired=0
DISPOSITION:clean_effects=0
DISPOSITION:attached_pic=0
DISPOSITION:timed_thumbnails=0
DISPOSITION:non_diegetic=0
DISPOSITION:captions=0
DISPOSITION:descriptions=0
DISPOSITION:metadata=0
DISPOSITION:dependent=0
DISPOSITION:still_image=0
DISPOSITION:multilayer=0
[/STREAM]
[FORMAT]
filename=C:\Users\gupta\AppData\Local\Temp\opencode\w337_mlv\fixtures\unknown_class.mlv
nb_streams=1
nb_programs=0
nb_stream_groups=0
format_name=mlv
format_long_name=Magic Lantern Video (MLV)
start_time=0.000000
duration=0.033333
size=116
bit_rate=27840
probe_score=100
TAG:guid=0x1122334455667788
[/FORMAT]
[stderr]
[mlv @ 0000021ac7434880] unknown video class is not implemented. Update your FFmpeg version to the newest one from Git. If the problem still occurs, it means that your file has a feature which has not been implemented.
[mlv @ 0000021ac7434880] If you want to help, upload a sample of this file to https://streams.videolan.org/upload/ and contact the ffmpeg-devel mailing list. (ffmpeg-devel@ffmpeg.org)
[mlv @ 0000021ac7434880] Opening 'C:\Users\gupta\AppData\Local\Temp\opencode\w337_mlv\fixtures\unknown_class.m00' for reading
[mlv @ 0000021ac7434880] Could not find codec parameters for stream 0 (Video: none, none): unknown codec
Consider increasing the value for the 'analyzeduration' (0) and 'probesize' (5000000) options
Input #0, mlv, from 'C:\Users\gupta\AppData\Local\Temp\opencode\w337_mlv\fixtures\unknown_class.mlv':
  Metadata:
    guid            : 0x1122334455667788
  Duration: 00:00:00.03, start: 0.000000, bitrate: 27 kb/s
  Stream #0:0: Video: none, none, 30 tbr, 30 tbn
Unsupported codec with id 0 for input stream 0
[rc=0]
"#;

const DELTA_CLASS_HEX: &str = "4d4c56493400000076322e3000000000887766554433221100000100000000004100000001000000000000001e0000000100000052415749b40000000000000000000000080008000100000000000000000000000000000000000000000000001000000000000000ffff00000000000000000000000000000000000000000000000000000000000000000000000000000000000000010102000000000100000000000000000000000100000000000000000000000000000000000000010000000000000000000000000000000000000000000000000000000100000000000000000000000000000056494446a000000000000000000000000000000000000000000000000000000005101b26313c47525d68737e89949faab5c0cbd6e1ecf7020d18232e39444f5a65707b86919ca7b2bdc8d3dee9f4ff0a15202b36414c57626d78838e99a4afbac5d0dbe6f1fc07121d28333e49545f6a75808b96a1acb7c2cdd8e3eef9040f1a25303b46515c67727d88939ea9b4bfcad5e0ebf6010c17222d38434e59646f7a";

const DELTA_CLASS_REF: &str = r#"[STREAM]
index=0
codec_name=rawvideo
codec_long_name=raw video
profile=unknown
level=-99
codec_type=video
codec_tag_string=BIT[16]
codec_tag=0x10544942
width=8
height=8
coded_width=8
coded_height=8
has_b_frames=0
sample_aspect_ratio=N/A
display_aspect_ratio=N/A
pix_fmt=bayer_rggb16le
color_range=unknown
color_space=unknown
color_transfer=unknown
color_primaries=unknown
chroma_location=unspecified
field_order=unknown
id=N/A
r_frame_rate=30/1
avg_frame_rate=0/0
time_base=1/30
start_pts=N/A
start_time=N/A
duration_ts=1
duration=0.033333
bit_rate=N/A
max_bit_rate=N/A
bits_per_raw_sample=N/A
nb_frames=1
nb_read_frames=N/A
nb_read_packets=N/A
DISPOSITION:default=0
DISPOSITION:dub=0
DISPOSITION:original=0
DISPOSITION:comment=0
DISPOSITION:lyrics=0
DISPOSITION:karaoke=0
DISPOSITION:forced=0
DISPOSITION:hearing_impaired=0
DISPOSITION:visual_impaired=0
DISPOSITION:clean_effects=0
DISPOSITION:attached_pic=0
DISPOSITION:timed_thumbnails=0
DISPOSITION:non_diegetic=0
DISPOSITION:captions=0
DISPOSITION:descriptions=0
DISPOSITION:metadata=0
DISPOSITION:dependent=0
DISPOSITION:still_image=0
DISPOSITION:multilayer=0
[/STREAM]
[FORMAT]
filename=C:\Users\gupta\AppData\Local\Temp\opencode\w337_mlv\fixtures\delta_class.mlv
nb_streams=1
nb_programs=0
nb_stream_groups=0
format_name=mlv
format_long_name=Magic Lantern Video (MLV)
start_time=N/A
duration=0.033333
size=392
bit_rate=94080
probe_score=100
TAG:guid=0x1122334455667788
[/FORMAT]
[stderr]
[mlv @ 000001ff01525380] compression is not implemented. Update your FFmpeg version to the newest one from Git. If the problem still occurs, it means that your file has a feature which has not been implemented.
[mlv @ 000001ff01525380] If you want to help, upload a sample of this file to https://streams.videolan.org/upload/ and contact the ffmpeg-devel mailing list. (ffmpeg-devel@ffmpeg.org)
[mlv @ 000001ff01525380] Opening 'C:\Users\gupta\AppData\Local\Temp\opencode\w337_mlv\fixtures\delta_class.m00' for reading
Input #0, mlv, from 'C:\Users\gupta\AppData\Local\Temp\opencode\w337_mlv\fixtures\delta_class.mlv':
  Metadata:
    guid            : 0x1122334455667788
  Duration: 00:00:00.03, bitrate: 94 kb/s
  Stream #0:0: Video: rawvideo (BIT[16] / 0x10544942), bayer_rggb16le, 8x8, 30 tbr, 30 tbn
[rc=0]
"#;

const LZMA_CLASS_HEX: &str = "4d4c56493400000076322e3000000000887766554433221100000100000000008100000001000000000000001e0000000100000052415749b40000000000000000000000080008000100000000000000000000000000000000000000000000001000000000000000ffff00000000000000000000000000000000000000000000000000000000000000000000000000000000000000010102000000000100000000000000000000000100000000000000000000000000000000000000010000000000000000000000000000000000000000000000000000000100000000000000000000000000000056494446a000000000000000000000000000000000000000000000000000000005101b26313c47525d68737e89949faab5c0cbd6e1ecf7020d18232e39444f5a65707b86919ca7b2bdc8d3dee9f4ff0a15202b36414c57626d78838e99a4afbac5d0dbe6f1fc07121d28333e49545f6a75808b96a1acb7c2cdd8e3eef9040f1a25303b46515c67727d88939ea9b4bfcad5e0ebf6010c17222d38434e59646f7a";

const LZMA_CLASS_REF: &str = r#"[STREAM]
index=0
codec_name=rawvideo
codec_long_name=raw video
profile=unknown
level=-99
codec_type=video
codec_tag_string=BIT[16]
codec_tag=0x10544942
width=8
height=8
coded_width=8
coded_height=8
has_b_frames=0
sample_aspect_ratio=N/A
display_aspect_ratio=N/A
pix_fmt=bayer_rggb16le
color_range=unknown
color_space=unknown
color_transfer=unknown
color_primaries=unknown
chroma_location=unspecified
field_order=unknown
id=N/A
r_frame_rate=30/1
avg_frame_rate=0/0
time_base=1/30
start_pts=N/A
start_time=N/A
duration_ts=1
duration=0.033333
bit_rate=N/A
max_bit_rate=N/A
bits_per_raw_sample=N/A
nb_frames=1
nb_read_frames=N/A
nb_read_packets=N/A
DISPOSITION:default=0
DISPOSITION:dub=0
DISPOSITION:original=0
DISPOSITION:comment=0
DISPOSITION:lyrics=0
DISPOSITION:karaoke=0
DISPOSITION:forced=0
DISPOSITION:hearing_impaired=0
DISPOSITION:visual_impaired=0
DISPOSITION:clean_effects=0
DISPOSITION:attached_pic=0
DISPOSITION:timed_thumbnails=0
DISPOSITION:non_diegetic=0
DISPOSITION:captions=0
DISPOSITION:descriptions=0
DISPOSITION:metadata=0
DISPOSITION:dependent=0
DISPOSITION:still_image=0
DISPOSITION:multilayer=0
[/STREAM]
[FORMAT]
filename=C:\Users\gupta\AppData\Local\Temp\opencode\w337_mlv\fixtures\lzma_class.mlv
nb_streams=1
nb_programs=0
nb_stream_groups=0
format_name=mlv
format_long_name=Magic Lantern Video (MLV)
start_time=N/A
duration=0.033333
size=392
bit_rate=94080
probe_score=100
TAG:guid=0x1122334455667788
[/FORMAT]
[stderr]
[mlv @ 000002874d664ac0] compression is not implemented. Update your FFmpeg version to the newest one from Git. If the problem still occurs, it means that your file has a feature which has not been implemented.
[mlv @ 000002874d664ac0] If you want to help, upload a sample of this file to https://streams.videolan.org/upload/ and contact the ffmpeg-devel mailing list. (ffmpeg-devel@ffmpeg.org)
[mlv @ 000002874d664ac0] Opening 'C:\Users\gupta\AppData\Local\Temp\opencode\w337_mlv\fixtures\lzma_class.m00' for reading
Input #0, mlv, from 'C:\Users\gupta\AppData\Local\Temp\opencode\w337_mlv\fixtures\lzma_class.mlv':
  Metadata:
    guid            : 0x1122334455667788
  Duration: 00:00:00.03, bitrate: 94 kb/s
  Stream #0:0: Video: rawvideo (BIT[16] / 0x10544942), bayer_rggb16le, 8x8, 30 tbr, 30 tbn
[rc=0]
"#;

const WAVI_ADPCM_HEX: &str = "4d4c56493400000076322e30000000008877665544332211000001000000000000000100000000000100000001000000010000005741564920000000000000000000000002000100401f00000010000000010400415544461c00000000000000000000000000000000000000070a0d10";

const WAVI_ADPCM_REF: &str = r#"[PACKET]
codec_type=audio
stream_index=0
pts=0
pts_time=0.000000
dts=0
dts_time=0.000000
duration=N/A
duration_time=N/A
size=4
pos=108
flags=K_C
data_hash=MD5:6b1341961a7714ba6cf9e6827c1594e7
[/PACKET]
[STREAM]
index=0
codec_name=adpcm_ms
codec_long_name=ADPCM Microsoft
profile=unknown
level=-99
codec_type=audio
codec_tag_string=[2][0][0][0]
codec_tag=0x0002
sample_fmt=s16
sample_rate=8000
channels=1
channel_layout=unknown
bits_per_sample=4
initial_padding=0
seek_preroll=0
id=N/A
r_frame_rate=0/0
avg_frame_rate=0/0
time_base=1/90000
start_pts=0
start_time=0.000000
duration_ts=1
duration=0.000011
bit_rate=32768
max_bit_rate=N/A
bits_per_raw_sample=N/A
nb_frames=1
nb_read_frames=N/A
nb_read_packets=1
DISPOSITION:default=0
DISPOSITION:dub=0
DISPOSITION:original=0
DISPOSITION:comment=0
DISPOSITION:lyrics=0
DISPOSITION:karaoke=0
DISPOSITION:forced=0
DISPOSITION:hearing_impaired=0
DISPOSITION:visual_impaired=0
DISPOSITION:clean_effects=0
DISPOSITION:attached_pic=0
DISPOSITION:timed_thumbnails=0
DISPOSITION:non_diegetic=0
DISPOSITION:captions=0
DISPOSITION:descriptions=0
DISPOSITION:metadata=0
DISPOSITION:dependent=0
DISPOSITION:still_image=0
DISPOSITION:multilayer=0
[/STREAM]
[FORMAT]
filename=C:\Users\gupta\AppData\Local\Temp\opencode\w337_mlv\fixtures\wavi_adpcm.mlv
nb_streams=1
nb_programs=0
nb_stream_groups=0
format_name=mlv
format_long_name=Magic Lantern Video (MLV)
start_time=0.000000
duration=0.000011
size=112
bit_rate=81454545
probe_score=100
TAG:guid=0x1122334455667788
[/FORMAT]
[stderr]
Ignoring attempt to set invalid timebase 1/0 for st:0
[mlv @ 000001e6f3af4d00] Opening 'C:\Users\gupta\AppData\Local\Temp\opencode\w337_mlv\fixtures\wavi_adpcm.m00' for reading
[mlv @ 000001e6f3af4d00] Packet corrupt (stream = 0, dts = NOPTS).
Input #0, mlv, from 'C:\Users\gupta\AppData\Local\Temp\opencode\w337_mlv\fixtures\wavi_adpcm.mlv':
  Metadata:
    guid            : 0x1122334455667788
  Duration: 00:00:00.00, start: 0.000000, bitrate: 81454 kb/s
  Stream #0:0: Audio: adpcm_ms ([2][0][0][0] / 0x0002), 8000 Hz, 1 channels, s16, 32 kb/s
[rc=0]
"#;

const INFO_EMPTY_HEX: &str = "4d4c56493400000076322e3000000000887766554433221100000100000000000100000001000000000000001e0000000100000052415749b40000000000000000000000080008000100000000000000000000000000000000000000000000001000000000000000ffff000000000000000000000000000000000000000000000000000000000000000000000000000000000000000101020000000001000000000000000000000001000000000000000000000000000000000000000100000000000000000000000000000000000000000000000000000001000000000000000000000000000000494e464f10000000000000000000000056494446a000000000000000000000000000000000000000000000000000000005101b26313c47525d68737e89949faab5c0cbd6e1ecf7020d18232e39444f5a65707b86919ca7b2bdc8d3dee9f4ff0a15202b36414c57626d78838e99a4afbac5d0dbe6f1fc07121d28333e49545f6a75808b96a1acb7c2cdd8e3eef9040f1a25303b46515c67727d88939ea9b4bfcad5e0ebf6010c17222d38434e59646f7a";

const INFO_EMPTY_REF: &str = r#"[PACKET]
codec_type=video
stream_index=0
pts=0
pts_time=0.000000
dts=0
dts_time=0.000000
duration=1
duration_time=0.033333
size=128
pos=280
flags=K__
data_hash=MD5:c8691034ea5338846e917a9700db3309
[/PACKET]
[STREAM]
index=0
codec_name=rawvideo
codec_long_name=raw video
profile=unknown
level=-99
codec_type=video
codec_tag_string=BIT[16]
codec_tag=0x10544942
width=8
height=8
coded_width=8
coded_height=8
has_b_frames=0
sample_aspect_ratio=N/A
display_aspect_ratio=N/A
pix_fmt=bayer_rggb16le
color_range=unknown
color_space=unknown
color_transfer=unknown
color_primaries=unknown
chroma_location=unspecified
field_order=unknown
id=N/A
r_frame_rate=30/1
avg_frame_rate=0/0
time_base=1/30
start_pts=0
start_time=0.000000
duration_ts=1
duration=0.033333
bit_rate=N/A
max_bit_rate=N/A
bits_per_raw_sample=N/A
nb_frames=1
nb_read_frames=N/A
nb_read_packets=1
DISPOSITION:default=0
DISPOSITION:dub=0
DISPOSITION:original=0
DISPOSITION:comment=0
DISPOSITION:lyrics=0
DISPOSITION:karaoke=0
DISPOSITION:forced=0
DISPOSITION:hearing_impaired=0
DISPOSITION:visual_impaired=0
DISPOSITION:clean_effects=0
DISPOSITION:attached_pic=0
DISPOSITION:timed_thumbnails=0
DISPOSITION:non_diegetic=0
DISPOSITION:captions=0
DISPOSITION:descriptions=0
DISPOSITION:metadata=0
DISPOSITION:dependent=0
DISPOSITION:still_image=0
DISPOSITION:multilayer=0
[/STREAM]
[FORMAT]
filename=C:\Users\gupta\AppData\Local\Temp\opencode\w337_mlv\fixtures\info_empty.mlv
nb_streams=1
nb_programs=0
nb_stream_groups=0
format_name=mlv
format_long_name=Magic Lantern Video (MLV)
start_time=0.000000
duration=0.033333
size=408
bit_rate=97920
probe_score=100
TAG:guid=0x1122334455667788
[/FORMAT]
[stderr]
[mlv @ 000001bc1ebd2d80] Opening 'C:\Users\gupta\AppData\Local\Temp\opencode\w337_mlv\fixtures\info_empty.m00' for reading
Input #0, mlv, from 'C:\Users\gupta\AppData\Local\Temp\opencode\w337_mlv\fixtures\info_empty.mlv':
  Metadata:
    guid            : 0x1122334455667788
  Duration: 00:00:00.03, start: 0.000000, bitrate: 97 kb/s
  Stream #0:0: Video: rawvideo (BIT[16] / 0x10544942), bayer_rggb16le, 8x8, 30 tbr, 30 tbn
[rc=0]
"#;

const RTCI_WEIRD_HEX: &str = "4d4c56493400000076322e3000000000887766554433221100000100000000000100000001000000000000001e0000000100000052415749b40000000000000000000000080008000100000000000000000000000000000000000000000000001000000000000000ffff00000000000000000000000000000000000000000000000000000000000000000000000000000000000000010102000000000100000000000000000000000100000000000000000000000000000000000000010000000000000000000000000000000000000000000000000000000100000000000000000000000000000052544349240000000000000000000000ffffffffffffffffffffffff000000000000000056494446a000000000000000000000000000000000000000000000000000000005101b26313c47525d68737e89949faab5c0cbd6e1ecf7020d18232e39444f5a65707b86919ca7b2bdc8d3dee9f4ff0a15202b36414c57626d78838e99a4afbac5d0dbe6f1fc07121d28333e49545f6a75808b96a1acb7c2cdd8e3eef9040f1a25303b46515c67727d88939ea9b4bfcad5e0ebf6010c17222d38434e59646f7a";

const RTCI_WEIRD_REF: &str = r#"[PACKET]
codec_type=video
stream_index=0
pts=0
pts_time=0.000000
dts=0
dts_time=0.000000
duration=1
duration_time=0.033333
size=128
pos=300
flags=K__
data_hash=MD5:c8691034ea5338846e917a9700db3309
[/PACKET]
[STREAM]
index=0
codec_name=rawvideo
codec_long_name=raw video
profile=unknown
level=-99
codec_type=video
codec_tag_string=BIT[16]
codec_tag=0x10544942
width=8
height=8
coded_width=8
coded_height=8
has_b_frames=0
sample_aspect_ratio=N/A
display_aspect_ratio=N/A
pix_fmt=bayer_rggb16le
color_range=unknown
color_space=unknown
color_transfer=unknown
color_primaries=unknown
chroma_location=unspecified
field_order=unknown
id=N/A
r_frame_rate=30/1
avg_frame_rate=0/0
time_base=1/30
start_pts=0
start_time=0.000000
duration_ts=1
duration=0.033333
bit_rate=N/A
max_bit_rate=N/A
bits_per_raw_sample=N/A
nb_frames=1
nb_read_frames=N/A
nb_read_packets=1
DISPOSITION:default=0
DISPOSITION:dub=0
DISPOSITION:original=0
DISPOSITION:comment=0
DISPOSITION:lyrics=0
DISPOSITION:karaoke=0
DISPOSITION:forced=0
DISPOSITION:hearing_impaired=0
DISPOSITION:visual_impaired=0
DISPOSITION:clean_effects=0
DISPOSITION:attached_pic=0
DISPOSITION:timed_thumbnails=0
DISPOSITION:non_diegetic=0
DISPOSITION:captions=0
DISPOSITION:descriptions=0
DISPOSITION:metadata=0
DISPOSITION:dependent=0
DISPOSITION:still_image=0
DISPOSITION:multilayer=0
[/STREAM]
[FORMAT]
filename=C:\Users\gupta\AppData\Local\Temp\opencode\w337_mlv\fixtures\rtci_weird.mlv
nb_streams=1
nb_programs=0
nb_stream_groups=0
format_name=mlv
format_long_name=Magic Lantern Video (MLV)
start_time=0.000000
duration=0.033333
size=428
bit_rate=102721
probe_score=100
TAG:guid=0x1122334455667788
[/FORMAT]
[stderr]
[mlv @ 00000202b4425740] Opening 'C:\Users\gupta\AppData\Local\Temp\opencode\w337_mlv\fixtures\rtci_weird.m00' for reading
Input #0, mlv, from 'C:\Users\gupta\AppData\Local\Temp\opencode\w337_mlv\fixtures\rtci_weird.mlv':
  Metadata:
    guid            : 0x1122334455667788
  Duration: 00:00:00.03, start: 0.000000, bitrate: 102 kb/s
  Stream #0:0: Video: rawvideo (BIT[16] / 0x10544942), bayer_rggb16le, 8x8, 30 tbr, 30 tbn
[rc=0]
"#;

const RTCI_MAX_VALID_HEX: &str = "4d4c56493400000076322e3000000000887766554433221100000100000000000100000001000000000000001e0000000100000052415749b40000000000000000000000080008000100000000000000000000000000000000000000000000001000000000000000ffff000000000000000000000000000000000000000000000000000000000000000000000000000000000000000101020000000001000000000000000000000001000000000000000000000000000000000000000100000000000000000000000000000000000000000000000000000001000000000000000000000000000000525443492400000000000000000000003c003b0017001f000b00a31f000000000000000056494446a000000000000000000000000000000000000000000000000000000005101b26313c47525d68737e89949faab5c0cbd6e1ecf7020d18232e39444f5a65707b86919ca7b2bdc8d3dee9f4ff0a15202b36414c57626d78838e99a4afbac5d0dbe6f1fc07121d28333e49545f6a75808b96a1acb7c2cdd8e3eef9040f1a25303b46515c67727d88939ea9b4bfcad5e0ebf6010c17222d38434e59646f7a";

const RTCI_MAX_VALID_REF: &str = r#"[PACKET]
codec_type=video
stream_index=0
pts=0
pts_time=0.000000
dts=0
dts_time=0.000000
duration=1
duration_time=0.033333
size=128
pos=300
flags=K__
data_hash=MD5:c8691034ea5338846e917a9700db3309
[/PACKET]
[STREAM]
index=0
codec_name=rawvideo
codec_long_name=raw video
profile=unknown
level=-99
codec_type=video
codec_tag_string=BIT[16]
codec_tag=0x10544942
width=8
height=8
coded_width=8
coded_height=8
has_b_frames=0
sample_aspect_ratio=N/A
display_aspect_ratio=N/A
pix_fmt=bayer_rggb16le
color_range=unknown
color_space=unknown
color_transfer=unknown
color_primaries=unknown
chroma_location=unspecified
field_order=unknown
id=N/A
r_frame_rate=30/1
avg_frame_rate=0/0
time_base=1/30
start_pts=0
start_time=0.000000
duration_ts=1
duration=0.033333
bit_rate=N/A
max_bit_rate=N/A
bits_per_raw_sample=N/A
nb_frames=1
nb_read_frames=N/A
nb_read_packets=1
DISPOSITION:default=0
DISPOSITION:dub=0
DISPOSITION:original=0
DISPOSITION:comment=0
DISPOSITION:lyrics=0
DISPOSITION:karaoke=0
DISPOSITION:forced=0
DISPOSITION:hearing_impaired=0
DISPOSITION:visual_impaired=0
DISPOSITION:clean_effects=0
DISPOSITION:attached_pic=0
DISPOSITION:timed_thumbnails=0
DISPOSITION:non_diegetic=0
DISPOSITION:captions=0
DISPOSITION:descriptions=0
DISPOSITION:metadata=0
DISPOSITION:dependent=0
DISPOSITION:still_image=0
DISPOSITION:multilayer=0
[/STREAM]
[FORMAT]
filename=C:\Users\gupta\AppData\Local\Temp\opencode\w337_mlv\fixtures\rtci_max_valid.mlv
nb_streams=1
nb_programs=0
nb_stream_groups=0
format_name=mlv
format_long_name=Magic Lantern Video (MLV)
start_time=0.000000
duration=0.033333
size=428
bit_rate=102721
probe_score=100
TAG:guid=0x1122334455667788
TAG:time=9999-12-31 23:59:60
[/FORMAT]
[stderr]
[mlv @ 000001dd9b8fac00] Opening 'C:\Users\gupta\AppData\Local\Temp\opencode\w337_mlv\fixtures\rtci_max_valid.m00' for reading
Input #0, mlv, from 'C:\Users\gupta\AppData\Local\Temp\opencode\w337_mlv\fixtures\rtci_max_valid.mlv':
  Metadata:
    guid            : 0x1122334455667788
    time            : 9999-12-31 23:59:60
  Duration: 00:00:00.03, start: 0.000000, bitrate: 102 kb/s
  Stream #0:0: Video: rawvideo (BIT[16] / 0x10544942), bayer_rggb16le, 8x8, 30 tbr, 30 tbn
[rc=0]
"#;

const RTCI_YEAR_10000_HEX: &str = "4d4c56493400000076322e3000000000887766554433221100000100000000000100000001000000000000001e0000000100000052415749b40000000000000000000000080008000100000000000000000000000000000000000000000000001000000000000000ffff0000000000000000000000000000000000000000000000000000000000000000000000000000000000000001010200000000010000000000000000000000010000000000000000000000000000000000000001000000000000000000000000000000000000000000000000000000010000000000000000000000000000005254434924000000000000000000000000000000000001000000a41f000000000000000056494446a000000000000000000000000000000000000000000000000000000005101b26313c47525d68737e89949faab5c0cbd6e1ecf7020d18232e39444f5a65707b86919ca7b2bdc8d3dee9f4ff0a15202b36414c57626d78838e99a4afbac5d0dbe6f1fc07121d28333e49545f6a75808b96a1acb7c2cdd8e3eef9040f1a25303b46515c67727d88939ea9b4bfcad5e0ebf6010c17222d38434e59646f7a";

const RTCI_YEAR_10000_REF: &str = r#"[PACKET]
codec_type=video
stream_index=0
pts=0
pts_time=0.000000
dts=0
dts_time=0.000000
duration=1
duration_time=0.033333
size=128
pos=300
flags=K__
data_hash=MD5:c8691034ea5338846e917a9700db3309
[/PACKET]
[STREAM]
index=0
codec_name=rawvideo
codec_long_name=raw video
profile=unknown
level=-99
codec_type=video
codec_tag_string=BIT[16]
codec_tag=0x10544942
width=8
height=8
coded_width=8
coded_height=8
has_b_frames=0
sample_aspect_ratio=N/A
display_aspect_ratio=N/A
pix_fmt=bayer_rggb16le
color_range=unknown
color_space=unknown
color_transfer=unknown
color_primaries=unknown
chroma_location=unspecified
field_order=unknown
id=N/A
r_frame_rate=30/1
avg_frame_rate=0/0
time_base=1/30
start_pts=0
start_time=0.000000
duration_ts=1
duration=0.033333
bit_rate=N/A
max_bit_rate=N/A
bits_per_raw_sample=N/A
nb_frames=1
nb_read_frames=N/A
nb_read_packets=1
DISPOSITION:default=0
DISPOSITION:dub=0
DISPOSITION:original=0
DISPOSITION:comment=0
DISPOSITION:lyrics=0
DISPOSITION:karaoke=0
DISPOSITION:forced=0
DISPOSITION:hearing_impaired=0
DISPOSITION:visual_impaired=0
DISPOSITION:clean_effects=0
DISPOSITION:attached_pic=0
DISPOSITION:timed_thumbnails=0
DISPOSITION:non_diegetic=0
DISPOSITION:captions=0
DISPOSITION:descriptions=0
DISPOSITION:metadata=0
DISPOSITION:dependent=0
DISPOSITION:still_image=0
DISPOSITION:multilayer=0
[/STREAM]
[FORMAT]
filename=C:\Users\gupta\AppData\Local\Temp\opencode\w337_mlv\fixtures\rtci_year_10000.mlv
nb_streams=1
nb_programs=0
nb_stream_groups=0
format_name=mlv
format_long_name=Magic Lantern Video (MLV)
start_time=0.000000
duration=0.033333
size=428
bit_rate=102721
probe_score=100
TAG:guid=0x1122334455667788
[/FORMAT]
[stderr]
[mlv @ 000001e497263340] Opening 'C:\Users\gupta\AppData\Local\Temp\opencode\w337_mlv\fixtures\rtci_year_10000.m00' for reading
Input #0, mlv, from 'C:\Users\gupta\AppData\Local\Temp\opencode\w337_mlv\fixtures\rtci_year_10000.mlv':
  Metadata:
    guid            : 0x1122334455667788
  Duration: 00:00:00.03, start: 0.000000, bitrate: 102 kb/s
  Stream #0:0: Video: rawvideo (BIT[16] / 0x10544942), bayer_rggb16le, 8x8, 30 tbr, 30 tbn
[rc=0]
"#;

const TRUNC_BLOCK_HEX: &str = "4d4c56493400000076322e3000000000887766554433221100000100000000000100000002000000000000001e0000000100000052415749b40000000000000000000000080008000100000000000000000000000000000000000000000000001000000000000000ffff00000000000000000000000000000000000000000000000000000000000000000000000000000000000000010102000000000100000000000000000000000100000000000000000000000000000000000000010000000000000000000000000000000000000000000000000000000100000000000000000000000000000056494446a000000000000000000000000000000000000000000000000000000005101b26313c47525d68737e89949faab5c0cbd6e1ecf7020d18232e39444f5a65707b86919ca7b2bdc8d3dee9f4ff0a15202b36414c57626d78838e99a4afbac5d0dbe6f1fc07121d28333e49545f6a75808b96a1acb7c2cdd8e3eef9040f1a25303b46515c67727d88939ea9b4bfcad5e0ebf6010c17222d38434e59646f7a56494446a000000000000000000000000100000000000000000000000000000005101b26313c47525d68737e89949faab5c0cbd6e1ecf7020d18232e";

const TRUNC_BLOCK_REF: &str = r#"[PACKET]
codec_type=video
stream_index=0
pts=0
pts_time=0.000000
dts=0
dts_time=0.000000
duration=1
duration_time=0.033333
size=128
pos=264
flags=K__
data_hash=MD5:c8691034ea5338846e917a9700db3309
[/PACKET]
[PACKET]
codec_type=video
stream_index=0
pts=1
pts_time=0.033333
dts=1
dts_time=0.033333
duration=1
duration_time=0.033333
size=28
pos=424
flags=K_C
data_hash=MD5:1b306a0450744049eb23a793bf868160
[/PACKET]
[STREAM]
index=0
codec_name=rawvideo
codec_long_name=raw video
profile=unknown
level=-99
codec_type=video
codec_tag_string=BIT[16]
codec_tag=0x10544942
width=8
height=8
coded_width=8
coded_height=8
has_b_frames=0
sample_aspect_ratio=N/A
display_aspect_ratio=N/A
pix_fmt=bayer_rggb16le
color_range=unknown
color_space=unknown
color_transfer=unknown
color_primaries=unknown
chroma_location=unspecified
field_order=unknown
id=N/A
r_frame_rate=30/1
avg_frame_rate=0/0
time_base=1/30
start_pts=0
start_time=0.000000
duration_ts=2
duration=0.066667
bit_rate=N/A
max_bit_rate=N/A
bits_per_raw_sample=N/A
nb_frames=2
nb_read_frames=N/A
nb_read_packets=2
DISPOSITION:default=0
DISPOSITION:dub=0
DISPOSITION:original=0
DISPOSITION:comment=0
DISPOSITION:lyrics=0
DISPOSITION:karaoke=0
DISPOSITION:forced=0
DISPOSITION:hearing_impaired=0
DISPOSITION:visual_impaired=0
DISPOSITION:clean_effects=0
DISPOSITION:attached_pic=0
DISPOSITION:timed_thumbnails=0
DISPOSITION:non_diegetic=0
DISPOSITION:captions=0
DISPOSITION:descriptions=0
DISPOSITION:metadata=0
DISPOSITION:dependent=0
DISPOSITION:still_image=0
DISPOSITION:multilayer=0
[/STREAM]
[FORMAT]
filename=C:\Users\gupta\AppData\Local\Temp\opencode\w337_mlv\fixtures\trunc_block.mlv
nb_streams=1
nb_programs=0
nb_stream_groups=0
format_name=mlv
format_long_name=Magic Lantern Video (MLV)
start_time=0.000000
duration=0.066667
size=452
bit_rate=54239
probe_score=100
TAG:guid=0x1122334455667788
[/FORMAT]
[stderr]
[mlv @ 0000016448943000] Opening 'C:\Users\gupta\AppData\Local\Temp\opencode\w337_mlv\fixtures\trunc_block.m00' for reading
Input #0, mlv, from 'C:\Users\gupta\AppData\Local\Temp\opencode\w337_mlv\fixtures\trunc_block.mlv':
  Metadata:
    guid            : 0x1122334455667788
  Duration: 00:00:00.07, start: 0.000000, bitrate: 54 kb/s
  Stream #0:0: Video: rawvideo (BIT[16] / 0x10544942), bayer_rggb16le, 8x8, 30 tbr, 30 tbn
[mlv @ 0000016448943000] Packet corrupt (stream = 0, dts = NOPTS).
[rc=0]
"#;

const BAD_HEADER_HEX: &str = "4d4c56493300000076322e3000000000887766554433221100000100000000000100000001000000000000001e00000001000000";

const BAD_HEADER_REF: &str = r#"[stderr]
C:\Users\gupta\AppData\Local\Temp\opencode\w337_mlv\fixtures\bad_header.mlv: Invalid data found when processing input
[rc=1]
"#;

const NO_INDEX_HEX: &str = "4d4c56493400000076322e3000000000887766554433221100000100000000000100000001000000000000001e0000000100000052415749b40000000000000000000000080008000100000000000000000000000000000000000000000000001000000000000000ffff000000000000000000000000000000000000000000000000000000000000000000000000000000000000000101020000000001000000000000000000000001000000000000000000000000000000000000000100000000000000000000000000000000000000000000000000000001000000000000000000000000000000";

const NO_INDEX_REF: &str = r#"[stderr]
[mlv @ 000001fb2d642c40] Opening 'C:\Users\gupta\AppData\Local\Temp\opencode\w337_mlv\fixtures\no_index.m00' for reading
[mlv @ 000001fb2d642c40] no index entries found
C:\Users\gupta\AppData\Local\Temp\opencode\w337_mlv\fixtures\no_index.mlv: Invalid data found when processing input
[rc=1]
"#;

const BAD_BITS_HEX: &str = "4d4c56493400000076322e3000000000887766554433221100000100000000000100000001000000000000001e0000000100000052415749b4000000000000000000000008000800010000000000000000000000000000000000000000000000ffffff7f00000000ffff00000000000000000000000000000000000000000000000000000000000000000000000000000000000000010102000000000100000000000000000000000100000000000000000000000000000000000000010000000000000000000000000000000000000000000000000000000100000000000000000000000000000056494446a000000000000000000000000000000000000000000000000000000005101b26313c47525d68737e89949faab5c0cbd6e1ecf7020d18232e39444f5a65707b86919ca7b2bdc8d3dee9f4ff0a15202b36414c57626d78838e99a4afbac5d0dbe6f1fc07121d28333e49545f6a75808b96a1acb7c2cdd8e3eef9040f1a25303b46515c67727d88939ea9b4bfcad5e0ebf6010c17222d38434e59646f7a";

const BAD_BITS_REF: &str = r#"[stderr]
[mlv @ 00000299fc933180] invalid bits_per_coded_sample 2147483647 (size: 8x8)
C:\Users\gupta\AppData\Local\Temp\opencode\w337_mlv\fixtures\bad_bits.mlv: Invalid data found when processing input
[rc=1]
"#;

const BAD_DIMS_HEX: &str = "4d4c56493400000076322e3000000000887766554433221100000100000000000100000001000000000000001e0000000100000052415749b40000000000000000000000000008000100000000000000000000000000000000000000000000001000000000000000ffff00000000000000000000000000000000000000000000000000000000000000000000000000000000000000010102000000000100000000000000000000000100000000000000000000000000000000000000010000000000000000000000000000000000000000000000000000000100000000000000000000000000000056494446a000000000000000000000000000000000000000000000000000000005101b26313c47525d68737e89949faab5c0cbd6e1ecf7020d18232e39444f5a65707b86919ca7b2bdc8d3dee9f4ff0a15202b36414c57626d78838e99a4afbac5d0dbe6f1fc07121d28333e49545f6a75808b96a1acb7c2cdd8e3eef9040f1a25303b46515c67727d88939ea9b4bfcad5e0ebf6010c17222d38434e59646f7a";

const BAD_DIMS_REF: &str = r#"[stderr]
[mlv @ 000001c5c49c3880] [IMGUTILS @ 00000099d69ff390] Picture size 0x8 is invalid
C:\Users\gupta\AppData\Local\Temp\opencode\w337_mlv\fixtures\bad_dims.mlv: Invalid argument
[rc=1]
"#;

const WAVI_BAD_RATE_HEX: &str = "4d4c56493400000076322e30000000008877665544332211000001000000000000000100000000000100000001000000010000005741564920000000000000000000000001000200000000000000000000001000415544461c00000000000000000000000000000000000000070a0d10";

const WAVI_BAD_RATE_REF: &str = r#"[stderr]
Ignoring attempt to set invalid timebase 1/0 for st:0
[mlv @ 0000022cc4d86480] Invalid sample rate: 0
C:\Users\gupta\AppData\Local\Temp\opencode\w337_mlv\fixtures\wavi_bad_rate.mlv: Invalid data found when processing input
[rc=1]
"#;

const VERS_HUGE_HEX: &str = "4d4c56493400000076322e3000000000887766554433221100000100000000000100000001000000000000001e0000000100000052415749b40000000000000000000000080008000100000000000000000000000000000000000000000000001000000000000000ffff00000000000000000000000000000000000000000000000000000000000000000000000000000000000000010102000000000100000000000000000000000100000000000000000000000000000000000000010000000000000000000000000000000000000000000000000000000100000000000000000000000000000056455253170000000000000000000000f0ffffff61626356494446a000000000000000000000000000000000000000000000000000000005101b26313c47525d68737e89949faab5c0cbd6e1ecf7020d18232e39444f5a65707b86919ca7b2bdc8d3dee9f4ff0a15202b36414c57626d78838e99a4afbac5d0dbe6f1fc07121d28333e49545f6a75808b96a1acb7c2cdd8e3eef9040f1a25303b46515c67727d88939ea9b4bfcad5e0ebf6010c17222d38434e59646f7a";

const VERS_HUGE_REF: &str = r#"[stderr]
[mlv @ 000001c2c39d3900] Opening 'C:\Users\gupta\AppData\Local\Temp\opencode\w337_mlv\fixtures\vers_huge.m00' for reading
[mlv @ 000001c2c39d3900] no index entries found
C:\Users\gupta\AppData\Local\Temp\opencode\w337_mlv\fixtures\vers_huge.mlv: Invalid data found when processing input
[rc=1]
"#;

const PROBE_BAD_MAGIC_HEX: &str = "585858583400000076322e3000000000";

const PROBE_BAD_MAGIC_REF: &str = r#"[FORMAT]
filename=C:\Users\gupta\AppData\Local\Temp\opencode\w337_mlv\fixtures\probe_bad_magic.mlv
nb_streams=0
nb_programs=0
nb_stream_groups=0
format_name=mlv
format_long_name=Magic Lantern Video (MLV)
start_time=N/A
duration=N/A
size=16
bit_rate=N/A
probe_score=0
TAG:guid=0x0
[/FORMAT]
[stderr]
[mlv @ 000001da4b372d00] Opening 'C:\Users\gupta\AppData\Local\Temp\opencode\w337_mlv\fixtures\probe_bad_magic.m00' for reading
Input #0, mlv, from 'C:\Users\gupta\AppData\Local\Temp\opencode\w337_mlv\fixtures\probe_bad_magic.mlv':
  Metadata:
    guid            : 0x0
  Duration: N/A, bitrate: N/A
[rc=0]
"#;

const PROBE_BAD_VERSION_HEX: &str = "4d4c56493400000076312e3000000000";

const PROBE_BAD_VERSION_REF: &str = r#"[FORMAT]
filename=C:\Users\gupta\AppData\Local\Temp\opencode\w337_mlv\fixtures\probe_bad_version.mlv
nb_streams=0
nb_programs=0
nb_stream_groups=0
format_name=mlv
format_long_name=Magic Lantern Video (MLV)
start_time=N/A
duration=N/A
size=16
bit_rate=N/A
probe_score=0
TAG:guid=0x0
[/FORMAT]
[stderr]
[mlv @ 00000227463945c0] Opening 'C:\Users\gupta\AppData\Local\Temp\opencode\w337_mlv\fixtures\probe_bad_version.m00' for reading
Input #0, mlv, from 'C:\Users\gupta\AppData\Local\Temp\opencode\w337_mlv\fixtures\probe_bad_version.mlv':
  Metadata:
    guid            : 0x0
  Duration: N/A, bitrate: N/A
[rc=0]
"#;

const PROBE_SMALL_SIZE_HEX: &str = "4d4c56492800000076322e3000000000";

const PROBE_SMALL_SIZE_REF: &str = r#"[stderr]
C:\Users\gupta\AppData\Local\Temp\opencode\w337_mlv\fixtures\probe_small_size.mlv: Invalid data found when processing input
[rc=1]
"#;
