//! Differential oracle tests against FFmpeg 9.1 (Gyan full build) for the
//! ifv (IFV CCTV DVR) demuxer ported from release/9.1 `libavformat/ifv.c`.
//!
//! Fixture bytes are embedded as hex under `tests/ifv`; the matching
//! `*.ffprobe.txt` files are real ffprobe 9.1 output captured at dev time by
//! `tests/ifv/gen_fixtures.py` (`ffprobe -show_format -show_streams
//! -show_packets -show_data_hash md5 -fflags noparse`, so the packet list is
//! the demuxer's raw output rather than the H.264 parser's). Every fixture is
//! demuxed by the Rust port and compared field by field against that
//! reference: stream fields, packet list, packet positions, flags and
//! payload md5.
//!
//! What the demuxer owns vs. what demux.c adds:
//! * ifv sets `pts`/`pos` itself (compared exactly); `dts` is filled
//!   downstream as `pts` and packet duration is computed downstream, so the
//!   Rust packet keeps the AVPacket defaults there.
//! * The continuation block (still-recording DVR) makes C `read_packet`
//!   return 0 without a packet; `ff_read_packet()` emits that as an empty
//!   packet, so the references contain one `pts=N/A size=0` packet per
//!   continuation block and the port returns `Ok(AVPacket::new(&[]))`.
//! * `r_frame_rate`, `avg_frame_rate` and the audio stream `start_time` are
//!   produced by `avformat_find_stream_info()`, not by the demuxer; the
//!   references keep them for the record and the Rust streams assert the
//!   demuxer's untouched defaults.
//! * The H.264 payloads are Annex-B start code + one slice NAL + filler:
//!   find_stream_info's extract_extradata BSF needs a start code (it fails
//!   with "No start code is found" otherwise) but the filler is not a
//!   decodable slice, so the header-signaled 640x360 survives.
//!
//! There is no IFV muxer in FFmpeg 9.1, so there is no byte-identical mux
//! check.

use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_H264, AV_CODEC_ID_PCM_S16LE, AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_VIDEO,
};
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_formats_raw::ifv::{probe_bytes, IfvDemuxer, IFV_MAGIC};
use rustmpeg_util::hashes::AvMd5;
use rustmpeg_util::{AV_NOPTS_VALUE, AVERROR_EOF, AVRational, pkt_flag};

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

fn parse_rational(s: &str) -> AVRational {
    let (n, d) = s.split_once('/').unwrap_or_else(|| panic!("rational {s}"));
    AVRational::new(n.parse().unwrap(), d.parse().unwrap())
}

fn codec_id_from_name(name: &str) -> i32 {
    match name {
        "h264" => AV_CODEC_ID_H264,
        "pcm_s16le" => AV_CODEC_ID_PCM_S16LE,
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
    /// ffprobe was invoked with `-f`, so `probe_score` is 0 in the reference
    /// and not comparable with the read_probe result.
    forced: bool,
    /// read_header error (None = the header parses).
    header_error: Option<i32>,
    /// Error of the first read_packet after the last returned packet.
    end: i32,
    /// ffprobe's exit code (find_stream_info can fail after a good header).
    reference_rc: i32,
}

/// One demuxer fixture: embedded input + captured ffprobe reference, every
/// demuxer-owned field cross-checked.
fn run_fixtures(
    fixtures: &[Fixture],
    make: fn() -> Box<dyn InputFormat>,
    format_name: &str,
    format_long_name: &str,
    verify_streams: fn(&str, &AVFormatContext, &Reference),
    demuxer_sets_pts: bool,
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
        if !f.forced && f.probe > 0 {
            if let Some(score) = r.format_field("probe_score") {
                assert_eq!(
                    score.parse::<i32>().unwrap(),
                    f.probe,
                    "{}: ffprobe probe score",
                    f.name
                );
            }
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

        assert_eq!(packets.len(), r.packets.len(), "{}: packet count", f.name);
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
            // intra-only codecs, so only check the demuxer's direction: a
            // demuxer KEY must be visible in ffprobe.
            if p.flags & pkt_flag::KEY != 0 {
                assert!(
                    rp.flags.contains('K'),
                    "{}: pkt {idx} demuxer key flag missing in ffprobe ({})",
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
            assert_eq!(p.dts, AV_NOPTS_VALUE, "{}: pkt {idx} dts default", f.name);
            assert_eq!(p.duration, 0, "{}: pkt {idx} duration default", f.name);
            assert_eq!(
                p.flags & !(pkt_flag::KEY | pkt_flag::CORRUPT),
                0,
                "{}: pkt {idx} only KEY/CORRUPT can be set",
                f.name
            );
            if demuxer_sets_pts {
                // ffprobe prints N/A for the empty continuation packet.
                match rp.pts {
                    Some(pts) => assert_eq!(p.pts, pts, "{}: pkt {idx} pts", f.name),
                    None => assert_eq!(
                        p.pts,
                        AV_NOPTS_VALUE,
                        "{}: pkt {idx} pts (ffprobe N/A)",
                        f.name
                    ),
                }
            } else {
                assert_eq!(p.pts, AV_NOPTS_VALUE, "{}: pkt {idx} pts default", f.name);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// ifv
// ---------------------------------------------------------------------------

const IFV_FIXTURES: &[Fixture] = &[
    Fixture {
        name: "video_basic",
        input: "tests/ifv/video_basic.ifv.hex",
        reference: "tests/ifv/video_basic.ifv.ffprobe.txt",
        probe: 100,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        reference_rc: 0,
    },
    Fixture {
        name: "audio_basic",
        input: "tests/ifv/audio_basic.ifv.hex",
        reference: "tests/ifv/audio_basic.ifv.ffprobe.txt",
        probe: 100,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        reference_rc: 0,
    },
    Fixture {
        name: "video_chunked",
        input: "tests/ifv/video_chunked.ifv.hex",
        reference: "tests/ifv/video_chunked.ifv.ffprobe.txt",
        probe: 100,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        reference_rc: 0,
    },
    Fixture {
        name: "audio_chunked",
        input: "tests/ifv/audio_chunked.ifv.hex",
        reference: "tests/ifv/audio_chunked.ifv.ffprobe.txt",
        probe: 100,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        reference_rc: 0,
    },
    Fixture {
        name: "trunc_index",
        input: "tests/ifv/trunc_index.ifv.hex",
        reference: "tests/ifv/trunc_index.ifv.ffprobe.txt",
        probe: 100,
        forced: false,
        header_error: Some(AVERROR_EOF),
        end: 0,
        reference_rc: 1,
    },
    Fixture {
        name: "bad_vid_magic",
        input: "tests/ifv/bad_vid_magic.ifv.hex",
        reference: "tests/ifv/bad_vid_magic.ifv.ffprobe.txt",
        probe: 100,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        reference_rc: 0,
    },
    Fixture {
        name: "bad_aud_magic",
        input: "tests/ifv/bad_aud_magic.ifv.hex",
        reference: "tests/ifv/bad_aud_magic.ifv.ffprobe.txt",
        probe: 100,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        reference_rc: 0,
    },
    Fixture {
        name: "zero_frames",
        input: "tests/ifv/zero_frames.ifv.hex",
        reference: "tests/ifv/zero_frames.ifv.ffprobe.txt",
        probe: 100,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        reference_rc: 0,
    },
    Fixture {
        name: "short_header",
        input: "tests/ifv/short_header.ifv.hex",
        reference: "tests/ifv/short_header.ifv.ffprobe.txt",
        probe: 100,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        reference_rc: 0,
    },
];

fn metadata_get(ctx: &AVFormatContext, key: &str) -> Option<String> {
    rustmpeg_util::opt::av_dict_get(ctx.metadata.as_ref(), key, None, 0)
        .and_then(|e| e.value.clone())
}

fn verify_ifv_streams(name: &str, ctx: &AVFormatContext, r: &Reference) {
    assert_eq!(ctx.streams.len(), r.streams.len(), "{name}: stream count");
    let want_audio = ctx.streams.len() == 2;

    // Video stream (always present).
    let st = &ctx.streams[0];
    assert_eq!(st.id, 0, "{name}: video stream id");
    assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_VIDEO, "{name}: video type");
    assert_eq!(
        st.codecpar.codec_id,
        codec_id_from_name(r.stream_field(0, "codec_name").unwrap()),
        "{name}: video id"
    );
    assert_eq!(st.time_base, AVRational::new(1, 1000), "{name}: video tb");
    assert_eq!(st.pts_wrap_bits, 32, "{name}: video wrap bits");
    assert_eq!(st.start_time, 0, "{name}: video start");
    assert_eq!(st.duration, AV_NOPTS_VALUE, "{name}: video duration");
    assert_eq!(st.codecpar.codec_tag, 0, "{name}: video codec tag");
    assert!(st.codecpar.extradata.is_empty(), "{name}: video extradata");
    assert_eq!(
        r.stream_field(0, "codec_name"),
        Some("h264"),
        "{name}: ffprobe video codec"
    );
    if let Some(w) = r.stream_field_i64(0, "width") {
        assert_eq!(i64::from(st.codecpar.width), w, "{name}: video width");
    }
    if let Some(h) = r.stream_field_i64(0, "height") {
        assert_eq!(i64::from(st.codecpar.height), h, "{name}: video height");
    }
    assert_eq!(
        parse_rational(r.stream_field(0, "time_base").unwrap()),
        st.time_base,
        "{name}: ffprobe video tb"
    );

    // Audio stream (only when the header signaled GRAW).
    if want_audio {
        let st = &ctx.streams[1];
        assert_eq!(st.id, 1, "{name}: audio stream id");
        assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_AUDIO, "{name}: audio type");
        assert_eq!(
            st.codecpar.codec_id,
            codec_id_from_name(r.stream_field(1, "codec_name").unwrap()),
            "{name}: audio id"
        );
        assert_eq!(st.time_base, AVRational::new(1, 1000), "{name}: audio tb");
        assert_eq!(st.pts_wrap_bits, 32, "{name}: audio wrap bits");
        // find_stream_info fills start_time from the first packet; the
        // demuxer leaves it NOPTS.
        assert_eq!(st.start_time, AV_NOPTS_VALUE, "{name}: audio start");
        assert_eq!(st.duration, AV_NOPTS_VALUE, "{name}: audio duration");
        assert_eq!(st.codecpar.codec_tag, 0, "{name}: audio codec tag");
        assert!(st.codecpar.extradata.is_empty(), "{name}: audio extradata");
        assert_eq!(
            r.stream_field(1, "codec_name"),
            Some("pcm_s16le"),
            "{name}: ffprobe audio codec"
        );
        if let Some(sr) = r.stream_field_i64(1, "sample_rate") {
            assert_eq!(i64::from(st.codecpar.sample_rate), sr, "{name}: audio rate");
        }
        assert_eq!(st.codecpar.ch_layout.mask, 0x4, "{name}: audio layout");
        assert_eq!(st.codecpar.ch_layout.nb_channels, 1, "{name}: audio channels");
        assert_eq!(
            parse_rational(r.stream_field(1, "time_base").unwrap()),
            st.time_base,
            "{name}: ffprobe audio tb"
        );
    }

    // ff_dict_set_timestamp(&s->metadata, "creation_time", seconds * 1e6)
    let creation = metadata_get(ctx, "creation_time");
    assert_eq!(
        creation.as_deref(),
        r.format_field("TAG:creation_time"),
        "{name}: creation_time"
    );
}

#[test]
fn oracle_ifv_demux() {
    run_fixtures(
        IFV_FIXTURES,
        || Box::new(IfvDemuxer::new()),
        "ifv",
        "IFV CCTV DVR",
        verify_ifv_streams,
        true,
    );
}

// ---------------------------------------------------------------------------
// Probe heuristics
// ---------------------------------------------------------------------------

#[test]
fn ifv_probe_heuristics() {
    let probe = |data: &[u8]| probe_bytes(data);
    assert_eq!(probe(&[]), 0);
    assert_eq!(probe(&[0u8; 16]), 0);
    assert_eq!(probe(&IFV_MAGIC[..16]), 0);
    assert_eq!(probe(IFV_MAGIC), 100);
    // trailing bytes do not matter (memcmp only reads 17 bytes)
    let mut long = IFV_MAGIC.to_vec();
    long.extend_from_slice(b"junk");
    assert_eq!(probe(&long), 100);
    // one flipped magic byte
    let mut bad = IFV_MAGIC.to_vec();
    bad[3] ^= 0xff;
    assert_eq!(probe(&bad), 0);
    // the zero at magic index 10 does not let a short buffer match: the
    // following byte is non-zero
    assert_eq!(probe(&IFV_MAGIC[..11]), 0);
}

// ---------------------------------------------------------------------------
// read_seek (synthetic, no ffprobe reference)
// ---------------------------------------------------------------------------

fn put16(v: &mut [u8], off: usize, x: u16) {
    v[off..off + 2].copy_from_slice(&x.to_le_bytes());
}
fn put32(v: &mut [u8], off: usize, x: u32) {
    v[off..off + 4].copy_from_slice(&x.to_le_bytes());
}

/// Minimal video-only IFV with `n` frames 40 ms apart.
fn seek_ifv(n: u32) -> Vec<u8> {
    let mut v = vec![0u8; 0x200 + n as usize * 4];
    v[..17].copy_from_slice(IFV_MAGIC);
    put32(&mut v, 0x34, 1_700_000_000);
    put16(&mut v, 0x5c, 640);
    put16(&mut v, 0x5e, 360);
    v[0x68..0x6c].copy_from_slice(b"H264");
    v[0x9c..0xa0].copy_from_slice(b"PCMU");
    put32(&mut v, 0xe4, n);
    let mut pos = 0x200u32;
    for i in 0..n as usize {
        let off = 0xf8 + i * 28;
        put32(&mut v, off, pos);
        put32(&mut v, off + 4, 4);
        put32(&mut v, off + 16, (i * 40) as u32);
        pos += 4;
    }
    for i in 0..n as usize {
        v[0x200 + i * 4..0x204 + i * 4].copy_from_slice(&[i as u8; 4]);
    }
    v
}

fn demux_one(demux: &mut IfvDemuxer, ctx: &mut AVFormatContext, io: &mut MemoryIo) -> Option<i64> {
    match demux.read_packet(ctx, io) {
        Ok(p) => Some(p.pts),
        Err(_) => None,
    }
}

#[test]
fn ifv_read_seek() {
    let data = seek_ifv(4);
    let mut ctx = AVFormatContext::new("seek.ifv");
    let mut io = MemoryIo::from_slice(&data);
    let mut demux = IfvDemuxer::new();
    demux.read_header(&mut ctx, &mut io).unwrap();

    // seek to 40: the first entry with ts >= 40
    demux.read_seek(&mut ctx, &mut io, 40, false).unwrap();
    assert_eq!(demux_one(&mut demux, &mut ctx, &mut io), Some(40));
    // seek to 0
    demux.read_seek(&mut ctx, &mut io, 0, false).unwrap();
    assert_eq!(demux_one(&mut demux, &mut ctx, &mut io), Some(0));
    // seek past the end: index < 0 -> next = total - 1 (last frame)
    demux.read_seek(&mut ctx, &mut io, 1000, false).unwrap();
    assert_eq!(demux_one(&mut demux, &mut ctx, &mut io), Some(120));
    // seek to 41: the first entry with ts >= 41 is 80
    demux.read_seek(&mut ctx, &mut io, 41, false).unwrap();
    assert_eq!(demux_one(&mut demux, &mut ctx, &mut io), Some(80));
}

#[test]
fn ifv_read_seek_audio() {
    // 2 video (ts 0/80) + 2 audio (ts 40/120) frames.
    let mut v = vec![0u8; 0x14a10];
    v[..17].copy_from_slice(IFV_MAGIC);
    put32(&mut v, 0x34, 1_700_000_000);
    put16(&mut v, 0x5c, 640);
    put16(&mut v, 0x5e, 360);
    v[0x68..0x6c].copy_from_slice(b"H264");
    put32(&mut v, 0x98, 48000);
    v[0x9c..0xa0].copy_from_slice(b"GRAW");
    put32(&mut v, 0xe4, 2);
    put32(&mut v, 0xe8, 2);
    let vidx = [(0x14a00u32, 4u32, 0u32), (0x14a08, 4, 80)];
    for (i, (pos, size, ts)) in vidx.iter().enumerate() {
        let off = 0xf8 + i * 28;
        put32(&mut v, off, *pos);
        put32(&mut v, off + 4, *size);
        put32(&mut v, off + 16, *ts);
    }
    let aidx = [(0x14a04u32, 4u32, 40u32), (0x14a0c, 4, 120)];
    for (i, (pos, size, ts)) in aidx.iter().enumerate() {
        let off = 0x14918 + i * 24;
        put32(&mut v, off, *pos);
        put32(&mut v, off + 4, *size);
        put32(&mut v, off + 16, *ts);
    }
    for (i, b) in [0u8, 1, 2, 3].iter().enumerate() {
        v[0x14a00 + i * 4..0x14a04 + i * 4].copy_from_slice(&[*b; 4]);
    }

    let mut ctx = AVFormatContext::new("seek.ifv");
    let mut io = MemoryIo::from_slice(&v);
    let mut demux = IfvDemuxer::new();
    demux.read_header(&mut ctx, &mut io).unwrap();

    // seek to 100: video has no entry >= 100 -> both counters go to total-1,
    // so the next packet is the last video frame (ts 80).
    demux.read_seek(&mut ctx, &mut io, 100, false).unwrap();
    let p = demux.read_packet(&mut ctx, &mut io).unwrap();
    assert_eq!(p.pts, 80);
    assert_eq!(p.stream_index, 0);
    // seek to 40: video entry 0 (ts 0 < 40 -> index 1? no: first >= 40 is 80),
    // audio entry 0 (ts 40). Audio wins (40 < 80).
    demux.read_seek(&mut ctx, &mut io, 40, false).unwrap();
    let p = demux.read_packet(&mut ctx, &mut io).unwrap();
    assert_eq!(p.pts, 40);
    assert_eq!(p.stream_index, 1);
}
