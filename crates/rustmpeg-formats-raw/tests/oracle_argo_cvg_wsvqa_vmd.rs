//! Differential oracle tests against FFmpeg 9.1 (Gyan full build) for three
//! small libavformat ports: Argonaut Games CVG (demuxer + muxer), Westwood
//! Studios VQA and Sierra VMD.
//!
//! Fixture bytes are embedded as hex under `tests/argo_cvg`, `tests/wsvqa`
//! and `tests/sierravmd`; the matching `*.ffprobe.txt` files are real
//! ffprobe 9.1 output (`-show_format -show_streams -show_packets`, see each
//! directory's `gen_fixtures.py`). The argo_cvg muxer expectations are the
//! system ffmpeg 9.1 muxer's output for the same packets and must match
//! byte for byte.
//!
//! What each port owns vs. what demux.c adds:
//! * argo_cvg: stream parameters/time base/start/duration/nb_frames and the
//!   packet pts/duration/size/pos (the CORRUPT flag from a short
//!   `av_get_packet` read is cleared). dts and the KEY flag are demux.c's.
//! * wsvqa: the video stream in read_header, the audio stream lazily, the
//!   SND1/SND2/VQFR packet durations and the VQFL prepend. pts/dts and the
//!   KEY flag are demux.c's.
//! * vmd: both streams, the PTS of every dispatch entry and the packet
//!   record prefix. dts/duration/flags are demux.c's.

use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_ADPCM_IMA_WS, AV_CODEC_ID_ADPCM_PSX, AV_CODEC_ID_INDEO3, AV_CODEC_ID_PCM_S16LE,
    AV_CODEC_ID_PCM_U8, AV_CODEC_ID_VMDAUDIO, AV_CODEC_ID_VMDVIDEO, AV_CODEC_ID_WESTWOOD_SND1,
    AV_CODEC_ID_WS_VQA, AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_SUBTITLE, AVMEDIA_TYPE_VIDEO,
};
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_formats_raw::argo_cvg::{ArgoCvgDemuxer, ArgoCvgMuxer, probe_with_filename};
use rustmpeg_formats_raw::{VmdDemuxer, WsvqaDemuxer};
use rustmpeg_util::{
    AV_NOPTS_VALUE, AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational, pkt_flag,
};

fn load_hex(path: &str) -> Vec<u8> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let mut out = Vec::new();
    for tok in text.split_whitespace() {
        out.push(u8::from_str_radix(tok, 16).unwrap_or_else(|e| panic!("{path}: {tok}: {e}")));
    }
    out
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
}

impl RefPacket {
    fn key(&self) -> bool {
        self.flags.contains('K')
    }

    fn corrupt(&self) -> bool {
        self.flags.contains('C')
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
            _ => {
                if let Some(v) = line.strip_prefix("[rc=") {
                    r.rc = v.trim_end_matches(']').parse().unwrap();
                    continue;
                }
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

    fn format_field(&self, key: &str) -> Option<&str> {
        self.format
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    }

    fn time_base(&self, idx: usize) -> AVRational {
        let tb = self.stream_field(idx, "time_base").unwrap();
        let (n, d) = tb.split_once('/').unwrap();
        AVRational::new(n.parse().unwrap(), d.parse().unwrap())
    }

    fn codec_tag(&self, idx: usize) -> u32 {
        let tag = self.stream_field(idx, "codec_tag").unwrap();
        u32::from_str_radix(tag.trim_start_matches("0x"), 16).unwrap()
    }

    fn probe_score(&self, expected: i32) {
        if let Some(score) = self.format_field("probe_score") {
            assert_eq!(score.parse::<i32>().unwrap(), expected, "probe score");
        }
    }
}

fn codec_type_from(name: &str) -> i32 {
    match name {
        "audio" => AVMEDIA_TYPE_AUDIO,
        "video" => AVMEDIA_TYPE_VIDEO,
        "subtitle" => AVMEDIA_TYPE_SUBTITLE,
        other => panic!("unmapped codec type {other}"),
    }
}

// ---------------------------------------------------------------------------
// Demuxer harness
// ---------------------------------------------------------------------------

/// Result of draining a demuxer: header context, demuxer packets, end error.
struct Demuxed {
    ctx: AVFormatContext,
    packets: Vec<AVPacket>,
    end: i32,
}

/// probe + read_header + read_packet loop. A zero-size packet is treated as
/// end of stream, exactly like `ff_read_packet` in demux.c.
fn demux_all(
    label: &str,
    demux: &mut dyn InputFormat,
    data: &[u8],
    url: &str,
    probe: i32,
    header_error: Option<i32>,
) -> Option<Demuxed> {
    assert_eq!(demux.probe(data), probe, "{label}: probe");
    let mut ctx = AVFormatContext::new(url);
    let mut io = MemoryIo::from_slice(data);
    if let Err(e) = demux.read_header(&mut ctx, &mut io) {
        assert_eq!(Some(e), header_error, "{label}: header error");
        return None;
    }
    assert_eq!(header_error, None, "{label}: unexpected header success");
    let mut packets = Vec::new();
    let end = loop {
        match demux.read_packet(&mut ctx, &mut io) {
            Ok(p) if p.size() == 0 => break AVERROR_EOF,
            Ok(p) => packets.push(p),
            Err(e) => break e,
        }
    };
    Some(Demuxed { ctx, packets, end })
}

/// Packet fields every demuxer here owns: stream index, size and position.
fn assert_common_packet(label: &str, p: &AVPacket, rp: &RefPacket) {
    assert_eq!(p.stream_index, rp.stream_index, "{label}: stream index");
    assert_eq!(p.size(), rp.size, "{label}: size");
    match rp.pos {
        Some(pos) => assert_eq!(p.pos, pos, "{label}: pos"),
        None => assert_eq!(p.pos, -1, "{label}: pos (ffprobe N/A)"),
    }
}

/// Fields the demuxers never set: dts, and the KEY flag (demux.c adds it).
fn assert_left_to_demux(label: &str, p: &AVPacket, rp: &RefPacket) {
    assert_eq!(p.dts, AV_NOPTS_VALUE, "{label}: dts left to demux.c");
    assert_eq!(
        p.flags & pkt_flag::KEY,
        0,
        "{label}: key flag left to demux.c (ffprobe {:?})",
        rp.flags
    );
}

fn assert_no_streams_on_header_error(label: &str, r: &Reference) {
    assert!(r.streams.is_empty(), "{label}: no streams on header error");
}

// ---------------------------------------------------------------------------
// Argo CVG - demuxer
// ---------------------------------------------------------------------------

struct CvgFixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    url: &'static str,
    header_error: Option<i32>,
}

const CVG_FIXTURES: &[CvgFixture] = &[
    CvgFixture {
        name: "cvg_basic",
        input: "tests/argo_cvg/cvg_basic.cvg.hex",
        reference: "tests/argo_cvg/cvg_basic.cvg.ffprobe.txt",
        url: "cvg_basic.cvg",
        header_error: None,
    },
    CvgFixture {
        name: "cvg_loop",
        input: "tests/argo_cvg/cvg_loop.cvg.hex",
        reference: "tests/argo_cvg/cvg_loop.cvg.ffprobe.txt",
        url: "cvg_loop.cvg",
        header_error: None,
    },
    CvgFixture {
        name: "cvg_short_payload",
        input: "tests/argo_cvg/cvg_short_payload.cvg.hex",
        reference: "tests/argo_cvg/cvg_short_payload.cvg.ffprobe.txt",
        url: "cvg_short_payload.cvg",
        header_error: None,
    },
    CvgFixture {
        name: "cvg_blocks_eof",
        input: "tests/argo_cvg/cvg_blocks_eof.cvg.hex",
        reference: "tests/argo_cvg/cvg_blocks_eof.cvg.ffprobe.txt",
        url: "cvg_blocks_eof.cvg",
        header_error: None,
    },
    CvgFixture {
        name: "cvg_override",
        input: "tests/argo_cvg/cvg_override.cvg.hex",
        reference: "tests/argo_cvg/cvg_override.cvg.ffprobe.txt",
        url: "CRYS.CVG",
        header_error: None,
    },
    CvgFixture {
        name: "cvg_bad_size",
        input: "tests/argo_cvg/cvg_bad_size.cvg.hex",
        reference: "tests/argo_cvg/cvg_bad_size.cvg.ffprobe.txt",
        url: "cvg_bad_size.cvg",
        header_error: Some(AVERROR_INVALIDDATA),
    },
    CvgFixture {
        name: "cvg_truncated",
        input: "tests/argo_cvg/cvg_truncated.cvg.hex",
        reference: "tests/argo_cvg/cvg_truncated.cvg.ffprobe.txt",
        url: "cvg_truncated.cvg",
        header_error: Some(AVERROR_EOF),
    },
];

#[test]
fn oracle_argo_cvg_demux() {
    for f in CVG_FIXTURES {
        let data = load_hex(f.input);
        let r = parse_reference(f.reference);
        // The probe is filename based; the trait has no filename so it is 0.
        // The full C probe is exercised through probe_with_filename.
        let expect_probe = if f.name == "cvg_bad_size" { 0 } else { 26 };
        assert_eq!(
            probe_with_filename(&data, f.url),
            expect_probe,
            "{}: c probe",
            f.name
        );
        let Some(d) = demux_all(
            f.name,
            &mut ArgoCvgDemuxer::new(),
            &data,
            f.url,
            0,
            f.header_error,
        ) else {
            assert_no_streams_on_header_error(f.name, &r);
            continue;
        };

        assert_eq!(d.ctx.format_name, "argo_cvg", "{}: format name", f.name);
        assert_eq!(
            d.ctx.format_long_name, "Argonaut Games CVG",
            "{}: long name",
            f.name
        );
        assert_eq!(d.ctx.streams.len(), r.streams.len(), "{}: streams", f.name);
        let st = &d.ctx.streams[0];
        assert_eq!(
            st.codecpar.codec_type, AVMEDIA_TYPE_AUDIO,
            "{}: type",
            f.name
        );
        assert_eq!(
            st.codecpar.codec_id, AV_CODEC_ID_ADPCM_PSX,
            "{}: codec",
            f.name
        );
        assert_eq!(st.codecpar.codec_tag, r.codec_tag(0), "{}: tag", f.name);
        assert_eq!(
            st.codecpar.sample_rate,
            r.stream_i64(0, "sample_rate").unwrap() as i32,
            "{}: sample rate",
            f.name
        );
        assert_eq!(
            st.codecpar.ch_layout.nb_channels,
            r.stream_i64(0, "channels").unwrap() as i32,
            "{}: channels",
            f.name
        );
        assert_eq!(st.codecpar.ch_layout.mask, 0x4, "{}: mono mask", f.name);
        assert_eq!(
            r.stream_field(0, "channel_layout"),
            Some("mono"),
            "{}: oracle layout",
            f.name
        );
        assert_eq!(st.codecpar.bits_per_coded_sample, 4, "{}: bpcs", f.name);
        assert_eq!(st.codecpar.block_align, 16, "{}: block align", f.name);
        assert_eq!(
            st.codecpar.bit_rate,
            i64::from(st.codecpar.sample_rate) * 4,
            "{}: bit rate",
            f.name
        );
        assert_eq!(st.time_base, r.time_base(0), "{}: time base", f.name);
        assert_eq!(st.start_time, 0, "{}: start time", f.name);
        assert_eq!(
            st.start_time,
            r.stream_i64(0, "start_pts").unwrap(),
            "{}: oracle start",
            f.name
        );
        assert_eq!(
            st.duration,
            r.stream_i64(0, "duration_ts").unwrap(),
            "{}: duration",
            f.name
        );
        assert_eq!(
            st.nb_frames,
            r.stream_i64(0, "nb_frames").unwrap(),
            "{}: nb frames",
            f.name
        );
        // Stream metadata tags (AVDictionary ints).
        for key in ["loop", "reverb", "checksum"] {
            let want = r.stream_field(0, &format!("TAG:{key}")).unwrap();
            let got = st
                .metadata
                .iter()
                .find(|(k, _)| k == key)
                .map(|(_, v)| v.as_str())
                .unwrap();
            assert_eq!(got, want, "{}: tag {key}", f.name);
        }

        assert_eq!(d.packets.len(), r.packets.len(), "{}: packets", f.name);
        for (idx, (p, rp)) in d.packets.iter().zip(&r.packets).enumerate() {
            let label = format!("{} pkt {idx}", f.name);
            assert_common_packet(&label, p, rp);
            assert_eq!(
                p.data(),
                &data[p.pos as usize..p.pos as usize + p.size()],
                "{label}: payload at pos"
            );
            assert_eq!(p.pts, rp.pts.unwrap(), "{label}: pts");
            assert_eq!(p.duration, rp.duration.unwrap(), "{label}: duration");
            assert_eq!(p.flags & pkt_flag::CORRUPT, 0, "{label}: corrupt cleared");
            assert!(!rp.corrupt(), "{label}: oracle corrupt");
            assert_left_to_demux(&label, p, rp);
        }
        assert_eq!(d.end, AVERROR_EOF, "{}: end", f.name);
    }
}

// ---------------------------------------------------------------------------
// Argo CVG - muxer (byte identical to the system ffmpeg muxer)
// ---------------------------------------------------------------------------

/// Demux a CVG fixture and feed its packets to the muxer, returning the
/// finished file bytes.
fn mux_cvg(input_hex: &str, muxer: &mut ArgoCvgMuxer) -> Vec<u8> {
    let data = load_hex(input_hex);
    let mut demux = ArgoCvgDemuxer::new();
    let mut dctx = AVFormatContext::new("in.cvg");
    let mut io = MemoryIo::from_slice(&data);
    demux.read_header(&mut dctx, &mut io).unwrap();
    let mut packets = Vec::new();
    loop {
        match demux.read_packet(&mut dctx, &mut io) {
            Ok(p) if p.size() == 0 => break,
            Ok(p) => packets.push(p),
            Err(AVERROR_EOF) => break,
            Err(e) => panic!("demux error {e}"),
        }
    }

    let mut out = MemoryIo::new_writable();
    let mut mctx = AVFormatContext::new("out.cvg");
    mctx.streams = dctx.streams.clone();
    muxer.write_header(&mut mctx, &mut out).unwrap();
    for p in &packets {
        muxer.write_packet(&mut mctx, &mut out, p).unwrap();
    }
    muxer.write_trailer_seekable(&mut out).unwrap();
    out.into_bytes()
}

#[test]
fn argo_cvg_mux_byte_identical() {
    // Default options: loop=0, reverb=1.
    let encoded = mux_cvg("tests/argo_cvg/cvg_basic.cvg.hex", &mut ArgoCvgMuxer::new());
    assert_eq!(
        encoded,
        load_hex("tests/argo_cvg/cvg_basic.mux.cvg.hex"),
        "default mux output"
    );

    // loop=1, reverb=0.
    let mut muxer = ArgoCvgMuxer::new();
    muxer.loop_flag = true;
    muxer.reverb = false;
    let encoded = mux_cvg("tests/argo_cvg/cvg_loop.cvg.hex", &mut muxer);
    assert_eq!(
        encoded,
        load_hex("tests/argo_cvg/cvg_loop.mux.cvg.hex"),
        "loop/reverb mux output"
    );
}

#[test]
fn argo_cvg_mux_init_checks() {
    use rustmpeg_codec_core::codec_id::AVMEDIA_TYPE_AUDIO;
    use rustmpeg_codec_core::codec_par::ChannelLayout;

    let mut ctx = AVFormatContext::new("x.cvg");
    {
        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.codec_id = AV_CODEC_ID_ADPCM_PSX;
        st.codecpar.sample_rate = 22050;
        st.codecpar.block_align = 16;
        st.codecpar.ch_layout = ChannelLayout::from_mask(0x4);
    }
    let mut out = MemoryIo::new_writable();
    let mut muxer = ArgoCvgMuxer::new();
    muxer.write_header(&mut ctx, &mut out).unwrap();

    // Bad channel count.
    {
        let mut bad = AVFormatContext::new("x.cvg");
        let st = bad.new_stream();
        st.codecpar.ch_layout = ChannelLayout::from_mask(0x3);
        st.codecpar.block_align = 16;
        st.codecpar.sample_rate = 22050;
        assert_eq!(
            ArgoCvgMuxer::new().write_header(&mut bad, &mut MemoryIo::new_writable()),
            Err(-22)
        );
    }
    // Bad block align.
    {
        let mut bad = AVFormatContext::new("x.cvg");
        let st = bad.new_stream();
        st.codecpar.ch_layout = ChannelLayout::from_mask(0x4);
        st.codecpar.block_align = 8;
        st.codecpar.sample_rate = 22050;
        assert_eq!(
            ArgoCvgMuxer::new().write_header(&mut bad, &mut MemoryIo::new_writable()),
            Err(-22)
        );
    }
    // Rate check can be skipped.
    {
        let mut bad = AVFormatContext::new("x.cvg");
        let st = bad.new_stream();
        st.codecpar.ch_layout = ChannelLayout::from_mask(0x4);
        st.codecpar.block_align = 16;
        st.codecpar.sample_rate = 44100;
        assert_eq!(
            ArgoCvgMuxer::new().write_header(&mut bad, &mut MemoryIo::new_writable()),
            Err(-22)
        );
        let mut muxer = ArgoCvgMuxer::new();
        muxer.skip_rate_check = true;
        muxer
            .write_header(&mut bad, &mut MemoryIo::new_writable())
            .unwrap();
    }
    // Packet size must be a multiple of block align.
    {
        let mut bad = AVFormatContext::new("x.cvg");
        let st = bad.new_stream();
        st.codecpar.ch_layout = ChannelLayout::from_mask(0x4);
        st.codecpar.block_align = 16;
        st.codecpar.sample_rate = 22050;
        let mut muxer = ArgoCvgMuxer::new();
        let mut out = MemoryIo::new_writable();
        muxer.write_header(&mut bad, &mut out).unwrap();
        assert_eq!(
            muxer.write_packet(&mut bad, &mut out, &AVPacket::new(&[0u8; 17])),
            Err(AVERROR_INVALIDDATA)
        );
    }
}

#[test]
fn argo_cvg_patch_header() {
    let mut buf = load_hex("tests/argo_cvg/cvg_basic.mux.cvg.hex");
    let mut ctx = AVFormatContext::new("x.cvg");
    let st = ctx.new_stream();
    st.codecpar.ch_layout = rustmpeg_codec_core::codec_par::ChannelLayout::from_mask(0x4);
    st.codecpar.block_align = 16;
    st.codecpar.sample_rate = 22050;
    let mut muxer = ArgoCvgMuxer::new();
    muxer
        .write_header(&mut ctx, &mut MemoryIo::new_writable())
        .unwrap();
    let old = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]);
    buf[0..4].copy_from_slice(&(old ^ 0xFF).to_le_bytes());
    muxer.patch_header(&mut buf);
    assert_eq!(muxer.size(), 8, "no packets written");
    assert_eq!(&buf[0..4], &8u32.to_le_bytes());
}

// ---------------------------------------------------------------------------
// Westwood VQA
// ---------------------------------------------------------------------------

struct WsvqaFixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    header_error: Option<i32>,
    /// (VQFR payload length, VQFL payload position) for a codebook-prepended
    /// packet; None for plain packets.
    split: Option<(usize, usize)>,
    /// Some audio codec id when the fixture creates an audio stream.
    audio_codec: Option<i32>,
    /// The demuxer sets SND1/SND2/VQFR durations (SND0 leaves it to demux.c).
    durations: bool,
    /// Error returned once the fixture is exhausted.
    end: i32,
}

const WSVQA_EOF: i32 = -1; // AVERROR(EPERM), the C `ret` initializer

const WSVQA_FIXTURES: &[WsvqaFixture] = &[
    WsvqaFixture {
        name: "wsvqa_snd2",
        input: "tests/wsvqa/wsvqa_snd2.vqa.hex",
        reference: "tests/wsvqa/wsvqa_snd2.vqa.ffprobe.txt",
        header_error: None,
        split: None,
        audio_codec: Some(AV_CODEC_ID_ADPCM_IMA_WS),
        durations: true,
        end: WSVQA_EOF,
    },
    WsvqaFixture {
        name: "wsvqa_snd0_16",
        input: "tests/wsvqa/wsvqa_snd0_16.vqa.hex",
        reference: "tests/wsvqa/wsvqa_snd0_16.vqa.ffprobe.txt",
        header_error: None,
        split: None,
        audio_codec: Some(AV_CODEC_ID_PCM_S16LE),
        durations: false,
        end: WSVQA_EOF,
    },
    WsvqaFixture {
        name: "wsvqa_snd1",
        input: "tests/wsvqa/wsvqa_snd1.vqa.hex",
        reference: "tests/wsvqa/wsvqa_snd1.vqa.ffprobe.txt",
        header_error: None,
        split: None,
        audio_codec: Some(AV_CODEC_ID_WESTWOOD_SND1),
        durations: true,
        end: WSVQA_EOF,
    },
    // Trap: after prepending a VQFL chunk the C demuxer seeks back to the
    // VQFR payload start (not its end), so the next preamble is payload
    // data and the stream desyncs into AVERROR_INVALIDDATA. ffprobe prints
    // exactly one packet.
    WsvqaFixture {
        name: "wsvqa_vqfl",
        input: "tests/wsvqa/wsvqa_vqfl.vqa.hex",
        reference: "tests/wsvqa/wsvqa_vqfl.vqa.ffprobe.txt",
        header_error: None,
        split: Some((10, 78)),
        audio_codec: None,
        durations: true,
        end: AVERROR_INVALIDDATA,
    },
    WsvqaFixture {
        name: "wsvqa_defaults",
        input: "tests/wsvqa/wsvqa_defaults.vqa.hex",
        reference: "tests/wsvqa/wsvqa_defaults.vqa.ffprobe.txt",
        header_error: None,
        split: None,
        audio_codec: Some(AV_CODEC_ID_PCM_U8),
        durations: false,
        end: WSVQA_EOF,
    },
    WsvqaFixture {
        name: "wsvqa_unknown",
        input: "tests/wsvqa/wsvqa_unknown.vqa.hex",
        reference: "tests/wsvqa/wsvqa_unknown.vqa.ffprobe.txt",
        header_error: None,
        split: None,
        audio_codec: None,
        durations: true,
        end: WSVQA_EOF,
    },
    WsvqaFixture {
        name: "wsvqa_bad_fps",
        input: "tests/wsvqa/wsvqa_bad_fps.vqa.hex",
        reference: "tests/wsvqa/wsvqa_bad_fps.vqa.ffprobe.txt",
        header_error: Some(AVERROR_INVALIDDATA),
        split: None,
        audio_codec: None,
        durations: true,
        end: WSVQA_EOF,
    },
    WsvqaFixture {
        name: "wsvqa_fps31",
        input: "tests/wsvqa/wsvqa_fps31.vqa.hex",
        reference: "tests/wsvqa/wsvqa_fps31.vqa.ffprobe.txt",
        header_error: Some(AVERROR_INVALIDDATA),
        split: None,
        audio_codec: None,
        durations: true,
        end: WSVQA_EOF,
    },
    WsvqaFixture {
        name: "wsvqa_short",
        input: "tests/wsvqa/wsvqa_short.vqa.hex",
        reference: "tests/wsvqa/wsvqa_short.vqa.ffprobe.txt",
        header_error: Some(AVERROR_INVALIDDATA),
        split: None,
        audio_codec: None,
        durations: true,
        end: WSVQA_EOF,
    },
];

#[test]
fn oracle_wsvqa_demux() {
    for f in WSVQA_FIXTURES {
        let data = load_hex(f.input);
        let r = parse_reference(f.reference);
        let mut demux = WsvqaDemuxer::new();
        let Some(d) = demux_all(f.name, &mut demux, &data, f.name, 100, f.header_error) else {
            assert_no_streams_on_header_error(f.name, &r);
            continue;
        };

        assert_eq!(d.ctx.format_name, "wsvqa", "{}: format name", f.name);
        assert_eq!(
            d.ctx.format_long_name, "Westwood Studios VQA",
            "{}: long name",
            f.name
        );
        assert_eq!(d.ctx.streams.len(), r.streams.len(), "{}: streams", f.name);

        // Stream 0 is always the video stream created in read_header.
        let st = &d.ctx.streams[0];
        assert_eq!(
            st.codecpar.codec_type, AVMEDIA_TYPE_VIDEO,
            "{}: v type",
            f.name
        );
        assert_eq!(
            st.codecpar.codec_id, AV_CODEC_ID_WS_VQA,
            "{}: v codec",
            f.name
        );
        assert_eq!(st.codecpar.codec_tag, r.codec_tag(0), "{}: v tag", f.name);
        assert_eq!(
            st.codecpar.width,
            r.stream_i64(0, "width").unwrap() as i32,
            "{}: width",
            f.name
        );
        assert_eq!(
            st.codecpar.height,
            r.stream_i64(0, "height").unwrap() as i32,
            "{}: height",
            f.name
        );
        assert_eq!(
            st.codecpar.extradata.len() as i64,
            r.stream_i64(0, "extradata_size").unwrap(),
            "{}: extradata size",
            f.name
        );
        assert_eq!(st.codecpar.extradata, data[20..62], "{}: extradata", f.name);
        assert_eq!(st.time_base, r.time_base(0), "{}: v time base", f.name);
        assert_eq!(st.start_time, 0, "{}: v start", f.name);
        assert_eq!(
            st.duration,
            r.stream_i64(0, "nb_frames").unwrap(),
            "{}: v duration",
            f.name
        );

        if let Some(codec) = f.audio_codec {
            let ast = &d.ctx.streams[1];
            assert_eq!(
                ast.codecpar.codec_type, AVMEDIA_TYPE_AUDIO,
                "{}: a type",
                f.name
            );
            assert_eq!(ast.codecpar.codec_id, codec, "{}: a codec", f.name);
            assert_eq!(ast.codecpar.codec_tag, r.codec_tag(1), "{}: a tag", f.name);
            assert_eq!(
                ast.codecpar.sample_rate,
                r.stream_i64(1, "sample_rate").unwrap() as i32,
                "{}: a rate",
                f.name
            );
            assert_eq!(
                ast.codecpar.ch_layout.nb_channels,
                r.stream_i64(1, "channels").unwrap() as i32,
                "{}: a channels",
                f.name
            );
            // ffprobe's bits_per_sample is decoder derived; the demuxer sets
            // bits_per_coded_sample from VQA header[27] (8 when zero).
            let hdr_bps = data[20 + 27] as i32;
            assert_eq!(
                ast.codecpar.bits_per_coded_sample,
                if hdr_bps == 0 { 8 } else { hdr_bps },
                "{}: a bits",
                f.name
            );
            let layout = r.stream_field(1, "channel_layout").unwrap();
            assert_eq!(
                ast.codecpar.ch_layout.mask,
                if layout == "mono" { 0x4 } else { 0x3 },
                "{}: a layout mask",
                f.name
            );
            assert_eq!(ast.time_base, r.time_base(1), "{}: a time base", f.name);
            if codec == AV_CODEC_ID_ADPCM_IMA_WS {
                assert_eq!(
                    ast.codecpar.extradata.len() as i64,
                    r.stream_i64(1, "extradata_size").unwrap(),
                    "{}: a extradata size",
                    f.name
                );
                assert_eq!(
                    ast.codecpar.extradata,
                    data[20..22],
                    "{}: a extradata (version)",
                    f.name
                );
            }
        }

        assert_eq!(d.packets.len(), r.packets.len(), "{}: packets", f.name);
        for (idx, (p, rp)) in d.packets.iter().zip(&r.packets).enumerate() {
            let label = format!("{} pkt {idx}", f.name);
            assert_common_packet(&label, p, rp);
            match f.split {
                Some((prefix, append_pos)) if idx == 0 => {
                    assert_eq!(
                        &p.data()[..prefix],
                        &data[p.pos as usize..p.pos as usize + prefix],
                        "{label}: VQFR payload"
                    );
                    assert_eq!(
                        &p.data()[prefix..],
                        &data[append_pos..append_pos + 6],
                        "{label}: appended codebook"
                    );
                }
                _ => assert_eq!(
                    p.data(),
                    &data[p.pos as usize..p.pos as usize + p.size()],
                    "{label}: payload at pos"
                ),
            }
            assert_eq!(p.pts, AV_NOPTS_VALUE, "{label}: pts left to demux.c");
            if f.durations && rp.duration.is_some() {
                assert_eq!(p.duration, rp.duration.unwrap(), "{label}: duration");
            }
            assert_eq!(p.flags, 0, "{label}: no flags from the demuxer");
            assert_left_to_demux(&label, p, rp);
        }
        assert_eq!(d.end, f.end, "{}: end", f.name);
        let _ = demux.audio_stream_index();
        let _ = demux.video_stream_index();
    }
}

// ---------------------------------------------------------------------------
// Sierra VMD
// ---------------------------------------------------------------------------

struct VmdFixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    probe: i32,
    header_error: Option<i32>,
}

const VMD_FIXTURES: &[VmdFixture] = &[
    VmdFixture {
        name: "vmd_av",
        input: "tests/sierravmd/vmd_av.vmd.hex",
        reference: "tests/sierravmd/vmd_av.vmd.ffprobe.txt",
        probe: 50,
        header_error: None,
    },
    VmdFixture {
        name: "vmd_stereo16",
        input: "tests/sierravmd/vmd_stereo16.vmd.hex",
        reference: "tests/sierravmd/vmd_stereo16.vmd.ffprobe.txt",
        probe: 50,
        header_error: None,
    },
    VmdFixture {
        name: "vmd_shivers2",
        input: "tests/sierravmd/vmd_shivers2.vmd.hex",
        reference: "tests/sierravmd/vmd_shivers2.vmd.ffprobe.txt",
        probe: 50,
        header_error: None,
    },
    VmdFixture {
        name: "vmd_indeo3",
        input: "tests/sierravmd/vmd_indeo3.vmd.hex",
        reference: "tests/sierravmd/vmd_indeo3.vmd.ffprobe.txt",
        probe: 50,
        header_error: None,
    },
    VmdFixture {
        name: "vmd_audio_only",
        input: "tests/sierravmd/vmd_audio_only.vmd.hex",
        reference: "tests/sierravmd/vmd_audio_only.vmd.ffprobe.txt",
        probe: 50,
        header_error: None,
    },
    VmdFixture {
        name: "vmd_video_only",
        input: "tests/sierravmd/vmd_video_only.vmd.hex",
        reference: "tests/sierravmd/vmd_video_only.vmd.ffprobe.txt",
        probe: 50,
        header_error: None,
    },
    VmdFixture {
        name: "vmd_sound0",
        input: "tests/sierravmd/vmd_sound0.vmd.hex",
        reference: "tests/sierravmd/vmd_sound0.vmd.ffprobe.txt",
        probe: 50,
        header_error: None,
    },
    VmdFixture {
        name: "vmd_invalid",
        input: "tests/sierravmd/vmd_invalid.vmd.hex",
        reference: "tests/sierravmd/vmd_invalid.vmd.ffprobe.txt",
        probe: 0,
        header_error: Some(AVERROR_INVALIDDATA),
    },
];

fn codec_name_to_id(name: &str) -> i32 {
    match name {
        "vmdvideo" => AV_CODEC_ID_VMDVIDEO,
        "indeo3" => AV_CODEC_ID_INDEO3,
        "vmdaudio" => AV_CODEC_ID_VMDAUDIO,
        other => panic!("unmapped codec name {other}"),
    }
}

#[test]
fn oracle_sierravmd_demux() {
    for f in VMD_FIXTURES {
        let data = load_hex(f.input);
        let r = parse_reference(f.reference);
        let mut demux = VmdDemuxer::new();
        let Some(d) = demux_all(f.name, &mut demux, &data, f.name, f.probe, f.header_error) else {
            assert_no_streams_on_header_error(f.name, &r);
            continue;
        };

        assert_eq!(d.ctx.format_name, "vmd", "{}: format name", f.name);
        assert_eq!(
            d.ctx.format_long_name, "Sierra VMD",
            "{}: long name",
            f.name
        );
        assert_eq!(d.ctx.streams.len(), r.streams.len(), "{}: streams", f.name);
        assert_eq!(demux.header(), &data[..0x330], "{}: stored header", f.name);

        for (idx, st) in d.ctx.streams.iter().enumerate() {
            let label = format!("{} stream {idx}", f.name);
            let ctype = codec_type_from(r.stream_field(idx, "codec_type").unwrap());
            assert_eq!(st.codecpar.codec_type, ctype, "{label}: type");
            assert_eq!(
                st.codecpar.codec_id,
                codec_name_to_id(r.stream_field(idx, "codec_name").unwrap()),
                "{label}: codec"
            );
            assert_eq!(st.codecpar.codec_tag, r.codec_tag(idx), "{label}: tag");
            assert_eq!(st.time_base, r.time_base(idx), "{label}: time base");
            match ctype {
                AVMEDIA_TYPE_VIDEO => {
                    assert_eq!(
                        st.codecpar.width,
                        r.stream_i64(idx, "width").unwrap() as i32,
                        "{label}: width"
                    );
                    assert_eq!(
                        st.codecpar.height,
                        r.stream_i64(idx, "height").unwrap() as i32,
                        "{label}: height"
                    );
                    assert_eq!(
                        st.codecpar.extradata.len() as i64,
                        r.stream_i64(idx, "extradata_size").unwrap(),
                        "{label}: extradata size"
                    );
                    assert_eq!(st.codecpar.extradata, data[..0x330], "{label}: extradata");
                    // start time is never set for the video stream.
                    assert_eq!(st.start_time, AV_NOPTS_VALUE, "{label}: start");
                }
                AVMEDIA_TYPE_AUDIO => {
                    assert_eq!(
                        st.codecpar.sample_rate,
                        r.stream_i64(idx, "sample_rate").unwrap() as i32,
                        "{label}: sample rate"
                    );
                    assert_eq!(
                        st.codecpar.ch_layout.nb_channels,
                        r.stream_i64(idx, "channels").unwrap() as i32,
                        "{label}: channels"
                    );
                    // ffprobe's bits_per_sample is decoder derived; the
                    // demuxer sets bits_per_coded_sample from the header's
                    // block-align sign bit.
                    let ba_field = u16::from(data[806]) | (u16::from(data[807]) << 8);
                    assert_eq!(
                        st.codecpar.bits_per_coded_sample,
                        if ba_field & 0x8000 != 0 { 16 } else { 8 },
                        "{label}: bits"
                    );
                    let mut ba = i32::from(ba_field);
                    if ba & 0x8000 != 0 {
                        ba = -(ba - 0x10000);
                    }
                    if data[811] & 0x2 != 0 && data[811] & 0x80 == 0 {
                        ba <<= 1;
                    }
                    assert_eq!(st.codecpar.block_align, ba, "{label}: block align");
                    let ch = if data[811] & 0x80 != 0 || data[811] & 0x2 != 0 {
                        2
                    } else {
                        1
                    };
                    assert_eq!(
                        st.codecpar.bit_rate,
                        i64::from(
                            st.codecpar
                                .sample_rate
                                .wrapping_mul(st.codecpar.bits_per_coded_sample)
                                .wrapping_mul(ch)
                        ),
                        "{label}: bit rate"
                    );
                    let layout = r.stream_field(idx, "channel_layout").unwrap();
                    assert_eq!(
                        st.codecpar.ch_layout.mask,
                        if layout == "mono" { 0x4 } else { 0x3 },
                        "{label}: layout mask"
                    );
                    assert_eq!(st.start_time, 0, "{label}: start");
                }
                _ => {}
            }
        }

        assert_eq!(d.packets.len(), r.packets.len(), "{}: packets", f.name);
        for (idx, (p, rp)) in d.packets.iter().zip(&r.packets).enumerate() {
            let label = format!("{} pkt {idx}", f.name);
            assert_common_packet(&label, p, rp);
            let frame = &demux.frame_table()[idx];
            let record_size = if frame.frame_record[0] == 0x02
                && d.ctx.streams[frame.stream_index as usize].codecpar.codec_id
                    == AV_CODEC_ID_INDEO3
            {
                0
            } else {
                16
            };
            assert_eq!(
                &p.data()[..record_size],
                &frame.frame_record[..record_size],
                "{label}: record prefix"
            );
            assert_eq!(
                &p.data()[record_size..],
                &data[p.pos as usize..p.pos as usize + p.size() - record_size],
                "{label}: payload at pos"
            );
            assert_eq!(p.pts, rp.pts.unwrap(), "{label}: pts");
            assert_eq!(p.flags, 0, "{label}: no flags from the demuxer");
            assert_left_to_demux(&label, p, rp);
        }
        assert_eq!(d.end, AVERROR_EOF, "{}: end", f.name);
    }
}
