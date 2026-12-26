//! Oracle differential for the MPEG audio (MP1/MP2/MP3/MP3ADU) and Vorbis
//! parsers (`libavcodec/mpegaudio_parser.c`, `libavcodec/vorbis_parser.c`,
//! release/9.1).
//!
//! MPEG audio fixtures under `tests/mpegaudio_parser/`:
//! * `<name>.mp3` / `<name>.mp2` - raw elementary streams generated with
//!   system FFmpeg 9.1 (`libmp3lame` CBR/VBR, native `mp2` encoder, no ID3v2
//!   / Xing headers).
//! * `<name>.ffprobe.txt` - the oracle packet list from
//!   `ffprobe -f mp3 -show_entries packet=size,pos,duration` (the raw MP2/3
//!   demuxer emits one packet per MPEG audio frame, exactly like the
//!   `ff_mpegaudio_parser` splitter).
//!
//! Vorbis fixtures under `tests/vorbis_parser/`:
//! * `<name>.ogg` - raw Ogg/Vorbis streams generated with system FFmpeg 9.1
//!   (`libvorbis`).
//! * `<name>.extradata.bin` - the codec extradata as built by the Ogg
//!   demuxer (`fixup_vorbis_headers`: `0x02` + Xiph lacing + the three
//!   header packets).
//! * `<name>.packets.bin` - the concatenated audio packet payloads
//!   (`ffmpeg -i <name>.ogg -map 0:a -c copy -f data`).
//! * `<name>.ffprobe.txt` - the oracle packet list from
//!   `ffprobe -f ogg -show_entries packet=size,pos,duration`. The Ogg
//!   demuxer computes every packet duration with `av_vorbis_parse_frame_flags`
//!   (`oggparsevorbis.c`), so the `duration` column is exactly the Vorbis
//!   parser output in samples (stream time base is 1/sample_rate).
//!
//! The MPEG audio harness replays `av_parser_parse2`'s offset bookkeeping and
//! the demuxer flush loop across many chunk sizes; the Vorbis harness feeds
//! the packets one per call (the parser never splits, only analyses) after
//! the Ogg demuxer's BOS `av_vorbis_parse_reset`.

use rustmpeg_codec_core::avcodec::{avcodec_alloc_context3, AVCodecContext};
use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_MP1, AV_CODEC_ID_MP2, AV_CODEC_ID_MP3, AV_CODEC_ID_VORBIS,
};
use rustmpeg_codec_core::parser::{
    av_parser_init, av_parser_parse2, AVCodecParser, AVCodecParserContext, ParserRegistry,
    PARSER_FLAG_COMPLETE_FRAMES,
};
use rustmpeg_codecs_audio::mpegaudio_parser::{ff_mpa_decode_header, MpegAudioParser};
use rustmpeg_codecs_audio::vorbis_parser::{
    VorbisParser, VORBIS_FLAG_COMMENT, VORBIS_FLAG_HEADER, VORBIS_FLAG_SETUP,
};
use rustmpeg_util::AVERROR_INVALIDDATA;

fn load(dir: &str, name: &str) -> Vec<u8> {
    let path = format!("{}/tests/{dir}/{name}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read(&path).unwrap_or_else(|e| panic!("missing fixture {path}: {e}"))
}

fn load_text(dir: &str, name: &str) -> String {
    String::from_utf8(load(dir, name)).expect("utf-8 fixture")
}

// ---------------------------------------------------------------------------
// MPEG audio parser
// ---------------------------------------------------------------------------

struct MpegFixture {
    name: &'static str,
    file: &'static str,
    /// The raw MP2/3 demuxer reports AV_CODEC_ID_MP3; the parser refines it.
    demuxer_codec_id: i32,
    want_codec_id: i32,
    want_sample_rate: i32,
    want_channels_mask: u64,
    /// CBR bit rate (0 = VBR, only checked > 0).
    want_bit_rate: i64,
    /// Samples per frame published on the parser context.
    want_duration: i32,
    /// Packets whose duration is still 0: the C parser only applies the
    /// header metadata once `header_count > header_threshold`, and
    /// `header_threshold` is 1 when the demuxer codec id (MP3) differs from
    /// the stream codec id (MP2). MP3 streams (matching demuxer id) have 0.
    leading_zero_durations: usize,
}

const MPG_FIXTURES: [MpegFixture; 5] = [
    MpegFixture {
        name: "mp3_stereo_44100_128k",
        file: "mp3_stereo_44100_128k.mp3",
        demuxer_codec_id: AV_CODEC_ID_MP3,
        want_codec_id: AV_CODEC_ID_MP3,
        want_sample_rate: 44100,
        want_channels_mask: 0x3,
        want_bit_rate: 128_000,
        want_duration: 1152,
        leading_zero_durations: 0,
    },
    MpegFixture {
        name: "mp3_mono_48000_64k",
        file: "mp3_mono_48000_64k.mp3",
        demuxer_codec_id: AV_CODEC_ID_MP3,
        want_codec_id: AV_CODEC_ID_MP3,
        want_sample_rate: 48000,
        want_channels_mask: 0x4,
        want_bit_rate: 64_000,
        want_duration: 1152,
        leading_zero_durations: 0,
    },
    MpegFixture {
        name: "mp3_stereo_44100_vbr",
        file: "mp3_stereo_44100_vbr.mp3",
        demuxer_codec_id: AV_CODEC_ID_MP3,
        want_codec_id: AV_CODEC_ID_MP3,
        want_sample_rate: 44100,
        want_channels_mask: 0x3,
        want_bit_rate: 0,
        want_duration: 1152,
        leading_zero_durations: 0,
    },
    MpegFixture {
        name: "mp2_stereo_48000_192k",
        file: "mp2_stereo_48000_192k.mp2",
        demuxer_codec_id: AV_CODEC_ID_MP3,
        want_codec_id: AV_CODEC_ID_MP2,
        want_sample_rate: 48000,
        want_channels_mask: 0x3,
        want_bit_rate: 192_000,
        want_duration: 1152,
        leading_zero_durations: 1,
    },
    MpegFixture {
        name: "mp2_mono_32000_64k",
        file: "mp2_mono_32000_64k.mp2",
        demuxer_codec_id: AV_CODEC_ID_MP3,
        want_codec_id: AV_CODEC_ID_MP2,
        want_sample_rate: 32000,
        want_channels_mask: 0x4,
        want_bit_rate: 64_000,
        want_duration: 1152,
        leading_zero_durations: 1,
    },
];

struct OraclePacket {
    size: usize,
    pos: i64,
    duration: i64,
}

/// Parse the `size=` / `pos=` / `duration=` lines of a
/// `ffprobe -of default` packet dump (ignores `[PACKET]` / `[SIDE_DATA]`
/// framing and any other fields).
fn oracle_packets(text: &str) -> Vec<OraclePacket> {
    let mut out = Vec::new();
    let (mut size, mut pos, mut duration) = (None::<usize>, None::<i64>, None::<i64>);
    for line in text.lines() {
        if let Some(v) = line.strip_prefix("size=") {
            size = Some(v.trim().parse().unwrap());
        } else if let Some(v) = line.strip_prefix("pos=") {
            pos = Some(v.trim().parse().unwrap());
        } else if let Some(v) = line.strip_prefix("duration=") {
            duration = Some(v.trim().parse().unwrap());
        }
        if let (Some(s), Some(p)) = (size, pos) {
            out.push(OraclePacket {
                size: s,
                pos: p,
                duration: duration.take().unwrap_or(0),
            });
            size = None;
            pos = None;
        }
    }
    out
}

struct MpegHarness {
    s: AVCodecParserContext,
    avctx: AVCodecContext,
    /// (size, frame_offset) per emitted packet.
    packets: Vec<(usize, i64)>,
    /// Parser-context duration per emitted packet.
    durations: Vec<i32>,
}

impl MpegHarness {
    fn new(codec_id: i32) -> Self {
        let mut reg = ParserRegistry::new();
        reg.register(MpegAudioParser::descriptor());
        let s = av_parser_init(&reg, codec_id).expect("mpegaudio parser init");
        let mut avctx = avcodec_alloc_context3(None);
        // The raw MP2/3 demuxer sets AV_CODEC_ID_MP3 before parsing; the MP1
        // harness passes AV_CODEC_ID_MP1 (no demuxer handles Layer I).
        avctx.codec_id = codec_id;
        // avcodec_alloc_context3() leaves bit_rate at the C option-table
        // default (128000, the "ab" alias). The C demuxer feeds the parser a
        // context whose bit_rate is 0 so the parser's running average runs;
        // mirror that here.
        avctx.set_bit_rate(0);
        Self {
            s,
            avctx,
            packets: Vec::new(),
            durations: Vec::new(),
        }
    }

    /// One `av_parser_parse2` call. `av_parser_parse2` already maintains
    /// `s.frame_offset` / `s.next_frame_offset`, so the packet position is
    /// read straight from the context.
    fn call(&mut self, data: &[u8]) -> (usize, bool) {
        let (index, pkt) =
            av_parser_parse2(&mut self.s, &mut self.avctx, data, 0, 0, 0).expect("mpegaudio parse");
        let mut got = false;
        if let Some(p) = pkt {
            if p.size() > 0 {
                self.packets.push((p.size(), self.s.frame_offset));
                self.durations.push(self.s.duration);
                got = true;
            }
        }
        let mut index = i64::from(index);
        if index < 0 {
            index = 0;
        }
        (index as usize, got)
    }

    /// The demuxer loop: feed the same data again until the parser consumes
    /// it, collecting every packet.
    fn feed(&mut self, data: &[u8]) -> bool {
        let mut pos = 0usize;
        let mut any = false;
        let mut guard = 0u64;
        while pos < data.len() {
            guard += 1;
            assert!(guard < 1000, "mpegaudio parser stalled");
            let (consumed, got) = self.call(&data[pos..]);
            any |= got;
            if consumed == 0 {
                break;
            }
            pos += consumed;
        }
        any
    }
}

/// Run the parser over `data` chopped into `chunk`-byte pieces plus the EOF
/// flush loop. Returns (packets, durations, final avctx).
fn run_mpeg(data: &[u8], chunk: usize, codec_id: i32) -> (Vec<(usize, i64)>, Vec<i32>, AVCodecContext) {
    let mut h = MpegHarness::new(codec_id);
    let chunk = chunk.max(1);
    for part in data.chunks(chunk) {
        h.feed(part);
    }
    // EOF flush: while (size > 0 || (flush && got_output)).
    let mut got = true;
    let mut guard = 0;
    while got && guard < 10_000 {
        guard += 1;
        got = h.call(&[]).1;
    }
    (h.packets, h.durations, h.avctx)
}

fn check_mpeg_fixture(fx: &MpegFixture) {
    let data = load("mpegaudio_parser", fx.file);
    let oracle = oracle_packets(&load_text("mpegaudio_parser", &format!("{}.ffprobe.txt", fx.name)));
    assert!(!oracle.is_empty(), "{}: empty oracle", fx.name);

    // The oracle packets tile the raw stream exactly.
    let total: usize = oracle.iter().map(|p| p.size).sum();
    assert_eq!(total, data.len(), "{}: oracle sizes do not cover the stream", fx.name);

    for chunk in [
        1usize,
        2,
        3,
        4,
        5,
        7,
        8,
        15,
        16,
        17,
        63,
        64,
        255,
        256,
        1000,
        4096,
        8192,
        data.len(),
    ] {
        let (packets, durations, avctx) = run_mpeg(&data, chunk, fx.demuxer_codec_id);
        let got: Vec<(usize, i64)> = packets.clone();
        let want: Vec<(usize, i64)> = oracle.iter().map(|p| (p.size, p.pos)).collect();
        assert_eq!(
            got, want,
            "{}: packet (size,pos) mismatch at chunk {chunk}",
            fx.name
        );
        let want_durs: Vec<i32> = (0..durations.len())
            .map(|i| {
                if i < fx.leading_zero_durations {
                    0
                } else {
                    fx.want_duration
                }
            })
            .collect();
        assert_eq!(
            durations, want_durs,
            "{}: duration mismatch at chunk {chunk}",
            fx.name
        );
        assert_eq!(avctx.codec_id, fx.want_codec_id, "{}: codec_id", fx.name);
        assert_eq!(avctx.sample_rate(), fx.want_sample_rate, "{}: sample_rate", fx.name);
        assert_eq!(
            avctx.ch_layout().mask, fx.want_channels_mask,
            "{}: ch_layout",
            fx.name
        );
        if fx.want_bit_rate != 0 {
            assert_eq!(avctx.bit_rate(), fx.want_bit_rate, "{}: bit_rate", fx.name);
        } else {
            assert!(avctx.bit_rate() > 0, "{}: VBR bit_rate", fx.name);
        }
    }
    println!(
        "{}: {} packets byte-identical to ffprobe 9.1 (all chunk sizes), duration {} samples",
        fx.name,
        oracle.len(),
        fx.want_duration
    );
}

#[test]
fn mpegaudio_parser_matches_ffprobe() {
    for fx in &MPG_FIXTURES {
        check_mpeg_fixture(fx);
    }
}

#[test]
fn mpegaudio_parser_mp1_handcrafted() {
    // The mp3 demuxer rejects Layer I, so this stream is hand-crafted:
    // 40 MPEG-1 Layer I frames (44100 Hz, 288 kbps -> 312 bytes, 384 samples).
    let data = load("mpegaudio_parser", "mp1_handcrafted_44100_288k.mp1");
    assert_eq!(data.len(), 40 * 312);
    let (packets, durations, avctx) = run_mpeg(&data, data.len(), AV_CODEC_ID_MP1);
    assert_eq!(packets.len(), 40);
    assert!(packets.iter().all(|&(s, _)| s == 312));
    assert!(durations.iter().all(|&d| d == 384));
    assert_eq!(avctx.codec_id, AV_CODEC_ID_MP1);
    assert_eq!(avctx.sample_rate(), 44100);
    assert_eq!(avctx.bit_rate(), 288_000);
    // Position of every frame = its byte offset.
    for (i, &(_, pos)) in packets.iter().enumerate() {
        assert_eq!(pos, i as i64 * 312);
    }
    println!("mp1_handcrafted: 40 x 312-byte frames, 384 samples, 288 kbps");
}

#[test]
fn mpegaudio_parser_id3v1_and_ape_flush() {
    // One 417-byte MP3 frame followed by a trailing tag. The C parser drops
    // a trailing ID3v1 ("TAG") or APE ("APETAGEX") footer on the EOF flush.
    let frame: Vec<u8> = {
        let mut v = vec![0xFF, 0xFB, 0x90, 0x00];
        v.resize(417, 0);
        v
    };

    // ID3v1: 128 bytes starting with "TAG".
    let mut stream = frame.clone();
    stream.extend_from_slice(b"TAG");
    stream.extend_from_slice(&[0u8; 125]);
    let (packets, _, _) = run_mpeg(&stream, stream.len(), AV_CODEC_ID_MP3);
    assert_eq!(packets.len(), 1, "ID3v1 footer must be dropped");
    assert_eq!(packets[0].0, 417);

    // APE footer: 32 bytes starting with "APETAGEX".
    let mut stream = frame;
    let mut ape = vec![0u8; 32];
    ape[..8].copy_from_slice(b"APETAGEX");
    stream.extend_from_slice(&ape);
    let (packets, _, _) = run_mpeg(&stream, stream.len(), AV_CODEC_ID_MP3);
    assert_eq!(packets.len(), 1, "APE footer must be dropped");
    assert_eq!(packets[0].0, 417);
    println!("id3v1/ape flush: trailing footers dropped, frame kept");
}

#[test]
fn mpegaudio_parser_complete_frames_mode() {
    let data = load("mpegaudio_parser", "mp3_stereo_44100_128k.mp3");
    let mut reg = ParserRegistry::new();
    reg.register(MpegAudioParser::descriptor());
    let mut s = av_parser_init(&reg, AV_CODEC_ID_MP3).expect("init");
    let mut avctx = avcodec_alloc_context3(None);
    avctx.codec_id = AV_CODEC_ID_MP3;
    s.flags |= PARSER_FLAG_COMPLETE_FRAMES;
    let (index, pkt) =
        av_parser_parse2(&mut s, &mut avctx, &data, 0, 0, 0).expect("complete parse");
    assert_eq!(index as usize, data.len());
    let pkt = pkt.expect("complete packet");
    assert_eq!(pkt.data(), data.as_slice());
    assert_eq!(s.duration, 1152);
    assert_eq!(avctx.sample_rate(), 44100);
    println!("complete_frames: whole stream returned as one packet, duration 1152");
}

#[test]
fn mpegaudio_parser_never_panics() {
    let streams: Vec<Vec<u8>> = MPG_FIXTURES
        .iter()
        .map(|f| load("mpegaudio_parser", f.file))
        .chain(std::iter::once(load(
            "mpegaudio_parser",
            "mp1_handcrafted_44100_288k.mp1",
        )))
        .collect();
    for data in &streams {
        // Every prefix length (bounded) through a fresh parser, then a flush.
        for n in (0..data.len().min(4096)).step_by(97) {
            let _ = run_mpeg(&data[..n], 113, AV_CODEC_ID_MP3);
        }
        // Random garbage in random chunk sizes, including sync words.
        let mut state = 0x9E37_79B9u32;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state
        };
        for _ in 0..12 {
            let mut junk: Vec<u8> = (0..(next() % 600) as usize)
                .map(|_| next() as u8)
                .collect();
            if junk.len() >= 4 && next() % 2 == 0 {
                junk[0] = 0xFF;
                junk[1] = 0xFB;
                junk[2] = 0x90;
                junk[3] = 0x00;
            }
            let _ = run_mpeg(&junk, 1 + (next() as usize % 32), AV_CODEC_ID_MP3);
        }
    }
    println!("mpegaudio truncation/garbage: no panics");
}

#[test]
fn mpegaudio_ff_mpa_decode_header_oracle() {
    // Spot-check the header decoder against known frames.
    let mut sr = 0;
    let mut ch = 0;
    let mut fs = 0;
    let mut br = 0;
    let mut cid = 0;
    let n = ff_mpa_decode_header(
        0xFFFB_9000,
        &mut sr,
        &mut ch,
        &mut fs,
        &mut br,
        &mut cid,
    );
    assert_eq!((n, sr, ch, fs, br, cid), (417, 44100, 2, 1152, 128_000, AV_CODEC_ID_MP3));
    let n = ff_mpa_decode_header(
        0xFFFE_9000,
        &mut sr,
        &mut ch,
        &mut fs,
        &mut br,
        &mut cid,
    );
    assert_eq!((n, sr, ch, fs, br, cid), (312, 44100, 2, 384, 288_000, AV_CODEC_ID_MP1));
    // Free format / invalid -> -1.
    assert_eq!(
        ff_mpa_decode_header(0xFFFB_0000, &mut sr, &mut ch, &mut fs, &mut br, &mut cid),
        -1
    );
    println!("ff_mpa_decode_header: known frames match");
}

// ---------------------------------------------------------------------------
// Vorbis parser
// ---------------------------------------------------------------------------

struct VorbisFixture {
    name: &'static str,
    stem: &'static str,
    want_sample_rate: i32,
}

const VORBIS_FIXTURES: [VorbisFixture; 3] = [
    VorbisFixture {
        name: "vorbis_stereo_44100",
        stem: "vorbis_stereo_44100",
        want_sample_rate: 44100,
    },
    VorbisFixture {
        name: "vorbis_mono_48000",
        stem: "vorbis_mono_48000",
        want_sample_rate: 48000,
    },
    VorbisFixture {
        name: "vorbis_stereo_32000",
        stem: "vorbis_stereo_32000",
        want_sample_rate: 32000,
    },
];

struct VorbisOut {
    data: Vec<u8>,
    duration: i32,
}

/// Feed the raw Vorbis packets one per `av_parser_parse2` call (like the Ogg
/// demuxer, which hands whole packets to the parser) after the BOS
/// `av_vorbis_parse_reset`. Returns the emitted packets with their parser
/// duration. The parser is a pass-through, so chunked feeding is not
/// applicable: it never splits or combines.
fn run_vorbis(extradata: &[u8], packets: &[u8], sizes: &[usize]) -> Vec<VorbisOut> {
    let mut reg = ParserRegistry::new();
    reg.register(VorbisParser::descriptor());
    let mut s = av_parser_init(&reg, AV_CODEC_ID_VORBIS).expect("vorbis parser init");
    let mut avctx = avcodec_alloc_context3(None);
    avctx.codec_id = AV_CODEC_ID_VORBIS;
    avctx.extradata = extradata.to_vec();
    avctx.extradata_size = extradata.len() as i32;

    // Pre-initialize the parser state and apply the Ogg demuxer's BOS reset
    // (oggparsevorbis.c: av_vorbis_parse_reset(priv->vp) on the first page).
    let mut parser = VorbisParser::new();
    assert_eq!(
        parser.ff_vorbis_parse_init(extradata, extradata.len() as i32),
        0
    );
    parser.av_vorbis_parse_reset();
    s.priv_data = Some(Box::new(parser));

    let mut out = Vec::new();
    let mut pos_in_stream = 0usize;
    for (idx, &len) in sizes.iter().enumerate() {
        let packet = &packets[pos_in_stream..pos_in_stream + len];
        let (index, pkt) = av_parser_parse2(
            &mut s,
            &mut avctx,
            packet,
            0,
            0,
            pos_in_stream as i64,
        )
        .expect("vorbis parse");
        assert_eq!(index as usize, len, "vorbis packet {idx} consumed");
        let p = pkt.expect("vorbis packet");
        // Pass-through: the emitted packet is byte-identical to the input.
        assert_eq!(p.data(), packet, "vorbis packet {idx} mutated");
        out.push(VorbisOut {
            data: p.data().to_vec(),
            duration: s.duration,
        });
        pos_in_stream += len;
    }
    // EOF flush: the parser has no buffering, so nothing is emitted.
    for _ in 0..4 {
        let (index, pkt) =
            av_parser_parse2(&mut s, &mut avctx, &[], 0, 0, packets.len() as i64)
                .expect("vorbis flush");
        let had = pkt.is_some();
        if let Some(p) = pkt {
            out.push(VorbisOut {
                data: p.data().to_vec(),
                duration: s.duration,
            });
        }
        if index == 0 && !had {
            break;
        }
    }
    out
}

fn check_vorbis_fixture(fx: &VorbisFixture) {
    let extradata = load("vorbis_parser", &format!("{}.extradata.bin", fx.stem));
    let packets = load("vorbis_parser", &format!("{}.packets.bin", fx.stem));
    let oracle = oracle_packets(&load_text(
        "vorbis_parser",
        &format!("{}.ffprobe.txt", fx.stem),
    ));
    assert!(!oracle.is_empty(), "{}: empty oracle", fx.name);
    let sizes: Vec<usize> = oracle.iter().map(|p| p.size).collect();
    assert_eq!(
        sizes.iter().sum::<usize>(),
        packets.len(),
        "{}: oracle sizes do not cover packets.bin",
        fx.name
    );

    let got = run_vorbis(&extradata, &packets, &sizes);
    assert_eq!(got.len(), oracle.len(), "{}: packet count", fx.name);
    let mut pos = 0usize;
    for (i, (g, o)) in got.iter().zip(oracle.iter()).enumerate() {
        assert_eq!(g.data.len(), o.size, "{}: packet {i} size", fx.name);
        assert_eq!(
            g.data,
            &packets[pos..pos + g.data.len()],
            "{}: packet {i} payload",
            fx.name
        );
        pos += g.data.len();
        assert_eq!(
            g.duration as i64, o.duration,
            "{}: packet {i} duration: got {} want {}",
            fx.name, g.duration, o.duration
        );
    }
    assert_eq!(pos, packets.len(), "{}: payload coverage", fx.name);
    println!(
        "{}: {} packets byte-identical, durations match ffprobe 9.1",
        fx.name,
        oracle.len()
    );
}

#[test]
fn vorbis_parser_matches_ffprobe() {
    for fx in &VORBIS_FIXTURES {
        check_vorbis_fixture(fx);
    }
}

#[test]
fn vorbis_parser_special_packets_and_flags() {
    let extradata = load("vorbis_parser", "vorbis_stereo_44100.extradata.bin");
    let mut p = VorbisParser::new();
    assert_eq!(
        p.ff_vorbis_parse_init(&extradata, extradata.len() as i32),
        0
    );

    let mut flags = 0;
    assert_eq!(
        p.av_vorbis_parse_frame_flags(b"\x01", 1, Some(&mut flags)),
        0
    );
    assert_eq!(flags, VORBIS_FLAG_HEADER);
    flags = 0;
    assert_eq!(
        p.av_vorbis_parse_frame_flags(b"\x03", 1, Some(&mut flags)),
        0
    );
    assert_eq!(flags, VORBIS_FLAG_COMMENT);
    flags = 0;
    assert_eq!(
        p.av_vorbis_parse_frame_flags(b"\x05", 1, Some(&mut flags)),
        0
    );
    assert_eq!(flags, VORBIS_FLAG_SETUP);
    flags = 0;
    assert_eq!(
        p.av_vorbis_parse_frame_flags(b"\x07", 1, Some(&mut flags)),
        0
    );
    assert_eq!(flags, 0, "unknown type is ignored");
    // C NULL flags: special packets are invalid.
    assert_eq!(
        p.av_vorbis_parse_frame_flags(b"\x01", 1, None),
        AVERROR_INVALIDDATA
    );
    // av_vorbis_parse_frame == flags with NULL.
    assert_eq!(p.av_vorbis_parse_frame(b"\x01", 1), AVERROR_INVALIDDATA);
    // Reset is a no-op when extradata is invalid, and restores blocksize[0]
    // otherwise.
    p.av_vorbis_parse_reset();
    let mut bad = VorbisParser::new();
    bad.av_vorbis_parse_reset();
    assert_eq!(bad.av_vorbis_parse_frame(b"\x00", 1), 0);
    println!("vorbis special packets: header/comment/setup flags, NULL-flags invalid");
}

#[test]
fn vorbis_parser_never_panics() {
    let extradata = load("vorbis_parser", "vorbis_stereo_44100.extradata.bin");
    let packets = load("vorbis_parser", "vorbis_stereo_44100.packets.bin");
    // Every prefix of the packet stream as a single packet, then flush.
    for n in (0..packets.len()).step_by(37) {
        let mut p = VorbisParser::new();
        let _ = p.ff_vorbis_parse_init(&extradata, extradata.len() as i32);
        let _ = p.av_vorbis_parse_frame(&packets[..n], n as i32);
        p.av_vorbis_parse_reset();
    }
    // Truncated / corrupt extradata.
    for n in [0usize, 1, 2, 3, 4, 5, 6, 7, 30, 31, 100, extradata.len() / 2] {
        let mut p = VorbisParser::new();
        let _ = p.ff_vorbis_parse_init(&extradata[..n], n as i32);
        let _ = p.av_vorbis_parse_frame(b"\x00", 1);
    }
    // Random garbage packets.
    let mut state = 0x9E37_79B9u32;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    };
    for _ in 0..200 {
        let len = (next() % 200) as usize;
        let data: Vec<u8> = (0..len).map(|_| next() as u8).collect();
        let mut p = VorbisParser::new();
        let _ = p.ff_vorbis_parse_init(&extradata, extradata.len() as i32);
        let mut flags = 0;
        let _ = p.av_vorbis_parse_frame_flags(&data, len as i32, Some(&mut flags));
        let _ = p.av_vorbis_parse_frame_flags(&data, len as i32, None);
    }
    println!("vorbis truncation/garbage: no panics");
}
