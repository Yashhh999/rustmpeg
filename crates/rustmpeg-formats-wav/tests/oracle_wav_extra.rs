//! Differential oracle tests against `FFmpeg` 9.1 (Gyan full build) for the
//! WAV metadata features: `LIST`/`INFO` (`ff_read_riff_info` +
//! `ff_riff_write_info`), `bext` broadcast extension (`wav_parse_bext_tag` +
//! `bwf_write_bext_chunk`) and `cue `/`adtl` chapters (`wav_read_header`).
//!
//! Fixture bytes live under `tests/list_info/` and were produced at dev time
//! from a deterministic 64-sample S16LE mono 8 kHz payload (`payload.raw`,
//! sample i = (i*37 - 1000) mod 30000) with:
//!
//! ```text
//! ffmpeg -f s16le -ar 8000 -ac 1 -i payload.raw -c:a pcm_s16le -fflags +bitexact \
//!   -metadata title=Hello -metadata artist=World -metadata comment="A comment" \
//!   -metadata copyright="(c) 2026" -metadata date=2024-12-19 -metadata genre=Rock \
//!   -metadata language=eng -metadata album="An Album" -metadata track=3 \
//!   -metadata timecode=01:02:03:04 -metadata encoded_by=Me meta_generic.wav
//! ffmpeg ... -metadata title="Café ☃" -metadata comment=odd meta_utf8.wav
//! ffmpeg ... -rf64 always -metadata title=Hello -metadata artist=World meta_rf64.wav
//! ffmpeg ... -metadata ISBJ=Subject -metadata inam=lower -metadata IKEY=kw meta_native.wav
//! ffmpeg ... -fflags +bitexact -write_bext 1 -metadata description="A description" \
//!   -metadata originator=Orig -metadata originator_reference=OrigRef \
//!   -metadata origination_date=2024-12-19 -metadata origination_time=01:02:03 \
//!   -metadata time_reference=123456 -metadata umid=0x0123... (64 hex) \
//!   -metadata coding_history="A=PCM,F=8000,W=16,M=mono" bext/bext.wav
//! ```
//!
//! `chapters/chapters.wav` was assembled by hand (fmt, `cue ` with ids 1/3/7 at
//! sample offsets 800/1600/3200, `LIST`/`adtl` `labl` titles Intro/Middle/End,
//! data); ffprobe 9.1 reports the three chapters with `time_base 1/8000`.
//!
//! `meta_trailing.wav` is `meta_generic.wav` with the `LIST` chunk moved after
//! `data` (same RIFF size); ffprobe 9.1 reports the identical tags for it,
//! which exercises the post-`data` header scan.
//!
//! `rf64/rf64_always.wav` is the same 64-sample payload written with
//! `-rf64 always -fflags +bitexact`: RF64 header, 28-byte `ds64`
//! (riff size 200, data size 128, sample count 64), `data` size
//! `0xFFFFFFFF`. It is both a demux fixture and the byte-exact oracle for
//! [`WavMuxer::patch_trailer`] (upstream `wav_write_trailer`).
//!
//! `xma2/xma2.wav` was assembled by hand (XMA2 chunk before `fmt `, version 3,
//! one stream, 48 kHz, 960 samples, 2 channels, 36-byte extradata, 8 bytes of
//! `data`); ffprobe 9.1 reports codec `xma2`, `time_base 1/48000`,
//! `duration_ts 960`, `channels 2`, `extradata_size 36` and a single 8-byte
//! packet at pos 88.
//!
//! `smv/smv.wav` was assembled by hand (PCM s16 mono 8 kHz `fmt `, 16-byte
//! `data`, then `SMV0` with the ASCII "0200" size, version 0, 320x240,
//! block size 32, 25 fps, 100 frames, 2 frames/JPEG, two 32-byte video
//! blocks); ffprobe 9.1 reports a second `smvjpeg` stream, 320x240,
//! `time_base 1/25`, `duration_ts 100`, `extradata_size 4`.
//!
//! `sample_count/*.wav` were produced by ffmpeg 9.1 from a 0.05 s 8 kHz sine:
//!
//! ```text
//! ffmpeg -f lavfi -i sine=frequency=440:sample_rate=8000:duration=0.05 \
//!   -c:a adpcm_ms -ac 2 -fflags +bitexact adpcm_ms_stereo.wav
//! ffmpeg ... -c:a adpcm_ima_wav -ac 1 -fflags +bitexact adpcm_ima_mono.wav
//! ffmpeg ... -c:a pcm_u8 -ac 3 -fflags +bitexact pcm_u8_3ch.wav
//! ```
//!
//! Their ffprobe `duration_ts` (1024 / 2048 / 400) is wavdec.c's
//! `sample_count` (`fact` counts are rejected by the wrong-count check and
//! recomputed from the data size).
//!
//! Expected metadata below is ffprobe 9.1's `format_tags` output; packet
//! tuples `(size, pts, dts, duration, pos)` are ffprobe's packet fields.
//! Stream durations are wavdec.c's `sample_count` (`ffprobe duration_ts`);
//! `meta_generic.wav` is also the byte-exact mux oracle: our muxer + the
//! seekable size patch must reproduce the file ffmpeg wrote.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::{AVCodecParameters, ChannelLayout};
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_formats_wav::mux::patch_sizes;
use rustmpeg_formats_wav::{WavDemuxer, WavMuxer};
use rustmpeg_util::opt::{av_dict_set, AVDictionary};
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational, AV_NOPTS_VALUE, AV_SAMPLE_FMT_S16};

/// (size, pts, dts, duration, pos)
type Pkt = (usize, i64, i64, i64, i64);

struct Fixture {
    name: &'static str,
    bytes: &'static [u8],
    /// Generic metadata after `ff_metadata_conv(..., ff_riff_info_conv)`.
    tags: &'static [(&'static str, &'static str)],
    /// `st->duration` from wavdec.c's sample_count (ffprobe `duration_ts`).
    duration: i64,
    packets: &'static [Pkt],
}

const GENERIC_TAGS: &[(&str, &str)] = &[
    ("artist", "World"),
    ("comment", "A comment"),
    ("copyright", "(c) 2026"),
    ("date", "2024-12-19"),
    ("genre", "Rock"),
    ("language", "eng"),
    ("title", "Hello"),
    ("album", "An Album"),
    ("track", "3"),
    ("timecode", "01:02:03:04"),
    ("encoded_by", "Me"),
];

const FIXTURES: &[Fixture] = &[
    Fixture {
        name: "meta_generic.wav",
        bytes: include_bytes!("list_info/meta_generic.wav"),
        tags: GENERIC_TAGS,
        duration: 64,
        packets: &[(128, 0, 0, 64, 226)],
    },
    Fixture {
        name: "meta_trailing.wav",
        bytes: include_bytes!("list_info/meta_trailing.wav"),
        tags: GENERIC_TAGS,
        duration: 64,
        packets: &[(128, 0, 0, 64, 44)],
    },
    Fixture {
        name: "meta_utf8.wav",
        bytes: include_bytes!("list_info/meta_utf8.wav"),
        tags: &[("comment", "odd"), ("title", "Café ☃")],
        duration: 64,
        packets: &[(128, 0, 0, 64, 86)],
    },
    Fixture {
        name: "meta_native.wav",
        bytes: include_bytes!("list_info/meta_native.wav"),
        // IKEY/ISBJ have no generic mapping and keep their native names;
        // the lowercase "inam" entry is never written (AV_DICT_MATCH_CASE).
        tags: &[("IKEY", "kw"), ("ISBJ", "Subject")],
        duration: 64,
        packets: &[(128, 0, 0, 64, 84)],
    },
    Fixture {
        name: "meta_rf64.wav",
        bytes: include_bytes!("list_info/meta_rf64.wav"),
        tags: &[("artist", "World"), ("title", "Hello")],
        // ds64 data size = 128, on-disk data size is 0xFFFFFFFF.
        duration: 64,
        packets: &[(128, 0, 0, 64, 120)],
    },
    Fixture {
        name: "rf64_always.wav",
        bytes: include_bytes!("rf64/rf64_always.wav"),
        tags: &[],
        // ds64 data size = 128, on-disk data size is 0xFFFFFFFF.
        duration: 64,
        packets: &[(128, 0, 0, 64, 80)],
    },
    Fixture {
        name: "bext.wav",
        bytes: include_bytes!("bext/bext.wav"),
        // bext names after wav_metadata_conv (description -> comment,
        // originator -> encoded_by, origination_date -> date,
        // origination_time -> creation_time); the rest has no generic name.
        tags: &[
            ("comment", "A description"),
            ("encoded_by", "Orig"),
            ("originator_reference", "OrigRef"),
            ("date", "2024-12-19"),
            ("creation_time", "01:02:03"),
            ("time_reference", "123456"),
            ("umid", "0x0123456789ABCDEF0123456789ABCDEF0123456789ABCDEF0123456789ABCDEF"),
            ("coding_history", "A=PCM,F=8000,W=16,M=mono"),
        ],
        duration: 64,
        packets: &[(128, 0, 0, 64, 680)],
    },
];

fn tag_pairs(m: &Option<AVDictionary>) -> Vec<(String, String)> {
    m.as_ref()
        .map(|d| {
            d.entries()
                .iter()
                .map(|e| (e.key.clone(), e.value.clone().unwrap_or_default()))
                .collect()
        })
        .unwrap_or_default()
}

fn demux(bytes: &[u8]) -> (AVFormatContext, WavDemuxer, MemoryIo) {
    let mut demux = WavDemuxer::new();
    let mut ctx = AVFormatContext::new("fixture.wav");
    let mut io = MemoryIo::from_slice(bytes);
    demux.read_header(&mut ctx, &mut io).expect("read_header");
    (ctx, demux, io)
}

fn read_packets(demux: &mut WavDemuxer, ctx: &mut AVFormatContext, io: &mut MemoryIo) -> Vec<Pkt> {
    let mut out = Vec::new();
    loop {
        match demux.read_packet(ctx, io) {
            Ok(p) => out.push((p.size(), p.pts, p.dts, p.duration, p.pos)),
            Err(e) => {
                assert_eq!(e, AVERROR_EOF, "unexpected read error");
                break;
            }
        }
    }
    out
}

#[test]
fn demux_list_info_matches_ffprobe() {
    for f in FIXTURES {
        let (mut ctx, mut demux, mut io) = demux(f.bytes);
        let expected: Vec<(String, String)> = f
            .tags
            .iter()
            .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
            .collect();
        assert_eq!(tag_pairs(&ctx.metadata), expected, "{} metadata", f.name);
        let packets = read_packets(&mut demux, &mut ctx, &mut io);
        assert_eq!(&packets[..], f.packets, "{} packets", f.name);
        let par = &ctx.streams[0].codecpar;
        assert_eq!(par.codec_id, AV_CODEC_ID_PCM_S16LE, "{}", f.name);
        assert_eq!(par.sample_rate, 8000, "{}", f.name);
        assert_eq!(par.ch_layout.nb_channels, 1, "{}", f.name);
        assert_eq!(par.block_align, 2, "{}", f.name);
        // wavdec.c sample_count -> st->duration; ffprobe reports duration_ts.
        assert_eq!(ctx.streams[0].duration, f.duration, "{} duration", f.name);
    }
}

/// `sample_count` oracle: real WAV files muxed by ffmpeg 9.1 (see module
/// docs) whose ffprobe `duration_ts` is wavdec.c's sample_count.
#[test]
fn demux_sample_count_matches_ffprobe() {
    let fixtures: &[(&str, &[u8], i32, i32, i64)] = &[
        // fact 400 is rejected (8192 bits / 400 / 2 ch > 4 + 1), then the
        // data-size path yields 1024.
        (
            "adpcm_ms_stereo.wav",
            include_bytes!("sample_count/adpcm_ms_stereo.wav"),
            AV_CODEC_ID_ADPCM_MS,
            2,
            1024,
        ),
        // fact 400 rejected, data-size path: 8192 / 4 = 2048.
        (
            "adpcm_ima_mono.wav",
            include_bytes!("sample_count/adpcm_ima_mono.wav"),
            AV_CODEC_ID_ADPCM_IMA_WAV,
            1,
            2048,
        ),
        // WAVE_FORMAT_EXTENSIBLE PCM u8 3ch: 1200 * 8 / (3 * 8) = 400.
        (
            "pcm_u8_3ch.wav",
            include_bytes!("sample_count/pcm_u8_3ch.wav"),
            AV_CODEC_ID_PCM_U8,
            3,
            400,
        ),
    ];
    for (name, bytes, codec, channels, duration) in fixtures {
        let (ctx, _, _) = demux(bytes);
        assert_eq!(ctx.streams[0].codecpar.codec_id, *codec, "{name} codec");
        assert_eq!(
            ctx.streams[0].codecpar.ch_layout.nb_channels, *channels,
            "{name} channels"
        );
        assert_eq!(
            ctx.streams[0].duration, *duration,
            "{name} duration (ffprobe duration_ts)"
        );
    }
}

/// Find `(payload_offset, size)` of the first top-level chunk with `tag`.
fn find_chunk(b: &[u8], tag: &[u8; 4]) -> Option<(usize, usize)> {
    let mut p = 12usize;
    while p + 8 <= b.len() {
        let id = &b[p..p + 4];
        let size = u32::from_le_bytes([b[p + 4], b[p + 5], b[p + 6], b[p + 7]]) as usize;
        if id == tag {
            return Some((p + 8, size));
        }
        p += 8 + size + (size & 1);
    }
    None
}

#[test]
fn mux_list_info_byte_identical_to_ffmpeg() {
    let oracle = FIXTURES[0].bytes;
    let (data_off, data_len) = find_chunk(oracle, b"data").expect("data chunk");

    // Deliberately scrambled insertion order: the muxer writes in riff_tags
    // table order, not dictionary order.
    let mut meta: Option<AVDictionary> = None;
    for (k, v) in [
        ("title", "Hello"),
        ("track", "3"),
        ("artist", "World"),
        ("encoded_by", "Me"),
        ("comment", "A comment"),
        ("timecode", "01:02:03:04"),
        ("copyright", "(c) 2026"),
        ("album", "An Album"),
        ("date", "2024-12-19"),
        ("language", "eng"),
        ("genre", "Rock"),
    ] {
        av_dict_set(&mut meta, Some(k), Some(v), 0);
    }

    let mut ctx = AVFormatContext::new("out.wav");
    {
        let st = ctx.new_stream();
        st.codecpar = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S16LE);
        st.codecpar.codec_tag = 0x0001;
        st.codecpar.sample_rate = 8000;
        st.codecpar.ch_layout = ChannelLayout { mask: 0, nb_channels: 1 };
        st.codecpar.block_align = 2;
        st.codecpar.format = AV_SAMPLE_FMT_S16;
        st.time_base = AVRational::new(1, 8000);
    }
    ctx.metadata = meta;

    let mut io = MemoryIo::new_writable();
    let mut mux = WavMuxer::new();
    mux.write_header(&mut ctx, &mut io).expect("write_header");
    let converted = tag_pairs(&ctx.metadata);
    assert!(
        converted.iter().all(|(k, _)| k.starts_with('I')),
        "metadata converted in place: {converted:?}"
    );
    let data_pos = mux.data_pos();

    let mut pkt = AVPacket::new(&oracle[data_off..data_off + data_len]);
    pkt.pts = 0;
    pkt.dts = 0;
    pkt.duration = 64;
    pkt.time_base = AVRational::new(1, 8000);
    mux.write_packet(&mut ctx, &mut io, &pkt).expect("write_packet");
    mux.write_trailer(&mut ctx, &mut io).expect("write_trailer");

    let mut out = io.into_bytes();
    patch_sizes(&mut out, data_pos);
    assert_eq!(out, oracle, "muxed WAV is not byte-identical to ffmpeg 9.1");
}

#[test]
fn mux_without_metadata_writes_no_list() {
    let mut ctx = AVFormatContext::new("out.wav");
    {
        let st = ctx.new_stream();
        st.codecpar = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S16LE);
        st.codecpar.codec_tag = 0x0001;
        st.codecpar.sample_rate = 8000;
        st.codecpar.ch_layout = ChannelLayout { mask: 0, nb_channels: 1 };
        st.codecpar.block_align = 2;
    }
    let mut io = MemoryIo::new_writable();
    let mut mux = WavMuxer::new();
    mux.write_header(&mut ctx, &mut io).unwrap();
    let b = io.into_bytes();
    assert!(!b.windows(4).any(|w| w == b"LIST"));
    assert!(b.windows(4).any(|w| w == b"data"));
}

/// Assemble a minimal RIFF/WAVE file with the given chunks after `fmt `.
fn build_wav(extra: &[(&[u8; 4], &[u8])]) -> Vec<u8> {
    let mut fmt = Vec::new();
    fmt.extend_from_slice(&1u16.to_le_bytes()); // PCM
    fmt.extend_from_slice(&1u16.to_le_bytes()); // mono
    fmt.extend_from_slice(&8000u32.to_le_bytes());
    fmt.extend_from_slice(&16000u32.to_le_bytes());
    fmt.extend_from_slice(&2u16.to_le_bytes());
    fmt.extend_from_slice(&16u16.to_le_bytes());

    let mut body = Vec::new();
    body.extend_from_slice(b"WAVE");
    body.extend_from_slice(b"fmt ");
    body.extend_from_slice(&(fmt.len() as u32).to_le_bytes());
    body.extend_from_slice(&fmt);
    for (tag, payload) in extra {
        body.extend_from_slice(*tag);
        body.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        body.extend_from_slice(payload);
        if payload.len() & 1 != 0 {
            body.push(0);
        }
    }
    body.extend_from_slice(b"data");
    body.extend_from_slice(&4u32.to_le_bytes());
    body.extend_from_slice(&1i16.to_le_bytes());
    body.extend_from_slice(&2i16.to_le_bytes());

    let mut out = Vec::new();
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(body.len() as u32).to_le_bytes());
    out.extend_from_slice(&body);
    out
}

#[test]
fn demux_list_with_non_info_type_is_skipped() {
    let wav = build_wav(&[(b"LIST", b"adtl\x04\x00\x00\x00")]);
    let (mut ctx, mut demux, mut io) = demux(&wav);
    assert!(tag_pairs(&ctx.metadata).is_empty());
    let packets = read_packets(&mut demux, &mut ctx, &mut io);
    assert_eq!(packets.len(), 1);
}

#[test]
fn demux_list_shorter_than_four_returns_invalid_data() {
    let wav = build_wav(&[(b"LIST", b"IN")]);
    let mut demux = WavDemuxer::new();
    let mut ctx = AVFormatContext::new("short.wav");
    let mut io = MemoryIo::from_slice(&wav);
    assert_eq!(
        demux.read_header(&mut ctx, &mut io).unwrap_err(),
        AVERROR_INVALIDDATA
    );
}

#[test]
fn demux_truncated_info_subchunk_is_ignored_like_upstream() {
    // LIST/INFO payload: "INAM" + a bogus 100-byte size. ff_read_riff_info
    // fails (backstep recovery also fails) but wav_read_header ignores the
    // return value, so the file still demuxes with no metadata.
    let mut payload = Vec::new();
    payload.extend_from_slice(b"INFO");
    payload.extend_from_slice(b"INAM");
    payload.extend_from_slice(&100u32.to_le_bytes());
    let wav = build_wav(&[(b"LIST", &payload)]);
    let (mut ctx, mut demux, mut io) = demux(&wav);
    assert!(tag_pairs(&ctx.metadata).is_empty());
    assert_eq!(read_packets(&mut demux, &mut ctx, &mut io).len(), 1);
}

/// `bext` muxer oracle: the same metadata ffmpeg 9.1 was given for
/// `bext/bext.wav`, through our `write_bext_chunk` + header/trailer.
#[test]
fn mux_bext_byte_identical_to_ffmpeg() {
    let oracle = include_bytes!("bext/bext.wav");
    let (data_off, data_len) = find_chunk(oracle, b"data").expect("data chunk");

    let mut meta: Option<AVDictionary> = None;
    for (k, v) in [
        ("description", "A description"),
        ("originator", "Orig"),
        ("originator_reference", "OrigRef"),
        ("origination_date", "2024-12-19"),
        ("origination_time", "01:02:03"),
        ("time_reference", "123456"),
        ("umid", "0x0123456789ABCDEF0123456789ABCDEF0123456789ABCDEF0123456789ABCDEF"),
        ("coding_history", "A=PCM,F=8000,W=16,M=mono"),
    ] {
        av_dict_set(&mut meta, Some(k), Some(v), 0);
    }

    let mut ctx = AVFormatContext::new("out.wav");
    {
        let st = ctx.new_stream();
        st.codecpar = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S16LE);
        st.codecpar.codec_tag = 0x0001;
        st.codecpar.sample_rate = 8000;
        st.codecpar.ch_layout = ChannelLayout { mask: 0, nb_channels: 1 };
        st.codecpar.block_align = 2;
        st.codecpar.format = AV_SAMPLE_FMT_S16;
        st.time_base = AVRational::new(1, 8000);
    }
    ctx.metadata = meta;

    let mut io = MemoryIo::new_writable();
    let mut mux = WavMuxer::new();
    mux.set_write_bext(true);
    mux.write_header(&mut ctx, &mut io).expect("write_header");
    let data_pos = mux.data_pos();

    let mut pkt = AVPacket::new(&oracle[data_off..data_off + data_len]);
    pkt.pts = 0;
    pkt.dts = 0;
    pkt.duration = 64;
    pkt.time_base = AVRational::new(1, 8000);
    mux.write_packet(&mut ctx, &mut io, &pkt).expect("write_packet");
    mux.write_trailer(&mut ctx, &mut io).expect("write_trailer");

    let mut out = io.into_bytes();
    patch_sizes(&mut out, data_pos);
    assert_eq!(out, oracle, "muxed bext WAV is not byte-identical to ffmpeg 9.1");
}

/// Chapter oracle: `chapters/chapters.wav` (hand-built `cue ` + `adtl` `labl`,
/// see the module docs) must demux exactly as ffprobe 9.1 reports it.
#[test]
fn demux_cue_adtl_chapters_matches_ffprobe() {
    let bytes = include_bytes!("chapters/chapters.wav");
    let (mut ctx, mut demux, mut io) = demux(bytes);

    let expected: [(i64, i64, &str); 3] = [(1, 800, "Intro"), (3, 1600, "Middle"), (7, 3200, "End")];
    assert_eq!(ctx.chapters.len(), expected.len(), "chapter count");
    for (ch, (id, start, title)) in ctx.chapters.iter().zip(expected) {
        assert_eq!(ch.id, id, "chapter id");
        assert_eq!(ch.time_base, AVRational::new(1, 8000), "chapter time_base");
        assert_eq!(ch.start, start, "chapter start");
        // avpriv_new_chapter() stores AV_NOPTS_VALUE for the end.
        assert_eq!(ch.end, AV_NOPTS_VALUE, "chapter end");
        assert_eq!(
            ch.metadata,
            vec![("title".to_string(), title.to_string())],
            "chapter title"
        );
    }

    let packets = read_packets(&mut demux, &mut ctx, &mut io);
    assert_eq!(packets, vec![(4, 0, 0, 2, 194)]);
    // 4 bytes of s16 mono -> sample_count = 32 / 16 = 2 (ffprobe duration_ts).
    assert_eq!(ctx.streams[0].duration, 2);
}

/// `cue ` chunk payload: per entry (dwName, dwPosition, 'data', dwChunkStart,
/// dwBlockAlign, dwSampleOffset).
fn cue_chunk(entries: &[(u32, u32)]) -> Vec<u8> {
    let mut p = Vec::new();
    p.extend_from_slice(&(entries.len() as u32).to_le_bytes());
    for (id, off) in entries {
        p.extend_from_slice(&id.to_le_bytes());
        p.extend_from_slice(&off.to_le_bytes());
        p.extend_from_slice(b"data");
        p.extend_from_slice(&0u32.to_le_bytes());
        p.extend_from_slice(&0u32.to_le_bytes());
        p.extend_from_slice(&off.to_le_bytes());
    }
    p
}

/// `LIST`/`adtl` payload with one `labl` subchunk per entry (padded).
fn adtl_chunk(entries: &[(u32, &str)]) -> Vec<u8> {
    let mut p = Vec::new();
    p.extend_from_slice(b"adtl");
    for (id, text) in entries {
        let mut lab = Vec::new();
        lab.extend_from_slice(&id.to_le_bytes());
        lab.extend_from_slice(text.as_bytes());
        lab.push(0);
        p.extend_from_slice(b"labl");
        p.extend_from_slice(&(lab.len() as u32).to_le_bytes());
        p.extend_from_slice(&lab);
        if lab.len() & 1 != 0 {
            p.push(0);
        }
    }
    p
}

/// wavdec.c only consumes `adtl` when at least one chapter already exists:
/// an `adtl` before `cue ` attaches nothing.
#[test]
fn demux_adtl_before_cue_is_ignored() {
    let adtl = adtl_chunk(&[(1, "Early")]);
    let cue = cue_chunk(&[(1, 800)]);
    let wav = build_wav(&[(b"LIST", &adtl), (b"cue ", &cue)]);
    let (ctx, _, _) = demux(&wav);
    assert_eq!(ctx.chapters.len(), 1);
    assert_eq!(ctx.chapters[0].start, 800);
    assert!(ctx.chapters[0].metadata.is_empty(), "no title before cue");
}

/// Two cue entries with the same id update the same chapter in place.
#[test]
fn demux_duplicate_cue_id_replaces_chapter() {
    let cue = cue_chunk(&[(5, 100), (5, 200)]);
    let wav = build_wav(&[(b"cue ", &cue)]);
    let (ctx, _, _) = demux(&wav);
    assert_eq!(ctx.chapters.len(), 1);
    assert_eq!(ctx.chapters[0].id, 5);
    assert_eq!(ctx.chapters[0].start, 200);
}

/// An odd-length `labl` payload is followed by a pad byte; the next `labl`
/// must still be read correctly (wavdec skips to the next even offset).
#[test]
fn demux_adtl_odd_label_padding() {
    let cue = cue_chunk(&[(1, 10), (2, 20)]);
    let adtl = adtl_chunk(&[(1, "Odd!"), (2, "Even")]);
    let wav = build_wav(&[(b"cue ", &cue), (b"LIST", &adtl)]);
    let (ctx, _, _) = demux(&wav);
    assert_eq!(ctx.chapters.len(), 2);
    assert_eq!(ctx.chapters[0].metadata, vec![("title".to_string(), "Odd!".to_string())]);
    assert_eq!(ctx.chapters[1].metadata, vec![("title".to_string(), "Even".to_string())]);
}

/// RF64 muxer oracle: the `-rf64 always` header plus the
/// `wav_write_trailer` ds64 rewrite must reproduce ffmpeg 9.1's file byte for
/// byte (riff size 200, data size 128, sample count 64, data size field -1).
#[test]
fn mux_rf64_always_byte_identical_to_ffmpeg() {
    let oracle = include_bytes!("rf64/rf64_always.wav");
    let (data_off, _) = find_chunk(oracle, b"data").expect("data chunk");
    // The on-disk data size is 0xFFFFFFFF; the payload runs to EOF.
    let payload = &oracle[data_off..];

    let mut ctx = AVFormatContext::new("out.wav");
    {
        let st = ctx.new_stream();
        st.codecpar = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S16LE);
        st.codecpar.codec_tag = 0x0001;
        st.codecpar.sample_rate = 8000;
        st.codecpar.ch_layout = ChannelLayout { mask: 0, nb_channels: 1 };
        st.codecpar.block_align = 2;
        st.codecpar.format = AV_SAMPLE_FMT_S16;
        st.time_base = AVRational::new(1, 8000);
    }

    let mut io = MemoryIo::new_writable();
    let mut mux = WavMuxer::new();
    mux.set_rf64(rustmpeg_formats_wav::mux::RF64_ALWAYS);
    mux.write_header(&mut ctx, &mut io).expect("write_header");

    let mut pkt = AVPacket::new(payload);
    pkt.pts = 0;
    pkt.dts = 0;
    pkt.duration = 64;
    pkt.time_base = AVRational::new(1, 8000);
    mux.write_packet(&mut ctx, &mut io, &pkt).expect("write_packet");

    let mut out = io.into_bytes();
    mux.patch_trailer(&mut out, &ctx.streams[0].codecpar, AVRational::new(1, 8000))
        .expect("patch_trailer");
    assert_eq!(out, oracle, "muxed RF64 WAV is not byte-identical to ffmpeg 9.1");
}

/// XMA2 oracle: hand-built XMA2-before-fmt file (see module docs) compared
/// against ffprobe 9.1's stream fields and packet.
#[test]
fn demux_xma2_matches_ffprobe() {
    let bytes = include_bytes!("xma2/xma2.wav");
    let (mut ctx, mut demux, mut io) = demux(bytes);
    {
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_XMA2, "codec");
        assert_eq!(st.codecpar.sample_rate, 48000, "rate");
        assert_eq!(st.codecpar.ch_layout.nb_channels, 2, "channels");
        assert_eq!(st.codecpar.ch_layout.mask, 0, "layout unspecified");
        assert_eq!(st.codecpar.block_align, 2048, "XMA block align");
        assert_eq!(st.codecpar.extradata.len(), 36, "extradata = whole XMA2 tag");
        assert_eq!(st.time_base, AVRational::new(1, 48000), "time base");
        assert_eq!(st.duration, 960, "duration from the XMA2 tag");
    }
    let packets = read_packets(&mut demux, &mut ctx, &mut io);
    // ffprobe: one packet size=8 pos=88 with no pts/duration (upstream
    // wav_read_packet sets neither; this port reports the accumulated sample
    // position 0 and a block-align duration of 0).
    assert_eq!(packets, vec![(8, 0, 0, 0, 88)]);
}

/// SMV0 oracle: hand-built SMV file (`tests/smv/smv.wav`: RIFF/WAVE,
/// fmt (PCM s16 mono 8 kHz), 16-byte `data`, then an `SMV0` chunk whose size
/// field is the ASCII "0200" (`MKTAG('0','2','0','0')`) and whose payload is
/// version 0, 320x240, `size1` 13, block size 32, 25 fps, 100 frames,
/// 2 frames/JPEG, followed by two 32-byte blocks (u24 size + fake JPEG).
/// ffprobe 9.1 reports a second stream `smvjpeg` 320x240, `tbn 25`,
/// `duration_ts 100`, `extradata_size 4`.
///
/// Packet-level note: ffprobe only surfaces the audio packet for this file.
/// The SMVJPEG stream cannot be fully opened (the fake JPEG has no valid
/// pixel format), so the packets consumed during `avformat_find_stream_info`
/// are dropped by the generic layer. The wavdec-level packet sequence is
/// asserted here instead.
#[test]
fn demux_smv0_matches_ffprobe() {
    let bytes = include_bytes!("smv/smv.wav");
    let (mut ctx, mut demux, mut io) = demux(bytes);
    assert_eq!(ctx.streams.len(), 2, "audio + SMV video stream");
    let vst = &ctx.streams[1];
    assert_eq!(vst.codecpar.codec_type, AVMEDIA_TYPE_VIDEO);
    assert_eq!(vst.codecpar.codec_id, AV_CODEC_ID_SMVJPEG);
    assert_eq!((vst.codecpar.width, vst.codecpar.height), (320, 240));
    assert_eq!(vst.time_base, AVRational::new(1, 25), "avpriv_set_pts_info(vst, 32, 1, 25)");
    assert_eq!(vst.duration, 100, "video duration");
    assert_eq!(vst.codecpar.extradata, 2u32.to_le_bytes(), "frames per jpeg");
    // The audio stream's wavdec-level duration is 8 samples; ffprobe shows
    // its duration_ts as 32000 instead because fill_all_stream_timings()
    // overwrites it with the 4-second container duration (a generic-layer
    // behavior, not wavdec.c).
    assert_eq!(ctx.streams[0].duration, 8, "audio duration from the data size");

    let packets = read_packets(&mut demux, &mut ctx, &mut io);
    assert_eq!(
        packets,
        vec![(10, 0, 0, 2, 99), (16, 0, 0, 8, 44), (12, 2, 2, 2, 131)],
        "video block 0, audio packet, video block 1 (wavdec interleaving)"
    );
}
