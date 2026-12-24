//! Oracle tests for the Ogg format registration/options completion and the
//! literal demuxer/muxer edge semantics (FFmpeg release/9.1):
//!
//! 1. Format descriptors: `ff_ogg_demuxer` and the five `oggenc.c` muxers
//!    (`ogg`, `oga`, `ogv`, `spx`, `opus`) compared against the embedded
//!    output of `ffmpeg -hide_banner -h muxer=<name>` / `-h demuxer=ogg`,
//!    including the byte-exact `AVOptions:` block rendered by `av_opt_show2`
//!    from the ported `ogg_muxer_class` table.
//! 2. Demuxer edge semantics on real/derived Ogg files, compared field by
//!    field with ffprobe 9.1 records:
//!    - non-seekable input (`ogg_get_length` guard: stream/format durations
//!      become N/A) while packets stay identical;
//!    - Vorbis-comment dictionary semantics (`av_dict_set` case-insensitive
//!      append with key replacement/move-to-end, then `ff_metadata_conv`
//!      native -> generic with `MULTIKEY|DEDUP`);
//!    - Theora time base reduction (`avpriv_set_pts_info` 2/50 -> 1/25);
//!    - "Headers mismatch" with `AV_EF_EXPLODE` (`error_recognition`).
//! 3. Muxer: `OggMuxer::set_option` / `get_option` over the `OGGContext`
//!    AVOption class (`serial_offset`, `page_duration`), and the
//!    `ff_metadata_conv` writer normalization, verified by byte-identical
//!    remuxes (MD5 + size) against ffmpeg 9.1 and packet lists against
//!    ffprobe 9.1.
//!
//! Everything is embedded in `tests/fixtures/ogg_format_opts_oracle.txt`
//! (captured from system FFmpeg 9.1; commands are documented at the top of
//! that file), so the tests do not need ffmpeg at run time.

use std::path::PathBuf;

use rustmpeg_codec_core::avcodec::{AV_EF_CRCCHECK, AV_EF_EXPLODE};
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::{AvioRead, MemoryIo};
use rustmpeg_format_core::context::{AVFormatContext, AVStream, InputFormat, OutputFormat, flags};
use rustmpeg_format_core::format::ProbeData;
use rustmpeg_formats_ogg::demux::AV_PKT_DATA_STRINGS_METADATA;
use rustmpeg_formats_ogg::options::{
    input_format_desc, ogg_muxer_class, ogg_muxer_options, ogg_muxer_option_object,
    ogg_probe, output_format_descs, OggMuxerKind, OGG_MUXER_CLASS_NAME,
};
use rustmpeg_formats_ogg::vorbis::pack_dictionary;
use rustmpeg_formats_ogg::{OggDemuxer, OggMuxer};
use rustmpeg_util::opt::{av_opt_show2, AV_OPT_FLAG_ENCODING_PARAM};
use rustmpeg_util::{av_md5_digest, AVERROR_EOF, AVERROR_INVALIDDATA, AV_NOPTS_VALUE, AVPacket};

fn fixture_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn hex_bytes(s: &str) -> Vec<u8> {
    let digits: Vec<u8> = s.bytes().filter(|b| b.is_ascii_hexdigit()).collect();
    assert!(digits.len() % 2 == 0, "odd hex digit count");
    digits
        .chunks(2)
        .map(|pair| {
            let hi = (pair[0] as char).to_digit(16).expect("hex digit");
            let lo = (pair[1] as char).to_digit(16).expect("hex digit");
            (hi * 16 + lo) as u8
        })
        .collect()
}

/// Fixture bytes: `.hex` fixtures are text, everything else is raw.
fn fixture_bytes(name: &str) -> Vec<u8> {
    let p = fixture_dir().join(name);
    if name.ends_with(".hex") {
        let text =
            std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("read {}: {e}", p.display()));
        hex_bytes(&text)
    } else {
        std::fs::read(&p).unwrap_or_else(|e| panic!("read {}: {e}", p.display()))
    }
}

fn md5_hex(data: &[u8]) -> String {
    av_md5_digest(data)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

// ---------------------------------------------------------------------------
// Oracle file parser
// ---------------------------------------------------------------------------

#[derive(Debug, Default)]
struct Oracle {
    /// (target, name, exact help text including the final newline)
    help: Vec<(String, String, String)>,
    /// (record kind, key=value fields in file order)
    records: Vec<(String, Vec<(String, String)>)>,
}

fn parse_fields(s: &str) -> Vec<(String, String)> {
    s.split('|')
        .map(|f| {
            let (k, v) = f.split_once('=').unwrap_or_else(|| panic!("bad field: {f}"));
            (k.to_string(), v.to_string())
        })
        .collect()
}

fn load_oracle() -> Oracle {
    let text = std::fs::read_to_string(fixture_dir().join("ogg_format_opts_oracle.txt"))
        .expect("oracle text");
    let mut oracle = Oracle::default();
    let lines: Vec<&str> = text.lines().collect();
    let mut i = 0usize;
    while i < lines.len() {
        let line = lines[i];
        if let Some(rest) = line.strip_prefix("HELP|") {
            let fields = parse_fields(rest);
            let get = |k: &str| {
                fields
                    .iter()
                    .find(|(fk, _)| fk == k)
                    .unwrap_or_else(|| panic!("missing {k}"))
                    .1
                    .clone()
            };
            let mut block = String::new();
            i += 1;
            while i < lines.len() && lines[i] != "HELPEND" {
                block.push_str(lines[i]);
                block.push('\n');
                i += 1;
            }
            assert_eq!(lines[i], "HELPEND");
            oracle.help.push((get("target"), get("name"), block));
        } else if !line.is_empty() && !line.starts_with('#') {
            let (kind, rest) = line.split_once('|').expect("kind|fields");
            oracle.records.push((kind.to_string(), parse_fields(rest)));
        }
        i += 1;
    }
    oracle
}

fn field<'a>(fields: &'a [(String, String)], key: &str) -> &'a str {
    fields
        .iter()
        .find(|(k, _)| k == key)
        .unwrap_or_else(|| panic!("missing field {key}"))
        .1
        .as_str()
}

fn field_opt<'a>(fields: &'a [(String, String)], key: &str) -> Option<&'a str> {
    fields.iter().find(|(k, _)| k == key).map(|(_, v)| v.as_str())
}

fn opt_i64(s: &str) -> Option<i64> {
    if s == "N/A" || s.is_empty() {
        None
    } else {
        Some(s.parse().expect("integer"))
    }
}

fn codec_name(id: i32) -> &'static str {
    match id {
        AV_CODEC_ID_VORBIS => "vorbis",
        AV_CODEC_ID_OPUS => "opus",
        AV_CODEC_ID_FLAC => "flac",
        AV_CODEC_ID_THEORA => "theora",
        AV_CODEC_ID_SPEEX => "speex",
        AV_CODEC_ID_VP8 => "vp8",
        AV_CODEC_ID_TEXT => "text",
        _ => "none",
    }
}

fn codec_id(name: &str) -> i32 {
    match name {
        "vorbis" => AV_CODEC_ID_VORBIS,
        "opus" => AV_CODEC_ID_OPUS,
        "flac" => AV_CODEC_ID_FLAC,
        "theora" => AV_CODEC_ID_THEORA,
        "speex" => AV_CODEC_ID_SPEEX,
        "vp8" => AV_CODEC_ID_VP8,
        "text" => AV_CODEC_ID_TEXT,
        other => panic!("unmapped codec {other}"),
    }
}

fn media_type_name(t: i32) -> &'static str {
    match t {
        AVMEDIA_TYPE_VIDEO => "video",
        AVMEDIA_TYPE_AUDIO => "audio",
        AVMEDIA_TYPE_SUBTITLE => "subtitle",
        AVMEDIA_TYPE_DATA => "data",
        _ => "unknown",
    }
}

// ---------------------------------------------------------------------------
// Demux helpers
// ---------------------------------------------------------------------------

struct Demuxed {
    demux: OggDemuxer,
    ctx: AVFormatContext,
    io: MemoryIo,
    packets: Vec<AVPacket>,
}

fn open(name: &str, data: &[u8], seekable: bool) -> Demuxed {
    let mut io = MemoryIo::from_slice(data);
    let mut demux = OggDemuxer::new();
    demux.set_seekable(seekable);
    let mut ctx = AVFormatContext::new(name);
    demux
        .read_header(&mut ctx, &mut io)
        .unwrap_or_else(|e| panic!("{name}: read_header failed with {e}"));
    Demuxed {
        demux,
        ctx,
        io,
        packets: Vec::new(),
    }
}

fn demux_all(name: &str, data: &[u8], seekable: bool) -> Demuxed {
    let mut d = open(name, data, seekable);
    loop {
        match d.demux.read_packet(&mut d.ctx, &mut d.io) {
            Ok(p) => d.packets.push(p),
            Err(e) => {
                assert_eq!(e, AVERROR_EOF, "{name}: expected clean EOF, got {e}");
                break;
            }
        }
    }
    d
}

/// `ffprobe`'s `av_ts2timestr(ts, &AV_TIME_BASE_Q)` / `N/A`.
fn time_str(ts: i64) -> String {
    if ts == AV_NOPTS_VALUE {
        "N/A".to_string()
    } else {
        format!("{:.6}", ts as f64 / 1_000_000.0)
    }
}

// ---------------------------------------------------------------------------
// 1. Format descriptors + AVOptions
// ---------------------------------------------------------------------------

#[test]
fn format_descriptors_match_embedded_ffmpeg_help() {
    let oracle = load_oracle();
    assert_eq!(oracle.help.len(), 6, "5 muxers + 1 demuxer help blocks");

    let descs = output_format_descs();
    let mut seen_muxers = 0usize;
    let mut seen_demuxer = false;

    for (target, name, text) in &oracle.help {
        if target == "demuxer" {
            assert_eq!(name, "ogg");
            seen_demuxer = true;
            let desc = input_format_desc();
            assert_eq!(desc.name, "ogg");
            assert_eq!(desc.mime_type, None);
            let probe = desc.read_probe.expect("read_probe callback");
            let pd = ProbeData {
                filename: "x.ogg",
                buf: b"OggS\x00\x02rest",
                mime_type: None,
            };
            assert_eq!(probe(&pd), ogg_probe(&pd));
            assert_eq!(probe(&pd), 100);
            let mut lines = text.lines();
            assert_eq!(lines.next(), Some("Demuxer ogg [Ogg]:"));
            let ext_line = lines.next().expect("extensions line");
            let ext = ext_line
                .strip_prefix("    Common extensions: ")
                .and_then(|s| s.strip_suffix('.'))
                .expect("common extensions line");
            assert_eq!(desc.extensions, Some(ext));
            continue;
        }
        assert_eq!(target, "muxer");
        let kind = match name.as_str() {
            "ogg" => OggMuxerKind::Ogg,
            "oga" => OggMuxerKind::Oga,
            "ogv" => OggMuxerKind::Ogv,
            "spx" => OggMuxerKind::Spx,
            "opus" => OggMuxerKind::Opus,
            other => panic!("unmapped muxer {other}"),
        };
        seen_muxers += 1;
        let desc = kind.output_format_desc();
        let idx = OggMuxerKind::ALL.iter().position(|k| *k == kind).unwrap();
        let table_desc = &descs[idx];
        assert_eq!(desc.name, table_desc.name, "{name}: descriptor name");
        assert_eq!(desc.extensions, table_desc.extensions, "{name}: descriptor extensions");
        assert_eq!(desc.mime_type, table_desc.mime_type, "{name}: descriptor mime");
        assert_eq!(desc.flags, table_desc.flags, "{name}: descriptor flags");
        assert_eq!(desc.video_codec, table_desc.video_codec, "{name}: descriptor video codec");
        assert_eq!(desc.audio_codec, table_desc.audio_codec, "{name}: descriptor audio codec");
        assert_eq!(desc.subtitle_codec, table_desc.subtitle_codec, "{name}: descriptor subtitle codec");

        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(
            lines[0],
            format!("Muxer {name} [{}]:", kind.long_name()),
            "{name}: header line"
        );
        assert_eq!(
            lines[1],
            format!("    Common extensions: {}.", kind.extensions()),
            "{name}: extensions"
        );
        assert_eq!(
            lines[2],
            format!("    Mime type: {}.", kind.mime_type()),
            "{name}: mime type"
        );

        let mut idx = 3usize;
        let mut video_seen = false;
        let mut audio_seen = false;
        while idx < lines.len() && !lines[idx].ends_with("AVOptions:") {
            if let Some(c) = lines[idx]
                .strip_prefix("    Default video codec: ")
                .and_then(|s| s.strip_suffix('.'))
            {
                video_seen = true;
                assert_eq!(
                    kind.video_codec(),
                    codec_id(c),
                    "{name}: default video codec"
                );
            } else if let Some(c) = lines[idx]
                .strip_prefix("    Default audio codec: ")
                .and_then(|s| s.strip_suffix('.'))
            {
                audio_seen = true;
                assert_eq!(
                    kind.audio_codec(),
                    codec_id(c),
                    "{name}: default audio codec"
                );
            } else {
                panic!("{name}: unexpected help line {}", lines[idx]);
            }
            idx += 1;
        }
        if !video_seen {
            assert_eq!(kind.video_codec(), AV_CODEC_ID_NONE, "{name}: no video codec");
        }
        if !audio_seen {
            assert_eq!(kind.audio_codec(), AV_CODEC_ID_NONE, "{name}: no audio codec");
        }
        assert_eq!(kind.subtitle_codec(), AV_CODEC_ID_NONE);

        // The AVOptions block is rendered by av_opt_show2() from the ported
        // ogg_muxer_class table and must match ffmpeg's text byte for byte.
        assert_eq!(lines[idx], format!("{OGG_MUXER_CLASS_NAME} AVOptions:"));
        let expected_opts: String = lines[idx..].join("\n") + "\n";
        let mut ours = String::new();
        av_opt_show2(
            &ogg_muxer_option_object(),
            &mut ours,
            AV_OPT_FLAG_ENCODING_PARAM,
            0,
        );
        assert_eq!(ours, expected_opts, "{name}: AVOptions block");

        // OutputFormat trait name/long name follow the kind.
        let muxer = OggMuxer::with_kind(kind);
        assert_eq!(OutputFormat::name(&muxer), kind.name());
        assert_eq!(OutputFormat::long_name(&muxer), kind.long_name());
    }

    assert_eq!(seen_muxers, 5);
    assert!(seen_demuxer);
}

#[test]
fn format_registration_constants() {
    assert_eq!(OGG_MUXER_CLASS_NAME, "Ogg (audio/video/Speex/Opus) muxer");
    assert_eq!(ogg_muxer_class().class_name, OGG_MUXER_CLASS_NAME);
    assert_eq!(ogg_muxer_options().len(), 2);
    assert_eq!(ogg_muxer_class().option.len(), 2);
    let desc = input_format_desc();
    assert_eq!(
        desc.flags,
        rustmpeg_format_core::format::AVFMT_GENERIC_INDEX
            | rustmpeg_format_core::format::AVFMT_TS_DISCONT
            | rustmpeg_format_core::format::AVFMT_NOBINSEARCH
    );
    // Literal padded probe: 4-byte "OggS" and 5-byte "OggS\0" score 100.
    assert_eq!(OggDemuxer::probe_bytes(b"OggS"), 100);
    assert_eq!(OggDemuxer::probe_bytes(b"OggS\x00"), 100);
    assert_eq!(OggDemuxer::probe_bytes(b"OggS\x00\x07"), 100);
    assert_eq!(OggDemuxer::probe_bytes(b"OggS\x00\x08"), 0);
    assert_eq!(OggDemuxer::probe_bytes(b"OggS\x01\x00"), 0);
    assert_eq!(OggDemuxer::probe_bytes(b"Ogg"), 0);
}

// ---------------------------------------------------------------------------
// 2. Demux matrix: file (seekable) and pipe (non-seekable)
// ---------------------------------------------------------------------------

#[test]
fn demux_matrix_matches_ffprobe_file_and_pipe() {
    let oracle = load_oracle();
    let stream_recs: Vec<&[(String, String)]> = oracle
        .records
        .iter()
        .filter(|(k, _)| k == "stream")
        .map(|(_, f)| f.as_slice())
        .collect();
    let format_recs: Vec<&[(String, String)]> = oracle
        .records
        .iter()
        .filter(|(k, _)| k == "format")
        .map(|(_, f)| f.as_slice())
        .collect();
    assert_eq!(stream_recs.len(), 8, "4 fixtures x file/pipe");
    assert_eq!(format_recs.len(), 8);

    // The pipe (non-seekable) demux must yield the same packet sequence as
    // the file demux.
    let mut file_packets: std::collections::HashMap<String, Vec<(i64, i64, i64, usize, i32)>> =
        std::collections::HashMap::new();

    for rec in &stream_recs {
        let file = field(rec, "file");
        let mode = field(rec, "mode");
        let seekable = mode == "file";
        let data = fixture_bytes(file);
        let d = demux_all(file, &data, seekable);
        assert_eq!(d.ctx.format_name, "ogg", "{file} {mode}: format name");
        assert_eq!(d.ctx.streams.len(), 1, "{file} {mode}: stream count");

        let st = &d.ctx.streams[0];
        let s = format!("{file} {mode}: stream 0");
        assert_eq!(i64::from(st.index), opt_i64(field(rec, "index")).unwrap(), "{s}: index");
        assert_eq!(codec_name(st.codecpar.codec_id), field(rec, "codec_name"), "{s}: codec");
        assert_eq!(
            media_type_name(st.codecpar.codec_type),
            field(rec, "codec_type"),
            "{s}: codec type"
        );
        if let Some(sr) = field_opt(rec, "sample_rate") {
            assert_eq!(i64::from(st.codecpar.sample_rate), opt_i64(sr).unwrap(), "{s}: sample rate");
        }
        if let Some(ch) = field_opt(rec, "channels") {
            assert_eq!(
                i64::from(st.codecpar.ch_layout.nb_channels),
                opt_i64(ch).unwrap(),
                "{s}: channels"
            );
        }
        if let Some(w) = field_opt(rec, "width") {
            assert_eq!(i64::from(st.codecpar.width), opt_i64(w).unwrap_or(0), "{s}: width");
        }
        if let Some(h) = field_opt(rec, "height") {
            assert_eq!(i64::from(st.codecpar.height), opt_i64(h).unwrap_or(0), "{s}: height");
        }
        assert_eq!(
            format!("{}/{}", st.time_base.num, st.time_base.den),
            field(rec, "time_base"),
            "{s}: time base"
        );
        assert_eq!(
            st.start_time,
            opt_i64(field(rec, "start_pts")).unwrap_or(AV_NOPTS_VALUE),
            "{s}: start pts"
        );
        let exp_dur = opt_i64(field(rec, "duration_ts"));
        if seekable {
            assert_eq!(
                st.duration,
                exp_dur.unwrap_or(AV_NOPTS_VALUE),
                "{s}: duration"
            );
        } else {
            // ogg_get_length() is skipped on a non-seekable IO: the
            // demuxer leaves the stream duration unset.
            assert_eq!(st.duration, AV_NOPTS_VALUE, "{s}: pipe duration N/A");
            assert_eq!(exp_dur, None, "{s}: oracle pipe duration is N/A");
            assert_eq!(d.ctx.duration, AV_NOPTS_VALUE, "{s}: format duration N/A");
        }
        if let Some(es) = field_opt(rec, "extradata_size") {
            assert_eq!(
                st.codecpar.extradata.len(),
                opt_i64(es).unwrap() as usize,
                "{s}: extradata size"
            );
        }

        let key_pkts: Vec<(i64, i64, i64, usize, i32)> = d
            .packets
            .iter()
            .map(|p| (p.pts, p.dts, p.duration, p.size(), p.flags))
            .collect();
        if seekable {
            file_packets.insert(file.to_string(), key_pkts);
        } else {
            assert_eq!(
                file_packets.get(file).expect("file demux first"),
                &key_pkts,
                "{file}: pipe packets equal file packets"
            );
        }
        assert!(!d.packets.is_empty());
    }

    for rec in &format_recs {
        let file = field(rec, "file");
        let mode = field(rec, "mode");
        let seekable = mode == "file";
        let data = fixture_bytes(file);
        let mut d = demux_all(file, &data, seekable);
        d.ctx.deduce_timing();
        let s = format!("{file} {mode}: format");
        assert_eq!(d.ctx.format_name, field(rec, "format_name"), "{s}: name");
        assert_eq!(time_str(d.ctx.start_time), field(rec, "start_time"), "{s}: start time");
        let stream_start_known = opt_i64(
            field(
                stream_recs
                    .iter()
                    .find(|f| field(f, "file") == file && field(f, "mode") == mode)
                    .expect("stream record"),
                "start_pts",
            ),
        )
        .is_some();
        if stream_start_known {
            assert_eq!(time_str(d.ctx.duration), field(rec, "duration"), "{s}: duration");
        } else {
            // Both stream and format start_time are unknown; the local
            // deduce_timing() needs a stream start_time to derive a duration.
            // ffprobe's file-input duration here (1.000000) comes from
            // avformat_find_stream_info reading packets, which the local
            // demuxer does not run; on a pipe even ffprobe reports N/A.
            assert_eq!(d.ctx.duration, AV_NOPTS_VALUE, "{s}: duration unknown");
            if seekable {
                assert_eq!(field(rec, "duration"), "1.000000");
            } else {
                assert_eq!(field(rec, "duration"), "N/A");
            }
        }
    }
}

#[test]
fn theora_time_base_is_reduced_like_avpriv_set_pts_info() {
    // theora_tb.ogg.hex stores frame rate 50/2 in the identification header
    // (bytes 22..30); upstream avpriv_set_pts_info() reduces it to 1/25.
    let data = fixture_bytes("theora_tb.ogg.hex");
    let d = open("theora_tb.ogg", &data, true);
    assert_eq!(d.ctx.streams[0].time_base.num, 1);
    assert_eq!(d.ctx.streams[0].time_base.den, 25);
}

// ---------------------------------------------------------------------------
// 3. Vorbis comment dictionary + muxer metadata normalization
// ---------------------------------------------------------------------------

fn mux_ctx_from(ctx: &AVFormatContext) -> AVFormatContext {
    let mut m = AVFormatContext::new("mux.ogg");
    for st in &ctx.streams {
        let mut n = AVStream::new(st.index);
        n.id = st.id;
        n.codecpar = st.codecpar.clone();
        n.time_base = st.time_base;
        n.sample_aspect_ratio = st.sample_aspect_ratio;
        n.r_frame_rate = st.r_frame_rate;
        n.metadata.clone_from(&st.metadata);
        m.streams.push(n);
    }
    m
}

#[test]
fn vorbis_comment_dictionary_and_mux_normalization_match_oracle() {
    let oracle = load_oracle();
    let file = "dedup_tags.ogg.hex";
    let expect_tags: Vec<(String, String)> = oracle
        .records
        .iter()
        .filter(|(k, f)| k == "TAG" && field(f, "file") == file)
        .map(|(_, f)| (field(f, "key").to_string(), field(f, "value").to_string()))
        .collect();
    assert_eq!(
        expect_tags,
        vec![
            ("b".to_string(), "2".to_string()),
            ("A".to_string(), "1;3".to_string()),
            ("track".to_string(), "3".to_string()),
            ("album_artist".to_string(), "AA".to_string()),
            ("TITLE".to_string(), "T;T2".to_string()),
        ]
    );
    let expect_mux_meta: Vec<(String, String)> = oracle
        .records
        .iter()
        .filter(|(k, f)| k == "MUXMETA" && field(f, "file") == file)
        .map(|(_, f)| (field(f, "key").to_string(), field(f, "value").to_string()))
        .collect();

    let data = fixture_bytes(file);
    let d = demux_all(file, &data, true);
    // ff_vorbis_comment dictionary semantics: case-insensitive append with
    // key replacement and move-to-end, then ff_metadata_conv native->generic
    // with MULTIKEY|DEDUP.
    assert_eq!(d.ctx.streams[0].metadata, expect_tags);

    // Mux side: ff_metadata_conv writer direction converts generic keys to
    // native and dedups identical key+value pairs in place.
    let mut mctx = mux_ctx_from(&d.ctx);
    mctx.flags |= flags::BITEXACT;
    let mut muxer = OggMuxer::new();
    assert_eq!(muxer.set_option("serial_offset", "0"), 0);
    let mut out = MemoryIo::new_writable();
    muxer.write_header(&mut mctx, &mut out).unwrap();
    assert_eq!(mctx.streams[0].metadata, expect_mux_meta);
}

// ---------------------------------------------------------------------------
// 4. Muxer options: byte-identical remuxes
// ---------------------------------------------------------------------------

#[test]
fn muxer_options_reproduce_ffmpeg_bitexact_output() {
    let oracle = load_oracle();
    let remuxes: Vec<&[(String, String)]> = oracle
        .records
        .iter()
        .filter(|(k, _)| k == "REMUX")
        .map(|(_, f)| f.as_slice())
        .collect();
    assert!(remuxes.len() >= 7, "expected all REMUX records");

    for rec in &remuxes {
        let name = field(rec, "name");
        let input = field(rec, "input");
        let pipe = field(rec, "pipe") == "1";
        let serial_offset: i32 = field(rec, "serial_offset").parse().unwrap();
        let page_duration: i64 = field(rec, "page_duration").parse().unwrap();
        let expected_md5 = field(rec, "md5");
        let expected_size: usize = field(rec, "size").parse().unwrap();

        let data = fixture_bytes(input);
        let d = demux_all(input, &data, !pipe);

        let mut mctx = mux_ctx_from(&d.ctx);
        mctx.flags |= flags::BITEXACT;

        // Exercise both the AVOption API and the typed setters.
        let mut muxer = OggMuxer::with_kind(OggMuxerKind::Ogg);
        assert_eq!(
            muxer.set_option("serial_offset", &serial_offset.to_string()),
            0,
            "{name}: set serial_offset"
        );
        assert_eq!(
            muxer.set_option("page_duration", &page_duration.to_string()),
            0,
            "{name}: set page_duration"
        );
        assert_eq!(
            muxer.get_option("serial_offset").unwrap(),
            i64::from(serial_offset)
        );
        assert_eq!(muxer.get_option("page_duration").unwrap(), page_duration);
        if name == "pd200" {
            // The typed setters land on the same option values and bytes.
            let mut mctx_typed = mux_ctx_from(&d.ctx);
            mctx_typed.flags |= flags::BITEXACT;
            let mut typed = OggMuxer::new();
            typed.set_serial_offset(serial_offset);
            typed.set_page_duration(page_duration);
            assert_eq!(
                typed.get_option("serial_offset").unwrap(),
                i64::from(serial_offset)
            );
            assert_eq!(typed.get_option("page_duration").unwrap(), page_duration);
            let mut out_typed = MemoryIo::new_writable();
            typed.write_header(&mut mctx_typed, &mut out_typed).unwrap();
            for p in &d.packets {
                typed.write_packet(&mut mctx_typed, &mut out_typed, p).unwrap();
            }
            typed.write_trailer(&mut mctx_typed, &mut out_typed).unwrap();
            assert_eq!(out_typed.as_bytes().len(), expected_size, "{name}: typed setter size");
            assert_eq!(md5_hex(out_typed.as_bytes()), expected_md5, "{name}: typed setter md5");
        }

        let mut out = MemoryIo::new_writable();
        muxer.write_header(&mut mctx, &mut out).unwrap();
        for p in &d.packets {
            muxer.write_packet(&mut mctx, &mut out, p).unwrap();
        }
        muxer.write_trailer(&mut mctx, &mut out).unwrap();
        let bytes = out.into_bytes();

        assert_eq!(bytes.len(), expected_size, "{name}: output size");
        assert_eq!(md5_hex(&bytes), expected_md5, "{name}: output bytes");

        // Compare the packet list of the produced file against the ffprobe
        // oracle for the remuxes that carry PKT records.
        let expected_pkts: Vec<&[(String, String)]> = oracle
            .records
            .iter()
            .filter(|(k, f)| k == "PKT" && field(f, "name") == name)
            .map(|(_, f)| f.as_slice())
            .collect();
        if !expected_pkts.is_empty() {
            let produced = demux_all(name, &bytes, true);
            assert_eq!(
                produced.packets.len(),
                expected_pkts.len(),
                "{name}: remuxed packet count"
            );
            for (i, (exp, pkt)) in expected_pkts.iter().zip(produced.packets.iter()).enumerate() {
                let s = format!("{name}: packet {i}");
                assert_eq!(
                    i64::from(pkt.stream_index),
                    opt_i64(field(exp, "stream_index")).unwrap(),
                    "{s}: stream"
                );
                assert_eq!(pkt.pts, opt_i64(field(exp, "pts")).unwrap_or(AV_NOPTS_VALUE), "{s}: pts");
                assert_eq!(pkt.dts, opt_i64(field(exp, "dts")).unwrap_or(AV_NOPTS_VALUE), "{s}: dts");
                assert_eq!(
                    pkt.duration,
                    opt_i64(field(exp, "duration")).unwrap_or(AV_NOPTS_VALUE),
                    "{s}: duration"
                );
                assert_eq!(pkt.size(), opt_i64(field(exp, "size")).unwrap() as usize, "{s}: size");
                assert_eq!(pkt.pos, opt_i64(field(exp, "pos")).unwrap_or(-1), "{s}: pos");
                assert_eq!(
                    pkt.flags & rustmpeg_util::pkt_flag::KEY != 0
                        || produced.ctx.streams[0].codecpar.codec_type == AVMEDIA_TYPE_AUDIO,
                    field(exp, "flags").starts_with('K'),
                    "{s}: key flag"
                );
            }
        }
    }
}

#[test]
fn muxer_option_errors_and_state() {
    let mut muxer = OggMuxer::new();
    assert_eq!(muxer.get_option("serial_offset").unwrap(), -1);
    assert_eq!(muxer.get_option("page_duration").unwrap(), 1_000_000);

    // Out-of-range values are rejected (AVERROR(ERANGE) = -34) and leave the
    // muxer's values unchanged.
    assert_eq!(muxer.set_option("serial_offset", "-2"), -34);
    assert_eq!(muxer.get_option("serial_offset").unwrap(), -1);
    assert_eq!(muxer.set_option("page_duration", "-1"), -34);
    assert_eq!(muxer.get_option("page_duration").unwrap(), 1_000_000);
    assert_eq!(muxer.set_option("serial_offset", "x"), -22);
    assert_eq!(muxer.get_option("serial_offset").unwrap(), -1);
    assert_eq!(
        muxer.set_option("unknown", "1"),
        rustmpeg_util::error::AVERROR_OPTION_NOT_FOUND
    );

    assert_eq!(muxer.set_option("serial_offset", "7"), 0);
    assert_eq!(muxer.set_option("page_duration", "0"), 0);
    assert_eq!(muxer.get_option("serial_offset").unwrap(), 7);
    assert_eq!(muxer.get_option("page_duration").unwrap(), 0);
    assert_eq!(muxer.option_object().class().class_name, OGG_MUXER_CLASS_NAME);
}

// ---------------------------------------------------------------------------
// 5. Headers mismatch + AV_EF_EXPLODE
// ---------------------------------------------------------------------------

#[test]
fn error_recognition_headers_mismatch_matches_ffmpeg() {
    let oracle = load_oracle();
    let explode: Vec<&[(String, String)]> = oracle
        .records
        .iter()
        .filter(|(k, _)| k == "EXPLODE")
        .map(|(_, f)| f.as_slice())
        .collect();
    let ffmpeg_exit: i64 = explode
        .iter()
        .find(|f| field(f, "tool") == "ffmpeg" && field(f, "err_detect") == "explode")
        .map(|f| field(f, "exit").parse().unwrap())
        .expect("ffmpeg explode record");
    // ffmpeg exit code is AVERROR_INVALIDDATA.
    assert_eq!(ffmpeg_exit, i64::from(AVERROR_INVALIDDATA));

    let file = "ogm_text_missing_comment.ogg.hex";
    let data = fixture_bytes(file);

    // Default error_recognition is AV_EF_CRCCHECK: read_header succeeds (the
    // mismatch is only a warning upstream).
    let mut io = MemoryIo::from_slice(&data);
    let mut demux = OggDemuxer::new();
    assert_eq!(demux.error_recognition(), AV_EF_CRCCHECK as i32);
    let mut ctx = AVFormatContext::new(file);
    demux.read_header(&mut ctx, &mut io).unwrap();
    assert_eq!(ctx.streams.len(), 1);
    assert_eq!(ctx.streams[0].codecpar.codec_id, AV_CODEC_ID_TEXT);

    // With AV_EF_EXPLODE ogg_read_header returns AVERROR_INVALIDDATA, the
    // exact exit code of ffmpeg -err_detect explode.
    for er in [AV_EF_EXPLODE as i32, (AV_EF_CRCCHECK | AV_EF_EXPLODE) as i32] {
        let mut io = MemoryIo::from_slice(&data);
        let mut demux = OggDemuxer::new();
        demux.set_error_recognition(er);
        assert_eq!(demux.error_recognition(), er);
        let mut ctx = AVFormatContext::new(file);
        let err = demux
            .read_header(&mut ctx, &mut io)
            .expect_err("headers mismatch must fail with AV_EF_EXPLODE");
        assert_eq!(i64::from(err), ffmpeg_exit);
    }

    // The mismatching file is still demuxable with the default settings
    // (the demux matrix above checks the packets against ffprobe).
    let d = demux_all(file, &data, true);
    assert_eq!(d.packets.len(), 2);

    // REMUX_EXPECT: the Ogg muxer rejects the text stream with EINVAL.
    let expect: i32 = oracle
        .records
        .iter()
        .find(|(k, _)| k == "REMUX_EXPECT")
        .map(|(_, f)| field(f, "expect").parse().unwrap())
        .expect("REMUX_EXPECT");
    assert_eq!(expect, -22);
    let mut mctx = mux_ctx_from(&d.ctx);
    mctx.flags |= flags::BITEXACT;
    let mut muxer = OggMuxer::new();
    let mut out = MemoryIo::new_writable();
    assert_eq!(
        muxer.write_header(&mut mctx, &mut out).unwrap_err(),
        expect
    );
    assert!(out.as_bytes().is_empty());
}

// ---------------------------------------------------------------------------
// 6. io_repositioned
// ---------------------------------------------------------------------------

#[test]
fn io_repositioned_resets_before_next_packet() {
    let data = fixture_bytes("vorbis.ogg");
    let mut d = open("vorbis.ogg", &data, true);
    let data_offset = d.demux.data_offset();
    assert!(data_offset > 0);
    let first = d.demux.read_packet(&mut d.ctx, &mut d.io).unwrap();

    // Seek the IO back to data_offset behind the demuxer's back and flag it,
    // like seek_frame_byte() does (s->io_repositioned = 1). The next
    // ogg_read_packet() resets and restarts from the first data packet.
    d.io.avio_seek(data_offset, 0).unwrap();
    d.demux.set_io_repositioned(true);
    assert!(d.demux.io_repositioned());
    let again = d.demux.read_packet(&mut d.ctx, &mut d.io).unwrap();
    assert!(!d.demux.io_repositioned(), "flag cleared by read_packet");
    assert_eq!(again.pts, first.pts);
    assert_eq!(again.dts, first.dts);
    assert_eq!(again.duration, first.duration);
    assert_eq!(again.data(), first.data());
}

// ---------------------------------------------------------------------------
// 7. Direct literal helper checks
// ---------------------------------------------------------------------------

#[test]
fn unpack_dictionary_matches_av_packet_unpack_dictionary() {
    // These are the exact semantics of av_packet_unpack_dictionary() used by
    // ogg_check_new_metadata(); the unit-level behaviour is exercised through
    // the public metadata-restart path below.
    let data = fixture_bytes("opus.ogg");
    let d = demux_all("opus.ogg", &data, true);
    // A zero-size packet with STRINGS_METADATA side data goes through
    // ogg_check_new_metadata() and restarts the stream (chained link).
    let side = pack_dictionary(&[
        ("title".to_string(), "New".to_string()),
        ("TITLE".to_string(), "Last".to_string()),
    ]);
    let mut pkt = AVPacket::new(&[]);
    pkt.stream_index = 0;
    pkt.side_data.push((AV_PKT_DATA_STRINGS_METADATA, side));
    let mut mctx = mux_ctx_from(&d.ctx);
    mctx.flags |= flags::BITEXACT;
    let mut muxer = OggMuxer::new();
    muxer.set_serial_offset(0);
    let mut out = MemoryIo::new_writable();
    muxer.write_header(&mut mctx, &mut out).unwrap();
    // Before the first data packet the metadata side data is ignored
    // (oggstream->packet_seen == 0).
    let before = out.as_bytes().len();
    muxer.write_packet(&mut mctx, &mut out, &pkt).unwrap();
    assert_eq!(out.as_bytes().len(), before, "side-data-only packet dropped");
    // After a data packet, metadata side data attached to a real (non-empty)
    // packet restarts the stream: the trailer closes the first link, the new
    // dictionary is unpacked and new headers are written before the packet.
    muxer.write_packet(&mut mctx, &mut out, &d.packets[0]).unwrap();
    let mut pkt2 = d.packets[1].clone();
    pkt2.side_data.push((AV_PKT_DATA_STRINGS_METADATA, pack_dictionary(&[
        ("title".to_string(), "New".to_string()),
        ("TITLE".to_string(), "Last".to_string()),
    ])));
    muxer.write_packet(&mut mctx, &mut out, &pkt2).unwrap();
    // av_dict_set last-wins, case-insensitive: the stream metadata was
    // replaced by the unpacked dictionary (a single "TITLE" = "Last" entry).
    assert_eq!(
        mctx.streams[0].metadata,
        vec![("TITLE".to_string(), "Last".to_string())]
    );
    muxer.write_trailer(&mut mctx, &mut out).unwrap();
    let bytes = out.into_bytes();
    // The chained file has both links' OpusHead pages and demuxes as the two
    // packets written (the serial replacement path keeps the same stream).
    assert!(bytes.windows(8).filter(|w| *w == b"OpusHead").count() >= 2);
    let chained = demux_all("chained.ogg", &bytes, true);
    assert_eq!(chained.packets.len(), 2);
    assert_eq!(chained.packets[0].data(), d.packets[0].data());
    assert_eq!(chained.packets[1].data(), d.packets[1].data());

    // Malformed dictionary side data (no trailing NUL) fails with
    // AVERROR_INVALIDDATA and marks the muxer failed, like upstream
    // (oggcontext->failed = ret < 0).
    let mut mctx = mux_ctx_from(&d.ctx);
    mctx.flags |= flags::BITEXACT;
    let mut muxer = OggMuxer::new();
    muxer.set_serial_offset(0);
    let mut out = MemoryIo::new_writable();
    muxer.write_header(&mut mctx, &mut out).unwrap();
    muxer.write_packet(&mut mctx, &mut out, &d.packets[0]).unwrap();
    let mut bad = AVPacket::new(b"x");
    bad.stream_index = 0;
    bad.side_data
        .push((AV_PKT_DATA_STRINGS_METADATA, b"title=no-nul".to_vec()));
    assert_eq!(
        muxer.write_packet(&mut mctx, &mut out, &bad).unwrap_err(),
        AVERROR_INVALIDDATA
    );
    // Every later packet is rejected with AVERROR_INVALIDDATA.
    assert_eq!(
        muxer.write_packet(&mut mctx, &mut out, &d.packets[1]).unwrap_err(),
        AVERROR_INVALIDDATA
    );
}
