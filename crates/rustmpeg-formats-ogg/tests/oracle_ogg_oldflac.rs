//! Oracle tests for the old FLAC-in-Ogg mapping (`ff_old_flac_codec`) and the
//! Ogg muxer's `ogg_init()` metadata copy + `AVFMT_ALLOW_FLUSH` path.
//!
//! Fixtures and oracle records were produced with Gyan FFmpeg 9.1
//! (release/9.1); the exact commands are documented at the top of
//! `tests/fixtures/ogg_oldflac_oracle.txt`. The `.hex` fixtures are the
//! embedded old-FLAC Ogg files (native FLAC header page + audio frame pages).
//!
//! For the demux side the test compares, field by field, against ffprobe
//! 9.1: stream codec/type/rate/channels/time base/start/duration/extradata
//! size/bits per raw sample and every packet (stream, pts, dts, duration,
//! size, pos, key flag, payload MD5).
//!
//! For the mux side the reference ffmpeg 9.1 was run with format-level
//! metadata (`-metadata key=value`) and/or stream metadata
//! (`-metadata:s:a key=value`) and `-fflags +bitexact -serial_offset 0`;
//! our muxer must reproduce those files byte for byte (MD5 + size).

use std::path::PathBuf;

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, AVStream, InputFormat, OutputFormat, flags};
use rustmpeg_formats_ogg::{OggDemuxer, OggMuxer, flac};
use rustmpeg_util::opt::av_dict_set;
use rustmpeg_util::{
    AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AV_NOPTS_VALUE, av_md5_digest, pkt_flag,
};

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

fn opt_i64(s: &str) -> Option<i64> {
    if s == "N/A" || s == "N" || s.is_empty() {
        None
    } else {
        Some(s.parse().expect("timestamp"))
    }
}

fn fields(line: &str) -> Vec<(&str, &str)> {
    line.split('|')
        .skip(1)
        .map(|f| f.split_once('=').expect("key=value"))
        .collect()
}

fn field<'a>(fields: &[(&'a str, &'a str)], key: &str) -> &'a str {
    fields
        .iter()
        .find(|(k, _)| *k == key)
        .unwrap_or_else(|| panic!("missing field {key}"))
        .1
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct StreamRec {
    index: i32,
    codec: String,
    codec_type: String,
    sample_rate: i32,
    channels: i32,
    time_base: String,
    start_pts: Option<i64>,
    duration_ts: Option<i64>,
    extradata_size: usize,
    bits_per_raw_sample: i32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct PktRec {
    stream: i32,
    pts: Option<i64>,
    dts: Option<i64>,
    duration: Option<i64>,
    size: usize,
    pos: i64,
    key: bool,
    md5: String,
}

#[derive(Debug, Clone, Default)]
struct FileRec {
    name: String,
    streams: Vec<StreamRec>,
    packets: Vec<PktRec>,
    remux_expect: Option<String>,
}

#[derive(Debug, Clone)]
struct MetaRec {
    name: String,
    input: String,
    smeta: Vec<(String, String)>,
    tmeta: Vec<(String, String)>,
    chapters: bool,
    md5: String,
    size: usize,
}

fn parse_kv_list(s: &str) -> Vec<(String, String)> {
    if s.is_empty() {
        return Vec::new();
    }
    s.split(',')
        .map(|pair| {
            let (k, v) = pair.split_once('=').expect("key=value");
            (k.to_string(), v.to_string())
        })
        .collect()
}

struct Oracle {
    files: Vec<FileRec>,
    metas: Vec<MetaRec>,
}

fn load_oracle() -> Oracle {
    let text = std::fs::read_to_string(fixture_dir().join("ogg_oldflac_oracle.txt"))
        .expect("oracle text");
    let mut files: Vec<FileRec> = Vec::new();
    let mut metas: Vec<MetaRec> = Vec::new();
    for line in text.lines() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let kind = line.split('|').next().unwrap();
        let f = fields(line);
        match kind {
            "FILE" => files.push(FileRec {
                name: field(&f, "name").to_string(),
                ..Default::default()
            }),
            "STREAM" => files
                .last_mut()
                .expect("FILE first")
                .streams
                .push(StreamRec {
                    index: field(&f, "index").parse().unwrap(),
                    codec: field(&f, "codec").to_string(),
                    codec_type: field(&f, "type").to_string(),
                    sample_rate: field(&f, "sample_rate").parse().unwrap(),
                    channels: field(&f, "channels").parse().unwrap(),
                    time_base: field(&f, "time_base").to_string(),
                    start_pts: opt_i64(field(&f, "start_pts")),
                    duration_ts: opt_i64(field(&f, "duration_ts")),
                    extradata_size: field(&f, "extradata_size").parse().unwrap(),
                    bits_per_raw_sample: field(&f, "bits_per_raw_sample").parse().unwrap(),
                }),
            "PKT" => files.last_mut().expect("FILE first").packets.push(PktRec {
                stream: field(&f, "stream").parse().unwrap(),
                pts: opt_i64(field(&f, "pts")),
                dts: opt_i64(field(&f, "dts")),
                duration: opt_i64(field(&f, "duration")),
                size: field(&f, "size").parse().unwrap(),
                pos: field(&f, "pos").parse().unwrap(),
                key: field(&f, "key") == "1",
                md5: field(&f, "md5").to_string(),
            }),
            "REMUX" => {
                files.last_mut().expect("FILE first").remux_expect =
                    Some(field(&f, "expect").to_string());
            }
            "END" => {}
            "META" => metas.push(MetaRec {
                name: field(&f, "name").to_string(),
                input: field(&f, "input").to_string(),
                smeta: parse_kv_list(field(&f, "smeta")),
                tmeta: parse_kv_list(field(&f, "tmeta")),
                chapters: field(&f, "chapters") == "1",
                md5: field(&f, "md5").to_string(),
                size: field(&f, "size").parse().unwrap(),
            }),
            other => panic!("unknown oracle record {other}"),
        }
    }
    Oracle { files, metas }
}

fn codec_name(id: i32) -> &'static str {
    match id {
        AV_CODEC_ID_FLAC => "flac",
        AV_CODEC_ID_VORBIS => "vorbis",
        AV_CODEC_ID_OPUS => "opus",
        AV_CODEC_ID_THEORA => "theora",
        _ => "none",
    }
}

fn media_type_name(t: i32) -> &'static str {
    match t {
        AVMEDIA_TYPE_AUDIO => "audio",
        AVMEDIA_TYPE_VIDEO => "video",
        _ => "unknown",
    }
}

struct Demuxed {
    ctx: AVFormatContext,
    packets: Vec<AVPacket>,
}

fn demux_all(name: &str, data: &[u8]) -> Demuxed {
    let mut io = MemoryIo::from_slice(data);
    let mut demux = OggDemuxer::new();
    let mut ctx = AVFormatContext::new(name);
    demux
        .read_header(&mut ctx, &mut io)
        .unwrap_or_else(|e| panic!("{name}: read_header failed with {e}"));
    let mut packets = Vec::new();
    loop {
        match demux.read_packet(&mut ctx, &mut io) {
            Ok(p) => packets.push(p),
            Err(e) => {
                assert_eq!(e, AVERROR_EOF, "{name}: expected clean EOF, got {e}");
                break;
            }
        }
    }
    Demuxed { ctx, packets }
}

#[test]
fn old_flac_demux_matches_ffprobe_oracle() {
    let oracle = load_oracle();
    assert_eq!(oracle.files.len(), 2, "expected both old FLAC fixtures");
    for f in &oracle.files {
        let data = fixture_bytes(&f.name);
        assert_eq!(
            OggDemuxer::probe_bytes(&data),
            100,
            "{}: probe score",
            f.name
        );
        let Demuxed { ctx, packets } = demux_all(&f.name, &data);
        assert_eq!(ctx.format_name, "ogg", "{}: format name", f.name);
        assert_eq!(
            ctx.streams.len(),
            f.streams.len(),
            "{}: stream count",
            f.name
        );

        for (exp, st) in f.streams.iter().zip(ctx.streams.iter()) {
            let s = format!("{}: stream {}", f.name, exp.index);
            assert_eq!(st.index, exp.index, "{s}: index");
            assert_eq!(codec_name(st.codecpar.codec_id), exp.codec, "{s}: codec");
            assert_eq!(
                media_type_name(st.codecpar.codec_type),
                exp.codec_type,
                "{s}: codec type"
            );
            assert_eq!(st.codecpar.sample_rate, exp.sample_rate, "{s}: sample rate");
            assert_eq!(
                st.codecpar.ch_layout.nb_channels, exp.channels,
                "{s}: channels"
            );
            assert_eq!(
                format!("{}/{}", st.time_base.num, st.time_base.den),
                exp.time_base,
                "{s}: time base"
            );
            assert_eq!(
                st.codecpar.extradata.len(),
                exp.extradata_size,
                "{s}: extradata size (old FLAC has none)"
            );
            assert_eq!(
                st.codecpar.bits_per_raw_sample, exp.bits_per_raw_sample,
                "{s}: bits per raw sample"
            );
            assert_eq!(
                st.duration,
                exp.duration_ts.unwrap_or(AV_NOPTS_VALUE),
                "{s}: duration"
            );
            // old_flac_header leaves start_time unset; find_stream_info fills it
            // from the first packet PTS.
            let start = if st.start_time == AV_NOPTS_VALUE {
                packets
                    .iter()
                    .find(|p| p.stream_index == st.index)
                    .map_or(AV_NOPTS_VALUE, |p| p.pts)
            } else {
                st.start_time
            };
            assert_eq!(
                start,
                exp.start_pts.unwrap_or(AV_NOPTS_VALUE),
                "{s}: start pts"
            );
        }

        assert_eq!(packets.len(), f.packets.len(), "{}: packet count", f.name);
        let mut total_samples = 0i64;
        for (i, (p, exp)) in packets.iter().zip(f.packets.iter()).enumerate() {
            let s = format!("{}: packet {i}", f.name);
            let audio = ctx.streams[p.stream_index as usize].codecpar.codec_type
                == AVMEDIA_TYPE_AUDIO;
            assert_eq!(p.stream_index, exp.stream, "{s}: stream");
            assert_eq!(
                (p.pts != AV_NOPTS_VALUE).then_some(p.pts),
                exp.pts,
                "{s}: pts"
            );
            assert_eq!(
                (p.dts != AV_NOPTS_VALUE).then_some(p.dts),
                exp.dts,
                "{s}: dts"
            );
            assert_eq!(
                (p.duration != 0).then_some(p.duration),
                exp.duration,
                "{s}: duration"
            );
            assert_eq!(p.size(), exp.size, "{s}: size");
            assert_eq!(p.pos, exp.pos, "{s}: pos");
            assert_eq!(p.flags & pkt_flag::KEY != 0 || audio, exp.key, "{s}: key");
            assert_eq!(md5_hex(p.data()), exp.md5, "{s}: payload md5");

            // The packet payload is a valid FLAC frame.
            let fi = flac::frame_header_is_valid(p.data()).expect("valid FLAC frame header");
            total_samples += i64::from(fi.blocksize);
        }
        assert_eq!(total_samples, 8820, "{}: total samples", f.name);
    }
}

#[test]
fn old_flac_native_header_is_consumed_and_first_packet_is_a_frame() {
    let data = fixture_bytes("old_flac.ogg.hex");
    let Demuxed { ctx, packets } = demux_all("old_flac.ogg", &data);
    assert_eq!(ctx.streams.len(), 1);
    // The native FLAC header packet (fLaC + STREAMINFO + VORBIS_COMMENT +
    // padding) is consumed by old_flac_header, so the stream carries no
    // extradata and no tags from the embedded comment block.
    assert!(ctx.streams[0].codecpar.extradata.is_empty());
    assert!(ctx.streams[0].metadata.is_empty());

    let first = &packets[0];
    assert_eq!(
        &first.data()[..2],
        &[0xFF, 0xF8],
        "first packet is a FLAC frame"
    );
    let fi = flac::frame_header_is_valid(first.data()).unwrap();
    assert_eq!(fi.blocksize, 1024);
    assert_eq!(fi.sample_rate, 44100);
    assert_eq!(fi.channels, 1);
    assert_eq!(fi.bps, 16);
    assert!(!fi.is_var_size);
    assert_eq!(fi.frame_or_sample_num, 0);

    // Every packet is one frame of the original native FLAC stream (none of
    // them is the `fLaC` metadata block).
    for (i, p) in packets.iter().enumerate() {
        assert_ne!(
            &p.data()[..4],
            b"fLaC",
            "packet {i} is the consumed header"
        );
        assert!(
            flac::frame_header_is_valid(p.data()).is_some(),
            "packet {i}"
        );
    }
}

#[test]
fn old_flac_remux_is_rejected_like_ffmpeg() {
    let oracle = load_oracle();
    for f in &oracle.files {
        let expect = f.remux_expect.as_deref().expect("remux expectation");
        assert_eq!(expect, "AVERROR_INVALIDDATA");
        let data = fixture_bytes(&f.name);
        let Demuxed { ctx, packets } = demux_all(&f.name, &data);

        let mut mctx = mux_ctx_from(&ctx, false);
        mctx.flags |= flags::BITEXACT;
        let mut muxer = OggMuxer::new();
        muxer.set_serial_offset(0);
        let mut out = MemoryIo::new_writable();
        // Upstream ogg_init() fails with `No extradata present` (old FLAC has
        // no codecpar extradata), i.e. AVERROR_INVALIDDATA.
        let err = muxer
            .write_header(&mut mctx, &mut out)
            .expect_err("remux of old FLAC must fail");
        assert_eq!(err, AVERROR_INVALIDDATA, "{}: remux error", f.name);
        assert!(out.into_bytes().is_empty(), "{}: nothing written", f.name);

        assert!(!packets.is_empty());
    }
}

/// Build the mux-side context from a demuxed one, mirroring `-c copy`:
/// codec parameters, time base and stream metadata are copied.
fn mux_ctx_from(demuxed: &AVFormatContext, copy_chapters: bool) -> AVFormatContext {
    let mut ctx = AVFormatContext::new("mux.ogg");
    for st in &demuxed.streams {
        let mut n = AVStream::new(st.index);
        n.id = st.id;
        n.codecpar = st.codecpar.clone();
        n.time_base = st.time_base;
        n.sample_aspect_ratio = st.sample_aspect_ratio;
        n.r_frame_rate = st.r_frame_rate;
        n.metadata.clone_from(&st.metadata);
        ctx.streams.push(n);
    }
    if copy_chapters {
        ctx.chapters.clone_from(&demuxed.chapters);
    }
    ctx
}

#[test]
fn format_metadata_is_copied_into_stream_metadata() {
    let oracle = load_oracle();
    assert!(oracle.metas.len() >= 8);
    for m in &oracle.metas {
        let data = fixture_bytes(&m.input);
        let Demuxed { ctx, packets } = demux_all(&m.input, &data);

        let mut mctx = mux_ctx_from(&ctx, m.chapters);
        for (k, v) in &m.smeta {
            mctx.streams[0].metadata.push((k.clone(), v.clone()));
        }
        for (k, v) in &m.tmeta {
            assert_eq!(
                av_dict_set(&mut mctx.metadata, Some(k), Some(v), 0),
                0,
                "{}: set format metadata {k}",
                m.name
            );
        }
        mctx.flags |= flags::BITEXACT;

        let mut muxer = OggMuxer::new();
        muxer.set_serial_offset(0);
        let mut out = MemoryIo::new_writable();
        muxer
            .write_header(&mut mctx, &mut out)
            .unwrap_or_else(|e| panic!("{}: write_header failed with {e}", m.name));
        for p in &packets {
            muxer.write_packet(&mut mctx, &mut out, p).unwrap();
        }
        muxer.write_trailer(&mut mctx, &mut out).unwrap();
        let bytes = out.into_bytes();

        assert_eq!(bytes.len(), m.size, "{}: output size", m.name);
        assert_eq!(md5_hex(&bytes), m.md5, "{}: output bytes", m.name);
    }
}

#[test]
fn format_metadata_without_value_is_skipped() {
    // av_dict_set(..., NULL) removes the entry; a dictionary built with an
    // empty value still yields a NULL value in C and av_dict_copy copies
    // nothing for it. Use av_dict_set with a value then remove it to check
    // the muxer output equals the plain remux.
    let data = fixture_bytes("vorbis.ogg");
    let Demuxed { ctx, packets } = demux_all("vorbis.ogg", &data);
    let mut mctx = mux_ctx_from(&ctx, false);
    av_dict_set(&mut mctx.metadata, Some("title"), Some("x"), 0);
    av_dict_set(&mut mctx.metadata, Some("title"), None, 0);
    assert!(mctx.metadata.is_none());
    mctx.flags |= flags::BITEXACT;
    let mut muxer = OggMuxer::new();
    muxer.set_serial_offset(0);
    let mut out = MemoryIo::new_writable();
    muxer.write_header(&mut mctx, &mut out).unwrap();
    for p in &packets {
        muxer.write_packet(&mut mctx, &mut out, p).unwrap();
    }
    muxer.write_trailer(&mut mctx, &mut out).unwrap();
    let bytes = out.into_bytes();
    // Same as `ffmpeg -i vorbis.ogg -c copy -fflags +bitexact -serial_offset 0`.
    assert_eq!(bytes.len(), 4216);
    assert_eq!(md5_hex(&bytes), "8ada5990e0083e49b000a7b296ca4089");
}

#[test]
fn flush_matches_the_av_write_frame_null_path() {
    // `ogg_write_packet(s, NULL)` (AVFMT_ALLOW_FLUSH) buffers every stream's
    // current page and writes the whole page queue without setting the EOS
    // flag. It is the trailer's `ogg_write_pages(s, 1)` that writes EOS.
    let data = fixture_bytes("opus_long.ogg");
    let Demuxed { ctx, packets } = demux_all("opus_long.ogg", &data);
    assert!(packets.len() > 4);

    let mux_all = |with_flush: bool, flush_at: usize| -> Vec<u8> {
        let mut mctx = mux_ctx_from(&ctx, false);
        mctx.flags |= flags::BITEXACT;
        let mut muxer = OggMuxer::new();
        muxer.set_serial_offset(0);
        let mut out = MemoryIo::new_writable();
        muxer.write_header(&mut mctx, &mut out).unwrap();
        for (i, p) in packets.iter().enumerate() {
            if with_flush && i == flush_at {
                muxer.flush(&mut mctx, &mut out).unwrap();
            }
            muxer.write_packet(&mut mctx, &mut out, p).unwrap();
        }
        muxer.write_trailer(&mut mctx, &mut out).unwrap();
        out.into_bytes()
    };

    let plain = mux_all(false, 0);
    // A flush with no pending page (right after the headers) writes nothing
    // and changes nothing.
    assert_eq!(mux_all(true, 0), plain, "flush before the first packet");

    // A mid-stream flush ends the current page early (upstream flushes the
    // OggStreamContext page with ogg_buffer_page), so page boundaries and
    // therefore granules differ from the unflushed run, but the packet
    // payload stream is identical and the EOS page still terminates the file.
    let flushed = mux_all(true, 1);
    assert_ne!(flushed, plain, "flush is observable in the page layout");
    let a = demux_all("plain.ogg", &plain);
    let b = demux_all("flushed.ogg", &flushed);
    assert_eq!(a.packets.len(), b.packets.len());
    for (i, (pa, pb)) in a.packets.iter().zip(b.packets.iter()).enumerate() {
        assert_eq!(pa.data(), pb.data(), "packet {i}: payload");
        assert_eq!(pa.size(), pb.size(), "packet {i}: size");
    }
    let plain_pages = parse_pages(&plain);
    let flushed_pages = parse_pages(&flushed);
    assert_eq!(plain_pages.len() + 1, flushed_pages.len());
    assert_eq!(flushed_pages.last().unwrap().flags & 0x04, 0x04, "trailer EOS");

    // Structural check: with the default 1s page duration one Opus packet
    // only fills the current page; flush emits it (OpusHead BOS, OpusTags,
    // data) without EOS.
    let mut mctx = mux_ctx_from(&ctx, false);
    mctx.flags |= flags::BITEXACT;
    let mut muxer = OggMuxer::new();
    muxer.set_serial_offset(0);
    let mut out = MemoryIo::new_writable();
    muxer.write_header(&mut mctx, &mut out).unwrap();
    muxer.write_packet(&mut mctx, &mut out, &packets[0]).unwrap();
    muxer.flush(&mut mctx, &mut out).unwrap();
    let flushed_one = out.as_bytes().to_vec();
    let pages = parse_pages(&flushed_one);
    assert_eq!(pages.len(), 3, "flush emits the pending data page");
    assert_eq!(pages[2].flags & 0x04, 0, "flush does not set EOS");
    assert_eq!(pages[2].size, packets[0].size(), "data page has the packet");

    // Repeated flush is a no-op.
    muxer.flush(&mut mctx, &mut out).unwrap();
    assert_eq!(out.as_bytes(), flushed_one, "repeated flush is a no-op");

    // Flush before any packet writes nothing beyond the header pages.
    let mut out2 = MemoryIo::new_writable();
    let mut mctx2 = mux_ctx_from(&ctx, false);
    mctx2.flags |= flags::BITEXACT;
    let mut muxer2 = OggMuxer::new();
    muxer2.set_serial_offset(0);
    muxer2.write_header(&mut mctx2, &mut out2).unwrap();
    let after_headers = out2.as_bytes().len();
    muxer2.flush(&mut mctx2, &mut out2).unwrap();
    assert_eq!(
        out2.as_bytes().len(),
        after_headers,
        "flush right after the headers writes nothing"
    );

    // Flush on a fresh muxer (no streams) is a no-op, not a panic.
    let mut out3 = MemoryIo::new_writable();
    let mut mctx3 = mux_ctx_from(&ctx, false);
    OggMuxer::new().flush(&mut mctx3, &mut out3).unwrap();
    assert!(out3.as_bytes().is_empty());

    // Continuing after a flush still produces a valid stream that ends with
    // the EOS page.
    let mut mctx4 = mux_ctx_from(&ctx, false);
    mctx4.flags |= flags::BITEXACT;
    let mut muxer4 = OggMuxer::new();
    muxer4.set_serial_offset(0);
    let mut out4 = MemoryIo::new_writable();
    muxer4.write_header(&mut mctx4, &mut out4).unwrap();
    muxer4.write_packet(&mut mctx4, &mut out4, &packets[0]).unwrap();
    muxer4.flush(&mut mctx4, &mut out4).unwrap();
    muxer4.write_packet(&mut mctx4, &mut out4, &packets[1]).unwrap();
    muxer4.write_trailer(&mut mctx4, &mut out4).unwrap();
    let bytes4 = out4.into_bytes();
    let pages4 = parse_pages(&bytes4);
    assert_eq!(pages4.len(), 4);
    assert_eq!(pages4[2].flags & 0x04, 0);
    assert_eq!(pages4[3].flags & 0x04, 0x04);
    let c = demux_all("continued.ogg", &bytes4);
    assert_eq!(c.packets.len(), 2);
    assert_eq!(c.packets[0].data(), packets[0].data());
    assert_eq!(c.packets[1].data(), packets[1].data());
}

#[derive(Debug)]
struct PageInfo {
    flags: u8,
    size: usize,
}

fn parse_pages(data: &[u8]) -> Vec<PageInfo> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < data.len() {
        assert_eq!(&data[pos..pos + 4], b"OggS", "page sync at {pos}");
        let flags = data[pos + 5];
        let nsegs = data[pos + 26] as usize;
        let size: usize = data[pos + 27..pos + 27 + nsegs]
            .iter()
            .map(|&s| s as usize)
            .sum();
        out.push(PageInfo { flags, size });
        pos += 27 + nsegs + size;
    }
    out
}

#[test]
fn old_flac_seek_lands_on_frame() {
    // ogg_read_seek/ogg_read_timestamp work for the old FLAC mapping too:
    // granules are plain sample counts at 1/44100.
    let data = fixture_bytes("old_flac.ogg.hex");
    let mut io = MemoryIo::from_slice(&data);
    let mut demux = OggDemuxer::new();
    let mut ctx = AVFormatContext::new("old_flac.ogg");
    demux.read_header(&mut ctx, &mut io).unwrap();
    demux.read_seek(&mut ctx, &mut io, 0, false).unwrap();
    let p = demux.read_packet(&mut ctx, &mut io).unwrap();
    assert_eq!(p.pts, 0);
    assert_eq!(p.size(), 353);
}

#[test]
fn old_flac_header_only_stream_ends_with_eof() {
    // Only the native `fLaC` header page: every packet is consumed as a
    // header (nb_header = 0), so read_header runs to EOF, like upstream.
    let data = fixture_bytes("old_flac.ogg.hex");
    let nsegs = data[26] as usize;
    let size: usize = data[27..27 + nsegs].iter().map(|&s| s as usize).sum();
    let page_end = 27 + nsegs + size;
    let header_page = &data[..page_end];

    let mut io = MemoryIo::from_slice(header_page);
    let mut demux = OggDemuxer::new();
    let mut ctx = AVFormatContext::new("header_only.ogg");
    let err = demux.read_header(&mut ctx, &mut io).unwrap_err();
    assert_eq!(err, AVERROR_EOF);
    // The stream was created and identified as old FLAC with no time base.
    assert_eq!(ctx.streams.len(), 1);
    assert_eq!(ctx.streams[0].codecpar.codec_id, AV_CODEC_ID_FLAC);
}
