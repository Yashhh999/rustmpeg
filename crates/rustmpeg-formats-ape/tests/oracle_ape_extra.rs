//! Differential oracle for the APE tag extension (`libavformat/apetag.c`):
//! text fields into format metadata, binary fields into attached-picture /
//! attachment streams, and the stream/format metadata ordering.
//!
//! `tests/ape_tag_extra/oracle_ape_extra.txt` was generated once with the
//! system FFmpeg 9.1 (`ffprobe -show_format -show_streams` plus
//! `ffmpeg -map 0:v -c copy -f data` for the attached-picture payload hash),
//! so the test runs standalone. The fixtures are real APE files with an
//! APEv2 tag appended (the tag bytes are part of the last packet, exactly
//! like upstream).

mod common;

use std::collections::BTreeMap;

use common::{fixture_dir, hex_bytes};
use rustmpeg_codec_core::codec_id::{
    AVMEDIA_TYPE_ATTACHMENT, AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_UNKNOWN, AVMEDIA_TYPE_VIDEO,
    AV_CODEC_ID_APE, AV_CODEC_ID_MJPEG, AV_CODEC_ID_NONE, AV_CODEC_ID_PNG,
};
use rustmpeg_codec_core::traits::Decoder as _;
use rustmpeg_codecs_audio::ApeDecoder;
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{disposition, AVFormatContext, InputFormat};
use rustmpeg_formats_ape::{ApeBinaryTagFilename, ApeDemuxer};
use rustmpeg_util::AVERROR_EOF;

#[derive(Debug, Clone, Default)]
struct StreamOracle {
    index: i32,
    codec_type: String,
    codec_name: String,
    attached_pic: i32,
    extradata_size: usize,
    time_base: String,
    tags: Vec<(String, String)>,
}

#[derive(Debug, Clone, Default)]
struct Oracle {
    probe: i32,
    format: String,
    fmt_tags: Vec<(String, String)>,
    streams: Vec<StreamOracle>,
    pic: Option<(usize, String)>,
}

fn extra_dir() -> std::path::PathBuf {
    fixture_dir().join("../ape_tag_extra")
}

fn extra_fixture(name: &str) -> Vec<u8> {
    let p = extra_dir().join(name);
    std::fs::read(&p).unwrap_or_else(|e| panic!("read fixture {}: {e}", p.display()))
}

fn parse_kv(s: &str) -> (String, String) {
    let (k, v) = s.split_once('=').expect("key=value");
    (k.to_string(), v.to_string())
}

fn load_oracle() -> BTreeMap<String, Oracle> {
    let text = include_str!("ape_tag_extra/oracle_ape_extra.txt");
    let mut map = BTreeMap::new();
    let mut name = String::new();
    let mut cur = Oracle::default();
    for line in text.lines() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let (kind, rest) = line.split_once('|').unwrap_or((line, ""));
        match kind {
            "FILE" => {
                name = rest.to_string();
                cur = Oracle::default();
            }
            "PROBE" => cur.probe = rest.parse().expect("probe"),
            "FORMAT" => cur.format = rest.to_string(),
            "FMTTAG" => cur.fmt_tags.push(parse_kv(rest)),
            "STREAM" => {
                let f: Vec<&str> = rest.split('|').collect();
                assert_eq!(f.len(), 6, "STREAM fields");
                cur.streams.push(StreamOracle {
                    index: f[0].parse().expect("index"),
                    codec_type: f[1].to_string(),
                    codec_name: f[2].to_string(),
                    attached_pic: f[3].parse().expect("attached_pic"),
                    extradata_size: f[4].parse().expect("extradata_size"),
                    time_base: f[5].to_string(),
                    tags: Vec::new(),
                });
            }
            "STREAMTAG" => cur
                .streams
                .last_mut()
                .expect("STREAMTAG after STREAM")
                .tags
                .push(parse_kv(rest)),
            "PIC" => {
                let (size, hash) = rest.split_once('|').expect("PIC size|hash");
                cur.pic = Some((size.parse().expect("pic size"), hash.to_string()));
            }
            "END" => {
                map.insert(std::mem::take(&mut name), std::mem::take(&mut cur));
            }
            other => panic!("unknown oracle line kind {other}"),
        }
    }
    map
}

fn codec_type(s: &str) -> i32 {
    match s {
        "audio" => AVMEDIA_TYPE_AUDIO,
        "video" => AVMEDIA_TYPE_VIDEO,
        "attachment" => AVMEDIA_TYPE_ATTACHMENT,
        "unknown" => AVMEDIA_TYPE_UNKNOWN,
        other => panic!("unexpected codec type {other}"),
    }
}

fn codec_id(name: &str) -> i32 {
    match name {
        "ape" => AV_CODEC_ID_APE,
        "png" => AV_CODEC_ID_PNG,
        "mjpeg" => AV_CODEC_ID_MJPEG,
        "" => AV_CODEC_ID_NONE,
        other => panic!("unexpected codec name {other}"),
    }
}

fn fnv1a32(data: &[u8]) -> String {
    let mut h: u32 = 0x811C_9DC5;
    for &b in data {
        h ^= u32::from(b);
        h = h.wrapping_mul(0x0100_0193);
    }
    format!("{h:08x}")
}

fn metadata_vec(m: Option<&rustmpeg_util::opt::AVDictionary>) -> Vec<(String, String)> {
    m.map(|m| {
        m.entries()
            .iter()
            .map(|e| (e.key.clone(), e.value.clone().unwrap_or_default()))
            .collect()
    })
    .unwrap_or_default()
}

fn demux(name: &str) -> (ApeDemuxer, AVFormatContext, MemoryIo, usize) {
    let data = extra_fixture(name);
    let len = data.len();
    let mut demux = ApeDemuxer::new();
    let mut ctx = AVFormatContext::new(name);
    let mut io = MemoryIo::from_slice(&data);
    demux
        .read_header(&mut ctx, &mut io)
        .unwrap_or_else(|e| panic!("{name}: read_header {e}"));
    (demux, ctx, io, len)
}

#[test]
fn tag_streams_match_ffprobe_oracle() {
    let oracle = load_oracle();
    assert_eq!(oracle.len(), 11, "all extension fixtures are covered");
    for (name, o) in &oracle {
        let data = extra_fixture(name);
        assert_eq!(ApeDemuxer::probe_bytes(&data), o.probe, "{name}: probe");
        let (demux, ctx, _, _) = demux(name);
        assert_eq!(ctx.format_name, o.format, "{name}: format name");
        assert_eq!(
            metadata_vec(ctx.metadata.as_ref()),
            o.fmt_tags,
            "{name}: format metadata order/content"
        );
        // The public ApeDemuxer view mirrors the format metadata.
        assert_eq!(
            demux.tags().to_vec(),
            o.fmt_tags,
            "{name}: demuxer tags view"
        );
        assert_eq!(ctx.streams.len(), o.streams.len(), "{name}: stream count");
        for (st, so) in ctx.streams.iter().zip(&o.streams) {
            assert_eq!(st.index, so.index, "{name}: stream index");
            assert_eq!(
                st.codecpar.codec_type,
                codec_type(&so.codec_type),
                "{name}: stream {} codec type",
                so.index
            );
            assert_eq!(
                st.codecpar.codec_id,
                codec_id(&so.codec_name),
                "{name}: stream {} codec id",
                so.index
            );
            assert_eq!(
                i32::from(st.disposition & disposition::ATTACHED_PIC != 0),
                so.attached_pic,
                "{name}: stream {} attached_pic",
                so.index
            );
            assert_eq!(
                st.codecpar.extradata.len(),
                so.extradata_size,
                "{name}: stream {} extradata size",
                so.index
            );
            assert_eq!(
                format!("{}/{}", st.time_base.num, st.time_base.den),
                so.time_base,
                "{name}: stream {} time base",
                so.index
            );
            assert_eq!(st.metadata, so.tags, "{name}: stream {} metadata", so.index);
        }
        if let Some((size, hash)) = &o.pic {
            let st = ctx
                .streams
                .iter()
                .find(|s| s.disposition & disposition::ATTACHED_PIC != 0)
                .expect("attached picture stream");
            let pic = st.attached_pic.as_ref().expect("attached_pic packet");
            assert_eq!(pic.size(), *size, "{name}: attached pic size");
            assert_eq!(fnv1a32(pic.data()), *hash, "{name}: attached pic payload");
            assert!(pic.is_key(), "{name}: attached pic is a key packet");
            assert_eq!(pic.stream_index, st.index, "{name}: attached pic stream index");
        }
    }
}

#[test]
fn tag_start_and_packet_count_are_unchanged_by_tags() {
    // The tags were appended to the original fixture, so the tag start is the
    // original file size: new20.ape = 216 bytes, multi4.ape = 552 bytes.
    let cases = [
        ("text_fields.ape", 216i64, 1usize),
        ("cover_png.ape", 216, 1),
        ("attach_bin.ape", 216, 1),
        ("no_payload.ape", 216, 1),
        ("tag_header.ape", 216, 1),
        ("bad_key.ape", 216, 1),
        ("multi_tag.ape", 552, 4),
        ("long_filename.ape", 216, 1),
        ("payload_past_eof.ape", 216, 1),
        ("unterminated_filename.ape", 216, 1),
    ];
    for (name, tag_start, packets) in cases {
        let (mut demux, mut ctx, mut io, len) = demux(name);
        assert_eq!(demux.apetag_start(), tag_start, "{name}: tag start");
        assert!(tag_start < len as i64, "{name}: tag is inside the file");
        let mut n = 0;
        loop {
            match demux.read_packet(&mut ctx, &mut io) {
                Ok(_) => n += 1,
                Err(e) => {
                    assert_eq!(e, AVERROR_EOF, "{name}: clean EOF");
                    break;
                }
            }
        }
        assert_eq!(n, packets, "{name}: audio packets");
    }
}

#[test]
fn binary_field_edge_cases() {
    // Filename-only binary field: upstream creates the stream first and
    // returns before removing it, so an empty stream remains.
    let (_, ctx, _, _) = demux("no_payload.ape");
    assert_eq!(ctx.streams.len(), 2);
    let st = &ctx.streams[1];
    assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_UNKNOWN);
    assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_NONE);
    assert!(st.attached_pic.is_none());
    assert!(st.codecpar.extradata.is_empty());

    // Invalid key character: parsing stops, later fields never appear.
    let (bad, _, _, _) = demux("bad_key.ape");
    assert_eq!(bad.tags(), &[("Good".to_string(), "yes".to_string())]);

    // Header flag: the tag starts 32 bytes before the fields.
    let (hdr, _, _, len) = demux("tag_header.ape");
    let data = extra_fixture("tag_header.ape");
    assert_eq!(hdr.apetag_start(), len as i64 - 88);
    assert_eq!(&data[hdr.apetag_start() as usize..][..8], b"APETAGEX");

    // Attachment payload lives in extradata, not in attached_pic.
    let (_, ctx, _, _) = demux("attach_bin.ape");
    assert_eq!(ctx.streams[1].codecpar.codec_type, AVMEDIA_TYPE_ATTACHMENT);
    assert_eq!(
        ctx.streams[1].codecpar.extradata,
        b"hello attachment payload"
    );
    assert!(ctx.streams[1].attached_pic.is_none());

    // Attached picture: payload is the file bytes after the filename+NUL.
    let (_, ctx, _, _) = demux("cover_png.ape");
    let pic = ctx.streams[1].attached_pic.as_ref().unwrap();
    assert!(pic.data().starts_with(&hex_bytes("89504e470d0a1a0a")));
    assert_eq!(pic.data().len(), 73);

    // Long stored filename (> 1023 bytes): avio_get_str truncates it into
    // the 1024-byte C buffer but still consumes the field up to its NUL, so
    // the payload that follows is the complete 73-byte PNG (ffprobe 9.1:
    // extradata_size=73, metadata value = 1023 'a's).
    let (_, ctx, _, _) = demux("long_filename.ape");
    assert_eq!(ctx.streams[1].codecpar.codec_type, AVMEDIA_TYPE_ATTACHMENT);
    assert_eq!(ctx.streams[1].codecpar.extradata.len(), 73);
    assert_eq!(ctx.streams[1].metadata[0].0, "Cover Art (Front)");
    assert_eq!(ctx.streams[1].metadata[0].1, "a".repeat(1023));

    // Binary payload longer than the bytes left in the file: av_get_packet
    // keeps the 32-byte tag footer as a short (CORRUPT) read and
    // ff_add_attached_pic accepts it (ffprobe 9.1: png attached picture).
    let data = extra_fixture("payload_past_eof.ape");
    let (_, ctx, _, _) = demux("payload_past_eof.ape");
    let st = &ctx.streams[1];
    assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_VIDEO);
    assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_PNG);
    assert_ne!(st.disposition & disposition::ATTACHED_PIC, 0);
    let pic = st.attached_pic.as_ref().unwrap();
    assert_eq!(pic.data(), &data[data.len() - 32..]);
    assert_ne!(pic.flags & rustmpeg_util::pkt_flag::CORRUPT, 0);
    assert!(pic.is_key());
}

#[test]
fn non_utf8_binary_filename_keeps_raw_bytes_and_lossy_metadata() {
    // cover_png-style APE file whose stored picture filename is
    // `bad\xff.png`: the extension still matches `.png` on raw bytes, the
    // UTF-8 metadata value uses U+FFFD, and the raw bytes are available.
    let (demux, ctx, _, len) = demux("nonutf8_filename.ape");
    assert_eq!(len, 410);
    assert_eq!(demux.apetag_start(), 216);
    assert_eq!(demux.tags(), &[("Artist".to_string(), "Someone".to_string())]);
    assert_eq!(ctx.streams.len(), 2);
    let st = &ctx.streams[1];
    assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_VIDEO);
    assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_PNG);
    assert_eq!(
        st.metadata,
        vec![(
            "Cover Art (Front)".to_string(),
            "bad\u{FFFD}.png".to_string()
        )]
    );
    let expected = ApeBinaryTagFilename {
        key: "Cover Art (Front)".to_string(),
        stream_index: 1,
        filename: vec![b'b', b'a', b'd', 0xff, b'.', b'p', b'n', b'g'],
    };
    assert_eq!(demux.tag_filenames(), std::slice::from_ref(&expected));
    assert_eq!(st.attached_pic.as_ref().unwrap().data().len(), 73);

    // The free parser returns the same raw records.
    let data = extra_fixture("nonutf8_filename.ape");
    let mut io = MemoryIo::from_slice(&data);
    let mut ctx2 = AVFormatContext::new("nonutf8_filename.ape");
    let (start, raws) = rustmpeg_formats_ape::ape_parse_tag_with_filenames(&mut ctx2, &mut io);
    assert_eq!(start, 216);
    // Without a pre-existing audio stream the binary field creates stream 0.
    assert_eq!(
        raws,
        vec![ApeBinaryTagFilename {
            stream_index: 0,
            ..expected
        }]
    );
}

fn system_ffmpeg() -> Option<std::ffi::OsString> {
    if let Some(p) = std::env::var_os("FFMPEG") {
        return Some(p);
    }
    let exe = if cfg!(windows) { "ffmpeg.exe" } else { "ffmpeg" };
    for dir in std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default()) {
        let c = dir.join(exe);
        if !c.components().any(|x| x.as_os_str() == "target") && c.is_file() {
            return Some(c.into_os_string());
        }
    }
    None
}

/// The tag bytes belong to the last packet (upstream computes the final
/// packet size from the file size), so decoding a tagged file exercises the
/// decoder's trailing-garbage handling. Compare the PCM against ffmpeg 9.1.
#[test]
fn tagged_files_decode_identically_to_ffmpeg() {
    let Some(ffmpeg) = system_ffmpeg() else {
        eprintln!("system ffmpeg not found; skipping decode oracle");
        return;
    };
    for name in ["text_fields.ape", "multi_tag.ape"] {
        let (mut demux, mut ctx, mut io, _) = demux(name);
        let par = ctx.streams[0].codecpar.clone();
        let mut packets = Vec::new();
        loop {
            match demux.read_packet(&mut ctx, &mut io) {
                Ok(p) => packets.push(p),
                Err(e) => {
                    assert_eq!(e, AVERROR_EOF, "{name}: clean EOF");
                    break;
                }
            }
        }

        let mut dec = ApeDecoder::new();
        dec.open(&par).expect("open APE decoder");
        let mut got: Vec<i16> = Vec::new();
        for (i, p) in packets.iter().enumerate() {
            dec.send_packet(Some(p))
                .unwrap_or_else(|e| panic!("{name}: send packet {i}: {e}"));
            while let Ok(f) = dec.receive_frame() {
                got.extend(
                    f.plane(0)
                        .chunks_exact(2)
                        .map(|c| i16::from_le_bytes([c[0], c[1]])),
                );
            }
        }

        let out = std::process::Command::new(&ffmpeg)
            .args(["-hide_banner", "-loglevel", "error", "-i"])
            .arg(extra_dir().join(name))
            .args(["-f", "s16le", "-c:a", "pcm_s16le", "-"])
            .output()
            .expect("run ffmpeg");
        assert!(
            out.status.success(),
            "{name}: ffmpeg failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let want: Vec<i16> = out
            .stdout
            .chunks_exact(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]]))
            .collect();
        assert_eq!(got.len(), want.len(), "{name}: sample count");
        assert_eq!(got, want, "{name}: PCM vs ffmpeg 9.1");
    }
}
