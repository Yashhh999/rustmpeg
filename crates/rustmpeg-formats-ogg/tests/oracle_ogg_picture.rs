//! Oracle test for attached pictures from Ogg Vorbis comments
//! (`METADATA_BLOCK_PICTURE` -> `ff_flac_parse_picture` ->
//! `AV_DISPOSITION_ATTACHED_PIC` stream).
//!
//! `pic_vorbis.ogg` was produced by the Gyan FFmpeg 9.1 (see
//! `tests/fixtures/ogg_picture_oracle.txt` for the exact commands). The
//! embedded fixture is compared against the ffprobe 9.1 record (streams,
//! tags and the full packet list from open, cover art first) and against the
//! attached picture extracted with `ffmpeg -i pic.ogg -map 0:v -c copy
//! extract.png` (size + MD5). The remaining tests pin the error paths of
//! `vorbis_parse_single_comment`: invalid base64, short or truncated picture
//! blocks and unknown mimetypes never add a stream, never become metadata
//! tags and never panic.

use std::path::PathBuf;

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{
    AVFormatContext, AVStream, InputFormat, OutputFormat, disposition,
};
use rustmpeg_formats_ogg::{OggDemuxer, OggMuxer, vorbis, vorbiscomment};
use rustmpeg_util::{
    av_base64_encode_to_vec, av_md5_digest, pkt_flag, AVERROR_EOF, AV_NOPTS_VALUE,
};

fn fixture_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn hex_bytes(s: &str) -> Vec<u8> {
    let digits: Vec<u8> = s.bytes().filter(u8::is_ascii_hexdigit).collect();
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
    if s == "N" || s.is_empty() {
        None
    } else {
        Some(s.parse().expect("timestamp"))
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct StreamRec {
    index: i32,
    codec: String,
    codec_type: String,
    width: i32,
    height: i32,
    attached_pic: bool,
    attached_size: i64,
    attached_md5: String,
    comment: String,
    title: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct PktRec {
    stream: i32,
    pts: Option<i64>,
    dts: Option<i64>,
    size: usize,
    duration: Option<i64>,
    key: bool,
}

#[derive(Debug, Clone, Default)]
struct Oracle {
    name: String,
    streams: Vec<StreamRec>,
    packets: Vec<PktRec>,
}

fn load_oracle(name: &str) -> Oracle {
    let text = std::fs::read_to_string(fixture_dir().join(name)).expect("oracle text");
    let mut out = Oracle::default();
    for line in text.lines() {
        if line.is_empty() || line.starts_with('#') || line == "END" {
            continue;
        }
        let f: Vec<&str> = line.split('|').collect();
        match f[0] {
            "FILE" => out.name = f[1].to_string(),
            "STREAM" => out.streams.push(StreamRec {
                index: f[1].parse().expect("index"),
                codec: f[2].to_string(),
                codec_type: f[3].to_string(),
                width: f[4].parse().expect("width"),
                height: f[5].parse().expect("height"),
                attached_pic: f[6] == "1",
                attached_size: f[7].parse().expect("attached size"),
                attached_md5: f[8].to_string(),
                comment: f[9].to_string(),
                title: f[10].to_string(),
            }),
            "PACKET" => out.packets.push(PktRec {
                stream: f[1].parse().expect("stream"),
                pts: opt_i64(f[2]),
                dts: opt_i64(f[3]),
                size: f[4].parse().expect("size"),
                duration: opt_i64(f[5]),
                key: f[6].starts_with('K'),
            }),
            other => panic!("unknown oracle record {other}"),
        }
    }
    out
}

fn codec_name(id: i32) -> &'static str {
    match id {
        AV_CODEC_ID_VORBIS => "vorbis",
        AV_CODEC_ID_OPUS => "opus",
        AV_CODEC_ID_PNG => "png",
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

fn tag<'a>(st: &'a rustmpeg_format_core::context::AVStream, key: &str) -> &'a str {
    st.metadata
        .iter()
        .find(|(k, _)| k == key)
        .map_or("", |(_, v)| v.as_str())
}

fn check_demux_oracle(oracle_file: &str, fixture: &str) {
    let o = load_oracle(oracle_file);
    assert_eq!(o.name, fixture);
    let data = fixture_bytes(&o.name);

    let mut io = MemoryIo::from_slice(&data);
    let mut demux = OggDemuxer::new();
    let mut ctx = AVFormatContext::new("pic.ogg");
    demux
        .read_header(&mut ctx, &mut io)
        .unwrap_or_else(|e| panic!("read_header failed with {e}"));

    assert_eq!(ctx.streams.len(), o.streams.len(), "stream count");
    for (i, exp) in o.streams.iter().enumerate() {
        let st = &ctx.streams[i];
        assert_eq!(st.index, exp.index, "stream {i} index");
        assert_eq!(codec_name(st.codecpar.codec_id), exp.codec, "stream {i} codec");
        assert_eq!(
            media_type_name(st.codecpar.codec_type),
            exp.codec_type,
            "stream {i} type"
        );
        assert_eq!(st.codecpar.width, exp.width, "stream {i} width");
        assert_eq!(st.codecpar.height, exp.height, "stream {i} height");
        assert_eq!(
            st.disposition & disposition::ATTACHED_PIC != 0,
            exp.attached_pic,
            "stream {i} attached_pic disposition"
        );
        if exp.attached_pic {
            let pic = st.attached_pic.as_ref().expect("attached picture packet");
            assert_eq!(pic.size() as i64, exp.attached_size, "stream {i} picture size");
            assert_eq!(md5_hex(pic.data()), exp.attached_md5, "stream {i} picture md5");
            // ff_add_attached_pic: pkt->stream_index = st->index and KEY.
            assert_eq!(pic.stream_index, st.index, "stream {i} picture packet index");
            assert_ne!(
                pic.flags & pkt_flag::KEY,
                0,
                "stream {i} picture packet key flag"
            );
            // The picture is not a codec extradata blob.
            assert!(st.codecpar.extradata.is_empty(), "stream {i} extradata");
        }
        assert_eq!(tag(st, "comment"), exp.comment, "stream {i} comment tag");
        assert_eq!(tag(st, "title"), exp.title, "stream {i} title tag");
    }

    // METADATA_BLOCK_PICTURE is consumed, never exposed as a tag.
    assert!(
        ctx.streams[0]
            .metadata
            .iter()
            .all(|(k, _)| !k.eq_ignore_ascii_case("METADATA_BLOCK_PICTURE")),
        "picture tag leaked into metadata"
    );

    let mut ours = Vec::new();
    loop {
        match demux.read_packet(&mut ctx, &mut io) {
            Ok(p) => {
                // compute_pkt_fields marks intra-only codecs (all the audio
                // mappings) as key frames; the Ogg demuxer itself only sets
                // the flag for Theora/VP8/Dirac/OGM granules.
                let audio = ctx.streams[p.stream_index as usize].codecpar.codec_type
                    == AVMEDIA_TYPE_AUDIO;
                ours.push(PktRec {
                    stream: p.stream_index,
                    pts: (p.pts != AV_NOPTS_VALUE).then_some(p.pts),
                    dts: (p.dts != AV_NOPTS_VALUE).then_some(p.dts),
                    size: p.size(),
                    duration: (p.duration != 0).then_some(p.duration),
                    key: p.flags & pkt_flag::KEY != 0 || audio,
                });
            }
            Err(e) => {
                assert_eq!(e, AVERROR_EOF, "expected clean EOF");
                break;
            }
        }
    }
    assert_eq!(ours.len(), o.packets.len(), "packet count");
    for (i, (a, b)) in ours.iter().zip(o.packets.iter()).enumerate() {
        assert_eq!(a, b, "packet {i}");
    }
}

#[test]
fn demux_matches_ffprobe_oracle() {
    check_demux_oracle("ogg_picture_oracle.txt", "pic_vorbis.ogg.hex");
}

#[test]
fn demux_opus_picture_matches_ffprobe_oracle() {
    // A second mapping (OpusTags) embedding the same FLAC picture comment:
    // the cover art is still the first packet from open.
    check_demux_oracle("ogg_picture_opus_oracle.txt", "opus_pic.ogg.hex");
}

#[test]
fn open_queues_attached_picture_like_ffprobe() {
    // avformat_open_input() calls avformat_queue_attached_pictures() after
    // read_header(). System ffprobe 9.1 on pic_vorbis.ogg from the very start:
    //   ffprobe -show_entries packet=stream_index,pts,dts,duration,size,flags,pos
    //   stream 1: pts/dts/duration/pos N/A, size 102, flags K__
    //   stream 0: -128/-128/128, size 31, flags K__
    let data = fixture_bytes("pic_vorbis.ogg.hex");
    let mut io = MemoryIo::from_slice(&data);
    let mut demux = OggDemuxer::new();
    let mut ctx = AVFormatContext::new("pic.ogg");
    demux.read_header(&mut ctx, &mut io).unwrap();

    let p = demux.read_packet(&mut ctx, &mut io).unwrap();
    assert_eq!(p.stream_index, 1, "cover art is the first packet");
    assert_eq!(p.pts, AV_NOPTS_VALUE);
    assert_eq!(p.dts, AV_NOPTS_VALUE);
    assert_eq!(p.duration, 0);
    let pic = ctx.streams[1].attached_pic.as_ref().expect("attached pic");
    assert_eq!(p.size(), pic.size());
    assert_eq!(md5_hex(p.data()), md5_hex(pic.data()));
    assert_ne!(p.flags & pkt_flag::KEY, 0);
    assert_eq!(p.pos, -1, "attached pic has no byte position");

    // The queue is drained once: the next packet comes from the demuxer.
    let p = demux.read_packet(&mut ctx, &mut io).unwrap();
    assert_eq!(p.stream_index, 0);
    assert_eq!((p.pts, p.dts), (-128, -128));
    assert_eq!(p.duration, 128);
    assert_eq!(p.size(), 31);
}

/// Minimal `AVFormatContext` with one stream, as `ogg_new_stream` creates it.
fn one_stream_ctx() -> AVFormatContext {
    let mut ctx = AVFormatContext::new("comment.ogg");
    ctx.new_stream();
    ctx
}

/// A Vorbis comment block with the given `key=value` entries.
fn comment_block(entries: &[&[u8]]) -> Vec<u8> {
    let mut v = Vec::new();
    v.extend_from_slice(&4u32.to_le_bytes());
    v.extend_from_slice(b"test");
    v.extend_from_slice(&(entries.len() as u32).to_le_bytes());
    for e in entries {
        v.extend_from_slice(&(e.len() as u32).to_le_bytes());
        v.extend_from_slice(e);
    }
    v
}

/// A FLAC picture block (`METADATA_BLOCK_PICTURE` payload).
fn picture_block(mime: &[u8], desc: &[u8], data: &[u8]) -> Vec<u8> {
    let mut v = Vec::new();
    v.extend_from_slice(&3u32.to_be_bytes()); // Cover (front)
    v.extend_from_slice(&(mime.len() as u32).to_be_bytes());
    v.extend_from_slice(mime);
    v.extend_from_slice(&(desc.len() as u32).to_be_bytes());
    v.extend_from_slice(desc);
    for x in [16u32, 16, 24, 0, data.len() as u32] {
        v.extend_from_slice(&x.to_be_bytes());
    }
    v.extend_from_slice(data);
    v
}

fn picture_entry(block: &[u8]) -> Vec<u8> {
    let mut e = b"METADATA_BLOCK_PICTURE=".to_vec();
    e.extend_from_slice(&av_base64_encode_to_vec(block));
    e
}

#[test]
fn invalid_picture_comments_do_not_add_streams() {
    // Invalid base64: av_base64_decode fails, nothing happens.
    let mut ctx = one_stream_ctx();
    let c = comment_block(&[b"METADATA_BLOCK_PICTURE=!!!!"]);
    assert_eq!(vorbiscomment::parse_comment_pictures(&mut ctx, 0, &c), Ok(0));
    assert_eq!(ctx.streams.len(), 1);
    assert!(ctx.streams[0].metadata.is_empty());

    // Valid base64 but a too-short picture block: the FLAC parser returns 0.
    let mut ctx = one_stream_ctx();
    let short = picture_entry(&[0u8; 8]);
    let c = comment_block(&[&short]);
    assert_eq!(vorbiscomment::parse_comment_pictures(&mut ctx, 0, &c), Ok(0));
    assert_eq!(ctx.streams.len(), 1);
    assert!(ctx.streams[0].metadata.is_empty());

    // Unknown mimetype: no stream (and no tag).
    let mut ctx = one_stream_ctx();
    let block = picture_block(b"image/unknown", b"", &[1, 2, 3]);
    let entry = picture_entry(&block);
    let c = comment_block(&[&entry]);
    assert_eq!(vorbiscomment::parse_comment_pictures(&mut ctx, 0, &c), Ok(0));
    assert_eq!(ctx.streams.len(), 1);
    assert!(ctx.streams[0].metadata.is_empty());

    // Truncated picture data (data length beyond the block): no stream.
    let mut block = picture_block(b"image/png", b"", &[0u8; 4]);
    let n = block.len();
    block[n - 8..n - 4].copy_from_slice(&100u32.to_be_bytes());
    let mut ctx = one_stream_ctx();
    let entry = picture_entry(&block);
    let c = comment_block(&[&entry]);
    assert_eq!(vorbiscomment::parse_comment_pictures(&mut ctx, 0, &c), Ok(0));
    assert_eq!(ctx.streams.len(), 1);
    assert!(ctx.streams[0].metadata.is_empty());
}

#[test]
fn valid_picture_adds_stream_and_keeps_other_tags() {
    let png = b"\x89PNG\r\n\x1a\nfake-png-payload";
    let block = picture_block(b"image/png", b"Cover desc", png);
    let entry = picture_entry(&block);
    let mut ctx = one_stream_ctx();
    let c = comment_block(&[b"TITLE=Song", &entry, b"ARTIST=Someone"]);
    assert_eq!(vorbiscomment::parse_comment_pictures(&mut ctx, 0, &c), Ok(2));

    assert_eq!(ctx.streams.len(), 2);
    assert_eq!(ctx.streams[0].metadata.len(), 2);
    let pic = &ctx.streams[1];
    assert_ne!(pic.disposition & disposition::ATTACHED_PIC, 0);
    assert_eq!(pic.codecpar.codec_type, AVMEDIA_TYPE_VIDEO);
    assert_eq!(pic.codecpar.codec_id, AV_CODEC_ID_PNG);
    assert_eq!((pic.codecpar.width, pic.codecpar.height), (16, 16));
    let pkt = pic.attached_pic.as_ref().expect("attached pic");
    assert_eq!(pkt.data(), png);
    assert_eq!(tag(pic, "comment"), "Cover (front)");
    assert_eq!(tag(pic, "title"), "Cover desc");
}

#[test]
fn stream_comment_marks_metadata_updated() {
    let mut ctx = one_stream_ctx();
    let block = picture_block(b"image/png", b"", b"\x89PNG\r\n\x1a\nx");
    let entry = picture_entry(&block);
    let c = comment_block(&[b"TITLE=Song", &entry]);
    assert_eq!(vorbis::stream_comment(&mut ctx, 0, &c), 1);
    assert_eq!(ctx.streams.len(), 2);
    assert_ne!(
        ctx.streams[0].event_flags & vorbis::AVSTREAM_EVENT_FLAG_METADATA_UPDATED,
        0
    );

    // No ordinary tags -> no metadata update event (the picture still lands).
    let mut ctx = one_stream_ctx();
    let c = comment_block(&[&entry]);
    assert_eq!(vorbis::stream_comment(&mut ctx, 0, &c), 0);
    assert_eq!(ctx.streams.len(), 2);
    assert_eq!(
        ctx.streams[0].event_flags & vorbis::AVSTREAM_EVENT_FLAG_METADATA_UPDATED,
        0
    );
}

#[test]
fn seek_with_attached_picture_stream() {
    // av_seek_frame() queues attached pictures (avformat_queue_attached_pictures)
    // and av_read_frame returns them before any demuxed packet; the extra
    // AVStream (no matching Ogg stream) must not disturb the seek itself.
    let data = fixture_bytes("pic_vorbis.ogg.hex");
    let mut io = MemoryIo::from_slice(&data);
    let mut demux = OggDemuxer::new();
    let mut ctx = AVFormatContext::new("pic.ogg");
    demux.read_header(&mut ctx, &mut io).unwrap();
    demux.read_seek(&mut ctx, &mut io, 4_410, false).unwrap();
    let p = demux.read_packet(&mut ctx, &mut io).unwrap();
    assert_eq!(p.stream_index, 1, "queued picture comes first");
    assert_eq!(p.size(), 102);
    let p = demux.read_packet(&mut ctx, &mut io).unwrap();
    assert_eq!(p.stream_index, 0);
}

/// One packet of the post-seek oracle (`PKT|stream|pts|dts|duration|size|pos|flags`).
#[derive(Debug, Clone, PartialEq, Eq)]
struct SeekPkt {
    stream: i32,
    pts: i64,
    dts: i64,
    duration: i64,
    size: usize,
    pos: i64,
    key: bool,
}

/// `(fixture name, target ts in AV_TIME_BASE, expected packets)`.
fn load_seek_oracle() -> (String, i64, Vec<SeekPkt>) {
    let text = std::fs::read_to_string(fixture_dir().join("ogg_picture_seek_oracle.txt"))
        .expect("seek oracle text");
    let mut name = String::new();
    let mut ts = 0i64;
    let mut packets = Vec::new();
    for line in text.lines() {
        if line.is_empty() || line.starts_with('#') || line == "END" {
            continue;
        }
        let f: Vec<&str> = line.split('|').collect();
        match f[0] {
            "FILE" => name = f[1].to_string(),
            "SEEK" => ts = f[1].parse().expect("seek ts"),
            "PKT" => packets.push(SeekPkt {
                stream: f[1].parse().expect("stream"),
                pts: f[2].parse().expect("pts"),
                dts: f[3].parse().expect("dts"),
                duration: f[4].parse().expect("duration"),
                size: f[5].parse().expect("size"),
                pos: f[6].parse().expect("pos"),
                key: f[7].starts_with('K'),
            }),
            other => panic!("unknown seek oracle record {other}"),
        }
    }
    (name, ts, packets)
}

#[test]
fn seek_file_queues_attached_picture_like_ffprobe() {
    // ffprobe -read_intervals 1.5% calls
    //   avformat_seek_file(s, -1, -INT64_MAX, 1500000, INT64_MAX, 0)
    // then reads packets with av_read_frame. The first packet is the queued
    // attached picture: pts/dts interpolated from the landing cur_dts and
    // duration from r_frame_rate, exactly as compute_pkt_fields() does.
    let (name, ts, expected) = load_seek_oracle();
    assert_eq!(name, "pic_seek.ogg.hex");
    let data = fixture_bytes(&name);

    let mut io = MemoryIo::from_slice(&data);
    let mut demux = OggDemuxer::new();
    let mut ctx = AVFormatContext::new("pic_seek.ogg");
    demux.read_header(&mut ctx, &mut io).unwrap();

    // avformat_find_stream_info(): a video stream without r_frame_rate gets
    // the inverse of its time base when the codec framerate is unknown.
    for st in &mut ctx.streams {
        if st.codecpar.codec_type == AVMEDIA_TYPE_VIDEO
            && st.r_frame_rate.num == 0
            && st.codec_framerate.num == 0
        {
            st.r_frame_rate = st.time_base.inv_q();
        }
    }

    demux
        .read_seek_file(&mut ctx, &mut io, -1, -i64::MAX, ts, i64::MAX, 0)
        .unwrap_or_else(|e| panic!("seek file to {ts} us failed with {e}"));

    let mut ours = Vec::new();
    let mut first_md5 = String::new();
    while ours.len() < expected.len() {
        let p = demux
            .read_packet(&mut ctx, &mut io)
            .unwrap_or_else(|e| panic!("packet {} failed with {e}", ours.len()));
        if ours.is_empty() {
            first_md5 = md5_hex(p.data());
        }
        let audio = ctx.streams[p.stream_index as usize].codecpar.codec_type == AVMEDIA_TYPE_AUDIO;
        ours.push(SeekPkt {
            stream: p.stream_index,
            pts: p.pts,
            dts: p.dts,
            duration: p.duration,
            size: p.size(),
            pos: p.pos,
            key: p.flags & pkt_flag::KEY != 0 || audio,
        });
    }
    for (i, (a, b)) in ours.iter().zip(expected.iter()).enumerate() {
        assert_eq!(a, b, "packet {i}");
    }

    // The queued packet is the stream's attached picture itself.
    let pic = ctx.streams[1].attached_pic.as_ref().expect("attached pic");
    assert_eq!(ours[0].stream, 1);
    assert_eq!(ours[0].size, pic.size());
    assert_eq!(ours[0].pos, -1, "attached pic has no byte position");
    assert_eq!(first_md5, md5_hex(pic.data()), "picture payload");
}

#[test]
fn muxer_rejects_attached_picture_stream_like_upstream() {
    // System ffmpeg 9.1 on pic.ogg:
    //   [ogg] Unsupported codec id in stream 1
    //   Could not write header (incorrect codec parameters ?): Invalid argument
    let data = fixture_bytes("pic_vorbis.ogg.hex");
    let mut io = MemoryIo::from_slice(&data);
    let mut demux = OggDemuxer::new();
    let mut inctx = AVFormatContext::new("pic.ogg");
    demux.read_header(&mut inctx, &mut io).unwrap();

    let mut outctx = AVFormatContext::new("out.ogg");
    for st in &inctx.streams {
        let mut n = AVStream::new(st.index);
        n.codecpar = st.codecpar.clone();
        n.time_base = st.time_base;
        outctx.streams.push(n);
    }
    let mut mux = OggMuxer::new();
    let mut out = MemoryIo::new_writable();
    assert_eq!(mux.write_header(&mut outctx, &mut out).unwrap_err(), -22);
}

#[test]
fn parse_without_picture_support_keeps_the_tag() {
    // ff_vorbis_comment(..., parse_picture = 0) stores the entry verbatim.
    let block = picture_block(b"image/png", b"", b"data");
    let entry = picture_entry(&block);
    let c = comment_block(&[&entry]);
    let mut ctx = AVFormatContext::new("pic.ogg");
    let mut meta = Vec::new();
    assert_eq!(vorbiscomment::parse_comment(&mut ctx, &c, &mut meta), Ok(1));
    assert_eq!(meta.len(), 1);
    assert_eq!(meta[0].0, "METADATA_BLOCK_PICTURE");
}
