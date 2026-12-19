//! Oracle differential for Matroska attachments and the Info DateUTC
//! (creation time): `matroskadec.c` `matroska_attachments` +
//! `ff_add_attached_pic` + `matroska_convert_tags`, and `matroskaenc.c`
//! `mkv_write_attachments` / `get_mimetype` / `mkv_write_info`.
//!
//! Fixture: `tests/attachments/attachments.mkv`, produced by ffmpeg 9.1 from
//! the crate's `av_oracle.mkv` (rawvideo yuv420p 64x48 + pcm_s16le), a 256
//! byte fake font and a 4x4 PNG:
//!
//! ```text
//! ffmpeg -i av_oracle.mkv -attach test.ttf \
//!   -metadata:s:t:0 mimetype=application/x-truetype-font \
//!   -metadata:s:t:0 filename=test.ttf -metadata:s:t:0 title="Test Font" \
//!   -metadata:s:t:0 comment="font tag" \
//!   -attach cover.png -metadata:s:t:1 mimetype=image/png \
//!   -metadata:s:t:1 filename=cover.png -metadata:s:t:1 comment="pic tag" \
//!   -metadata creation_time=2024-01-02T03:04:05Z -c copy attachments.mkv
//! ```
//!
//! `tests/attachments/ffprobe.json` is the matching
//! `ffprobe -show_streams -show_format -of json` output; the expected values
//! below are taken from it (attachment stream tags, attached-picture
//! disposition, creation_time).
//!
//! Limits: ffprobe's width/height/pix_fmt for the attached picture come from
//! decoding it in `avformat_find_stream_info`, which this crate does not do;
//! only the fields `matroska_read_header()` itself sets are checked. The
//! muxed file is not byte-identical to matroskaenc.c (CRC-32, SegmentUID,
//! UIDs, MuxingApp differ); the DateUTC payload is compared byte for byte.

use std::process::Command;

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat, disposition};
use rustmpeg_formats_matroska::mux::finish_buffer;
use rustmpeg_formats_matroska::{MatroskaDemuxer, MatroskaMuxer};
use rustmpeg_util::opt::AVDictionary;
use rustmpeg_util::{AVERROR_EOF, AVPacket, AVRational};

type Pairs = Vec<(String, String)>;

fn format_pairs(ctx: &AVFormatContext) -> Pairs {
    ctx.metadata
        .as_ref()
        .map(|d: &AVDictionary| {
            d.entries()
                .iter()
                .filter_map(|e| e.value.as_ref().map(|v| (e.key.clone(), v.clone())))
                .collect()
        })
        .unwrap_or_default()
}

fn dict(entries: &[(&str, &str)]) -> Option<AVDictionary> {
    let mut d: Option<AVDictionary> = None;
    for (k, v) in entries {
        rustmpeg_util::av_dict_set(&mut d, Some(k), Some(v), 0);
    }
    d
}

fn open(data: &[u8]) -> (MatroskaDemuxer, AVFormatContext, MemoryIo) {
    let mut demux = MatroskaDemuxer::new();
    let mut ctx = AVFormatContext::new("attachments.mkv");
    let mut io = MemoryIo::from_slice(data);
    demux.read_header(&mut ctx, &mut io).expect("read_header");
    (demux, ctx, io)
}

fn drain(demux: &mut MatroskaDemuxer, ctx: &mut AVFormatContext, io: &mut MemoryIo) -> usize {
    let mut n = 0;
    loop {
        match demux.read_packet(ctx, io) {
            Ok(_) => n += 1,
            Err(e) => {
                assert_eq!(e, AVERROR_EOF);
                return n;
            }
        }
    }
}

/// Payload of the first `DateUTC` (0x4461) element: id, 1-byte size 8, then
/// the 8-byte nanoseconds-since-2001 value.
fn date_utc_payload(bytes: &[u8]) -> Option<[u8; 8]> {
    bytes
        .windows(11)
        .find(|w| w[0] == 0x44 && w[1] == 0x61 && w[2] == 0x88)
        .map(|w| w[3..11].try_into().unwrap())
}

#[test]
fn demux_oracle_attachments() {
    let data = std::fs::read("tests/attachments/attachments.mkv").expect("fixture");
    let (mut demux, mut ctx, mut io) = open(&data);
    assert_eq!(ctx.streams.len(), 4);

    // Tracks first: rawvideo, pcm_s16le.
    assert_eq!(ctx.streams[0].codecpar.codec_id, AV_CODEC_ID_RAWVIDEO);
    assert_eq!(ctx.streams[1].codecpar.codec_id, AV_CODEC_ID_PCM_S16LE);

    // AttachedFile #1: a TrueType font attachment (mime table in
    // mkv_mime_tags, bytes in extradata) with filename/mimetype/title and the
    // attachment-targeted COMMENT tag.
    let font = &ctx.streams[2];
    assert_eq!(font.codecpar.codec_type, AVMEDIA_TYPE_ATTACHMENT);
    assert_eq!(font.codecpar.codec_id, AV_CODEC_ID_TTF);
    assert_eq!(font.codecpar.extradata, (0..=255u8).collect::<Vec<u8>>());
    assert_eq!(
        font.metadata,
        vec![
            ("filename".to_string(), "test.ttf".to_string()),
            (
                "mimetype".to_string(),
                "application/x-truetype-font".to_string()
            ),
            ("title".to_string(), "Test Font".to_string()),
            ("COMMENT".to_string(), "font tag".to_string()),
        ]
    );
    assert_eq!(font.disposition & disposition::ATTACHED_PIC, 0);

    // AttachedFile #2: image/png is an attached picture
    // (ff_add_attached_pic): video stream, ATTACHED_PIC disposition, picture
    // packet inline, no extradata.
    let pic = &ctx.streams[3];
    assert_eq!(pic.codecpar.codec_type, AVMEDIA_TYPE_VIDEO);
    assert_eq!(pic.codecpar.codec_id, AV_CODEC_ID_PNG);
    assert_ne!(pic.disposition & disposition::ATTACHED_PIC, 0);
    assert!(pic.codecpar.extradata.is_empty());
    let pic_pkt = pic.attached_pic.as_ref().expect("attached pic");
    assert!(pic_pkt.data().starts_with(&[0x89, b'P', b'N', b'G']));
    let pic_data = pic_pkt.data().to_vec();
    assert_eq!(
        pic.metadata,
        vec![
            ("filename".to_string(), "cover.png".to_string()),
            ("mimetype".to_string(), "image/png".to_string()),
            ("COMMENT".to_string(), "pic tag".to_string()),
        ]
    );

    // The raw MatroskaAttachment model: complete entries only, in file order.
    assert_eq!(demux.attachments.len(), 2);
    assert!(demux.attachments[0].uid != 0);
    assert_eq!(demux.attachments[0].filename.as_deref(), Some("test.ttf"));
    assert_eq!(
        demux.attachments[0].mime.as_deref(),
        Some("application/x-truetype-font")
    );
    assert_eq!(
        demux.attachments[0].description.as_deref(),
        Some("Test Font")
    );
    assert_eq!(demux.attachments[0].bin, (0..=255u8).collect::<Vec<u8>>());
    assert!(demux.attachments[1].uid != 0);
    assert_eq!(demux.attachments[1].filename.as_deref(), Some("cover.png"));
    assert_eq!(demux.attachments[1].mime.as_deref(), Some("image/png"));
    assert_eq!(demux.attachments[1].description, None);

    // Info: MuxingApp + DateUTC (ffprobe.json format.tags). The Tag element
    // ENCODER then overwrites the Info "encoder" entry through
    // av_dict_set()'s case-insensitive match, which moves it to the end
    // (dict.c pops the last entry into the matched slot and appends the new
    // one) and stores the tag's spelling.
    assert_eq!(
        format_pairs(&ctx),
        vec![
            (
                "creation_time".to_string(),
                "2024-01-02T03:04:05.000000Z".to_string()
            ),
            ("ENCODER".to_string(), "Lavf63.16.100".to_string()),
        ]
    );

    // avformat_queue_attached_pictures(): the picture packet is delivered
    // before the cluster packets, with the stream index and key flag set.
    let first = demux.read_packet(&mut ctx, &mut io).expect("first packet");
    assert_eq!(first.stream_index, 3);
    assert_eq!(
        first.flags & rustmpeg_util::pkt_flag::KEY,
        rustmpeg_util::pkt_flag::KEY
    );
    assert_eq!(first.data(), pic_data.as_slice());
    let rest = drain(&mut demux, &mut ctx, &mut io);
    assert!(rest >= 6, "cluster packets: {rest}");
}

fn stream_ctx() -> AVFormatContext {
    let mut ctx = AVFormatContext::new("out.mkv");
    {
        let st = ctx.new_stream();
        st.codecpar.codec_id = AV_CODEC_ID_RAWVIDEO;
        st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        st.codecpar.format = rustmpeg_util::AV_PIX_FMT_YUV420P;
        st.codecpar.width = 4;
        st.codecpar.height = 4;
        st.time_base = AVRational::new(1, 10);
    }
    ctx
}

fn attachment_stream(ctx: &mut AVFormatContext) {
    let st = ctx.new_stream();
    st.codecpar.codec_type = AVMEDIA_TYPE_ATTACHMENT;
    st.codecpar.codec_id = AV_CODEC_ID_TTF;
    st.codecpar.extradata = (0..=255u8).collect();
    st.metadata = vec![
        ("filename".to_string(), "font.ttf".to_string()),
        (
            "mimetype".to_string(),
            "application/x-truetype-font".to_string(),
        ),
        ("title".to_string(), "Font Title".to_string()),
        ("comment".to_string(), "font tag".to_string()),
    ];
}

fn mux(ctx: &mut AVFormatContext, packets: bool) -> Result<Vec<u8>, i32> {
    let mut io = MemoryIo::new_writable();
    let mut mux = MatroskaMuxer::new();
    mux.write_header(ctx, &mut io)?;
    if packets {
        let mut pkt = AVPacket::new(&vec![1u8; 24]);
        pkt.stream_index = 0;
        pkt.pts = 0;
        pkt.time_base = AVRational::new(1, 10);
        pkt.flags = rustmpeg_util::pkt_flag::KEY;
        mux.write_packet(ctx, &mut io, &pkt)?;
    }
    mux.write_trailer(ctx, &mut io)?;
    let mut bytes = io.into_bytes();
    finish_buffer(&mut bytes, &mux, 100.0);
    Ok(bytes)
}

#[test]
fn mux_attachment_and_dateutc_roundtrip() {
    let mut ctx = stream_ctx();
    attachment_stream(&mut ctx);
    ctx.metadata = dict(&[("creation_time", "2024-01-02T03:04:05Z")]);
    let bytes = mux(&mut ctx, true).expect("mux");

    // mkv_write_info(): DateUTC = (creation_time - 2001-01-01) * 1000.
    let payload = date_utc_payload(&bytes).expect("DateUTC");
    let oracle = std::fs::read("tests/attachments/attachments.mkv").expect("fixture");
    assert_eq!(payload, date_utc_payload(&oracle).expect("oracle DateUTC"));
    assert_eq!(
        payload,
        ((1_704_164_645_000_000i64 - 978_307_200_000_000) * 1000).to_be_bytes()
    );

    let (mut demux, mut back, mut io) = open(&bytes);
    assert_eq!(back.streams.len(), 2);
    assert_eq!(back.streams[0].codecpar.codec_id, AV_CODEC_ID_RAWVIDEO);
    let att = &back.streams[1];
    assert_eq!(att.codecpar.codec_type, AVMEDIA_TYPE_ATTACHMENT);
    assert_eq!(att.codecpar.codec_id, AV_CODEC_ID_TTF);
    assert_eq!(att.codecpar.extradata, (0..=255u8).collect::<Vec<u8>>());
    // AttachedFile tags followed by the attachment-targeted Tag.
    assert_eq!(
        att.metadata,
        vec![
            ("filename".to_string(), "font.ttf".to_string()),
            (
                "mimetype".to_string(),
                "application/x-truetype-font".to_string()
            ),
            ("title".to_string(), "Font Title".to_string()),
            ("COMMENT".to_string(), "font tag".to_string()),
        ]
    );
    let format = format_pairs(&back);
    assert!(format.contains(&("encoder".to_string(), "rustmpeg".to_string())));
    assert!(format.contains(&(
        "creation_time".to_string(),
        "2024-01-02T03:04:05.000000Z".to_string()
    )));
    // The video block still maps to track 1 even though the attachment
    // stream follows it (TrackNumber skips attachments).
    let mut video_packets = 0;
    loop {
        match demux.read_packet(&mut back, &mut io) {
            Ok(p) => {
                if p.stream_index == 0 {
                    video_packets += 1;
                } else {
                    panic!("packet on stream {}", p.stream_index);
                }
            }
            Err(e) => {
                assert_eq!(e, AVERROR_EOF);
                break;
            }
        }
    }
    assert_eq!(video_packets, 1);
}

#[test]
fn mux_attachment_only_has_no_tracks() {
    let mut ctx = AVFormatContext::new("out.mka");
    attachment_stream(&mut ctx);
    let bytes = mux(&mut ctx, false).expect("mux");
    // mkv_write_tracks(): nb_attachments == nb_streams -> no Tracks element
    // (and no SeekHead entry pointing at it).
    assert!(
        !bytes.windows(4).any(|w| w == 0x1654_AE6Bu32.to_be_bytes()),
        "Tracks element must be absent"
    );
    let (_demux, back, _io) = open(&bytes);
    assert_eq!(back.streams.len(), 1);
    assert_eq!(back.streams[0].codecpar.codec_type, AVMEDIA_TYPE_ATTACHMENT);
    assert_eq!(
        back.streams[0].codecpar.extradata,
        (0..=255u8).collect::<Vec<u8>>()
    );
}

#[test]
fn mux_attachment_without_filename_fails() {
    let mut ctx = stream_ctx();
    {
        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_ATTACHMENT;
        st.codecpar.codec_id = AV_CODEC_ID_TTF;
        st.metadata
            .push(("mimetype".to_string(), "application/x-font".to_string()));
    }
    let err = mux(&mut ctx, false).expect_err("missing filename");
    assert_eq!(err, rustmpeg_util::error::averror(22));
}

/// The first real FFmpeg `ffprobe` on PATH (see `oracle_mkv_tags.rs`).
fn system_ffprobe() -> Option<std::path::PathBuf> {
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        for name in ["ffprobe.exe", "ffprobe"] {
            let candidate = dir.join(name);
            if !candidate.is_file() {
                continue;
            }
            let Ok(out) = Command::new(&candidate).arg("-version").output() else {
                continue;
            };
            let text = String::from_utf8_lossy(&out.stdout);
            if out.status.success()
                && text.starts_with("ffprobe version")
                && !text.contains("rustmpeg")
            {
                return Some(candidate);
            }
        }
    }
    None
}

#[test]
fn mux_attachment_read_back_by_ffprobe() {
    let mut ctx = stream_ctx();
    attachment_stream(&mut ctx);
    ctx.metadata = dict(&[("creation_time", "2024-01-02T03:04:05Z")]);
    let bytes = mux(&mut ctx, true).expect("mux");
    let Some(ffprobe) = system_ffprobe() else {
        eprintln!("no system ffprobe on PATH: skipping the oracle read-back");
        return;
    };
    let path = std::env::temp_dir().join(format!(
        "rustmpeg_mkv_attachments_{}.mkv",
        std::process::id()
    ));
    std::fs::write(&path, &bytes).expect("write temp mux");
    let out = Command::new(&ffprobe)
        .args([
            "-v",
            "error",
            "-show_entries",
            "stream=codec_name,codec_type:stream_tags:format_tags",
            "-of",
            "default=noprint_wrappers=1",
        ])
        .arg(&path)
        .output()
        .expect("spawn ffprobe");
    let _ = std::fs::remove_file(&path);
    assert!(
        out.status.success(),
        "ffprobe failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let lines: Vec<String> = String::from_utf8_lossy(&out.stdout)
        .lines()
        .map(str::to_string)
        .collect();
    for expected in [
        "codec_type=attachment",
        "codec_name=ttf",
        "TAG:filename=font.ttf",
        "TAG:mimetype=application/x-truetype-font",
        "TAG:title=Font Title",
        "TAG:COMMENT=font tag",
        "TAG:creation_time=2024-01-02T03:04:05.000000Z",
    ] {
        assert!(
            lines.iter().any(|l| l == expected),
            "missing {expected:?} in {lines:?}"
        );
    }
}
