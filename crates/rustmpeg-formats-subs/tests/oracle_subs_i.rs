//! Differential oracle tests against system `FFmpeg` 9.1 (Gyan full build)
//! for the `subfile` protocol (`libavformat/subfile.c`, PENDING in
//! PROGRESS.json): option-string parsing, the `[start, end)` read window,
//! seek/size behaviour and integration with the subtitle demuxers/muxers.
//!
//! Fixture bytes were produced by system ffmpeg 9.1 from a small ASS file:
//!
//! ```text
//! ffmpeg -i src.ass -f srt    base.srt     # 203 bytes
//! ffmpeg -i src.ass -f webvtt base.vtt     # 117 bytes
//! ffprobe -show_entries packet=pts,dts,duration,size,pos,flags,data -show_data \
//!         -show_packets "subfile,,start,70,end,137,,:base.srt"
//! ffprobe -show_entries packet=pts,dts,duration,size,pos,flags,data -show_data \
//!         -show_packets "subfile,,start,70,,:base.srt"
//! ffprobe -show_entries packet=pts,dts,duration,size,pos,flags,data -show_data \
//!         -show_packets "subfile,,end,70,,:base.srt"
//! ffprobe -show_entries packet=pts,dts,duration,size,pos,flags,data -show_data \
//!         -show_packets "subfile,,start,0,end,47,,:base.vtt"
//! ffmpeg -i "subfile,,start,70,end,137,,:base.srt" -f srt    sub_srt_mux.srt
//! ffmpeg -i "subfile,,start,70,,:base.srt"       -f srt    sub_srt_openend_mux.srt
//! ffmpeg -i "subfile,,end,70,,:base.srt"         -f srt    sub_srt_endonly_mux.srt
//! ffmpeg -i "subfile,,start,0,end,47,,:base.vtt" -f webvtt sub_vtt_mux.vtt
//! ```
//!
//! `base.srt` offsets: cue 1 = [0, 70), cue 2 = [70, 137), cue 3 =
//! [137, 203). `base.vtt`: header + cue 1 = [0, 47), cue 2 starts at 47.
//! The expected mux outputs are the byte-exact ffmpeg 9.1 results.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_SUBRIP, AV_CODEC_ID_WEBVTT, AVMEDIA_TYPE_SUBTITLE,
};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_format_core::avio::{AVIO_FLAG_READ, AvioRead, MemoryIo};
use rustmpeg_format_core::aviobuf::SEEK_SET;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_format_core::url::{FILE_PROTOCOL, UrlProtocolRegistry};
use rustmpeg_formats_subs::srt::{SrtDemuxer, SrtMuxer};
use rustmpeg_formats_subs::subfile::{
    SubfileContext, SubfileOptions, parse_subfile_url, subfile_open,
};
use rustmpeg_formats_subs::webvtt::{WebVttDemuxer, WebVttMuxer};
use rustmpeg_util::{AVERROR_EOF, AVPacket, AVRational, pkt_flag};

const BASE_SRT: &str = "tests/subfile/base.srt.hex";
const BASE_VTT: &str = "tests/subfile/base.vtt.hex";
const MUX_SRT: &str = "tests/subfile/sub_srt_mux.srt.hex";
const MUX_SRT_OPENEND: &str = "tests/subfile/sub_srt_openend_mux.srt.hex";
const MUX_SRT_ENDONLY: &str = "tests/subfile/sub_srt_endonly_mux.srt.hex";
const MUX_VTT: &str = "tests/subfile/sub_vtt_mux.vtt.hex";

fn load_hex(path: &str) -> Vec<u8> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    text.split_whitespace()
        .map(|tok| u8::from_str_radix(tok, 16).unwrap_or_else(|e| panic!("{path}: {tok:?}: {e}")))
        .collect()
}

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Write `data` to a unique temporary file; the caller removes it after
/// dropping every `SubfileContext` that opened it.
fn temp_file(tag: &str, data: &[u8]) -> PathBuf {
    let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!(
        "rustmpeg_subs_subfile_{}_{}_{tag}",
        std::process::id(),
        seq
    ));
    std::fs::write(&path, data).unwrap_or_else(|e| panic!("write {}: {e}", path.display()));
    path
}

fn file_registry() -> UrlProtocolRegistry {
    let mut r = UrlProtocolRegistry::new();
    r.register(&FILE_PROTOCOL);
    r
}

fn diff_report(name: &str, ours: &[u8], oracle: &[u8]) -> String {
    let at = ours
        .iter()
        .zip(oracle)
        .position(|(a, b)| a != b)
        .unwrap_or(ours.len().min(oracle.len()));
    format!(
        "{name} mux mismatch: len {} vs {}, first diff at {}: ours {:02x?} oracle {:02x?}",
        ours.len(),
        oracle.len(),
        at,
        &ours[at.saturating_sub(8)..(at + 8).min(ours.len())],
        &oracle[at.saturating_sub(8)..(at + 8).min(oracle.len())]
    )
}

#[derive(Debug)]
struct ExpPkt {
    pts: i64,
    duration: i64,
    pos: i64,
    data: &'static [u8],
}

fn read_all(io: &mut dyn AvioRead) -> Vec<u8> {
    let mut out = Vec::new();
    let mut buf = [0u8; 64];
    loop {
        let n = io.avio_read(&mut buf).unwrap();
        if n == 0 {
            break;
        }
        out.extend_from_slice(&buf[..n]);
    }
    out
}

fn check_packet(name: &str, p: &AVPacket, exp: &ExpPkt) {
    assert_eq!(p.data(), exp.data, "{name} data");
    assert_eq!(p.size(), exp.data.len(), "{name} size");
    assert_eq!(p.pts, exp.pts, "{name} pts");
    assert_eq!(p.dts, exp.pts, "{name} dts");
    assert_eq!(p.duration, exp.duration, "{name} duration");
    assert_eq!(p.pos, exp.pos, "{name} pos");
    assert_eq!(p.flags, pkt_flag::KEY, "{name} flags");
    assert_eq!(p.stream_index, 0, "{name} stream_index");
    assert_eq!(p.time_base, AVRational::new(0, 1), "{name} time_base");
}

fn mux_srt(packets: &[AVPacket]) -> Vec<u8> {
    let mut out = MemoryIo::new_writable();
    let mut mux = SrtMuxer::new();
    let mut mctx = AVFormatContext::new("out.srt");
    {
        let st = mctx.new_stream();
        st.codecpar = AVCodecParameters::new(AVMEDIA_TYPE_SUBTITLE, AV_CODEC_ID_SUBRIP);
    }
    mux.write_header(&mut mctx, &mut out).unwrap();
    for p in packets {
        mux.write_packet(&mut mctx, &mut out, p).unwrap();
    }
    mux.write_trailer(&mut mctx, &mut out).unwrap();
    out.into_bytes()
}

fn mux_webvtt(packets: &[AVPacket]) -> Vec<u8> {
    let mut out = MemoryIo::new_writable();
    let mut mux = WebVttMuxer::new();
    let mut mctx = AVFormatContext::new("out.vtt");
    {
        let st = mctx.new_stream();
        st.codecpar = AVCodecParameters::new(AVMEDIA_TYPE_SUBTITLE, AV_CODEC_ID_WEBVTT);
    }
    mux.write_header(&mut mctx, &mut out).unwrap();
    for p in packets {
        mux.write_packet(&mut mctx, &mut out, p).unwrap();
    }
    mux.write_trailer(&mut mctx, &mut out).unwrap();
    out.into_bytes()
}

/// Demux an SRT stream from `url`, compare every ffprobe packet field and
/// the remuxed bytes against the embedded oracle.
fn check_srt_subfile(
    tag: &str,
    url: &str,
    base: &[u8],
    window: &[u8],
    expected: &[ExpPkt],
    mux_hex: &str,
) {
    let path = temp_file(tag, base);
    let full_url = url.replace("FILE", &path.to_string_lossy());
    let registry = file_registry();

    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut io = subfile_open(&full_url, AVIO_FLAG_READ, &registry)
            .unwrap_or_else(|e| panic!("{tag} open: {e}"));
        let all = read_all(&mut io);
        assert_eq!(all, window, "{tag} subfile bytes");
        assert_eq!(
            AvioRead::avio_size(&io),
            i64::try_from(window.len()).unwrap(),
            "{tag} size"
        );

        io.avio_seek(0, SEEK_SET).unwrap();
        let mut ctx = AVFormatContext::new("subfile");
        let mut demux = SrtDemuxer::new();
        demux
            .read_header(&mut ctx, &mut io)
            .unwrap_or_else(|e| panic!("{tag} header: {e}"));
        assert_eq!(ctx.streams[0].codecpar.codec_id, AV_CODEC_ID_SUBRIP);
        assert_eq!(ctx.streams[0].time_base, AVRational::new(1, 1000));

        let mut packets = Vec::new();
        for (i, exp) in expected.iter().enumerate() {
            let p = demux
                .read_packet(&mut ctx, &mut io)
                .unwrap_or_else(|e| panic!("{tag} pkt {i}: {e}"));
            check_packet(&format!("{tag} pkt {i}"), &p, exp);
            packets.push(p);
        }
        assert_eq!(
            demux.read_packet(&mut ctx, &mut io).unwrap_err(),
            AVERROR_EOF,
            "{tag} eof"
        );

        assert_eq!(io.close(), 0, "{tag} close");
        assert!(!io.is_open(), "{tag} closed");

        let bytes = mux_srt(&packets);
        let expected_mux = load_hex(mux_hex);
        assert_eq!(
            bytes,
            expected_mux,
            "{}",
            diff_report(tag, &bytes, &expected_mux)
        );
    }));
    let _ = std::fs::remove_file(&path);
    if let Err(e) = result {
        std::panic::resume_unwind(e);
    }
}

#[test]
fn oracle_subfile_srt_window_start_end() {
    let base = load_hex(BASE_SRT);
    assert_eq!(base.len(), 203);
    check_srt_subfile(
        "srt_window",
        "subfile,,start,70,end,137,,:FILE",
        &base,
        &base[70..137],
        &[ExpPkt {
            pts: 3000,
            duration: 1000,
            pos: 2,
            data: b"<font size=\"20\">Second cue</font>",
        }],
        MUX_SRT,
    );
}

#[test]
fn oracle_subfile_srt_open_end() {
    let base = load_hex(BASE_SRT);
    check_srt_subfile(
        "srt_openend",
        "subfile,,start,70,,:FILE",
        &base,
        &base[70..],
        &[
            ExpPkt {
                pts: 3000,
                duration: 1000,
                pos: 2,
                data: b"<font size=\"20\">Second cue</font>",
            },
            ExpPkt {
                pts: 5000,
                duration: 1500,
                pos: 69,
                data: b"<font size=\"20\">Third cue</font>",
            },
        ],
        MUX_SRT_OPENEND,
    );
}

#[test]
fn oracle_subfile_srt_end_only() {
    let base = load_hex(BASE_SRT);
    check_srt_subfile(
        "srt_endonly",
        "subfile,,end,70,,:FILE",
        &base,
        &base[..70],
        &[ExpPkt {
            pts: 1000,
            duration: 1500,
            pos: 2,
            data: b"<font size=\"20\">Hello subfile</font>",
        }],
        MUX_SRT_ENDONLY,
    );
}

#[test]
fn oracle_subfile_srt_reversed_options_and_seek() {
    let base = load_hex(BASE_SRT);
    let path = temp_file("srt_reversed", &base);
    let url = format!("subfile,,end,137,start,70,,:{}", path.display());
    let registry = file_registry();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut io = subfile_open(&url, AVIO_FLAG_READ, &registry).unwrap();
        assert_eq!(io.start(), 70);
        assert_eq!(io.end(), 137);
        assert_eq!(io.pos(), 70);
        assert_eq!(AvioRead::avio_size(&io), 67);

        // Seek inside the window and read across the boundary.
        let mut buf = [0u8; 5];
        assert_eq!(io.avio_seek(10, SEEK_SET).unwrap(), 10);
        assert_eq!(io.avio_read(&mut buf).unwrap(), 5);
        assert_eq!(&buf, &base[80..85]);
        assert_eq!(AvioRead::avio_tell(&mut io), 15);

        // SEEK_END with -1 lands on the last byte of the window.
        assert_eq!(io.avio_seek(-1, 2).unwrap(), 66);
        let mut one = [0u8; 1];
        assert_eq!(io.avio_read(&mut one).unwrap(), 1);
        assert_eq!(one[0], base[136]);
        assert_eq!(io.avio_read(&mut one).unwrap(), 0);
        assert_eq!(io.close(), 0);
    }));
    let _ = std::fs::remove_file(&path);
    if let Err(e) = result {
        std::panic::resume_unwind(e);
    }
}

#[test]
fn oracle_subfile_webvtt_window() {
    let base = load_hex(BASE_VTT);
    assert_eq!(base.len(), 117);
    let path = temp_file("vtt_window", &base);
    let url = format!("subfile,,start,0,end,47,,:{}", path.display());
    let registry = file_registry();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut io = subfile_open(&url, AVIO_FLAG_READ, &registry).unwrap();
        let all = read_all(&mut io);
        assert_eq!(all, &base[..47]);
        assert_eq!(AvioRead::avio_size(&io), 47);

        io.avio_seek(0, SEEK_SET).unwrap();
        let mut ctx = AVFormatContext::new("subfile");
        let mut demux = WebVttDemuxer::new();
        demux.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(ctx.streams[0].codecpar.codec_id, AV_CODEC_ID_WEBVTT);

        let p = demux.read_packet(&mut ctx, &mut io).unwrap();
        check_packet(
            "vtt pkt 0",
            &p,
            &ExpPkt {
                pts: 1000,
                duration: 1500,
                pos: 47,
                data: b"Hello subfile",
            },
        );
        assert_eq!(demux.read_packet(&mut ctx, &mut io).unwrap_err(), AVERROR_EOF);

        let bytes = mux_webvtt(&[p]);
        let expected_mux = load_hex(MUX_VTT);
        assert_eq!(
            bytes,
            expected_mux,
            "{}",
            diff_report("vtt_window", &bytes, &expected_mux)
        );
        assert_eq!(io.close(), 0);
    }));
    let _ = std::fs::remove_file(&path);
    if let Err(e) = result {
        std::panic::resume_unwind(e);
    }
}

#[test]
fn oracle_subfile_url_parsing_and_errors() {
    let (o, f) = parse_subfile_url("subfile,,start,70,end,137,,:base.srt").unwrap();
    assert_eq!(o, SubfileOptions { start: 70, end: 137 });
    assert_eq!(f, "subfile:base.srt");

    // Same syntax errors system ffmpeg 9.1 reports as EINVAL ("Invalid
    // argument"): unknown key, negative value, malformed pair and end <=
    // start.
    let registry = file_registry();
    let base = load_hex(BASE_SRT);
    let path = temp_file("srt_errors", &base);
    let p = path.to_string_lossy();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        assert_eq!(
            parse_subfile_url("subfile,,bogus,1,,:base.srt").unwrap_err(),
            -22
        );
        assert_eq!(
            parse_subfile_url("subfile,,start,-1,,:base.srt").unwrap_err(),
            -22
        );
        assert_eq!(
            subfile_open(
                &format!("subfile,,bogus,1,,:{p}"),
                AVIO_FLAG_READ,
                &registry
            )
            .unwrap_err(),
            -22
        );
        assert_eq!(
            subfile_open(
                &format!("subfile,,start,100,end,50,,:{p}"),
                AVIO_FLAG_READ,
                &registry
            )
            .unwrap_err(),
            -22
        );
        // Missing slave file surfaces the file protocol's ENOENT.
        assert_eq!(
            subfile_open(
                "subfile,,start,0,end,10,,:definitely_missing_rustmpeg_subfile_fixture.srt",
                AVIO_FLAG_READ,
                &registry
            )
            .unwrap_err(),
            -2
        );
        // A plain subfile: URL (no option string) uses defaults 0/0 (end ->
        // EOF) and still strips the prefix before opening the slave.
        let mut ctx =
            SubfileContext::open(&format!("subfile:{p}"), AVIO_FLAG_READ, &registry).unwrap();
        assert_eq!(ctx.start(), 0);
        assert_eq!(ctx.end(), i64::MAX);
        assert_eq!(ctx.seek(0, 0x10000), 203);
        assert_eq!(ctx.close(), 0);
    }));
    let _ = std::fs::remove_file(&path);
    if let Err(e) = result {
        std::panic::resume_unwind(e);
    }
}
