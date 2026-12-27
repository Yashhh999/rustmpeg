//! Differential oracle tests against FFmpeg 9.1 for the Audible AA demuxer
//! (`libavformat/aadec.c`, FFmpeg release/9.1).
//!
//! Fixtures are synthetic Audible `.aa` files (the format has no FFmpeg
//! muxer) embedded as hex in [`aadec/fixtures_inline.rs`], built by
//! `tests/aadec/gen_fixtures.py` from the `aadec.c` header logic including
//! the TEA key derivation and the per-packet payload encryption. The
//! embedded reference text is real ffprobe 9.1 (Gyan full build) output
//! curated to the deterministic fields, plus the `ffmpeg -c copy -f md5`
//! of the decrypted audio.
//!
//! The `aadec_live_ffprobe` test re-runs both commands on the embedded
//! bytes (walking `PATH` for a real ffprobe/ffmpeg 9.1 and skipping any
//! binary whose `-version` mentions "rustmpeg") and requires the curated
//! output to match the embedded reference byte-for-byte, so the references
//! can never silently rot.
//!
//! What the demuxer owns vs. what demux.c/find_stream_info adds:
//! * `pts`/`dts` are interpolated by demux.c from the stream time base; the
//!   port never sets them (AV_NOPTS_VALUE).
//! * `AV_PKT_FLAG_KEY` is added by demux.c for the audio stream; the port
//!   never sets any packet flag.
//! * For `mp332` the MP3 parser/decoder fills `channels`/`bit_rate` (the
//!   demuxer leaves them 0); only `sample_rate`, `time_base`, `duration_ts`
//!   and the codec id are demuxer-owned. For `acelp*` the demuxer sets
//!   `channels`/`bit_rate`/`block_align` and the decoder agrees.
//! * `channel_layout=mono` is ffprobe's inference from `nb_channels == 1`
//!   (the port leaves the layout order UNSPEC).
//! * `probe_score=0` in the references because the fixtures are forced
//!   with `-f aa`; the port's probe is asserted separately (50, or 0 for
//!   the wrong-magic fixture).
//!
//! The MP3/SIPR parsers re-split the demuxer's packets, so packet-level
//! comparison uses the concatenated decrypted payload md5 (parser
//! independent) rather than per-packet fields.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::too_many_lines,
    clippy::format_collect,
    clippy::unreadable_literal,
    clippy::doc_markdown,
    clippy::needless_range_loop
)]

use std::path::{Path, PathBuf};
use std::process::Command;

use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_MP3, AV_CODEC_ID_SIPR};
use rustmpeg_format_core::avio::{AVSEEK_FLAG_BACKWARD, MemoryIo};
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_formats_raw::aadec::{probe_bytes, AaDemuxer};
use rustmpeg_util::hashes::{av_md5_alloc, av_md5_final, av_md5_init, av_md5_update};
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AVRational};

/// `AVERROR(EINVAL)` (rustmpeg-util only re-exports the tag errors).
const AVERROR_EINVAL: i32 = -22;

include!("aadec/fixtures_inline.rs");

// ---------------------------------------------------------------------------
// Fixture / reference helpers
// ---------------------------------------------------------------------------

fn hex(s: &str) -> Vec<u8> {
    let mut out = Vec::new();
    for tok in s.split_whitespace() {
        out.push(u8::from_str_radix(tok, 16).unwrap_or_else(|e| panic!("{tok}: {e}")));
    }
    out
}

fn md5_hex(data: &[u8]) -> String {
    let mut ctx = av_md5_alloc();
    av_md5_init(&mut ctx);
    av_md5_update(&mut ctx, data);
    let mut digest = [0u8; 16];
    av_md5_final(&mut ctx, &mut digest);
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

#[derive(Debug, Default)]
struct Reference {
    streams: Vec<Vec<(String, String)>>,
    chapters: Vec<Vec<(String, String)>>,
    format: Vec<(String, String)>,
    md5: String,
    rc: i32,
}

fn parse_reference(text: &str) -> Reference {
    let mut r = Reference::default();
    let mut section = String::new();
    let mut cur: Vec<(String, String)> = Vec::new();
    for line in text.lines() {
        match line {
            "[STREAM]" | "[CHAPTER]" | "[FORMAT]" => {
                section = line[1..line.len() - 1].to_string();
                cur.clear();
            }
            "[/STREAM]" | "[/CHAPTER]" | "[/FORMAT]" => {
                match section.as_str() {
                    "STREAM" => r.streams.push(std::mem::take(&mut cur)),
                    "CHAPTER" => r.chapters.push(std::mem::take(&mut cur)),
                    "FORMAT" => r.format = std::mem::take(&mut cur),
                    _ => {}
                }
                section.clear();
            }
            _ if line.starts_with("[md5=") => {
                r.md5 = line[5..line.len() - 1].to_string();
            }
            _ if line.starts_with("[rc=") => {
                r.rc = line[4..line.len() - 1].parse().unwrap();
            }
            _ => {
                if let Some((k, v)) = line.split_once('=') {
                    if !section.is_empty() {
                        cur.push((k.to_string(), v.to_string()));
                    }
                }
            }
        }
    }
    r
}

fn field<'a>(pairs: &'a [(String, String)], key: &str) -> Option<&'a str> {
    pairs
        .iter()
        .find(|(k, _)| k == key)
        .map(|(_, v)| v.as_str())
}

fn parse_rational(s: &str) -> AVRational {
    let (n, d) = s.split_once('/').unwrap_or_else(|| panic!("{s}"));
    AVRational::new(n.parse().unwrap(), d.parse().unwrap())
}

fn fixture(name: &str) -> &'static Fixture {
    FIXTURES
        .iter()
        .find(|f| f.name == name)
        .unwrap_or_else(|| panic!("missing fixture {name}"))
}

/// The generator's `pattern(n, seed)` plaintext: `(seed + 7*i) & 0xFF`.
fn pattern(n: usize, seed: u8) -> Vec<u8> {
    (0..n).map(|i| seed.wrapping_add((7 * i) as u8)).collect()
}

/// The generator's `mp3_frames(n)` plaintext: MPEG2 Layer3 22050 Hz mono
/// 104-byte frames (`ff f3 40 c0` + `(i*37+11)&0xff`).
fn mp3_frames(n: usize) -> Vec<u8> {
    let mut out = Vec::new();
    while out.len() < n {
        let mut frame = [0u8; 104];
        frame[..4].copy_from_slice(&[0xFF, 0xF3, 0x40, 0xC0]);
        for (i, b) in frame.iter_mut().enumerate().skip(4) {
            *b = (i * 37 + 11) as u8;
        }
        out.extend_from_slice(&frame);
    }
    out.truncate(n);
    out
}

// ---------------------------------------------------------------------------
// Demuxer oracle
// ---------------------------------------------------------------------------

#[test]
fn oracle_aadec_demux() {
    for f in FIXTURES {
        let data = hex(f.hex);
        let r = parse_reference(f.reference);
        let mut demux = AaDemuxer::new();
        assert_eq!(probe_bytes(&data), f.probe, "{}: probe", f.name);

        let mut ctx = AVFormatContext::new(f.name);
        let mut io = MemoryIo::from_slice(&data);
        if let Err(e) = demux.read_header(&mut ctx, &mut io) {
            assert_eq!(Some(e), f.header_error, "{}: header error", f.name);
            assert_eq!(r.rc, 1, "{}: ffprobe rc", f.name);
            assert_eq!(r.md5, "NONE", "{}: no md5", f.name);
            assert!(r.streams.is_empty(), "{}: no streams", f.name);
            continue;
        }
        assert_eq!(
            f.header_error, None,
            "{}: unexpected header success",
            f.name
        );
        assert_eq!(r.rc, 0, "{}: ffprobe rc", f.name);

        // format
        assert_eq!(ctx.format_name, "aa", "{}: format name", f.name);
        assert_eq!(
            ctx.format_long_name, "Audible AA format files",
            "{}: long name", f.name
        );
        assert_eq!(
            field(&r.format, "format_name"),
            Some("aa"),
            "{}: ref format name",
            f.name
        );
        assert_eq!(
            field(&r.format, "format_long_name"),
            Some("Audible AA format files"),
            "{}: ref long name",
            f.name
        );

        // stream
        assert_eq!(ctx.streams.len(), 1, "{}: stream count", f.name);
        assert_eq!(r.streams.len(), 1, "{}: ref stream count", f.name);
        let st = &ctx.streams[0];
        assert_eq!(
            st.codecpar.codec_type,
            AVMEDIA_TYPE_AUDIO,
            "{}: codec type",
            f.name
        );
        let codec_name = field(&r.streams[0], "codec_name").unwrap_or_default();
        let expected_codec = match codec_name {
            "mp3" => AV_CODEC_ID_MP3,
            "sipr" => AV_CODEC_ID_SIPR,
            _ => panic!("{}: unexpected codec {codec_name}", f.name),
        };
        assert_eq!(
            st.codecpar.codec_id, expected_codec,
            "{}: codec id",
            f.name
        );
        assert_eq!(
            st.time_base,
            parse_rational(field(&r.streams[0], "time_base").unwrap()),
            "{}: time base",
            f.name
        );
        assert_eq!(st.start_time, 0, "{}: start_time", f.name);
        assert_eq!(
            st.duration,
            field(&r.streams[0], "duration_ts")
                .unwrap()
                .parse::<i64>()
                .unwrap(),
            "{}: duration",
            f.name
        );
        assert_eq!(
            st.codecpar.sample_rate,
            field(&r.streams[0], "sample_rate")
                .unwrap()
                .parse::<i32>()
                .unwrap(),
            "{}: sample rate",
            f.name
        );
        assert_eq!(st.pts_wrap_bits, 64, "{}: pts_wrap_bits", f.name);
        if expected_codec == AV_CODEC_ID_SIPR {
            // acelp*: the demuxer sets these and the decoder agrees.
            assert_eq!(
                st.codecpar.ch_layout.nb_channels,
                field(&r.streams[0], "channels")
                    .unwrap()
                    .parse::<i32>()
                    .unwrap(),
                "{}: channels",
                f.name
            );
            assert_eq!(
                st.codecpar.bit_rate,
                field(&r.streams[0], "bit_rate")
                    .unwrap()
                    .parse::<i64>()
                    .unwrap(),
                "{}: bit rate",
                f.name
            );
            assert_eq!(
                field(&r.streams[0], "channel_layout"),
                Some("mono"),
                "{}: ref channel layout",
                f.name
            );
        } else {
            // mp332: the demuxer leaves channels/bit_rate 0; the decoder
            // fills them from the frame headers.
            assert_eq!(st.codecpar.ch_layout.nb_channels, 0, "{}: channels", f.name);
            assert_eq!(st.codecpar.bit_rate, 0, "{}: bit rate", f.name);
        }

        // chapters
        assert_eq!(
            ctx.chapters.len(),
            r.chapters.len(),
            "{}: chapter count",
            f.name
        );
        for (i, (ch, rch)) in ctx.chapters.iter().zip(&r.chapters).enumerate() {
            assert_eq!(
                ch.id,
                field(rch, "id").unwrap().parse::<i64>().unwrap(),
                "{}: ch {i} id",
                f.name
            );
            assert_eq!(
                ch.time_base,
                parse_rational(field(rch, "time_base").unwrap()),
                "{}: ch {i} time base",
                f.name
            );
            assert_eq!(
                ch.start,
                field(rch, "start").unwrap().parse::<i64>().unwrap(),
                "{}: ch {i} start",
                f.name
            );
            assert_eq!(
                ch.end,
                field(rch, "end").unwrap().parse::<i64>().unwrap(),
                "{}: ch {i} end",
                f.name
            );
        }

        // packets: concatenate the decrypted payload and compare the md5
        // (the MP3/SIPR parsers re-split packets, so per-packet fields are
        // not comparable; the concatenation is parser independent).
        let mut all = Vec::new();
        let mut count = 0usize;
        let end = loop {
            match demux.read_packet(&mut ctx, &mut io) {
                Ok(p) => {
                    assert_eq!(p.stream_index, 0, "{}: pkt stream", f.name);
                    all.extend_from_slice(p.data());
                    count += 1;
                }
                Err(e) => break e,
            }
        };
        assert_eq!(end, f.end, "{}: end of stream ({})", f.name, f.note);
        assert_eq!(
            md5_hex(&all),
            r.md5.strip_prefix("MD5=").unwrap_or_default(),
            "{}: payload md5",
            f.name
        );
        let empty = r.md5 == "MD5=d41d8cd98f00b204e9800998ecf8427e";
        assert!(
            count > 0 || empty,
            "{}: no packets but non-empty reference",
            f.name
        );
    }
}

// ---------------------------------------------------------------------------
// Seek
// ---------------------------------------------------------------------------

#[test]
fn oracle_aadec_seek() {
    let f = fixture("aa_acelp16_seek");
    let data = hex(f.hex);
    let mut demux = AaDemuxer::new();
    let mut ctx = AVFormatContext::new(f.name);
    let mut io = MemoryIo::from_slice(&data);
    demux
        .read_header(&mut ctx, &mut io)
        .unwrap_or_else(|e| panic!("read_header: {e}"));
    assert_eq!(ctx.chapters.len(), 1);
    let plain = pattern(5 * 2000, 0x66);

    // Exact packet boundaries (UP rounding is exact here).
    for k in 0..5 {
        let ts = k as i64 * 2000 * 1000;
        assert_eq!(
            demux.read_seek_flags(&mut ctx, &mut io, 0, ts, 0),
            1,
            "seek {k}"
        );
        let pkt = demux
            .read_packet(&mut ctx, &mut io)
            .unwrap_or_else(|e| panic!("seek {k}: {e}"));
        assert_eq!(pkt.data(), &plain[k * 2000..(k + 1) * 2000], "seek {k}");
    }
    assert!(matches!(
        demux.read_packet(&mut ctx, &mut io),
        Err(AVERROR_EOF)
    ));

    // Mid-packet: UP rounds to the next packet, BACKWARD (DOWN) to the
    // current one.
    let mid = 2 * 2000 * 1000 + 1000;
    assert_eq!(demux.read_seek_flags(&mut ctx, &mut io, 0, mid, 0), 1);
    let pkt = demux.read_packet(&mut ctx, &mut io).unwrap();
    assert_eq!(pkt.data(), &plain[3 * 2000..4 * 2000], "up");
    assert_eq!(
        demux.read_seek_flags(&mut ctx, &mut io, 0, mid, AVSEEK_FLAG_BACKWARD),
        1
    );
    let pkt = demux.read_packet(&mut ctx, &mut io).unwrap();
    assert_eq!(pkt.data(), &plain[2 * 2000..3 * 2000], "down");

    // Past the end clamps to the last chapter end -> EOF.
    assert_eq!(
        demux.read_seek_flags(&mut ctx, &mut io, 0, 99_000_000, 0),
        1
    );
    assert!(matches!(
        demux.read_packet(&mut ctx, &mut io),
        Err(AVERROR_EOF)
    ));

    // Negative timestamp clamps to 0.
    assert_eq!(demux.read_seek_flags(&mut ctx, &mut io, 0, -5, 0), 1);
    let pkt = demux.read_packet(&mut ctx, &mut io).unwrap();
    assert_eq!(pkt.data(), &plain[..2000], "neg");

    // Trait read_seek maps the C return 1 -> Ok(()) (both flag paths).
    assert_eq!(demux.read_seek(&mut ctx, &mut io, 0, false), Ok(()));
    assert_eq!(demux.read_seek(&mut ctx, &mut io, 0, true), Ok(()));
}

#[test]
fn oracle_aadec_mp3_seek_offset() {
    // aa_read_seek estimates the first MP3 frame offset inside the block:
    // seek_offset = (104 - chapter_pos % 104) % 104. For chapter_pos 3982
    // (3982 % 104 = 30) that is 74, so the first packet after the seek is
    // shortened by 74 bytes.
    let f = fixture("aa_mp332_basic");
    let data = hex(f.hex);
    let mut demux = AaDemuxer::new();
    let mut ctx = AVFormatContext::new(f.name);
    let mut io = MemoryIo::from_slice(&data);
    demux
        .read_header(&mut ctx, &mut io)
        .unwrap_or_else(|e| panic!("read_header: {e}"));
    let plain = mp3_frames(2 * 3982);

    // chapter_pos 0 -> seek_offset 0.
    assert_eq!(demux.read_seek_flags(&mut ctx, &mut io, 0, 0, 0), 1);
    let pkt = demux.read_packet(&mut ctx, &mut io).unwrap();
    assert_eq!(pkt.size(), 3982);
    assert_eq!(pkt.data(), &plain[..3982]);

    // chapter_pos 3982 -> seek_offset 74.
    assert_eq!(demux.read_seek_flags(&mut ctx, &mut io, 0, 3982 * 1000, 0), 1);
    let pkt = demux.read_packet(&mut ctx, &mut io).unwrap();
    assert_eq!(pkt.size(), 3982 - 74);
    assert_eq!(pkt.data(), &plain[3982 + 74..]);
    assert!(matches!(
        demux.read_packet(&mut ctx, &mut io),
        Err(AVERROR_EOF)
    ));
}

#[test]
fn oracle_aadec_seek_no_chapters() {
    let f = fixture("aa_empty_chapter");
    let data = hex(f.hex);
    let mut demux = AaDemuxer::new();
    let mut ctx = AVFormatContext::new(f.name);
    let mut io = MemoryIo::from_slice(&data);
    demux
        .read_header(&mut ctx, &mut io)
        .unwrap_or_else(|e| panic!("read_header: {e}"));
    assert!(ctx.chapters.is_empty());
    // aa_read_seek returns -1 when there is no chapter.
    assert_eq!(demux.read_seek_flags(&mut ctx, &mut io, 0, 0, 0), -1);
    assert_eq!(demux.read_seek(&mut ctx, &mut io, 0, false), Err(-1));
}

// ---------------------------------------------------------------------------
// Public API / probe
// ---------------------------------------------------------------------------

#[test]
fn aadec_public_api() {
    let data = hex(FIXTURES[0].hex);
    let demux = AaDemuxer::new();
    assert_eq!(demux.name(), "aa");
    assert_eq!(demux.long_name(), "Audible AA format files");
    assert_eq!(demux.probe(&data), 50);
    assert_eq!(probe_bytes(&data), 50);
    assert_eq!(demux.aa_fixed_key.len(), 16);
    assert_eq!(
        demux.aa_fixed_key,
        vec![
            0x77, 0x21, 0x4d, 0x4b, 0x19, 0x6a, 0x87, 0xcd, 0x52, 0x00, 0x45,
            0xfd, 0x2a, 0x51, 0xd6, 0x73
        ]
    );

    // Probe edges (the C probe buffer is zero-padded).
    let mut ok = vec![0u8; 64];
    ok[4..8].copy_from_slice(&1_469_084_982u32.to_be_bytes());
    assert_eq!(probe_bytes(&ok), 50);
    assert_eq!(probe_bytes(&[]), 0);
    assert_eq!(probe_bytes(&ok[..4]), 0);
    assert_eq!(probe_bytes(&ok[..7]), 0);
    assert_eq!(probe_bytes(&ok[..8]), 50);
    let mut bad = ok.clone();
    bad[4] ^= 0xff;
    assert_eq!(probe_bytes(&bad), 0);
}

// ---------------------------------------------------------------------------
// Live FFmpeg 9.1 oracle (walk PATH, skip the Rust CLI)
// ---------------------------------------------------------------------------

/// Walk PATH for `ffprobe`/`ffmpeg` 9.1, skipping any binary whose
/// `-version` output mentions "rustmpeg".
fn find_tool(name: &str) -> Option<PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let cand = dir.join(format!("{name}.exe"));
        let cand = if cand.exists() { cand } else { dir.join(name) };
        if !cand.exists() {
            continue;
        }
        let out = Command::new(&cand).arg("-version").output().ok();
        let Some(out) = out else { continue };
        let mut txt = String::new();
        txt.push_str(&String::from_utf8_lossy(&out.stdout));
        txt.push_str(&String::from_utf8_lossy(&out.stderr));
        let lower = txt.to_ascii_lowercase();
        if lower.contains("rustmpeg") {
            continue;
        }
        if lower.contains(&format!("{name} version")) && lower.contains("9.1") {
            return Some(cand);
        }
    }
    None
}

fn run_ffprobe(ffprobe: &Path, path: &Path) -> Option<(i32, String)> {
    let out = Command::new(ffprobe)
        .args([
            "-v",
            "error",
            "-show_format",
            "-show_streams",
            "-show_chapters",
            "-f",
            "aa",
        ])
        .arg(path)
        .output()
        .ok()?;
    Some((
        out.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&out.stdout).into_owned(),
    ))
}

fn run_ffmpeg_md5(ffmpeg: &Path, path: &Path) -> String {
    let out = Command::new(ffmpeg)
        .args(["-v", "error", "-f", "aa", "-i"])
        .arg(path)
        .args(["-map", "0:a", "-c", "copy", "-f", "md5", "-"])
        .output();
    match out {
        Ok(o) => {
            let s = String::from_utf8_lossy(&o.stdout).trim().to_string();
            if s.starts_with("MD5=") {
                s
            } else {
                "NONE".to_string()
            }
        }
        Err(_) => "NONE".to_string(),
    }
}

fn keep(section: &str, key: &str) -> bool {
    match section {
        "STREAM" => matches!(
            key,
            "codec_name"
                | "codec_type"
                | "sample_rate"
                | "channels"
                | "channel_layout"
                | "time_base"
                | "start_pts"
                | "start_time"
                | "duration_ts"
                | "bit_rate"
                | "nb_read_packets"
        ),
        "CHAPTER" => matches!(key, "id" | "time_base" | "start" | "end"),
        "FORMAT" => matches!(
            key,
            "format_name"
                | "format_long_name"
                | "start_time"
                | "duration"
                | "size"
                | "probe_score"
        ),
        _ => false,
    }
}

/// Reproduce the generator's curation: section headers + kept keys, then
/// `[md5=...]` and `[rc=...]`.
fn curate_ffprobe(stdout: &str, rc: i32, md5: &str) -> String {
    let mut out: Vec<String> = Vec::new();
    let mut section = String::new();
    for line in stdout.lines() {
        let line = line.trim_end_matches('\r');
        if matches!(
            line,
            "[STREAM]" | "[/STREAM]" | "[CHAPTER]" | "[/CHAPTER]" | "[FORMAT]"
                | "[/FORMAT]"
        ) {
            out.push(line.to_string());
            section = if line.starts_with("[/") {
                String::new()
            } else {
                line[1..line.len() - 1].to_string()
            };
            continue;
        }
        if line.starts_with('[') || line.is_empty() {
            continue;
        }
        if let Some((k, _)) = line.split_once('=') {
            if keep(&section, k) {
                out.push(line.to_string());
            }
        }
    }
    let mut text = out.join("\n");
    if !text.is_empty() {
        text.push('\n');
    }
    let tail = format!("[md5={md5}]\n[rc={rc}]\n");
    text.push_str(&tail);
    text
}

#[test]
fn aadec_live_ffprobe() {
    let Some(ffprobe) = find_tool("ffprobe") else {
        eprintln!("aadec_live_ffprobe: no ffprobe 9.1 on PATH, skipping");
        return;
    };
    let Some(ffmpeg) = find_tool("ffmpeg") else {
        eprintln!("aadec_live_ffprobe: no ffmpeg 9.1 on PATH, skipping");
        return;
    };
    let dir = std::env::temp_dir();
    for f in FIXTURES {
        let data = hex(f.hex);
        let path = dir.join(format!("rustmpeg_aadec_{}.aa", f.name));
        std::fs::write(&path, &data)
            .unwrap_or_else(|e| panic!("{}: write {path:?}: {e}", f.name));
        let (rc, stdout) = run_ffprobe(&ffprobe, &path)
            .unwrap_or_else(|| panic!("{}: ffprobe failed", f.name));
        let md5 = run_ffmpeg_md5(&ffmpeg, &path);
        let _ = std::fs::remove_file(&path);
        let curated = curate_ffprobe(&stdout, rc, &md5);
        assert_eq!(
            curated, f.reference,
            "{}: live ffprobe vs embedded reference",
            f.name
        );
    }
}
