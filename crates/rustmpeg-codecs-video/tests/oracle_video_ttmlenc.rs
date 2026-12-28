//! Oracle tests for the TTML subtitle encoder (`rustmpeg_codecs_video::ttmlenc`),
//! a literal port of `libavcodec/ttmlenc.c` (FFmpeg release/9.1).
//!
//! # Fixture provenance
//!
//! The fixtures were produced by a gcc-compiled C harness that compiles the
//! **verbatim** FFmpeg release/9.1 `libavcodec/ttmlenc.c` (sha256
//! `41db84aa6d6810f912afe12a463a5da6a592abb1c2361c63de1a438747716b53`,
//! 392 lines) with `gcc -O2 -fwrapv` and links it against the real
//! `libavcodec.a` / `libswresample.a` / `libavutil.a` static libraries of an
//! in-tree FFmpeg 9.1 build (`--disable-asm --enable-static`). The harness,
//! the verbatim C source and the raw transcript are committed at
//! `tests/oracle_video_ttmlenc/` (see its `README.md`). The harness drives the
//! public `avcodec_open2()` / `avcodec_encode_subtitle()` API, i.e. exactly
//! the code path the ffmpeg CLI uses, over 33 deterministic cases:
//!
//! * plain / override-code / newline / XML / Unicode / empty dialogue,
//! * every ASS override code (`\b \i \u \c \1c \alpha \fn \fs \pos \move
//!   \org \kf \r`), unknown and unterminated override blocks,
//! * all nine ASS alignments plus SSA (V4) alignment conversion,
//! * a custom `Format:` without `Fontname` (style.font_name == NULL),
//! * XML-special characters in style names / font names / dialogue,
//! * multi-rect and multi-subtitle state persistence,
//! * a ~5 KB dialogue (AVBPrint growth),
//! * buffer-too-small / zero-size / no-rect / non-ASS error paths,
//! * `err_recognition = AV_EF_EXPLODE` on an unterminated override block,
//! * six invalid headers that must fail `ttml_encode_init`.
//!
//! Every `CASE` record embeds the deterministic inputs (header, dialogue,
//! buffer size) and the expected outputs (open code, extradata, per-subtitle
//! encode code + bytes) as hex. `gcc_oracle_live_replay` recompiles the
//! committed harness (when `gcc` and an FFmpeg 9.1 tree are available) and
//! compares the fresh transcript against the committed fixture.
//!
//! No ffmpeg binary is needed at test time.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::unnecessary_wraps
)]

use std::path::{Path, PathBuf};
use std::process::Command;

use rustmpeg_codecs_video::subtitle_enc::{Subtitle, SubtitleRect, SUBTITLE_ASS};
use rustmpeg_codecs_video::ttmlenc::{
    TtmlEncoder, AV_EF_EXPLODE, TTMLENC_EXTRADATA_SIGNATURE,
    TTMLENC_EXTRADATA_SIGNATURE_SIZE,
};
use rustmpeg_util::AVERROR_INVALIDDATA;

/// `AVERROR(EINVAL)`.
const AVERROR_EINVAL: i32 = -22;
/// `AVERROR_BUFFER_TOO_SMALL` = -FFERRTAG('B','U','F','S').
const AVERROR_BUFFER_TOO_SMALL: i32 = -1_397_118_274;

/// Decode a lowercase hex string (ignores any non-hex characters).
fn unhex(s: &str) -> Vec<u8> {
    let mut out = Vec::new();
    let mut hi: Option<u8> = None;
    for c in s.bytes() {
        let Some(v) = (c as char).to_digit(16) else {
            continue;
        };
        match hi {
            None => hi = Some(v as u8),
            Some(h) => {
                out.push((h << 4) | v as u8);
                hi = None;
            }
        }
    }
    out
}

/// One parsed `CASE` record from `dump.txt`.
#[derive(Debug, Default)]
struct Case {
    name: String,
    header: Vec<u8>,
    err: i32,
    subs: Vec<Vec<(i32, Vec<u8>)>>,
    buf_size: usize,
    open_ret: i32,
    extra_size: Option<usize>,
    extra: Vec<u8>,
    encs: Vec<(i32, Vec<u8>)>,
}

fn parse_dump(text: &str) -> Vec<Case> {
    let mut cases: Vec<Case> = Vec::new();
    let mut cur: Option<Case> = None;
    let mut subs: Vec<Vec<(i32, Vec<u8>)>> = Vec::new();
    let mut cur_sub: Option<Vec<(i32, Vec<u8>)>> = None;

    for line in text.lines() {
        if line.is_empty() {
            continue;
        }
        let (key, rest) = line.split_once(' ').unwrap_or((line, ""));
        match key {
            "CASE" => {
                if let Some(c) = cur.take() {
                    cases.push(c);
                }
                subs.clear();
                cur = Some(Case {
                    name: rest.to_string(),
                    ..Case::default()
                });
            }
            "HDR" => cur.as_mut().unwrap().header = unhex(rest),
            "ERR" => cur.as_mut().unwrap().err = rest.parse().unwrap(),
            "SUB" => cur_sub = Some(Vec::new()),
            "RECT" => {
                let (ty, hex) = rest.split_once(' ').unwrap();
                cur_sub
                    .as_mut()
                    .unwrap()
                    .push((ty.parse().unwrap(), unhex(hex)));
            }
            "END_SUB" => subs.push(cur_sub.take().unwrap()),
            "BUF" => cur.as_mut().unwrap().buf_size = rest.parse().unwrap(),
            "OPEN" => cur.as_mut().unwrap().open_ret = rest.parse().unwrap(),
            "XSIZE" => {
                cur.as_mut().unwrap().extra_size = Some(rest.parse().unwrap());
            }
            "XDATA" => cur.as_mut().unwrap().extra = unhex(rest),
            "ENC" => {
                let (ret, hex) = rest.split_once(' ').unwrap_or((rest, ""));
                cur.as_mut()
                    .unwrap()
                    .encs
                    .push((ret.parse().unwrap(), unhex(hex)));
            }
            "END_CASE" => {
                let mut c = cur.take().unwrap();
                c.subs = std::mem::take(&mut subs);
                cases.push(c);
            }
            _ => {}
        }
    }
    if let Some(c) = cur.take() {
        cases.push(c);
    }
    cases
}

fn fixture_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("oracle_video_ttmlenc")
        .join("dump.txt")
}

fn load_cases() -> Vec<Case> {
    let path = fixture_path();
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {path:?}: {e}"));
    let cases = parse_dump(&text);
    assert!(!cases.is_empty(), "empty fixture");
    cases
}

/// Replay one `CASE` through [`TtmlEncoder`] and compare every output.
fn replay(c: &Case) {
    let header = std::str::from_utf8(&c.header)
        .unwrap_or_else(|e| panic!("{}: header not UTF-8: {e}", c.name));
    let enc = TtmlEncoder::new(header);
    match enc {
        Err(code) => {
            assert_eq!(
                code, c.open_ret,
                "{}: open error code",
                c.name
            );
            assert!(c.encs.is_empty(), "{}: unexpected ENC records", c.name);
        }
        Ok(mut enc) => {
            assert_eq!(c.open_ret, 0, "{}: open", c.name);
            enc.err_recognition = c.err;

            let extra_size = c.extra_size.unwrap_or(0);
            assert_eq!(
                enc.extradata_size(),
                extra_size,
                "{}: extradata_size",
                c.name
            );
            assert_eq!(
                &enc.extradata()[..extra_size],
                &c.extra[..],
                "{}: extradata bytes",
                c.name
            );
            assert!(
                enc.extradata()[extra_size..]
                    .iter()
                    .all(|&b| b == 0),
                "{}: extradata zero padding",
                c.name
            );
            assert!(
                enc.extradata()
                    .starts_with(TTMLENC_EXTRADATA_SIGNATURE),
                "{}: extradata signature",
                c.name
            );
            assert_eq!(
                TTMLENC_EXTRADATA_SIGNATURE_SIZE,
                TTMLENC_EXTRADATA_SIGNATURE.len(),
                "{}: signature size",
                c.name
            );

            assert_eq!(
                c.encs.len(),
                c.subs.len(),
                "{}: ENC/SUB count",
                c.name
            );
            for (i, (sub_rects, (exp_ret, exp_out))) in
                c.subs.iter().zip(c.encs.iter()).enumerate()
            {
                // One `SUB` record may carry several `RECT` records; the C
                // harness encodes the whole AVSubtitle in a single call.
                let rects: Vec<SubtitleRect> = sub_rects
                    .iter()
                    .map(|(rect_type, rect_bytes)| {
                        let rect_str = std::str::from_utf8(rect_bytes)
                            .unwrap_or_else(|e| panic!("{}: sub {i} not UTF-8: {e}", c.name));
                        SubtitleRect {
                            rect_type: *rect_type,
                            ass: (*rect_type == SUBTITLE_ASS).then(|| rect_str.to_string()),
                            text: (*rect_type != SUBTITLE_ASS).then(|| rect_str.to_string()),
                            ..SubtitleRect::default()
                        }
                    })
                    .collect();
                let sub = Subtitle {
                    rects,
                    ..Subtitle::default()
                };
                let mut buf = vec![0u8; c.buf_size];
                let ret = enc.encode(&sub, &mut buf);
                match ret {
                    Ok(n) => {
                        assert_eq!(
                            *exp_ret,
                            i32::try_from(n).unwrap(),
                            "{}: sub {i} return",
                            c.name
                        );
                        assert_eq!(
                            &buf[..n],
                            &exp_out[..],
                            "{}: sub {i} bytes (ours {} ref {})",
                            c.name,
                            n,
                            exp_out.len()
                        );
                    }
                    Err(code) => {
                        assert_eq!(
                            code, *exp_ret,
                            "{}: sub {i} error code",
                            c.name
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn oracle_cases_byte_exact() {
    let cases = load_cases();
    assert_eq!(cases.len(), 33, "fixture case count");
    for c in &cases {
        replay(c);
    }
}

#[test]
fn oracle_case_names() {
    let cases = load_cases();
    let names: Vec<&str> = cases.iter().map(|c| c.name.as_str()).collect();
    assert_eq!(
        names,
        vec![
            "plain",
            "overrides",
            "newlines",
            "xml_special",
            "unicode",
            "empty_text",
            "unclosed_warn",
            "unclosed_explode",
            "unknown_code",
            "literal_braces",
            "multi_rect",
            "non_ass",
            "no_rects",
            "small_buf",
            "zero_buf",
            "empty_zero_buf",
            "style_region",
            "style_special",
            "custom_format",
            "ssa",
            "ssa_top",
            "multi_sub",
            "big_text",
            "bom",
            "all_alignments",
            "err_valid",
            "res_big",
            "no_playres",
            "bad_fontsize",
            "bad_margin",
            "bad_align",
            "no_name",
            "empty_header",
        ]
    );
}

/// The default ASS header emitted by FFmpeg's SubRip decoder.
const ASS_HEADER_DEFAULT: &str = "[Script Info]\n\
; Script generated by FFmpeg/Lavc63.24.100\n\
ScriptType: v4.00+\n\
PlayResX: 384\n\
PlayResY: 288\n\
ScaledBorderAndShadow: yes\n\
YCbCr Matrix: None\n\
\n\
[V4+ Styles]\n\
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n\
Style: Default,Arial,16,&Hffffff,&Hffffff,&H0,&H0,0,0,0,0,100,100,0,0,1,1,0,2,10,10,10,1\n\
\n\
[Events]\n\
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n";

fn encoder() -> TtmlEncoder {
    TtmlEncoder::new(ASS_HEADER_DEFAULT).unwrap()
}

fn subtitle(ass: &str) -> Subtitle {
    Subtitle {
        rects: vec![SubtitleRect::from_ass(ass)],
        ..Subtitle::default()
    }
}

#[test]
fn encoder_extradata_layout() {
    let enc = encoder();
    let extra = enc.extradata();
    let size = enc.extradata_size();
    assert!(size > TTMLENC_EXTRADATA_SIGNATURE_SIZE);
    assert_eq!(
        &extra[..TTMLENC_EXTRADATA_SIGNATURE_SIZE],
        TTMLENC_EXTRADATA_SIGNATURE
    );
    // The allocation is SIGNATURE + 1 + AV_INPUT_BUFFER_PADDING_SIZE +
    // additional_extradata_size bytes; only the first `size` are logical.
    assert_eq!(
        extra.len(),
        size + 1 + rustmpeg_util::AV_INPUT_BUFFER_PADDING_SIZE
    );
    assert!(extra[size..].iter().all(|&b| b == 0));
    // The two NUL-terminated strings: namespacing + cellResolution, then
    // <head><layout>...
    let body = &extra[TTMLENC_EXTRADATA_SIGNATURE_SIZE..size];
    let first_nul = body.iter().position(|&b| b == 0).unwrap();
    let second_nul = body[first_nul + 1..]
        .iter()
        .position(|&b| b == 0)
        .unwrap()
        + first_nul
        + 1;
    assert_eq!(second_nul, body.len() - 1);
    let first = std::str::from_utf8(&body[..first_nul]).unwrap();
    assert!(first.starts_with("  xmlns=\"http://www.w3.org/ns/ttml\"\n"));
    assert!(first.contains("  ttp:cellResolution=\"384 288\"\n"));
    let second = std::str::from_utf8(&body[first_nul + 1..second_nul]).unwrap();
    assert!(second.starts_with("  <head>\n    <layout>\n"));
    assert!(second.ends_with("    </layout>\n  </head>\n"));
    assert!(second.contains("      <region xml:id=\"Default\"\n"));
}

#[test]
fn encoder_encode_simple() {
    let mut enc = encoder();
    let mut buf = vec![0u8; 4096];
    let n = enc
        .encode(&subtitle("1,0,Default,,0,0,0,,Hello world"), &mut buf)
        .unwrap();
    assert_eq!(
        &buf[..n],
        b"<span region=\"Default\">Hello world</span>"
    );
}

#[test]
fn encoder_encode_nul_terminates_buf() {
    // C prints straight into the caller's buffer and keeps buf[len] == 0.
    let mut enc = encoder();
    let mut buf = vec![0xAAu8; 64];
    let n = enc
        .encode(&subtitle("1,0,Default,,0,0,0,,Hi"), &mut buf)
        .unwrap();
    assert_eq!(n, b"<span region=\"Default\">Hi</span>".len());
    assert_eq!(buf[n], 0);

    // The zero-length result also NUL-terminates (C zeroed buf[0] in
    // av_bprint_init_for_buffer).
    let mut buf = vec![0xAAu8; 64];
    let n = enc.encode(&Subtitle::default(), &mut buf).unwrap();
    assert_eq!(n, 0);
    assert_eq!(buf[0], 0);
}

#[test]
fn encoder_encode_no_rects_is_zero() {
    let mut enc = encoder();
    let sub = Subtitle::default();
    let mut buf = vec![0u8; 0];
    assert_eq!(enc.encode(&sub, &mut buf).unwrap(), 0);
}

#[test]
fn encoder_encode_non_ass_is_einval() {
    let mut enc = encoder();
    let sub = Subtitle {
        rects: vec![SubtitleRect {
            rect_type: 2, // SUBTITLE_TEXT
            text: Some("plain".to_string()),
            ..SubtitleRect::default()
        }],
        ..Subtitle::default()
    };
    let mut buf = vec![0u8; 4096];
    assert_eq!(enc.encode(&sub, &mut buf).unwrap_err(), AVERROR_EINVAL);
}

#[test]
fn encoder_encode_too_small_buffer() {
    let mut enc = encoder();
    let mut buf = vec![0u8; 10];
    assert_eq!(
        enc.encode(&subtitle("1,0,Default,,0,0,0,,Hello world"), &mut buf)
            .unwrap_err(),
        AVERROR_BUFFER_TOO_SMALL
    );
    // Zero-size buffer is the C count-only path: same error for non-empty
    // output.
    let mut buf = vec![0u8; 0];
    assert_eq!(
        enc.encode(&subtitle("1,0,Default,,0,0,0,,Hello world"), &mut buf)
            .unwrap_err(),
        AVERROR_BUFFER_TOO_SMALL
    );
}

#[test]
fn encoder_unclosed_override_warn_vs_explode() {
    // AV_LOG_WARNING path: partial output is kept.
    let mut enc = encoder();
    let mut buf = vec![0u8; 4096];
    let n = enc
        .encode(&subtitle("1,0,Default,,0,0,0,,unclosed {\\b1"), &mut buf)
        .unwrap();
    assert_eq!(
        &buf[..n],
        b"<span region=\"Default\">unclosed </span>"
    );

    // AV_EF_EXPLODE: the override-walker error is returned.
    let mut enc = encoder();
    enc.err_recognition = AV_EF_EXPLODE;
    let mut buf = vec![0u8; 4096];
    assert_eq!(
        enc.encode(&subtitle("1,0,Default,,0,0,0,,unclosed {\\b1"), &mut buf)
            .unwrap_err(),
        AVERROR_INVALIDDATA
    );
}

#[test]
fn encoder_invalid_headers() {
    // Empty header: PlayResX/PlayResY default to 0.
    assert_eq!(TtmlEncoder::new("").unwrap_err(), AVERROR_INVALIDDATA);
    // Missing PlayResX/PlayResY.
    let no_res = "[Script Info]\nScriptType: v4.00+\n\n[V4+ Styles]\nFormat: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\nStyle: Default,Arial,16,&Hffffff,&Hffffff,&H0,&H0,0,0,0,0,100,100,0,0,1,1,0,2,10,10,10,1\n";
    assert_eq!(TtmlEncoder::new(no_res).unwrap_err(), AVERROR_INVALIDDATA);
    // Negative font size.
    let bad_size = ASS_HEADER_DEFAULT.replace("Arial,16,", "Arial,-5,");
    assert_eq!(TtmlEncoder::new(&bad_size).unwrap_err(), AVERROR_INVALIDDATA);
    // Negative margin.
    let bad_margin = ASS_HEADER_DEFAULT.replace(",2,10,10,10,1", ",2,10,-1,10,1");
    assert_eq!(TtmlEncoder::new(&bad_margin).unwrap_err(), AVERROR_INVALIDDATA);
    // Invalid alignment.
    let bad_align = ASS_HEADER_DEFAULT.replace(",1,1,0,2,10,", ",1,1,0,0,10,");
    assert_eq!(TtmlEncoder::new(&bad_align).unwrap_err(), AVERROR_INVALIDDATA);
    // Style with no fields: name stays NULL.
    let no_name = ASS_HEADER_DEFAULT.replace(
        "Style: Default,Arial,16,&Hffffff,&Hffffff,&H0,&H0,0,0,0,0,100,100,0,0,1,1,0,2,10,10,10,1",
        "Style:",
    );
    assert_eq!(TtmlEncoder::new(&no_name).unwrap_err(), AVERROR_INVALIDDATA);
}

#[test]
fn encoder_err_recognition_valid_dialog() {
    // AV_EF_EXPLODE must not affect a well-formed dialogue.
    let mut enc = encoder();
    enc.err_recognition = AV_EF_EXPLODE;
    let mut buf = vec![0u8; 4096];
    let n = enc
        .encode(&subtitle("1,0,Default,,0,0,0,,{\\b1}ok{\\b0}"), &mut buf)
        .unwrap();
    assert_eq!(&buf[..n], b"<span region=\"Default\">ok</span>");
}

/// Recompile the committed C harness (when `gcc` and an FFmpeg 9.1 source
/// tree are available) and compare the fresh transcript against the committed
/// fixture. Skips silently otherwise.
#[test]
fn gcc_oracle_live_replay() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("oracle_video_ttmlenc");
    let ff = std::env::var("FFMPEG9_SRC")
        .ok()
        .map(PathBuf::from)
        .or_else(|| {
            let p = PathBuf::from("/home/vscode/ffmpeg9");
            if p.join("libavcodec").join("libavcodec.a").exists() {
                Some(p)
            } else {
                None
            }
        });
    let Some(ff) = ff else {
        eprintln!("gcc_oracle_live_replay: no FFmpeg 9.1 tree (set FFMPEG9_SRC), skipping");
        return;
    };
    let gcc = std::env::var("CC").unwrap_or_else(|_| "gcc".to_string());
    if Command::new(&gcc).arg("--version").output().is_err() {
        eprintln!("gcc_oracle_live_replay: no {gcc}, skipping");
        return;
    }

    let exe = std::env::temp_dir().join("rustmpeg_ttmlenc_oracle_harness");
    let status = Command::new(&gcc)
        .args([
            "-O2",
            "-fwrapv",
            "-I",
        ])
        .arg(&ff)
        .args(["-I"])
        .arg(ff.join("libavcodec"))
        .args(["-I"])
        .arg(ff.join("libavutil"))
        .args(["-I"])
        .arg(ff.join("libswresample"))
        .arg(dir.join("harness.c"))
        .arg(ff.join("libavcodec").join("libavcodec.a"))
        .arg(ff.join("libswresample").join("libswresample.a"))
        .arg(ff.join("libavutil").join("libavutil.a"))
        .args(["-lm", "-lz", "-latomic", "-pthread", "-llzma"])
        .arg("-o")
        .arg(&exe)
        .status()
        .unwrap_or_else(|e| panic!("gcc failed: {e}"));
    assert!(status.success(), "gcc build of harness.c failed");

    let out = Command::new(&exe)
        .output()
        .unwrap_or_else(|e| panic!("run harness: {e}"));
    assert!(out.status.success(), "harness exited nonzero");
    let fresh = String::from_utf8(out.stdout).unwrap();
    let committed = std::fs::read_to_string(dir.join("dump.txt")).unwrap();
    assert_eq!(fresh, committed, "fresh C oracle dump differs from fixture");

    let _ = std::fs::remove_file(&exe);
}
