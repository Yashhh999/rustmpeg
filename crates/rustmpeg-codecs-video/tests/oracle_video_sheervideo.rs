//! Oracle tests for `rustmpeg_codecs_video::sheervideo` — literal port of
//! `libavcodec/sheervideo.c` + `libavcodec/sheervideodata.h` (FFmpeg
//! release/9.1).
//!
//! # Oracles
//!
//! 1. **Bit-exact C oracle (always runs).** The fixtures in
//!    `sheervideo_harness/transcript.txt` were produced by a harness that
//!    links the **real FFmpeg 9.1 static build**
//!    (`/home/vscode/ffmpeg9-inst`, git `08fe207`, `--disable-asm
//!    --enable-static --disable-shared`, libavcodec 63.24.101) and drives
//!    the decoder through the public `avcodec_open2` /
//!    `avcodec_send_packet` / `avcodec_receive_frame` API with
//!    `thread_count = 1`. The verbatim release/9.1 sources are committed
//!    under `sheervideo_harness/src/libavcodec/` (sha256 in its README).
//!
//!    The harness generates deterministic packets for **all 29 format
//!    fourccs** (every `decode_*` variant, including the `AYBR`/`YBR`
//!    capital-Y `alt` fallthroughs): raw rows (flag bit 1 + 8/10-bit
//!    samples) and VLC rows (flag bit 0 + canonical codewords built with
//!    the exact `ff_vlc_init_from_lengths` assignment, so every
//!    codeword is valid — all Sheer tables are complete, Kraft = 1).
//!    Sizes cover even/odd width and height, height 1, and 32x16. Three
//!    multi-packet streams exercise the VLC cache, format switching and
//!    the alt-flag family; six error cases cover the header/size guards.
//!
//!    `FRAME` hex is `av_image_copy_to_buffer(align = 1)`: the visible
//!    region of every plane, tightly packed, LE 16-bit samples for the
//!    10-bit formats. The harness installs a zeroing `get_buffer2`
//!    because `ff_frame_get_video_buffer` uses `av_buffer_alloc`
//!    (uninitialized) and the C decoder never writes the 4th byte of
//!    `RGB0`/`ARGB` pixels; the Rust port zero-fills its planes.
//!
//!    `SEND`/`NORECV` are the raw FFmpeg return codes. FFmpeg eagerly
//!    decodes inside `avcodec_send_packet`, so a decode error is
//!    returned by `SEND` and the following receive reports `EAGAIN`.
//!
//! 2. **Real FATE sample (always runs).** The `YbYr` 320x240 packets and
//!    frame MD5s from `tests/sheer/` (originally captured from
//!    `samples.ffmpeg.org/ffmpeg-bugs/trac/ticket492/Sheer_YCbCr_8bw_4_2_2.mov`
//!    with ffmpeg 9.1 `-cpuflags 0` packed rawvideo) are replayed through
//!    the `Decoder` trait.
//!
//! 3. **Live gcc replay (optional).** When `gcc` and a FFmpeg 9.1
//!    static build are available, `gcc_oracle_live_replay` recompiles the
//!    committed harness and compares a fresh transcript against the
//!    embedded fixtures.
//!
//! # Regenerating
//!
//! ```text
//! cd crates/rustmpeg-codecs-video/tests/sheervideo_harness
//! gcc -O2 -fwrapv -I "$FFMPEG9/include" -o harness harness.c \
//!     -L "$FFMPEG9/lib" -lavcodec -lavutil -lswresample -lm -lz \
//!     -latomic -pthread -llzma
//! ./harness > transcript.txt
//! ```

#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::collapsible_if,
    clippy::doc_markdown,
    clippy::many_single_char_names,
    clippy::manual_is_multiple_of,
    clippy::needless_raw_string_hashes,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::type_complexity
)]

use rustmpeg_bitstream::inflate::inflate_zlib;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_SHEERVIDEO;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_codecs_video::sheervideo::SheerVideoDecoder;
use rustmpeg_util::hashes::AvMd5;
use rustmpeg_util::{AVFrame, AVPacket, AVERROR_EOF};
use std::path::{Path, PathBuf};
use std::process::Command;

/// Embedded C-oracle transcript (see module docs).
const TRANSCRIPT: &str = include_str!("sheervideo_harness/transcript.txt");

// ---------------------------------------------------------------------------
// transcript parsing
// ---------------------------------------------------------------------------

#[derive(Debug)]
enum Recv {
    Frame {
        fmt: i32,
        w: i32,
        h: i32,
        data: Vec<u8>,
    },
    NoRecv {
        code: i32,
    },
}

#[derive(Debug)]
enum Step {
    Open {
        w: i32,
        h: i32,
    },
    Pkt {
        data: Vec<u8>,
        send: i32,
        recv: Recv,
    },
    Flush {
        send: i32,
        recv: i32,
    },
}

#[derive(Debug)]
struct Case {
    name: String,
    steps: Vec<Step>,
}

fn hex_bytes(s: &str) -> Vec<u8> {
    let s = s.trim();
    assert!(s.len() % 2 == 0, "odd hex length");
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap_or_else(|_| panic!("bad hex {s}")))
        .collect()
}

fn parse_transcript(text: &str) -> Vec<Case> {
    let lines: Vec<&str> = text.lines().filter(|l| !l.is_empty()).collect();
    let mut cases = Vec::new();
    let mut i = 0usize;
    while i < lines.len() {
        let line = lines[i];
        if let Some(name) = line.strip_prefix("CASE ") {
            let mut steps = Vec::new();
            i += 1;
            while i < lines.len() && !lines[i].starts_with("CASE ") && lines[i] != "END" {
                let l = lines[i];
                if let Some(rest) = l.strip_prefix("OPEN ") {
                    let mut it = rest.split(' ');
                    let w: i32 = it.next().unwrap().parse().unwrap();
                    let h: i32 = it.next().unwrap().parse().unwrap();
                    steps.push(Step::Open { w, h });
                    i += 1;
                } else if let Some(hex) = l.strip_prefix("PKT ") {
                    let data = hex_bytes(hex);
                    i += 1;
                    let send_line = lines[i];
                    let send: i32 = send_line
                        .strip_prefix("SEND ")
                        .unwrap_or_else(|| panic!("expected SEND, got {send_line}"))
                        .parse()
                        .unwrap();
                    i += 1;
                    let recv_line = lines[i];
                    let recv = if let Some(rest) = recv_line.strip_prefix("FRAME ") {
                        let mut it = rest.splitn(4, ' ');
                        let fmt: i32 = it.next().unwrap().parse().unwrap();
                        let w: i32 = it.next().unwrap().parse().unwrap();
                        let h: i32 = it.next().unwrap().parse().unwrap();
                        let data = hex_bytes(it.next().unwrap());
                        Recv::Frame { fmt, w, h, data }
                    } else {
                        let code: i32 = recv_line
                            .strip_prefix("NORECV ")
                            .unwrap_or_else(|| panic!("expected FRAME/NORECV, got {recv_line}"))
                            .parse()
                            .unwrap();
                        Recv::NoRecv { code }
                    };
                    i += 1;
                    steps.push(Step::Pkt { data, send, recv });
                } else if l == "FLUSH" {
                    i += 1;
                    let send: i32 = lines[i]
                        .strip_prefix("SENDFLUSH ")
                        .unwrap()
                        .parse()
                        .unwrap();
                    i += 1;
                    let recv: i32 = lines[i]
                        .strip_prefix("RECV ")
                        .unwrap()
                        .parse()
                        .unwrap();
                    i += 1;
                    steps.push(Step::Flush { send, recv });
                } else {
                    panic!("unexpected transcript line: {l}");
                }
            }
            assert_eq!(lines[i], "END", "case {name} missing END");
            i += 1;
            cases.push(Case {
                name: name.to_string(),
                steps,
            });
        } else {
            panic!("unexpected transcript line: {line}");
        }
    }
    cases
}

// ---------------------------------------------------------------------------
// frame packing (mirrors av_image_copy_to_buffer align=1)
// ---------------------------------------------------------------------------

/// Plane layout of a decoded frame: `(plane_index, plane_width_samples,
/// bytes_per_sample)`. Packed formats are a single plane of `width*4`
/// bytes.
fn plane_layout(fmt: i32, w: i32, h: i32) -> Vec<(usize, usize, usize)> {
    let w = w as usize;
    let h = h as usize;
    let cw = (w + 1) / 2;
    let _ = h;
    match fmt {
        4 /* AV_PIX_FMT_YUV422P */ => vec![(0, w, 1), (1, cw, 1), (2, cw, 1)],
        5 /* AV_PIX_FMT_YUV444P */ => vec![(0, w, 1), (1, w, 1), (2, w, 1)],
        78 /* AV_PIX_FMT_YUVA422P */ => {
            vec![(0, w, 1), (1, cw, 1), (2, cw, 1), (3, w, 1)]
        }
        79 /* AV_PIX_FMT_YUVA444P */ => {
            vec![(0, w, 1), (1, w, 1), (2, w, 1), (3, w, 1)]
        }
        64 /* AV_PIX_FMT_YUV422P10LE */ => vec![(0, w, 2), (1, cw, 2), (2, cw, 2)],
        68 /* AV_PIX_FMT_YUV444P10LE */ => vec![(0, w, 2), (1, w, 2), (2, w, 2)],
        89 /* AV_PIX_FMT_YUVA422P10LE */ => {
            vec![(0, w, 2), (1, cw, 2), (2, cw, 2), (3, w, 2)]
        }
        91 /* AV_PIX_FMT_YUVA444P10LE */ => {
            vec![(0, w, 2), (1, w, 2), (2, w, 2), (3, w, 2)]
        }
        75 /* AV_PIX_FMT_GBRP10LE */ => vec![(0, w, 2), (1, w, 2), (2, w, 2)],
        163 /* AV_PIX_FMT_GBRAP10LE */ => {
            vec![(0, w, 2), (1, w, 2), (2, w, 2), (3, w, 2)]
        }
        119 /* AV_PIX_FMT_RGB0 */ | 25 /* AV_PIX_FMT_ARGB */ => vec![(0, w * 4, 1)],
        other => panic!("unexpected pix_fmt {other}"),
    }
}

/// Packs the visible region of every plane row-major with no stride
/// padding — exactly what `av_image_copy_to_buffer(align = 1)` produces.
fn pack_frame(f: &AVFrame, fmt: i32, w: i32, h: i32) -> Vec<u8> {
    let layout = plane_layout(fmt, w, h);
    let h = h as usize;
    let mut out = Vec::new();
    for &(p, pw, bps) in &layout {
        let ls = f.linesize[p] as usize;
        let plane = f.plane(p);
        for y in 0..h {
            let row = y * ls;
            let n = pw * bps;
            assert!(
                row + n <= plane.len(),
                "plane {p} row {y} out of range: ls={ls} n={n} len={}",
                plane.len()
            );
            out.extend_from_slice(&plane[row..row + n]);
        }
    }
    out
}

// ---------------------------------------------------------------------------
// replay
// ---------------------------------------------------------------------------

fn replay(case: &Case) {
    let mut dec = SheerVideoDecoder::new();
    for step in &case.steps {
        match step {
            Step::Open { w, h } => {
                let mut par = AVCodecParameters::new(0, AV_CODEC_ID_SHEERVIDEO);
                par.width = *w;
                par.height = *h;
                dec.open(&par)
                    .unwrap_or_else(|e| panic!("{}: open({w}x{h}) = {e}", case.name));
            }
            Step::Pkt { data, send, recv } => {
                let got_send = dec
                    .send_packet(Some(&AVPacket::new(data)))
                    .map_or_else(|e| e, |_| 0);
                assert_eq!(
                    got_send, *send,
                    "{}: send_packet({} bytes)",
                    case.name,
                    data.len()
                );
                match recv {
                    Recv::Frame { fmt, w, h, data: want } => {
                        let f = dec.receive_frame().unwrap_or_else(|e| {
                            panic!("{}: receive_frame after send {send} = {e}", case.name)
                        });
                        assert_eq!(f.format, *fmt, "{}: pix_fmt", case.name);
                        assert_eq!((f.width, f.height), (*w, *h), "{}: dims", case.name);
                        let got = pack_frame(&f, *fmt, *w, *h);
                        assert_eq!(
                            got.len(),
                            want.len(),
                            "{}: frame length (fmt {fmt} {w}x{h})",
                            case.name
                        );
                        if let Some(i) = got.iter().zip(want).position(|(a, b)| a != b) {
                            let lo = i.saturating_sub(8);
                            let hi = (i + 8).min(got.len());
                            panic!(
                                "{}: frame mismatch at byte {i}\n got[{lo}..{hi}]={:?}\nwant[{lo}..{hi}]={:?}",
                                case.name, &got[lo..hi], &want[lo..hi]
                            );
                        }
                    }
                    Recv::NoRecv { code } => {
                        let e = match dec.receive_frame() {
                            Ok(f) => panic!("{}: expected no frame, got {f:?}", case.name),
                            Err(e) => e,
                        };
                        assert_eq!(e, *code, "{}: receive_frame error", case.name);
                    }
                }
            }
            Step::Flush { send, recv } => {
                let got_send = dec
                    .send_packet(None)
                    .map_or_else(|e| e, |_| 0);
                assert_eq!(got_send, *send, "{}: flush send", case.name);
                let e = match dec.receive_frame() {
                    Ok(f) => panic!("{}: expected EOF, got {f:?}", case.name),
                    Err(e) => e,
                };
                assert_eq!(e, *recv, "{}: flush recv", case.name);
            }
        }
    }
}

#[test]
fn oracle_transcript_replay() {
    let cases = parse_transcript(TRANSCRIPT);
    assert_eq!(cases.len(), 154, "transcript case count");
    let mut n_frames = 0usize;
    let mut n_norecv = 0usize;
    for case in &cases {
        for step in &case.steps {
            if let Step::Pkt { recv, .. } = step {
                match recv {
                    Recv::Frame { .. } => n_frames += 1,
                    Recv::NoRecv { .. } => n_norecv += 1,
                }
            }
        }
        replay(case);
    }
    assert_eq!(n_frames, 155, "transcript frame count");
    assert_eq!(n_norecv, 6, "transcript error count");
}

/// Every format fourcc appears in the battery (guards against a future
/// edit silently dropping a format).
#[test]
fn oracle_all_formats_covered() {
    let cases = parse_transcript(TRANSCRIPT);
    let mut fourccs = std::collections::BTreeSet::new();
    for case in &cases {
        if let Some(rest) = case.name.strip_prefix("fmt") {
            let idx: usize = rest.split('_').next().unwrap().parse().unwrap();
            fourccs.insert(idx);
        }
    }
    for i in 0..29 {
        assert!(fourccs.contains(&i), "format index {i} missing from battery");
    }
}

// ---------------------------------------------------------------------------
// real FATE sample (YbYr 320x240, from tests/sheer/)
// ---------------------------------------------------------------------------

fn asset(dir: &str, name: &str) -> Vec<u8> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join(dir)
        .join(name);
    std::fs::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

fn asset_text(dir: &str, name: &str) -> String {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join(dir)
        .join(name);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

fn inflate(z: &[u8]) -> Vec<u8> {
    inflate_zlib(z).expect("zlib reference data")
}

/// Split `u32 count`, `count` x `u32 size`, payload blob.
fn split_packets(blob: &[u8]) -> Vec<Vec<u8>> {
    assert!(blob.len() >= 4, "packet blob too short");
    let count = u32::from_le_bytes(blob[0..4].try_into().unwrap()) as usize;
    assert!(blob.len() >= 4 + 4 * count, "packet blob truncated");
    let mut sizes = Vec::with_capacity(count);
    for i in 0..count {
        let o = 4 + 4 * i;
        sizes.push(u32::from_le_bytes(blob[o..o + 4].try_into().unwrap()) as usize);
    }
    let mut off = 4 + 4 * count;
    let mut out = Vec::with_capacity(count);
    for s in sizes {
        assert!(off + s <= blob.len(), "packet payload truncated");
        out.push(blob[off..off + s].to_vec());
        off += s;
    }
    assert_eq!(off, blob.len(), "trailing packet bytes");
    out
}

fn md5_hex(data: &[u8]) -> String {
    AvMd5::digest(data)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// The FATE `YbYr` sample: 2 frames of 320x240 yuv422p, MD5s captured
/// from ffmpeg 9.1 `-cpuflags 0` packed rawvideo.
#[test]
fn fate_sample_ybyr_exact() {
    const W: usize = 320;
    const H: usize = 240;
    let cw = W / 2;
    let frame_size = W * H + 2 * cw * H;

    let packets = split_packets(&inflate(&asset("sheer", "ybyr_packets.bin.z")));
    let expected: Vec<String> = asset_text("sheer", "ybyr_frames.md5")
        .split_whitespace()
        .map(str::to_owned)
        .collect();
    let prefix = hex_bytes(&asset_text("sheer", "ybyr_ref_prefix.hex"));
    assert_eq!(packets.len(), expected.len());

    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_SHEERVIDEO);
    par.width = W as i32;
    par.height = H as i32;
    let mut dec = SheerVideoDecoder::new();
    dec.open(&par).unwrap();

    let mut frames = Vec::new();
    for pkt in &packets {
        dec.send_packet(Some(&AVPacket::new(pkt))).unwrap();
        while let Ok(f) = dec.receive_frame() {
            assert_eq!((f.width as usize, f.height as usize), (W, H));
            assert_eq!(f.format, 4 /* AV_PIX_FMT_YUV422P */);
            frames.push(pack_frame(&f, 4, W as i32, H as i32));
        }
    }
    dec.send_packet(None).unwrap();
    assert_eq!(dec.receive_frame().unwrap_err(), AVERROR_EOF);

    assert_eq!(frames.len(), expected.len());
    for (i, (frame, want)) in frames.iter().zip(&expected).enumerate() {
        assert_eq!(frame.len(), frame_size, "sheer frame {i} size");
        assert_eq!(&md5_hex(frame), want, "sheer frame {i} md5");
    }
    assert_eq!(&frames[0][..prefix.len()], prefix.as_slice(), "sheer prefix");
}

/// Truncated / garbage packets must never panic (the C decoder reads past
/// the end into zero-fill; the checked bit reader models that).
#[test]
fn truncated_and_garbage_never_panic() {
    let packets = split_packets(&inflate(&asset("sheer", "ybyr_packets.bin.z")));
    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_SHEERVIDEO);
    par.width = 320;
    par.height = 240;
    let mut dec = SheerVideoDecoder::new();
    dec.open(&par).unwrap();
    for pkt in &packets {
        for cut in [0usize, 1, 4, 16, 20, 21, 22, 100, 1000, pkt.len() / 2, pkt.len() - 1] {
            if cut < pkt.len() {
                let _ = dec.send_packet(Some(&AVPacket::new(&pkt[..cut])));
                let _ = dec.receive_frame();
            }
        }
    }
    let _ = dec.send_packet(None);
    let _ = dec.receive_frame();

    // Random garbage with occasional valid headers.
    let mut state = 0x2468_ACE0u32;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    };
    let mut dec = SheerVideoDecoder::new();
    dec.open(&par).unwrap();
    for round in 0..300 {
        let len = (next() % 5000) as usize;
        let mut pkt = Vec::with_capacity(len);
        for _ in 0..len {
            pkt.push((next() >> 24) as u8);
        }
        if round % 3 == 0 && pkt.len() >= 20 {
            pkt[0..4].copy_from_slice(b"Shir");
            pkt[16..20].copy_from_slice(b"YbYr");
        }
        let _ = dec.send_packet(Some(&AVPacket::new(&pkt)));
        let _ = dec.receive_frame();
    }
}

/// The decoder reports EAGAIN before any input and EOF after flush.
#[test]
fn decoder_eagain_eof_semantics() {
    let mut par = AVCodecParameters::new(0, AV_CODEC_ID_SHEERVIDEO);
    par.width = 16;
    par.height = 16;
    let mut dec = SheerVideoDecoder::new();
    assert_eq!(dec.receive_frame().unwrap_err(), AVERROR_EAGAIN);
    dec.open(&par).unwrap();
    assert_eq!(dec.receive_frame().unwrap_err(), AVERROR_EAGAIN);
    dec.send_packet(None).unwrap();
    assert_eq!(dec.receive_frame().unwrap_err(), AVERROR_EOF);
    dec.flush();
    assert_eq!(dec.receive_frame().unwrap_err(), AVERROR_EAGAIN);
}

// ---------------------------------------------------------------------------
// optional live gcc replay
// ---------------------------------------------------------------------------

/// Recompiles the committed C harness against a FFmpeg 9.1 static build
/// and compares a fresh transcript against the embedded fixtures.
/// Skips (no-op) when gcc or the static build is unavailable.
#[test]
fn gcc_oracle_live_replay() {
    let harness_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("sheervideo_harness");
    let ffmpeg9 = std::env::var("FFMPEG9")
        .ok()
        .map(PathBuf::from)
        .filter(|p| p.join("lib/libavcodec.a").exists())
        .or_else(|| {
            let p = PathBuf::from("/home/vscode/ffmpeg9-inst");
            (p.join("lib/libavcodec.a").exists()).then_some(p)
        });
    let Some(ffmpeg9) = ffmpeg9 else {
        eprintln!("gcc_oracle_live_replay: no FFmpeg 9.1 static build, skipping");
        return;
    };
    let gcc = Command::new("gcc").arg("--version").output();
    if gcc.as_ref().map_or(true, |o| !o.status.success()) {
        eprintln!("gcc_oracle_live_replay: no gcc, skipping");
        return;
    }

    let work = std::env::temp_dir().join("rustmpeg_sheervideo_harness");
    std::fs::create_dir_all(&work).unwrap();
    let exe = work.join("harness");
    let status = Command::new("gcc")
        .arg("-O2")
        .arg("-fwrapv")
        .arg("-I")
        .arg(ffmpeg9.join("include"))
        .arg("-o")
        .arg(&exe)
        .arg(harness_dir.join("harness.c"))
        .arg("-L")
        .arg(ffmpeg9.join("lib"))
        .arg("-lavcodec")
        .arg("-lavutil")
        .arg("-lswresample")
        .arg("-lm")
        .arg("-lz")
        .arg("-latomic")
        .arg("-pthread")
        .arg("-llzma")
        .status()
        .expect("gcc spawn");
    assert!(status.success(), "gcc build of the C harness failed");

    let out = Command::new(&exe)
        .output()
        .expect("harness spawn");
    assert!(out.status.success(), "harness run failed");
    let fresh = String::from_utf8(out.stdout).unwrap();
    assert_eq!(
        fresh, TRANSCRIPT,
        "live harness transcript differs from the embedded fixtures"
    );
    std::fs::remove_dir_all(&work).ok();
}
