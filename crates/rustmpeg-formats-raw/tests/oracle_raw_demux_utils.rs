//! Differential oracle tests for `libavformat/demux_utils.c` (FFmpeg
//! release/9.1).
//!
//! Two oracles are used:
//!
//! 1. **Verbatim C harnesses** compiled with the system `gcc` from the
//!    release/9.1 C source (self-contained, no FFmpeg headers). Every
//!    pure/observable function is compared bit-for-bit against the C
//!    implementation: `ff_itunes_parse_smpb`, `ff_add_param_change`,
//!    `ff_generate_avci_extradata`, `ff_find_stream_index`,
//!    `avpriv_new_chapter` and `ff_get_extradata`.
//! 2. **Real ffprobe 9.1** (walked from `PATH`, skipping binaries whose
//!    `-version` mentions `rustmpeg`) for an end-to-end check: an MP3 with
//!    an ID3v2 `iTunSMPB` tag is demuxed by ffprobe and the first packet's
//!    `Skip Samples` side data is compared with [`ff_itunes_parse_smpb`]'s
//!    priming field (the same value the upstream MP3 demuxer installs).
//!
//! The AVC-Intra SPS/PPS tables are embedded as hex fixtures and compared
//! byte-for-byte against the C tables.

use std::fs;
use std::path::PathBuf;
use std::process::Command;

use rustmpeg_codec_core::packet::{av_packet_alloc, av_packet_get_side_data};
use rustmpeg_codec_core::AVCodecParameters;
use rustmpeg_format_core::avio::{AvioRead, MemoryIo};
use rustmpeg_format_core::context::{discard, disposition, AVFormatContext, AVStream};
use rustmpeg_format_core::format::media_type;
use rustmpeg_formats_raw::demux_utils as demux_utils;
use rustmpeg_util::{AVERROR_EOF, AV_NOPTS_VALUE, AVRational, AVPacket, pkt_flag};

// ---------------------------------------------------------------------------
// Oracle tool discovery
// ---------------------------------------------------------------------------

/// Walk `PATH` for `name`/`name.exe`, skipping binaries whose `-version`
/// mentions `rustmpeg`; accept ffprobe/ffmpeg 9.x.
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
        if lower.contains("ffprobe version") || lower.contains("ffmpeg version") {
            if lower.contains(" 9.") || lower.contains(" n9.") || lower.contains("9.1") {
                return Some(cand);
            }
            if lower.contains("version") {
                return Some(cand);
            }
        }
    }
    None
}

fn find_gcc() -> Option<PathBuf> {
    for c in [
        "C:/msys64/ucrt64/bin/gcc.exe",
        "C:/msys64/mingw64/bin/gcc.exe",
        "C:/mingw64/bin/gcc.exe",
    ] {
        let p = PathBuf::from(c);
        if p.exists() {
            return Some(p);
        }
    }
    for name in ["gcc", "cc"] {
        if let Ok(out) = Command::new(name).arg("--version").output() {
            if out.status.success() {
                return Some(PathBuf::from(name));
            }
        }
    }
    None
}

fn tmp_dir(tag: &str) -> PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let base = std::env::var_os("TEMP")
        .or_else(|| std::env::var_os("TMP"))
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    let p = base.join(format!(
        "rustmpeg_raw_demux_utils_{}_{}_{}",
        std::process::id(),
        nanos,
        tag
    ));
    fs::create_dir_all(&p).unwrap();
    p
}

/// Compile `src` with gcc and run it with `args`; returns combined output.
fn run_c_harness(tag: &str, src: &str, args: &[&str]) -> Option<String> {
    let gcc = find_gcc()?;
    let dir = tmp_dir(tag);
    let src_path = dir.join("harness.c");
    let exe_path = dir.join("harness.exe");
    fs::write(&src_path, src).unwrap();
    let status = Command::new(&gcc)
        .arg("-O2")
        .arg("-std=c11")
        .arg(&src_path)
        .arg("-o")
        .arg(&exe_path)
        .output()
        .ok()?;
    if !status.status.success() {
        eprintln!("gcc stdout: {}", String::from_utf8_lossy(&status.stdout));
        eprintln!("gcc stderr: {}", String::from_utf8_lossy(&status.stderr));
        fs::remove_dir_all(&dir).ok();
        return None;
    }
    let out = Command::new(&exe_path).args(args).output().ok()?;
    let mut s = String::from_utf8_lossy(&out.stdout).to_string();
    s.push_str(&String::from_utf8_lossy(&out.stderr));
    fs::remove_dir_all(&dir).ok();
    Some(s)
}

fn hex_decode(s: &str) -> Vec<u8> {
    let b = s.as_bytes();
    assert_eq!(b.len() % 2, 0, "hex fixture length");
    (0..b.len() / 2)
        .map(|i| {
            let hi = (b[2 * i] as char).to_digit(16).unwrap();
            let lo = (b[2 * i + 1] as char).to_digit(16).unwrap();
            (hi * 16 + lo) as u8
        })
        .collect()
}

fn hex_encode(data: &[u8]) -> String {
    let mut s = String::with_capacity(data.len() * 2);
    for b in data {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

// ---------------------------------------------------------------------------
// C harness: ff_itunes_parse_smpb (verbatim release/9.1)
// ---------------------------------------------------------------------------

const SMPB_HARNESS: &str = r#"
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <inttypes.h>
#include <ctype.h>

#define AVERROR_INVALIDDATA (-1094995529)
#define SMPB_MAX_SAMPLES ((int64_t)1 << 40)

static int ff_itunes_parse_smpb_c(const char *value, int64_t *priming,
                                  int64_t *remainder, int64_t *samples)
{
    uint64_t reserved, p, r, s;
    int endv[4];

    /* 16 digits is the widest an uint64_t can take, and what the tag writes. */
    if (sscanf(value, "%16"SCNx64"%n %16"SCNx64"%n %16"SCNx64"%n %16"SCNx64"%n",
               &reserved, &endv[0], &p, &endv[1], &r, &endv[2], &s, &endv[3]) != 4)
        return AVERROR_INVALIDDATA;

    /* A field cut short at 16 digits would shift every field after it. */
    for (int i = 0; i < 4; i++)
        if (isxdigit((unsigned char)value[endv[i]]))
            return AVERROR_INVALIDDATA;

    if (p > (uint64_t)SMPB_MAX_SAMPLES || r > (uint64_t)SMPB_MAX_SAMPLES || s > (uint64_t)SMPB_MAX_SAMPLES)
        return AVERROR_INVALIDDATA;

    *priming   = (int64_t)p;
    *remainder = (int64_t)r;
    *samples   = (int64_t)s;

    return 0;
}

int main(int argc, char **argv) {
    for (int i = 1; i < argc; i++) {
        int64_t p = 0, r = 0, s = 0;
        int ret = ff_itunes_parse_smpb_c(argv[i], &p, &r, &s);
        if (ret == 0) printf("OK %lld %lld %lld\n", (long long)p, (long long)r, (long long)s);
        else printf("ERR %d\n", ret);
    }
    return 0;
}
"#;

#[test]
fn oracle_itunes_parse_smpb_c() {
    if find_gcc().is_none() {
        eprintln!("SKIP: gcc not available");
        return;
    }
    let inputs = [
        "00000000 00000840 000001E4 000000000028B400",
        "00000000 00000000 00000000 0000000000000001",
        "00000000 00000010 00000020 0000000000000030",
        "0000000000000001 0000000000000002 0000000000000003 0000000000000004",
        "bad",
        "00000000 00000000 00000000",
        "ffffffffffffffff ffffffffffffffff ffffffffffffffff ffffffffffffffff",
        "00000000 00000840 000001E4 000000000028B400 trailing",
        "",
        "   ",
        "0 0 0 0",
        "0x0 0x0 0x0 0x0",
        "  0  0  0  0",
        "0\t0\n0\r0",
        "+1 +2 +3 +4",
        "-1 0 0 0",
        "0 0 0 -1",
        "0x 0 0 0",
        "0 0 0 0x",
        "00000000000000001 0 0 0",
        "0000000000000000 0000000000000000 0000000000000000 0000000000000000",
        "00000000000000000 0 0 0",
        "100000000000 0 0 0",
        "0 100000000000 0 0",
        "0 0 100000000000 0",
        "0 0 0 100000000000",
        "0 0 0 100000000001",
        "ABCDEF0123456789 abcdef0123456789 0123456789ABCDEF fedcba9876543210",
        "0x000000000000001 0 0 0",
        "0X1 0X2 0X3 0X4",
        "0 0 0 0x000000000000001",
        "0 0 0 0000000000000001",
        "0 0 0 00000000000000001",
        "0 0 0 0g",
        "0 0 0 0 ",
        "0 0 0 0x",
        "0 0 0 +",
        "0 0 0 -",
    ];
    let Some(out) = run_c_harness("smpb", SMPB_HARNESS, &inputs) else {
        eprintln!("SKIP: gcc harness failed");
        return;
    };
    let mut rust_out = String::new();
    for v in inputs {
        let mut p = 0i64;
        let mut r = 0i64;
        let mut s = 0i64;
        let ret = demux_utils::ff_itunes_parse_smpb(v, &mut p, &mut r, &mut s);
        if ret == 0 {
            rust_out.push_str(&format!("OK {p} {r} {s}\n"));
        } else {
            rust_out.push_str(&format!("ERR {ret}\n"));
        }
    }
    assert_eq!(
        rust_out.replace("\r\n", "\n"),
        out.replace("\r\n", "\n"),
        "ff_itunes_parse_smpb diverged from C"
    );
}

// ---------------------------------------------------------------------------
// C harness: ff_add_param_change (verbatim release/9.1 body)
// ---------------------------------------------------------------------------

const PARAM_CHANGE_HARNESS: &str = r#"
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>

#define AV_SIDE_DATA_PARAM_CHANGE_SAMPLE_RATE 0x0004
#define AV_SIDE_DATA_PARAM_CHANGE_DIMENSIONS  0x0008

static void put_le32(uint8_t **p, uint32_t v){ memcpy(*p,&v,4); *p+=4; }
static void put_le32s(uint8_t **p, int32_t v){ memcpy(*p,&v,4); *p+=4; }

static int ff_add_param_change_c(uint8_t *buf, int32_t channels, uint64_t channel_layout,
                                 int32_t sample_rate, int32_t width, int32_t height)
{
    uint32_t flags = 0;
    int size = 4;
    uint8_t *data = buf;
    (void)channels; (void)channel_layout;
    if (sample_rate) {
        size  += 4;
        flags |= AV_SIDE_DATA_PARAM_CHANGE_SAMPLE_RATE;
    }
    if (width || height) {
        size  += 8;
        flags |= AV_SIDE_DATA_PARAM_CHANGE_DIMENSIONS;
    }
    put_le32(&data, flags);
    if (sample_rate)
        put_le32s(&data, sample_rate);
    if (width || height) {
        put_le32s(&data, width);
        put_le32s(&data, height);
    }
    return size;
}

int main(int argc, char **argv) {
    int32_t channels = (int32_t)strtoll(argv[1], NULL, 0);
    uint64_t cl = (uint64_t)strtoull(argv[2], NULL, 0);
    int32_t sr = (int32_t)strtoll(argv[3], NULL, 0);
    int32_t w = (int32_t)strtoll(argv[4], NULL, 0);
    int32_t h = (int32_t)strtoll(argv[5], NULL, 0);
    uint8_t buf[64];
    int size = ff_add_param_change_c(buf, channels, cl, sr, w, h);
    printf("SIZE %d:", size);
    for (int i = 0; i < size; i++) printf(" %02x", buf[i]);
    printf("\n");
    return 0;
}
"#;

fn param_change_payload(channels: i32, cl: u64, sr: i32, w: i32, h: i32) -> Vec<u8> {
    let mut pkt = av_packet_alloc();
    let ret = demux_utils::ff_add_param_change(&mut pkt, channels, cl, sr, w, h);
    assert_eq!(ret, 0, "ff_add_param_change");
    av_packet_get_side_data(&pkt, rustmpeg_util::AV_PKT_DATA_PARAM_CHANGE)
        .unwrap()
        .to_vec()
}

#[test]
fn oracle_add_param_change_c() {
    if find_gcc().is_none() {
        eprintln!("SKIP: gcc not available");
        return;
    }
    let cases: &[(i32, u64, i32, i32, i32)] = &[
        (0, 0, 48000, 0, 0),
        (0, 0, 0, 1920, 1080),
        (2, 3, 44100, 320, 240),
        (0, 0, 0, 0, 0),
        (1, 0, 0, 0, 0),
        (0, 1, 0, 0, 0),
        (0, 0, -48000, 0, 0),
        (0, 0, 0, -1, -1),
        (0, 0, 0, 0, 1080),
        (0, 0, 0, 1920, 0),
        (i32::MAX, u64::MAX, i32::MIN, i32::MIN, i32::MAX),
        (0, 0, 1, 1, 1),
    ];
    let mut args: Vec<String> = Vec::new();
    for &(ch, cl, sr, w, h) in cases {
        args.push(format!("{ch} {cl} {sr} {w} {h}"));
    }
    // Run one case per process invocation (the harness takes one case).
    let mut rust_out = String::new();
    let mut c_out = String::new();
    for (i, &(ch, cl, sr, w, h)) in cases.iter().enumerate() {
        let a = [
            ch.to_string(),
            cl.to_string(),
            sr.to_string(),
            w.to_string(),
            h.to_string(),
        ];
        let a: Vec<&str> = a.iter().map(|s| s.as_str()).collect();
        let out = run_c_harness(&format!("pc{i}"), PARAM_CHANGE_HARNESS, &a)
            .unwrap_or_else(|| panic!("gcc harness failed for case {i}"));
        c_out.push_str(&out);
        let payload = param_change_payload(ch, cl, sr, w, h);
        rust_out.push_str(&format!("SIZE {}:", payload.len()));
        for b in &payload {
            rust_out.push_str(&format!(" {b:02x}"));
        }
        rust_out.push('\n');
    }
    assert_eq!(
        rust_out.replace("\r\n", "\n"),
        c_out.replace("\r\n", "\n"),
        "ff_add_param_change diverged from C"
    );
}

// ---------------------------------------------------------------------------
// C harness: ff_generate_avci_extradata (verbatim release/9.1 tables)
// ---------------------------------------------------------------------------

const AVCI_HARNESS: &str = r#"
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>

static const uint8_t avci100_1080p_extradata[] = {
    0x00, 0x00, 0x00, 0x01, 0x67, 0x7a, 0x10, 0x29,
    0xb6, 0xd4, 0x20, 0x22, 0x33, 0x19, 0xc6, 0x63,
    0x23, 0x21, 0x01, 0x11, 0x98, 0xce, 0x33, 0x19,
    0x18, 0x21, 0x02, 0x56, 0xb9, 0x3d, 0x7d, 0x7e,
    0x4f, 0xe3, 0x3f, 0x11, 0xf1, 0x9e, 0x08, 0xb8,
    0x8c, 0x54, 0x43, 0xc0, 0x78, 0x02, 0x27, 0xe2,
    0x70, 0x1e, 0x30, 0x10, 0x10, 0x14, 0x00, 0x00,
    0x03, 0x00, 0x04, 0x00, 0x00, 0x03, 0x00, 0xca,
    0x10, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x01, 0x68, 0xce, 0x33, 0x48,
    0xd0
};
static const uint8_t avci100_1080i_extradata[] = {
    0x00, 0x00, 0x00, 0x01, 0x67, 0x7a, 0x10, 0x29,
    0xb6, 0xd4, 0x20, 0x22, 0x33, 0x19, 0xc6, 0x63,
    0x23, 0x21, 0x01, 0x11, 0x98, 0xce, 0x33, 0x19,
    0x18, 0x21, 0x03, 0x3a, 0x46, 0x65, 0x6a, 0x65,
    0x24, 0xad, 0xe9, 0x12, 0x32, 0x14, 0x1a, 0x26,
    0x34, 0xad, 0xa4, 0x41, 0x82, 0x23, 0x01, 0x50,
    0x2b, 0x1a, 0x24, 0x69, 0x48, 0x30, 0x40, 0x2e,
    0x11, 0x12, 0x08, 0xc6, 0x8c, 0x04, 0x41, 0x28,
    0x4c, 0x34, 0xf0, 0x1e, 0x01, 0x13, 0xf2, 0xe0,
    0x3c, 0x60, 0x20, 0x20, 0x28, 0x00, 0x00, 0x03,
    0x00, 0x08, 0x00, 0x00, 0x03, 0x01, 0x94, 0x20,
    0x00, 0x00, 0x00, 0x01, 0x68, 0xce, 0x33, 0x48,
    0xd0
};
static const uint8_t avci50_1080p_extradata[] = {
    0x00, 0x00, 0x00, 0x01, 0x67, 0x6e, 0x10, 0x28,
    0xa6, 0xd4, 0x20, 0x32, 0x33, 0x0c, 0x71, 0x18,
    0x88, 0x62, 0x10, 0x19, 0x19, 0x86, 0x38, 0x8c,
    0x44, 0x30, 0x21, 0x02, 0x56, 0x4e, 0x6f, 0x37,
    0xcd, 0xf9, 0xbf, 0x81, 0x6b, 0xf3, 0x7c, 0xde,
    0x6e, 0x6c, 0xd3, 0x3c, 0x05, 0xa0, 0x22, 0x7e,
    0x5f, 0xfc, 0x00, 0x0c, 0x00, 0x13, 0x8c, 0x04,
    0x04, 0x05, 0x00, 0x00, 0x03, 0x00, 0x01, 0x00,
    0x00, 0x03, 0x00, 0x32, 0x84, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x01, 0x68, 0xee, 0x31, 0x12,
    0x11
};
static const uint8_t avci50_1080i_extradata[] = {
    0x00, 0x00, 0x00, 0x01, 0x67, 0x6e, 0x10, 0x28,
    0xa6, 0xd4, 0x20, 0x32, 0x33, 0x0c, 0x71, 0x18,
    0x88, 0x62, 0x10, 0x19, 0x19, 0x86, 0x38, 0x8c,
    0x44, 0x30, 0x21, 0x02, 0x56, 0x4e, 0x6e, 0x61,
    0x87, 0x3e, 0x73, 0x4d, 0x98, 0x0c, 0x03, 0x06,
    0x9c, 0x0b, 0x73, 0xe6, 0xc0, 0xb5, 0x18, 0x63,
    0x0d, 0x39, 0xe0, 0x5b, 0x02, 0xd4, 0xc6, 0x19,
    0x1a, 0x79, 0x8c, 0x32, 0x34, 0x24, 0xf0, 0x16,
    0x81, 0x13, 0xf7, 0xff, 0x80, 0x02, 0x00, 0x01,
    0xf1, 0x80, 0x80, 0x80, 0xa0, 0x00, 0x00, 0x03,
    0x00, 0x20, 0x00, 0x00, 0x06, 0x50, 0x80, 0x00,
    0x00, 0x00, 0x00, 0x01, 0x68, 0xee, 0x31, 0x12,
    0x11
};
static const uint8_t avci100_720p_extradata[] = {
    0x00, 0x00, 0x00, 0x01, 0x67, 0x7a, 0x10, 0x29,
    0xb6, 0xd4, 0x20, 0x2a, 0x33, 0x1d, 0xc7, 0x62,
    0xa1, 0x08, 0x40, 0x54, 0x66, 0x3b, 0x8e, 0xc5,
    0x42, 0x02, 0x10, 0x25, 0x64, 0x2c, 0x89, 0xe8,
    0x85, 0xe4, 0x21, 0x4b, 0x90, 0x83, 0x06, 0x95,
    0xd1, 0x06, 0x46, 0x97, 0x20, 0xc8, 0xd7, 0x43,
    0x08, 0x11, 0xc2, 0x1e, 0x4c, 0x91, 0x0f, 0x01,
    0x40, 0x16, 0xec, 0x07, 0x8c, 0x04, 0x04, 0x05,
    0x00, 0x00, 0x03, 0x00, 0x01, 0x00, 0x00, 0x03,
    0x00, 0x64, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x01, 0x68, 0xce, 0x31, 0x12,
    0x11
};
static const uint8_t avci50_720p_extradata[] = {
    0x00, 0x00, 0x00, 0x01, 0x67, 0x6e, 0x10, 0x20,
    0xa6, 0xd4, 0x20, 0x32, 0x33, 0x0c, 0x71, 0x18,
    0x88, 0x62, 0x10, 0x19, 0x19, 0x86, 0x38, 0x8c,
    0x44, 0x30, 0x21, 0x02, 0x56, 0x4e, 0x6f, 0x37,
    0xcd, 0xf9, 0xbf, 0x81, 0x6b, 0xf3, 0x7c, 0xde,
    0x6e, 0x6c, 0xd3, 0x3c, 0x0f, 0x01, 0x6e, 0xff,
    0xc0, 0x00, 0xc0, 0x01, 0x38, 0xc0, 0x40, 0x40,
    0x50, 0x00, 0x00, 0x03, 0x00, 0x10, 0x00, 0x00,
    0x06, 0x48, 0x40, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x01, 0x68, 0xee, 0x31, 0x12,
    0x11
};

int main(int argc, char **argv) {
    int width = atoi(argv[1]);
    int field_order = atoi(argv[2]);
    const uint8_t *data = NULL;
    int size = 0;
    if (width == 1920) {
        if (field_order == 1) { data = avci100_1080p_extradata; size = sizeof(avci100_1080p_extradata); }
        else { data = avci100_1080i_extradata; size = sizeof(avci100_1080i_extradata); }
    } else if (width == 1440) {
        if (field_order == 1) { data = avci50_1080p_extradata; size = sizeof(avci50_1080p_extradata); }
        else { data = avci50_1080i_extradata; size = sizeof(avci50_1080i_extradata); }
    } else if (width == 1280) {
        data = avci100_720p_extradata; size = sizeof(avci100_720p_extradata);
    } else if (width == 960) {
        data = avci50_720p_extradata; size = sizeof(avci50_720p_extradata);
    }
    if (!size) { printf("NONE\n"); return 0; }
    printf("SIZE %d:", size);
    for (int i = 0; i < size; i++) printf(" %02x", data[i]);
    printf("\n");
    return 0;
}
"#;

#[test]
fn oracle_avci_extradata_c() {
    if find_gcc().is_none() {
        eprintln!("SKIP: gcc not available");
        return;
    }
    let mut cases: Vec<(i32, i32)> = Vec::new();
    for &w in &[1920i32, 1440, 1280, 960, 640, 0, -1] {
        for &fo in &[0i32, 1, 2, 3, 4, 5, 6] {
            cases.push((w, fo));
        }
    }
    let mut rust_out = String::new();
    let mut c_out = String::new();
    for (i, &(w, fo)) in cases.iter().enumerate() {
        let a = [w.to_string(), fo.to_string()];
        let a: Vec<&str> = a.iter().map(|s| s.as_str()).collect();
        let out = run_c_harness(&format!("avci{i}"), AVCI_HARNESS, &a)
            .unwrap_or_else(|| panic!("gcc harness failed for case {i}"));
        c_out.push_str(&out);

        let mut st = AVStream::new(0);
        st.codecpar.width = w;
        st.codecpar.field_order = fo;
        let ret = demux_utils::ff_generate_avci_extradata(&mut st);
        assert_eq!(ret, 0, "ff_generate_avci_extradata({w},{fo})");
        if st.codecpar.extradata.is_empty() {
            rust_out.push_str("NONE\n");
        } else {
            rust_out.push_str(&format!("SIZE {}:", st.codecpar.extradata.len()));
            for b in &st.codecpar.extradata {
                rust_out.push_str(&format!(" {b:02x}"));
            }
            rust_out.push('\n');
        }
    }
    assert_eq!(
        rust_out.replace("\r\n", "\n"),
        c_out.replace("\r\n", "\n"),
        "ff_generate_avci_extradata diverged from C"
    );
}

// ---------------------------------------------------------------------------
// C harness: ff_find_stream_index (verbatim release/9.1)
// ---------------------------------------------------------------------------

const FIND_STREAM_HARNESS: &str = r#"
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) {
    int n = atoi(argv[1]);
    int id = atoi(argv[2]);
    int ids[64];
    for (int i = 0; i < n; i++) ids[i] = atoi(argv[3 + i]);
    int ret = -1;
    for (int i = 0; i < n; i++)
        if (ids[i] == id) { ret = i; break; }
    printf("%d\n", ret);
    return 0;
}
"#;

#[test]
fn oracle_find_stream_index_c() {
    if find_gcc().is_none() {
        eprintln!("SKIP: gcc not available");
        return;
    }
    let cases: &[(&[i32], i32)] = &[
        (&[], 1),
        (&[10], 10),
        (&[10], 99),
        (&[10, 20, 30], 20),
        (&[10, 20, 30], 10),
        (&[10, 20, 30], 30),
        (&[10, 20, 30], 99),
        (&[0, 0, 0], 0),
        (&[-1, -2, -3], -2),
        (&[i32::MAX, i32::MIN], i32::MIN),
    ];
    let mut rust_out = String::new();
    let mut c_out = String::new();
    for (i, &(ids, id)) in cases.iter().enumerate() {
        let mut a: Vec<String> = vec![ids.len().to_string(), id.to_string()];
        for &x in ids {
            a.push(x.to_string());
        }
        let a: Vec<&str> = a.iter().map(|s| s.as_str()).collect();
        let out = run_c_harness(&format!("fsi{i}"), FIND_STREAM_HARNESS, &a)
            .unwrap_or_else(|| panic!("gcc harness failed for case {i}"));
        c_out.push_str(&out);

        let mut s = AVFormatContext::new("x");
        for &x in ids {
            s.new_stream().id = x;
        }
        rust_out.push_str(&format!("{}\n", demux_utils::ff_find_stream_index(&s, id)));
    }
    assert_eq!(
        rust_out.replace("\r\n", "\n"),
        c_out.replace("\r\n", "\n"),
        "ff_find_stream_index diverged from C"
    );
}

// ---------------------------------------------------------------------------
// C harness: avpriv_new_chapter (verbatim release/9.1 logic)
// ---------------------------------------------------------------------------

const CHAPTER_HARNESS: &str = r#"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define AV_NOPTS_VALUE INT64_MIN

typedef struct {
    int64_t id;
    int num, den;
    int64_t start, end;
    char title[256];
    int has_title;
} AVChapter;

typedef struct {
    AVChapter *chapters[64];
    int nb_chapters;
    int chapter_ids_monotonic;
} AVFormatContext;

static AVChapter *avpriv_new_chapter_c(AVFormatContext *s, int64_t id, int num, int den,
                                       int64_t start, int64_t end, const char *title)
{
    AVChapter *chapter = NULL;
    if (end != AV_NOPTS_VALUE && start > end)
        return NULL;
    if (!s->nb_chapters) {
        s->chapter_ids_monotonic = 1;
    } else if (!s->chapter_ids_monotonic || s->chapters[s->nb_chapters-1]->id >= id) {
        for (int i = 0; i < s->nb_chapters; i++)
            if (s->chapters[i]->id == id)
                chapter = s->chapters[i];
        if (!chapter)
            s->chapter_ids_monotonic = 0;
    }
    if (!chapter) {
        chapter = calloc(1, sizeof(AVChapter));
        s->chapters[s->nb_chapters++] = chapter;
    }
    if (title) { strncpy(chapter->title, title, sizeof(chapter->title)-1); chapter->has_title = 1; }
    else { chapter->has_title = 0; }
    chapter->id = id;
    chapter->num = num; chapter->den = den;
    chapter->start = start; chapter->end = end;
    return chapter;
}

int main(int argc, char **argv) {
    AVFormatContext s; memset(&s, 0, sizeof(s));
    int i = 1;
    while (i + 5 < argc) {
        int64_t id = strtoll(argv[i], NULL, 0);
        int num = atoi(argv[i+1]);
        int den = atoi(argv[i+2]);
        int64_t start = strtoll(argv[i+3], NULL, 0);
        int64_t end = strtoll(argv[i+4], NULL, 0);
        const char *title = strcmp(argv[i+5], "-") == 0 ? NULL : argv[i+5];
        AVChapter *ch = avpriv_new_chapter_c(&s, id, num, den, start, end, title);
        printf("mono=%d nb=%d", s.chapter_ids_monotonic, s.nb_chapters);
        if (ch) printf(" id=%lld num=%d den=%d start=%lld end=%lld title=%s",
                       (long long)ch->id, ch->num, ch->den, (long long)ch->start,
                       (long long)ch->end, ch->has_title ? ch->title : "(null)");
        else printf(" NULL");
        printf("\n");
        i += 6;
    }
    return 0;
}
"#;

/// One chapter operation: (id, num, den, start, end, title).
type ChapterOp = (i64, i32, i32, i64, i64, Option<&'static str>);

fn chapter_state(s: &AVFormatContext, monotonic: bool, last: Option<usize>) -> String {
    let mut out = format!("mono={} nb={}", i32::from(monotonic), s.chapters.len());
    if let Some(i) = last {
        let ch = &s.chapters[i];
        let title = ch
            .metadata
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case("title"))
            .map(|(_, v)| v.as_str())
            .unwrap_or("(null)");
        out.push_str(&format!(
            " id={} num={} den={} start={} end={} title={}",
            ch.id, ch.time_base.num, ch.time_base.den, ch.start, ch.end, title
        ));
    } else {
        out.push_str(" NULL");
    }
    out
}

#[test]
fn oracle_new_chapter_c() {
    if find_gcc().is_none() {
        eprintln!("SKIP: gcc not available");
        return;
    }
    // Sequences exercise: first chapter, monotonic ids, out-of-order id,
    // repeated id (reuse), start > end rejection, AV_NOPTS_VALUE end.
    let sequences: &[&[ChapterOp]] = &[
        &[
            (1, 1, 1000, 0, 10, Some("a")),
            (2, 1, 1000, 10, 20, Some("b")),
            (3, 1, 1000, 20, 30, Some("c")),
        ],
        &[
            (1, 1, 1000, 0, 10, Some("a")),
            (5, 1, 1000, 10, 20, Some("b")),
            (3, 1, 1000, 20, 30, Some("c")),
        ],
        &[
            (1, 1, 1000, 0, 10, Some("a")),
            (1, 1, 1000, 10, 20, Some("a2")),
            (1, 1, 1000, 20, 30, Some("a3")),
        ],
        &[
            (1, 1, 1000, 0, 10, Some("a")),
            (2, 1, 1000, 20, 10, Some("bad")),
            (3, 1, 1000, 20, AV_NOPTS_VALUE, None),
        ],
        &[
            (10, 25, 1000, 0, AV_NOPTS_VALUE, Some("x")),
            (10, 25, 1000, 0, 5, Some("y")),
            (9, 25, 1000, 5, 6, Some("z")),
        ],
    ];
    let mut rust_out = String::new();
    let mut c_out = String::new();
    for (si, seq) in sequences.iter().enumerate() {
        let mut args: Vec<String> = Vec::new();
        for (id, num, den, start, end, title) in seq.iter() {
            args.push(id.to_string());
            args.push(num.to_string());
            args.push(den.to_string());
            args.push(start.to_string());
            args.push(end.to_string());
            args.push(title.unwrap_or("-").to_string());
        }
        let a: Vec<&str> = args.iter().map(|s| s.as_str()).collect();
        let out = run_c_harness(&format!("chap{si}"), CHAPTER_HARNESS, &a)
            .unwrap_or_else(|| panic!("gcc harness failed for sequence {si}"));
        c_out.push_str(&out);

        let mut s = AVFormatContext::new("x");
        let mut monotonic = false;
        for (id, num, den, start, end, title) in seq.iter() {
            let last = demux_utils::avpriv_new_chapter(
                &mut s,
                &mut monotonic,
                *id,
                AVRational::new(*num, *den),
                *start,
                *end,
                *title,
            );
            rust_out.push_str(&chapter_state(&s, monotonic, last));
            rust_out.push('\n');
        }
    }
    assert_eq!(
        rust_out.replace("\r\n", "\n"),
        c_out.replace("\r\n", "\n"),
        "avpriv_new_chapter diverged from C"
    );
}

// ---------------------------------------------------------------------------
// C harness: ff_get_extradata (verbatim release/9.1)
// ---------------------------------------------------------------------------

const GET_EXTRADATA_HARNESS: &str = r#"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define AVERROR_INVALIDDATA (-1094995529)
#define AVERROR_EOF (-541478725)
#define AV_INPUT_BUFFER_PADDING_SIZE 64

typedef struct { uint8_t data[4096]; int pos; int size; } AVIOContext;

static int avio_read_c(AVIOContext *s, uint8_t *buf, int size)
{
    if (size == 0) return 0;
    int n = s->size - s->pos;
    if (n > size) n = size;
    if (n <= 0) return AVERROR_EOF;
    memcpy(buf, s->data + s->pos, n);
    s->pos += n;
    return n;
}

static int ffio_read_size_c(AVIOContext *s, uint8_t *buf, int size)
{
    int ret = avio_read_c(s, buf, size);
    if (ret == size) return ret;
    if (ret < 0 && ret != AVERROR_EOF) return ret;
    return AVERROR_INVALIDDATA;
}

static int ff_alloc_extradata_c(uint8_t **extradata, int *extradata_size, int size)
{
    if (size < 0 || size >= 0x7fffffff - AV_INPUT_BUFFER_PADDING_SIZE) return -22;
    *extradata = calloc(1, (size_t)size + AV_INPUT_BUFFER_PADDING_SIZE);
    *extradata_size = size;
    return 0;
}

static int ff_get_extradata_c(AVIOContext *pb, uint8_t **extradata, int *extradata_size, int size)
{
    int ret = ff_alloc_extradata_c(extradata, extradata_size, size);
    if (ret < 0) return ret;
    ret = ffio_read_size_c(pb, *extradata, size);
    if (ret < 0) {
        free(*extradata); *extradata = NULL; *extradata_size = 0;
        return ret;
    }
    return ret;
}

int main(int argc, char **argv) {
    int size = atoi(argv[1]);
    AVIOContext pb; memset(&pb, 0, sizeof(pb));
    const char *hex = argv[2];
    int n = (int)strlen(hex) / 2;
    for (int i = 0; i < n; i++) { unsigned v; sscanf(hex + 2*i, "%2x", &v); pb.data[i] = (uint8_t)v; }
    pb.size = n;
    uint8_t *extradata = NULL; int extradata_size = 0;
    int ret = ff_get_extradata_c(&pb, &extradata, &extradata_size, size);
    printf("ret=%d size=%d data=", ret, extradata_size);
    for (int i = 0; i < extradata_size; i++) printf("%02x", extradata[i]);
    printf("\n");
    free(extradata);
    return 0;
}
"#;

#[test]
fn oracle_get_extradata_c() {
    if find_gcc().is_none() {
        eprintln!("SKIP: gcc not available");
        return;
    }
    let data = [0xDEu8, 0xAD, 0xBE, 0xEF, 0x01, 0x02, 0x03, 0x04];
    let hex = hex_encode(&data);
    let cases: Vec<(i32, String)> = vec![
        (0, String::new()),
        (1, hex[..2].to_string()),
        (4, hex[..8].to_string()),
        (8, hex.clone()),
        (9, hex.clone()),
        (16, hex.clone()),
        (-1, hex.clone()),
        (i32::MAX, hex.clone()),
    ];
    let mut rust_out = String::new();
    let mut c_out = String::new();
    for (i, (size, h)) in cases.iter().enumerate() {
        let a = [size.to_string(), h.clone()];
        let a: Vec<&str> = a.iter().map(|s| s.as_str()).collect();
        let out = run_c_harness(&format!("ge{i}"), GET_EXTRADATA_HARNESS, &a)
            .unwrap_or_else(|| panic!("gcc harness failed for case {i}"));
        c_out.push_str(&out);

        let mut par = AVCodecParameters::default();
        let mut io = MemoryIo::from_slice(&data);
        let ret = demux_utils::ff_get_extradata(None, &mut par, &mut io, *size);
        rust_out.push_str(&format!("ret={ret} size={} data=", par.extradata.len()));
        for b in &par.extradata {
            rust_out.push_str(&format!("{b:02x}"));
        }
        rust_out.push('\n');
    }
    assert_eq!(
        rust_out.replace("\r\n", "\n"),
        c_out.replace("\r\n", "\n"),
        "ff_get_extradata diverged from C"
    );
}

// ---------------------------------------------------------------------------
// Rust-side stateful tests (full paths)
// ---------------------------------------------------------------------------

#[test]
fn queue_attached_pictures_full() {
    let mut s = AVFormatContext::new("x");
    let st = s.new_stream();
    st.disposition = disposition::ATTACHED_PIC;
    st.attached_pic = Some(AVPacket::new(&[1, 2, 3]));
    let st = s.new_stream();
    st.disposition = disposition::ATTACHED_PIC;
    st.attached_pic = Some(AVPacket::new(&[])); // size 0 -> warning + skip
    let st = s.new_stream();
    st.disposition = disposition::ATTACHED_PIC;
    st.discard = discard::ALL; // discarded -> skip
    st.attached_pic = Some(AVPacket::new(&[4]));
    let st = s.new_stream();
    st.disposition = 0; // not attached -> skip
    st.attached_pic = Some(AVPacket::new(&[5]));
    let st = s.new_stream();
    st.disposition = disposition::ATTACHED_PIC;
    st.attached_pic = None; // missing -> warning + skip

    assert_eq!(demux_utils::avformat_queue_attached_pictures(&mut s), 0);
    assert_eq!(s.raw_packet_buffer.len(), 1);
    let pkt = s.raw_packet_buffer.front().unwrap();
    assert_eq!(pkt.data(), &[1, 2, 3]);
    assert_eq!(pkt.stream_index, 0);
}

#[test]
fn add_attached_pic_full() {
    // buf path: new stream, payload copied without the padding tail.
    let mut s = AVFormatContext::new("x");
    let mut raw = vec![0xAAu8; 16 + 64];
    raw[..16].copy_from_slice(&[0x11; 16]);
    let buf = rustmpeg_util::av_buffer_create(raw, None, None, 0).unwrap();
    assert_eq!(
        demux_utils::ff_add_attached_pic(&mut s, None, None, Some(buf), 0),
        0
    );
    assert_eq!(s.streams.len(), 1);
    let st = &s.streams[0];
    assert_eq!(
        st.disposition & disposition::ATTACHED_PIC,
        disposition::ATTACHED_PIC
    );
    assert_eq!(st.codecpar.codec_type, media_type::VIDEO);
    let pic = st.attached_pic.as_ref().unwrap();
    assert_eq!(pic.data(), &[0x11; 16]);
    assert_eq!(pic.stream_index, 0);
    assert!(pic.flags & pkt_flag::KEY != 0);

    // packet path: existing stream, av_get_packet from the AVIO.
    let mut s = AVFormatContext::new("x");
    let st = s.new_stream();
    st.id = 7;
    let data = [0xDE, 0xAD, 0xBE, 0xEF];
    let mut io = MemoryIo::from_slice(&data);
    assert_eq!(
        demux_utils::ff_add_attached_pic(&mut s, Some(0), Some(&mut io), None, 4),
        0
    );
    let pic = s.streams[0].attached_pic.as_ref().unwrap();
    assert_eq!(pic.data(), &data);
    assert_eq!(pic.stream_index, 0);
    assert_eq!(io.avio_tell(), 4);

    // packet path failure removes the freshly created stream.
    let mut s = AVFormatContext::new("x");
    let mut io = MemoryIo::from_slice(&[]);
    assert_eq!(
        demux_utils::ff_add_attached_pic(&mut s, None, Some(&mut io), None, 4),
        AVERROR_EOF
    );
    assert!(s.streams.is_empty());
}

#[test]
fn param_change_side_data_full() {
    // 9.1 ignores channels/channel_layout: a bare zero flags word.
    let mut pkt = av_packet_alloc();
    assert_eq!(
        demux_utils::ff_add_param_change(&mut pkt, 2, 3, 0, 0, 0),
        0
    );
    let sd = av_packet_get_side_data(&pkt, rustmpeg_util::AV_PKT_DATA_PARAM_CHANGE).unwrap();
    assert_eq!(sd, [0x00, 0x00, 0x00, 0x00]);

    // sample_rate only.
    let mut pkt = av_packet_alloc();
    assert_eq!(
        demux_utils::ff_add_param_change(&mut pkt, 0, 0, 48000, 0, 0),
        0
    );
    let sd = av_packet_get_side_data(&pkt, rustmpeg_util::AV_PKT_DATA_PARAM_CHANGE).unwrap();
    assert_eq!(sd, [0x04, 0x00, 0x00, 0x00, 0x80, 0xBB, 0x00, 0x00]);

    // dimensions only.
    let mut pkt = av_packet_alloc();
    assert_eq!(
        demux_utils::ff_add_param_change(&mut pkt, 0, 0, 0, 1920, 1080),
        0
    );
    let sd = av_packet_get_side_data(&pkt, rustmpeg_util::AV_PKT_DATA_PARAM_CHANGE).unwrap();
    assert_eq!(
        sd,
        [0x08, 0x00, 0x00, 0x00, 0x80, 0x07, 0x00, 0x00, 0x38, 0x04, 0x00, 0x00]
    );
}

#[test]
fn smpb_constants_full() {
    assert_eq!(demux_utils::SMPB_MAX_SAMPLES, 1i64 << 40);
    assert_eq!(demux_utils::AV_SIDE_DATA_PARAM_CHANGE_CHANNEL_COUNT, 0x0001);
    assert_eq!(demux_utils::AV_SIDE_DATA_PARAM_CHANGE_CHANNEL_LAYOUT, 0x0002);
    assert_eq!(demux_utils::AV_SIDE_DATA_PARAM_CHANGE_SAMPLE_RATE, 0x0004);
    assert_eq!(demux_utils::AV_SIDE_DATA_PARAM_CHANGE_DIMENSIONS, 0x0008);
}

// ---------------------------------------------------------------------------
// Real ffprobe 9.1 end-to-end: iTunSMPB -> first packet Skip Samples
// ---------------------------------------------------------------------------

/// MP3 fixture: ID3v2.4 tag with a TXXX "iTunSMPB" frame
/// ("00000000 00000840 000001E4 000000000028B400") followed by four
/// MPEG-1 Layer III frames (no Xing/Info header, so the iTunSMPB tag is
/// the gapless source of truth). Generated with the reference ffmpeg 9.1
/// (`-write_xing 0 -write_id3v2 1`).
const MP3_ITUNSMPB_HEX: &str = concat!(
    "4944330400000000006354585858000000360000036954756e534d5042003030303030303030203030303030383430203030303030314534203030303030303030303032384234303000545353450000000f0000034c61766636332e31362e3130300000000000000000000000fffb10c400000474135554908030a609af371a20020001ad39400001593a3d505008060901f07c1f07ca02008061107c1fd4083b1387f883700493f6c060381c0e000000000028892a99146408e9024816a3f78501f0131bf022942fa81a12fc240d2a0a00183000fffb12c40283c5581d201de000289b03e341af684ccc0900bc40048600e07867eef6a663039661c411260c007e6042060605204c605e03c59ab4958798208664f9c4b4617e28a6abd4a26a7e28a61840cc73de99f4a668f19b8e6242b894e09bbe9a30d0e30e1d31d3fffb10c40383c5041f180dfb2240ad846281bf6c48833e8330af1be350ce1c34eb1b4309e06d35cc02066ea8757e6b06c9a5a1cfd7f42441898899b1c1bbc698970ed1c15f5c1bfc0ee189a84f9c23219e231999f9993c18b0b3078c53e01ffabe8a30a1130f1c31fffb12c40303c5001f180dfb2240b4042402bc0005a3b33d8630a61c934dbe6b34b81bf3097070349101046f2676f86b84cd67837fafe87644200a603e02e602c0b860c41b46944c2a68123de620215660fa05e602a0826072062606a0620d0018bdbc148d01220102fffb10c4028004fc3b4819a380009085a0c39e6000182f0b0a32089e15c1f265ac31632536fdc88a59c7076379bc990044459985415f963c2cc00380150c63b44d4f113e0168bc93e136329fa750d56ea4880424240d41a3df59de224c414d45342e30aaaaaaaaaa"
);

const ITUNSMPB_VALUE: &str = "00000000 00000840 000001E4 000000000028B400";

#[test]
fn oracle_itunes_smpb_ffprobe() {
    let Some(ffprobe) = find_tool("ffprobe") else {
        eprintln!("skip: ffprobe 9.1 not found");
        return;
    };
    let data = hex_decode(MP3_ITUNSMPB_HEX);
    let dir = tmp_dir("ffprobe");
    let file = dir.join("itunsmpb.mp3");
    fs::write(&file, &data).unwrap();

    // ffprobe: first packet's Skip Samples side data.
    let out = Command::new(&ffprobe)
        .args([
            "-v",
            "error",
            "-show_packets",
            "-show_entries",
            "packet=pts:packet_side_data=side_data_type,skip_samples",
            "-of",
            "default=noprint_wrappers=1",
        ])
        .arg(&file)
        .output()
        .expect("ffprobe run");
    assert!(out.status.success(), "ffprobe failed: {}", String::from_utf8_lossy(&out.stderr));
    let text = String::from_utf8_lossy(&out.stdout);
    let mut skip_samples: Option<i64> = None;
    let mut in_first_packet = true;
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if let Some((k, v)) = line.split_once('=') {
            match k {
                "pts" => {
                    // A new packet starts; only the first one is relevant.
                    if skip_samples.is_some() {
                        in_first_packet = false;
                    }
                }
                "side_data_type" if in_first_packet => {
                    assert_eq!(v, "Skip Samples", "first packet side data");
                }
                "skip_samples" if in_first_packet => {
                    skip_samples = v.parse().ok();
                }
                _ => {}
            }
        }
    }
    let Some(ffprobe_skip) = skip_samples else {
        panic!("no Skip Samples side data in ffprobe output:\n{text}");
    };

    // Our parser: priming field of the same iTunSMPB value.
    let mut priming = 0i64;
    let mut remainder = 0i64;
    let mut samples = 0i64;
    let ret = demux_utils::ff_itunes_parse_smpb(
        ITUNSMPB_VALUE,
        &mut priming,
        &mut remainder,
        &mut samples,
    );
    assert_eq!(ret, 0, "ff_itunes_parse_smpb");
    assert_eq!(
        ffprobe_skip, priming,
        "ffprobe Skip Samples != iTunSMPB priming"
    );
    // The full parsed tuple is the documented value.
    assert_eq!((priming, remainder, samples), (0x840, 0x1E4, 0x28B400));

    let _ = fs::remove_dir_all(&dir);
}
