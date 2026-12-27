//! DNxHD / DNxHR encoder oracle tests.
//!
//! Fixtures under `tests/dnxhdenc/` were produced once with system ffmpeg 9.1
//! (`-cpuflags 0 -threads 1`, scalar C paths). Each fixture stores the
//! encoder parameters and the expected encoded packet, hex-encoded. The six
//! small (256x120) fixtures additionally embed the raw input frame; the four
//! large legacy/interlaced fixtures regenerate the input deterministically
//! with [`gen_input`] (a gradient + checkerboard), keeping the fixtures small.
//! The test feeds the input to [`rustmpeg_codecs_video::dnxhdenc::DnxhdEncoder`]
//! and compares the packet byte-for-byte.
//!
//! A second test re-runs system `ffmpeg` (walking `PATH`, skipping any build
//! whose `-version` mentions "rustmpeg") to regenerate the reference from the
//! same input, so the fixtures cannot silently drift from upstream.
//!
//! Coverage:
//! * all five DNxHR profiles (`dnxhr_lb/sq/hq/hqx/444`) at 256x120,
//! * `yuv422p`, `yuv422p10le`, `yuv444p10le`, `gbrp10le`,
//! * legacy `-profile:v dnxhd` bitrate-selected CIDs (1252/1250/1242/1241),
//! * interlaced (`-flags +ildct+ilme`) two-field coding units.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_DNXHD;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Encoder;
use rustmpeg_codecs_video::dnxhdenc::DnxhdEncoder;
use rustmpeg_util::pixfmt::{
    AV_PIX_FMT_GBRP10LE, AV_PIX_FMT_YUV422P, AV_PIX_FMT_YUV422P10LE, AV_PIX_FMT_YUV444P10LE,
};
use rustmpeg_util::{AVBuffer, AVFrame, AVRational};
use std::process::Command;

/// `tests/dnxhdenc/` cases: (name, w, h, pix_fmt, profile, bit_rate, interlaced).
const CASES: &[(&str, i32, i32, i32, i32, i64, bool)] = &[
    ("lb_256x120", 256, 120, AV_PIX_FMT_YUV422P, 1, 1_000_000, false),
    ("sq_256x120", 256, 120, AV_PIX_FMT_YUV422P, 2, 1_000_000, false),
    ("hq_256x120", 256, 120, AV_PIX_FMT_YUV422P, 3, 1_000_000, false),
    ("hqx_256x120", 256, 120, AV_PIX_FMT_YUV422P10LE, 4, 1_000_000, false),
    ("444_256x120", 256, 120, AV_PIX_FMT_YUV444P10LE, 5, 1_000_000, false),
    ("gbr_256x120", 256, 120, AV_PIX_FMT_GBRP10LE, 5, 1_000_000, false),
    ("legacy_1252", 1280, 720, AV_PIX_FMT_YUV422P, 0, 60_000_000, false),
    ("legacy_1250", 1280, 720, AV_PIX_FMT_YUV422P10LE, 0, 90_000_000, false),
    ("legacy_1242_i", 1920, 1080, AV_PIX_FMT_YUV422P, 0, 145_000_000, true),
    ("legacy_1241_i", 1920, 1080, AV_PIX_FMT_YUV422P10LE, 0, 185_000_000, true),
];

fn unhex(s: &str) -> Vec<u8> {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len() / 2);
    let mut i = 0;
    while i + 1 < b.len() {
        let hi = (b[i] as char).to_digit(16).unwrap() as u8;
        let lo = (b[i + 1] as char).to_digit(16).unwrap() as u8;
        out.push((hi << 4) | lo);
        i += 2;
    }
    out
}

fn read_fixture(name: &str) -> Vec<(String, String)> {
    let path = format!(
        "{}/tests/dnxhdenc/{name}.hex",
        env!("CARGO_MANIFEST_DIR")
    );
    let txt = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    txt.lines()
        .map(|line| {
            let mut it = line.splitn(2, ' ');
            let k = it.next().unwrap().to_string();
            let v = it.next().unwrap_or("").to_string();
            (k, v)
        })
        .collect()
}

struct Case {
    name: String,
    w: i32,
    h: i32,
    pix_fmt: i32,
    profile: i32,
    bit_rate: i64,
    interlaced: bool,
    input: Vec<u8>,
    expected: Vec<u8>,
}

/// Deterministic input pattern (gradient + checkerboard), 8- or 10-bit.
///
/// Must stay in sync with the fixture generator: for every plane `pi`,
/// pixel `(x, y)`:
/// ```text
/// t = x*7 + y*13 + pi*31
/// v = (t + (x/8)*17 + (y/8)*23 + ((x ^ y) & 0x3F)) & (2^bits - 1)
/// ```
fn gen_input(c: &Case) -> Vec<u8> {
    let geom = plane_geom(c);
    let bps = bytes_per_sample(c);
    let mask = if bps == 1 { 0xFFusize } else { 0x3FF };
    let mut out = Vec::new();
    for (pi, &(pw, ph)) in geom.iter().enumerate() {
        for y in 0..ph {
            for x in 0..pw {
                let t = x * 7 + y * 13 + pi * 31;
                let v = (t + (x / 8) * 17 + (y / 8) * 23 + ((x ^ y) & 0x3F)) & mask;
                if bps == 1 {
                    out.push(v as u8);
                } else {
                    out.extend_from_slice(&(v as u16).to_le_bytes());
                }
            }
        }
    }
    out
}

fn load(name: &str) -> Case {
    let mut c = Case {
        name: name.to_string(),
        w: 0,
        h: 0,
        pix_fmt: 0,
        profile: 0,
        bit_rate: 0,
        interlaced: false,
        input: Vec::new(),
        expected: Vec::new(),
    };
    let mut have_input = false;
    for (k, v) in read_fixture(name) {
        match k.as_str() {
            "w" => c.w = v.parse().unwrap(),
            "h" => c.h = v.parse().unwrap(),
            "pix_fmt" => c.pix_fmt = v.parse().unwrap(),
            "profile" => c.profile = v.parse().unwrap(),
            "bit_rate" => c.bit_rate = v.parse().unwrap(),
            "interlaced" => c.interlaced = v == "1",
            "in" => {
                c.input = unhex(&v);
                have_input = true;
            }
            "ref" => c.expected = unhex(&v),
            _ => {}
        }
    }
    if !have_input {
        c.input = gen_input(&c);
    }
    assert!(
        c.w > 0 && !c.input.is_empty() && !c.expected.is_empty(),
        "{name}: bad fixture"
    );
    c
}

/// Plane geometry: (plane width, plane height, bytes per sample).
fn plane_geom(c: &Case) -> [(usize, usize); 3] {
    let w = c.w as usize;
    let h = c.h as usize;
    match c.pix_fmt {
        AV_PIX_FMT_YUV422P | AV_PIX_FMT_YUV422P10LE => [(w, h), (w / 2, h), (w / 2, h)],
        AV_PIX_FMT_YUV444P10LE | AV_PIX_FMT_GBRP10LE => [(w, h), (w, h), (w, h)],
        _ => panic!("bad pix_fmt {}", c.pix_fmt),
    }
}

fn bytes_per_sample(c: &Case) -> usize {
    if c.pix_fmt == AV_PIX_FMT_YUV422P {
        1
    } else {
        2
    }
}

/// Build an `AVFrame` from the raw fixture input (planes concatenated).
fn build_frame(c: &Case) -> AVFrame {
    let geom = plane_geom(c);
    let bps = bytes_per_sample(c);
    let mut off = 0usize;
    let mut f = AVFrame::new();
    f.format = c.pix_fmt;
    f.width = c.w;
    f.height = c.h;
    for i in 0..3 {
        let (pw, ph) = geom[i];
        let len = pw * ph * bps;
        let slice = &c.input[off..off + len];
        off += len;
        f.buf[i] = Some(AVBuffer::from_bytes(slice));
        f.linesize[i] = (pw * bps) as i32;
    }
    f.pts = 0;
    f.time_base = AVRational::new(1, 25);
    f
}

fn encode(c: &Case) -> Vec<u8> {
    let mut par = AVCodecParameters::new(
        rustmpeg_codec_core::codec_id::AVMEDIA_TYPE_VIDEO,
        AV_CODEC_ID_DNXHD,
    );
    par.width = c.w;
    par.height = c.h;
    par.format = c.pix_fmt;
    par.profile = c.profile;
    par.bit_rate = c.bit_rate;
    let mut enc = DnxhdEncoder::new().with_interlaced_dct(c.interlaced);
    enc.open(&par).unwrap_or_else(|e| panic!("{}: open failed {e}", c.name));
    let frame = build_frame(c);
    enc.send_frame(Some(&frame))
        .unwrap_or_else(|e| panic!("{}: send_frame failed {e}", c.name));
    let pkt = enc
        .receive_packet()
        .unwrap_or_else(|e| panic!("{}: receive_packet failed {e}", c.name));
    assert!(pkt.is_key(), "{}: packet not marked key", c.name);
    pkt.data().to_vec()
}

fn first_diff(a: &[u8], b: &[u8]) -> Option<usize> {
    a.iter().zip(b.iter()).position(|(x, y)| x != y)
}

#[test]
fn oracle_embedded() {
    for (name, ..) in CASES {
        let c = load(name);
        let got = encode(&c);
        assert_eq!(
            got.len(),
            c.expected.len(),
            "{}: packet size ours={} expect={}",
            c.name,
            got.len(),
            c.expected.len()
        );
        if let Some(fd) = first_diff(&got, &c.expected) {
            let lo = fd.saturating_sub(8);
            let hi = (fd + 16).min(got.len());
            panic!(
                "{}: mismatch at {fd}\n  ours: {}\n  expect: {}",
                c.name,
                got[lo..hi].iter().map(|x| format!("{x:02x}")).collect::<String>(),
                c.expected[lo..hi].iter().map(|x| format!("{x:02x}")).collect::<String>(),
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Optional live-ffmpeg cross-check
// ---------------------------------------------------------------------------

/// Walk `PATH` for `ffmpeg`, skipping any build whose `-version` mentions
/// "rustmpeg" (this workspace's own CLI).
fn system_ffmpeg() -> Option<std::ffi::OsString> {
    if let Some(p) = std::env::var_os("FFMPEG") {
        return Some(p);
    }
    let exe = if cfg!(windows) { "ffmpeg.exe" } else { "ffmpeg" };
    for dir in std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default()) {
        let c = dir.join(exe);
        if !c.components().any(|x| x.as_os_str() == "target") && c.is_file() {
            let out = Command::new(&c).arg("-version").output().ok()?;
            let ver = String::from_utf8_lossy(&out.stdout);
            if ver.contains("rustmpeg") {
                continue;
            }
            return Some(c.into_os_string());
        }
    }
    None
}

/// `AV_PIXEL_FORMAT` name for the ffmpeg CLI.
fn pix_fmt_name(pix_fmt: i32) -> &'static str {
    match pix_fmt {
        AV_PIX_FMT_YUV422P => "yuv422p",
        AV_PIX_FMT_YUV422P10LE => "yuv422p10le",
        AV_PIX_FMT_YUV444P10LE => "yuv444p10le",
        AV_PIX_FMT_GBRP10LE => "gbrp10le",
        _ => panic!("bad pix_fmt {pix_fmt}"),
    }
}

/// `AV_PROFILE` name for the ffmpeg CLI.
fn profile_name(profile: i32) -> &'static str {
    match profile {
        0 => "dnxhd",
        1 => "dnxhr_lb",
        2 => "dnxhr_sq",
        3 => "dnxhr_hq",
        4 => "dnxhr_hqx",
        5 => "dnxhr_444",
        _ => panic!("bad profile {profile}"),
    }
}

/// Extract the first video (`00dc`/`00db`) chunk payload from an AVI file.
fn avi_first_packet(avi: &[u8]) -> Option<Vec<u8>> {
    let mut pos = 12usize;
    while pos + 8 <= avi.len() {
        let fourcc = &avi[pos..pos + 4];
        let size = u32::from_le_bytes([avi[pos + 4], avi[pos + 5], avi[pos + 6], avi[pos + 7]]) as usize;
        if fourcc == b"LIST" {
            let list_type = &avi[pos + 8..pos + 12];
            if list_type == b"movi" {
                let mut p = pos + 12;
                let end = (pos + 8 + size).min(avi.len());
                while p + 8 <= end {
                    let cc = &avi[p..p + 4];
                    let sz = u32::from_le_bytes([avi[p + 4], avi[p + 5], avi[p + 6], avi[p + 7]])
                        as usize;
                    if cc == b"00dc" || cc == b"00db" {
                        return Some(avi[p + 8..(p + 8 + sz).min(avi.len())].to_vec());
                    }
                    p += 8 + sz + (sz & 1);
                }
            }
        }
        pos += 8 + size + (size & 1);
    }
    None
}

fn run_ok(cmd: &mut Command, what: &str) {
    let out = cmd.output().unwrap_or_else(|e| panic!("run {what}: {e}"));
    assert!(
        out.status.success(),
        "{what}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

/// Re-encode every fixture input with system ffmpeg and compare against the
/// embedded reference (and against our own output). Skipped when no suitable
/// `ffmpeg` is on `PATH`.
#[test]
fn oracle_ffmpeg_regenerated() {
    let Some(ff) = system_ffmpeg() else {
        eprintln!("oracle_ffmpeg_regenerated: no system ffmpeg on PATH, skipping");
        return;
    };
    let dir = std::env::temp_dir().join(format!("rustmpeg_dnxhdenc_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for (name, ..) in CASES {
        let c = load(name);
        let in_path = dir.join(format!("{name}.yuv"));
        let avi_path = dir.join(format!("{name}.avi"));
        std::fs::write(&in_path, &c.input).unwrap();
        let mut cmd = Command::new(&ff);
        cmd.args([
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            pix_fmt_name(c.pix_fmt),
            "-s",
            &format!("{}x{}", c.w, c.h),
            "-i",
        ]);
        cmd.arg(&in_path);
        cmd.args([
            "-c:v",
            "dnxhd",
            "-profile:v",
            profile_name(c.profile),
            "-b:v",
            &c.bit_rate.to_string(),
            "-cpuflags",
            "0",
            "-threads",
            "1",
        ]);
        if c.interlaced {
            cmd.args(["-flags", "+ildct+ilme"]);
        }
        cmd.args(["-f", "avi"]);
        cmd.arg(&avi_path);
        run_ok(&mut cmd, &format!("{name}: ffmpeg encode"));
        let avi = std::fs::read(&avi_path).unwrap();
        let reference = avi_first_packet(&avi)
            .unwrap_or_else(|| panic!("{name}: no video chunk in AVI"));
        assert_eq!(
            reference, c.expected,
            "{name}: embedded fixture drifted from system ffmpeg"
        );
        let got = encode(&c);
        assert_eq!(
            got, reference,
            "{name}: rustmpeg output differs from system ffmpeg"
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}
