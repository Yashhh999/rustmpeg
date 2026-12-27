//! Oracle tests for `rustmpeg_codecs_video::vp9lpf` — the VP9 loop-filter
//! driver ported from FFmpeg release/9.1 `libavcodec/vp9lpf.c` (plus the
//! scalar `vp9dsp_template.c` kernels it dispatches).
//!
//! Two oracles:
//!
//! 1. **Bit-exact C oracle (always runs).**  The fixtures in
//!    `tests/vp9lpf/vp9lpf_cases.hex` were produced by compiling the *verbatim*
//!    FFmpeg 9.1 `vp9lpf.c` + `vp9dsp_template.c` loop-filter kernels
//!    (`BIT_DEPTH == 8`) into a standalone C harness with minimal type shims,
//!    running 12 deterministic cases (4:2:0 / 4:4:4 / asymmetric subsampling,
//!    random / step / blocky / gradient / flat pixels, random / zero / full
//!    masks, random / max levels, SB offsets `row`/`col` > 0) and dumping the
//!    full input *and* output plane buffers (guard margin included).  Each
//!    case replays the same bytes through
//!    [`rustmpeg_codecs_video::vp9lpf::ff_vp9_loopfilter_sb`] and requires
//!    byte-identical output.
//!
//! 2. **Live FFmpeg 9.1 end-to-end oracle (runs when a system `ffmpeg` is on
//!    `PATH`).**  Walks `PATH`, skipping binaries whose `-version` mentions
//!    "rustmpeg", encodes a short `libvpx-vp9` stream, decodes it with this
//!    crate's full `Vp9Decoder` and with `ffmpeg -cpuflags 0`, and requires
//!    pixel-exact YUV420 output.  This validates the whole VP9 pipeline
//!    (including loop filtering) against the real reference; the `vp9lpf`
//!    module itself is validated bit-exactly by oracle 1.
//!
//! The tests never require ffmpeg at test time unless the live oracle is
//! available; the C-oracle fixtures are embedded hex.

#![allow(clippy::all, clippy::pedantic)]

use rustmpeg_codecs_video::vp9lpf::{
    ff_vp9_loopfilter_sb, FilterLut, LpfFrame, Plane, Vp9Filter, Vp9LpfContext, PIXEL_MARGIN,
};
use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_VP9};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder as _;
use rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P;
use rustmpeg_util::{AVPacket, AVFrame};

// ============================================================================
// Embedded C-oracle fixtures
// ============================================================================

fn hex_bytes(s: &str) -> Vec<u8> {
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

/// One case from the C harness.  Layout is little-endian:
/// `u32 magic, w, h, ss_h, ss_v, bpp, row, col; u64 yoff, uvoff;`
/// `u32 margin, stride_y, stride_u, stride_v, bufh_y, bufh_u, bufh_v;`
/// `u8 lim[64], mblim[64], level[64], mask[128];`
/// `u8 y_in, u_in, v_in, y_out, u_out, v_out` (each `stride * bufh`).
struct Case {
    w: usize,
    h: usize,
    ss_h: usize,
    ss_v: usize,
    bpp: usize,
    row: usize,
    col: usize,
    yoff: isize,
    uvoff: isize,
    margin: usize,
    stride_y: usize,
    stride_u: usize,
    stride_v: usize,
    bufh_y: usize,
    bufh_u: usize,
    bufh_v: usize,
    lim: [u8; 64],
    mblim: [u8; 64],
    level: [u8; 64],
    mask: [[[[u8; 4]; 8]; 2]; 2],
    y_in: Vec<u8>,
    u_in: Vec<u8>,
    v_in: Vec<u8>,
    y_out: Vec<u8>,
    u_out: Vec<u8>,
    v_out: Vec<u8>,
}

struct Cursor<'a> {
    b: &'a [u8],
    o: usize,
}

impl<'a> Cursor<'a> {
    fn u32(&mut self) -> u32 {
        let v = u32::from_le_bytes(self.b[self.o..self.o + 4].try_into().unwrap());
        self.o += 4;
        v
    }
    fn u64(&mut self) -> u64 {
        let v = u64::from_le_bytes(self.b[self.o..self.o + 8].try_into().unwrap());
        self.o += 8;
        v
    }
    fn bytes(&mut self, n: usize) -> &'a [u8] {
        let v = &self.b[self.o..self.o + n];
        self.o += n;
        v
    }
}

fn parse_case(blob: &[u8]) -> Case {
    let mut c = Cursor { b: blob, o: 0 };
    assert_eq!(c.u32(), 0x4341_5345, "case magic");
    let w = c.u32() as usize;
    let h = c.u32() as usize;
    let ss_h = c.u32() as usize;
    let ss_v = c.u32() as usize;
    let bpp = c.u32() as usize;
    let row = c.u32() as usize;
    let col = c.u32() as usize;
    let yoff = c.u64() as isize;
    let uvoff = c.u64() as isize;
    let margin = c.u32() as usize;
    let stride_y = c.u32() as usize;
    let stride_u = c.u32() as usize;
    let stride_v = c.u32() as usize;
    let bufh_y = c.u32() as usize;
    let bufh_u = c.u32() as usize;
    let bufh_v = c.u32() as usize;

    let mut lim = [0u8; 64];
    lim.copy_from_slice(c.bytes(64));
    let mut mblim = [0u8; 64];
    mblim.copy_from_slice(c.bytes(64));
    let mut level = [0u8; 64];
    level.copy_from_slice(c.bytes(64));

    let mut mask = [[[[0u8; 4]; 8]; 2]; 2];
    for p in 0..2 {
        for d in 0..2 {
            for r in 0..8 {
                let row = c.bytes(4);
                mask[p][d][r].copy_from_slice(row);
            }
        }
    }

    let ysize = stride_y * bufh_y;
    let usize_ = stride_u * bufh_u;
    let vsize = stride_v * bufh_v;
    let y_in = c.bytes(ysize).to_vec();
    let u_in = c.bytes(usize_).to_vec();
    let v_in = c.bytes(vsize).to_vec();
    let y_out = c.bytes(ysize).to_vec();
    let u_out = c.bytes(usize_).to_vec();
    let v_out = c.bytes(vsize).to_vec();
    assert_eq!(c.o, blob.len(), "trailing bytes in case");

    Case {
        w,
        h,
        ss_h,
        ss_v,
        bpp,
        row,
        col,
        yoff,
        uvoff,
        margin,
        stride_y,
        stride_u,
        stride_v,
        bufh_y,
        bufh_u,
        bufh_v,
        lim,
        mblim,
        level,
        mask,
        y_in,
        u_in,
        v_in,
        y_out,
        u_out,
        v_out,
    }
}

fn cases() -> Vec<Case> {
    let hex = include_str!("vp9lpf/vp9lpf_cases.hex");
    hex.lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .map(|l| parse_case(&hex_bytes(l)))
        .collect()
}

/// Replay one C-oracle case through the Rust port and require byte equality.
fn run_case(c: &Case) {
    // Fixture invariants: the guard margin is uniform and the buffer sizes
    // match the visible dimensions.
    assert_eq!(c.stride_y, c.w + 2 * c.margin);
    assert_eq!(c.bufh_y, c.h + 2 * c.margin);
    let uw = (c.w + (1 << c.ss_h) - 1) >> c.ss_h;
    let uh = (c.h + (1 << c.ss_v) - 1) >> c.ss_v;
    assert_eq!(c.stride_u, uw + 2 * c.margin);
    assert_eq!(c.bufh_u, uh + 2 * c.margin);
    assert_eq!(c.stride_v, uw + 2 * c.margin);
    assert_eq!(c.bufh_v, uh + 2 * c.margin);
    assert_eq!(c.y_in.len(), c.stride_y * c.bufh_y);
    assert_eq!(c.y_out.len(), c.stride_y * c.bufh_y);

    let mut ctx = Vp9LpfContext::default();
    ctx.bytesperpixel = c.bpp as u8;
    ctx.ss_h = c.ss_h as u8;
    ctx.ss_v = c.ss_v as u8;
    ctx.filter_lut = FilterLut {
        lim_lut: c.lim,
        mblim_lut: c.mblim,
    };

    let uw = (c.w + (1 << c.ss_h) - 1) >> c.ss_h;
    let uh = (c.h + (1 << c.ss_v) - 1) >> c.ss_v;
    let mut frame = LpfFrame {
        y: Plane {
            data: c.y_in.clone(),
            stride: c.stride_y,
            w: c.w,
            h: c.h,
            margin: c.margin,
        },
        u: Plane {
            data: c.u_in.clone(),
            stride: c.stride_u,
            w: uw,
            h: uh,
            margin: c.margin,
        },
        v: Plane {
            data: c.v_in.clone(),
            stride: c.stride_v,
            w: uw,
            h: uh,
            margin: c.margin,
        },
    };
    let lflvl = Vp9Filter {
        level: c.level,
        mask: c.mask,
    };

    ff_vp9_loopfilter_sb(
        &ctx,
        &mut frame,
        &lflvl,
        c.row,
        c.col,
        c.yoff,
        c.uvoff,
    );

    assert_eq!(
        frame.y.data, c.y_out,
        "Y plane mismatch ({}x{} ss=({},{}) row={} col={})",
        c.w, c.h, c.ss_h, c.ss_v, c.row, c.col
    );
    assert_eq!(
        frame.u.data, c.u_out,
        "U plane mismatch ({}x{} ss=({},{}) row={} col={})",
        c.w, c.h, c.ss_h, c.ss_v, c.row, c.col
    );
    assert_eq!(
        frame.v.data, c.v_out,
        "V plane mismatch ({}x{} ss=({},{}) row={} col={})",
        c.w, c.h, c.ss_h, c.ss_v, c.row, c.col
    );
}

#[test]
fn c_oracle_cases_match() {
    let cs = cases();
    assert_eq!(cs.len(), 12, "expected 12 embedded C-oracle cases");
    for c in &cs {
        run_case(c);
    }
}

#[test]
fn fixtures_actually_exercise_filtering() {
    // Guard against a degenerate fixture set that never changes a pixel.
    let cs = cases();
    let changed = cs
        .iter()
        .filter(|c| {
            c.y_in != c.y_out || c.u_in != c.u_out || c.v_in != c.v_out
        })
        .count();
    assert!(
        changed >= 8,
        "only {changed} of {} cases changed pixels",
        cs.len()
    );
    // And at least one case must leave the frame untouched (zero masks / flat).
    assert!(
        cs.iter().any(|c| c.y_in == c.y_out && c.u_in == c.u_out && c.v_in == c.v_out),
        "expected a no-op case"
    );
}

// ============================================================================
// Plane API
// ============================================================================

#[test]
fn plane_origin_and_access() {
    let mut p = Plane::new(64, 48);
    assert_eq!(p.margin, PIXEL_MARGIN);
    assert_eq!(p.stride, 64 + 2 * PIXEL_MARGIN);
    assert_eq!(p.origin(), PIXEL_MARGIN * p.stride + PIXEL_MARGIN);
    // Visible pixels and the guard are distinct and round-trip.
    p.set(0, 0, 0x11);
    p.set(63, 47, 0x22);
    p.set(-1, -1, 0x33);
    assert_eq!(p.get(0, 0), 0x11);
    assert_eq!(p.get(63, 47), 0x22);
    assert_eq!(p.get(-1, -1), 0x33);
    assert_eq!(p.data[p.origin()], 0x11);
    // Guard is zero-initialised.
    assert_eq!(p.get(-(PIXEL_MARGIN as isize), 0), 0);
}

#[test]
fn frame_chroma_dimensions() {
    let f = LpfFrame::new(96, 64, 1, 1);
    assert_eq!((f.y.w, f.y.h), (96, 64));
    assert_eq!((f.u.w, f.u.h), (48, 32));
    assert_eq!((f.v.w, f.v.h), (48, 32));
    let f = LpfFrame::new(96, 64, 0, 0);
    assert_eq!((f.u.w, f.u.h), (96, 64));
}

// ============================================================================
// Live FFmpeg 9.1 end-to-end oracle
// ============================================================================

/// Walk `PATH` for a real `ffmpeg`, skipping rustmpeg builds.
fn system_ffmpeg() -> Option<std::ffi::OsString> {
    if let Some(p) = std::env::var_os("FFMPEG") {
        return Some(p);
    }
    let exe = if cfg!(windows) { "ffmpeg.exe" } else { "ffmpeg" };
    for dir in std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default()) {
        let c = dir.join(exe);
        if c.components().any(|x| x.as_os_str() == "target") {
            continue;
        }
        if !c.is_file() {
            continue;
        }
        // Skip rustmpeg binaries masquerading as ffmpeg.
        if let Ok(out) = std::process::Command::new(&c).arg("-version").output() {
            let ver = String::from_utf8_lossy(&out.stdout);
            if ver.contains("rustmpeg") {
                continue;
            }
        }
        return Some(c.into_os_string());
    }
    None
}

/// Minimal IVF (VP9) demuxer: returns the raw VP9 packets.
fn parse_ivf(ivf: &[u8]) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    if ivf.len() < 32 || &ivf[0..4] != b"DKIF" {
        return out;
    }
    let mut o = 32;
    while o + 12 <= ivf.len() {
        let size = u32::from_le_bytes(ivf[o..o + 4].try_into().unwrap()) as usize;
        o += 12;
        if o + size > ivf.len() {
            break;
        }
        out.push(ivf[o..o + size].to_vec());
        o += size;
    }
    out
}

fn frame_planes(f: &AVFrame) -> Vec<u8> {
    let w = f.width as usize;
    let h = f.height as usize;
    assert_eq!(f.format, AV_PIX_FMT_YUV420P);
    let mut out = Vec::new();
    for (plane, (pw, ph)) in [(w, h), ((w + 1) / 2, (h + 1) / 2), ((w + 1) / 2, (h + 1) / 2)]
        .iter()
        .enumerate()
    {
        let ls = f.linesize[plane] as usize;
        assert!(ls >= *pw, "linesize {ls} < {pw}");
        let data = f.plane(plane);
        for y in 0..*ph {
            out.extend_from_slice(&data[y * ls..y * ls + *pw]);
        }
    }
    out
}

/// Encode a short VP9 stream with the system ffmpeg, decode it with this
/// crate's full `Vp9Decoder`, and require pixel-exact YUV420 output vs
/// `ffmpeg -cpuflags 0`.  Skipped when no system ffmpeg is available.
#[test]
fn live_ffmpeg_vp9_decode_matches() {
    let Some(ffmpeg) = system_ffmpeg() else {
        eprintln!("system ffmpeg not found; skipping live VP9 decode oracle");
        return;
    };

    // 1. Encode testsrc2 -> VP9 (libvpx-vp9) in an IVF file.
    let tmp = std::env::temp_dir().join(format!(
        "rustmpeg_vp9lpf_live_{}.ivf",
        std::process::id()
    ));
    let enc = std::process::Command::new(&ffmpeg)
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=96x64:rate=5",
            "-t",
            "0.4",
            "-c:v",
            "libvpx-vp9",
            "-b:v",
            "200k",
            "-crf",
            "30",
            "-g",
            "5",
            "-pix_fmt",
            "yuv420p",
            "-f",
            "ivf",
        ])
        .arg(&tmp)
        .output();
    if !matches!(&enc, Ok(e) if e.status.success()) {
        let _ = std::fs::remove_file(&tmp);
        eprintln!("system ffmpeg could not encode libvpx-vp9; skipping live oracle");
        return;
    }
    let ivf = std::fs::read(&tmp).expect("read ivf");
    let pkts = parse_ivf(&ivf);
    assert!(!pkts.is_empty(), "no VP9 packets in encoded IVF");

    // 2. Decode with this crate's full VP9 decoder.
    let par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_VP9);
    let mut d = rustmpeg_codecs_video::vp9::Vp9Decoder::new();
    d.open(&par).expect("open VP9 decoder");
    let mut ours = Vec::new();
    for p in &pkts {
        d.send_packet(Some(&AVPacket::new(p)))
            .expect("send packet");
        loop {
            match d.receive_frame() {
                Ok(f) => ours.push(frame_planes(&f)),
                Err(rustmpeg_codec_core::traits::AVERROR_EAGAIN) => break,
                Err(e) => panic!("VP9 decode error {e}"),
            }
        }
    }

    // 3. Decode the same IVF with the system ffmpeg, C reference paths only.
    let dec = std::process::Command::new(&ffmpeg)
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-cpuflags",
            "0",
            "-f",
            "ivf",
            "-i",
        ])
        .arg(&tmp)
        .args(["-f", "rawvideo", "-pix_fmt", "yuv420p", "pipe:1"])
        .output()
        .expect("run ffmpeg decode");
    let _ = std::fs::remove_file(&tmp);
    assert!(
        dec.status.success(),
        "ffmpeg decode failed: {}",
        String::from_utf8_lossy(&dec.stderr)
    );
    let want = &dec.stdout;

    // 4. Compare every plane of every frame pixel-exactly.
    let mut off = 0usize;
    for (i, got) in ours.iter().enumerate() {
        let w = 96usize;
        let h = 64usize;
        let frame_len = w * h + 2 * ((w + 1) / 2) * ((h + 1) / 2);
        assert!(
            off + frame_len <= want.len(),
            "frame {i}: reference truncated"
        );
        let ref_frame = &want[off..off + frame_len];
        assert_eq!(
            got, ref_frame,
            "frame {i} pixel mismatch (maxdiff {})",
            got.iter()
                .zip(ref_frame.iter())
                .map(|(a, b)| (*a as i32 - *b as i32).unsigned_abs())
                .max()
                .unwrap_or(0)
        );
        off += frame_len;
    }
    assert_eq!(
        off,
        want.len(),
        "frame count mismatch: ours {} bytes, ffmpeg {} bytes",
        off,
        want.len()
    );
}
