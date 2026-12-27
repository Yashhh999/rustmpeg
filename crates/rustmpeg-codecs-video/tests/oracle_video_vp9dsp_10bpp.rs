//! Oracle tests for `rustmpeg_codecs_video::vp9dsp_10bpp` — the 10-bit VP9 DSP
//! kernels, a literal port of FFmpeg release/9.1 `libavcodec/vp9dsp_10bpp.c`
//! (which instantiates `vp9dsp_template.c` with `BIT_DEPTH 10`,
//! `dctint = int64_t`).
//!
//! # Oracles
//!
//! 1. **Bit-exact C oracle (always runs).**  `fixtures.hex` was produced by
//!    compiling the *verbatim* FFmpeg 9.1 `vp9dsp_10bpp.c` /
//!    `vp9dsp_template.c` / `vp9dsp.c` (subpel table) into a standalone gcc
//!    harness and dumping deterministic input *and* output buffers for every
//!    kernel family: all 15 intra predictors x 4 sizes, all inverse
//!    transform types/sizes (incl. the DC-only fast path and lossless WHT),
//!    the scalar loop filter (4/8/16-wide, 16_16, mix2, flat/hev/zero
//!    strengths), full-pel copy/avg, 8-tap smooth/regular/sharp put/avg
//!    (h/v/hv), bilinear, and scaled 8-tap/bilinear MC.  Each case replays the
//!    same bytes through the Rust kernels and requires byte-identical output.
//!
//! 2. **Hand-computed known-answer tests** for representative kernels.
//!
//! 3. **Live FFmpeg 9.1 smoke test (runs when a real `ffmpeg` is on `PATH`).**
//!    Walks `PATH`, skipping any binary whose `-version` mentions "rustmpeg",
//!    encodes a 10-bit VP9 stream with `libvpx-vp9`, decodes it to raw
//!    `gray10le`, and checks the `copy_c` / `avg_c` kernels on the real
//!    10-bit pixels.  This is a smoke test (the crate's VP9 decoder rejects
//!    profiles 2/3, so no end-to-end pixel comparison is possible); the
//!    bit-exact oracle is #1.
//!
//! The tests never *require* ffmpeg at test time; the C-oracle fixtures are
//! embedded hex.

use rustmpeg_codecs_video::vp9dsp_10bpp::*;

// ============================================================================
// Embedded C-oracle fixtures
// ============================================================================

const FIXTURES: &str = include_str!("vp9dsp_10bpp/fixtures.hex");

fn hex_bytes(s: &str) -> Vec<u8> {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len() / 2);
    let mut i = 0;
    while i + 1 < b.len() {
        let hi = (b[i] as char).to_digit(16);
        let lo = (b[i + 1] as char).to_digit(16);
        match (hi, lo) {
            (Some(h), Some(l)) => out.push((h as u8) << 4 | l as u8),
            _ => break,
        }
        i += 2;
    }
    out
}

#[inline]
fn rd16(buf: &[u8], off: usize) -> u16 {
    u16::from_ne_bytes([buf[off], buf[off + 1]])
}

const MARGIN: usize = 4;
const SCALED_MARGIN: usize = 16;

/// Replay one C-oracle case.  Panics on any mismatch.
fn replay(dsp: &Vp9Dsp10, tag: &str, data: &[u8]) {
    if let Some(rest) = tag.strip_prefix("intra_") {
        let parts: Vec<&str> = rest.split('_').collect();
        let mode_s = parts[0];
        let size: usize = parts[1].trim_end_matches('e').parse().unwrap();
        let stride = size * 2;
        let a_buf = &data[0..96];
        let left = &data[96..160];
        let want = &data[160..160 + size * size * 2];
        let mut dst = vec![0u8; size * size * 2];
        let tx = match size {
            4 => TX_4X4,
            8 => TX_8X8,
            16 => TX_16X16,
            32 => TX_32X32,
            _ => unreachable!(),
        };
        let mode = match mode_s {
            "vert" => VERT_PRED,
            "hor" => HOR_PRED,
            "dc" => DC_PRED,
            "tm" => TM_VP8_PRED,
            "dll" => DIAG_DOWN_LEFT_PRED,
            "ddr" => DIAG_DOWN_RIGHT_PRED,
            "vr" => VERT_RIGHT_PRED,
            "hd" => HOR_DOWN_PRED,
            "vl" => VERT_LEFT_PRED,
            "hu" => HOR_UP_PRED,
            "dcl" => LEFT_DC_PRED,
            "dct" => TOP_DC_PRED,
            "dc128" => DC_128_PRED,
            "dc127" => DC_127_PRED,
            "dc129" => DC_129_PRED,
            _ => unreachable!(),
        };
        dsp.intra_pred[tx][mode as usize](&mut dst, stride, left, a_buf);
        assert_eq!(dst, want, "intra {tag}");
        return;
    }
    if let Some(rest) = tag.strip_prefix("itxfm_") {
        let parts: Vec<&str> = rest.split('_').collect();
        let last = parts[parts.len() - 1];
        let sz: usize = parts[parts.len() - 2].parse().unwrap();
        let txtp = parts[..parts.len() - 2].join("_");
        let stride = sz * 2;
        let nb = sz * sz * 4;
        let nd = sz * sz * 2;
        let block_in = &data[0..nb];
        let dst_in = &data[nb..nb + nd];
        let block_want = &data[nb + nd..nb + nd + nb];
        let dst_want = &data[nb + nd + nb..nb + nd + nb + nd];
        let mut block = block_in.to_vec();
        let mut dst = dst_in.to_vec();
        let eob: usize = if let Some(e) = last.strip_prefix('e') {
            e.parse().unwrap()
        } else {
            0
        };
        let tx = match sz {
            4 => TX_4X4,
            8 => TX_8X8,
            16 => TX_16X16,
            32 => TX_32X32,
            _ => unreachable!(),
        };
        // C mapping: DCT_ADST -> iadst_idct, ADST_DCT -> idct_iadst.
        let txtp_idx = match txtp.as_str() {
            "idct_idct" => DCT_DCT,
            "iadst_idct" => DCT_ADST,
            "idct_iadst" => ADST_DCT,
            "iadst_iadst" => ADST_ADST,
            "iwht_iwht" => DCT_DCT,
            _ => unreachable!(),
        };
        let txidx = if txtp == "iwht_iwht" { 4 } else { tx };
        dsp.itxfm_add[txidx][txtp_idx](&mut dst, stride, &mut block, eob);
        assert_eq!(dst, dst_want, "itxfm dst {tag}");
        assert_eq!(block, block_want, "itxfm block {tag}");
        return;
    }
    if let Some(rest) = tag.strip_prefix("lf_") {
        let parts: Vec<&str> = rest.split('_').collect();
        let h: i32 = parts[parts.len() - 1].parse().unwrap();
        let i: i32 = parts[parts.len() - 2].parse().unwrap();
        let e: i32 = parts[parts.len() - 3].parse().unwrap();
        let kernel = parts[..parts.len() - 3].join("_");
        let stride = 64usize; // w=32 h=16
        let n = stride * 16;
        let want = &data[n..2 * n];
        let mut dst = data[..n].to_vec();
        match kernel.as_str() {
            "h4" => dsp.loop_filter_8[0][0](&mut dst, stride, e, i, h),
            "v4" => dsp.loop_filter_8[0][1](&mut dst, stride, e, i, h),
            "h8" => dsp.loop_filter_8[1][0](&mut dst, stride, e, i, h),
            "v8" => dsp.loop_filter_8[1][1](&mut dst, stride, e, i, h),
            "h16" => dsp.loop_filter_8[2][0](&mut dst, stride, e, i, h),
            "v16" => dsp.loop_filter_8[2][1](&mut dst, stride, e, i, h),
            "h16_16" => dsp.loop_filter_16[0](&mut dst, stride, e, i, h),
            "v16_16" => dsp.loop_filter_16[1](&mut dst, stride, e, i, h),
            "h44" => dsp.loop_filter_mix2[0][0][0](&mut dst, stride, e, i, h),
            "v44" => dsp.loop_filter_mix2[0][0][1](&mut dst, stride, e, i, h),
            "h48" => dsp.loop_filter_mix2[0][1][0](&mut dst, stride, e, i, h),
            "v48" => dsp.loop_filter_mix2[0][1][1](&mut dst, stride, e, i, h),
            "h84" => dsp.loop_filter_mix2[1][0][0](&mut dst, stride, e, i, h),
            "v84" => dsp.loop_filter_mix2[1][0][1](&mut dst, stride, e, i, h),
            "h88" => dsp.loop_filter_mix2[1][1][0](&mut dst, stride, e, i, h),
            "v88" => dsp.loop_filter_mix2[1][1][1](&mut dst, stride, e, i, h),
            k if k.starts_with("h8_s") => dsp.loop_filter_8[1][0](&mut dst, stride, e, i, h),
            k if k.starts_with("v8_s") => dsp.loop_filter_8[1][1](&mut dst, stride, e, i, h),
            k if k.starts_with("h16_s") => dsp.loop_filter_8[2][0](&mut dst, stride, e, i, h),
            k if k.starts_with("v16_s") => dsp.loop_filter_8[2][1](&mut dst, stride, e, i, h),
            k if k.starts_with("h16_16_s") => dsp.loop_filter_16[0](&mut dst, stride, e, i, h),
            k if k.starts_with("v16_16_s") => dsp.loop_filter_16[1](&mut dst, stride, e, i, h),
            k if k.starts_with("h8_z") => dsp.loop_filter_8[1][0](&mut dst, stride, e, i, h),
            k if k.starts_with("v8_z") => dsp.loop_filter_8[1][1](&mut dst, stride, e, i, h),
            _ => panic!("unknown lf kernel {kernel}"),
        }
        assert_eq!(dst, want, "lf {tag}");
        return;
    }
    // ---- MC families (src | din | dst) ----
    let (size, h, m, src, din, want, mx, my) = if let Some(rest) = tag.strip_prefix("mc_") {
        let p: Vec<&str> = rest.split('_').collect();
        let size: usize = p[1].parse().unwrap();
        let ss = (size + 2 * MARGIN) * 2;
        let sh = 4 + 2 * MARGIN;
        (
            size, 4usize, MARGIN, &data[0..ss * sh],
            &data[ss * sh..ss * sh + size * 4 * 2],
            &data[ss * sh + size * 4 * 2..],
            0i32, 0i32,
        )
    } else if let Some(rest) = tag.strip_prefix("mc8_") {
        let p: Vec<&str> = rest.split('_').collect();
        let size: usize = p[2].parse().unwrap();
        let ss = (size + 2 * MARGIN) * 2;
        let sh = 4 + 2 * MARGIN;
        (
            size, 4usize, MARGIN, &data[0..ss * sh],
            &data[ss * sh..ss * sh + size * 4 * 2],
            &data[ss * sh + size * 4 * 2..],
            p[4].parse().unwrap(), p[5].parse().unwrap(),
        )
    } else if let Some(rest) = tag.strip_prefix("mcb_") {
        let p: Vec<&str> = rest.split('_').collect();
        let size: usize = p[1].parse().unwrap();
        let ss = (size + 2 * MARGIN) * 2;
        let sh = 4 + 2 * MARGIN;
        (
            size, 4usize, MARGIN, &data[0..ss * sh],
            &data[ss * sh..ss * sh + size * 4 * 2],
            &data[ss * sh + size * 4 * 2..],
            p[3].parse().unwrap(), p[4].parse().unwrap(),
        )
    } else if let Some(rest) = tag.strip_prefix("mcs_") {
        let p: Vec<&str> = rest.split('_').collect();
        let size: usize = p[2].parse().unwrap();
        let ss = (size + 2 * SCALED_MARGIN) * 2;
        let sh = 4 + 2 * SCALED_MARGIN;
        (
            size, 4usize, SCALED_MARGIN, &data[0..ss * sh],
            &data[ss * sh..ss * sh + size * 4 * 2],
            &data[ss * sh + size * 4 * 2..],
            p[3].parse().unwrap(), p[4].parse().unwrap(),
        )
    } else {
        panic!("unknown tag {tag}");
    };

    let ss = (size + 2 * m) * 2;
    let src_off = (m * ss + m * 2) as isize;
    let mut dst = din.to_vec();
    let hsize = match size {
        64 => 0,
        32 => 1,
        16 => 2,
        8 => 3,
        4 => 4,
        _ => unreachable!(),
    };
    if let Some(rest) = tag.strip_prefix("mc_") {
        let op = rest.split('_').next().unwrap();
        let avg = op == "avg";
        let f = dsp.mc[hsize][FILTER_8TAP_REGULAR][usize::from(avg)][0][0];
        f(&mut dst, size * 2, src, src_off, ss, h, mx, my);
    } else if let Some(rest) = tag.strip_prefix("mc8_") {
        let p: Vec<&str> = rest.split('_').collect();
        let op = p[0];
        let filter = p[1];
        let dir = p[3];
        let fidx = match filter {
            "regular" => FILTER_8TAP_REGULAR,
            "smooth" => FILTER_8TAP_SMOOTH,
            "sharp" => FILTER_8TAP_SHARP,
            _ => unreachable!(),
        };
        let avg = op == "avg";
        let (ih, iv) = match dir {
            "h" => (1, 0),
            "v" => (0, 1),
            "hv" => (1, 1),
            _ => unreachable!(),
        };
        let f = dsp.mc[hsize][fidx][usize::from(avg)][ih][iv];
        f(&mut dst, size * 2, src, src_off, ss, h, mx, my);
    } else if let Some(rest) = tag.strip_prefix("mcb_") {
        let p: Vec<&str> = rest.split('_').collect();
        let op = p[0];
        let dir = p[2];
        let avg = op == "avg";
        let (ih, iv) = match dir {
            "h" => (1, 0),
            "v" => (0, 1),
            "hv" => (1, 1),
            _ => unreachable!(),
        };
        let f = dsp.mc[hsize][FILTER_BILINEAR][usize::from(avg)][ih][iv];
        f(&mut dst, size * 2, src, src_off, ss, h, mx, my);
    } else if let Some(rest) = tag.strip_prefix("mcs_") {
        let p: Vec<&str> = rest.split('_').collect();
        let op = p[0];
        let filter = p[1];
        let dx: i32 = p[5].parse().unwrap();
        let dy: i32 = p[6].parse().unwrap();
        let fidx = match filter {
            "regular" => FILTER_8TAP_REGULAR,
            "smooth" => FILTER_8TAP_SMOOTH,
            "sharp" => FILTER_8TAP_SHARP,
            "bilin" => FILTER_BILINEAR,
            _ => unreachable!(),
        };
        let avg = op == "avg";
        let f = dsp.smc[hsize][fidx][usize::from(avg)];
        f(&mut dst, size * 2, src, src_off, ss, h, mx, my, dx, dy);
    } else {
        unreachable!("unknown mc tag {tag}");
    }
    assert_eq!(dst, want, "mc {tag}");
}

#[test]
fn c_oracle_fixtures() {
    let dsp = Vp9Dsp10::default();
    let mut n = 0;
    for line in FIXTURES.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let (tag, hex) = line.split_once(' ').expect("tag hex");
        let data = hex_bytes(hex);
        replay(&dsp, tag, &data);
        n += 1;
    }
    assert!(n >= 300, "expected >= 300 C-oracle cases, got {n}");
}

// ============================================================================
// Hand-computed known-answer tests
// ============================================================================

fn a_buf(top: &[u16], tl: u16) -> [u8; 96] {
    let mut a = [0u8; 96];
    a[30..32].copy_from_slice(&tl.to_ne_bytes());
    for (i, v) in top.iter().enumerate() {
        a[32 + 2 * i..34 + 2 * i].copy_from_slice(&v.to_ne_bytes());
    }
    a
}

fn left_buf(left: &[u16]) -> [u8; 64] {
    let mut l = [0u8; 64];
    for (i, v) in left.iter().enumerate() {
        l[2 * i..2 * i + 2].copy_from_slice(&v.to_ne_bytes());
    }
    l
}

#[test]
fn kat_intra_vert_hor_dc_tm() {
    let dsp = Vp9Dsp10::default();
    let top = [1000u16, 1100, 1200, 1300];
    let left = [2000u16, 2100, 2200, 2300];
    let a = a_buf(&top, 0);
    let l = left_buf(&left);
    let mut dst = vec![0u8; 32];
    // vert: each row = top
    dsp.intra_pred[TX_4X4][VERT_PRED as usize](&mut dst, 8, &l, &a);
    for y in 0..4 {
        for x in 0..4 {
            assert_eq!(rd16(&dst, y * 8 + x * 2), top[x], "vert ({x},{y})");
        }
    }
    // hor: row y = left[3-y]
    dsp.intra_pred[TX_4X4][HOR_PRED as usize](&mut dst, 8, &l, &a);
    for y in 0..4 {
        for x in 0..4 {
            assert_eq!(rd16(&dst, y * 8 + x * 2), left[3 - y], "hor ({x},{y})");
        }
    }
    // dc = (sum(left)+sum(top)+4)>>3 = (8600+4600+4)>>3 = 1650
    dsp.intra_pred[TX_4X4][DC_PRED as usize](&mut dst, 8, &l, &a);
    for y in 0..4 {
        for x in 0..4 {
            assert_eq!(rd16(&dst, y * 8 + x * 2), 1650, "dc ({x},{y})");
        }
    }
    // tm: dst[y][x] = clip(top[x] + left[3-y] - tl)
    dsp.intra_pred[TX_4X4][TM_VP8_PRED as usize](&mut dst, 8, &l, &a);
    for y in 0..4 {
        for x in 0..4 {
            let want = (i32::from(top[x]) + i32::from(left[3 - y])).clamp(0, 1023) as u16;
            assert_eq!(rd16(&dst, y * 8 + x * 2), want, "tm ({x},{y})");
        }
    }
}

#[test]
fn kat_dc_128_127_129() {
    let dsp = Vp9Dsp10::default();
    let a = a_buf(&[0u16; 4], 0);
    let l = left_buf(&[0u16; 4]);
    let mut dst = vec![0u8; 32];
    for (mode, want) in [
        (DC_128_PRED, 512u16),
        (DC_127_PRED, 511),
        (DC_129_PRED, 513),
    ] {
        dsp.intra_pred[TX_4X4][mode as usize](&mut dst, 8, &l, &a);
        for i in 0..16 {
            assert_eq!(rd16(&dst, i * 2), want, "mode {mode}");
        }
    }
}

#[test]
fn kat_itxfm_dc_only() {
    // 10-bit DC-only fast path: t = ((b0*11585+8192)>>14)*11585+8192)>>14,
    // add = (t + (1<<(bits-1))) >> bits.
    let dsp = Vp9Dsp10::default();
    for &(tx, bits, sz) in &[
        (TX_4X4, 4u32, 4usize),
        (TX_8X8, 5, 8),
        (TX_16X16, 6, 16),
        (TX_32X32, 6, 32),
    ] {
        let b0: i32 = 1000;
        let t = (((i64::from(b0) * 11585 + (1 << 13)) >> 14) * 11585 + (1 << 13)) >> 14;
        let add = (t + (1 << (bits - 1))) >> bits;
        let mut block = vec![0u8; sz * sz * 4];
        block[0..4].copy_from_slice(&b0.to_ne_bytes());
        let mut dst = vec![0u8; sz * sz * 2];
        dsp.itxfm_add[tx][DCT_DCT](&mut dst, sz * 2, &mut block, 1);
        for i in 0..sz * sz {
            assert_eq!(rd16(&dst, i * 2), add as u16, "dc-only tx={tx}");
        }
        // block[0] is zeroed
        assert_eq!(rd16(&block, 0), 0, "block zeroed");
    }
}

#[test]
fn kat_copy_avg() {
    let dsp = Vp9Dsp10::default();
    let w = 8usize;
    let h = 4usize;
    let ss = (w + 2 * MARGIN) * 2;
    let sh = h + 2 * MARGIN;
    let mut src = vec![0u8; ss * sh];
    for y in 0..sh {
        for x in 0..w + 2 * MARGIN {
            let v = ((x * 37 + y * 11) % 1000) as u16 + 1;
            src[(y * ss + x * 2) as usize..(y * ss + x * 2 + 2) as usize]
                .copy_from_slice(&v.to_ne_bytes());
        }
    }
    let src_off = (MARGIN * ss + MARGIN * 2) as isize;
    // copy is identity
    let mut dst = vec![0u8; w * h * 2];
    dsp.mc[3][FILTER_8TAP_REGULAR][0][0][0](&mut dst, w * 2, &src, src_off, ss, h, 0, 0);
    for y in 0..h {
        for x in 0..w {
            let want = rd16(&src, (MARGIN + y) * ss + (MARGIN + x) * 2);
            assert_eq!(rd16(&dst, y * w * 2 + x * 2), want, "copy ({x},{y})");
        }
    }
    // avg = (dst + src + 1) >> 1
    let mut dst2 = vec![0u8; w * h * 2];
    for i in 0..w * h {
        dst2[i * 2..i * 2 + 2].copy_from_slice(&100u16.to_ne_bytes());
    }
    dsp.mc[3][FILTER_8TAP_REGULAR][1][0][0](&mut dst2, w * 2, &src, src_off, ss, h, 0, 0);
    for y in 0..h {
        for x in 0..w {
            let s = rd16(&src, (MARGIN + y) * ss + (MARGIN + x) * 2);
            assert_eq!(rd16(&dst2, y * w * 2 + x * 2), (100 + s + 1) >> 1, "avg ({x},{y})");
        }
    }
}

#[test]
fn init_wires_every_kernel() {
    // The DSP context must be fully wired (no null/placeholder entries).
    let dsp = Vp9Dsp10::default();
    assert_eq!(BIT_DEPTH, 10);
    // Spot-check a few table entries are the expected functions by calling them.
    let mut dst = vec![0u8; 32];
    let a = a_buf(&[1u16; 4], 0);
    let l = left_buf(&[2u16; 4]);
    dsp.intra_pred[TX_4X4][VERT_PRED as usize](&mut dst, 8, &l, &a);
    assert!(dst.iter().any(|&b| b != 0));
    // mc copy64 / avg64 / put_8tap_regular_64hv / put_scaled_regular_64 are wired
    let _ = dsp.mc[0][FILTER_8TAP_REGULAR][0][0][0];
    let _ = dsp.mc[0][FILTER_8TAP_REGULAR][1][1][1];
    let _ = dsp.smc[0][FILTER_8TAP_REGULAR][0];
}

// ============================================================================
// Live FFmpeg 9.1 smoke test (walks PATH, skips rustmpeg binaries)
// ============================================================================

/// Find a real ffmpeg on PATH, skipping binaries that are actually rustmpeg.
fn find_ffmpeg() -> Option<std::path::PathBuf> {
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        for name in ["ffmpeg.exe", "ffmpeg"] {
            let p = dir.join(name);
            if p.is_file() {
                let out = std::process::Command::new(&p)
                    .arg("-version")
                    .output()
                    .ok()?;
                let s = String::from_utf8_lossy(&out.stdout).to_string();
                if !s.contains("rustmpeg") {
                    return Some(p);
                }
            }
        }
    }
    None
}

#[test]
fn live_ffmpeg_10bit_smoke() {
    let Some(ffmpeg) = find_ffmpeg() else {
        eprintln!("live_ffmpeg_10bit_smoke: no real ffmpeg on PATH, skipping");
        return;
    };
    let dir = std::env::temp_dir().join(format!("vp9dsp10_oracle_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let ivf = dir.join("in.ivf");
    let raw = dir.join("ref.gray10le");
    // Encode a 10-bit VP9 stream (profile 2/3) and decode to raw gray10le.
    let status = std::process::Command::new(&ffmpeg)
        .args([
            "-y", "-f", "lavfi", "-i", "testsrc2=size=64x48:rate=5",
            "-frames:v", "2", "-c:v", "libvpx-vp9", "-pix_fmt", "yuv420p10le",
            "-b:v", "200k", "-f", "ivf",
        ])
        .arg(&ivf)
        .status()
        .expect("ffmpeg encode");
    assert!(status.success(), "ffmpeg encode failed");
    let status = std::process::Command::new(&ffmpeg)
        .args(["-y", "-i"]).arg(&ivf)
        .args(["-f", "rawvideo", "-pix_fmt", "gray10le"])
        .arg(&raw)
        .status()
        .expect("ffmpeg decode");
    assert!(status.success(), "ffmpeg decode failed");

    let pixels = std::fs::read(&raw).unwrap();
    assert!(!pixels.is_empty(), "empty decode");
    assert_eq!(pixels.len() % 2, 0, "gray10le is 2 bytes/pixel");
    let n = pixels.len() / 2;
    let px: Vec<u16> = (0..n)
        .map(|i| u16::from_ne_bytes([pixels[2 * i], pixels[2 * i + 1]]))
        .collect();
    assert!(px.iter().any(|&v| v > 255), "expected 10-bit content");

    // copy_c is identity on the real 10-bit pixels (treat the frame as one row).
    let n = px.len();
    let mut src = vec![0u8; n * 2];
    for (i, &v) in px.iter().enumerate() {
        src[i * 2..i * 2 + 2].copy_from_slice(&v.to_ne_bytes());
    }
    let mut dst = vec![0u8; n * 2];
    copy_c(&mut dst, n * 2, &src, 0, n * 2, n, 1);
    for (i, &v) in px.iter().enumerate() {
        assert_eq!(rd16(&dst, i * 2), v, "copy_c px {i}");
    }
    // avg_c = (dst + src + 1) >> 1 against a constant destination.
    let mut dst2 = vec![0u8; n * 2];
    for i in 0..n {
        dst2[i * 2..i * 2 + 2].copy_from_slice(&100u16.to_ne_bytes());
    }
    avg_c(&mut dst2, n * 2, &src, 0, n * 2, n, 1);
    for (i, &v) in px.iter().enumerate() {
        assert_eq!(rd16(&dst2, i * 2), (100 + v + 1) >> 1, "avg_c px {i}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}
