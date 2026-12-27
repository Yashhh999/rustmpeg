//! Oracle tests for `rustmpeg_codecs_video::snow_dwt` — the Snow spatial
//! DWT port of `libavcodec/snow_dwt.c` / `snow_dwt.h` (FFmpeg release/9.1).
//!
//! # Verification layers
//!
//! 1. **C-reference golden hashes** (`oracle_c_reference_*`): the *real*
//!    FFmpeg release/9.1 `snow_dwt.c` (downloaded verbatim from
//!    raw.githubusercontent.com) compiled with gcc 15.2.0 against stub
//!    libavutil headers runs a fixed 10800-case table; the FNV-1a-64
//!    hashes of the full output buffers are embedded in
//!    `snow_dwt_golden.txt`.  The Rust port replays the *identical* case
//!    table (same LCG seeds, same fill modes, same hashing) and must
//!    reproduce every hash bit-for-bit.  The C oracle was verified
//!    `-O2` == `-O0` (identical SHA-256) before embedding.
//!
//!    The case table covers:
//!    * `dwt`   — `ff_spatial_dwt` (5/3 and 9/7 decompose), 28 (w,h)
//!      shapes, all valid decomposition counts, strides {w, w+1, w+8},
//!      fill modes {random, edge-values, small-random}.
//!    * `idwt`  — `ff_spatial_idwt` (flat compose), same coverage.
//!    * `idwtb` — `ff_spatial_idwt_buffered_init` +
//!      `ff_spatial_idwt_buffered_slice` (slice-buffered compose, the
//!      decoder path), full and half-filled pools.
//!    * `sb`    — `SliceBuffer` lifecycle with pool reuse (load / release
//!      / flush / destroy, internal slot state).
//!    * `w`     — `ff_w53_32_c` / `ff_w97_32_c` / 8/16-wide variants
//!      (motion-estimation DWT scoring).
//!    * `ia`    — `ff_snow_inner_add_yblock_c` (OBMC accumulation,
//!      `add` = 0 and 1).
//!    * `hdr`   — the `snow_dwt.h` inline helpers (interleave
//!      header/footer, lift lead-out, liftS lead-out).
//!
//! 2. **5/3 round-trip** (`roundtrip_53_*`): the reversible 5/3 transform
//!    must satisfy `idwt(dwt(x)) == x` exactly (the lossless Snow path).
//!
//! 3. **Live FFmpeg 9.1** (`ffmpeg_*`): walks PATH for a real ffmpeg 9.1
//!    (skipping binaries whose `-version` mentions "rustmpeg"), checks the
//!    `snow` codec is present, and verifies the 5/3 lossless
//!    (`-pred dwt53 -qscale 0`) encode→decode round-trip is pixel-exact.
//!    Skipped when no ffmpeg 9.1 is found.
//!
//! # Documented limits
//!
//! * `w_c` reads uninitialised stack `tmp` upstream when `h != w` (real
//!   usage is `w == h`).  Both the C oracle (built with
//!   `-ftrivial-auto-var-init=zero`) and the Rust port zero-initialise
//!   `tmp`, so the `h != w` cases are deterministic and match.
//! * The C oracle stubs `av_assert1`/`av_assert2` to no-ops (FFmpeg
//!   `ASSERT_LEVEL == 0`) and `av_assert0` to abort; the Rust port uses
//!   `debug_assert!` / `assert!` respectively.

use rustmpeg_codecs_video::snow_dwt::{
    ff_spatial_dwt, ff_spatial_idwt, ff_spatial_idwt_buffered_init, ff_spatial_idwt_buffered_slice,
    ff_snow_inner_add_yblock_c, ff_w53_32_c, ff_w97_32_c, w53_16_c, w53_8_c, w97_16_c, w97_8_c,
    snow_interleave_line_footer, snow_interleave_line_header, snow_horizontal_compose_liftS_lead_out,
    snow_horizontal_compose_lift_lead_out, DwtCompose, MAX_DECOMPOSITIONS, SliceBuffer, SnowDWTContext,
    DWT_53, W_AM, W_AO, W_AS, W_BM, W_BO, W_BS, W_CM, W_CO, W_CS, W_DM, W_DO, W_DS,
};
use std::path::PathBuf;
use std::process::Command;

/// FNV-1a-64 offset basis.
const FNV_BASIS: u64 = 1469598103934665603;
/// FNV-1a-64 prime.
const FNV_PRIME: u64 = 1099511628211;

// ---------------------------------------------------------------------------
// FNV-1a-64 (streaming, byte-exact with the C oracle)
// ---------------------------------------------------------------------------

fn fnv_update(h: &mut u64, bytes: &[u8]) {
    for &b in bytes {
        *h ^= b as u64;
        *h = h.wrapping_mul(FNV_PRIME);
    }
}

fn fnv_i32(h: &mut u64, buf: &[i32]) {
    for &v in buf {
        fnv_update(h, &v.to_ne_bytes());
    }
}

fn fnv_i16(h: &mut u64, buf: &[i16]) {
    for &v in buf {
        fnv_update(h, &v.to_ne_bytes());
    }
}

fn fnv_u8(h: &mut u64, buf: &[u8]) {
    fnv_update(h, buf);
}

fn fnv_i32_scalar(h: &mut u64, v: i32) {
    fnv_update(h, &v.to_ne_bytes());
}

// ---------------------------------------------------------------------------
// Deterministic LCG fill (Numerical Recipes constants, identical to driver.c)
// ---------------------------------------------------------------------------

#[inline]
fn lcg_step(st: &mut u32) -> u32 {
    *st = st.wrapping_mul(1664525).wrapping_add(1013904223);
    *st
}

fn fill_i32(buf: &mut [i32], mode: u32, seed: u32) {
    let mut st = seed;
    if mode == 1 {
        const EV: [i32; 8] = [0, 1, -1, 1 << 30, -(1 << 30), 1 << 16, -(1 << 16), 2];
        for (i, v) in buf.iter_mut().enumerate() {
            *v = EV[i & 7];
        }
    } else if mode == 2 {
        for v in buf.iter_mut() {
            *v = (lcg_step(&mut st) % 2001) as i32 - 1000;
        }
    } else if mode == 3 {
        for (i, v) in buf.iter_mut().enumerate() {
            *v = (i % 17) as i32 - 8;
        }
    } else {
        for v in buf.iter_mut() {
            *v = lcg_step(&mut st) as i32;
        }
    }
}

fn fill_i16(buf: &mut [i16], mode: u32, seed: u32) {
    let mut st = seed;
    if mode == 1 {
        const EV: [i16; 8] = [0, 1, -1, 32767, -32768, 16384, -16384, 2];
        for (i, v) in buf.iter_mut().enumerate() {
            *v = EV[i & 7];
        }
    } else if mode == 2 {
        for v in buf.iter_mut() {
            *v = (lcg_step(&mut st) % 2001).wrapping_sub(1000) as i16;
        }
    } else if mode == 3 {
        for (i, v) in buf.iter_mut().enumerate() {
            *v = ((i % 17) as u32).wrapping_sub(8) as i16;
        }
    } else {
        for v in buf.iter_mut() {
            *v = lcg_step(&mut st) as i16;
        }
    }
}

fn fill_u8(buf: &mut [u8], mode: u32, seed: u32) {
    let mut st = seed;
    if mode == 1 {
        const EV: [u8; 8] = [0, 255, 1, 128, 254, 2, 127, 3];
        for (i, v) in buf.iter_mut().enumerate() {
            *v = EV[i & 7];
        }
    } else if mode == 2 {
        for v in buf.iter_mut() {
            *v = (lcg_step(&mut st) % 256) as u8;
        }
    } else if mode == 3 {
        for (i, v) in buf.iter_mut().enumerate() {
            *v = (i % 256) as u8;
        }
    } else {
        for v in buf.iter_mut() {
            *v = lcg_step(&mut st) as u8;
        }
    }
}

// ---------------------------------------------------------------------------
// Case runners — 1:1 mirrors of driver.c
// ---------------------------------------------------------------------------

fn run_dwt(type_: i32, w: i32, h: i32, stride: i32, dec: i32, fill: u32) -> u64 {
    let bufsz = (h as usize) * (stride as usize);
    let mut buffer = vec![0i32; bufsz];
    let mut temp = vec![0i32; w as usize];
    fill_i32(&mut buffer, fill, 0x1234_5678);
    fill_i32(&mut temp, fill, 0x9ABC_DEF0);
    ff_spatial_dwt(&mut buffer, &mut temp, w, h, stride, type_, dec);
    let mut hsh = FNV_BASIS;
    fnv_i32(&mut hsh, &buffer);
    fnv_i32(&mut hsh, &temp);
    hsh
}

fn run_idwt(type_: i32, w: i32, h: i32, stride: i32, dec: i32, fill: u32) -> u64 {
    let bufsz = (h as usize) * (stride as usize);
    let mut buffer = vec![0i16; bufsz];
    let mut temp = vec![0i16; w as usize];
    fill_i16(&mut buffer, fill, 0x1234_5678);
    fill_i16(&mut temp, fill, 0x9ABC_DEF0);
    ff_spatial_idwt(&mut buffer, &mut temp, w, h, stride, type_, dec);
    let mut hsh = FNV_BASIS;
    fnv_i16(&mut hsh, &buffer);
    fnv_i16(&mut hsh, &temp);
    hsh
}

fn run_idwt_buffered(
    type_: i32,
    w: i32,
    h: i32,
    dec: i32,
    fill: u32,
    maxlines: i32,
    fill_partial: u32,
) -> u64 {
    let mut sb = SliceBuffer::new();
    sb.init(h, maxlines, w).expect("slice_buffer init");
    for y in 0..h {
        let slot = sb.get_line(y);
        let off = sb.line_off(slot);
        let lw = w as usize;
        {
            let pool = sb.pool_mut();
            if fill_partial == 0 || (y & 1) == 0 {
                fill_i16(&mut pool[off..off + lw], fill, 0x1234_5678u32.wrapping_add(y as u32));
            } else {
                for v in &mut pool[off..off + lw] {
                    *v = 0;
                }
            }
        }
    }
    let mut temp = vec![0i16; w as usize];
    fill_i16(&mut temp, fill, 0x9ABC_DEF0);
    let dsp = SnowDWTContext::new();
    let mut cs = [DwtCompose::default(); MAX_DECOMPOSITIONS as usize];
    ff_spatial_idwt_buffered_init(&mut cs, &mut sb, w, h, 1, type_, dec);
    let mut y = 0;
    while y < h {
        ff_spatial_idwt_buffered_slice(&dsp, &mut cs, &mut sb, &mut temp, w, h, 1, type_, dec, y);
        y += 4;
    }
    let mut hsh = FNV_BASIS;
    for y in 0..h {
        let slot = sb.get_line(y);
        let off = sb.line_off(slot);
        let lw = w as usize;
        let pool = sb.pool();
        fnv_i16(&mut hsh, &pool[off..off + lw]);
    }
    fnv_i16(&mut hsh, &temp);
    sb.destroy();
    hsh
}

fn run_slice_buffer(line_count: i32, maxlines: i32, line_width: i32, fill: u32) -> u64 {
    let mut sb = SliceBuffer::new();
    sb.init(line_count, maxlines, line_width).expect("slice_buffer init");
    let mut hsh = FNV_BASIS;
    // Phase 1: incremental load, seed A.
    let mut oldest = 0i32;
    let mut loaded_count = 0i32;
    for y in 0..line_count {
        if loaded_count == maxlines {
            sb.release_line(oldest);
            oldest += 1;
            loaded_count -= 1;
        }
        let slot = sb.get_line(y);
        let off = sb.line_off(slot);
        let lw = sb.line_width() as usize;
        let pool = sb.pool_mut();
        fill_i16(&mut pool[off..off + lw], fill, 0x1111_1111u32.wrapping_add(y as u32));
        fnv_i16(&mut hsh, &pool[off..off + lw]);
        loaded_count += 1;
    }
    // Phase 2: flush, reload incrementally, seed B.
    sb.flush();
    oldest = 0;
    loaded_count = 0;
    for y in 0..line_count {
        if loaded_count == maxlines {
            sb.release_line(oldest);
            oldest += 1;
            loaded_count -= 1;
        }
        let slot = sb.get_line(y);
        let off = sb.line_off(slot);
        let lw = sb.line_width() as usize;
        let pool = sb.pool_mut();
        fill_i16(&mut pool[off..off + lw], fill, 0x7777_7777u32.wrapping_add(y as u32));
        fnv_i16(&mut hsh, &pool[off..off + lw]);
        loaded_count += 1;
    }
    // Deterministic internal state (never raw pointers).
    fnv_i32_scalar(&mut hsh, sb.data_stack_top());
    for y in 0..line_count {
        fnv_i32_scalar(&mut hsh, (sb.line_slot(y) != -1) as i32);
    }
    for i in 0..maxlines {
        fnv_i32_scalar(&mut hsh, (sb.data_stack_slot(i) != -1) as i32);
    }
    sb.destroy();
    hsh
}

fn run_w(which: i32, size: i32, h: i32, stride: i32, fill: u32) -> u64 {
    let bufsz = ((h - 1) as usize) * (stride as usize) + (size as usize);
    let mut pix1 = vec![0u8; bufsz];
    let mut pix2 = vec![0u8; bufsz];
    fill_u8(&mut pix1, fill, 0x1234_5678);
    fill_u8(&mut pix2, fill, 0x9ABC_DEF0);
    let r = match (which, size) {
        (0, 8) => w53_8_c(&pix1, &pix2, stride, h),
        (0, 16) => w53_16_c(&pix1, &pix2, stride, h),
        (0, _) => ff_w53_32_c(&pix1, &pix2, stride, h),
        (_, 8) => w97_8_c(&pix1, &pix2, stride, h),
        (_, 16) => w97_16_c(&pix1, &pix2, stride, h),
        (_, _) => ff_w97_32_c(&pix1, &pix2, stride, h),
    };
    let mut hsh = FNV_BASIS;
    fnv_i32_scalar(&mut hsh, r);
    hsh
}

fn run_inner_add(
    fill: u32,
    add: i32,
    b_w: i32,
    b_h: i32,
    src_stride: i32,
    obmc_stride: i32,
    src_x: i32,
) -> u64 {
    let obmc_sz = ((b_h - 1) as usize) * (obmc_stride as usize)
        + (obmc_stride as usize) * ((obmc_stride >> 1) as usize)
        + ((obmc_stride >> 1) as usize)
        + (b_w as usize);
    let blk_sz = (b_h as usize) * (src_stride as usize);
    let line_width = (src_x + b_w + 8) as usize;
    let pool_sz = (b_h as usize) * line_width;
    let mut obmc = vec![0u8; obmc_sz];
    let mut block = [
        vec![0u8; blk_sz],
        vec![0u8; blk_sz],
        vec![0u8; blk_sz],
        vec![0u8; blk_sz],
    ];
    let mut dst8 = vec![0u8; blk_sz];
    let mut pool = vec![0i16; pool_sz];
    fill_u8(&mut obmc, fill, 0x1234_5678);
    for (i, b) in block.iter_mut().enumerate() {
        fill_u8(b, fill, 0x2222_2222u32.wrapping_add(i as u32));
    }
    fill_u8(&mut dst8, fill, 0x9ABC_DEF0);
    fill_i16(&mut pool, fill, 0x3333_3333);
    let line_offsets: Vec<usize> = (0..b_h as usize)
        .map(|y| y * line_width)
        .collect();
    let block_refs: [&[u8]; 4] = [&block[0], &block[1], &block[2], &block[3]];
    ff_snow_inner_add_yblock_c(
        &obmc, obmc_stride, block_refs, b_w, b_h, src_x, src_stride, &mut pool, &line_offsets, add,
        &mut dst8,
    );
    let mut hsh = FNV_BASIS;
    fnv_i16(&mut hsh, &pool);
    fnv_u8(&mut hsh, &dst8);
    hsh
}

fn run_header(which: i32, width: i32, fill: u32, variant: i32) -> u64 {
    let mut low = vec![0i16; (2 * width + 16) as usize];
    let mut high = vec![0i16; (width + 16) as usize];
    let mut src = vec![0i16; (width + 16) as usize];
    let mut r#ref = vec![0i16; (width + 16) as usize];
    let mut dst = vec![0i16; (width + 16) as usize];
    fill_i16(&mut low, fill, 0x1234_5678);
    fill_i16(&mut high, fill, 0x9ABC_DEF0);
    fill_i16(&mut src, fill, 0x2222_2222);
    fill_i16(&mut r#ref, fill, 0x3333_3333);
    fill_i16(&mut dst, fill, 0x4444_4444);
    let mut hsh = FNV_BASIS;
    if which == 0 {
        let mut i = 0i32;
        snow_interleave_line_header(&mut i, width, &mut low, &high);
        if variant != 1 {
            snow_interleave_line_footer(&mut i, &mut low, &high);
        }
        fnv_i16(&mut hsh, &low);
    } else if which == 1 {
        const MUL: [i32; 6] = [W_AM, W_BM, W_CM, W_DM, -1, 1];
        const ADD: [i32; 6] = [W_AO, W_BO, W_CO, W_DO, 0, 2];
        const SHIFT: [i32; 6] = [W_AS, W_BS, W_CS, W_DS, 1, 2];
        const LH: [i32; 6] = [1, 0, 1, 0, 1, 0];
        let v = (variant % 6) as usize;
        let start = (variant / 6) % 2;
        let w = (width >> 1) - 1 + (LH[v] & width);
        snow_horizontal_compose_lift_lead_out(
            start, &mut dst, &src, &r#ref, width, w, LH[v], MUL[v], ADD[v], SHIFT[v],
        );
        fnv_i16(&mut hsh, &dst);
    } else {
        let w = (width >> 1) - 1;
        let start = variant % 2;
        snow_horizontal_compose_liftS_lead_out(start, &mut dst, &src, &r#ref, width, w);
        fnv_i16(&mut hsh, &dst);
    }
    hsh
}

// ---------------------------------------------------------------------------
// C-reference golden replay
// ---------------------------------------------------------------------------

const GOLDEN: &str = include_str!("snow_dwt_golden.txt");

fn replay_c_golden() {
    let mut fails = 0u32;
    let mut total = 0u32;
    for line in GOLDEN.lines().filter(|l| !l.trim().is_empty()) {
        let tokens: Vec<&str> = line.split_whitespace().collect();
        let name = tokens[0];
        let expect = u64::from_str_radix(tokens[tokens.len() - 1], 16).unwrap_or_else(|_| {
            panic!("bad hash in line: {line}")
        });
        let p: Vec<i32> = tokens[1..tokens.len() - 1]
            .iter()
            .map(|s| s.parse().unwrap_or_else(|_| panic!("bad param in line: {line}")))
            .collect();
        let got = match name {
            "dwt" => run_dwt(p[0], p[1], p[2], p[3], p[4], p[5] as u32),
            "idwt" => run_idwt(p[0], p[1], p[2], p[3], p[4], p[5] as u32),
            "idwtb" => run_idwt_buffered(p[0], p[1], p[2], p[3], p[4] as u32, p[5], p[6] as u32),
            "sb" => run_slice_buffer(p[0], p[1], p[2], p[3] as u32),
            "w" => run_w(p[0], p[1], p[2], p[3], p[4] as u32),
            "ia" => run_inner_add(p[0] as u32, p[1], p[2], p[3], p[4], p[5], p[6]),
            "hdr" => run_header(p[0], p[1], p[2] as u32, p[3]),
            other => panic!("unknown case {other}"),
        };
        total += 1;
        if got != expect {
            if fails < 20 {
                eprintln!(
                    "C-ORACLE MISMATCH {line}: expect {expect:016x} got {got:016x}"
                );
            }
            fails += 1;
        }
    }
    assert_eq!(fails, 0, "C reference golden mismatches ({total} cases)");
}

#[test]
fn oracle_c_reference() {
    replay_c_golden();
}

// ---------------------------------------------------------------------------
// 5/3 round-trip (reversibility)
// ---------------------------------------------------------------------------

fn roundtrip_53(w: i32, h: i32, dec: i32, fill: u32, seed: u32) {
    let mut buf = vec![0i32; (w * h) as usize];
    fill_i32(&mut buf, fill, seed);
    // Keep the input small so the 5/3 coefficients fit i16 (lossless path).
    for v in buf.iter_mut() {
        *v = (*v).wrapping_rem(17) - 8;
    }
    let original: Vec<i16> = buf.iter().map(|v| *v as i16).collect();
    let mut temp = vec![0i32; w as usize];
    ff_spatial_dwt(&mut buf, &mut temp, w, h, w, DWT_53, dec);
    let mut buf16: Vec<i16> = buf.iter().map(|v| *v as i16).collect();
    let mut temp16 = vec![0i16; w as usize];
    ff_spatial_idwt(&mut buf16, &mut temp16, w, h, w, DWT_53, dec);
    assert_eq!(
        buf16, original,
        "5/3 round-trip mismatch w={w} h={h} dec={dec} fill={fill}"
    );
}

#[test]
fn roundtrip_53_square() {
    for &(w, h, dec) in &[
        (2, 2, 1),
        (4, 4, 1),
        (4, 4, 2),
        (8, 8, 1),
        (8, 8, 3),
        (16, 16, 4),
        (32, 32, 4),
        (3, 3, 1),
        (5, 5, 1),
        (7, 7, 2),
        (9, 9, 2),
        (17, 17, 1),
        (33, 33, 1),
    ] {
        for fill in 0..3u32 {
            roundtrip_53(w, h, dec, fill, 0x1234_5678);
        }
    }
}

#[test]
fn roundtrip_53_rect() {
    for &(w, h, dec) in &[
        (2, 16, 1),
        (16, 2, 1),
        (4, 32, 2),
        (32, 4, 2),
        (8, 24, 1),
        (24, 8, 1),
        (12, 20, 1),
        (20, 12, 1),
    ] {
        for fill in 0..3u32 {
            roundtrip_53(w, h, dec, fill, 0x9ABC_DEF0);
        }
    }
}

// ---------------------------------------------------------------------------
// Live FFmpeg 9.1 oracle (walk PATH, skip rustmpeg builds)
// ---------------------------------------------------------------------------

fn find_ffmpeg_bin(name: &str) -> Option<(PathBuf, String)> {
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        for fname in [format!("{name}.exe"), name.to_string()] {
            let p = dir.join(&fname);
            if !p.is_file() {
                continue;
            }
            let Ok(out) = Command::new(&p).arg("-version").output() else {
                continue;
            };
            let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
            let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
            let all = format!("{stdout}{stderr}");
            if all.contains("rustmpeg") {
                continue;
            }
            let version = all.lines().next().unwrap_or("").to_string();
            if !version.contains("9.1") {
                continue;
            }
            return Some((p, version));
        }
    }
    None
}

#[test]
fn ffmpeg_snow_codec_present() {
    let Some((ffmpeg, version)) = find_ffmpeg_bin("ffmpeg") else {
        eprintln!("skip: no real ffmpeg 9.1 on PATH");
        return;
    };
    eprintln!("ffmpeg oracle: {version}");
    let out = Command::new(&ffmpeg)
        .args(["-hide_banner", "-codecs"])
        .output()
        .expect("run ffmpeg -codecs");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let snow = stdout
        .lines()
        .find(|l| {
            let toks: Vec<&str> = l.split_whitespace().collect();
            toks.len() >= 2 && toks[1] == "snow"
        })
        .expect("snow codec line");
    // D = decoder, E = encoder, V = video, L = lossless, S = slice threads.
    assert!(
        snow.contains('D') && snow.contains('E'),
        "snow codec flags unexpected: {snow}"
    );
    assert!(snow.contains('L'), "snow should be lossless-capable: {snow}");
}

#[test]
fn ffmpeg_snow_dwt53_lossless_roundtrip() {
    let Some((ffmpeg, version)) = find_ffmpeg_bin("ffmpeg") else {
        eprintln!("skip: no real ffmpeg 9.1 on PATH");
        return;
    };
    eprintln!("ffmpeg oracle: {version}");
    let dir = std::env::temp_dir().join(format!("rustmpeg_snow_dwt_{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("scratch dir");
    let w = 64i32;
    let h = 64i32;
    // Deterministic yuv420p gradient (luma + both chroma planes).
    let mut raw = Vec::with_capacity((w * h * 3 / 2) as usize);
    for y in 0..h {
        for x in 0..w {
            raw.push((x * 4 + y * 2) as u8);
        }
    }
    for _ in 0..2 {
        for y in 0..h / 2 {
            for x in 0..w / 2 {
                raw.push((x * 8 + y * 4) as u8);
            }
        }
    }
    let in_yuv = dir.join("in.yuv");
    let nut = dir.join("out.nut");
    let dec_yuv = dir.join("dec.yuv");
    std::fs::write(&in_yuv, &raw).expect("write in.yuv");
    let status = Command::new(&ffmpeg)
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "yuv420p",
            "-s",
            "64x64",
            "-i",
        ])
        .arg(&in_yuv)
        .args([
            "-c:v",
            "snow",
            "-pred",
            "dwt53",
            "-qscale",
            "0",
            "-f",
            "nut",
            "-y",
        ])
        .arg(&nut)
        .status()
        .expect("encode");
    assert!(status.success(), "ffmpeg snow encode failed");
    let status = Command::new(&ffmpeg)
        .args(["-hide_banner", "-loglevel", "error", "-i"])
        .arg(&nut)
        .args(["-pix_fmt", "yuv420p", "-y"])
        .arg(&dec_yuv)
        .status()
        .expect("decode");
    assert!(status.success(), "ffmpeg snow decode failed");
    let dec = std::fs::read(&dec_yuv).expect("read dec.yuv");
    assert_eq!(
        dec, raw,
        "snow dwt53 lossless round-trip not pixel-exact"
    );
    let _ = std::fs::remove_dir_all(&dir);
}
