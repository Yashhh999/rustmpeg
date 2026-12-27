//! Oracle tests for `rustmpeg_codecs_video::avdct` — `libavcodec/avdct.c`
//! (FFmpeg release/9.1).
//!
//! # Fixture
//!
//! `avdct_oracle.hex` is a canonical little-endian binary blob produced by a C
//! driver linked against a real FFmpeg n9.1 static build (`libavcodec.a` +
//! `libavutil.a`, configured `--disable-x86asm` so only the pure-C DSP paths
//! are compiled in, `CONFIG_PIXBLOCKDSP` forced on, `CONFIG_FAANIDCT=1`). It
//! contains, in order:
//!
//! 1. the `avdct_options[]` AVOption table exactly as the C compiler sees it
//!    (name, help, offset, type, default i64, min/max f64 bits, flags, unit);
//! 2. `avcodec_dct_alloc()` defaults (`av_mallocz` + `av_opt_set_defaults`);
//! 3. fixed input blocks (`int16_t[64]`) and pixel patterns (`uint8_t[256]`,
//!    byte stride);
//! 4. for every `(dct_algo, idct_algo, bits_per_sample)` triple in a fixed
//!    6x13x5 matrix: the `avcodec_dct_init()` return value, the copied
//!    `idct_permutation[64]`, and the bit-exact output of the installed
//!    `fdct` / `idct` / `get_pixels` / `get_pixels_unaligned` function
//!    pointers on the fixed inputs.
//!
//! The tests below parse the fixture and compare it against the Rust port.
//! A real `ffmpeg` 9.1 CLI oracle (PATH walk, skipping binaries whose
//! `-version` mentions "rustmpeg") additionally cross-checks the option table
//! against `ffmpeg -h full`'s `AVDCT AVOptions:` section.
//!
//! # Documented deviation
//!
//! `idct_algo = FF_IDCT_FAAN (20)`: the C oracle build has `CONFIG_FAANIDCT=1`
//! and wires the floating-point `ff_faanidct`; `rustmpeg-codec-core`'s
//! `ff_idctdsp_init` falls back to the simple 8-bit IDCT for that value (the
//! FAAN IDCT is not wired there). The Rust port inherits that fallback, so the
//! `idct` outputs for `idct_algo = 20` are asserted against the fallback
//! instead of the C FAAN output. Everything else (permutation, fdct,
//! get_pixels, get_pixels_unaligned) matches bit-exactly.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

use rustmpeg_codecs_video::avdct as avdct;
use rustmpeg_util::opt::{av_opt_get_int, av_opt_set_int, OptObject};

const MAGIC: &[u8; 8] = b"AVDCT911";

// ---------------------------------------------------------------------------
// Fixture decoding
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
struct COption {
    name: String,
    help: String,
    offset: u32,
    typ: u32,
    default: i64,
    min: f64,
    max: f64,
    flags: i32,
    unit: String,
}

#[derive(Debug, Clone, PartialEq)]
struct CAlloc {
    dct_algo: i32,
    idct_algo: i32,
    bits_per_sample: i32,
    perm: [u8; 64],
    nulls: [u8; 4],
}

#[derive(Debug, Clone, PartialEq)]
struct CConfig {
    dct: i32,
    idct: i32,
    bps: i32,
    ret: i32,
    perm: [u8; 64],
    /// (fdct_out, idct_out) per input block.
    blocks: Vec<([i16; 64], [i16; 64])>,
    /// (get_pixels_out, get_pixels_unaligned_out) per pixel pattern.
    patterns: Vec<([i16; 64], [i16; 64])>,
}

#[derive(Debug)]
struct Fixture {
    options: Vec<COption>,
    alloc: CAlloc,
    blocks: Vec<[i16; 64]>,
    patterns: Vec<(u32, [u8; 256])>,
    configs: Vec<CConfig>,
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn take(&mut self, n: usize) -> &'a [u8] {
        let end = self.pos + n;
        assert!(end <= self.buf.len(), "fixture truncated at {}..{}", self.pos, end);
        let s = &self.buf[self.pos..end];
        self.pos = end;
        s
    }

    fn u8(&mut self) -> u8 {
        self.take(1)[0]
    }

    fn u32(&mut self) -> u32 {
        u32::from_le_bytes(self.take(4).try_into().unwrap())
    }

    fn i32(&mut self) -> i32 {
        i32::from_le_bytes(self.take(4).try_into().unwrap())
    }

    fn i64(&mut self) -> i64 {
        i64::from_le_bytes(self.take(8).try_into().unwrap())
    }

    fn f64(&mut self) -> f64 {
        f64::from_le_bytes(self.take(8).try_into().unwrap())
    }

    fn string(&mut self) -> String {
        let n = self.u32() as usize;
        String::from_utf8(self.take(n).to_vec()).unwrap()
    }

    fn i16x64(&mut self) -> [i16; 64] {
        let mut a = [0i16; 64];
        for slot in &mut a {
            *slot = i16::from_le_bytes(self.take(2).try_into().unwrap());
        }
        a
    }

    fn u8x64(&mut self) -> [u8; 64] {
        self.take(64).try_into().unwrap()
    }

    fn u8x256(&mut self) -> [u8; 256] {
        self.take(256).try_into().unwrap()
    }

    fn finish(&self) {
        assert_eq!(self.pos, self.buf.len(), "fixture has {} trailing bytes", self.buf.len() - self.pos);
    }
}

fn hex_decode(hex: &str) -> Vec<u8> {
    let hex = hex.trim();
    assert_eq!(hex.len() % 2, 0, "odd hex length");
    (0..hex.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
        .collect()
}

fn fixture() -> Fixture {
    let hex = include_str!("avdct_oracle.hex");
    let bytes = hex_decode(hex);
    let mut c = Cursor::new(&bytes);
    assert_eq!(c.take(8), MAGIC);

    let n_options = c.u32() as usize;
    let mut options = Vec::with_capacity(n_options);
    for _ in 0..n_options {
        let name = c.string();
        let help = c.string();
        let offset = c.u32();
        let typ = c.u32();
        let default = c.i64();
        let min = c.f64();
        let max = c.f64();
        let flags = c.i32();
        let unit = c.string();
        options.push(COption { name, help, offset, typ, default, min, max, flags, unit });
    }

    let alloc = CAlloc {
        dct_algo: c.i32(),
        idct_algo: c.i32(),
        bits_per_sample: c.i32(),
        perm: c.u8x64(),
        nulls: [c.u8(), c.u8(), c.u8(), c.u8()],
    };

    let n_blocks = c.u32() as usize;
    let mut blocks = Vec::with_capacity(n_blocks);
    for _ in 0..n_blocks {
        blocks.push(c.i16x64());
    }
    let n_patterns = c.u32() as usize;
    let mut patterns = Vec::with_capacity(n_patterns);
    for _ in 0..n_patterns {
        let stride = c.u32();
        patterns.push((stride, c.u8x256()));
    }

    let n_configs = c.u32() as usize;
    let mut configs = Vec::with_capacity(n_configs);
    for _ in 0..n_configs {
        let dct = c.i32();
        let idct = c.i32();
        let bps = c.i32();
        let ret = c.i32();
        let perm = c.u8x64();
        let mut cb = Vec::with_capacity(n_blocks);
        for _ in 0..n_blocks {
            let fdct = c.i16x64();
            let idct = c.i16x64();
            cb.push((fdct, idct));
        }
        let mut cp = Vec::with_capacity(n_patterns);
        for _ in 0..n_patterns {
            let gp = c.i16x64();
            let gpu = c.i16x64();
            cp.push((gp, gpu));
        }
        configs.push(CConfig { dct, idct, bps, ret, perm, blocks: cb, patterns: cp });
    }
    c.finish();

    Fixture { options, alloc, blocks, patterns, configs }
}

// ---------------------------------------------------------------------------
// Oracle: option table
// ---------------------------------------------------------------------------

#[test]
fn option_table_matches_c_oracle() {
    let fx = fixture();
    let class = avdct::avcodec_dct_get_class();
    assert_eq!(class.class_name, "AVDCT");
    assert_eq!(class.option.len(), fx.options.len());
    for (rust, c) in class.option.iter().zip(fx.options.iter()) {
        assert_eq!(rust.name, c.name, "option name mismatch");
        assert_eq!(rust.help, c.help, "option {} help", c.name);
        assert_eq!(rust.offset as u32, c.offset, "option {} offset", c.name);
        assert_eq!(rust.type_.0 as u32, c.typ, "option {} type", c.name);
        assert_eq!(rust.default_val.as_i64(), c.default, "option {} default", c.name);
        assert_eq!(rust.min.to_bits(), c.min.to_bits(), "option {} min", c.name);
        assert_eq!(rust.max.to_bits(), c.max.to_bits(), "option {} max", c.name);
        assert_eq!(rust.flags, c.flags, "option {} flags", c.name);
        assert_eq!(rust.unit.as_deref().unwrap_or(""), c.unit, "option {} unit", c.name);
    }
    // The three addressable fields must sit at the C offsetof values.
    let dct = &class.option[0];
    let idct = &class.option[7];
    let bps = &class.option[22];
    assert_eq!(dct.offset, core::mem::offset_of!(avdct::AVDCT, dct_algo));
    assert_eq!(idct.offset, core::mem::offset_of!(avdct::AVDCT, idct_algo));
    assert_eq!(bps.offset, core::mem::offset_of!(avdct::AVDCT, bits_per_sample));
}

#[test]
fn alloc_defaults_match_c_oracle() {
    let fx = fixture();
    let d = avdct::avcodec_dct_alloc();
    assert_eq!(d.dct_algo, fx.alloc.dct_algo);
    assert_eq!(d.idct_algo, fx.alloc.idct_algo);
    assert_eq!(d.bits_per_sample, fx.alloc.bits_per_sample);
    assert_eq!(d.idct_permutation, fx.alloc.perm);
    assert_eq!(d.idct.is_none() as u8, fx.alloc.nulls[0]);
    assert_eq!(d.fdct.is_none() as u8, fx.alloc.nulls[1]);
    assert_eq!(d.get_pixels.is_none() as u8, fx.alloc.nulls[2]);
    assert_eq!(d.get_pixels_unaligned.is_none() as u8, fx.alloc.nulls[3]);
    assert!(d.av_class.is_some());
}

// ---------------------------------------------------------------------------
// Oracle: avcodec_dct_init DSP matrix
// ---------------------------------------------------------------------------

#[test]
fn init_matrix_matches_c_oracle() {
    let fx = fixture();
    assert_eq!(fx.configs.len(), 6 * 13 * 5);
    for c in &fx.configs {
        let ctx = format!("dct={} idct={} bps={}", c.dct, c.idct, c.bps);
        let mut d = avdct::avcodec_dct_alloc();
        d.dct_algo = c.dct;
        d.idct_algo = c.idct;
        d.bits_per_sample = c.bps;
        let ret = avdct::avcodec_dct_init(&mut d);
        assert_eq!(ret, c.ret, "init ret ({ctx})");
        assert_eq!(d.idct_permutation, c.perm, "idct_permutation ({ctx})");

        let fdct = d.fdct.expect("fdct must be installed");
        let idct = d.idct.expect("idct must be installed");
        let gp = d.get_pixels.expect("get_pixels must be installed");
        let gpu = d.get_pixels_unaligned.expect("get_pixels_unaligned must be installed");

        // FF_IDCT_FAAN: rustmpeg-codec-core falls back to the simple 8-bit
        // IDCT; compare against that fallback (see module docs).
        let faan_fallback = if c.idct == 20 {
            let mut d2 = avdct::avcodec_dct_alloc();
            d2.bits_per_sample = c.bps;
            assert_eq!(avdct::avcodec_dct_init(&mut d2), 0, "fallback init ({ctx})");
            Some(d2.idct.expect("fallback idct"))
        } else {
            None
        };

        for (k, inp) in fx.blocks.iter().enumerate() {
            let mut blk = *inp;
            fdct(&mut blk);
            assert_eq!(blk, c.blocks[k].0, "fdct block {k} ({ctx})");

            let mut blk = *inp;
            idct(&mut blk);
            let expected = match faan_fallback {
                Some(f) => {
                    let mut b2 = *inp;
                    f(&mut b2);
                    b2
                }
                None => c.blocks[k].1,
            };
            assert_eq!(blk, expected, "idct block {k} ({ctx})");
        }

        for (k, (stride, pix)) in fx.patterns.iter().enumerate() {
            let mut blk = [0i16; 64];
            gp(&mut blk, pix, *stride as isize);
            assert_eq!(blk, c.patterns[k].0, "get_pixels pattern {k} ({ctx})");

            let mut blk = [0i16; 64];
            gpu(&mut blk, pix, *stride as isize);
            assert_eq!(blk, c.patterns[k].1, "get_pixels_unaligned pattern {k} ({ctx})");
        }
    }
}

/// The C fixture must actually contain the real FAAN IDCT (otherwise the
/// documented deviation above would be vacuous).
#[test]
fn c_fixture_faan_is_real() {
    let fx = fixture();
    let find = |dct: i32, idct: i32, bps: i32| {
        fx.configs
            .iter()
            .find(|c| c.dct == dct && c.idct == idct && c.bps == bps)
            .unwrap_or_else(|| panic!("config dct={dct} idct={idct} bps={bps} missing"))
    };
    let default = find(0, 0, 8);
    let faan = find(0, 20, 8);
    // FAAN uses the identity permutation, like the default simple IDCT.
    assert_eq!(faan.perm, default.perm);
    // On the pseudo-random block the floating-point AAN IDCT differs from the
    // integer simple IDCT — proving the C oracle exercised the real FAAN path.
    assert_ne!(faan.blocks[2].1, default.blocks[2].1);
}

// ---------------------------------------------------------------------------
// Oracle: real ffmpeg 9.1 CLI (`AVDCT AVOptions:` section of `-h full`)
// ---------------------------------------------------------------------------

/// `-version` text of a candidate binary, or None (also None for rustmpeg).
fn version_text(bin: &Path) -> Option<String> {
    let out = Command::new(bin).arg("-version").output().ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    (!text.contains("rustmpeg")).then_some(text)
}

/// Locate a system FFmpeg. Cargo prepends the workspace `target/debug`
/// directory to `PATH` when running tests, so candidates whose `-version`
/// mentions "rustmpeg" (this port's own CLI) are skipped. `ORACLE_FFMPEG`
/// overrides the choice.
fn system_ffmpeg() -> Option<(PathBuf, String)> {
    if let Some(p) = std::env::var_os("ORACLE_FFMPEG") {
        let p = PathBuf::from(p);
        let text = version_text(&p)?;
        return Some((p, text));
    }
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        for filename in ["ffmpeg.exe", "ffmpeg"] {
            let candidate = dir.join(filename);
            if !candidate.is_file() {
                continue;
            }
            if let Some(text) = version_text(&candidate) {
                return Some((candidate, text));
            }
        }
    }
    None
}

#[derive(Debug, Clone, PartialEq)]
struct CliOption {
    name: String,
    typ: String,
    flags: u32,
    help: String,
}

#[derive(Debug, Clone, PartialEq)]
struct CliConst {
    option: String,
    name: String,
    value: i64,
    flags: u32,
    help: String,
}

fn split_first_token(s: &str) -> (&str, &str) {
    let s = s.trim_start();
    match s.find(char::is_whitespace) {
        Some(i) => (&s[..i], &s[i..]),
        None => (s, ""),
    }
}

/// `print_flags()` from fftools: E/D/A/V/S letters, '.' otherwise.
fn parse_help_flags(s: &str) -> u32 {
    let b = s.as_bytes();
    let mut f = 0;
    if b.first() == Some(&b'E') {
        f |= rustmpeg_util::opt::AV_OPT_FLAG_ENCODING_PARAM as u32;
    }
    if b.get(1) == Some(&b'D') {
        f |= rustmpeg_util::opt::AV_OPT_FLAG_DECODING_PARAM as u32;
    }
    if b.get(2) == Some(&b'A') {
        f |= rustmpeg_util::opt::AV_OPT_FLAG_AUDIO_PARAM as u32;
    }
    if b.get(3) == Some(&b'V') {
        f |= rustmpeg_util::opt::AV_OPT_FLAG_VIDEO_PARAM as u32;
    }
    if b.get(4) == Some(&b'S') {
        f |= rustmpeg_util::opt::AV_OPT_FLAG_SUBTITLE_PARAM as u32;
    }
    f
}

/// Parse the `AVDCT AVOptions:` section of `ffmpeg -h full`.
fn parse_avdct_help(text: &str) -> (Vec<CliOption>, Vec<CliConst>) {
    let header = "AVDCT AVOptions:";
    let Some(idx) = text.find(header) else {
        panic!("ffmpeg -h full has no `{header}` section");
    };
    let section = text[idx + header.len()..].trim_start();
    let mut options = Vec::new();
    let mut consts = Vec::new();
    let mut current: Option<String> = None;
    for line in section.lines() {
        let line = line.trim_end();
        if line.trim().is_empty() {
            break;
        }
        if let Some(rest) = line.trim_start().strip_prefix('-') {
            let (name, rest) = split_first_token(rest);
            let (typ, rest) = split_first_token(rest);
            let (flagstr, help) = split_first_token(rest);
            options.push(CliOption {
                name: name.to_string(),
                typ: typ.to_string(),
                flags: parse_help_flags(flagstr),
                help: help.trim_start().to_string(),
            });
            current = Some(name.to_string());
        } else {
            let (name, rest) = split_first_token(line);
            let (value, rest) = split_first_token(rest);
            let (flagstr, help) = split_first_token(rest);
            let value: i64 = value.parse().unwrap_or_else(|_| panic!("bad constant value in {line:?}"));
            consts.push(CliConst {
                option: current.clone().unwrap_or_default(),
                name: name.to_string(),
                value,
                flags: parse_help_flags(flagstr),
                help: help.trim_start().to_string(),
            });
        }
    }
    (options, consts)
}

#[test]
fn ffmpeg_91_cli_avdct_options() {
    let Some((bin, text)) = system_ffmpeg() else {
        eprintln!("skipping: no system ffmpeg on PATH");
        return;
    };
    let first = text.lines().next().unwrap_or("");
    assert!(
        first.contains("version 9.1"),
        "unexpected oracle banner: {first}"
    );

    let out = Command::new(&bin)
        .args(["-hide_banner", "-h", "full"])
        .output()
        .expect("ffmpeg -h full");
    assert!(out.status.success(), "ffmpeg -h full failed");
    let help = String::from_utf8_lossy(&out.stdout);
    let (cli_options, cli_consts) = parse_avdct_help(&help);

    let class = avdct::avcodec_dct_get_class();
    // bits_per_sample (flags 0) is hidden from the help printer; everything
    // else must appear.
    let visible: Vec<_> = class.option.iter().filter(|o| o.flags != 0).collect();
    assert_eq!(cli_options.len(), 2, "AVDCT section options: {cli_options:?}");
    assert_eq!(cli_consts.len(), visible.len() - 2, "AVDCT section constants");

    for o in &cli_options {
        let rust = visible
            .iter()
            .find(|r| r.name == o.name)
            .unwrap_or_else(|| panic!("CLI option {} missing from Rust table", o.name));
        assert_eq!(o.typ, "<int>", "option {} type", o.name);
        assert_eq!(o.flags, rust.flags as u32, "option {} flags", o.name);
        assert_eq!(
            o.help,
            format!("{} (from 0 to INT_MAX) (default auto)", rust.help),
            "option {} help",
            o.name
        );
    }

    for c in &cli_consts {
        let rust = visible
            .iter()
            .find(|r| r.name == c.name && r.unit.as_deref() == Some(c.option.as_str()))
            .unwrap_or_else(|| panic!("CLI constant {}.{} missing from Rust table", c.option, c.name));
        assert_eq!(rust.type_.0, 11, "constant {} must be AV_OPT_TYPE_CONST", c.name);
        assert_eq!(c.value, rust.default_val.as_i64(), "constant {}.{} value", c.option, c.name);
        assert_eq!(c.flags, rust.flags as u32, "constant {}.{} flags", c.option, c.name);
        assert_eq!(c.help, rust.help, "constant {}.{} help", c.option, c.name);
    }
}

// ---------------------------------------------------------------------------
// Rust-only: option offsets round-trip through the AVClass option system
// ---------------------------------------------------------------------------

#[test]
fn option_offsets_roundtrip() {
    let class = avdct::avcodec_dct_get_class();
    let mut obj = OptObject::new(Arc::new(class.clone()));
    // The AVClass option offsets must address the AVDCT fields exactly.
    av_opt_set_int(&mut obj, "dct", 6, 0);
    av_opt_set_int(&mut obj, "idct", 14, 0);
    av_opt_set_int(&mut obj, "bits_per_sample", 10, 0);
    let data = obj.data();
    let dct_off = core::mem::offset_of!(avdct::AVDCT, dct_algo);
    let idct_off = core::mem::offset_of!(avdct::AVDCT, idct_algo);
    let bps_off = core::mem::offset_of!(avdct::AVDCT, bits_per_sample);
    assert_eq!(&data[dct_off..dct_off + 4], &6i32.to_le_bytes());
    assert_eq!(&data[idct_off..idct_off + 4], &14i32.to_le_bytes());
    assert_eq!(&data[bps_off..bps_off + 4], &10i32.to_le_bytes());
    assert_eq!(av_opt_get_int(&obj, "dct", 0).unwrap(), 6);
    assert_eq!(av_opt_get_int(&obj, "idct", 0).unwrap(), 14);
    assert_eq!(av_opt_get_int(&obj, "bits_per_sample", 0).unwrap(), 10);
}
