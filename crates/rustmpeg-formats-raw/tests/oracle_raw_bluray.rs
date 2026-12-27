//! Differential oracle tests for the `BluRay` protocol port
//! (`rustmpeg_formats_raw::bluray`, upstream `libavformat/bluray.c`,
//! `FFmpeg` release/9.1).
//!
//! `bluray.c` is the `bluray:` `URLProtocol`: it wraps the external
//! libbluray library, opens a disc image, selects the longest playlist
//! and exposes the raw HDMV byte stream. There is no file format to
//! probe and no Blu-ray disc in CI, so the libbluray API surface is
//! mocked: [`MockBd`] implements [`BdApi`] over a disc description
//! parsed from the hex-embedded fixtures below, and the ported protocol
//! logic is driven exactly like the C code would drive libbluray.
//!
//! # Fixture format (little-endian)
//!
//! ```text
//! u8  flags      bit0 bluray_detected, bit1 aacs_detected, bit2 aacs_handled,
//!                bit3 libaacs_detected, bit4 bdplus_detected, bit5 bdplus_handled,
//!                bit6 disc_info_null (bd_get_disc_info returns NULL)
//! u8  num_titles
//! u16 title_null_mask   (bit i -> bd_get_title_info(i) returns NULL)
//! [num_titles] { u32 playlist, u64 duration }   (duration in 90 kHz ticks)
//! i32 select_playlist_ret
//! i32 select_angle_ret
//! i64 seek_chapter_ret
//! u64 title_size
//! u32 payload_len
//! [payload_len] payload bytes
//! ```
//!
//! Every scenario asserts the return codes, the exact `bd_*` call
//! sequence, the read data and the exact `av_log` message bodies (the C
//! format strings expanded; the `[bluray @ 0x...]` prefix is the default
//! log callback's job and is not part of the port).
//!
//! # Real ffprobe 9.1 oracles
//!
//! The Gyan full build on `PATH` is configured `--enable-libbluray`, so
//! the `bluray` protocol is registered. Three tests oracle against it
//! (skipped when no non-rustmpeg ffprobe is found):
//!
//! * `ffprobe -protocols` lists `bluray` (protocol name);
//! * `ffprobe -h full` renders the `bluray AVOptions:` block, compared
//!   byte-exact against `av_opt_show2` of the ported class (with one
//!   documented rustmpeg-util spacing normalization, see the test);
//! * `ffprobe -v error bluray:/<missing>` exits 1 with `bd_open() failed`
//!   / `I/O error`, matching the port's `AVERROR(EIO)` open failure.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap
)]

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process::Command;
use std::sync::{Arc, Mutex, MutexGuard};

use rustmpeg_formats_raw::bluray::{
    BLURAY_PROTOCOL_NAME, BdApi, BlurayContext, BlurayDiscInfo, BlurayOptFields, BlurayTitleInfo,
    bluray_close, bluray_open, bluray_option_class, bluray_option_object, bluray_read, bluray_seek,
    check_disc_info,
};
use rustmpeg_util::error::{AVERROR_EOF, AVERROR_OPTION_NOT_FOUND};
use rustmpeg_util::log::{AV_LOG_ERROR, AV_LOG_INFO, av_log_default_callback, av_log_set_callback};
use rustmpeg_util::opt::{
    AV_OPT_FLAG_DECODING_PARAM, AVOptionType, OptObject, av_opt_get_int, av_opt_set,
    av_opt_set_defaults, av_opt_show2,
};

// ---------------------------------------------------------------------------
// hex fixtures
// ---------------------------------------------------------------------------

/// 3 titles (100 s, 1 h, 2 h) -> longest (playlist 3) selected.
const BASIC_HEX: &str = "01 03 00 00 01 00 00 00 40 54 89 00 00 00 00 00 02 00 00 00 00 d9 4f 13 00 00 00 00 03 00 00 00 00 b2 9f 26 00 00 00 00 01 00 00 00 01 00 00 00 00 00 00 00 00 00 00 00 40 00 00 00 00 00 00 00 40 00 00 00 00 01 02 03 04 05 06 07 08 09 0a 0b 0c 0d 0e 0f 10 11 12 13 14 15 16 17 18 19 1a 1b 1c 1d 1e 1f 20 21 22 23 24 25 26 27 28 29 2a 2b 2c 2d 2e 2f 30 31 32 33 34 35 36 37 38 39 3a 3b 3c 3d 3e 3f";
/// Two titles of equal duration -> strict `>` keeps the first.
const TIE_HEX: &str = "01 02 00 00 01 00 00 00 00 d9 4f 13 00 00 00 00 02 00 00 00 00 d9 4f 13 00 00 00 00 01 00 00 00 01 00 00 00 00 00 00 00 00 00 00 00 40 00 00 00 00 00 00 00 40 00 00 00 00 01 02 03 04 05 06 07 08 09 0a 0b 0c 0d 0e 0f 10 11 12 13 14 15 16 17 18 19 1a 1b 1c 1d 1e 1f 20 21 22 23 24 25 26 27 28 29 2a 2b 2c 2d 2e 2f 30 31 32 33 34 35 36 37 38 39 3a 3b 3c 3d 3e 3f";
/// Same disc as basic; the test sets an explicit playlist/angle/chapter.
const EXPLICIT_HEX: &str = "01 03 00 00 01 00 00 00 40 54 89 00 00 00 00 00 02 00 00 00 00 d9 4f 13 00 00 00 00 03 00 00 00 00 b2 9f 26 00 00 00 00 01 00 00 00 01 00 00 00 00 00 00 00 00 00 00 00 40 00 00 00 00 00 00 00 40 00 00 00 00 01 02 03 04 05 06 07 08 09 0a 0b 0c 0d 0e 0f 10 11 12 13 14 15 16 17 18 19 1a 1b 1c 1d 1e 1f 20 21 22 23 24 25 26 27 28 29 2a 2b 2c 2d 2e 2f 30 31 32 33 34 35 36 37 38 39 3a 3b 3c 3d 3e 3f";
const ANGLE_CHAPTER_HEX: &str = "01 03 00 00 01 00 00 00 40 54 89 00 00 00 00 00 02 00 00 00 00 d9 4f 13 00 00 00 00 03 00 00 00 00 b2 9f 26 00 00 00 00 01 00 00 00 01 00 00 00 00 00 00 00 00 00 00 00 40 00 00 00 00 00 00 00 40 00 00 00 00 01 02 03 04 05 06 07 08 09 0a 0b 0c 0d 0e 0f 10 11 12 13 14 15 16 17 18 19 1a 1b 1c 1d 1e 1f 20 21 22 23 24 25 26 27 28 29 2a 2b 2c 2d 2e 2f 30 31 32 33 34 35 36 37 38 39 3a 3b 3c 3d 3e 3f";
/// `bluray_detected` = 0.
const NOT_DETECTED_HEX: &str = "00 01 00 00 01 00 00 00 40 54 89 00 00 00 00 00 01 00 00 00 01 00 00 00 00 00 00 00 00 00 00 00 40 00 00 00 00 00 00 00 40 00 00 00 00 01 02 03 04 05 06 07 08 09 0a 0b 0c 0d 0e 0f 10 11 12 13 14 15 16 17 18 19 1a 1b 1c 1d 1e 1f 20 21 22 23 24 25 26 27 28 29 2a 2b 2c 2d 2e 2f 30 31 32 33 34 35 36 37 38 39 3a 3b 3c 3d 3e 3f";
/// AACS detected, not handled, no libaacs.
const AACS_NO_LIB_HEX: &str = "03 01 00 00 01 00 00 00 40 54 89 00 00 00 00 00 01 00 00 00 01 00 00 00 00 00 00 00 00 00 00 00 40 00 00 00 00 00 00 00 40 00 00 00 00 01 02 03 04 05 06 07 08 09 0a 0b 0c 0d 0e 0f 10 11 12 13 14 15 16 17 18 19 1a 1b 1c 1d 1e 1f 20 21 22 23 24 25 26 27 28 29 2a 2b 2c 2d 2e 2f 30 31 32 33 34 35 36 37 38 39 3a 3b 3c 3d 3e 3f";
/// AACS detected, not handled, libaacs present (cannot decrypt).
const AACS_LIB_HEX: &str = "0b 01 00 00 01 00 00 00 40 54 89 00 00 00 00 00 01 00 00 00 01 00 00 00 00 00 00 00 00 00 00 00 40 00 00 00 00 00 00 00 40 00 00 00 00 01 02 03 04 05 06 07 08 09 0a 0b 0c 0d 0e 0f 10 11 12 13 14 15 16 17 18 19 1a 1b 1c 1d 1e 1f 20 21 22 23 24 25 26 27 28 29 2a 2b 2c 2d 2e 2f 30 31 32 33 34 35 36 37 38 39 3a 3b 3c 3d 3e 3f";
/// AACS detected and handled.
const AACS_HANDLED_HEX: &str = "07 01 00 00 01 00 00 00 40 54 89 00 00 00 00 00 01 00 00 00 01 00 00 00 00 00 00 00 00 00 00 00 40 00 00 00 00 00 00 00 40 00 00 00 00 01 02 03 04 05 06 07 08 09 0a 0b 0c 0d 0e 0f 10 11 12 13 14 15 16 17 18 19 1a 1b 1c 1d 1e 1f 20 21 22 23 24 25 26 27 28 29 2a 2b 2c 2d 2e 2f 30 31 32 33 34 35 36 37 38 39 3a 3b 3c 3d 3e 3f";
/// BD+ detected, not handled.
const BDPLUS_HEX: &str = "11 01 00 00 01 00 00 00 40 54 89 00 00 00 00 00 01 00 00 00 01 00 00 00 00 00 00 00 00 00 00 00 40 00 00 00 00 00 00 00 40 00 00 00 00 01 02 03 04 05 06 07 08 09 0a 0b 0c 0d 0e 0f 10 11 12 13 14 15 16 17 18 19 1a 1b 1c 1d 1e 1f 20 21 22 23 24 25 26 27 28 29 2a 2b 2c 2d 2e 2f 30 31 32 33 34 35 36 37 38 39 3a 3b 3c 3d 3e 3f";
/// BD+ detected and handled.
const BDPLUS_HANDLED_HEX: &str = "31 01 00 00 01 00 00 00 40 54 89 00 00 00 00 00 01 00 00 00 01 00 00 00 00 00 00 00 00 00 00 00 40 00 00 00 00 00 00 00 40 00 00 00 00 01 02 03 04 05 06 07 08 09 0a 0b 0c 0d 0e 0f 10 11 12 13 14 15 16 17 18 19 1a 1b 1c 1d 1e 1f 20 21 22 23 24 25 26 27 28 29 2a 2b 2c 2d 2e 2f 30 31 32 33 34 35 36 37 38 39 3a 3b 3c 3d 3e 3f";
/// Zero titles.
const NO_TITLES_HEX: &str = "01 00 00 00 01 00 00 00 01 00 00 00 00 00 00 00 00 00 00 00 40 00 00 00 00 00 00 00 40 00 00 00 00 01 02 03 04 05 06 07 08 09 0a 0b 0c 0d 0e 0f 10 11 12 13 14 15 16 17 18 19 1a 1b 1c 1d 1e 1f 20 21 22 23 24 25 26 27 28 29 2a 2b 2c 2d 2e 2f 30 31 32 33 34 35 36 37 38 39 3a 3b 3c 3d 3e 3f";
/// `bd_select_playlist` returns 0.
const SELECT_FAIL_HEX: &str = "01 01 00 00 01 00 00 00 40 54 89 00 00 00 00 00 00 00 00 00 01 00 00 00 00 00 00 00 00 00 00 00 40 00 00 00 00 00 00 00 40 00 00 00 00 01 02 03 04 05 06 07 08 09 0a 0b 0c 0d 0e 0f 10 11 12 13 14 15 16 17 18 19 1a 1b 1c 1d 1e 1f 20 21 22 23 24 25 26 27 28 29 2a 2b 2c 2d 2e 2f 30 31 32 33 34 35 36 37 38 39 3a 3b 3c 3d 3e 3f";
/// `bd_get_title_info(0)` returns NULL (C would dereference it).
const TITLE_NULL_HEX: &str = "01 02 01 00 01 00 00 00 40 54 89 00 00 00 00 00 02 00 00 00 00 d9 4f 13 00 00 00 00 01 00 00 00 01 00 00 00 00 00 00 00 00 00 00 00 40 00 00 00 00 00 00 00 40 00 00 00 00 01 02 03 04 05 06 07 08 09 0a 0b 0c 0d 0e 0f 10 11 12 13 14 15 16 17 18 19 1a 1b 1c 1d 1e 1f 20 21 22 23 24 25 26 27 28 29 2a 2b 2c 2d 2e 2f 30 31 32 33 34 35 36 37 38 39 3a 3b 3c 3d 3e 3f";
/// `bd_get_disc_info` returns NULL.
const DISC_NULL_HEX: &str = "41 01 00 00 01 00 00 00 40 54 89 00 00 00 00 00 01 00 00 00 01 00 00 00 00 00 00 00 00 00 00 00 40 00 00 00 00 00 00 00 40 00 00 00 00 01 02 03 04 05 06 07 08 09 0a 0b 0c 0d 0e 0f 10 11 12 13 14 15 16 17 18 19 1a 1b 1c 1d 1e 1f 20 21 22 23 24 25 26 27 28 29 2a 2b 2c 2d 2e 2f 30 31 32 33 34 35 36 37 38 39 3a 3b 3c 3d 3e 3f";
/// One title, 64-byte payload (0x00..0x3f), `title_size` 64: read/seek.
const READ_SEEK_HEX: &str = "01 01 00 00 01 00 00 00 40 54 89 00 00 00 00 00 01 00 00 00 01 00 00 00 00 00 00 00 00 00 00 00 40 00 00 00 00 00 00 00 40 00 00 00 00 01 02 03 04 05 06 07 08 09 0a 0b 0c 0d 0e 0f 10 11 12 13 14 15 16 17 18 19 1a 1b 1c 1d 1e 1f 20 21 22 23 24 25 26 27 28 29 2a 2b 2c 2d 2e 2f 30 31 32 33 34 35 36 37 38 39 3a 3b 3c 3d 3e 3f";
/// Duration `u64::MAX` ticks: the C `(int)(dur/90000)` truncates to i32.
const HUGE_DURATION_HEX: &str = "01 02 00 00 01 00 01 00 ff ff ff ff ff ff ff ff 02 00 00 00 40 54 89 00 00 00 00 00 01 00 00 00 01 00 00 00 00 00 00 00 00 00 00 00 40 00 00 00 00 00 00 00 40 00 00 00 00 01 02 03 04 05 06 07 08 09 0a 0b 0c 0d 0e 0f 10 11 12 13 14 15 16 17 18 19 1a 1b 1c 1d 1e 1f 20 21 22 23 24 25 26 27 28 29 2a 2b 2c 2d 2e 2f 30 31 32 33 34 35 36 37 38 39 3a 3b 3c 3d 3e 3f";

/// Load a whitespace-separated hex dump.
fn from_hex(hex: &str) -> Vec<u8> {
    let mut out = Vec::new();
    for tok in hex.split_whitespace() {
        out.push(u8::from_str_radix(tok, 16).unwrap_or_else(|e| panic!("{tok}: {e}")));
    }
    out
}

// ---------------------------------------------------------------------------
// fixture parser + mock libbluray host
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct DiscSpec {
    flags: u8,
    titles: Vec<(u32, u64)>,
    title_null_mask: u16,
    select_playlist_ret: i32,
    select_angle_ret: i32,
    seek_chapter_ret: i64,
    title_size: u64,
    payload: Vec<u8>,
}

struct FixtureReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> FixtureReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }
    fn take(&mut self, n: usize) -> &'a [u8] {
        let end = self.pos + n;
        assert!(end <= self.data.len(), "fixture truncated at {end}");
        let s = &self.data[self.pos..end];
        self.pos = end;
        s
    }
    fn u8(&mut self) -> u8 {
        self.take(1)[0]
    }
    fn u16(&mut self) -> u16 {
        u16::from_le_bytes(self.take(2).try_into().unwrap())
    }
    fn u32(&mut self) -> u32 {
        u32::from_le_bytes(self.take(4).try_into().unwrap())
    }
    fn i32(&mut self) -> i32 {
        i32::from_le_bytes(self.take(4).try_into().unwrap())
    }
    fn u64(&mut self) -> u64 {
        u64::from_le_bytes(self.take(8).try_into().unwrap())
    }
    fn i64(&mut self) -> i64 {
        i64::from_le_bytes(self.take(8).try_into().unwrap())
    }
}

fn parse_fixture(hex: &str) -> DiscSpec {
    let data = from_hex(hex);
    let mut r = FixtureReader::new(&data);
    let flags = r.u8();
    let num_titles = r.u8();
    let title_null_mask = r.u16();
    let mut titles = Vec::new();
    for _ in 0..num_titles {
        let playlist = r.u32();
        let duration = r.u64();
        titles.push((playlist, duration));
    }
    let select_playlist_ret = r.i32();
    let select_angle_ret = r.i32();
    let seek_chapter_ret = r.i64();
    let title_size = r.u64();
    let payload_len = r.u32() as usize;
    let payload = r.take(payload_len).to_vec();
    assert_eq!(r.pos, data.len(), "fixture has trailing bytes");
    DiscSpec {
        flags,
        titles,
        title_null_mask,
        select_playlist_ret,
        select_angle_ret,
        seek_chapter_ret,
        title_size,
        payload,
    }
}

/// Disc descriptions keyed by device path (`bd_open`'s argument after the
/// `bluray:` prefix is stripped).
static DISCS: Mutex<BTreeMap<String, DiscSpec>> = Mutex::new(BTreeMap::new());

fn register_disc(name: &str, hex: &str) {
    DISCS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(name.to_string(), parse_fixture(hex));
}

/// Serializes the port-driving tests: the log capture callback is global.
static TEST_LOCK: Mutex<()> = Mutex::new(());

#[derive(Debug, Default)]
struct MockBd {
    disc_info: Option<BlurayDiscInfo>,
    titles: Vec<BlurayTitleInfo>,
    title_null_mask: u32,
    select_playlist_ret: i32,
    select_angle_ret: i32,
    seek_chapter_ret: i64,
    payload: Vec<u8>,
    pos: u64,
    title_size: u64,
    calls: std::cell::RefCell<Vec<String>>,
    closed: bool,
}

impl MockBd {
    fn from_spec(spec: &DiscSpec) -> Self {
        let flags = spec.flags;
        let disc_info = if flags & 0x40 != 0 {
            None
        } else {
            Some(BlurayDiscInfo {
                bluray_detected: flags & 1,
                aacs_detected: (flags >> 1) & 1,
                aacs_handled: (flags >> 2) & 1,
                libaacs_detected: (flags >> 3) & 1,
                bdplus_detected: (flags >> 4) & 1,
                bdplus_handled: (flags >> 5) & 1,
                ..Default::default()
            })
        };
        let titles = spec
            .titles
            .iter()
            .enumerate()
            .map(|(i, &(playlist, duration))| BlurayTitleInfo {
                idx: i as u32,
                playlist,
                duration,
                ..Default::default()
            })
            .collect();
        Self {
            disc_info,
            titles,
            title_null_mask: u32::from(spec.title_null_mask),
            select_playlist_ret: spec.select_playlist_ret,
            select_angle_ret: spec.select_angle_ret,
            seek_chapter_ret: spec.seek_chapter_ret,
            payload: spec.payload.clone(),
            pos: 0,
            title_size: spec.title_size,
            calls: std::cell::RefCell::new(Vec::new()),
            closed: false,
        }
    }

    fn record(&self, call: &str) {
        self.calls.borrow_mut().push(call.to_string());
    }

    fn calls(&self) -> Vec<String> {
        self.calls.borrow().clone()
    }
}

impl BdApi for MockBd {
    fn bd_open(device_path: &str, _keyfile_path: Option<&str>) -> Option<Self> {
        // An unregistered path models bd_open() failing on a missing disc.
        let discs = DISCS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let spec = discs.get(device_path)?.clone();
        Some(Self::from_spec(&spec))
    }
    fn bd_close(&mut self) {
        self.record("close");
        self.closed = true;
    }
    fn bd_get_disc_info(&self) -> Option<&BlurayDiscInfo> {
        self.record("get_disc_info");
        self.disc_info.as_ref()
    }
    fn bd_get_titles(&mut self, flags: u8, min_title_length: u32) -> u32 {
        self.record(&format!("get_titles({flags:#x},{min_title_length})"));
        self.titles.len() as u32
    }
    fn bd_get_title_info(&mut self, title_idx: u32, angle: u32) -> Option<BlurayTitleInfo> {
        self.record(&format!("get_title_info({title_idx},{angle})"));
        if self.title_null_mask & (1 << title_idx) != 0 {
            return None;
        }
        self.titles.get(title_idx as usize).cloned()
    }
    fn bd_free_title_info(&mut self, info: BlurayTitleInfo) {
        self.record(&format!("free_title_info({})", info.playlist));
        drop(info);
    }
    fn bd_select_playlist(&mut self, playlist: u32) -> i32 {
        self.record(&format!("select_playlist({playlist})"));
        self.select_playlist_ret
    }
    fn bd_select_angle(&mut self, angle: u32) -> i32 {
        self.record(&format!("select_angle({angle})"));
        self.select_angle_ret
    }
    fn bd_seek_chapter(&mut self, chapter: u32) -> i64 {
        self.record(&format!("seek_chapter({chapter})"));
        self.seek_chapter_ret
    }
    fn bd_read(&mut self, buf: &mut [u8]) -> i32 {
        self.record(&format!("read({})", buf.len()));
        if self.pos >= self.payload.len() as u64 {
            return 0;
        }
        let n = buf.len().min(self.payload.len() - self.pos as usize);
        buf[..n].copy_from_slice(&self.payload[self.pos as usize..self.pos as usize + n]);
        self.pos += n as u64;
        n as i32
    }
    fn bd_seek(&mut self, pos: u64) -> i64 {
        self.record(&format!("seek({pos})"));
        self.pos = pos;
        pos as i64
    }
    fn bd_get_title_size(&self) -> u64 {
        self.record("get_title_size");
        self.title_size
    }
}

// ---------------------------------------------------------------------------
// log capture (the C av_log message bodies, without the default callback's
// "[bluray @ 0x...]" prefix)
// ---------------------------------------------------------------------------

static CAPTURE: Mutex<Vec<(i32, String)>> = Mutex::new(Vec::new());

fn capture_callback(_avcl: Option<&OptObject>, level: i32, msg: &str) {
    CAPTURE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .push((level, msg.to_string()));
}

/// Holds `TEST_LOCK` and installs the capture callback for one test.
struct PortGuard {
    _lock: MutexGuard<'static, ()>,
}

impl PortGuard {
    fn new() -> Self {
        let lock = TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        CAPTURE.lock().unwrap().clear();
        av_log_set_callback(Some(capture_callback));
        Self { _lock: lock }
    }

    #[allow(clippy::unused_self)] // reads the global CAPTURE, not the guard
    fn logs(&self) -> Vec<(i32, String)> {
        CAPTURE
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Forget the logs captured so far (for multi-case tests).
    #[allow(clippy::unused_self)] // reads the global CAPTURE, not the guard
    fn clear(&self) {
        CAPTURE
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
    }
}

impl Drop for PortGuard {
    fn drop(&mut self) {
        av_log_set_callback(Some(av_log_default_callback));
    }
}

fn info(msg: &str) -> (i32, String) {
    (AV_LOG_INFO, format!("{msg}\n"))
}

fn error(msg: &str) -> (i32, String) {
    (AV_LOG_ERROR, format!("{msg}\n"))
}

/// Open `name` (registered from `hex`) with the default context.
fn open(name: &str, hex: &str) -> (BlurayContext<MockBd>, i32) {
    register_disc(name, hex);
    let mut ctx: BlurayContext<MockBd> = BlurayContext::new();
    let ret = bluray_open(&mut ctx, &format!("bluray:{name}"), 1);
    (ctx, ret)
}

// ---------------------------------------------------------------------------
// bluray_open: playlist selection
// ---------------------------------------------------------------------------

#[test]
fn oracle_open_selects_longest_playlist() {
    let guard = PortGuard::new();
    let (ctx, ret) = open("basic", BASIC_HEX);
    assert_eq!(ret, 0);
    assert_eq!(ctx.playlist, 3);
    assert_eq!(ctx.angle, 0);
    assert_eq!(ctx.chapter, 1);
    let bd = ctx.bd.as_ref().expect("handle");
    assert!(!bd.closed);
    assert_eq!(
        bd.calls(),
        vec![
            "get_disc_info",
            "get_titles(0x3,180)",
            "get_title_info(0,0)",
            "free_title_info(1)",
            "get_title_info(1,0)",
            "free_title_info(2)",
            "get_title_info(2,0)",
            "free_title_info(3)",
            "select_playlist(3)",
            // C: if (bd->angle >= 0) bd_select_angle(bd->bd, bd->angle);
            // angle >= 0 is always true (option min 0), so the default
            // angle 0 still calls bd_select_angle(0).
            "select_angle(0)",
        ]
    );
    assert_eq!(
        guard.logs(),
        vec![
            info("3 usable playlists:"),
            info("playlist 00001.mpls (0:01:40)"),
            info("playlist 00002.mpls (1:00:00)"),
            info("playlist 00003.mpls (2:00:00)"),
            info("selected 00003.mpls"),
        ]
    );
}

#[test]
fn oracle_open_tie_keeps_first_playlist() {
    let guard = PortGuard::new();
    let (ctx, ret) = open("tie", TIE_HEX);
    assert_eq!(ret, 0);
    assert_eq!(ctx.playlist, 1, "strict > keeps the first on ties");
    assert_eq!(
        guard.logs(),
        vec![
            info("2 usable playlists:"),
            info("playlist 00001.mpls (1:00:00)"),
            info("playlist 00002.mpls (1:00:00)"),
            info("selected 00001.mpls"),
        ]
    );
}

#[test]
fn oracle_open_explicit_playlist() {
    let guard = PortGuard::new();
    register_disc("explicit", EXPLICIT_HEX);
    let mut ctx: BlurayContext<MockBd> = BlurayContext {
        playlist: 2,
        ..Default::default()
    };
    assert_eq!(bluray_open(&mut ctx, "bluray:explicit", 0), 0);
    assert_eq!(ctx.playlist, 2);
    let bd = ctx.bd.as_ref().expect("handle");
    // No title-info loop when the playlist is given.
    assert_eq!(
        bd.calls(),
        vec![
            "get_disc_info",
            "get_titles(0x3,180)",
            "select_playlist(2)",
            "select_angle(0)",
        ]
    );
    assert_eq!(guard.logs(), vec![info("3 usable playlists:")]);
}

#[test]
fn oracle_open_angle_chapter() {
    // Holds TEST_LOCK / the log callback; this test asserts calls only.
    let _guard = PortGuard::new();
    register_disc("angle_chapter", ANGLE_CHAPTER_HEX);
    let mut ctx: BlurayContext<MockBd> = BlurayContext {
        playlist: 1,
        angle: 1,
        chapter: 3,
        ..Default::default()
    };
    assert_eq!(bluray_open(&mut ctx, "bluray:angle_chapter", 0), 0);
    let bd = ctx.bd.as_ref().expect("handle");
    assert_eq!(
        bd.calls(),
        vec![
            "get_disc_info",
            "get_titles(0x3,180)",
            "select_playlist(1)",
            "select_angle(1)",
            "seek_chapter(2)",
        ]
    );
}

#[test]
fn oracle_open_default_angle_still_calls_select_angle() {
    // C: if (bd->angle >= 0) bd_select_angle(bd->bd, bd->angle);
    // angle >= 0 is always true for the option range (min 0), so the
    // default angle 0 still calls bd_select_angle(0).
    // Holds TEST_LOCK / the log callback; this test asserts calls only.
    let _guard = PortGuard::new();
    let (ctx, ret) = open("basic", BASIC_HEX);
    assert_eq!(ret, 0);
    let bd = ctx.bd.as_ref().expect("handle");
    assert_eq!(
        bd.calls().last().map(String::as_str),
        Some("select_angle(0)")
    );
}

// ---------------------------------------------------------------------------
// bluray_open: disc info / failure paths
// ---------------------------------------------------------------------------

#[test]
fn oracle_open_disc_info_failures() {
    let guard = PortGuard::new();
    // not detected
    let (ctx, ret) = open("not_detected", NOT_DETECTED_HEX);
    assert_eq!(ret, -5, "AVERROR(EIO)");
    assert!(
        ctx.bd.is_some(),
        "C leaves the handle open on check_disc_info failure"
    );
    assert_eq!(guard.logs(), vec![error("BluRay disc not detected")]);

    // AACS, no libaacs
    guard.clear();
    let (ctx, ret) = open("aacs_no_lib", AACS_NO_LIB_HEX);
    assert_eq!(ret, -5);
    assert!(ctx.bd.is_some());
    assert_eq!(
        guard.logs(),
        vec![error(
            "Media stream encrypted with AACS, install and configure libaacs"
        )]
    );

    // AACS, libaacs present but cannot decrypt
    guard.clear();
    let (_, ret) = open("aacs_lib", AACS_LIB_HEX);
    assert_eq!(ret, -5);
    assert_eq!(
        guard.logs(),
        vec![error("Your libaacs can't decrypt this media")]
    );

    // AACS handled -> opens
    guard.clear();
    let (ctx, ret) = open("aacs_handled", AACS_HANDLED_HEX);
    assert_eq!(ret, 0);
    assert_eq!(ctx.playlist, 1);
    assert_eq!(
        guard.logs(),
        vec![
            info("1 usable playlists:"),
            info("playlist 00001.mpls (0:01:40)"),
            info("selected 00001.mpls"),
        ]
    );

    // BD+ unhandled
    guard.clear();
    let (_, ret) = open("bdplus", BDPLUS_HEX);
    assert_eq!(ret, -5);
    assert_eq!(
        guard.logs(),
        vec![error("Unable to decrypt BD+ encrypted media")]
    );

    // BD+ handled -> opens
    guard.clear();
    let (ctx, ret) = open("bdplus_handled", BDPLUS_HANDLED_HEX);
    assert_eq!(ret, 0);
    assert_eq!(ctx.playlist, 1);
    assert_eq!(
        guard.logs(),
        vec![
            info("1 usable playlists:"),
            info("playlist 00001.mpls (0:01:40)"),
            info("selected 00001.mpls"),
        ]
    );

    // bd_get_disc_info returns NULL
    guard.clear();
    let (_, ret) = open("disc_null", DISC_NULL_HEX);
    assert_eq!(ret, -5);
    assert_eq!(guard.logs(), vec![error("bd_get_disc_info() failed")]);
}

#[test]
fn oracle_open_no_titles() {
    let guard = PortGuard::new();
    let (ctx, ret) = open("no_titles", NO_TITLES_HEX);
    assert_eq!(ret, -5);
    // The log line is emitted before the < 1 check.
    assert_eq!(guard.logs(), vec![info("0 usable playlists:")]);
    assert!(ctx.bd.is_some());
}

#[test]
fn oracle_open_select_playlist_failure() {
    let guard = PortGuard::new();
    let (ctx, ret) = open("select_fail", SELECT_FAIL_HEX);
    assert_eq!(ret, -5);
    assert_eq!(
        guard.logs(),
        vec![
            info("1 usable playlists:"),
            info("playlist 00001.mpls (0:01:40)"),
            info("selected 00001.mpls"),
            error("bd_select_playlist(00001.mpls) failed"),
        ]
    );
    assert!(ctx.bd.is_some());
}

#[test]
fn oracle_open_title_info_null() {
    // C dereferences bd_get_title_info() without a NULL check (UB); the
    // port fails closed with AVERROR(EIO).
    let guard = PortGuard::new();
    let (ctx, ret) = open("title_null", TITLE_NULL_HEX);
    assert_eq!(ret, -5);
    assert_eq!(
        guard.logs(),
        vec![
            info("2 usable playlists:"),
            error("bd_get_title_info() failed"),
        ]
    );
    assert!(ctx.bd.is_some());
}

#[test]
fn oracle_open_bd_open_failure() {
    let guard = PortGuard::new();
    // No disc registered under this name: bd_open returns NULL.
    let mut ctx: BlurayContext<MockBd> = BlurayContext::new();
    assert_eq!(bluray_open(&mut ctx, "bluray:/missing_disc", 1), -5);
    assert!(ctx.bd.is_none());
    assert_eq!(guard.logs(), vec![error("bd_open() failed")]);
}

#[test]
fn oracle_open_huge_duration_truncation() {
    // ((int)(duration / 90000) / 3600) etc.: u64 division first, then the
    // i32 truncation, then C truncating division/remainder.
    let guard = PortGuard::new();
    let (ctx, ret) = open("huge_duration", HUGE_DURATION_HEX);
    assert_eq!(ret, 0);
    assert_eq!(
        ctx.playlist, 0x10001,
        "u64::MAX wins the strict > comparison"
    );
    assert_eq!(
        guard.logs(),
        vec![
            info("2 usable playlists:"),
            info("playlist 65537.mpls (-168405:-8:-15)"),
            info("playlist 00002.mpls (0:01:40)"),
            info("selected 65537.mpls"),
        ]
    );
}

// ---------------------------------------------------------------------------
// bluray_read / bluray_seek / bluray_close
// ---------------------------------------------------------------------------

#[test]
fn oracle_read_seek_close() {
    let guard = PortGuard::new();
    let (mut ctx, ret) = open("read_seek", READ_SEEK_HEX);
    assert_eq!(ret, 0);
    assert_eq!(ctx.playlist, 1);

    // Read the 64-byte payload in 16-byte chunks, then EOF.
    let mut data = Vec::new();
    let mut buf = [0u8; 16];
    loop {
        let n = bluray_read(&mut ctx, &mut buf);
        if n == AVERROR_EOF {
            break;
        }
        assert!(n > 0, "unexpected read error {n}");
        data.extend_from_slice(&buf[..n as usize]);
    }
    assert_eq!(data, (0u8..64).collect::<Vec<u8>>());

    // Seek is absolute: whence is ignored for SET/CUR/END.
    assert_eq!(bluray_seek(&mut ctx, 10, 0), 10);
    let mut one = [0u8; 1];
    assert_eq!(bluray_read(&mut ctx, &mut one), 1);
    assert_eq!(one[0], 10);
    assert_eq!(bluray_seek(&mut ctx, 0, 1), 0);
    assert_eq!(bluray_read(&mut ctx, &mut one), 1);
    assert_eq!(one[0], 0);
    // SEEK_END: pos is cast to u64 bit-preserving (-1 -> u64::MAX); the
    // mock returns it as i64 and reads past the end are EOF.
    assert_eq!(bluray_seek(&mut ctx, -1, 2), -1);
    assert_eq!(bluray_read(&mut ctx, &mut one), AVERROR_EOF);
    // AVSEEK_SIZE -> bd_get_title_size.
    assert_eq!(bluray_seek(&mut ctx, 0, 0x10000), 64);
    // Unsupported whence: AVERROR(EINVAL) + log.
    assert_eq!(bluray_seek(&mut ctx, 0, 12345), -22);

    // Close: returns 0, clears the handle; later reads are EFAULT.
    assert_eq!(bluray_close(&mut ctx), 0);
    assert!(ctx.bd.is_none());
    assert_eq!(bluray_read(&mut ctx, &mut one), -14);
    assert_eq!(bluray_seek(&mut ctx, 0, 0), -14);
    assert_eq!(bluray_close(&mut ctx), 0, "second close is a no-op");

    assert_eq!(
        guard.logs(),
        vec![
            info("1 usable playlists:"),
            info("playlist 00001.mpls (0:01:40)"),
            info("selected 00001.mpls"),
            error("Unsupported whence operation 12345"),
        ]
    );
}

#[test]
fn oracle_read_after_close_and_before_open() {
    let guard = PortGuard::new();
    // A default context has no handle: EFAULT, no log.
    let mut ctx: BlurayContext<MockBd> = BlurayContext::new();
    let mut buf = [0u8; 4];
    assert_eq!(bluray_read(&mut ctx, &mut buf), -14);
    assert_eq!(bluray_seek(&mut ctx, 0, 0), -14);
    assert_eq!(bluray_close(&mut ctx), 0);
    assert_eq!(guard.logs(), Vec::new());
}

// ---------------------------------------------------------------------------
// check_disc_info matrix (public entry point)
// ---------------------------------------------------------------------------

#[test]
fn oracle_check_disc_info_matrix() {
    let guard = PortGuard::new();
    // The full encryption matrix is driven through bluray_open above;
    // here check_disc_info is exercised directly (it is public).
    let spec = DiscSpec {
        flags: 0x01,
        titles: vec![],
        title_null_mask: 0,
        select_playlist_ret: 1,
        select_angle_ret: 1,
        seek_chapter_ret: 0,
        title_size: 0,
        payload: vec![],
    };
    // Playable disc.
    let ctx: BlurayContext<MockBd> = BlurayContext {
        bd: Some(MockBd::from_spec(&spec)),
        ..Default::default()
    };
    assert_eq!(check_disc_info(&ctx), 0);
    // NULL handle / NULL disc info both fail with the same log.
    let ctx: BlurayContext<MockBd> = BlurayContext::default();
    assert_eq!(check_disc_info(&ctx), -1);
    let mut bd = MockBd::from_spec(&spec);
    bd.disc_info = None;
    let ctx: BlurayContext<MockBd> = BlurayContext {
        bd: Some(bd),
        ..Default::default()
    };
    assert_eq!(check_disc_info(&ctx), -1);
    assert_eq!(
        guard.logs(),
        vec![
            error("bd_get_disc_info() failed"),
            error("bd_get_disc_info() failed")
        ]
    );
}

// ---------------------------------------------------------------------------
// AVOption table
// ---------------------------------------------------------------------------

#[test]
fn oracle_option_class_shape() {
    let class = bluray_option_class();
    assert_eq!(class.class_name, "bluray");
    assert_eq!(class.option.len(), 3);
    let names: Vec<&str> = class.option.iter().map(|o| o.name.as_str()).collect();
    assert_eq!(names, ["playlist", "angle", "chapter"]);
    for o in &class.option {
        assert_eq!(o.type_, AVOptionType::INT);
        assert_eq!(o.flags, AV_OPT_FLAG_DECODING_PARAM);
        assert_eq!(o.help, "");
    }
    assert_eq!(class.option[0].default_val.as_i64(), -1);
    assert_eq!(class.option[1].default_val.as_i64(), 0);
    assert_eq!(class.option[2].default_val.as_i64(), 1);
    assert_eq!(class.option[0].min, -1.0);
    assert_eq!(class.option[0].max, 99999.0);
    assert_eq!(class.option[1].min, 0.0);
    assert_eq!(class.option[1].max, 254.0);
    assert_eq!(class.option[2].min, 1.0);
    assert_eq!(class.option[2].max, 65534.0);
}

#[test]
fn oracle_option_object_defaults_and_set() {
    let obj = bluray_option_object();
    assert_eq!(av_opt_get_int(&obj, "playlist", 0).unwrap(), -1);
    assert_eq!(av_opt_get_int(&obj, "angle", 0).unwrap(), 0);
    assert_eq!(av_opt_get_int(&obj, "chapter", 0).unwrap(), 1);

    // Range checks through the ported av_opt_set (C opt.c semantics).
    let class = Arc::new(bluray_option_class());
    let mut obj = OptObject::with_size(class, std::mem::size_of::<BlurayOptFields>());
    av_opt_set_defaults(&mut obj);
    assert_eq!(av_opt_set(&mut obj, "playlist", Some("5"), 0), 0);
    assert_eq!(av_opt_get_int(&obj, "playlist", 0).unwrap(), 5);
    assert_eq!(av_opt_set(&mut obj, "angle", Some("254"), 0), 0);
    assert_eq!(av_opt_set(&mut obj, "chapter", Some("65534"), 0), 0);
    // Out of range -> AVERROR(ERANGE) = -34.
    assert_eq!(av_opt_set(&mut obj, "playlist", Some("-2"), 0), -34);
    assert_eq!(av_opt_set(&mut obj, "playlist", Some("100000"), 0), -34);
    assert_eq!(av_opt_set(&mut obj, "angle", Some("255"), 0), -34);
    assert_eq!(av_opt_set(&mut obj, "chapter", Some("0"), 0), -34);
    // Unknown option -> AVERROR_OPTION_NOT_FOUND.
    assert_eq!(
        av_opt_set(&mut obj, "bogus", Some("1"), 0),
        AVERROR_OPTION_NOT_FOUND
    );
    // Expression values (C av_expr_parse_and_eval).
    assert_eq!(av_opt_set(&mut obj, "playlist", Some("2+3"), 0), 0);
    assert_eq!(av_opt_get_int(&obj, "playlist", 0).unwrap(), 5);
    assert_eq!(av_opt_set(&mut obj, "playlist", Some("0x14"), 0), 0);
    assert_eq!(av_opt_get_int(&obj, "playlist", 0).unwrap(), 20);
}

// ---------------------------------------------------------------------------
// real ffprobe 9.1 oracles
// ---------------------------------------------------------------------------

/// Walk `PATH` for `ffprobe`, skipping rustmpeg shadow builds (whose
/// `-version` mentions "rustmpeg").
fn find_ffprobe() -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        for name in ["ffprobe.exe", "ffprobe"] {
            let candidate = dir.join(name);
            if candidate.is_file() {
                if let Ok(out) = Command::new(&candidate).arg("-version").output() {
                    let s = String::from_utf8_lossy(&out.stdout);
                    if !s.contains("rustmpeg") {
                        return Some(candidate);
                    }
                }
            }
        }
    }
    None
}

#[test]
fn oracle_ffprobe_protocol_registered() {
    let Some(ffprobe) = find_ffprobe() else {
        eprintln!("ffprobe 9.1 not found on PATH; skipping");
        return;
    };
    let out = Command::new(&ffprobe)
        .arg("-protocols")
        .output()
        .expect("ffprobe -protocols");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert_eq!(out.status.code(), Some(0), "ffprobe -protocols: {stdout}");
    assert!(
        stdout.contains("bluray"),
        "bluray protocol not listed by ffprobe 9.1:\n{stdout}"
    );
    assert_eq!(BLURAY_PROTOCOL_NAME, "bluray");
}

#[test]
fn oracle_ffprobe_avoptions_block() {
    let Some(ffprobe) = find_ffprobe() else {
        eprintln!("ffprobe 9.1 not found on PATH; skipping");
        return;
    };
    let out = Command::new(&ffprobe)
        .args(["-h", "full"])
        .output()
        .expect("ffprobe -h full");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(0), "ffprobe -h full");
    let text = format!("{stdout}{stderr}");

    // Extract the "bluray AVOptions:" block: header + 3 option lines.
    let mut lines = text.lines();
    let start = lines
        .position(|l| l == "bluray AVOptions:")
        .expect("bluray AVOptions block in ffprobe -h full");
    let block_lines: Vec<&str> = text.lines().skip(start).take(4).collect();
    assert_eq!(block_lines.len(), 4, "bluray AVOptions block truncated");
    assert_eq!(block_lines[0], "bluray AVOptions:");
    assert!(
        block_lines[1].starts_with("  -playlist"),
        "unexpected option line: {}",
        block_lines[1]
    );
    assert!(
        block_lines[2].starts_with("  -angle"),
        "unexpected option line: {}",
        block_lines[2]
    );
    assert!(
        block_lines[3].starts_with("  -chapter"),
        "unexpected option line: {}",
        block_lines[3]
    );
    let block = format!("{}\n", block_lines.join("\n"));

    // The C opt_list prints " %s" for help even when help is the empty
    // string (non-NULL), so ffprobe has TWO spaces before "(from";
    // rustmpeg-util's opt_list skips the help space for empty help (one
    // space). Normalize that single documented rustmpeg-util discrepancy.
    assert!(
        block.contains(".D.........  (from"),
        "ffprobe empty-help spacing changed: {block}"
    );
    let normalized: String = block
        .lines()
        .map(|l| l.replacen("  (from", " (from", 1))
        .collect::<Vec<_>>()
        .join("\n");
    let mut ours = String::new();
    av_opt_show2(
        &bluray_option_object(),
        &mut ours,
        AV_OPT_FLAG_DECODING_PARAM,
        0,
    );
    assert_eq!(ours, normalized + "\n", "bluray AVOptions block");
}

#[test]
fn oracle_ffprobe_bd_open_failure() {
    let Some(ffprobe) = find_ffprobe() else {
        eprintln!("ffprobe 9.1 not found on PATH; skipping");
        return;
    };
    let url = "bluray:/rustmpeg_oracle_nonexistent_disc";
    let out = Command::new(&ffprobe)
        .args(["-v", "error", url])
        .output()
        .expect("ffprobe bluray open failure");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(1), "ffprobe rc: {stderr}");
    assert!(
        stderr.contains("bd_open() failed"),
        "ffprobe stderr: {stderr}"
    );
    assert!(stderr.contains("I/O error"), "ffprobe stderr: {stderr}");

    // The port: bluray_open on an unregistered disc returns AVERROR(EIO)
    // and logs exactly "bd_open() failed\n".
    let guard = PortGuard::new();
    let mut ctx: BlurayContext<MockBd> = BlurayContext::new();
    assert_eq!(bluray_open(&mut ctx, url, 1), -5);
    assert!(ctx.bd.is_none());
    assert_eq!(guard.logs(), vec![error("bd_open() failed")]);
}
