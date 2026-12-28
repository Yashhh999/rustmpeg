//! Oracle tests for the Exp-Golomb VLC tables in
//! [`rustmpeg_formats_raw::golomb_tab`] — the 1:1 port of
//! `libavformat/golomb_tab.c` (FFmpeg release/9.1, commit 08fe207).
//!
//! # Oracle
//!
//! Upstream `libavformat/golomb_tab.c` is an amalgamation file whose entire
//! content is `#include "libavcodec/golomb.c"` — eight `const` data tables
//! and no code.  Two gcc 12.2 (`-O2 -fwrapv`) harnesses were compiled
//! against the *unmodified* release/9.1 tree (`/home/vscode/ffmpeg9`,
//! configured `--disable-asm`):
//!
//! * `golomb_tab/golomb_tab_oracle.c` includes the verbatim upstream
//!   `libavformat/golomb_tab.c` and dumps all 2816 table entries as
//!   signed/unsigned decimal -> `golomb_tab/tables.txt`.
//! * `golomb_tab/decode_oracle.c` links the release/9.1 static
//!   libavformat/libavcodec/libavutil and drives the real
//!   `libavcodec/golomb.h` decoders (`get_ue_golomb`, `get_se_golomb`,
//!   `get_interleaved_ue_golomb`, `get_interleaved_se_golomb`,
//!   `dirac_get_se_golomb`) over fixed bitstreams, dumping values and
//!   consumed bit counts -> `golomb_tab/decode.txt`.
//!
//! This test replays both transcripts; it never invokes C or ffmpeg.
//!
//! # Coverage
//!
//! * Byte-exact replay of all eight tables (512x3 + 256x5 entries).
//! * Type/length assertions so a silent `u8`/`i8` or size change fails.
//! * Semantic replay: the table-driven decoders are re-implemented over the
//!   Rust constants, faithful to the oracle build's reader configuration
//!   (`CACHED_BITSTREAM_READER=0`, `CONFIG_SAFE_BITSTREAM_READER=1`), and
//!   must reproduce every C value *and* bit position — including the
//!   escape/long paths (`AVERROR_INVALIDDATA`, `INVALID_VLC`), the
//!   multi-byte Dirac interleaved path, the clamped `size_in_bits_plus8`
//!   reader behavior and the unsigned-wrap `SKIP_COUNTER` arithmetic.
//!
//! # Upstream traps covered
//!
//! * `get_interleaved_se_golomb` returns `INVALID_VLC` *before*
//!   `CLOSE_READER`: the 8-bit skip only hit the reader-local index, so
//!   `gb->index` is left untouched (POS 0 in the transcript).
//! * The non-cached `get_se_golomb` escape path differs from the cached
//!   one: it skips `31 - av_log2(buf)` bits, re-reads the cache, shifts by
//!   `av_log2(buf)` and skips `32 - av_log2(buf)` — not the
//!   `2 * av_log2(buf) - 31` form.
//! * The escape paths exercise the x86-64 masked-shift behavior of the C
//!   build (`buf >>= log` with a negative `log` is UB in C; gcc emits a
//!   masked shift, replicated here with `wrapping_shr`).
//!
//! # Limits
//!
//! * Only the decoders that consume these tables are replayed; the
//!   golomb-rice / jpegls / ur-golomb helpers in `golomb.h` use other
//!   tables and are out of scope.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::many_single_char_names,
    clippy::missing_panics_doc,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::unreadable_literal
)]

use rustmpeg_formats_raw::golomb_tab::{
    ff_golomb_vlc_len, ff_interleaved_dirac_golomb_vlc_code, ff_interleaved_golomb_vlc_len,
    ff_interleaved_se_golomb_vlc_code, ff_interleaved_ue_golomb_vlc_code, ff_se_golomb_vlc_code,
    ff_ue_golomb_len, ff_ue_golomb_vlc_code,
};

/// The compiled-C table dump (inputs + expected outputs).
const TABLES: &str = include_str!(concat!("golomb_tab/tables.txt"));
/// The compiled-C decoder dump (values + consumed bit counts).
const DECODE: &str = include_str!(concat!("golomb_tab/decode.txt"));

/// `AVERROR_INVALIDDATA` (libavutil/error.h): `-MKTAG('I','N','D','A')`.
const AVERROR_INVALIDDATA: i32 = -1_094_995_529;
/// `INVALID_VLC` (libavcodec/golomb.h): `0x80000000` as a signed int.
const INVALID_VLC: i32 = i32::MIN;

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

fn hex_decode(s: &str) -> Vec<u8> {
    let s = s.trim();
    if s.is_empty() {
        return Vec::new();
    }
    assert_eq!(s.len() % 2, 0, "odd hex length: {s}");
    (0..s.len() / 2)
        .map(|i| {
            u8::from_str_radix(&s[i * 2..i * 2 + 2], 16).unwrap_or_else(|e| panic!("{s}: {e}"))
        })
        .collect()
}

/// `av_log2(unsigned v)` (libavutil/common.h): floor(log2(v)),
/// with `av_log2(0) = 0`.
fn av_log2(v: u32) -> i32 {
    if v == 0 {
        0
    } else {
        31 - v.leading_zeros() as i32
    }
}

/// Faithful re-implementation of the non-cached, size-checked
/// `GetBitContext` (libavcodec/get_bits.h with `CACHED_BITSTREAM_READER=0`
/// and `CONFIG_SAFE_BITSTREAM_READER=1`) — only the operations used by the
/// golomb decoders.  `index` is an `int` clamped to `size_in_bits_plus8`
/// exactly like `SKIP_COUNTER` / `LAST_SKIP_BITS` do upstream (including
/// the unsigned-wrap behavior for negative skip counts).
struct GetBitContext {
    /// Buffer zero-padded by 64 bytes (`AV_INPUT_BUFFER_PADDING_SIZE`),
    /// like every FFmpeg bitstream buffer.
    buf: Vec<u8>,
    index: i32,
    /// Upstream also stores `size_in_bits`; none of the golomb decoders
    /// read it (they use `size_in_bits_plus8` / `get_bits_count`), so it is
    /// not kept here.
    size_in_bits_plus8: i32,
}

impl GetBitContext {
    fn new(data: &[u8]) -> Self {
        let mut buf = vec![0u8; data.len() + 64];
        buf[..data.len()].copy_from_slice(data);
        let size_in_bits = i32::try_from(data.len() * 8).unwrap();
        Self {
            buf,
            index: 0,
            size_in_bits_plus8: size_in_bits + 8,
        }
    }

    /// `UPDATE_CACHE` + `GET_CACHE`: next 32 bits, MSB first, zero padded.
    fn cache(&self) -> u32 {
        let o = usize::try_from(self.index >> 3).unwrap();
        let be = u32::from_be_bytes([
            self.buf[o],
            self.buf[o + 1],
            self.buf[o + 2],
            self.buf[o + 3],
        ]);
        be.wrapping_shl((self.index & 7) as u32)
    }

    /// `skip_bits(gb, n)` / `LAST_SKIP_BITS` / `SKIP_COUNTER`:
    /// `index = FFMIN(size_plus8, index + (unsigned)n)` — the unsigned
    /// wrap for negative `n` is part of the upstream behavior.
    fn skip_bits(&mut self, n: i32) {
        let sum = (self.index as u32).wrapping_add(n as u32);
        self.index = if sum < self.size_in_bits_plus8 as u32 {
            sum as i32
        } else {
            self.size_in_bits_plus8
        };
    }

    /// `get_bits1(gb)`.  The C code keeps `result` in a `uint8_t`, so the
    /// left shift truncates to 8 bits before the final `>> 7`.
    fn get_bits1(&mut self) -> u32 {
        let o = usize::try_from(self.index >> 3).unwrap();
        let mut result = self.buf[o];
        result <<= (self.index & 7) as u32;
        result >>= 7;
        if self.index < self.size_in_bits_plus8 {
            self.index += 1;
        }
        u32::from(result)
    }

    /// `BITS_AVAILABLE(re, gb)`.
    fn bits_available(&self) -> bool {
        self.index < self.size_in_bits_plus8
    }

    fn get_bits_count(&self) -> i32 {
        self.index
    }
}

// ---------------------------------------------------------------------------
// decoders — literal ports of the non-cached branches of libavcodec/golomb.h
// ---------------------------------------------------------------------------

/// `get_ue_golomb(GetBitContext *)`.
fn get_ue_golomb(gb: &mut GetBitContext) -> i32 {
    let mut buf = gb.cache();
    if buf >= 1 << 27 {
        buf >>= 32 - 9;
        let len = ff_golomb_vlc_len[buf as usize];
        gb.skip_bits(i32::from(len));
        i32::from(ff_ue_golomb_vlc_code[buf as usize])
    } else {
        let log = 2 * av_log2(buf) - 31;
        gb.skip_bits(32 - log);
        if log < 7 {
            return AVERROR_INVALIDDATA;
        }
        // C: `buf >>= log` with a possibly negative `log` (UB; gcc emits a
        // masked shift on x86-64, replicated by `wrapping_shr`).
        buf = buf.wrapping_shr(log as u32);
        buf = buf.wrapping_sub(1);
        buf as i32
    }
}

/// `get_se_golomb(GetBitContext *)` (non-cached branch).
fn get_se_golomb(gb: &mut GetBitContext) -> i32 {
    let mut buf = gb.cache();
    if buf >= 1 << 27 {
        buf >>= 32 - 9;
        let len = ff_golomb_vlc_len[buf as usize];
        gb.skip_bits(i32::from(len));
        i32::from(ff_se_golomb_vlc_code[buf as usize])
    } else {
        let log = av_log2(buf);
        gb.skip_bits(31 - log);
        buf = gb.cache();
        buf >>= log as u32;
        gb.skip_bits(32 - log);
        let sign = 0u32.wrapping_sub(buf & 1);
        let v = ((buf >> 1) ^ sign).wrapping_sub(sign);
        v as i32
    }
}

/// `get_interleaved_ue_golomb(GetBitContext *)` (non-cached branch).
fn get_interleaved_ue_golomb(gb: &mut GetBitContext) -> u32 {
    let mut buf = gb.cache();
    if buf & 0xAA80_0000 != 0 {
        buf >>= 32 - 8;
        let len = ff_interleaved_golomb_vlc_len[buf as usize];
        gb.skip_bits(i32::from(len));
        return u32::from(ff_interleaved_ue_golomb_vlc_code[buf as usize]);
    }
    let mut ret: u32 = 1;
    loop {
        buf >>= 32 - 8;
        let len = ff_interleaved_golomb_vlc_len[buf as usize];
        gb.skip_bits(i32::from(len.min(8)));
        if len != 9 {
            ret = ret.wrapping_shl(((u32::from(len) - 1) >> 1) as u32);
            ret |= u32::from(ff_interleaved_dirac_golomb_vlc_code[buf as usize]);
            break;
        }
        ret = ret.wrapping_shl(4) | u32::from(ff_interleaved_dirac_golomb_vlc_code[buf as usize]);
        buf = gb.cache();
        if !(ret < 0x0800_0000 && gb.bits_available()) {
            break;
        }
    }
    ret.wrapping_sub(1)
}

/// `get_interleaved_se_golomb(GetBitContext *)` (non-cached branch).
fn get_interleaved_se_golomb(gb: &mut GetBitContext) -> i32 {
    let entry_index = gb.index;
    let mut buf = gb.cache();
    if buf & 0xAA80_0000 != 0 {
        buf >>= 32 - 8;
        let len = ff_interleaved_golomb_vlc_len[buf as usize];
        gb.skip_bits(i32::from(len));
        return i32::from(ff_interleaved_se_golomb_vlc_code[buf as usize]);
    }
    gb.skip_bits(8);
    buf |= 1u32 | (gb.cache() >> 8);
    if buf & 0xAAaa_AAAA == 0 {
        // Upstream returns INVALID_VLC before CLOSE_READER, so the
        // reader-local 8-bit skip never lands in gb->index.
        gb.index = entry_index;
        return INVALID_VLC;
    }
    let mut log: i32 = 31;
    while buf & 0x8000_0000 == 0 {
        // buf = (buf << 2) - ((buf << log) >> (log - 1)) + (buf >> 30);
        buf = buf
            .wrapping_shl(2)
            .wrapping_sub(buf.wrapping_shl(log as u32).wrapping_shr((log - 1) as u32))
            .wrapping_add(buf >> 30);
        log -= 1;
    }
    gb.skip_bits(63 - 2 * log - 8);
    let x = buf
        .wrapping_shl(log as u32)
        .wrapping_shr(log as u32)
        .wrapping_sub(1);
    let x = x ^ 0u32.wrapping_sub(buf & 1);
    let x = x.wrapping_add(1);
    (x as i32) >> 1
}

/// `dirac_get_se_golomb(GetBitContext *)`.
fn dirac_get_se_golomb(gb: &mut GetBitContext) -> i32 {
    let mut ret = get_interleaved_ue_golomb(gb);
    if ret != 0 {
        let sign = 0u32.wrapping_sub(gb.get_bits1());
        ret = (ret ^ sign).wrapping_sub(sign);
    }
    ret as i32
}

// ---------------------------------------------------------------------------
// transcript parsing
// ---------------------------------------------------------------------------

/// Parse `golomb_tab/tables.txt`:
/// `TABLE <name> <len>` followed by whitespace-separated decimal values,
/// terminated by `END`.
fn parse_tables(s: &str) -> Vec<(String, usize, Vec<i64>)> {
    let mut out: Vec<(String, usize, Vec<i64>)> = Vec::new();
    for line in s.lines() {
        let line = line.trim();
        if line.is_empty() || line == "END" {
            continue;
        }
        if let Some(rest) = line.strip_prefix("TABLE ") {
            let mut it = rest.split_whitespace();
            let name = it.next().expect("table name").to_string();
            let n = it
                .next()
                .expect("table length")
                .parse::<usize>()
                .expect("table length");
            out.push((name, n, Vec::new()));
        } else {
            let entry = out.last_mut().expect("values after TABLE");
            entry.2.extend(
                line.split_whitespace()
                    .map(|v| v.parse::<i64>().expect("value")),
            );
        }
    }
    out
}

// ---------------------------------------------------------------------------
// tests
// ---------------------------------------------------------------------------

/// Byte-exact replay of the gcc-compiled verbatim C table dump.
#[test]
fn tables_match_c_oracle() {
    let tables = parse_tables(TABLES);
    assert_eq!(tables.len(), 8, "expected 8 tables in transcript");

    let rust: Vec<(&str, Vec<i64>)> = vec![
        (
            "ff_golomb_vlc_len",
            ff_golomb_vlc_len.iter().map(|&v| i64::from(v)).collect(),
        ),
        (
            "ff_ue_golomb_vlc_code",
            ff_ue_golomb_vlc_code
                .iter()
                .map(|&v| i64::from(v))
                .collect(),
        ),
        (
            "ff_se_golomb_vlc_code",
            ff_se_golomb_vlc_code
                .iter()
                .map(|&v| i64::from(v))
                .collect(),
        ),
        (
            "ff_ue_golomb_len",
            ff_ue_golomb_len.iter().map(|&v| i64::from(v)).collect(),
        ),
        (
            "ff_interleaved_golomb_vlc_len",
            ff_interleaved_golomb_vlc_len
                .iter()
                .map(|&v| i64::from(v))
                .collect(),
        ),
        (
            "ff_interleaved_ue_golomb_vlc_code",
            ff_interleaved_ue_golomb_vlc_code
                .iter()
                .map(|&v| i64::from(v))
                .collect(),
        ),
        (
            "ff_interleaved_se_golomb_vlc_code",
            ff_interleaved_se_golomb_vlc_code
                .iter()
                .map(|&v| i64::from(v))
                .collect(),
        ),
        (
            "ff_interleaved_dirac_golomb_vlc_code",
            ff_interleaved_dirac_golomb_vlc_code
                .iter()
                .map(|&v| i64::from(v))
                .collect(),
        ),
    ];

    let mut total = 0usize;
    for (name, n, vals) in &tables {
        assert_eq!(
            vals.len(),
            *n,
            "table {name}: transcript holds {} entries, header says {n}",
            vals.len()
        );
        let expected = rust
            .iter()
            .find(|(rn, _)| rn == name)
            .unwrap_or_else(|| panic!("unknown table {name} in transcript"));
        assert_eq!(
            vals, &expected.1,
            "table {name}: Rust values differ from the C oracle"
        );
        total += n;
    }
    assert_eq!(total, 2816, "512*3 + 256*5 entries expected");
}

/// Type / length / anchor checks on the Rust declarations.
#[test]
fn table_types_and_lengths() {
    assert_eq!(ff_golomb_vlc_len.len(), 512);
    assert_eq!(ff_ue_golomb_vlc_code.len(), 512);
    assert_eq!(ff_se_golomb_vlc_code.len(), 512);
    assert_eq!(ff_ue_golomb_len.len(), 256);
    assert_eq!(ff_interleaved_golomb_vlc_len.len(), 256);
    assert_eq!(ff_interleaved_ue_golomb_vlc_code.len(), 256);
    assert_eq!(ff_interleaved_se_golomb_vlc_code.len(), 256);
    assert_eq!(ff_interleaved_dirac_golomb_vlc_code.len(), 256);

    // The signed tables must actually be i8 (negative entries exist).
    assert!(ff_se_golomb_vlc_code.iter().any(|&v| v < 0));
    assert!(ff_interleaved_se_golomb_vlc_code.iter().any(|&v| v < 0));

    // Anchor values from the C source.
    assert_eq!(ff_golomb_vlc_len[0], 19);
    assert_eq!(ff_golomb_vlc_len[511], 1);
    assert_eq!(ff_ue_golomb_vlc_code[256], 0);
    assert_eq!(ff_se_golomb_vlc_code[128], 1);
    assert_eq!(ff_ue_golomb_len[0], 1);
    assert_eq!(ff_ue_golomb_len[255], 17);
    assert_eq!(ff_interleaved_golomb_vlc_len[0], 9);
    assert_eq!(ff_interleaved_ue_golomb_vlc_code[0], 15);
    assert_eq!(ff_interleaved_se_golomb_vlc_code[0], 8);
    assert_eq!(ff_interleaved_dirac_golomb_vlc_code[0], 0);
    assert_eq!(ff_interleaved_dirac_golomb_vlc_code[1], 1);
}

/// Semantic replay: the Rust decoders over the Rust tables must reproduce
/// every value and bit position of the real C decoders.
#[test]
fn decode_matches_c_oracle() {
    let mut data: Vec<u8> = Vec::new();
    let mut cases = 0usize;
    let mut checks = 0usize;
    for line in DECODE.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if let Some(rest) = line.strip_prefix("CASE ") {
            let mut it = rest.split_whitespace();
            let _name = it.next().expect("case name");
            let hex = it.next().expect("case hex");
            data = hex_decode(hex);
            cases += 1;
            continue;
        }
        let mut it = line.split_whitespace();
        let kind = it.next().expect("decoder kind");
        let val = it.next().expect("value").parse::<i64>().expect("value");
        assert_eq!(it.next(), Some("POS"), "malformed line: {line}");
        let pos = it.next().expect("pos").parse::<i32>().expect("pos");
        assert_eq!(it.next(), None, "trailing tokens: {line}");

        let (got_val, got_pos) = match kind {
            "UE" => {
                let mut gb = GetBitContext::new(&data);
                let v = get_ue_golomb(&mut gb);
                (i64::from(v), gb.get_bits_count())
            }
            "SE" => {
                let mut gb = GetBitContext::new(&data);
                let v = get_se_golomb(&mut gb);
                (i64::from(v), gb.get_bits_count())
            }
            "IUE" => {
                let mut gb = GetBitContext::new(&data);
                let v = get_interleaved_ue_golomb(&mut gb);
                (i64::from(v), gb.get_bits_count())
            }
            "ISE" => {
                let mut gb = GetBitContext::new(&data);
                let v = get_interleaved_se_golomb(&mut gb);
                (i64::from(v), gb.get_bits_count())
            }
            "DSE" => {
                let mut gb = GetBitContext::new(&data);
                let v = dirac_get_se_golomb(&mut gb);
                (i64::from(v), gb.get_bits_count())
            }
            other => panic!("unknown decoder kind {other} in line: {line}"),
        };
        assert_eq!(
            (val, pos),
            (got_val, got_pos),
            "decoder {kind} mismatch (line: {line})"
        );
        checks += 1;
    }
    assert_eq!(cases, 39, "39 deterministic cases expected");
    assert_eq!(checks, 39 * 5, "5 decoders per case expected");
}
