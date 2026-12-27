// The C code mixes signed/unsigned and int/word-size conversions; every cast
// below reproduces those exact semantics (bit-exact integer math).
#![allow(clippy::unreadable_literal)]
#![allow(clippy::cast_possible_truncation)]
#![allow(clippy::cast_sign_loss)]
#![allow(clippy::cast_possible_wrap)]
#![allow(clippy::cast_lossless)]
#![allow(clippy::cast_precision_loss)]
#![allow(clippy::doc_markdown)]
#![allow(clippy::manual_range_contains)]
#![allow(clippy::must_use_candidate)]
#![allow(clippy::needless_lifetimes)]
#![allow(clippy::elidable_lifetime_names)]

//! `libavcodec/dolby_e_parse.c` — literal port of the Dolby E metadata
//! parser (FFmpeg release/9.1).
//!
//! This module ports `ff_dolby_e_parse_header()` and
//! `ff_dolby_e_convert_input()` plus the `DBEContext` /
//! `DolbyEHeaderInfo` types from `libavcodec/dolby_e.h`.  It is used by the
//! Dolby E decoder (`libavcodec/dolby_e.c`) and parser
//! (`libavcodec/dolby_e_parser.c`).
//!
//! # Differences from the C original
//!
//! - `avctx` logging is omitted; the exact `AVERROR_INVALIDDATA` return
//!   codes are preserved.  The C `void *avctx` member is therefore not
//!   represented.
//! - The C `GetBitContext` is a local `DbGb` checked-mode reader.  The
//!   crate-wide `rustmpeg_bitstream::GetBitContext` initialises
//!   `size_in_bits` from the *byte* length of a slice, while
//!   `ff_dolby_e_convert_input()` initialises it from an exact *bit* count
//!   (`nb_words * word_bits`, not necessarily a multiple of 8).  The
//!   byte-rounded size would change the final `get_bits_left() < 0`
//!   ("Read past end of metadata") error path, so the checked reader is
//!   reproduced here bit-exactly (32-bit BE cache, `SKIP_COUNTER` clamping
//!   at `size_in_bits_plus8`, zero-filled overreads).
//! - The C `const uint8_t *input` cursor is a `&'a [u8]` remaining slice.
//!   `skip_input()` shortens it from the front; reads past its end are
//!   zero-filled exactly like the C zero-padded `AV_INPUT_BUFFER_PADDING_SIZE`
//!   tail.  The one place C reads a byte that is then shifted out
//!   (`AV_RB24` key read for 16-bit words) is therefore value-identical.
//! - `word_bits` values other than 16/20/24 are `av_unreachable()` in C
//!   (undefined behaviour); the safe port returns `AVERROR_INVALIDDATA`.
//! - The `av_assert0(nb_words <= 1024u)` in `ff_dolby_e_convert_input()`
//!   becomes a `debug_assert!` (C aborts; release builds would corrupt the
//!   fixed buffer, the safe port's growable writer cannot).
//! - `init_get_bits()`'s C `!buffer` (NULL) check has no Rust analog; the
//!   buffer is always a valid slice.  The `bit_size` range check is
//!   preserved.
//!
//! All integer arithmetic is bit-exact: the 20-bit unpack path uses the
//! crate's `PutBitContext` (MSB-first, 64-bit accumulator, 8-byte flushes)
//! which reproduces `put_bits(20, ...)` / `flush_put_bits()` byte-for-byte.

use rustmpeg_bitstream::PutBitContext;
use rustmpeg_util::AVERROR_INVALIDDATA;

/// `FRAME_SAMPLES` (dolby_e.h).
pub const FRAME_SAMPLES: i32 = 1792;
/// `MAX_PROG_CONF` (dolby_e.h).
pub const MAX_PROG_CONF: i32 = 23;
/// `MAX_PROGRAMS` (dolby_e.h).
pub const MAX_PROGRAMS: i32 = 8;
/// `MAX_CHANNELS` (dolby_e.h).
pub const MAX_CHANNELS: i32 = 8;
/// `AV_INPUT_BUFFER_PADDING_SIZE` (libavcodec/defs.h).
pub const AV_INPUT_BUFFER_PADDING_SIZE: usize = 64;
/// `sizeof(((DBEContext *)0)->buffer)` = `1024 * 3 + AV_INPUT_BUFFER_PADDING_SIZE`.
pub const BUFFER_SIZE: usize = 1024 * 3 + AV_INPUT_BUFFER_PADDING_SIZE;

/// `nb_programs_tab[MAX_PROG_CONF + 1]` (dolby_e_parse.c).
const NB_PROGRAMS_TAB: [u8; (MAX_PROG_CONF + 1) as usize] = [
    2, 3, 2, 3, 4, 5, 4, 5, 6, 7, 8, 1, 2, 3, 3, 4, 5, 6, 1, 2, 3, 4, 1, 1,
];

/// `nb_channels_tab[MAX_PROG_CONF + 1]` (dolby_e_parse.c).
const NB_CHANNELS_TAB: [u8; (MAX_PROG_CONF + 1) as usize] = [
    8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 6, 6, 6, 6, 6, 6, 6, 4, 4, 4, 4, 8, 8,
];

/// `sample_rate_tab[16]` (dolby_e_parse.c).  Only the first six entries are
/// non-zero; the rest are implicit zeros.
const SAMPLE_RATE_TAB: [u16; 16] = [
    0, 42965, 43008, 44800, 53706, 53760, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
];

/// `AV_RB16` with zero-fill past the end (C relies on input padding).
#[inline]
fn rb16(buf: &[u8], off: usize) -> u16 {
    let hi = buf.get(off).copied().unwrap_or(0) as u16;
    let lo = buf.get(off + 1).copied().unwrap_or(0) as u16;
    (hi << 8) | lo
}

/// `AV_RB24` with zero-fill past the end (C relies on input padding).
#[inline]
fn rb24(buf: &[u8], off: usize) -> u32 {
    let b0 = buf.get(off).copied().unwrap_or(0) as u32;
    let b1 = buf.get(off + 1).copied().unwrap_or(0) as u32;
    let b2 = buf.get(off + 2).copied().unwrap_or(0) as u32;
    (b0 << 16) | (b1 << 8) | b2
}

/// `AV_WB16` with bounds-checked stores (C writes into the fixed buffer).
#[inline]
fn wb16(dst: &mut [u8], off: usize, v: u16) {
    if off < dst.len() {
        dst[off] = (v >> 8) as u8;
    }
    if off + 1 < dst.len() {
        dst[off + 1] = v as u8;
    }
}

/// `AV_WB24` with bounds-checked stores.
#[inline]
fn wb24(dst: &mut [u8], off: usize, v: u32) {
    if off < dst.len() {
        dst[off] = (v >> 16) as u8;
    }
    if off + 1 < dst.len() {
        dst[off + 1] = (v >> 8) as u8;
    }
    if off + 2 < dst.len() {
        dst[off + 2] = v as u8;
    }
}

/// Zero-filled byte read used by the bit cache (C reads the zero-padded
/// `AV_INPUT_BUFFER_PADDING_SIZE` tail).
#[inline]
fn byte_at(buf: &[u8], i: usize) -> u8 {
    buf.get(i).copied().unwrap_or(0)
}

/// `UPDATE_CACHE_BE` (32-bit cache):
/// `(uint32_t)(AV_RB32(buf + index>>3) << (index & 7))`.
#[inline]
fn update_cache_be(buf: &[u8], index: i32) -> u32 {
    let off = (index >> 3) as usize;
    let shift = (index & 7) as u32;
    let v = u32::from_be_bytes([
        byte_at(buf, off),
        byte_at(buf, off + 1),
        byte_at(buf, off + 2),
        byte_at(buf, off + 3),
    ]);
    v << shift
}

/// `UPDATE_CACHE_BE_32` (64-bit cache, `HAVE_FAST_64BIT`):
/// `(uint32_t)((AV_RB64(buf + index>>3) << (index & 7)) >> 32)`.
#[inline]
fn update_cache_be_32(buf: &[u8], index: i32) -> u32 {
    let off = (index >> 3) as usize;
    let shift = (index & 7) as u32;
    let mut b = [0u8; 8];
    for (k, slot) in b.iter_mut().enumerate() {
        *slot = byte_at(buf, off + k);
    }
    let v = u64::from_be_bytes(b);
    ((v << shift) >> 32) as u32
}

/// `GetBitContext` (libavcodec/get_bits.h) in the default checked,
/// non-cached, big-endian configuration (`CACHED_BITSTREAM_READER == 0`,
/// `UNCHECKED_BITSTREAM_READER == 0`).  Only the state is stored; the
/// buffer is passed to each accessor because the C `buffer` pointer points
/// into `DBEContext::buffer`, which cannot be aliased by a safe
/// self-referential struct.
///
/// `index` / `size_in_bits` / `size_in_bits_plus8` mirror the C fields and
/// are public so callers can inspect them exactly like the C struct.
#[derive(Debug, Clone, Copy)]
pub struct DbGb {
    /// `GetBitContext::index`.
    pub index: i32,
    /// `GetBitContext::size_in_bits`.
    pub size_in_bits: i32,
    /// `GetBitContext::size_in_bits_plus8`.
    pub size_in_bits_plus8: i32,
}

impl DbGb {
    /// `init_get_bits(s, buffer, bit_size)` (checked, BE).  Returns
    /// `(ctx, ret)`; `ret` is 0 or `AVERROR_INVALIDDATA` exactly like the C
    /// return value (the C function also zeroes the context on error).
    #[must_use]
    pub fn init_get_bits(_buffer: &[u8], bit_size: i32) -> (Self, i32) {
        // C: if (bit_size >= INT_MAX - FFMAX(7, AV_INPUT_BUFFER_PADDING_SIZE*8)
        //     || bit_size < 0 || !buffer) { bit_size = 0; buffer = NULL; ret = AVERROR_INVALIDDATA; }
        // The `!buffer` (NULL) check is subsumed: Rust slices are never NULL.
        if bit_size >= i32::MAX - 512 || bit_size < 0 {
            return (
                Self {
                    index: 0,
                    size_in_bits: 0,
                    size_in_bits_plus8: 8,
                },
                AVERROR_INVALIDDATA,
            );
        }
        (
            Self {
                index: 0,
                size_in_bits: bit_size,
                size_in_bits_plus8: bit_size + 8,
            },
            0,
        )
    }

    /// `get_bits_count`.
    #[must_use]
    #[inline]
    pub const fn get_bits_count(&self) -> i32 {
        self.index
    }

    /// `get_bits_bytesize(s, round_up)`.
    #[must_use]
    #[inline]
    pub const fn get_bits_bytesize(&self, round_up: bool) -> i32 {
        (self.size_in_bits + if round_up { 7 } else { 0 }) >> 3
    }

    /// `get_bits_left` = `BITS_LEFT` (`size_in_bits - index`).
    #[must_use]
    #[inline]
    pub const fn get_bits_left(&self) -> i32 {
        self.size_in_bits - self.index
    }

    /// `SKIP_COUNTER` (checked): `index = FFMIN(size_in_bits_plus8, index + n)`.
    /// C performs the addition in `unsigned int`; the operands are
    /// non-negative and bounded here so `wrapping_add` is equivalent.
    #[inline]
    fn skip_counter(&mut self, n: i32) {
        let next = self.index.wrapping_add(n);
        self.index = if next < self.size_in_bits_plus8 {
            next
        } else {
            self.size_in_bits_plus8
        };
    }

    /// `get_bits(s, n)`, 1..=25 (C `av_assert2`; 0/negative and >32 are
    /// undefined behaviour in C and return 0 in the safe port).
    #[inline]
    pub fn get_bits(&mut self, buf: &[u8], n: i32) -> u32 {
        debug_assert!((1..=25).contains(&n));
        if !(1..=32).contains(&n) {
            return 0;
        }
        let cache = update_cache_be(buf, self.index);
        let tmp = cache >> (32 - n as u32);
        self.skip_counter(n);
        tmp
    }

    /// `get_bitsz(s, n)` — 0 if `n == 0` else `get_bits`.
    #[inline]
    pub fn get_bitsz(&mut self, buf: &[u8], n: i32) -> u32 {
        if n == 0 {
            0
        } else {
            self.get_bits(buf, n)
        }
    }

    /// `get_bits_long(s, n)`, 0..=32.  `HAVE_FAST_64BIT` path: for `n > 25`
    /// the 64-bit cache is used.  (For runtime `n <= 25` C also takes the
    /// 64-bit path, but the 32-bit window yields identical bits.)
    #[inline]
    pub fn get_bits_long(&mut self, buf: &[u8], n: i32) -> u32 {
        debug_assert!((0..=32).contains(&n));
        if !(0..=32).contains(&n) {
            return 0;
        }
        if n == 0 {
            return 0;
        }
        if n <= 25 {
            return self.get_bits(buf, n);
        }
        let cache = update_cache_be_32(buf, self.index);
        let tmp = cache >> (32 - n as u32);
        self.skip_counter(n);
        tmp
    }

    /// `get_bits1(s)`: single-bit read; `index` only advances while
    /// `index < size_in_bits_plus8` (checked mode).
    #[inline]
    pub fn get_bits1(&mut self, buf: &[u8]) -> u32 {
        let index = self.index;
        let b = byte_at(buf, (index >> 3) as usize);
        let result = ((b << (index & 7)) >> 7) as u32;
        if index < self.size_in_bits_plus8 {
            self.index = index + 1;
        }
        result
    }

    /// `get_sbits(s, n)` — sign-extended read (`NEG_SSR32`).
    #[inline]
    pub fn get_sbits(&mut self, buf: &[u8], n: i32) -> i32 {
        debug_assert!((1..=25).contains(&n));
        if !(1..=32).contains(&n) {
            return 0;
        }
        let cache = update_cache_be(buf, self.index);
        let tmp = (cache as i32) >> (32 - n);
        self.skip_counter(n);
        tmp
    }

    /// `show_bits(s, n)`, 1..=32 (peek without consuming).
    #[inline]
    pub fn show_bits(&self, buf: &[u8], n: i32) -> u32 {
        debug_assert!((1..=32).contains(&n));
        if !(1..=32).contains(&n) {
            return 0;
        }
        let cache = update_cache_be(buf, self.index);
        cache >> (32 - n as u32)
    }

    /// `skip_bits(s, n)` / `skip_bits_long(s, n)` (checked):
    /// `index += av_clip(n, -index, size_in_bits_plus8 - index)`.
    #[inline]
    pub fn skip_bits(&mut self, n: i32) {
        let lo = -self.index;
        let hi = self.size_in_bits_plus8 - self.index;
        let clamped = if n < lo {
            lo
        } else if n > hi {
            hi
        } else {
            n
        };
        self.index += clamped;
    }

    /// `skip_bits1(s)`.
    #[inline]
    pub fn skip_bits1(&mut self) {
        self.skip_bits(1);
    }
}

/// `DolbyEHeaderInfo` (dolby_e.h).  Coded elements plus derived values.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DolbyEHeaderInfo {
    /// `prog_conf`.
    pub prog_conf: i32,
    /// `nb_channels`.
    pub nb_channels: i32,
    /// `nb_programs`.
    pub nb_programs: i32,
    /// `fr_code`.
    pub fr_code: i32,
    /// `fr_code_orig`.
    pub fr_code_orig: i32,
    /// `ch_size[MAX_CHANNELS]`.
    pub ch_size: [i32; MAX_CHANNELS as usize],
    /// `mtd_ext_size`.
    pub mtd_ext_size: i32,
    /// `meter_size`.
    pub meter_size: i32,
    /// `rev_id[MAX_CHANNELS]`.
    pub rev_id: [i32; MAX_CHANNELS as usize],
    /// `begin_gain[MAX_CHANNELS]`.
    pub begin_gain: [i32; MAX_CHANNELS as usize],
    /// `end_gain[MAX_CHANNELS]`.
    pub end_gain: [i32; MAX_CHANNELS as usize],
    /// `multi_prog_warned`.
    pub multi_prog_warned: i32,
    /// `output_channel_order`.
    pub output_channel_order: i32,
    /// `sample_rate`.
    pub sample_rate: i32,
}

/// `DBEContext` (dolby_e.h) — Dolby E reading context used by the decoder
/// and parser.
///
/// The C `void *avctx` member (only used for `av_log`) is not represented.
/// The C `const uint8_t *input` cursor is a `&'a [u8]` remaining slice
/// (see module docs); `input_size` is the number of *words* remaining,
/// exactly like C.
#[derive(Debug, Clone)]
pub struct DBEContext<'a> {
    /// `GetBitContext gb`.
    pub gb: DbGb,
    /// `const uint8_t *input` — remaining input slice.
    pub input: &'a [u8],
    /// `int input_size` — words remaining.
    pub input_size: i32,
    /// `int word_bits`.
    pub word_bits: i32,
    /// `int word_bytes`.
    pub word_bytes: i32,
    /// `int key_present`.
    pub key_present: i32,
    /// `DolbyEHeaderInfo metadata`.
    pub metadata: DolbyEHeaderInfo,
    /// `uint8_t buffer[1024 * 3 + AV_INPUT_BUFFER_PADDING_SIZE]`.
    pub buffer: [u8; BUFFER_SIZE],
}

impl<'a> DBEContext<'a> {
    /// Zeroed context (C callers `memset` the struct or allocate it with
    /// `av_mallocz`, so every field — including the `GetBitContext` — starts
    /// at zero).
    #[must_use]
    pub fn new() -> Self {
        Self {
            gb: DbGb {
                index: 0,
                size_in_bits: 0,
                size_in_bits_plus8: 0,
            },
            input: &[],
            input_size: 0,
            word_bits: 0,
            word_bytes: 0,
            key_present: 0,
            metadata: DolbyEHeaderInfo::default(),
            buffer: [0; BUFFER_SIZE],
        }
    }

    /// `get_bits(&s->gb, n)` convenience.
    #[inline]
    pub fn get_bits(&mut self, n: i32) -> u32 {
        self.gb.get_bits(&self.buffer, n)
    }

    /// `get_bitsz(&s->gb, n)` convenience.
    #[inline]
    pub fn get_bitsz(&mut self, n: i32) -> u32 {
        self.gb.get_bitsz(&self.buffer, n)
    }

    /// `get_bits_long(&s->gb, n)` convenience.
    #[inline]
    pub fn get_bits_long(&mut self, n: i32) -> u32 {
        self.gb.get_bits_long(&self.buffer, n)
    }

    /// `get_bits1(&s->gb)` convenience.
    #[inline]
    pub fn get_bits1(&mut self) -> u32 {
        self.gb.get_bits1(&self.buffer)
    }

    /// `get_sbits(&s->gb, n)` convenience.
    #[inline]
    pub fn get_sbits(&mut self, n: i32) -> i32 {
        self.gb.get_sbits(&self.buffer, n)
    }

    /// `show_bits(&s->gb, n)` convenience.
    #[inline]
    pub fn show_bits(&self, n: i32) -> u32 {
        self.gb.show_bits(&self.buffer, n)
    }

    /// `get_bits_left(&s->gb)` convenience.
    #[inline]
    pub fn get_bits_left(&self) -> i32 {
        self.gb.get_bits_left()
    }

    /// `skip_bits(&s->gb, n)` convenience.
    #[inline]
    pub fn skip_bits(&mut self, n: i32) {
        self.gb.skip_bits(n);
    }

    /// `skip_bits1(&s->gb)` convenience.
    #[inline]
    pub fn skip_bits1(&mut self) {
        self.gb.skip_bits1();
    }

    /// `skip_bits_long(&s->gb, n)` convenience.
    #[inline]
    pub fn skip_bits_long(&mut self, n: i32) {
        self.gb.skip_bits(n);
    }
}

impl<'a> Default for DBEContext<'a> {
    fn default() -> Self {
        Self::new()
    }
}

/// `skip_input` (dolby_e_parse.c).
fn skip_input(s: &mut DBEContext, nb_words: i32) -> i32 {
    if nb_words > s.input_size {
        return AVERROR_INVALIDDATA;
    }

    // C: s->input += nb_words * s->word_bytes;  (pointer advances forward,
    // shortening the remaining slice from the front).
    let delta = i64::from(nb_words) * i64::from(s.word_bytes);
    let cur = s.input.len() as i64;
    s.input = if delta >= 0 && delta <= cur {
        &s.input[delta as usize..]
    } else {
        // C would walk the pointer out of the buffer (undefined); the safe
        // port clamps to an empty slice (all reads then zero-fill).
        &[]
    };
    s.input_size -= nb_words;
    0
}

/// `parse_key` (dolby_e_parse.c).
fn parse_key(s: &mut DBEContext) -> i32 {
    if s.key_present != 0 {
        let key = s.input;
        let ret = skip_input(s, 1);
        if ret < 0 {
            return ret;
        }
        // C: return AV_RB24(key) >> 24 - s->word_bits;
        // (precedence: >> (24 - word_bits); the low byte read for 16-bit
        // words is shifted out, so zero-fill is value-identical)
        return (rb24(key, 0) >> (24 - s.word_bits)) as i32;
    }
    0
}

/// `ff_dolby_e_convert_input` (dolby_e_parse.c).
///
/// Use the provided key to transform the input into data (put into
/// `s.buffer`) suitable for further processing and initialize `s.gb` to
/// read said data.
pub fn ff_dolby_e_convert_input(s: &mut DBEContext, nb_words: i32, key: i32) -> i32 {
    let src = s.input;
    let dst = &mut s.buffer;

    // av_assert0(nb_words <= 1024u)
    debug_assert!(nb_words <= 1024);

    if nb_words > s.input_size {
        // av_log(s->avctx, AV_LOG_ERROR, "Packet too short\n")
        return AVERROR_INVALIDDATA;
    }

    let word_bits = s.word_bits;

    match word_bits {
        16 => {
            for i in 0..nb_words.max(0) as usize {
                let v = rb16(src, i * 2) ^ (key as u16);
                wb16(dst, i * 2, v);
            }
        }
        20 => {
            let mut pb = PutBitContext::new();
            for i in 0..nb_words.max(0) as usize {
                // C: put_bits(&pb, 20, AV_RB24(src) >> 4 ^ key);
                let v = (rb24(src, i * 3) >> 4) ^ (key as u32);
                pb.put_bits(20, u64::from(v));
            }
            pb.flush_put_bits();
            let out = pb.output();
            let n = out.len().min(dst.len());
            dst[..n].copy_from_slice(&out[..n]);
        }
        24 => {
            for i in 0..nb_words.max(0) as usize {
                let v = rb24(src, i * 3) ^ (key as u32);
                wb24(dst, i * 3, v);
            }
        }
        _ => {
            // C: av_unreachable("ff_dolby_e_parse_header() only sets 16, 20,
            // 24 and errors out otherwise") — undefined behaviour.  The safe
            // port rejects it.
            return AVERROR_INVALIDDATA;
        }
    }

    // return init_get_bits(&s->gb, s->buffer, nb_words * s->word_bits);
    // (C advances `src` by word_bytes per iteration; the slice cursor does
    // not move here — only skip_input() advances s->input.)
    let (gb, ret) = DbGb::init_get_bits(&s.buffer, nb_words.wrapping_mul(word_bits));
    s.gb = gb;
    ret
}

/// `ff_dolby_e_parse_header` (dolby_e_parse.c).
///
/// Initialize `DBEContext` and parse Dolby E metadata.  Sets
/// `word_bits`/`word_bytes`, `input`, `input_size`, `key_present` and parses
/// the header up to the `end_gain` element.
///
/// @param s     DBEContext (out).
/// @param buf   raw input buffer.
/// @param buf_size must be 3 bytes at least.
/// @return 0 on success, `AVERROR_INVALIDDATA` on error.
pub fn ff_dolby_e_parse_header<'b>(s: &mut DBEContext<'b>, buf: &'b [u8], buf_size: i32) -> i32 {
    if buf_size < 3 {
        return AVERROR_INVALIDDATA;
    }

    // C: hdr = AV_RB24(buf);
    let hdr = rb24(buf, 0);
    if hdr & 0xfffffe == 0x7888e {
        s.word_bits = 24;
    } else if hdr & 0xffffe0 == 0x788e0 {
        s.word_bits = 20;
    } else if hdr & 0xfffe00 == 0x78e00 {
        s.word_bits = 16;
    } else {
        // av_log(s->avctx, AV_LOG_ERROR, "Invalid frame header\n")
        return AVERROR_INVALIDDATA;
    }

    s.word_bytes = (s.word_bits + 7) >> 3;
    // C: s->input = buf + s->word_bytes;  (clamp defensively against a
    // buf shorter than buf_size, which would be UB in C)
    let n = (buf_size as usize).min(buf.len());
    s.input = buf.get(s.word_bytes as usize..n).unwrap_or(&[]);
    s.input_size = buf_size / s.word_bytes - 1;
    s.key_present = ((hdr >> (24 - s.word_bits)) & 1) as i32;

    let key = parse_key(s);
    if key < 0 {
        return key;
    }
    let ret = ff_dolby_e_convert_input(s, 1, key);
    if ret < 0 {
        return ret;
    }

    s.skip_bits(4);
    let mtd_size = s.get_bits(10);
    if mtd_size == 0 {
        // av_log(s->avctx, AV_LOG_ERROR, "Invalid metadata size\n")
        return AVERROR_INVALIDDATA;
    }

    let ret = ff_dolby_e_convert_input(s, mtd_size as i32, key);
    if ret < 0 {
        return ret;
    }

    s.skip_bits(14);
    s.metadata.prog_conf = s.get_bits(6) as i32;
    if s.metadata.prog_conf > MAX_PROG_CONF {
        // av_log(s->avctx, AV_LOG_ERROR, "Invalid program configuration\n")
        return AVERROR_INVALIDDATA;
    }

    s.metadata.nb_channels = NB_CHANNELS_TAB[s.metadata.prog_conf as usize] as i32;
    s.metadata.nb_programs = NB_PROGRAMS_TAB[s.metadata.prog_conf as usize] as i32;

    s.metadata.fr_code = s.get_bits(4) as i32;
    s.metadata.fr_code_orig = s.get_bits(4) as i32;
    // C assigns sample_rate inside the condition, so it is left set even when
    // the fr_code_orig check below fails:
    //   if (!(header->sample_rate = sample_rate_tab[header->fr_code]) ||
    //       !sample_rate_tab[header->fr_code_orig]) { ... }
    s.metadata.sample_rate = SAMPLE_RATE_TAB[s.metadata.fr_code as usize] as i32;
    if s.metadata.sample_rate == 0 || SAMPLE_RATE_TAB[s.metadata.fr_code_orig as usize] == 0 {
        // av_log(s->avctx, AV_LOG_ERROR, "Invalid frame rate code\n")
        return AVERROR_INVALIDDATA;
    }

    s.skip_bits_long(88);
    for i in 0..s.metadata.nb_channels as usize {
        s.metadata.ch_size[i] = s.get_bits(10) as i32;
    }
    s.metadata.mtd_ext_size = s.get_bits(8) as i32;
    s.metadata.meter_size = s.get_bits(8) as i32;

    s.skip_bits_long(10 * s.metadata.nb_programs);
    for i in 0..s.metadata.nb_channels as usize {
        s.metadata.rev_id[i] = s.get_bits(4) as i32;
        s.skip_bits1();
        s.metadata.begin_gain[i] = s.get_bits(10) as i32;
        s.metadata.end_gain[i] = s.get_bits(10) as i32;
    }

    if s.get_bits_left() < 0 {
        // av_log(s->avctx, AV_LOG_ERROR, "Read past end of metadata\n")
        return AVERROR_INVALIDDATA;
    }

    skip_input(s, mtd_size as i32 + 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(s: &str) -> Vec<u8> {
        (0..s.len())
            .step_by(2)
            .filter_map(|i| u8::from_str_radix(s.get(i..i + 2)?, 16).ok())
            .collect()
    }

    #[test]
    fn tables_are_complete() {
        assert_eq!(NB_PROGRAMS_TAB.len(), (MAX_PROG_CONF + 1) as usize);
        assert_eq!(NB_CHANNELS_TAB.len(), (MAX_PROG_CONF + 1) as usize);
        assert_eq!(SAMPLE_RATE_TAB.len(), 16);
        assert_eq!(SAMPLE_RATE_TAB[1], 42965);
        assert_eq!(SAMPLE_RATE_TAB[5], 53760);
        assert_eq!(NB_CHANNELS_TAB[0], 8);
        assert_eq!(NB_PROGRAMS_TAB[0], 2);
        assert_eq!(NB_CHANNELS_TAB[18], 4);
        assert_eq!(NB_PROGRAMS_TAB[18], 1);
    }

    // 24-bit, prog_conf=0 (8ch/2prog), fr_code=1 (42965 Hz), no key.
    const VALID_24: &str = "07888e0048011000000000000000000000000c0a0441807c260b434a55a00000100a03a010051c0d84340982ed0621d803c120c238aac14862000000";

    #[test]
    fn parse_valid_24bit_frame() {
        let buf = hex(VALID_24);
        let mut s = DBEContext::new();
        let ret = ff_dolby_e_parse_header(&mut s, &buf, buf.len() as i32);
        assert_eq!(ret, 0);
        assert_eq!(s.word_bits, 24);
        assert_eq!(s.word_bytes, 3);
        assert_eq!(s.key_present, 0);
        assert_eq!(s.input_size, 0);
        assert_eq!(s.metadata.prog_conf, 0);
        assert_eq!(s.metadata.nb_channels, 8);
        assert_eq!(s.metadata.nb_programs, 2);
        assert_eq!(s.metadata.fr_code, 1);
        assert_eq!(s.metadata.fr_code_orig, 1);
        assert_eq!(s.metadata.sample_rate, 42965);
        assert_eq!(s.metadata.ch_size, [3, 10, 17, 24, 31, 38, 45, 52]);
        assert_eq!(s.metadata.mtd_ext_size, 0xA5);
        assert_eq!(s.metadata.meter_size, 0x5A);
        assert_eq!(s.metadata.rev_id, [1, 4, 7, 10, 13, 0, 3, 6]);
        assert_eq!(s.metadata.begin_gain, [5, 16, 27, 38, 49, 60, 71, 82]);
        assert_eq!(s.metadata.end_gain, [7, 20, 33, 46, 59, 72, 85, 98]);
        assert_eq!(s.gb.get_bits_left(), 0);
    }

    #[test]
    fn parse_error_paths() {
        // buf_size < 3 (fresh context per call: the context borrows the buffer)
        let short = [0u8; 3];
        for n in 0..3 {
            let mut s = DBEContext::new();
            assert_eq!(
                ff_dolby_e_parse_header(&mut s, &short[..n], n as i32),
                AVERROR_INVALIDDATA
            );
        }
        // bad sync
        let buf = [0u8; 64];
        let mut s = DBEContext::new();
        assert_eq!(
            ff_dolby_e_parse_header(&mut s, &buf, 64),
            AVERROR_INVALIDDATA
        );
        // mtd_size == 0
        let buf = hex("07888e000001100000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000");
        let mut s = DBEContext::new();
        assert_eq!(
            ff_dolby_e_parse_header(&mut s, &buf, buf.len() as i32),
            AVERROR_INVALIDDATA
        );
    }

    #[test]
    fn gb_checked_clamp() {
        let buf = [0xFFu8, 0xFF, 0xF0, 0x00, 0x00, 0x00, 0x00, 0x00];
        let (mut gb, ret) = DbGb::init_get_bits(&buf, 20);
        assert_eq!(ret, 0);
        assert_eq!(gb.get_bits(&buf, 20), 0xFFFFF);
        assert_eq!(gb.get_bits(&buf, 4), 0);
        assert_eq!(gb.get_bits_left(), -4);
        assert_eq!(gb.index, 24);
        let (mut gb, _) = DbGb::init_get_bits(&buf, 20);
        gb.skip_bits(100);
        assert_eq!(gb.index, 28);
        let (gb, ret) = DbGb::init_get_bits(&buf, -1);
        assert_eq!(ret, AVERROR_INVALIDDATA);
        assert_eq!(gb.size_in_bits, 0);
    }

    #[test]
    fn convert_20bit_roundtrip() {
        let data: Vec<u8> = (0..60u8).map(|i| i.wrapping_mul(37) ^ 0x5A).collect();
        let mut s = DBEContext::new();
        s.word_bits = 20;
        s.word_bytes = 3;
        s.input = &data;
        s.input_size = data.len() as i32 / 3;
        assert_eq!(ff_dolby_e_convert_input(&mut s, 10, 0xABCDE), 0);
        assert_eq!(s.gb.size_in_bits, 200);
        let w0 = (((data[0] as u32) << 16 | (data[1] as u32) << 8 | data[2] as u32) >> 4)
            ^ 0xABCDE;
        assert_eq!(s.get_bits(20), w0 & 0xFFFFF);
    }
}
