//! `zlib_wrapper.c` - wrappers around the zlib stream API.
//!
//! Upstream (release/9.1) is 90 lines of glue: `FFZStream` bundles a
//! `z_stream` with an `inited` flag, `ff_inflate_init()`/`ff_deflate_init()`
//! initialise the stream (returning `AVERROR_EXTERNAL` and logging on zlib
//! failure) and the matching `*_end()` functions call `inflateEnd()` /
//! `deflateEnd()` only when `inited` is set, clearing it afterwards.
//!
//! This port keeps that contract exactly (including zlib's level
//! validation) on top of the workspace's pure-Rust codecs instead of the
//! external zlib: inflate is backed by [`crate::inflate_safe`] and deflate by
//! `rustmpeg_bitstream`'s deterministic stored/fixed-Huffman zlib writers.
//!
//! Limits versus zlib (documented, not silent):
//! * inflate output is emitted per complete DEFLATE block once the whole
//!   stream is available; a caller that expects bytes from a half-received
//!   block gets `Z_OK` with no output instead.
//! * the Adler-32 trailer is not verified (same as the rest of the
//!   workspace's inflate).
//! * deflate output is a valid zlib stream, not zlib's byte stream.

use crate::inflate_safe::inflate_zlib_bounded_ex;
use rustmpeg_bitstream::inflate::{deflate_zlib_fixed, deflate_zlib_stored};
use rustmpeg_util::error::AVERROR_EXTERNAL;

// zlib constants (zlib.h), same values upstream compiles against.
pub const Z_NO_FLUSH: i32 = 0;
pub const Z_PARTIAL_FLUSH: i32 = 1;
pub const Z_SYNC_FLUSH: i32 = 2;
pub const Z_FULL_FLUSH: i32 = 3;
pub const Z_FINISH: i32 = 4;
pub const Z_BLOCK: i32 = 5;
pub const Z_TREES: i32 = 6;

pub const Z_OK: i32 = 0;
pub const Z_STREAM_END: i32 = 1;
pub const Z_NEED_DICT: i32 = 2;
pub const Z_ERRNO: i32 = -1;
pub const Z_STREAM_ERROR: i32 = -2;
pub const Z_DATA_ERROR: i32 = -3;
pub const Z_MEM_ERROR: i32 = -4;
pub const Z_BUF_ERROR: i32 = -5;
pub const Z_VERSION_ERROR: i32 = -6;

pub const Z_DEFAULT_COMPRESSION: i32 = -1;

/// Which engine the current stream drives (the C side distinguishes them
/// only by which `z_stream` member functions the caller invokes).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ZMode {
    #[default]
    None,
    Inflate,
    Deflate,
}

/// `FFZStream`: the `z_stream` state plus the `inited` flag.
#[derive(Default)]
pub struct FFZStream {
    pub inited: bool,
    mode: ZMode,
    /// All input bytes of the current inflate stream (zlib keeps a pointer
    /// into the caller's buffer; the Rust port owns the bytes so a stream can
    /// be resumed across calls).
    input: Vec<u8>,
    /// Output decoded so far for the current inflate stream.
    produced: Vec<u8>,
    /// How much of `produced` was already handed to the caller.
    emitted: usize,
    /// The complete stream has been decoded.
    decode_done: bool,
    /// Input accumulated on the deflate side.
    def_input: Vec<u8>,
    /// Deflate output not yet copied to the caller.
    def_pending: Vec<u8>,
    def_finished: bool,
    /// Compression level passed to `ff_deflate_init()`.
    level: i32,
}

impl FFZStream {
    pub fn new() -> Self {
        Self::default()
    }

    /// Current engine kind.
    pub fn mode(&self) -> ZMode {
        self.mode
    }

    /// `ff_inflate_init()`: (re)initialise the stream for inflating.
    /// Returns 0 on success, `AVERROR_EXTERNAL` on failure.
    pub fn ff_inflate_init(&mut self) -> i32 {
        self.inited = false;
        self.mode = ZMode::Inflate;
        self.input.clear();
        self.produced.clear();
        self.emitted = 0;
        self.decode_done = false;
        self.inited = true;
        0
    }

    /// `ff_inflate_end()`: release the stream iff it was initialised.
    pub fn ff_inflate_end(&mut self) {
        if self.inited {
            self.inited = false;
            self.mode = ZMode::None;
        }
    }

    /// `ff_deflate_init()`: (re)initialise the stream for deflating.
    /// Levels accepted by zlib's `deflateInit()` are `Z_DEFAULT_COMPRESSION`
    /// and 0..=9; anything else is `Z_STREAM_ERROR`, which upstream reports
    /// as `AVERROR_EXTERNAL`.
    pub fn ff_deflate_init(&mut self, level: i32) -> i32 {
        self.inited = false;
        if level != Z_DEFAULT_COMPRESSION && !(0..=9).contains(&level) {
            return AVERROR_EXTERNAL;
        }
        self.mode = ZMode::Deflate;
        self.level = level;
        self.def_input.clear();
        self.def_pending.clear();
        self.def_finished = false;
        self.inited = true;
        0
    }

    /// `ff_deflate_end()`: release the stream iff it was initialised.
    pub fn ff_deflate_end(&mut self) {
        if self.inited {
            self.inited = false;
            self.mode = ZMode::None;
        }
    }

    /// `inflateReset()`: restart the inflate stream, keeping it initialised.
    pub fn inflate_reset(&mut self) -> i32 {
        if self.mode != ZMode::Inflate {
            return Z_STREAM_ERROR;
        }
        self.input.clear();
        self.produced.clear();
        self.emitted = 0;
        self.decode_done = false;
        Z_OK
    }

    fn drain(&mut self, output: &mut [u8]) -> usize {
        let n = (self.produced.len() - self.emitted).min(output.len());
        output[..n].copy_from_slice(&self.produced[self.emitted..self.emitted + n]);
        self.emitted += n;
        n
    }

    /// Decode the buffered stream with `cap` output bytes allowed, only
    /// accepting the result when the decoder did not run past the input
    /// (a truncated stream can otherwise look complete thanks to the
    /// zero-filling bit reader).
    fn try_decode(&mut self, cap: usize) -> Option<Vec<u8>> {
        let payload_bits = self.input.len().saturating_sub(6) * 8;
        match inflate_zlib_bounded_ex(&self.input, cap) {
            Ok((out, bits)) if bits <= payload_bits => Some(out),
            _ => None,
        }
    }

    /// Streaming inflate. Appends `input` to the stream, decodes as much as
    /// possible and writes at most `output.len()` bytes.
    ///
    /// Returns `(ret, consumed, produced)` like a zlib `inflate()` call:
    /// `ret` is `Z_STREAM_END`, `Z_OK`, `Z_BUF_ERROR` or `Z_DATA_ERROR`,
    /// `consumed` is the number of input bytes taken (all of them: the port
    /// buffers), `produced` the number of output bytes written.
    pub fn inflate(&mut self, input: &[u8], output: &mut [u8], flush: i32) -> (i32, usize, usize) {
        if self.mode != ZMode::Inflate {
            return (Z_STREAM_ERROR, 0, 0);
        }
        let consumed = input.len();
        self.input.extend_from_slice(input);

        if self.decode_done {
            let n = self.drain(output);
            let ret = if self.emitted >= self.produced.len() {
                Z_STREAM_END
            } else {
                Z_OK
            };
            return (ret, consumed, n);
        }
        if output.is_empty() {
            return (Z_BUF_ERROR, consumed, 0);
        }

        // One bounded decode attempt: the cap is the caller's output space
        // plus what was already decoded. A stream that does not fit is
        // reported as Z_OK with no output; it never decodes unbounded (a
        // truncated stream would otherwise zero-fill forever).
        let cap = self.produced.len() + output.len();
        match self.try_decode(cap) {
            Some(out) => {
                self.produced = out;
                self.decode_done = true;
                let n = self.drain(output);
                let ret = if self.emitted >= self.produced.len() {
                    Z_STREAM_END
                } else {
                    Z_OK
                };
                (ret, consumed, n)
            }
            None => {
                if flush == Z_FINISH {
                    (Z_DATA_ERROR, consumed, 0)
                } else if input.is_empty() {
                    (Z_BUF_ERROR, consumed, 0)
                } else {
                    (Z_OK, consumed, 0)
                }
            }
        }
    }

    /// Streaming deflate. Buffers `input`; with `flush == Z_FINISH` the whole
    /// stream is compressed (stored blocks at level 0, fixed-Huffman
    /// otherwise) and copied out, `Z_STREAM_END` being returned once all of
    /// it has been written.
    pub fn deflate(&mut self, input: &[u8], output: &mut [u8], flush: i32) -> (i32, usize, usize) {
        if self.mode != ZMode::Deflate {
            return (Z_STREAM_ERROR, 0, 0);
        }
        let consumed = input.len();
        self.def_input.extend_from_slice(input);
        if flush == Z_FINISH && !self.def_finished {
            self.def_pending = if self.level == 0 {
                deflate_zlib_stored(&self.def_input)
            } else {
                deflate_zlib_fixed(&self.def_input)
            };
            self.def_finished = true;
        }
        let n = self.def_pending.len().min(output.len());
        output[..n].copy_from_slice(&self.def_pending[..n]);
        self.def_pending.drain(..n);
        if self.def_finished && self.def_pending.is_empty() {
            (Z_STREAM_END, consumed, n)
        } else {
            (Z_OK, consumed, n)
        }
    }
}
