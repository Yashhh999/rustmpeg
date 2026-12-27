//! Binary text demuxers — port of `libavformat/bintext.c` (FFmpeg release/9.1):
//! the `bin` (binary text), `xbin` (eXtended BINary text), `adf` (Artworx
//! Data Format) and `idf` (iCEDraw) demuxers.
//!
//! All four share [`BinDemuxState`] (`BinDemuxContext`) and the packet
//! reader: once the header is parsed, the whole remaining payload is emitted
//! as a single packet (`fsize > 0`); on non-seekable input the payload is
//! chunked by `chars_per_frame`, the `linespeed` option converted from bytes
//! per second to bytes per frame through the stream time base.
//!
//! # Traps carried over from C
//!
//! - `init_stream` only fills `codecpar->width/height` when the `video_size`
//!   option is unset; with the option set the dimensions live in the demuxer
//!   context (`bin->width`) and `calculate_height` is skipped entirely.
//! - `calculate_height` is `(fsize / ((width>>3)*2)) << 4` in `uint64_t`
//!   arithmetic, assigned back to `int` (truncation).
//! - `chars_per_frame` is `av_clip(av_q2d(time_base) * chars_per_frame, 1,
//!   INT_MAX)` — `av_q2d` is `num/den`, so a 30000/1001 framerate truncates
//!   200.2 to 200. The double→int conversion is UB in C when the product is
//!   out of `int` range; the port clips in `i64` first (the conventional
//!   codebase model), which agrees for every in-range value.
//! - the EFI2 trailer metadata reader reads the *full* field width but stores
//!   only `len` bytes (`buf[len] = 0`), and only when the first byte is
//!   non-zero.
//! - `avio_r8` returns **0** at EOF (C's `fill_buffer` error is ignored and
//!   the byte reads as zero), not `AVERROR_EOF`; `avio_rl16` therefore reads
//!   0/0 at EOF. A truncated XBIN header gets `fontheight = flags = 0` and
//!   still succeeds.
//! - `pb->seekable` gates the size-based header path; a successful seek to
//!   the current position stands in for the missing seekable flag.
//! - `av_get_packet` returns `AVERROR_EOF` when nothing could be read, and
//!   `read_packet` maps every failure to `AVERROR_INVALIDDATA`.
//! - `av_grow_packet` rejects a negative (or padding-overflowing) size with
//!   `AVERROR(ENOMEM)`, not `EINVAL`.
//! - `AVIOContext` buffering does not change the packet sizes here: `avio_read`
//!   fills the whole request before returning except at EOF.
//!
//! # Rust model
//!
//! * C's `AVFormatContext *s` is split into `ctx` (metadata and streams) and
//!   `io` (`s->pb`): the local [`AVFormatContext`] does not own an
//!   `AVIOContext`.
//! * `BinDemuxContext` is [`BinDemuxState`]; the AVOption table (`linespeed`,
//!   `video_size`, `framerate`) is modelled by public fields with the C
//!   defaults (6000, unset, 25/1). There is no option parser here.
//! * The `FFInputFormat` registration is the [`InputFormat`] trait; the
//!   filename-dependent part of `bin_probe` is exposed as
//!   [`bin_probe(data, filename)`] because the trait probe has no filename.
//! * `avpriv_set_pts_info` is [`set_pts_info`] (reduced time base + wrap
//!   bits, kept at the stream defaults when the reduction is invalid).
//! * `char` is signed on the oracle platform: XBIN `fontheight`/`flags` are
//!   read as `i8`/`u8` exactly where C relies on the sign.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap
)]

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_BINTEXT, AV_CODEC_ID_IDF, AV_CODEC_ID_XBIN};
use rustmpeg_codec_core::AVCodecParameters;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::aviobuf::{SEEK_CUR, SEEK_SET};
use rustmpeg_format_core::context::{AVFormatContext, AVStream, InputFormat};
use rustmpeg_format_core::format::{
    AVPROBE_SCORE_EXTENSION, AVPROBE_SCORE_MAX, av_match_ext, media_type,
};
use rustmpeg_format_core::sauce::ff_sauce_read;
use rustmpeg_util::opt::av_dict_set;
use rustmpeg_util::{
    av_clip64, av_reduce, pkt_flag, AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational,
};

/// `BINTEXT_PALETTE` (libavcodec/bintext.h): extradata carries a palette.
pub const BINTEXT_PALETTE: u8 = 0x1;
/// `BINTEXT_FONT` (libavcodec/bintext.h): extradata carries a font.
pub const BINTEXT_FONT: u8 = 0x2;

/// `AV_INPUT_BUFFER_PADDING_SIZE` bound used by `ff_alloc_extradata`.
const AV_INPUT_BUFFER_PADDING_SIZE: i32 = 64;

/// `AVERROR(EINVAL)`.
const AVERROR_EINVAL: i32 = -22;

/// `AVERROR(ENOMEM)`.
const AVERROR_ENOMEM: i32 = -12;

/// `next_magic` (bintext.c): EFI2 metadata trailer signature.
const NEXT_MAGIC: [u8; 16] = [
    0x1A, 0x1B, b'[', b'0', b';', b'3', b'0', b';', b'4', b'0', b'm', b'N', b'E', b'X', b'T', 0x00,
];

/// `idf_magic` (bintext.c).
const IDF_MAGIC: [u8; 12] = [
    0x04, 0x31, 0x2e, 0x34, 0x00, 0x00, 0x00, 0x00, 0x4f, 0x00, 0x15, 0x00,
];

/// Byte of a zero-padded C string (AVProbeData buffers have
/// `AVPROBE_PADDING_SIZE` zero bytes after `buf_size`).
fn at(data: &[u8], i: usize) -> u8 {
    data.get(i).copied().unwrap_or(0)
}

/// `memcmp(d + off, needle, len)` with the probe buffer's zero padding.
fn memcmp_padded(data: &[u8], off: usize, needle: &[u8]) -> bool {
    needle
        .iter()
        .enumerate()
        .all(|(i, &b)| at(data, off + i) == b)
}

/// View of a buffer as a C string: everything up to the first NUL byte.
fn c_str(data: &[u8]) -> &[u8] {
    match data.iter().position(|&b| b == 0) {
        Some(n) => &data[..n],
        None => data,
    }
}

/// `avio_read()` as the C callers see it: the byte count, or a negative
/// error code.
fn avio_read(io: &mut dyn AvioRead, buf: &mut [u8]) -> i32 {
    match io.avio_read(buf) {
        Ok(n) => n as i32,
        Err(e) => e,
    }
}

/// `avio_r8()` (aviobuf.c): one byte, **0** at EOF or on a read error (C
/// ignores the `fill_buffer()` error and reports a zero byte).
fn avio_r8(io: &mut dyn AvioRead) -> i32 {
    let mut b = [0u8; 1];
    match io.avio_read(&mut b) {
        Ok(1) => i32::from(b[0]),
        _ => 0,
    }
}

/// `avio_rl16()`: two little-endian bytes through [`avio_r8`].
fn avio_rl16(io: &mut dyn AvioRead) -> u32 {
    let mut val = avio_r8(io) as u32;
    val |= (avio_r8(io) as u32) << 8;
    val
}

/// `avio_skip()`: seek forward, or read and discard when the AVIO cannot
/// seek. Returns the new position (or an error code, like C).
fn avio_skip(io: &mut dyn AvioRead, offset: i64) -> i64 {
    if io.avio_seek(offset, SEEK_CUR).is_ok() {
        return io.avio_tell();
    }
    let mut left = offset;
    let mut buf = [0u8; 1024];
    while left > 0 {
        let n = (left as usize).min(buf.len());
        match io.avio_read(&mut buf[..n]) {
            Ok(0) => break,
            Ok(got) => left -= got as i64,
            Err(e) => return i64::from(e),
        }
    }
    if left > 0 {
        i64::from(AVERROR_EOF)
    } else {
        io.avio_tell()
    }
}

/// `ffio_read_size()`: fill the buffer completely or fail with
/// `AVERROR_INVALIDDATA`.
fn ffio_read_size(io: &mut dyn AvioRead, buf: &mut [u8]) -> Result<(), i32> {
    let mut filled = 0usize;
    while filled < buf.len() {
        match io.avio_read(&mut buf[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(e) if e != AVERROR_EOF => return Err(e),
            Err(_) => break,
        }
    }
    if filled == buf.len() {
        Ok(())
    } else {
        Err(AVERROR_INVALIDDATA)
    }
}

/// `ff_alloc_extradata()` (libavformat/utils.c): reset and size extradata.
fn ff_alloc_extradata(par: &mut AVCodecParameters, size: i32) -> Result<(), i32> {
    par.extradata.clear();
    if size < 0 || size >= i32::MAX - AV_INPUT_BUFFER_PADDING_SIZE {
        return Err(AVERROR_EINVAL);
    }
    par.extradata = vec![0u8; size as usize];
    Ok(())
}

/// `avpriv_set_pts_info(st, wrap, num, den)`: reduced time base and wrap
/// bits, kept at the stream defaults when the reduction is not a valid
/// rational (C returns early before assigning either field). An inexact
/// reduction is still assigned, exactly like C.
fn set_pts_info(st: &mut AVStream, wrap: i32, num: u32, den: u32) {
    let (n, d, _exact) = av_reduce(i64::from(num), i64::from(den), i64::from(i32::MAX));
    if n > 0 && d > 0 {
        st.time_base = AVRational::new(n, d);
        st.pts_wrap_bits = wrap;
    }
}

/// `pb->seekable & AVIO_SEEKABLE_NORMAL` for an AVIO that has no seekable
/// flag: a successful seek to the current position stands in.
fn is_seekable(io: &mut dyn AvioRead) -> bool {
    let pos = io.avio_tell();
    io.avio_seek(pos, SEEK_SET).is_ok()
}

/// `BinDemuxContext`: options and state shared by the four demuxers.
#[derive(Debug, Clone)]
pub struct BinDemuxState {
    /// `linespeed` AVOption: bytes per second, converted to bytes per frame
    /// by `init_stream`.
    pub chars_per_frame: i32,
    /// `video_size` AVOption width (0 = unset).
    pub width: i32,
    /// `video_size` AVOption height (0 = unset).
    pub height: i32,
    /// `framerate` AVOption (default 25/1).
    pub framerate: AVRational,
    /// File size less metadata, as `uint64_t`; `u64::MAX` means "done".
    pub fsize: u64,
}

impl Default for BinDemuxState {
    fn default() -> Self {
        Self {
            chars_per_frame: 6000,
            width: 0,
            height: 0,
            framerate: AVRational::new(25, 1),
            fsize: 0,
        }
    }
}

impl BinDemuxState {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

/// `init_stream()`: create the single video stream and convert the line
/// speed to a per-frame size. C returns NULL on allocation failure; the
/// Rust `Vec`-backed stream always succeeds.
fn init_stream(ctx: &mut AVFormatContext, bin: &mut BinDemuxState) {
    let width_opt = bin.width;
    let framerate = bin.framerate;
    let st = ctx.new_stream();
    st.codecpar.codec_tag = 0;
    st.codecpar.codec_type = media_type::VIDEO;
    if width_opt == 0 {
        st.codecpar.width = 80 << 3;
        st.codecpar.height = 25 << 4;
    }
    // avpriv_set_pts_info(st, 60, framerate.den, framerate.num)
    set_pts_info(st, 60, framerate.den as u32, framerate.num as u32);

    // simulate tty display speed
    let scaled = (st.time_base.q2d() * f64::from(bin.chars_per_frame)) as i64;
    bin.chars_per_frame = av_clip64(scaled, 1, i64::from(i32::MAX)) as i32;
}

/// `calculate_height()`: height in pixels for a payload of `fsize` bytes,
/// assuming 16-pixel-tall characters. The division is `uint64_t` in C; a
/// zero divisor is unreachable through the callers' `width < 8` checks, so
/// the port yields 0 instead of trapping.
fn calculate_height(par: &mut AVCodecParameters, fsize: u64) {
    let divisor = ((par.width >> 3) * 2) as u64;
    let height = fsize.checked_div(divisor).unwrap_or(0) << 4;
    par.height = height as i32;
}

/// `predict_width()`: guess the character columns from the payload size.
fn predict_width(par: &mut AVCodecParameters, fsize: u64, got_width: i32) {
    if got_width == 0 {
        par.width = if fsize > 4000 { 160 << 3 } else { 80 << 3 };
    }
}

/// `GET_EFI2_META` macro: returns -1 where the macro does `return -1`.
fn get_efi2_meta(
    ctx: &mut AVFormatContext,
    io: &mut dyn AvioRead,
    buf: &mut [u8; 36],
    name: &str,
    size: usize,
) -> i32 {
    let len = avio_r8(io);
    if len < 1 || len as i64 > size as i64 {
        return -1;
    }
    if avio_read(io, &mut buf[..size]) == size as i32 && buf[0] != 0 {
        buf[len as usize] = 0;
        let value = String::from_utf8_lossy(c_str(&buf[..])).into_owned();
        av_dict_set(&mut ctx.metadata, Some(name), Some(&value), 0);
    }
    0
}

/// `next_tag_read()`: parse the 256-byte EFI2 metadata trailer.
fn next_tag_read(ctx: &mut AVFormatContext, io: &mut dyn AvioRead, fsize: &mut u64) -> i32 {
    let start_pos = io.avio_size();

    if start_pos < 256 {
        return AVERROR_INVALIDDATA;
    }

    let _ = io.avio_seek(start_pos - 256, SEEK_SET);
    let mut buf = [0u8; 36];
    if let Err(e) = ffio_read_size(io, &mut buf[..NEXT_MAGIC.len()]) {
        return e;
    }
    if buf[..NEXT_MAGIC.len()] != NEXT_MAGIC {
        return -1;
    }
    if avio_r8(io) != 0x01 {
        return -1;
    }

    *fsize = fsize.wrapping_sub(256);

    let mut ret;
    for (name, size) in [
        ("filename", 12usize),
        ("author", 20),
        ("publisher", 20),
        ("title", 35),
    ] {
        ret = get_efi2_meta(ctx, io, &mut buf, name, size);
        if ret < 0 {
            return ret;
        }
    }
    0
}

/// `bin_probe()` including the filename check. The [`InputFormat`] probe
/// has no filename, so it calls this with `None`.
#[must_use]
pub fn bin_probe(data: &[u8], filename: Option<&str>) -> i32 {
    let buf_size = data.len();
    let mut magic = 0;
    let mut sauce = 0;

    if buf_size > 256 {
        magic = i32::from(memcmp_padded(data, buf_size - 256, &NEXT_MAGIC));
    }
    if buf_size > 128 {
        sauce = i32::from(memcmp_padded(data, buf_size - 128, b"SAUCE00"));
    }

    if magic != 0 {
        return AVPROBE_SCORE_EXTENSION + 1;
    }

    if av_match_ext(filename, "bin") != 0 {
        let mut par = AVCodecParameters {
            width: 0,
            height: 0,
            ..Default::default()
        };
        let got_width = 0;
        if sauce != 0 {
            return AVPROBE_SCORE_EXTENSION + 1;
        }

        predict_width(&mut par, buf_size as u64, got_width);
        if par.width < 8 {
            return 0;
        }
        calculate_height(&mut par, buf_size as u64);
        if par.height <= 0 {
            return 0;
        }

        if par.width.wrapping_mul(par.height).wrapping_mul(2) / (8 * 16) == buf_size as i32 {
            return AVPROBE_SCORE_MAX / 2;
        }
        return 0;
    }

    if sauce != 0 {
        return 1;
    }

    0
}

/// `xbin_probe()`.
#[must_use]
pub fn xbin_probe(data: &[u8]) -> i32 {
    let magic = u32::from_le_bytes([at(data, 0), at(data, 1), at(data, 2), at(data, 3)]);
    let width = u32::from(at(data, 5)) | (u32::from(at(data, 6)) << 8);
    if magic == u32::from_le_bytes(*b"XBIN")
        && at(data, 4) == 0x1A
        && width > 0
        && width <= 160
        && at(data, 9) > 0
        && at(data, 9) <= 32
    {
        return AVPROBE_SCORE_MAX;
    }
    0
}

/// `idf_probe()`.
#[must_use]
pub fn idf_probe(data: &[u8]) -> i32 {
    if data.len() < IDF_MAGIC.len() {
        return 0;
    }
    if data[..IDF_MAGIC.len()] == IDF_MAGIC {
        return AVPROBE_SCORE_MAX;
    }
    0
}

/// `read_packet()`: whole payload once, then per-frame chunks.
fn read_packet(bin: &mut BinDemuxState, io: &mut dyn AvioRead) -> Result<AVPacket, i32> {
    let mut pkt;
    if bin.fsize > 0 {
        pkt = av_get_packet(io, bin.fsize as i32).map_err(|_| AVERROR_INVALIDDATA)?;
        bin.fsize = u64::MAX; // done
    } else if bin.fsize == 0 {
        if io.avio_eof() {
            return Err(AVERROR_INVALIDDATA);
        }
        pkt = av_get_packet(io, bin.chars_per_frame).map_err(|_| AVERROR_INVALIDDATA)?;
    } else {
        return Err(AVERROR_INVALIDDATA);
    }

    pkt.flags |= pkt_flag::KEY;
    Ok(pkt)
}

/// `av_get_packet()` (libavformat/utils.c): `append_packet_chunked` for the
/// fully buffered AVIO implementations here. A single read of `size` bytes
/// is equivalent to the C chunk loop (SANE_CHUNK_SIZE): a short read keeps
/// the partial data and marks the packet `AV_PKT_FLAG_CORRUPT`, and a read
/// that returns nothing unrefs the packet and returns the error.
fn av_get_packet(io: &mut dyn AvioRead, size: i32) -> Result<AVPacket, i32> {
    // av_grow_packet: a negative request (or one that would overflow the
    // padding check) fails with ENOMEM before any read.
    if size < 0 || size > i32::MAX - AV_INPUT_BUFFER_PADDING_SIZE {
        return Err(AVERROR_ENOMEM);
    }
    let pos = io.avio_tell();
    let mut data = vec![0u8; size as usize];
    let mut filled = 0usize;
    let mut last_ret: i32 = 0;
    while filled < data.len() {
        match io.avio_read(&mut data[filled..]) {
            Ok(0) => {
                last_ret = AVERROR_EOF;
                break;
            }
            Ok(n) => {
                filled += n;
                last_ret = n as i32;
            }
            Err(e) => {
                last_ret = e;
                break;
            }
        }
    }
    let mut pkt = AVPacket::new(&data[..filled]);
    pkt.pos = pos;
    if filled < data.len() {
        // if (size > 0) pkt->flags |= AV_PKT_FLAG_CORRUPT;
        pkt.flags |= pkt_flag::CORRUPT;
        if filled == 0 {
            // if (!pkt->size) av_packet_unref(pkt); return ret;
            return Err(last_ret);
        }
    }
    Ok(pkt)
}

// ---------------------------------------------------------------------------
// bin
// ---------------------------------------------------------------------------

/// Binary text demuxer (`ff_bintext_demuxer`).
#[derive(Debug, Clone, Default)]
pub struct BintextDemuxer {
    pub bin: BinDemuxState,
}

impl BintextDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `bintext_read_header()`.
    pub fn read_header_impl(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<(), i32> {
        init_stream(ctx, &mut self.bin);
        ctx.streams[0].codecpar.codec_id = AV_CODEC_ID_BINTEXT;

        ff_alloc_extradata(&mut ctx.streams[0].codecpar, 2)?;
        ctx.streams[0].codecpar.extradata[0] = 16;
        ctx.streams[0].codecpar.extradata[1] = 0;

        if is_seekable(io) {
            let mut got_width = 0;
            self.bin.fsize = io.avio_size() as u64;
            if ff_sauce_read(ctx, io, &mut self.bin.fsize, Some(&mut got_width), false) < 0 {
                next_tag_read(ctx, io, &mut self.bin.fsize);
            }
            if self.bin.width == 0 {
                predict_width(&mut ctx.streams[0].codecpar, self.bin.fsize, got_width);
                if ctx.streams[0].codecpar.width < 8 {
                    return Err(AVERROR_INVALIDDATA);
                }
                calculate_height(&mut ctx.streams[0].codecpar, self.bin.fsize);
            }
            let _ = io.avio_seek(0, SEEK_SET);
        }
        Ok(())
    }
}

impl InputFormat for BintextDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        bin_probe(data, None)
    }

    fn name(&self) -> &'static str {
        "bin"
    }

    fn long_name(&self) -> &'static str {
        "Binary text"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        self.read_header_impl(ctx, io)?;
        ctx.format_name = "bin".to_string();
        ctx.format_long_name = "Binary text".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        read_packet(&mut self.bin, io)
    }
}

// ---------------------------------------------------------------------------
// xbin
// ---------------------------------------------------------------------------

/// eXtended BINary text demuxer (`ff_xbin_demuxer`).
#[derive(Debug, Clone, Default)]
pub struct XbinDemuxer {
    pub bin: BinDemuxState,
}

impl XbinDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `xbin_read_header()`.
    pub fn read_header_impl(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<(), i32> {
        init_stream(ctx, &mut self.bin);

        let _ = avio_skip(io, 5);
        let width = avio_rl16(io) << 3;
        let mut height = avio_rl16(io) as i32;
        let fontheight = avio_r8(io) as u8 as i8; // C `char` is signed here
        height = height.wrapping_mul(i32::from(fontheight));
        let flags = avio_r8(io) as u8;

        let par = &mut ctx.streams[0].codecpar;
        par.width = width as i32;
        par.height = height;
        let mut extradata_size: i32 = 2;
        if flags & BINTEXT_PALETTE != 0 {
            extradata_size += 48;
        }
        if flags & BINTEXT_FONT != 0 {
            let font_chars = if flags & 0x10 != 0 { 512 } else { 256 };
            extradata_size =
                extradata_size.wrapping_add(i32::from(fontheight).wrapping_mul(font_chars));
        }
        par.codec_id = if flags & 4 != 0 {
            AV_CODEC_ID_XBIN
        } else {
            AV_CODEC_ID_BINTEXT
        };

        ff_alloc_extradata(par, extradata_size)?;
        par.extradata[0] = fontheight as u8;
        par.extradata[1] = flags;
        ffio_read_size(io, &mut par.extradata[2..])?;

        if is_seekable(io) {
            let fsize = io.avio_size();
            if fsize < 9 + i64::from(extradata_size) {
                return Ok(());
            }
            self.bin.fsize = (fsize - 9 - i64::from(extradata_size)) as u64;
            ff_sauce_read(ctx, io, &mut self.bin.fsize, None, false);
            let _ = io.avio_seek(9 + i64::from(extradata_size), SEEK_SET);
        }
        Ok(())
    }
}

impl InputFormat for XbinDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        xbin_probe(data)
    }

    fn name(&self) -> &'static str {
        "xbin"
    }

    fn long_name(&self) -> &'static str {
        "eXtended BINary text (XBIN)"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        self.read_header_impl(ctx, io)?;
        ctx.format_name = "xbin".to_string();
        ctx.format_long_name = "eXtended BINary text (XBIN)".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        read_packet(&mut self.bin, io)
    }
}

// ---------------------------------------------------------------------------
// adf
// ---------------------------------------------------------------------------

/// Artworx Data Format demuxer (`ff_adf_demuxer`).
#[derive(Debug, Clone, Default)]
pub struct AdfDemuxer {
    pub bin: BinDemuxState,
}

impl AdfDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `adf_read_header()`.
    pub fn read_header_impl(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<(), i32> {
        if avio_r8(io) != 1 {
            return Err(AVERROR_INVALIDDATA);
        }

        init_stream(ctx, &mut self.bin);
        let par = &mut ctx.streams[0].codecpar;
        par.codec_id = AV_CODEC_ID_BINTEXT;

        ff_alloc_extradata(par, 2 + 48 + 4096)?;
        par.extradata[0] = 16;
        par.extradata[1] = BINTEXT_PALETTE | BINTEXT_FONT;

        ffio_read_size(io, &mut par.extradata[2..2 + 24])?;
        let _ = avio_skip(io, 144);
        ffio_read_size(io, &mut par.extradata[2 + 24..2 + 48])?;
        ffio_read_size(io, &mut par.extradata[2 + 48..2 + 48 + 4096])?;

        if is_seekable(io) {
            let mut got_width = 0;
            let fsize = io.avio_size();
            if fsize < 1 + 192 + 4096 {
                return Ok(());
            }
            self.bin.fsize = (fsize - 1 - 192 - 4096) as u64;
            ctx.streams[0].codecpar.width = 80 << 3;
            ff_sauce_read(ctx, io, &mut self.bin.fsize, Some(&mut got_width), false);
            if ctx.streams[0].codecpar.width < 8 {
                return Err(AVERROR_INVALIDDATA);
            }
            if self.bin.width == 0 {
                calculate_height(&mut ctx.streams[0].codecpar, self.bin.fsize);
            }
            let _ = io.avio_seek(1 + 192 + 4096, SEEK_SET);
        }
        Ok(())
    }
}

impl InputFormat for AdfDemuxer {
    fn probe(&self, _data: &[u8]) -> i32 {
        // No read_probe upstream; the extension "adf" selects the demuxer.
        0
    }

    fn name(&self) -> &'static str {
        "adf"
    }

    fn long_name(&self) -> &'static str {
        "Artworx Data Format"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        self.read_header_impl(ctx, io)?;
        ctx.format_name = "adf".to_string();
        ctx.format_long_name = "Artworx Data Format".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        read_packet(&mut self.bin, io)
    }
}

// ---------------------------------------------------------------------------
// idf
// ---------------------------------------------------------------------------

/// iCEDraw File demuxer (`ff_idf_demuxer`).
#[derive(Debug, Clone, Default)]
pub struct IdfDemuxer {
    pub bin: BinDemuxState,
}

impl IdfDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `idf_read_header()`.
    pub fn read_header_impl(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<(), i32> {
        if !is_seekable(io) {
            return Err(AVERROR_INVALIDDATA);
        }

        init_stream(ctx, &mut self.bin);
        let par = &mut ctx.streams[0].codecpar;
        par.codec_id = AV_CODEC_ID_IDF;

        ff_alloc_extradata(par, 2 + 48 + 4096)?;
        par.extradata[0] = 16;
        par.extradata[1] = BINTEXT_PALETTE | BINTEXT_FONT;

        let fsize = io.avio_size();
        if fsize < 12 + 4096 + 48 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.bin.fsize = (fsize - 12 - 4096 - 48) as u64;

        let _ = io.avio_seek((self.bin.fsize as i64).wrapping_add(12), SEEK_SET);

        ffio_read_size(io, &mut par.extradata[2 + 48..2 + 48 + 4096])?;
        ffio_read_size(io, &mut par.extradata[2..2 + 48])?;

        let mut got_width = 0;
        ff_sauce_read(ctx, io, &mut self.bin.fsize, Some(&mut got_width), false);
        if ctx.streams[0].codecpar.width < 8 {
            return Err(AVERROR_INVALIDDATA);
        }
        if self.bin.width == 0 {
            calculate_height(&mut ctx.streams[0].codecpar, self.bin.fsize);
        }
        let _ = io.avio_seek(12, SEEK_SET);
        Ok(())
    }
}

impl InputFormat for IdfDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        idf_probe(data)
    }

    fn name(&self) -> &'static str {
        "idf"
    }

    fn long_name(&self) -> &'static str {
        "iCE Draw File"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        self.read_header_impl(ctx, io)?;
        ctx.format_name = "idf".to_string();
        ctx.format_long_name = "iCE Draw File".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        read_packet(&mut self.bin, io)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_format_core::avio::MemoryIo;
    use rustmpeg_util::AV_NOPTS_VALUE;

    /// An AvioRead wrapper that cannot seek or report its size, like a pipe.
    struct PipeIo {
        data: Vec<u8>,
        pos: usize,
    }

    impl PipeIo {
        fn new(data: &[u8]) -> Self {
            Self {
                data: data.to_vec(),
                pos: 0,
            }
        }
    }

    impl AvioRead for PipeIo {
        fn avio_read(&mut self, buf: &mut [u8]) -> Result<usize, i32> {
            if self.pos >= self.data.len() {
                return Ok(0);
            }
            let n = buf.len().min(self.data.len() - self.pos);
            buf[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
            self.pos += n;
            Ok(n)
        }
        fn avio_read_line(&mut self, buf: &mut [u8]) -> Result<usize, i32> {
            let mut n = 0usize;
            while n < buf.len() && self.pos < self.data.len() {
                let b = self.data[self.pos];
                self.pos += 1;
                buf[n] = b;
                n += 1;
                if b == b'\n' {
                    break;
                }
            }
            Ok(n)
        }
        fn avio_seek(&mut self, _offset: i64, _whence: i32) -> Result<i64, i32> {
            Err(-38) // AVERROR(ENOSYS), like a pipe
        }
        fn avio_tell(&mut self) -> i64 {
            self.pos as i64
        }
        fn avio_size(&self) -> i64 {
            -38
        }
        fn avio_eof(&self) -> bool {
            self.pos >= self.data.len()
        }
    }

    #[test]
    fn bin_probe_scores() {
        // Magic trailer: extension-less probe is 51.
        let mut data = vec![0u8; 1000];
        data.extend_from_slice(&NEXT_MAGIC);
        data.resize(1256, 0);
        assert_eq!(bin_probe(&data, None), 51);
        // SAUCE trailer without .bin extension: score 1.
        let mut sauce = vec![0u8; 100];
        sauce.extend_from_slice(b"SAUCE00");
        sauce.resize(228, 0);
        assert_eq!(bin_probe(&sauce, None), 1);
        assert_eq!(bin_probe(&sauce, Some("a.bin")), 51);
        // 4000-byte payload, .bin name: exact 640x400 grid -> 50.
        let plain = vec![0u8; 4000];
        assert_eq!(bin_probe(&plain, Some("a.bin")), 50);
        assert_eq!(bin_probe(&plain, Some("a.BIN")), 50);
        assert_eq!(bin_probe(&plain, None), 0);
        // 8000 bytes predicts 1280 wide: 1280*400*2/128 = 8000 -> 50.
        let big = vec![0u8; 8000];
        assert_eq!(bin_probe(&big, Some("a.bin")), 50);
        // Not a multiple of the cell size.
        assert_eq!(bin_probe(&vec![0u8; 3333], Some("a.bin")), 0);
    }

    #[test]
    fn xbin_and_idf_probes() {
        let mut xbin = Vec::new();
        xbin.extend_from_slice(b"XBIN\x1a");
        xbin.extend_from_slice(&40u16.to_le_bytes());
        xbin.extend_from_slice(&25u16.to_le_bytes());
        xbin.extend_from_slice(&[16, 0x04]);
        assert_eq!(xbin_probe(&xbin), 100);
        // Width 0 / too wide / flags out of range.
        let mut bad = xbin.clone();
        bad[5] = 0;
        assert_eq!(xbin_probe(&bad), 0);
        let mut bad = xbin.clone();
        bad[5..7].copy_from_slice(&161u16.to_le_bytes());
        assert_eq!(xbin_probe(&bad), 0);
        let mut bad = xbin.clone();
        bad[9] = 33;
        assert_eq!(xbin_probe(&bad), 0);
        assert_eq!(xbin_probe(b"XBIN"), 0);

        let mut idf = IDF_MAGIC.to_vec();
        idf.push(0);
        assert_eq!(idf_probe(&idf), 100);
        assert_eq!(idf_probe(&IDF_MAGIC[..5]), 0);
        let mut bad = IDF_MAGIC.to_vec();
        bad[0] = 5;
        assert_eq!(idf_probe(&bad), 0);
    }

    #[test]
    fn bin_demuxer_seekable() {
        let data = vec![7u8; 4000];
        let mut d = BintextDemuxer::new();
        let mut ctx = AVFormatContext::new("a.bin");
        let mut io = MemoryIo::from_slice(&data);
        d.read_header(&mut ctx, &mut io).unwrap();
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_BINTEXT);
        assert_eq!(st.codecpar.codec_type, media_type::VIDEO);
        assert_eq!((st.codecpar.width, st.codecpar.height), (640, 400));
        assert_eq!(st.codecpar.extradata, [16, 0]);
        assert_eq!(st.time_base, AVRational::new(1, 25));
        assert_eq!(st.pts_wrap_bits, 60);
        assert_eq!(d.bin.chars_per_frame, 240);

        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.data(), &data[..]);
        assert_eq!(p.pos, 0);
        assert_eq!(p.flags, pkt_flag::KEY);
        assert_eq!(p.pts, AV_NOPTS_VALUE);
        assert_eq!(p.duration, 0);
        // fsize is -1 now: every further read is invalid data.
        assert_eq!(
            d.read_packet(&mut ctx, &mut io).unwrap_err(),
            AVERROR_INVALIDDATA
        );
    }

    #[test]
    fn bin_demuxer_pipe_chunks_by_linespeed() {
        let data: Vec<u8> = (0..1000u32).map(|i| (i % 251) as u8).collect();
        let mut d = BintextDemuxer::new();
        let mut ctx = AVFormatContext::new("a.bin");
        let mut io = PipeIo::new(&data);
        d.read_header(&mut ctx, &mut io).unwrap();
        // Non-seekable: the stream keeps init_stream's defaults.
        assert_eq!(
            (
                ctx.streams[0].codecpar.width,
                ctx.streams[0].codecpar.height
            ),
            (640, 400)
        );
        assert_eq!(ctx.streams[0].codecpar.extradata, [16, 0]);
        assert_eq!(d.bin.fsize, 0);
        assert_eq!(d.bin.chars_per_frame, 240);

        let p1 = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p1.data(), &data[..240]);
        assert_eq!(p1.pos, 0);
        let p2 = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p2.data(), &data[240..480]);
        assert_eq!(p2.pos, 240);
        // Drain the rest, then invalid data at EOF.
        for _ in 0..2 {
            assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap().size(), 240);
        }
        assert_eq!(
            d.read_packet(&mut ctx, &mut io).unwrap().size(),
            1000 - 4 * 240
        );
        assert_eq!(
            d.read_packet(&mut ctx, &mut io).unwrap_err(),
            AVERROR_INVALIDDATA
        );
    }

    #[test]
    fn bin_demuxer_efi2_metadata() {
        let mut data = vec![1u8; 4000];
        let mut trailer = NEXT_MAGIC.to_vec();
        trailer.push(0x01);
        for (value, size) in [
            (b"THEFILE".as_slice(), 12usize),
            (b"An Author".as_slice(), 20),
            (b"Pub".as_slice(), 20),
            (b"A Title".as_slice(), 35),
        ] {
            trailer.push(value.len() as u8);
            trailer.extend_from_slice(value);
            trailer.resize(trailer.len() + size - value.len(), 0);
        }
        trailer.resize(256, 0);
        data.extend_from_slice(&trailer);

        let mut d = BintextDemuxer::new();
        let mut ctx = AVFormatContext::new("a.bin");
        let mut io = MemoryIo::from_slice(&data);
        d.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(d.bin.fsize, 4000);
        assert_eq!(
            (
                ctx.streams[0].codecpar.width,
                ctx.streams[0].codecpar.height
            ),
            (640, 400)
        );
        let md = ctx.metadata.as_ref().unwrap();
        let get = |key: &str| {
            md.get(key, None, 0)
                .map(|e| e.value.as_deref().unwrap_or("").to_string())
        };
        assert_eq!(get("filename").as_deref(), Some("THEFILE"));
        assert_eq!(get("author").as_deref(), Some("An Author"));
        assert_eq!(get("publisher").as_deref(), Some("Pub"));
        assert_eq!(get("title").as_deref(), Some("A Title"));
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.size(), 4000);
    }

    #[test]
    fn bin_demuxer_sauce_width() {
        let mut data = vec![0u8; 4000];
        let mut sauce = [0u8; 128];
        sauce[..7].copy_from_slice(b"SAUCE00");
        sauce[94] = 1; // data type
        sauce[95] = 2; // file type
        sauce[96..98].copy_from_slice(&100u16.to_le_bytes()); // t1 -> 800
        sauce[98..100].copy_from_slice(&30u16.to_le_bytes()); // t2
        data.extend_from_slice(&sauce);

        let mut d = BintextDemuxer::new();
        let mut ctx = AVFormatContext::new("a.bin");
        let mut io = MemoryIo::from_slice(&data);
        d.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(d.bin.fsize, 4000);
        assert_eq!(ctx.streams[0].codecpar.width, 800);
        // get_height is false in ff_sauce_read; calculate_height fills it.
        assert_eq!(ctx.streams[0].codecpar.height, 320);
    }

    #[test]
    fn bin_demuxer_framerate_linespeed_truncation() {
        // av_q2d(1001/30000) * 6000 = 200.2 -> 200 (C truncation toward zero).
        let mut d = BintextDemuxer::new();
        d.bin.framerate = AVRational::new(30000, 1001);
        let mut ctx = AVFormatContext::new("a.bin");
        let mut io = MemoryIo::from_slice(&[0u8; 4000]);
        d.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(ctx.streams[0].time_base, AVRational::new(1001, 30000));
        assert_eq!(d.bin.chars_per_frame, 200);
    }

    #[test]
    fn xbin_demuxer_headers() {
        let payload = vec![9u8; 300];
        let mut file = Vec::new();
        file.extend_from_slice(b"XBIN\x1a");
        file.extend_from_slice(&40u16.to_le_bytes());
        file.extend_from_slice(&25u16.to_le_bytes());
        file.extend_from_slice(&[16, 0x13]);
        file.extend_from_slice(&[1u8; 48]); // palette
        file.extend_from_slice(&[2u8; 8192]); // font (16 * 512)
        file.extend_from_slice(&payload);

        let mut d = XbinDemuxer::new();
        let mut ctx = AVFormatContext::new("a.xbin");
        let mut io = MemoryIo::from_slice(&file);
        d.read_header(&mut ctx, &mut io).unwrap();
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_BINTEXT, "flags & 4 clear");
        assert_eq!((st.codecpar.width, st.codecpar.height), (320, 400));
        assert_eq!(st.codecpar.extradata.len(), 2 + 48 + 8192);
        assert_eq!(st.codecpar.extradata[0], 16);
        assert_eq!(st.codecpar.extradata[1], 0x13);
        assert_eq!(st.codecpar.extradata[2], 1);
        assert_eq!(st.codecpar.extradata[2 + 48], 2);

        assert_eq!(d.bin.fsize, payload.len() as u64);
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.data(), &payload[..]);
        assert_eq!(p.pos, (9 + 2 + 48 + 8192) as i64);
    }

    #[test]
    fn xbin_truncated_header_eof_bytes_are_zero() {
        // "XBIN\x1a" + width + height, then EOF: C's avio_r8 returns 0 at
        // EOF, so fontheight = flags = 0, extradata_size = 2 and the header
        // succeeds with height 0. (A port that returned AVERROR_EOF from
        // avio_r8 would instead compute a negative fontheight and fail.)
        let mut file = Vec::new();
        file.extend_from_slice(b"XBIN\x1a");
        file.extend_from_slice(&40u16.to_le_bytes());
        file.extend_from_slice(&25u16.to_le_bytes());

        let mut d = XbinDemuxer::new();
        let mut ctx = AVFormatContext::new("a.xbin");
        let mut io = MemoryIo::from_slice(&file);
        d.read_header(&mut ctx, &mut io).unwrap();
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_BINTEXT);
        assert_eq!((st.codecpar.width, st.codecpar.height), (320, 0));
        assert_eq!(st.codecpar.extradata, [0, 0]);
        // fsize was never set (early return): the payload read is EOF.
        assert_eq!(
            d.read_packet(&mut ctx, &mut io).unwrap_err(),
            AVERROR_INVALIDDATA
        );
    }

    #[test]
    fn avio_r8_eof_is_zero() {
        let mut io = MemoryIo::from_slice(&[0xAB]);
        assert_eq!(avio_r8(&mut io), 0xAB);
        assert_eq!(avio_r8(&mut io), 0);
        assert_eq!(avio_rl16(&mut io), 0);
    }

    #[test]
    fn adf_demuxer_header() {
        let payload = vec![3u8; 500];
        let mut file = vec![1u8];
        file.extend_from_slice(&[0xAAu8; 24]);
        file.extend_from_slice(&[0u8; 144]);
        file.extend_from_slice(&[0xBBu8; 24]);
        file.extend_from_slice(&[0xCCu8; 4096]);
        file.extend_from_slice(&payload);

        let mut d = AdfDemuxer::new();
        let mut ctx = AVFormatContext::new("a.adf");
        let mut io = MemoryIo::from_slice(&file);
        d.read_header(&mut ctx, &mut io).unwrap();
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_BINTEXT);
        assert_eq!((st.codecpar.width, st.codecpar.height), (640, 48));
        assert_eq!(st.codecpar.extradata.len(), 2 + 48 + 4096);
        assert_eq!(st.codecpar.extradata[0], 16);
        assert_eq!(st.codecpar.extradata[1], 3);
        assert_eq!(st.codecpar.extradata[2], 0xAA);
        assert_eq!(st.codecpar.extradata[2 + 24], 0xBB);
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.data(), &payload[..]);
        assert_eq!(p.pos, (1 + 192 + 4096) as i64);

        // Wrong first byte.
        let mut d = AdfDemuxer::new();
        let mut io = MemoryIo::from_slice(&[2u8; 10]);
        assert_eq!(
            d.read_header(&mut ctx, &mut io).unwrap_err(),
            AVERROR_INVALIDDATA
        );
    }

    #[test]
    fn idf_demuxer_header() {
        let payload = vec![5u8; 700];
        // Real layout: magic, payload, then the font and palette at the end.
        let mut file = IDF_MAGIC.to_vec();
        file.extend_from_slice(&payload);
        file.extend_from_slice(&[0x11u8; 4096]);
        file.extend_from_slice(&[0x22u8; 48]);

        let mut d = IdfDemuxer::new();
        let mut ctx = AVFormatContext::new("a.idf");
        let mut io = MemoryIo::from_slice(&file);
        d.read_header(&mut ctx, &mut io).unwrap();
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_IDF);
        assert_eq!((st.codecpar.width, st.codecpar.height), (640, 64));
        assert_eq!(st.codecpar.extradata.len(), 2 + 48 + 4096);
        assert_eq!(st.codecpar.extradata[2], 0x22);
        assert_eq!(st.codecpar.extradata[2 + 48], 0x11);
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.data(), &payload[..]);
        assert_eq!(p.pos, 12);

        // Short file: invalid data.
        let mut d = IdfDemuxer::new();
        let mut io = MemoryIo::from_slice(&IDF_MAGIC);
        assert_eq!(
            d.read_header(&mut ctx, &mut io).unwrap_err(),
            AVERROR_INVALIDDATA
        );
    }
}
