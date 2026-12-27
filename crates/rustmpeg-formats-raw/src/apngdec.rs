//! APNG demuxer — literal port of `libavformat/apngdec.c`
//! (`ff_apng_demuxer`, FFmpeg release/9.1).
//!
//! The demuxer splits an APNG file into one packet per frame: each packet
//! holds the frame's `fcTL` chunk plus the following `IDAT`/`fdAT` (and any
//! intermediate) chunks verbatim. Everything before the first `fcTL`
//! (`IHDR`, `acTL`, ancillary chunks) is collected into
//! `codecpar.extradata`.
//!
//! # C source map
//!
//! | C | Rust |
//! |---|------|
//! | `apng_probe` | [`probe_bytes`] |
//! | `append_extradata` | [`append_extradata`] |
//! | `apng_read_header` | [`ApngDemuxer::read_header`] |
//! | `check_chunk_sequence` | [`ApngDemuxer::check_chunk_sequence`] |
//! | `check_fdat_chunk` | [`ApngDemuxer::check_fdat_chunk`] |
//! | `decode_fctl_chunk` | [`ApngDemuxer::decode_fctl_chunk`] |
//! | `apng_read_packet` | [`ApngDemuxer::read_packet`] |
//! | `APNGDemuxContext` | [`ApngDemuxer`] |
//!
//! # AVIO model
//!
//! * `avio_feof` is C's sticky `eof_reached` flag, modelled by the shared
//!   [`EofTracked`] wrapper (the flag lives in [`ApngDemuxer::eof`] across
//!   calls, like the `AVIOContext` field). The local `MemoryIo::avio_eof`
//!   is positional and would report EOF one read early at an exact end of
//!   file; `EofTracked` only sets the flag when a read actually returns
//!   fewer bytes than requested. C's `avio_feof` clear-and-refill retry is
//!   not reproduced (a file can never produce more data after EOF).
//! * `ffio_ensure_seekback` is a no-op for the seekable local IO; only the
//!   `INT_MAX - IO_BUFFER_SIZE` overflow check is reproduced.
//! * `avio_skip`/`avio_seek` past EOF: the local seekable IO moves the
//!   cursor freely; C's short forward skip stops at EOF with
//!   `AVERROR_EOF`. The only unchecked skips (`crc` skip, unknown-chunk
//!   skip) are observably identical because the demuxer errors out or
//!   re-reads zeros at EOF either way.
//!
//! # Harness limits
//!
//! * `AVFMT_GENERIC_INDEX` (generic index seek) has no representation in
//!   the local `InputFormat` trait; `read_seek` is not implemented.
//! * `AVFormatContext.io_repositioned` is a demuxer-local flag
//!   ([`ApngDemuxer::set_io_repositioned`]); the generic seek framework
//!   that sets it upstream is not modelled.
//! * `av_log`/`avpriv_request_sample` are log-only; the port skips them
//!   (the exact strings are kept in comments).
//! * `av_realloc`/`av_mallocz` failures are unreachable with `Vec`; the
//!   zero-fill of freshly allocated extradata bytes matches C's
//!   `av_mallocz` for the header buffer and documents the one difference
//!   for [`append_extradata`] (C leaves the tail uninitialized until
//!   `ffio_read_size` fills it).
//! * `pkt->time_base` is set to the stream time base (local harness
//!   convention; upstream leaves it 0/1 for the demuxer output).
//! * `pkt->stream_index` is 0 (upstream never sets it; the framework
//!   default is 0).
//! * The shared `pcm::av_append_packet` returns `Ok(0)` for a negative
//!   size where C's `append_packet_chunked` (a do-while) runs one
//!   iteration and fails in `av_grow_packet` with `AVERROR(EINVAL)`. The
//!   only reachable negative size here is `len + 12` overflowing `int`
//!   for a non-first chunk with `len >= 0x7ffffff4`; the C error is
//!   reproduced explicitly before the call.
//! * `default_fps >= 65536` truncates `delay_den` to 0; C would then
//!   divide by zero inside `av_rescale_rnd`, while the local
//!   `av_rescale_rnd_raw` returns `i64::MIN` (truncated to
//!   `pkt_duration == 0`).
//! * **Oracle discrepancy (looping):** the release/9.1 source stops after
//!   `num_play` plays when `ignore_loop == 0`
//!   (`ignore_loop || (num_play >= 1 && cur_loop == num_play)`). The Gyan
//!   9.1 full build available on PATH instead loops forever for any
//!   `num_play` when `ignore_loop == 0` (verified with ffprobe/ffmpeg
//!   `-ignore_loop 0`, even for `num_play == 1`). The port follows the C
//!   source; looping is therefore tested against the Rust state machine
//!   only, never against the live binary.

// Literal C port: the integer conversions below are deliberate C
// conversion semantics (wrapping/truncating), not accidents.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap
)]

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_APNG, AVMEDIA_TYPE_VIDEO};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::avformat::avpriv_set_pts_info;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{
    averror, mktag, AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, AV_NOPTS_VALUE,
    AVRational, AVPacket, av_rescale_q, pkt_flag,
};

use crate::avio_ext::{EofTracked, avio_r8, avio_rb16, avio_rb32, avio_rl32, avio_skip};
use crate::pcm::av_append_packet;

/// `DEFAULT_APNG_FPS` (apngdec.c).
const DEFAULT_APNG_FPS: i32 = 15;

/// `PNGSIG` (libavcodec/png.h).
const PNGSIG: u64 = 0x8950_4e47_0d0a_1a0a;

/// `APNG_FCTL_CHUNK_SIZE` (libavcodec/apng.h): payload bytes only,
/// without length/fourcc/CRC.
const APNG_FCTL_CHUNK_SIZE: u32 = 26;

/// `APNG_DISPOSE_OP_NONE` (libavcodec/apng.h).
#[allow(dead_code)] // completes the apng.h enum
const APNG_DISPOSE_OP_NONE: u8 = 0;
/// `APNG_DISPOSE_OP_BACKGROUND`.
const APNG_DISPOSE_OP_BACKGROUND: u8 = 1;
/// `APNG_DISPOSE_OP_PREVIOUS`.
const APNG_DISPOSE_OP_PREVIOUS: u8 = 2;

/// `APNG_BLEND_OP_SOURCE` (libavcodec/apng.h).
const APNG_BLEND_OP_SOURCE: u8 = 0;
/// `APNG_BLEND_OP_OVER`.
#[allow(dead_code)] // completes the apng.h enum
const APNG_BLEND_OP_OVER: u8 = 1;

/// `AVPROBE_SCORE_MAX` (avformat.h).
const AVPROBE_SCORE_MAX: i32 = 100;

/// `AV_INPUT_BUFFER_PADDING_SIZE` (libavcodec/defs.h).
const AV_INPUT_BUFFER_PADDING_SIZE: i32 = 64;

/// `IO_BUFFER_SIZE` (libavformat/aviobuf.c).
const IO_BUFFER_SIZE: i64 = 32768;

/// `AVERROR(EINVAL)`.
const AVERROR_EINVAL: i32 = averror(22);

/// `MKTAG('I','H','D','R')` as read by `avio_rl32`.
const TAG_IHDR: u32 = mktag(b'I', b'H', b'D', b'R') as u32;
/// `MKTAG('a','c','T','L')`.
const TAG_ACTL: u32 = mktag(b'a', b'c', b'T', b'L') as u32;
/// `MKTAG('f','c','T','L')`.
const TAG_FCTL: u32 = mktag(b'f', b'c', b'T', b'L') as u32;
/// `MKTAG('f','d','A','T')`.
const TAG_FDAT: u32 = mktag(b'f', b'd', b'A', b'T') as u32;
/// `MKTAG('I','D','A','T')`.
const TAG_IDAT: u32 = mktag(b'I', b'D', b'A', b'T') as u32;
/// `MKTAG('I','E','N','D')`.
const TAG_IEND: u32 = mktag(b'I', b'E', b'N', b'D') as u32;

/// `avio_rb64` (libavformat/aviobuf.c `AVIO_READER`): zero at EOF/error.
fn avio_rb64(io: &mut dyn AvioRead) -> u64 {
    let hi = avio_rb32(io);
    let lo = avio_rb32(io);
    (u64::from(hi) << 32) | u64::from(lo)
}

/// `ffio_read_size` (libavformat/aviobuf.c) with C's internal `avio_read`
/// retry semantics:
///
/// ```text
/// int ffio_read_size(AVIOContext *s, unsigned char *buf, int size) {
///     int ret = avio_read(s, buf, size);
///     if (ret == size) return ret;
///     if (ret < 0 && ret != AVERROR_EOF) return ret;
///     return AVERROR_INVALIDDATA;
/// }
/// ```
///
/// C's `avio_read` loops until the buffer is full, EOF or error, and
/// returns the positive byte count when anything was read (a trailing
/// error is swallowed). The local `AvioRead::avio_read` is a single read,
/// so the loop below reproduces the C behaviour: a short read maps to
/// `AVERROR_INVALIDDATA`, a leading error propagates (except
/// `AVERROR_EOF`, which maps to `AVERROR_INVALIDDATA`).
fn ffio_read_size(io: &mut dyn AvioRead, buf: &mut [u8]) -> Result<(), i32> {
    let mut filled = 0usize;
    let mut err: Option<i32> = None;
    while filled < buf.len() {
        match io.avio_read(&mut buf[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(e) => {
                err = Some(e);
                break;
            }
        }
    }
    if filled == buf.len() {
        return Ok(());
    }
    if filled > 0 {
        // ret != size && ret >= 0 -> AVERROR_INVALIDDATA
        return Err(AVERROR_INVALIDDATA);
    }
    match err {
        Some(AVERROR_EOF) | None => Err(AVERROR_INVALIDDATA), // EOF
        Some(e) => Err(e),
    }
}

/// `ffio_ensure_seekback` (libavformat/aviobuf.c). The local AVIO is
/// always seekable, so the buffer-growth path is a no-op; only the
/// `INT_MAX - IO_BUFFER_SIZE` overflow check is reproduced.
fn ffio_ensure_seekback(_io: &mut dyn AvioRead, buf_size: i64) -> i32 {
    if buf_size > i64::from(i32::MAX) - IO_BUFFER_SIZE {
        return AVERROR_EINVAL;
    }
    0
}

/// `append_extradata` (apngdec.c): append `len` bytes read from `io` to
/// `par.extradata`; returns the previous extradata size (the offset of the
/// appended chunk).
///
/// C updates `extradata_size` before the read, so a failed
/// `ffio_read_size` leaves the grown (partially filled) buffer in place;
/// the local `Vec` reproduces that by resizing first. The 64-byte
/// `AV_INPUT_BUFFER_PADDING_SIZE` zero tail is not stored (crate
/// convention); C's `av_realloc` leaves the new data bytes uninitialized
/// until the read fills them, Rust zero-fills.
fn append_extradata(
    par: &mut AVCodecParameters,
    io: &mut dyn AvioRead,
    len: i32,
) -> Result<i32, i32> {
    let previous_size = par.extradata.len() as i32;
    if len > i32::MAX - AV_INPUT_BUFFER_PADDING_SIZE - previous_size {
        return Err(AVERROR_INVALIDDATA);
    }
    let new_size = previous_size + len;
    par.extradata.resize(new_size as usize, 0);
    ffio_read_size(io, &mut par.extradata[previous_size as usize..])?;
    Ok(previous_size)
}

/// `av_image_check_size(w, h, 0, NULL)` = `av_image_check_size2(w, h,
/// INT64_MAX, AV_PIX_FMT_NONE, 0, NULL)` (libavutil/imgutils.c).
///
/// With `AV_PIX_FMT_NONE`, `av_image_get_linesize` fails, so
/// `stride = 8*w + 128*8`. Returns 0 or `AVERROR(EINVAL)`.
#[must_use]
fn av_image_check_size(w: u32, h: u32) -> i32 {
    let mut stride: i64 = 8 * i64::from(w);
    stride += 128 * 8;
    // C: `stride*(h + 128ULL)` is a uint64_t multiplication.
    let prod = (stride as u64).wrapping_mul(u64::from(h) + 128);
    if w == 0
        || h == 0
        || w > i32::MAX as u32
        || h > i32::MAX as u32
        || stride >= i64::from(i32::MAX)
        || prod >= i32::MAX as u64
    {
        // av_log(&imgutils, AV_LOG_ERROR, "Picture size %ux%u is invalid\n", w, h);
        return AVERROR_EINVAL;
    }
    0
}

/// `GetByteContext` (libavcodec/bytestream.h) over a byte slice: reads past
/// the end clamp the cursor to the end and return 0.
struct GetByteContext<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> GetByteContext<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    /// `bytestream2_get_bytes_left`: `buffer_end - buffer` as `int`.
    fn bytes_left(&self) -> i32 {
        (self.buf.len() - self.pos) as i32
    }

    /// `bytestream2_get_be64`.
    fn get_be64(&mut self) -> u64 {
        if self.buf.len() - self.pos < 8 {
            self.pos = self.buf.len();
            return 0;
        }
        let b = &self.buf[self.pos..self.pos + 8];
        self.pos += 8;
        let mut v = 0u64;
        for &x in b {
            v = (v << 8) | u64::from(x);
        }
        v
    }

    /// `bytestream2_get_be32`.
    fn get_be32(&mut self) -> u32 {
        if self.buf.len() - self.pos < 4 {
            self.pos = self.buf.len();
            return 0;
        }
        let b = &self.buf[self.pos..self.pos + 4];
        self.pos += 4;
        (u32::from(b[0]) << 24)
            | (u32::from(b[1]) << 16)
            | (u32::from(b[2]) << 8)
            | u32::from(b[3])
    }

    /// `bytestream2_get_le32`.
    fn get_le32(&mut self) -> u32 {
        if self.buf.len() - self.pos < 4 {
            self.pos = self.buf.len();
            return 0;
        }
        let b = &self.buf[self.pos..self.pos + 4];
        self.pos += 4;
        u32::from(b[0])
            | (u32::from(b[1]) << 8)
            | (u32::from(b[2]) << 16)
            | (u32::from(b[3]) << 24)
    }

    /// `bytestream2_skip`: advance at most to the end.
    fn skip(&mut self, size: u32) {
        let left = (self.buf.len() - self.pos) as u32;
        self.pos += left.min(size) as usize;
    }
}

/// `apng_probe`.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let mut gb = GetByteContext::new(data);
    let mut state: i32 = 0;

    if gb.get_be64() != PNGSIG {
        return 0;
    }

    loop {
        let len = gb.get_be32();
        if len > 0x7fff_ffff {
            return 0;
        }

        let tag = gb.get_le32();
        // we don't check IDAT size, as this is the last tag we check,
        // and it may be larger than the probe buffer
        if tag != TAG_IDAT && len.wrapping_add(4) > gb.bytes_left() as u32 {
            return 0;
        }

        match tag {
            TAG_IHDR => {
                if len != 13 {
                    return 0;
                }
                if av_image_check_size(gb.get_be32(), gb.get_be32()) != 0 {
                    return 0;
                }
                gb.skip(9);
                state += 1;
            }
            TAG_ACTL => {
                if state != 1 || len != 8 || gb.get_be32() == 0 {
                    // 0 is not a valid value for number of frames
                    return 0;
                }
                gb.skip(8);
                state += 1;
            }
            TAG_IDAT => {
                if state != 2 {
                    return 0;
                }
                return AVPROBE_SCORE_MAX;
            }
            _ => {
                // skip other tags
                gb.skip(len.wrapping_add(4));
            }
        }
    }
}

/// `APNGDemuxContext` (apngdec.c).
#[derive(Debug)]
#[allow(clippy::struct_excessive_bools)] // C int flags
pub struct ApngDemuxer {
    /// `max_fps` option: maximum framerate (0 is no limit).
    pub max_fps: i32,
    /// `default_fps` option: default framerate (0 is as fast as possible).
    pub default_fps: i32,
    /// `ignore_loop` option (`AV_OPT_TYPE_BOOL`, default 1).
    pub ignore_loop: bool,

    pkt_duration: i32,
    is_key_frame: bool,
    /// `expected_seq`: fcTL and fdAT share a single sequence number space.
    expected_seq: u32,
    num_frames: u32,
    num_play: u32,
    cur_loop: u32,
    /// `AVIOContext.eof_reached` (sticky until a successful seek).
    eof: bool,
    /// `AVFormatContext.io_repositioned` (local stand-in; set by the
    /// caller after a seek, cleared by the next sequence check).
    io_repositioned: bool,
}

impl Default for ApngDemuxer {
    fn default() -> Self {
        // av_mallocz priv_data + AVOption defaults (ignore_loop=1,
        // max_fps=0, default_fps=DEFAULT_APNG_FPS).
        Self {
            max_fps: 0,
            default_fps: DEFAULT_APNG_FPS,
            ignore_loop: true,
            pkt_duration: 0,
            is_key_frame: false,
            expected_seq: 0,
            num_frames: 0,
            num_play: 0,
            cur_loop: 0,
            eof: false,
            io_repositioned: false,
        }
    }
}

impl ApngDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `AVFormatContext.io_repositioned` accessor (local stand-in).
    #[must_use]
    pub fn io_repositioned(&self) -> bool {
        self.io_repositioned
    }

    /// `num_frames` (acTL) accessor.
    #[must_use]
    pub fn num_frames(&self) -> u32 {
        self.num_frames
    }

    /// `num_play` (acTL) accessor.
    #[must_use]
    pub fn num_play(&self) -> u32 {
        self.num_play
    }

    /// `cur_loop` accessor.
    #[must_use]
    pub fn cur_loop(&self) -> u32 {
        self.cur_loop
    }

    /// `expected_seq` accessor (fcTL/fdAT sequence number check state).
    #[must_use]
    pub fn expected_seq(&self) -> u32 {
        self.expected_seq
    }

    /// Mark the IO as repositioned (our analogue of setting
    /// `AVFormatContext.io_repositioned = 1` after seeking the IO behind
    /// the next packet). The next `check_chunk_sequence` resynchronizes
    /// `expected_seq` and clears the flag.
    pub fn set_io_repositioned(&mut self, io_repositioned: bool) {
        self.io_repositioned = io_repositioned;
    }

    /// `check_chunk_sequence` (apngdec.c).
    #[allow(unused_variables)] // `name` is only used by the skipped av_log
    fn check_chunk_sequence(&mut self, name: &str, sequence_number: u32) {
        // A seek can resume at any frame, so resynchronize before checking.
        if self.io_repositioned {
            self.expected_seq = sequence_number;
            self.io_repositioned = false;
        }

        if sequence_number != self.expected_seq {
            // av_log(s, AV_LOG_WARNING, "Invalid %s sequence number
            // %"PRIu32", expected %"PRIu32"\n", name, sequence_number,
            // ctx->expected_seq);
        }

        self.expected_seq = sequence_number.wrapping_add(1);
    }

    /// `check_fdat_chunk` (apngdec.c): the fdAT sequence number is the
    /// first field of the chunk, which the caller has just appended at the
    /// end of the packet.
    fn check_fdat_chunk(&mut self, pkt: &AVPacket, len: u32) {
        let d = pkt.data();
        // Invariant (both call sites): the fdAT chunk of `len + 12` bytes
        // was just appended, so `d.len() >= len + 12` and `len >= 4`.
        let off = d.len() - len as usize - 4;
        let sequence_number =
            u32::from_be_bytes([d[off], d[off + 1], d[off + 2], d[off + 3]]);
        self.check_chunk_sequence("fdAT", sequence_number);
    }

    /// `decode_fctl_chunk` (apngdec.c).
    fn decode_fctl_chunk(
        &mut self,
        ctx: &AVFormatContext,
        pb: &mut EofTracked<'_>,
    ) -> Result<(), i32> {
        let sequence_number = avio_rb32(pb);
        let width = avio_rb32(pb);
        let height = avio_rb32(pb);
        let x_offset = avio_rb32(pb);
        let y_offset = avio_rb32(pb);
        let mut delay_num = avio_rb16(pb) as u16;
        let mut delay_den = avio_rb16(pb) as u16;
        let mut dispose_op = avio_r8(pb) as u8;
        let blend_op = avio_r8(pb) as u8;
        avio_skip(pb, 4); /* crc */

        self.check_chunk_sequence("fcTL", sequence_number);

        /* default is hundredths of seconds */
        if delay_den == 0 {
            delay_den = 100;
        }
        if delay_num == 0
            || (self.max_fps != 0
                && i32::from(delay_den) / i32::from(delay_num) > self.max_fps)
        {
            delay_num = 1;
            delay_den = self.default_fps as u16;
        }
        // C assigns the int64_t result to the int field pkt_duration
        // (truncation); see the module docs for the zero-denominator edge.
        self.pkt_duration = av_rescale_q(
            i64::from(delay_num),
            AVRational::new(1, i32::from(delay_den)),
            ctx.streams[0].time_base,
        ) as i32;

        // av_log(s, AV_LOG_DEBUG, "%s: sequence_number: %"PRId32",
        // "width: %"PRIu32", height: %"PRIu32", x_offset: %"PRIu32",
        // "y_offset: %"PRIu32", delay_num: %"PRIu16", delay_den: %"PRIu16",
        // "dispose_op: %d, blend_op: %d\n", __func__, ...);

        let st = &ctx.streams[0];
        if width != st.codecpar.width as u32
            || height != st.codecpar.height as u32
            || x_offset != 0
            || y_offset != 0
        {
            if sequence_number == 0
                || x_offset >= st.codecpar.width as u32
                || width > (st.codecpar.width as u32).wrapping_sub(x_offset)
                || y_offset >= st.codecpar.height as u32
                || height > (st.codecpar.height as u32).wrapping_sub(y_offset)
            {
                return Err(AVERROR_INVALIDDATA);
            }
            self.is_key_frame = false;
        } else {
            if sequence_number == 0 && dispose_op == APNG_DISPOSE_OP_PREVIOUS {
                dispose_op = APNG_DISPOSE_OP_BACKGROUND;
            }
            self.is_key_frame = dispose_op == APNG_DISPOSE_OP_BACKGROUND
                || blend_op == APNG_BLEND_OP_SOURCE;
        }

        Ok(())
    }

    /// `apng_read_header` (apngdec.c).
    #[allow(non_snake_case)] // C local `acTL_found`
    fn read_header_inner(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        eof: &mut bool,
    ) -> Result<(), i32> {
        let mut pb = EofTracked::new(io, eof);
        let mut acTL_found = false;

        /* verify PNGSIG */
        if avio_rb64(&mut pb) != PNGSIG {
            return Err(AVERROR_INVALIDDATA);
        }

        /* parse IHDR (must be first chunk) */
        let len = avio_rb32(&mut pb);
        let tag = avio_rl32(&mut pb);
        if len != 13 || tag != TAG_IHDR {
            return Err(AVERROR_INVALIDDATA);
        }

        let st = ctx.new_stream();
        /* set the timebase to something large enough (1/100,000 of second)
         * to hopefully cope with all sane frame durations */
        avpriv_set_pts_info(st, 64, 1, 100_000);
        st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        st.codecpar.codec_id = AV_CODEC_ID_APNG;
        let width = avio_rb32(&mut pb);
        let height = avio_rb32(&mut pb);
        st.codecpar.width = width as i32;
        st.codecpar.height = height as i32;
        let ret = av_image_check_size(width, height);
        if ret < 0 {
            return Err(ret);
        }

        /* extradata will contain every chunk up to the first fcTL (excluded) */
        // ff_alloc_extradata(st->codecpar, len + 12):
        let extra_size = len as i32 + 12;
        #[allow(clippy::manual_range_contains)] // C: size < 0 || size >= INT_MAX - PADDING
        if extra_size < 0 || extra_size >= i32::MAX - AV_INPUT_BUFFER_PADDING_SIZE {
            return Err(AVERROR_EINVAL);
        }
        {
            let ed = &mut ctx.streams.last_mut().unwrap().codecpar.extradata;
            ed.clear();
            ed.resize(extra_size as usize, 0);
            // AV_WB32(extradata, len); AV_WL32(extradata+4, tag);
            // AV_WB32(extradata+8, width); AV_WB32(extradata+12, height);
            ed[0..4].copy_from_slice(&len.to_be_bytes());
            ed[4..8].copy_from_slice(&tag.to_le_bytes());
            ed[8..12].copy_from_slice(&width.to_be_bytes());
            ed[12..16].copy_from_slice(&height.to_be_bytes());
        }
        // ffio_read_size(pb, extradata + 16, 9): the rest of IHDR (bit
        // depth, color type, compression, filter, interlace, CRC).
        {
            let ed = &mut ctx.streams.last_mut().unwrap().codecpar.extradata;
            ffio_read_size(&mut pb, &mut ed[16..])?;
        }

        loop {
            if acTL_found && self.num_play != 1 {
                let size = pb.avio_size();
                let offset = pb.avio_tell();
                let mut bad = size < 0 || offset < 0;
                if !bad {
                    // C short-circuits: ffio_ensure_seekback is only
                    // called when both are non-negative.
                    bad = ffio_ensure_seekback(&mut pb, size - offset) < 0;
                }
                if bad {
                    // av_log(s, AV_LOG_WARNING, "Could not ensure seekback,
                    // will not loop\n");
                    self.num_play = 1;
                }
            }
            if self.num_play == 1 || !acTL_found {
                // ffio_ensure_seekback(pb, 4 /* len */ + 4 /* tag */)
                let ret = ffio_ensure_seekback(&mut pb, 8);
                if ret < 0 {
                    return Err(ret);
                }
            }

            let len = avio_rb32(&mut pb);
            if len > i32::MAX as u32 - 12 {
                return Err(AVERROR_INVALIDDATA);
            }

            let tag = avio_rl32(&mut pb);
            match tag {
                TAG_ACTL => {
                    pb.avio_seek(-8, 1)?;
                    let ret =
                        append_extradata(&mut ctx.streams[0].codecpar, &mut pb, len as i32 + 12)?;
                    acTL_found = true;
                    let ed = &ctx.streams[0].codecpar.extradata;
                    let base = ret as usize;
                    self.num_frames = u32::from_be_bytes([
                        ed[base + 8],
                        ed[base + 9],
                        ed[base + 10],
                        ed[base + 11],
                    ]);
                    self.num_play = u32::from_be_bytes([
                        ed[base + 12],
                        ed[base + 13],
                        ed[base + 14],
                        ed[base + 15],
                    ]);
                    // av_log(s, AV_LOG_DEBUG, "num_frames: %"PRIu32",
                    // "num_play: %"PRIu32"\n", ctx->num_frames, ctx->num_play);
                }
                TAG_FCTL => {
                    if !acTL_found || len != APNG_FCTL_CHUNK_SIZE {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    pb.avio_seek(-8, 1)?;
                    return Ok(());
                }
                _ => {
                    pb.avio_seek(-8, 1)?;
                    append_extradata(&mut ctx.streams[0].codecpar, &mut pb, len as i32 + 12)?;
                }
            }
        }
    }

    /// `apng_read_packet` (apngdec.c).
    fn read_packet_inner(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        eof: &mut bool,
    ) -> Result<AVPacket, i32> {
        let mut pb = EofTracked::new(io, eof);
        let mut pkt = AVPacket::new(&[]);

        /*
         * fcTL chunk length, in bytes:
         *  4 (length)
         *  4 (tag)
         * 26 (actual chunk)
         *  4 (crc) bytes
         * and needed next:
         *  4 (length)
         *  4 (tag (must be fdAT or IDAT))
         */
        /* if num_play is not 1, then the seekback is already guaranteed */
        if self.num_play == 1 {
            let ret = ffio_ensure_seekback(&mut pb, 46);
            if ret < 0 {
                return Err(ret);
            }
        }

        let len = avio_rb32(&mut pb);
        let tag = avio_rl32(&mut pb);

        if pb.avio_eof() {
            return Err(AVERROR_EOF);
        }

        match tag {
            TAG_FCTL => {
                if len != APNG_FCTL_CHUNK_SIZE {
                    return Err(AVERROR_INVALIDDATA);
                }

                self.decode_fctl_chunk(ctx, &mut pb)?;

                /* fcTL may be followed by other chunks before fdAT or IDAT */
                let mut len = avio_rb32(&mut pb);
                let mut tag = avio_rl32(&mut pb);
                if len > 0x7fff_ffff {
                    return Err(AVERROR_INVALIDDATA);
                }

                /* check for empty frame */
                if tag == TAG_FCTL || tag == TAG_IEND {
                    return Err(AVERROR_INVALIDDATA);
                }

                let size: i64 = 38 /* fcTL */ + 8 /* len, tag */ + i64::from(len) + 4 /* crc */;
                if size > i64::from(i32::MAX) {
                    return Err(AVERROR_EINVAL);
                }

                pb.avio_seek(-46, 1)?;
                let mut ret = av_append_packet(&mut pb, &mut pkt, size as i32)?;

                if tag == TAG_FDAT {
                    if len < 4 || i64::from(ret) != size {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    self.check_fdat_chunk(&pkt, len);
                }

                if self.num_play == 1 {
                    let r = ffio_ensure_seekback(&mut pb, 8);
                    if r < 0 {
                        return Err(r);
                    }
                }

                len = avio_rb32(&mut pb);
                tag = avio_rl32(&mut pb);
                while tag != 0 && tag != TAG_FCTL && tag != TAG_IEND {
                    if len > 0x7fff_ffff {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    pb.avio_seek(-8, 1)?;
                    // C computes `len + 12` in uint32_t then converts to
                    // int: for len >= 0x7ffffff4 the argument wraps
                    // negative and av_grow_packet() rejects it with
                    // AVERROR(EINVAL) before reading anything. The shared
                    // pcm::av_append_packet returns Ok(0) for negative
                    // sizes instead; reproduce the C error here.
                    if len >= 0x7fff_fff4 {
                        return Err(AVERROR_EINVAL);
                    }
                    ret = av_append_packet(&mut pb, &mut pkt, len as i32 + 12)?;

                    if tag == TAG_FDAT {
                        if len < 4 || ret != len as i32 + 12 {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        self.check_fdat_chunk(&pkt, len);
                    }

                    if self.num_play == 1 {
                        let r = ffio_ensure_seekback(&mut pb, 8);
                        if r < 0 {
                            return Err(r);
                        }
                    }
                    len = avio_rb32(&mut pb);
                    tag = avio_rl32(&mut pb);
                }
                pb.avio_seek(-8, 1)?;

                if self.is_key_frame {
                    pkt.flags |= pkt_flag::KEY;
                }
                pkt.pts = AV_NOPTS_VALUE;
                pkt.dts = AV_NOPTS_VALUE;
                pkt.duration = i64::from(self.pkt_duration);
                // Local harness convention: the packet carries the stream
                // time base (upstream leaves pkt->time_base at 0/1).
                pkt.time_base = ctx.streams[0].time_base;
                Ok(pkt)
            }
            TAG_IEND => {
                self.cur_loop = self.cur_loop.wrapping_add(1);
                if self.ignore_loop || (self.num_play >= 1 && self.cur_loop == self.num_play) {
                    // avio_seek return ignored upstream.
                    let _ = pb.avio_seek(-8, 1);
                    return Err(AVERROR_EOF);
                }
                self.expected_seq = 0;
                let off = i64::from(ctx.streams[0].codecpar.extradata.len() as i32) + 8;
                pb.avio_seek(off, 0)?;
                // C returns 0: no packet produced, the framework re-calls
                // read_packet. The local trait signals that with an empty
                // packet.
                Ok(AVPacket::new(&[]))
            }
            _ => {
                // avpriv_request_sample(s, "In-stream tag=%s (0x%08"PRIX32")
                // "len=%"PRIu32, av_fourcc2str(tag), tag, len);
                // C: avio_skip(pb, len + 4) with len + 4 in uint32_t.
                avio_skip(&mut pb, i64::from(len.wrapping_add(4)));
                Err(AVERROR_PATCHWELCOME)
            }
        }
    }
}

impl InputFormat for ApngDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "apng"
    }

    fn long_name(&self) -> &'static str {
        "Animated Portable Network Graphics"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        // The sticky eof flag is demuxer state; copy it through a local so
        // the EofTracked view does not borrow self while the header logic
        // mutates the other fields.
        let mut eof = self.eof;
        let ret = self.read_header_inner(ctx, io, &mut eof);
        self.eof = eof;
        if ret.is_ok() {
            // Local harness convention (upstream fills these from the
            // demuxer descriptor in avformat_open_input).
            ctx.format_name = "apng".to_string();
            ctx.format_long_name = "Animated Portable Network Graphics".to_string();
        }
        ret
    }

    fn read_packet(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<AVPacket, i32> {
        let mut eof = self.eof;
        let ret = self.read_packet_inner(ctx, io, &mut eof);
        self.eof = eof;
        ret
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_format_core::avio::MemoryIo;
    use rustmpeg_util::crc::{av_crc_with, AvCrcId};

    /// PNG chunk with a real CRC-32 (same layout as the Python fixture
    /// generator: `~av_crc(AV_CRC_32_IEEE_LE, ~0U, tag + data)`).
    #[allow(clippy::ptr_arg)] // b"IHDR" &-literals at the call sites
    fn chunk(tag: &[u8; 4], data: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(12 + data.len());
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        out.extend_from_slice(tag);
        out.extend_from_slice(data);
        let mut crc = 0xFFFF_FFFFu32;
        crc = av_crc_with(AvCrcId::Crc32IeeeLe, crc, tag);
        crc = av_crc_with(AvCrcId::Crc32IeeeLe, crc, data);
        out.extend_from_slice(&(!crc).to_be_bytes());
        out
    }

    fn ihdr(w: u32, h: u32) -> Vec<u8> {
        let mut d = Vec::new();
        d.extend_from_slice(&w.to_be_bytes());
        d.extend_from_slice(&h.to_be_bytes());
        d.extend_from_slice(&[8, 2, 0, 0, 0]); // 8-bit RGB
        chunk(b"IHDR", &d)
    }

    fn actl(num_frames: u32, num_play: u32) -> Vec<u8> {
        let mut d = Vec::new();
        d.extend_from_slice(&num_frames.to_be_bytes());
        d.extend_from_slice(&num_play.to_be_bytes());
        chunk(b"acTL", &d)
    }

    #[allow(clippy::too_many_arguments)] // mirrors the fcTL payload fields
    fn fctl(
        seq: u32,
        w: u32,
        h: u32,
        xo: u32,
        yo: u32,
        dn: u16,
        dd: u16,
        dispose: u8,
        blend: u8,
    ) -> Vec<u8> {
        let mut d = Vec::new();
        d.extend_from_slice(&seq.to_be_bytes());
        d.extend_from_slice(&w.to_be_bytes());
        d.extend_from_slice(&h.to_be_bytes());
        d.extend_from_slice(&xo.to_be_bytes());
        d.extend_from_slice(&yo.to_be_bytes());
        d.extend_from_slice(&dn.to_be_bytes());
        d.extend_from_slice(&dd.to_be_bytes());
        d.push(dispose);
        d.push(blend);
        chunk(b"fcTL", &d)
    }

    fn idat(data: &[u8]) -> Vec<u8> {
        chunk(b"IDAT", data)
    }

    fn fdat(seq: u32, data: &[u8]) -> Vec<u8> {
        let mut d = seq.to_be_bytes().to_vec();
        d.extend_from_slice(data);
        chunk(b"fdAT", &d)
    }

    fn png(parts: &[&[u8]]) -> Vec<u8> {
        let mut out = PNGSIG.to_be_bytes().to_vec();
        for p in parts {
            out.extend_from_slice(p);
        }
        out
    }

    /// Minimal 2-frame APNG: full frames, delay 10/100, num_play given.
    fn two_frame(num_play: u32) -> Vec<u8> {
        png(&[
            &ihdr(8, 8),
            &actl(2, num_play),
            &fctl(0, 8, 8, 0, 0, 10, 100, 0, 0),
            &idat(b"\x00\x01\x02"),
            &fctl(1, 8, 8, 0, 0, 10, 100, 0, 0),
            &fdat(2, b"\x03\x04\x05"),
            &chunk(b"IEND", &[]),
        ])
    }

    fn demux(data: &[u8]) -> (ApngDemuxer, AVFormatContext, MemoryIo) {
        let mut d = ApngDemuxer::new();
        let mut ctx = AVFormatContext::new("test.apng");
        let mut io = MemoryIo::from_slice(data);
        d.read_header(&mut ctx, &mut io).unwrap();
        (d, ctx, io)
    }

    #[test]
    fn probe_minimal() {
        let data = two_frame(1);
        assert_eq!(probe_bytes(&data), AVPROBE_SCORE_MAX);
        assert_eq!(ApngDemuxer::new().probe(&data), AVPROBE_SCORE_MAX);
    }

    #[test]
    fn probe_rejects() {
        let good = two_frame(1);
        let mut bad_sig = good.clone();
        bad_sig[7] = 0x0b;
        assert_eq!(probe_bytes(&bad_sig), 0);
        assert_eq!(probe_bytes(&[]), 0);
        assert_eq!(probe_bytes(b"not an apng"), 0);
        // truncated before the first chunk header
        assert_eq!(probe_bytes(&good[..8]), 0);
        assert_eq!(probe_bytes(&good[..20]), 0);
        // acTL num_frames == 0
        let zero_frames = png(&[
            &ihdr(8, 8),
            &actl(0, 1),
            &fctl(0, 8, 8, 0, 0, 10, 100, 0, 0),
            &idat(b""),
            &chunk(b"IEND", &[]),
        ]);
        assert_eq!(probe_bytes(&zero_frames), 0);
        // IDAT before acTL (state != 2)
        let no_actl = png(&[&ihdr(8, 8), &idat(b""), &chunk(b"IEND", &[])]);
        assert_eq!(probe_bytes(&no_actl), 0);
        // IHDR len != 13
        let bad_len = png(&[
            &chunk(b"IHDR", &[0u8; 12]),
            &actl(1, 1),
            &idat(b""),
            &chunk(b"IEND", &[]),
        ]);
        assert_eq!(probe_bytes(&bad_len), 0);
        // zero width
        let zero_w = png(&[
            &ihdr(0, 8),
            &actl(1, 1),
            &idat(b""),
            &chunk(b"IEND", &[]),
        ]);
        assert_eq!(probe_bytes(&zero_w), 0);
    }

    #[test]
    fn probe_skips_unknown_chunks() {
        let data = png(&[
            &ihdr(8, 8),
            &chunk(b"pHYs", &[0u8; 9]),
            &chunk(b"tEXt", b"Comment\x00x"),
            &actl(1, 1),
            &chunk(b"gAMA", &[0u8; 4]),
            &fctl(0, 8, 8, 0, 0, 10, 100, 0, 0),
            &idat(b""),
            &chunk(b"IEND", &[]),
        ]);
        assert_eq!(probe_bytes(&data), AVPROBE_SCORE_MAX);
    }

    #[test]
    fn image_check_size_boundaries() {
        assert_eq!(av_image_check_size(1, 1), 0);
        assert_eq!(av_image_check_size(0, 1), AVERROR_EINVAL);
        assert_eq!(av_image_check_size(1, 0), AVERROR_EINVAL);
        assert_eq!(av_image_check_size(0, 0), AVERROR_EINVAL);
        assert_eq!(av_image_check_size(i32::MAX as u32, 1), AVERROR_EINVAL);
        assert_eq!(av_image_check_size(1, i32::MAX as u32), AVERROR_EINVAL);
        assert_eq!(av_image_check_size(0x8000_0000, 8), AVERROR_EINVAL);
        assert_eq!(av_image_check_size(8, 0x8000_0000), AVERROR_EINVAL);
        // stride = 8*w + 1024; w=16384 -> stride=132096. The product
        // stride*(h+128) crosses INT_MAX between h=16128 (2147352576) and
        // h=16129 (2147484672).
        assert_eq!(av_image_check_size(16384, 16128), 0);
        assert_eq!(av_image_check_size(16384, 16129), AVERROR_EINVAL);
        // stride >= INT_MAX: 8*268435328 + 1024 = 2147484648.
        assert_eq!(av_image_check_size(268_435_328, 1), AVERROR_EINVAL);
    }

    #[test]
    fn header_fields() {
        let data = two_frame(1);
        let (d, ctx, _io) = demux(&data);
        assert_eq!(d.name(), "apng");
        assert_eq!(d.long_name(), "Animated Portable Network Graphics");
        assert_eq!(ctx.format_name, "apng");
        assert_eq!(ctx.format_long_name, "Animated Portable Network Graphics");
        assert_eq!(ctx.streams.len(), 1);
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_VIDEO);
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_APNG);
        assert_eq!(st.codecpar.width, 8);
        assert_eq!(st.codecpar.height, 8);
        assert_eq!(st.time_base, AVRational::new(1, 100_000));
        assert_eq!(st.pts_wrap_bits, 64);
        // extradata = IHDR chunk (25) + acTL chunk (20)
        assert_eq!(st.codecpar.extradata.len(), 45);
        let ed = &st.codecpar.extradata;
        assert_eq!(&ed[0..4], &13u32.to_be_bytes());
        assert_eq!(&ed[4..8], b"IHDR");
        assert_eq!(&ed[8..12], &8u32.to_be_bytes());
        assert_eq!(&ed[12..16], &8u32.to_be_bytes());
        assert_eq!(&ed[25..29], &8u32.to_be_bytes()); // acTL len
        assert_eq!(&ed[29..33], b"acTL");
        assert_eq!(&ed[33..37], &2u32.to_be_bytes()); // num_frames
        assert_eq!(&ed[37..41], &1u32.to_be_bytes()); // num_play
        assert_eq!(d.num_frames, 2);
        assert_eq!(d.num_play, 1);
    }

    #[test]
    fn packets_roundtrip() {
        let data = two_frame(1);
        let (mut d, mut ctx, mut io) = demux(&data);
        // The first packet starts at the first fcTL: 8 (signature) +
        // extradata (IHDR 25 + acTL 20).
        let mut pos = 8 + 45;
        let mut sizes = Vec::new();
        loop {
            match d.read_packet(&mut ctx, &mut io) {
                Ok(pkt) => {
                    if pkt.size() == 0 {
                        continue; // C read_packet returning 0: retry
                    }
                    // packet payload is a verbatim slice of the file
                    assert_eq!(&data[pos..pos + pkt.size()], pkt.data());
                    pos += pkt.size();
                    sizes.push(pkt.size());
                    assert_eq!(pkt.stream_index, 0);
                    assert_eq!(pkt.pts, AV_NOPTS_VALUE);
                    assert_eq!(pkt.dts, AV_NOPTS_VALUE);
                    assert_eq!(pkt.duration, 10000);
                    assert_eq!(pkt.time_base, ctx.streams[0].time_base);
                    assert_eq!(pkt.flags, pkt_flag::KEY);
                }
                Err(AVERROR_EOF) => break,
                Err(e) => panic!("unexpected error {e}"),
            }
        }
        // fcTL(38) + IDAT(12 + 3); fcTL(38) + fdAT(12 + 4 + 3)
        assert_eq!(sizes, vec![38 + 15, 38 + 19]);
        // the demuxer consumed everything except the trailing IEND chunk
        assert_eq!(pos, data.len() - 12);
    }

    #[test]
    fn delay_defaults() {
        // delay_den == 0 -> 100; delay_num == 0 -> 1/default_fps.
        let data = png(&[
            &ihdr(8, 8),
            &actl(2, 1),
            &fctl(0, 8, 8, 0, 0, 10, 0, 0, 0), // den 0 -> 100
            &idat(b""),
            &fctl(1, 8, 8, 0, 0, 0, 100, 0, 0), // num 0 -> 1/15
            &fdat(2, b""),
            &chunk(b"IEND", &[]),
        ]);
        let (mut d, mut ctx, mut io) = demux(&data);
        let p0 = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p0.duration, 10000); // 10/100 -> 10000 ticks
        let p1 = d.read_packet(&mut ctx, &mut io).unwrap();
        // av_rescale_q(1, 1/15, 1/100000) = (100000 + 7) / 15 = 6667
        assert_eq!(p1.duration, 6667);
    }

    #[test]
    fn max_fps_option() {
        // 1/5 (5 fps) with max_fps=3 -> default_fps; default_fps=24 ->
        // av_rescale_q(1, 1/24, 1/100000) = (100000 + 12) / 24 = 4167.
        let data = png(&[
            &ihdr(8, 8),
            &actl(1, 1),
            &fctl(0, 8, 8, 0, 0, 1, 5, 0, 0),
            &idat(b""),
            &chunk(b"IEND", &[]),
        ]);
        let mut d = ApngDemuxer::new();
        d.max_fps = 3;
        d.default_fps = 24;
        let mut ctx = AVFormatContext::new("test.apng");
        let mut io = MemoryIo::from_slice(&data);
        d.read_header(&mut ctx, &mut io).unwrap();
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.duration, 4167);
        // without max_fps the delay is used verbatim: 1/5 -> 20000
        let (mut d2, mut ctx2, mut io2) = demux(&data);
        let p2 = d2.read_packet(&mut ctx2, &mut io2).unwrap();
        assert_eq!(p2.duration, 20000);
    }

    #[test]
    fn keyframe_logic() {
        // dispose BACKGROUND or blend SOURCE -> key; partial frame -> not
        // key; seq 0 partial -> INVALIDDATA; seq 0 dispose PREVIOUS ->
        // converted to BACKGROUND -> key.
        let data = png(&[
            &ihdr(8, 8),
            &actl(4, 1),
            &fctl(0, 8, 8, 0, 0, 10, 100, 2, 1), // PREVIOUS -> BACKGROUND, key
            &idat(b""),
            &fctl(1, 8, 8, 0, 0, 10, 100, 0, 1), // OVER -> not key
            &fdat(2, b""),
            &fctl(3, 2, 2, 1, 1, 10, 100, 0, 0), // partial SOURCE -> not key
            &fdat(4, b""),
            &fctl(5, 8, 8, 0, 0, 10, 100, 1, 1), // BACKGROUND -> key
            &fdat(6, b""),
            &chunk(b"IEND", &[]),
        ]);
        let (mut d, mut ctx, mut io) = demux(&data);
        let mut keys = Vec::new();
        for _ in 0..4 {
            let p = d.read_packet(&mut ctx, &mut io).unwrap();
            keys.push(p.is_key());
        }
        assert_eq!(keys, vec![true, false, false, true]);
    }

    #[test]
    fn partial_seq0_rejected() {
        let data = png(&[
            &ihdr(8, 8),
            &actl(1, 1),
            &fctl(0, 2, 2, 1, 0, 10, 100, 0, 0),
            &idat(b""),
            &chunk(b"IEND", &[]),
        ]);
        let (mut d, mut ctx, mut io) = demux(&data);
        assert_eq!(
            d.read_packet(&mut ctx, &mut io).err(),
            Some(AVERROR_INVALIDDATA)
        );
    }

    #[test]
    fn loop_num_play() {
        // ignore_loop=0, num_play=1: one play then EOF (C source
        // semantics; see the module docs for the Gyan oracle discrepancy).
        let data = two_frame(1);
        let (mut d, mut ctx, mut io) = demux(&data);
        d.ignore_loop = false;
        let mut frames = 0;
        loop {
            match d.read_packet(&mut ctx, &mut io) {
                Ok(pkt) => {
                    if pkt.size() == 0 {
                        continue;
                    }
                    frames += 1;
                }
                Err(AVERROR_EOF) => break,
                Err(e) => panic!("unexpected error {e}"),
            }
        }
        assert_eq!(frames, 2);
        assert_eq!(d.cur_loop, 1);
    }

    #[test]
    fn loop_num_play3() {
        // ignore_loop=0, num_play=3: three plays, an empty packet per
        // restart, then EOF.
        let data = two_frame(3);
        let (mut d, mut ctx, mut io) = demux(&data);
        d.ignore_loop = false;
        let mut frames = 0;
        let mut empties = 0;
        loop {
            match d.read_packet(&mut ctx, &mut io) {
                Ok(pkt) => {
                    if pkt.size() == 0 {
                        empties += 1;
                        continue;
                    }
                    frames += 1;
                }
                Err(AVERROR_EOF) => break,
                Err(e) => panic!("unexpected error {e}"),
            }
        }
        assert_eq!(frames, 6);
        assert_eq!(empties, 2);
        assert_eq!(d.cur_loop, 3);
    }

    #[test]
    fn loop_infinite_bounded() {
        // ignore_loop=0, num_play=0: infinite loop; bound the reads.
        let data = two_frame(0);
        let (mut d, mut ctx, mut io) = demux(&data);
        d.ignore_loop = false;
        let mut frames = 0;
        let mut calls = 0;
        while frames < 100 {
            calls += 1;
            assert!(calls < 1000, "must not EOF or stall");
            match d.read_packet(&mut ctx, &mut io) {
                Ok(pkt) => {
                    if pkt.size() > 0 {
                        frames += 1;
                    }
                }
                Err(AVERROR_EOF) => panic!("num_play=0 must not EOF"),
                Err(e) => panic!("unexpected error {e}"),
            }
        }
        assert_eq!(frames, 100);
    }

    #[test]
    fn eof_and_errors() {
        // EOF right at a chunk boundary.
        let data = png(&[
            &ihdr(8, 8),
            &actl(1, 1),
            &fctl(0, 8, 8, 0, 0, 10, 100, 0, 0),
            &idat(b""),
            &chunk(b"IEND", &[]),
        ]);
        let (mut d, mut ctx, mut io) = demux(&data);
        d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(d.read_packet(&mut ctx, &mut io).err(), Some(AVERROR_EOF));
        // EOF again (IEND was seeked back into place).
        assert_eq!(d.read_packet(&mut ctx, &mut io).err(), Some(AVERROR_EOF));
    }

    #[test]
    fn empty_frame_rejected() {
        let data = png(&[
            &ihdr(8, 8),
            &actl(1, 1),
            &fctl(0, 8, 8, 0, 0, 10, 100, 0, 0),
            &fctl(1, 8, 8, 0, 0, 10, 100, 0, 0),
            &idat(b""),
            &chunk(b"IEND", &[]),
        ]);
        let (mut d, mut ctx, mut io) = demux(&data);
        assert_eq!(
            d.read_packet(&mut ctx, &mut io).err(),
            Some(AVERROR_INVALIDDATA)
        );
    }

    #[test]
    fn unknown_top_level_chunk() {
        // A zero tag (len 0, tag 0) terminates the fcTL while loop; the
        // next read_packet hits the default case -> PATCHWELCOME. (Any
        // other unknown chunk between frames is appended to the previous
        // packet by the while loop, so it never reaches the default case.)
        let data = png(&[
            &ihdr(8, 8),
            &actl(1, 1),
            &fctl(0, 8, 8, 0, 0, 10, 100, 0, 0),
            &idat(b""),
            &[0u8; 8], // len 0, tag 0
            &chunk(b"IEND", &[]),
        ]);
        let (mut d, mut ctx, mut io) = demux(&data);
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.size(), 38 + 12);
        assert_eq!(
            d.read_packet(&mut ctx, &mut io).err(),
            Some(AVERROR_PATCHWELCOME)
        );
    }

    #[test]
    fn header_errors() {
        // bad signature
        let mut bad = two_frame(1);
        bad[0] = 0;
        let mut d = ApngDemuxer::new();
        let mut ctx = AVFormatContext::new("t.apng");
        let mut io = MemoryIo::from_slice(&bad);
        assert_eq!(
            d.read_header(&mut ctx, &mut io).err(),
            Some(AVERROR_INVALIDDATA)
        );
        // IHDR len != 13
        let data = png(&[
            &chunk(b"IHDR", &[0u8; 12]),
            &actl(1, 1),
            &idat(b""),
            &chunk(b"IEND", &[]),
        ]);
        let mut d = ApngDemuxer::new();
        let mut ctx = AVFormatContext::new("t.apng");
        let mut io = MemoryIo::from_slice(&data);
        assert_eq!(
            d.read_header(&mut ctx, &mut io).err(),
            Some(AVERROR_INVALIDDATA)
        );
        // zero width -> EINVAL
        let data = png(&[
            &ihdr(0, 8),
            &actl(1, 1),
            &idat(b""),
            &chunk(b"IEND", &[]),
        ]);
        let mut d = ApngDemuxer::new();
        let mut ctx = AVFormatContext::new("t.apng");
        let mut io = MemoryIo::from_slice(&data);
        assert_eq!(d.read_header(&mut ctx, &mut io).err(), Some(AVERROR_EINVAL));
        // fcTL before acTL
        let data = png(&[
            &ihdr(8, 8),
            &fctl(0, 8, 8, 0, 0, 10, 100, 0, 0),
            &idat(b""),
            &chunk(b"IEND", &[]),
        ]);
        let mut d = ApngDemuxer::new();
        let mut ctx = AVFormatContext::new("t.apng");
        let mut io = MemoryIo::from_slice(&data);
        assert_eq!(
            d.read_header(&mut ctx, &mut io).err(),
            Some(AVERROR_INVALIDDATA)
        );
        // truncated mid-acTL
        let data = two_frame(1);
        let mut d = ApngDemuxer::new();
        let mut ctx = AVFormatContext::new("t.apng");
        let mut io = MemoryIo::from_slice(&data[..8 + 25 + 10]);
        assert_eq!(
            d.read_header(&mut ctx, &mut io).err(),
            Some(AVERROR_INVALIDDATA)
        );
        // plain PNG (no acTL, no fcTL): runs to EOF
        let data = png(&[&ihdr(8, 8), &idat(b""), &chunk(b"IEND", &[])]);
        let mut d = ApngDemuxer::new();
        let mut ctx = AVFormatContext::new("t.apng");
        let mut io = MemoryIo::from_slice(&data);
        assert_eq!(
            d.read_header(&mut ctx, &mut io).err(),
            Some(AVERROR_INVALIDDATA)
        );
    }

    #[test]
    fn sequence_resync() {
        // fdAT sequence gap: warning + resync, no error. The demuxer
        // resynchronizes expected_seq on the value actually read.
        let data = png(&[
            &ihdr(8, 8),
            &actl(2, 1),
            &fctl(0, 8, 8, 0, 0, 10, 100, 0, 0),
            &idat(b""),
            &fctl(1, 8, 8, 0, 0, 10, 100, 0, 0),
            &fdat(5, b""),
            &chunk(b"IEND", &[]),
        ]);
        let (mut d, mut ctx, mut io) = demux(&data);
        // read_header stops before the first fcTL; the sequence check only
        // runs in decode_fctl_chunk (read_packet).
        assert_eq!(d.expected_seq, 0);
        d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(d.expected_seq, 1); // only fcTL seq 0 was decoded
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.size(), 38 + 12 + 4);
        assert_eq!(d.expected_seq, 6); // fcTL 1 -> 2, fdAT 5 resyncs to 6
    }

    #[test]
    fn io_repositioned_resync() {
        let data = png(&[
            &ihdr(8, 8),
            &actl(2, 1),
            &fctl(0, 8, 8, 0, 0, 10, 100, 0, 0),
            &idat(b""),
            &fctl(1, 8, 8, 0, 0, 10, 100, 0, 0),
            &fdat(2, b""),
            &chunk(b"IEND", &[]),
        ]);
        let (mut d, mut ctx, mut io) = demux(&data);
        d.read_packet(&mut ctx, &mut io).unwrap();
        d.set_io_repositioned(true);
        assert!(d.io_repositioned());
        // The next fcTL (seq 1) resynchronizes instead of warning.
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert!(p.size() > 0);
        assert!(!d.io_repositioned());
        assert_eq!(d.expected_seq, 3); // fcTL 1 + fdAT 2 + 1
    }

    #[test]
    fn fdat_short_rejected() {
        let data = png(&[
            &ihdr(8, 8),
            &actl(2, 1),
            &fctl(0, 8, 8, 0, 0, 10, 100, 0, 0),
            &idat(b""),
            &fctl(1, 8, 8, 0, 0, 10, 100, 0, 0),
            &chunk(b"fdAT", b"\x00\x00\x00"), // len 3 < 4
            &chunk(b"IEND", &[]),
        ]);
        let (mut d, mut ctx, mut io) = demux(&data);
        d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(
            d.read_packet(&mut ctx, &mut io).err(),
            Some(AVERROR_INVALIDDATA)
        );
    }

    #[test]
    fn chunks_between_fctl_and_fdat() {
        // fcTL followed by tEXt + fdAT: the while loop appends both.
        let data = png(&[
            &ihdr(8, 8),
            &actl(2, 1),
            &fctl(0, 8, 8, 0, 0, 10, 100, 0, 0),
            &idat(b""),
            &fctl(1, 8, 8, 0, 0, 10, 100, 0, 0),
            &chunk(b"tEXt", b"Comment\x00mid"),
            &fdat(2, b""),
            &chunk(b"IEND", &[]),
        ]);
        let (mut d, mut ctx, mut io) = demux(&data);
        let p0 = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p0.size(), 38 + 12); // fcTL + empty IDAT
        let p1 = d.read_packet(&mut ctx, &mut io).unwrap();
        // fcTL (38) + tEXt (12 + 11) + fdAT (12 + 4)
        assert_eq!(p1.size(), 38 + 23 + 16);
    }

    #[test]
    fn multi_actl_uses_second() {
        let data = png(&[
            &ihdr(8, 8),
            &actl(1, 1),
            &actl(2, 1),
            &fctl(0, 8, 8, 0, 0, 10, 100, 0, 0),
            &idat(b""),
            &fctl(1, 8, 8, 0, 0, 10, 100, 0, 0),
            &fdat(2, b""),
            &chunk(b"IEND", &[]),
        ]);
        let (d, ctx, _io) = demux(&data);
        assert_eq!(d.num_frames, 2);
        assert_eq!(d.num_play, 1);
        assert_eq!(ctx.streams[0].codecpar.extradata.len(), 65);
    }

    #[test]
    fn actl_numframes_zero_accepted_by_header() {
        // probe rejects num_frames == 0, read_header does not check it.
        let data = png(&[
            &ihdr(8, 8),
            &actl(0, 1),
            &fctl(0, 8, 8, 0, 0, 10, 100, 0, 0),
            &idat(b""),
            &chunk(b"IEND", &[]),
        ]);
        assert_eq!(probe_bytes(&data), 0);
        let (d, _ctx, _io) = demux(&data);
        assert_eq!(d.num_frames, 0);
    }
}
