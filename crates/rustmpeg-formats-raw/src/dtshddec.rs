//! Raw DTS-HD demuxer — port of `libavformat/dtshddec.c` (`ff_dtshd_demuxer`,
//! FFmpeg release/9.1).
//!
//! The demuxer parses the DTS-HD chunk container that wraps a DTS-HD
//! Master Audio / DTS-HD High Resolution elementary stream:
//!
//! ```text
//! [0..8)   chunk type  (big-endian u64, ASCII, e.g. "DTSHDHDR")
//! [8..16)  chunk size  (big-endian u64, payload bytes)
//! [16..)   payload
//! ```
//!
//! The header loop walks the chunks until EOF:
//!
//! * `STRMDATA` records `data_start` (the position right after the 16-byte
//!   chunk header) and `data_end = data_start + chunk_size`. Seekable inputs
//!   skip the payload and keep parsing; non-seekable inputs jump straight to
//!   the packet loop (the payload is read from the current position).
//! * `AUPR_HDR` (>= 21 bytes) carries the audio parameters: 3 skip bytes,
//!   24-bit sample rate, 32-bit frame count, 16-bit samples-per-frame,
//!   40-bit original sample count, 16-bit DCA speaker mask and 16-bit
//!   initial padding. It sets `duration`, `initial_padding`,
//!   `trailing_padding`, `start_time` and the FFStream skip/discard fields,
//!   then skips the rest of the chunk.
//! * `FILEINFO` (<= INT_MAX bytes) is stored as the `fileinfo` metadata
//!   entry: the payload is read whole, its last byte is forced to NUL and
//!   the C string up to the first NUL is kept.
//! * Every other chunk type is skipped.
//!
//! After the loop, a missing `STRMDATA` is `AVERROR_EOF`; otherwise the
//! stream is seeked back to `data_start` and, when the sample rate is known,
//! the time base is set to `1/sample_rate` with 64 wrap bits.
//!
//! `raw_read_packet` emits up to 1024-byte packets from
//! `[data_start, data_end)` (`av_get_packet`), with `stream_index = 0` and
//! no timestamps. A short read keeps the bytes and sets
//! `AV_PKT_FLAG_CORRUPT`; an immediate EOF is `AVERROR_EOF`.
//!
//! # Traps reproduced literally
//!
//! * `chunk_size` is a `uint64_t`: `< 4` and `> 1 << 61` are
//!   `AVERROR_INVALIDDATA`. `data_end = data_start + chunk_size` wraps as
//!   `u64`; the `data_end <= chunk_size` overflow guard is kept (dead in
//!   practice because `data_start >= 16`).
//! * `avio_skip()`'s `int64_t` return is stored in C `int ret` and tested
//!   `< 0`: a skip whose new position exceeds `INT_MAX` truncates to a
//!   negative `i32` and is returned as the header error (e.g. a FILEINFO
//!   chunk of `0x80000000` bytes returns `-2147483600`).
//! * `trailing_padding = FFMAX(duration - orig_nb_samples -
//!   initial_padding, 0)` is computed in `i64` and truncated to `i32`
//!   (large AUPR_HDR fields can make it negative).
//! * `FILEINFO` uses C-string semantics: the last payload byte is replaced
//!   by NUL, then the value ends at the first NUL (embedded NULs truncate,
//!   an empty C string is stored when the first byte is NUL).
//! * `ffio_read_size()` maps any short read (including `AVERROR_EOF`) to
//!   `AVERROR_INVALIDDATA`; the FILEINFO case discards that code and falls
//!   through to the generic skip.
//! * `avio_rb64` at EOF returns 0 (byte-wise zero fill), so a trailing
//!   partial chunk header is read as zero type/size.
//! * `avio_feof()` is the C sticky `eof_reached` latch, not `pos >= len`:
//!   a chunk header that ends exactly at EOF is still processed (e.g. a
//!   16-byte file holding `DTSHDHDR` + size 0 returns
//!   `AVERROR_INVALIDDATA`, not `AVERROR_EOF`). The [`EofTracked`] wrapper
//!   reproduces the latch (set on a short read; see its docs).
//! * `avformat_new_stream()` runs `avpriv_set_pts_info(st, 33, 1, 90000)`
//!   before the demuxer body: the stream time base is `1/90000` with 33
//!   wrap bits until an `AUPR_HDR` overrides it with `1/sample_rate` / 64.
//! * `ff_dca_count_chs_for_mask` is `av_popcount((mask & 0xffff) |
//!   ((mask & 0xae66) << 16))` (libavcodec/dca.h); only `nb_channels` is
//!   written, the channel mask stays 0.
//!
//! # Documented limits
//!
//! * `AVFMT_GENERIC_INDEX`, `extensions = "dtshd"`, `priv_data_size` and
//!   `raw_codec_id = AV_CODEC_ID_DTS` have no field in the local
//!   `InputFormat` trait.
//! * The local `AVStream` has no `FFStream` fields: `need_parsing`,
//!   `start_skip_samples`, `first_discard_sample` and `last_discard_sample`
//!   are carried on the demuxer (one stream is created) and exposed as
//!   public fields for the oracle.
//! * `AVStream.codecpar` starts zeroed locally while C's
//!   `avcodec_parameters_alloc()` sets `format = -1`, `profile = -99`,
//!   etc.; the demuxer only writes the fields the C source writes.
//! * Seekability is probed with `avio_seek(0, SEEK_CUR)`: the local
//!   `AvioRead` has no `seekable` flag. The seekable skip path is a pure
//!   seek; C's short-seek read-forward path (`offset1 <= buffer_size +
//!   SHORT_SEEK_THRESHOLD`, which can return `AVERROR_EOF` and leave the
//!   position unchanged) is not modelled. The non-seekable path reads
//!   forward and restores the position on EOF, matching C.
//! * `av_get_packet` is the crate's `pcm::av_get_packet` port (identical
//!   for the <= 1024-byte reads here).
//! * `av_malloc`/`av_dict_set` allocation failures are not representable.

use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_DTS};
use rustmpeg_format_core::avformat::avpriv_set_pts_info;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_format_core::demux::need_parsing;
use rustmpeg_util::opt::{av_dict_set, AV_DICT_DONT_STRDUP_VAL};
use rustmpeg_util::{AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};

use crate::pcm::av_get_packet;

/// `AVPROBE_SCORE_MAX` (libavformat/avformat.h).
const AVPROBE_SCORE_MAX: i32 = 100;
/// `SEEK_SET` / `SEEK_CUR` (stdio.h).
const SEEK_SET: i32 = 0;
const SEEK_CUR: i32 = 1;
/// `INT_MAX` (limits.h).
const INT_MAX: i64 = i32::MAX as i64;

/// `AUPR_HDR` (libavformat/dtshddec.c).
const AUPR_HDR: u64 = 0x4155_5052_2D48_4452;
/// `AUPRINFO` (unused by the switch, kept for completeness).
#[allow(dead_code)]
const AUPRINFO: u64 = 0x4155_5052_494E_464F;
/// `BITSHVTB` (unused by the switch, kept for completeness).
#[allow(dead_code)]
const BITSHVTB: u64 = 0x4249_5453_4856_5442;
/// `BLACKOUT` (unused by the switch, kept for completeness).
#[allow(dead_code)]
const BLACKOUT: u64 = 0x424C_4143_4B4F_5554;
/// `BRANCHPT` (unused by the switch, kept for completeness).
#[allow(dead_code)]
const BRANCHPT: u64 = 0x4252_414E_4348_5054;
/// `BUILDVER` (unused by the switch, kept for completeness).
#[allow(dead_code)]
const BUILDVER: u64 = 0x4255_494C_4456_4552;
/// `CORESSMD` (unused by the switch, kept for completeness).
#[allow(dead_code)]
const CORESSMD: u64 = 0x434F_5245_5353_4D44;
/// `DTSHDHDR` (libavformat/dtshddec.c).
const DTSHDHDR: u64 = 0x4454_5348_4448_4452;
/// `EXTSS_MD` (unused by the switch, kept for completeness).
#[allow(dead_code)]
const EXTSS_MD: u64 = 0x4558_5453_535F_4D44;
/// `FILEINFO` (libavformat/dtshddec.c).
const FILEINFO: u64 = 0x4649_4C45_494E_464F;
/// `NAVI_TBL` (unused by the switch, kept for completeness).
#[allow(dead_code)]
const NAVI_TBL: u64 = 0x4E41_5649_2D54_424C;
/// `STRMDATA` (libavformat/dtshddec.c).
const STRMDATA: u64 = 0x5354_524D_4441_5441;
/// `TIMECODE` (unused by the switch, kept for completeness).
#[allow(dead_code)]
const TIMECODE: u64 = 0x5449_4D45_434F_4445;

/// `ff_dca_count_chs_for_mask` (libavcodec/dca.h): popcount of the DCA
/// speaker mask with the low 16 bits and the shifted `0xae66` subset.
fn ff_dca_count_chs_for_mask(mask: u32) -> i32 {
    ((mask & 0xffff) | ((mask & 0xae66) << 16)).count_ones() as i32
}

/// `AVIOContext` wrapper reproducing C's sticky `eof_reached` flag (the
/// `takdec.c` oracle pattern): it is set when a read comes back short
/// (`avio_read` keeps refilling until the source returns 0) and cleared by a
/// successful seek.
///
/// The local [`AvioRead::avio_eof`] is `pos >= len`, which differs from the
/// C latch exactly at EOF: a read that ends on the last byte has not hit
/// EOF yet. `avio_seek` clears the latch like C; the non-seekable skip's
/// artificial position restore bypasses the wrapper ([`avio_skip_noseek`]
/// seeks the inner IO directly) so the latch survives it, exactly like C's
/// read-forward failure.
struct EofTracked<'a> {
    io: &'a mut dyn AvioRead,
    eof: &'a mut bool,
}

impl AvioRead for EofTracked<'_> {
    fn avio_read(&mut self, buf: &mut [u8]) -> Result<usize, i32> {
        let ret = self.io.avio_read(buf);
        if matches!(ret, Ok(n) if n < buf.len()) {
            *self.eof = true;
        }
        ret
    }

    fn avio_read_line(&mut self, buf: &mut [u8]) -> Result<usize, i32> {
        let ret = self.io.avio_read_line(buf);
        if matches!(ret, Ok(0)) {
            *self.eof = true;
        }
        ret
    }

    fn avio_seek(&mut self, offset: i64, whence: i32) -> Result<i64, i32> {
        // C avio_seek clears eof_reached on success (every successful
        // branch reaches `s->eof_reached = 0`).
        let ret = self.io.avio_seek(offset, whence);
        if ret.is_ok() {
            *self.eof = false;
        }
        ret
    }

    fn avio_tell(&mut self) -> i64 {
        self.io.avio_tell()
    }

    fn avio_size(&self) -> i64 {
        self.io.avio_size()
    }

    fn avio_eof(&self) -> bool {
        *self.eof
    }
}

/// `avio_r8` (libavformat/aviobuf.c): 0 at EOF/error.
fn avio_r8(io: &mut dyn AvioRead) -> u32 {
    let mut b = [0u8; 1];
    match io.avio_read(&mut b) {
        Ok(1) => u32::from(b[0]),
        _ => 0,
    }
}

/// `avio_rb16` (big-endian, byte-wise zero fill at EOF).
fn avio_rb16(io: &mut dyn AvioRead) -> u32 {
    (avio_r8(io) << 8) | avio_r8(io)
}

/// `avio_rb24` (big-endian, byte-wise zero fill at EOF).
fn avio_rb24(io: &mut dyn AvioRead) -> u32 {
    (avio_r8(io) << 16) | (avio_r8(io) << 8) | avio_r8(io)
}

/// `avio_rb32` (big-endian, byte-wise zero fill at EOF).
fn avio_rb32(io: &mut dyn AvioRead) -> u32 {
    (avio_r8(io) << 24) | (avio_r8(io) << 16) | (avio_r8(io) << 8) | avio_r8(io)
}

/// `avio_rb64` (big-endian, byte-wise zero fill at EOF).
fn avio_rb64(io: &mut dyn AvioRead) -> u64 {
    (u64::from(avio_rb32(io)) << 32) | u64::from(avio_rb32(io))
}

/// `avio_skip` (libavformat/aviobuf.c): `avio_seek(s, offset, SEEK_CUR)`.
///
/// Returns the new position, or a negative `AVERROR_*` (already truncated to
/// the C `int` the caller stores). The non-seekable path reads forward
/// (C's `avio_seek` without a seek callback); the seekable path is a pure
/// seek (C's short-seek read-forward path is not modelled, see the module
/// docs).
fn avio_skip(io: &mut EofTracked<'_>, offset: i64, seekable: bool) -> i64 {
    if seekable {
        // The wrapper clears the EOF latch on a successful seek (C).
        match io.avio_seek(offset, SEEK_CUR) {
            Ok(p) => p,
            Err(e) => i64::from(e),
        }
    } else {
        avio_skip_noseek(io, offset)
    }
}

/// Non-seekable `avio_skip`: read `offset` bytes forward. C's read-forward
/// branch leaves the logical position unchanged when EOF is hit first; the
/// local IO cannot unread, so the position is restored with a seek. The
/// restore bypasses the [`EofTracked`] wrapper (seeking the inner IO
/// directly) so the EOF latch survives, exactly like C.
fn avio_skip_noseek(io: &mut EofTracked<'_>, offset: i64) -> i64 {
    let start = io.avio_tell();
    let target = match start.checked_add(offset) {
        Some(t) => t,
        None => return i64::from(-22), // AVERROR(EINVAL): offset > INT64_MAX - pos
    };
    if target < 0 {
        return i64::from(-22); // AVERROR(EINVAL)
    }
    if offset == 0 {
        return start;
    }
    let mut left = offset;
    let mut buf = [0u8; 4096];
    while left > 0 {
        let n = (buf.len() as i64).min(left) as usize;
        match io.avio_read(&mut buf[..n]) {
            Ok(0) => {
                // C returns AVERROR_EOF with the logical position unchanged.
                let _ = io.io.avio_seek(start, SEEK_SET);
                return i64::from(AVERROR_EOF);
            }
            Ok(read) => left -= read as i64,
            Err(e) => {
                let _ = io.io.avio_seek(start, SEEK_SET);
                return i64::from(e);
            }
        }
    }
    io.avio_tell()
}

/// `ffio_read_size` (libavformat/aviobuf.c): read exactly `buf.len()` bytes.
///
/// C's `avio_read` loops until the request is satisfied or EOF; a short read
/// (including `AVERROR_EOF`) is mapped to `AVERROR_INVALIDDATA`.
fn ffio_read_size(io: &mut dyn AvioRead, buf: &mut [u8]) -> i32 {
    let size = buf.len() as i32;
    let mut filled: i32 = 0;
    let ret;
    loop {
        if filled >= size {
            ret = size;
            break;
        }
        match io.avio_read(&mut buf[filled as usize..]) {
            Ok(0) => {
                ret = if filled == 0 { AVERROR_EOF } else { filled };
                break;
            }
            Ok(n) => filled += n as i32,
            Err(e) => {
                ret = e;
                break;
            }
        }
    }
    if ret == size {
        return ret;
    }
    if ret < 0 && ret != AVERROR_EOF {
        return ret;
    }
    AVERROR_INVALIDDATA
}

/// `dtshd_probe` (libavformat/dtshddec.c): full score iff the first 8 bytes
/// are the big-endian `DTSHDHDR` magic. Reads past `data` see zero fill.
#[must_use]
pub fn dtshd_probe(data: &[u8]) -> i32 {
    let mut b = [0u8; 8];
    for (i, slot) in b.iter_mut().enumerate() {
        *slot = data.get(i).copied().unwrap_or(0);
    }
    if u64::from_be_bytes(b) == DTSHDHDR {
        AVPROBE_SCORE_MAX
    } else {
        0
    }
}

/// `DTSHDDemuxContext` (libavformat/dtshddec.c) plus the `FFStream` fields
/// the local `AVStream` cannot hold (the demuxer creates exactly one stream,
/// so they are carried here).
#[derive(Debug, Clone)]
pub struct DTSHDDemuxer {
    /// `DTSHDDemuxContext.data_end` (end of the STRMDATA payload).
    pub data_end: u64,
    /// `FFStream.need_parsing` (`AVSTREAM_PARSE_FULL_RAW`).
    pub need_parsing: i32,
    /// `FFStream.start_skip_samples`.
    pub start_skip_samples: i64,
    /// `FFStream.first_discard_sample`.
    pub first_discard_sample: i64,
    /// `FFStream.last_discard_sample`.
    pub last_discard_sample: i64,
    /// The `AVIOContext.eof_reached` latch after the last
    /// `read_header`/`read_packet` call (the local `AvioRead` has no such
    /// state; exposed for the oracle, which compares `avio_feof(pb)`).
    pub eof_reached: bool,
}

impl DTSHDDemuxer {
    /// `ff_dtshd_demuxer` (zeroed `DTSHDDemuxContext`).
    #[must_use]
    pub fn new() -> Self {
        Self {
            data_end: 0,
            need_parsing: 0,
            start_skip_samples: 0,
            first_discard_sample: 0,
            last_discard_sample: 0,
            eof_reached: false,
        }
    }

    /// `dtshd_probe` (libavformat/dtshddec.c).
    #[must_use]
    pub fn probe_bytes(data: &[u8]) -> i32 {
        dtshd_probe(data)
    }

    /// `dtshd_read_header` with an explicit seekability decision (the
    /// `InputFormat` entry point probes it with `avio_seek(0, SEEK_CUR)`).
    /// Stores the `AVIOContext.eof_reached` latch in [`Self::eof_reached`].
    pub fn read_header_seekable(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        seekable: bool,
    ) -> Result<(), i32> {
        let mut eof = false;
        let ret = self.read_header_inner(ctx, io, seekable, &mut eof);
        self.eof_reached = eof;
        ret
    }

    fn read_header_inner(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        seekable: bool,
        eof: &mut bool,
    ) -> Result<(), i32> {
        // avformat_new_stream(s, NULL): a fresh AVStream + zeroed FFStream.
        ctx.new_stream();
        // ffstream(st)->need_parsing = AVSTREAM_PARSE_FULL_RAW;
        self.need_parsing = need_parsing::FULL_RAW;
        self.start_skip_samples = 0;
        self.first_discard_sample = 0;
        self.last_discard_sample = 0;
        // avformat_new_stream(): avpriv_set_pts_info(st, 33, 1, 90000).
        avpriv_set_pts_info(&mut ctx.streams[0], 33, 1, 90000);
        ctx.streams[0].codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        ctx.streams[0].codecpar.codec_id = AV_CODEC_ID_DTS;

        let mut tracked = EofTracked { io, eof };

        let mut data_start: i64 = 0;
        let mut break_loop = false;
        loop {
            let chunk_type = avio_rb64(&mut tracked);
            let chunk_size = avio_rb64(&mut tracked);

            if tracked.avio_eof() {
                break;
            }

            if chunk_size < 4 {
                return Err(AVERROR_INVALIDDATA);
            }
            if chunk_size > (1u64 << 61) {
                return Err(AVERROR_INVALIDDATA);
            }

            match chunk_type {
                STRMDATA => {
                    data_start = tracked.avio_tell();
                    self.data_end = (data_start as u64).wrapping_add(chunk_size);
                    if self.data_end <= chunk_size {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    if !seekable {
                        break_loop = true;
                        break;
                    }
                    let ret = avio_skip(&mut tracked, chunk_size as i64, seekable) as i32;
                    if ret < 0 {
                        return Err(ret);
                    }
                }
                AUPR_HDR => {
                    if chunk_size < 21 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let _ = avio_skip(&mut tracked, 3, seekable);
                    let sample_rate = avio_rb24(&mut tracked);
                    if sample_rate == 0 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    ctx.streams[0].codecpar.sample_rate = sample_rate as i32;
                    let mut duration = i64::from(avio_rb32(&mut tracked)); // num_frames
                    duration *= i64::from(avio_rb16(&mut tracked)); // samples_per_frames
                    ctx.streams[0].duration = duration;
                    let mut orig_nb_samples = i64::from(avio_rb32(&mut tracked));
                    orig_nb_samples <<= 8;
                    orig_nb_samples |= i64::from(avio_r8(&mut tracked));
                    ctx.streams[0].codecpar.ch_layout.nb_channels =
                        ff_dca_count_chs_for_mask(avio_rb16(&mut tracked));
                    ctx.streams[0].codecpar.initial_padding = avio_rb16(&mut tracked) as i32;
                    ctx.streams[0].codecpar.trailing_padding = (duration
                        - orig_nb_samples
                        - i64::from(ctx.streams[0].codecpar.initial_padding))
                    .max(0) as i32;
                    ctx.streams[0].start_time = i64::from(ctx.streams[0].codecpar.initial_padding);
                    self.start_skip_samples = i64::from(ctx.streams[0].codecpar.initial_padding);
                    self.first_discard_sample =
                        orig_nb_samples + i64::from(ctx.streams[0].codecpar.initial_padding);
                    self.last_discard_sample = duration;
                    let _ = avio_skip(&mut tracked, chunk_size as i64 - 21, seekable);
                }
                FILEINFO => {
                    if chunk_size > INT_MAX as u64 {
                        let ret = avio_skip(&mut tracked, chunk_size as i64, seekable) as i32;
                        if ret < 0 {
                            return Err(ret);
                        }
                    } else {
                        let mut value = vec![0u8; chunk_size as usize];
                        let ret = ffio_read_size(&mut tracked, &mut value);
                        if ret < 0 {
                            let ret = avio_skip(&mut tracked, chunk_size as i64, seekable) as i32;
                            if ret < 0 {
                                return Err(ret);
                            }
                        } else {
                            let last = value.len() - 1;
                            value[last] = 0;
                            // C string: the stored value ends at the first NUL.
                            let end = value.iter().position(|&b| b == 0).unwrap_or(value.len());
                            let s = String::from_utf8_lossy(&value[..end]).into_owned();
                            av_dict_set(
                                &mut ctx.metadata,
                                Some("fileinfo"),
                                Some(&s),
                                AV_DICT_DONT_STRDUP_VAL,
                            );
                        }
                    }
                }
                _ => {
                    let ret = avio_skip(&mut tracked, chunk_size as i64, seekable) as i32;
                    if ret < 0 {
                        return Err(ret);
                    }
                }
            }
        }

        if !break_loop {
            if self.data_end == 0 {
                return Err(AVERROR_EOF);
            }
            let _ = tracked.avio_seek(data_start, SEEK_SET);
        }

        let sample_rate = ctx.streams[0].codecpar.sample_rate;
        if sample_rate != 0 {
            avpriv_set_pts_info(&mut ctx.streams[0], 64, 1, sample_rate as u32);
        }
        Ok(())
    }
}

impl Default for DTSHDDemuxer {
    fn default() -> Self {
        Self::new()
    }
}

impl InputFormat for DTSHDDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        Self::probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "dtshd"
    }

    fn long_name(&self) -> &'static str {
        "raw DTS-HD"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        // pb->seekable & AVIO_SEEKABLE_NORMAL: the local AvioRead has no
        // seekable flag, so probe it (a pure seek never fails for the
        // file/memory sources; a non-seekable source rejects it).
        let seekable = io.avio_seek(0, SEEK_CUR).is_ok();
        self.read_header_seekable(ctx, io, seekable)
    }

    fn read_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        // left = dtshd->data_end - avio_tell(s->pb) (u64 wrap, then i64).
        let left = self.data_end.wrapping_sub(io.avio_tell() as u64) as i64;
        let size = left.min(1024);
        if size <= 0 {
            return Err(AVERROR_EOF);
        }
        let mut pkt = av_get_packet(io, size as i32)?;
        pkt.stream_index = 0;
        Ok(pkt)
    }
}
