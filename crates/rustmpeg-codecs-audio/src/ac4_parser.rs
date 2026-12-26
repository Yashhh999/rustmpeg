//! AC-4 sync frame parser — literal port of `libavcodec/ac4_parser.c`
//! (release/9.1).
//!
//! The C parser walks a raw AC-4 stream looking for `0xac 0x40/0x41` sync
//! words, validates the frame header/TOC (and the CRC2 of `0xac41` frames),
//! buffers incomplete frames across calls, and publishes frame duration,
//! key-frame flag and sample rate. The parser never modifies the payload: it
//! returns the frame bytes between the sync header and the trailing CRC.
//!
//! Differences from C are only representation-level:
//! * The dynamic byte buffers (`pc->buf`, `pc->crc_steps`) are `Vec`s. The
//!   allocation-failure branches of `av_fast_realloc` are unreachable in
//!   Rust; their fallbacks are still mirrored by the bounds checks.
//! * Buffer slicing is clamped so malformed input can never panic (C trusts
//!   its input buffer to contain the candidate frame).
//!
//! Limits: the parser only ports parsing; AC-4 decoding itself does not exist
//! in FFmpeg 9.1 (`ac4` is encode/parse only).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_lossless
)]

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_codec_core::avcodec::AVCodecContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_AC4;
use rustmpeg_codec_core::parser::{
    ff_fetch_timestamp, AVCodecParserContext, ParserImpl, PARSER_FLAG_COMPLETE_FRAMES,
    AV_PARSER_PTS_NB,
};
use rustmpeg_util::crc::{av_crc, av_crc_get_table, AvCrcId};
use rustmpeg_util::frame::picture_type;
use rustmpeg_util::{AVERROR_INVALIDDATA, AVPacket};

/// Frame duration in units of 1/5 sample, indexed by frame_rate_index.
const FRAME_DURATION_X5: [u16; 14] = [
    10010, 10000, 9600, 8008, 8000, 5005, 5000, 4800, 4004, 4000, 2400, 2002, 2000, 10240,
];

/// Distance in the stream between the stored prefix CRCs.
const CRC_STEP: i32 = 256;
/// A sync frame is at most 7 + 0xffffff + 2 bytes.
const CRC_ZERO_POWERS: usize = 25;
/// `AV_INPUT_BUFFER_PADDING_SIZE` (`libavcodec/defs.h`).
const AV_INPUT_BUFFER_PADDING_SIZE: usize = 64;

/// `AC4Packet`.
#[derive(Debug, Clone, Copy, Default)]
struct Ac4Packet {
    offset: i64,
    end: i64,
    pts: i64,
    dts: i64,
    pos: i64,
}

/// `AC4TOC`.
#[derive(Debug, Clone, Copy, Default)]
struct Ac4Toc {
    sample_rate: i32,
    frame_rate_index: i32,
    iframe: i32,
    sequence_counter: i32,
}

/// `AC4ParseContext` as `ac4_parser.c`'s parser private state.
#[derive(Debug)]
pub struct Ac4Parser {
    buf: Vec<u8>,
    buf_alloc_size: u32,
    buf_len: i32,
    buf_pos: i32,
    buf_out: i32,
    next_phase: i32,
    version_offset: i32,
    version_done: i32,

    /// The packet containing the current candidate.
    pkt: Ac4Packet,

    /// `crc_steps[i]` is the CRC of the stream up to `crc_origin + i*CRC_STEP`.
    crc_steps: Vec<u16>,
    crc_steps_size: u32,
    crc_nb_steps: i32,
    crc_origin: i64,
    /// The linear map appending `2^k` zero bytes to a CRC, column by column.
    crc_zeros: [[u16; 16]; CRC_ZERO_POWERS],
}

impl Default for Ac4Parser {
    fn default() -> Self {
        Self::new()
    }
}

impl Ac4Parser {
    #[must_use]
    pub fn new() -> Self {
        Self {
            buf: Vec::new(),
            buf_alloc_size: 0,
            buf_len: 0,
            buf_pos: 0,
            buf_out: 0,
            next_phase: 0,
            version_offset: 0,
            version_done: 0,
            pkt: Ac4Packet::default(),
            crc_steps: Vec::new(),
            crc_steps_size: 0,
            crc_nb_steps: 0,
            crc_origin: 0,
            crc_zeros: [[0; 16]; CRC_ZERO_POWERS],
        }
    }

    /// `parse_toc()`: parse `ac4_toc()` up to `b_iframe_global`.
    ///
    /// Returns 1 on success, 0 if the TOC is truncated, -1 for reserved
    /// values.
    fn parse_toc(&mut self, toc: &mut Ac4Toc, buf: &[u8], size: i32) -> i32 {
        if size <= 0 {
            return 0;
        }
        let mut gb = GetBitContext::init_get_bits(buf);

        if self.version_done != 0 {
            gb.skip_bits_long(self.version_offset);
        } else {
            if gb.get_bits(2) == 3 {
                // bitstream_version
                if self.version_offset != 0 {
                    gb.skip_bits_long(self.version_offset - 2);
                }
                loop {
                    if gb.bits_left() < 3 {
                        self.version_offset = gb.get_bits_count();
                        return 0;
                    }
                    gb.skip_bits(2);
                    if gb.get_bits1() == 0 {
                        break;
                    }
                }
            }
            self.version_offset = gb.get_bits_count();
            self.version_done = 1;
        }

        toc.sequence_counter = gb.get_bits(10) as i32;
        if gb.get_bits1() != 0 {
            // b_wait_frames
            if gb.get_bits(3) != 0 {
                // wait_frames
                gb.skip_bits(2);
            }
        }

        let fs_index = gb.get_bits1() as i32;
        toc.frame_rate_index = gb.get_bits(4) as i32;
        toc.iframe = gb.get_bits1() as i32; // b_iframe_global

        if gb.bits_left() < 0 {
            return 0;
        }
        if toc.frame_rate_index >= FRAME_DURATION_X5.len() as i32
            || (fs_index == 0 && toc.frame_rate_index != 13)
        {
            return -1;
        }

        toc.sample_rate = if fs_index != 0 { 48000 } else { 44100 };
        1
    }

    /// `crc_apply()`.
    fn crc_apply(map: &[u16; 16], mut crc: u32) -> u32 {
        let mut ret = 0u32;
        let mut i = 0usize;
        while crc != 0 && i < map.len() {
            if crc & 1 != 0 {
                ret ^= u32::from(map[i]);
            }
            crc >>= 1;
            i += 1;
        }
        ret
    }

    /// `crc_append_zeros()`.
    fn crc_append_zeros(&mut self, crc: u32, mut len: i32) -> u32 {
        let table = av_crc_get_table(AvCrcId::Crc16Ansi).expect("crc16 ansi table");
        let mut crc = crc;
        if self.crc_zeros[0][0] == 0 {
            let zero = [0u8; 1];
            for i in 0..16 {
                self.crc_zeros[0][i] = av_crc(table, 1u32 << i, &zero) as u16;
            }
            for k in 1..CRC_ZERO_POWERS {
                for i in 0..16 {
                    let prev = self.crc_zeros[k - 1];
                    self.crc_zeros[k][i] =
                        Self::crc_apply(&prev, u32::from(prev[i])) as u16;
                }
            }
        }
        let mut k = 0usize;
        while len != 0 {
            if len & 1 != 0 {
                crc = Self::crc_apply(&self.crc_zeros[k], crc);
            }
            len >>= 1;
            k += 1;
        }
        crc
    }

    /// `crc_range()`: CRC of `size` bytes at stream offset `start`, where
    /// `data` starts at stream offset `data_pos`.
    fn crc_range(&mut self, data: &[u8], data_pos: i64, start: i64, size: i32) -> u32 {
        let table = av_crc_get_table(AvCrcId::Crc16Ansi).expect("crc16 ansi table");
        let end = start + i64::from(size);
        fn slice<'a>(data: &'a [u8], data_pos: i64, a: i64, b: i64) -> &'a [u8] {
            let rel = |off: i64| -> usize {
                let d = off - data_pos;
                if d < 0 {
                    0
                } else {
                    d as usize
                }
            };
            let s = rel(a).min(data.len());
            let e = rel(b).min(data.len()).max(s);
            &data[s..e]
        }

        // the stored prefixes must not start after start, and their last one
        // must be readable to extend them
        if self.crc_nb_steps == 0
            || start < self.crc_origin
            || self.crc_origin + i64::from(self.crc_nb_steps - 1) * i64::from(CRC_STEP) < data_pos
        {
            self.crc_steps.resize(1, 0);
            self.crc_steps[0] = 0;
            self.crc_nb_steps = 1;
            self.crc_origin = start;
        }

        // drop the prefixes before start, at most as many as are kept
        let mut first = ((start - self.crc_origin) / i64::from(CRC_STEP))
            .min(i64::from(self.crc_nb_steps - 1)) as i32;
        if first != 0 && first >= self.crc_nb_steps - first {
            self.crc_nb_steps -= first;
            let f = first as usize;
            let n = self.crc_nb_steps as usize;
            self.crc_steps.copy_within(f..f + n, 0);
            self.crc_origin += i64::from(first) * i64::from(CRC_STEP);
        }

        first = ((start - self.crc_origin + i64::from(CRC_STEP) - 1) / i64::from(CRC_STEP))
            as i32;
        let last = ((end - self.crc_origin) / i64::from(CRC_STEP)) as i32;
        if first >= last {
            return av_crc(table, 0, slice(data, data_pos, start, start + i64::from(size)));
        }
        if last >= self.crc_nb_steps {
            if self.crc_steps.len() <= last as usize {
                self.crc_steps.resize(last as usize + 1, 0);
            }
            for i in self.crc_nb_steps..=last {
                let off = self.crc_origin
                    + i64::from(i - 1) * i64::from(CRC_STEP);
                let bytes = slice(data, data_pos, off, off + i64::from(CRC_STEP));
                let prev = self.crc_steps[(i - 1) as usize];
                let crc = if bytes.len() == CRC_STEP as usize {
                    av_crc(table, u32::from(prev), bytes)
                } else {
                    u32::from(prev)
                };
                self.crc_steps[i as usize] = crc as u16;
            }
            self.crc_nb_steps = last + 1;
        }

        let mid_start = self.crc_origin + i64::from(first) * i64::from(CRC_STEP);
        let mid_end = self.crc_origin + i64::from(last) * i64::from(CRC_STEP);
        let mut crc = av_crc(table, 0, slice(data, data_pos, start, mid_start));
        let zeros_len = (mid_end - mid_start) as i32;
        crc = self.crc_append_zeros(
            crc ^ u32::from(self.crc_steps[first as usize]),
            zeros_len,
        ) ^ u32::from(self.crc_steps[last as usize]);
        av_crc(table, crc, slice(data, data_pos, mid_end, end))
    }

    /// `check_frame()`: returns the sync frame size, 0 if more data is needed,
    /// -1 if `buf` does not start with a valid sync frame.
    #[allow(clippy::too_many_arguments)]
    fn check_frame(
        &mut self,
        buf: &[u8],
        pos: i64,
        size: i32,
        header_size: &mut i32,
        payload_size: &mut i32,
        toc: &mut Ac4Toc,
    ) -> i32 {
        if size < 2 || buf.len() < 2 {
            return 0;
        }
        if buf[0] != 0xac || (buf[1] != 0x40 && buf[1] != 0x41) {
            return -1;
        }
        if size < 4 || buf.len() < 4 {
            return 0;
        }

        *header_size = 4;
        *payload_size = i32::from(u16::from_be_bytes([buf[2], buf[3]]));
        if *payload_size == 0xffff {
            *header_size = 7;
            if size < 7 || buf.len() < 7 {
                return 0;
            }
            *payload_size = i32::from(buf[4]) << 16 | i32::from(buf[5]) << 8 | i32::from(buf[6]);
        }
        if *payload_size == 0 {
            return -1;
        }

        let frame_size = *header_size + *payload_size + if buf[1] == 0x41 { 2 } else { 0 };
        let toc_len = size.min(*header_size + *payload_size) - *header_size;
        let toc_start = *header_size as usize;
        let toc_bytes = buf
            .get(toc_start..)
            .and_then(|b| b.get(..toc_len.max(0) as usize))
            .unwrap_or(&[]);
        let ret = self.parse_toc(toc, toc_bytes, toc_len);
        if ret < 0 {
            return -1;
        }
        if size < frame_size {
            return 0;
        }
        // a complete raw frame always contains a complete TOC
        if ret == 0 {
            return -1;
        }
        // the CRC covers frame_size() and raw_ac4_frame()
        if buf[1] == 0x41 && self.crc_range(buf, pos, pos + 2, frame_size - 2) != 0 {
            return -1;
        }

        frame_size
    }

    /// `frame_bytes_needed()`: number of bytes needed before `check_frame`
    /// can decide.
    fn frame_bytes_needed(buf: &[u8]) -> i32 {
        let size = buf.len();
        if size < 4 {
            return 4;
        }
        let crc_size = if buf[1] == 0x41 { 2 } else { 0 };
        let payload = i32::from(u16::from_be_bytes([buf[2], buf[3]]));
        if payload != 0xffff {
            return 4 + payload + crc_size;
        }
        if size < 7 {
            return 7;
        }
        let payload24 = i32::from(buf[4]) << 16 | i32::from(buf[5]) << 8 | i32::from(buf[6]);
        7 + payload24 + crc_size
    }

    /// `set_frame_info()`.
    fn set_frame_info(&mut self, s: &mut AVCodecParserContext, avctx: &mut AVCodecContext, toc: &Ac4Toc) {
        let phase = if toc.sequence_counter != 0 {
            toc.sequence_counter % 5
        } else {
            self.next_phase
        };
        let duration = i32::from(FRAME_DURATION_X5[toc.frame_rate_index as usize]);
        s.key_frame = toc.iframe;
        s.duration = (phase + 1) * duration / 5 - phase * duration / 5;
        self.next_phase = (phase + 1) % 5;
        avctx.set_sample_rate(toc.sample_rate);
    }

    /// `set_frame_start()`.
    fn set_frame_start(&mut self, s: &mut AVCodecParserContext, off: i32) {
        let start = s.cur_offset + i64::from(off);
        let first = s.frame_offset == 0 && s.next_frame_offset == 0;
        let mut found = false;

        for i in 0..AV_PARSER_PTS_NB {
            if start >= s.cur_frame_offset[i]
                && s.cur_frame_end[i] != 0
                && (s.frame_offset < s.cur_frame_offset[i] || first)
            {
                found = true;
                if start < s.cur_frame_end[i] {
                    self.pkt = Ac4Packet {
                        offset: s.cur_frame_offset[i],
                        end: s.cur_frame_end[i],
                        pts: s.cur_frame_pts[i],
                        dts: s.cur_frame_dts[i],
                        pos: s.cur_frame_pos[i],
                    };
                }
            }
        }

        ff_fetch_timestamp(s, off, 0, 0);
        if !found
            && start >= self.pkt.offset
            && start < self.pkt.end
            && (s.frame_offset < self.pkt.offset || first)
        {
            s.pts = self.pkt.pts;
            s.dts = self.pkt.dts;
            s.pos = self.pkt.pos;
            s.offset = start - self.pkt.offset;
        }
    }

    /// `skip_buffered()`.
    fn skip_buffered(&mut self, size: i32) {
        self.buf_pos += size;
        if self.buf_pos == self.buf_len {
            self.buf_pos = 0;
            self.buf_len = 0;
        }
        self.version_offset = 0;
        self.version_done = 0;
    }
}

impl ParserImpl for Ac4Parser {
    #[allow(clippy::too_many_lines)]
    fn parse(
        &mut self,
        s: &mut AVCodecParserContext,
        avctx: &mut AVCodecContext,
        buf: &[u8],
    ) -> Result<(i32, Option<AVPacket>), i32> {
        let mut header_size = 0i32;
        let mut payload_size = 0i32;
        let mut toc = Ac4Toc::default();
        let mut i = 0i32;
        let buf_size = buf.len() as i32;

        s.key_frame = -1;
        s.pict_type = picture_type::NONE;
        s.duration = 0;

        // container packets may contain raw AC-4 frames without a sync header
        if s.flags & PARSER_FLAG_COMPLETE_FRAMES != 0 {
            self.version_offset = 0;
            self.version_done = 0;
            if self.parse_toc(&mut toc, buf, buf_size) > 0 {
                self.set_frame_info(s, avctx, &toc);
            }
            let pkt = if buf.is_empty() {
                None
            } else {
                Some(AVPacket::new(buf))
            };
            return Ok((buf_size, pkt));
        }

        // drop the frame returned by the previous call, keep the bytes after it
        if self.buf_out != 0 {
            self.skip_buffered(self.buf_out);
            self.buf_out = 0;
            if self.buf_len != 0 {
                let off = self.buf_pos - self.buf_len;
                self.set_frame_start(s, off);
            }
        }

        loop {
            if self.buf_len == 0 {
                if buf_size == 0 {
                    self.buf.clear();
                    self.buf_alloc_size = 0;
                    self.crc_steps.clear();
                    self.crc_steps_size = 0;
                    self.crc_nb_steps = 0;
                    self.next_phase = 0;
                    return Ok((0, None));
                }
                while i < buf_size - 1 {
                    let idx = i as usize;
                    if buf[idx] == 0xac && (buf[idx + 1] == 0x40 || buf[idx + 1] == 0x41) {
                        break;
                    }
                    i += 1;
                }
                if i == buf_size - 1 && buf[i as usize] != 0xac {
                    i += 1;
                }
                if i == buf_size {
                    return Ok((i, None));
                }

                self.version_offset = 0;
                self.version_done = 0;
                let data = &buf[i as usize..];
                let pos = s.cur_offset + i64::from(i);
                let ret = self.check_frame(
                    data,
                    pos,
                    buf_size - i,
                    &mut header_size,
                    &mut payload_size,
                    &mut toc,
                );
                if ret >= 0 {
                    self.set_frame_start(s, i);
                }
                if ret > 0 {
                    // `data` already starts at buf + i.
                    let start = header_size as usize;
                    let end = start + payload_size as usize;
                    let payload = data.get(start..end).unwrap_or(&[]);
                    self.set_frame_info(s, avctx, &toc);
                    s.next_frame_offset = s.cur_offset + i64::from(i);
                    let pkt = if payload.is_empty() {
                        None
                    } else {
                        Some(AVPacket::new(payload))
                    };
                    return Ok((i + ret, pkt));
                }
                if ret < 0 {
                    i += 1;
                    continue;
                }
            } else {
                let size = self.buf_len - self.buf_pos;
                let ret = if buf_size == 0
                    && Self::frame_bytes_needed(
                        self.buf
                            .get(self.buf_pos as usize..self.buf_len as usize)
                            .unwrap_or(&[]),
                    ) > size
                {
                    -1
                } else {
                    let taken = std::mem::take(&mut self.buf);
                    let candidate = taken
                        .get(self.buf_pos as usize..self.buf_len as usize)
                        .unwrap_or(&[]);
                    let pos = s.cur_offset + i64::from(i) - i64::from(size);
                    let ret = self.check_frame(
                        candidate,
                        pos,
                        size,
                        &mut header_size,
                        &mut payload_size,
                        &mut toc,
                    );
                    self.buf = taken;
                    ret
                };
                if ret > 0 {
                    let start = (self.buf_pos + header_size) as usize;
                    let end = start + payload_size as usize;
                    let payload = self.buf.get(start..end).unwrap_or(&[]).to_vec();
                    self.set_frame_info(s, avctx, &toc);
                    s.next_frame_offset = s.cur_offset + i64::from(i) - i64::from(size);
                    self.buf_out = ret;
                    let pkt = if payload.is_empty() {
                        None
                    } else {
                        Some(AVPacket::new(&payload))
                    };
                    return Ok((i, pkt));
                }
                // at the end of the input, an incomplete frame is treated as
                // invalid so that the frames buffered after it are not lost
                if ret < 0 || buf_size == 0 {
                    // false sync word, resume the search in the buffered bytes
                    let mut skip = self.buf_pos + 1;
                    while skip < self.buf_len {
                        let si = skip as usize;
                        let at_sync = self.buf.get(si) == Some(&0xac)
                            && (skip == self.buf_len - 1
                                || self.buf.get(si + 1) == Some(&0x40)
                                || self.buf.get(si + 1) == Some(&0x41));
                        if at_sync {
                            break;
                        }
                        skip += 1;
                    }
                    let advance = skip - self.buf_pos;
                    self.skip_buffered(advance);
                    if self.buf_len != 0 {
                        let off = i - (self.buf_len - self.buf_pos);
                        self.set_frame_start(s, off);
                    }
                    continue;
                }
                if i == buf_size {
                    return Ok((i, None));
                }
            }

            // the sync frame is incomplete, buffer at most up to its end
            {
                let size = self.buf_len - self.buf_pos;
                let need = if size != 0 {
                    Self::frame_bytes_needed(
                        self.buf
                            .get(self.buf_pos as usize..self.buf_len as usize)
                            .unwrap_or(&[]),
                    )
                } else {
                    Self::frame_bytes_needed(buf.get(i as usize..).unwrap_or(&[]))
                };
                let count = (need - size).min(buf_size - i);
                if count <= 0 {
                    // No new data can make progress; avoid an infinite loop.
                    return Ok((buf_size, None));
                }
                if self.buf_pos != 0 && self.buf_pos >= size {
                    let (p, l) = (self.buf_pos as usize, self.buf_len as usize);
                    self.buf.copy_within(p..l, 0);
                    self.buf_len = size;
                    self.buf_pos = 0;
                }
                let new_len = (self.buf_len + count) as usize;
                let need_alloc = new_len + AV_INPUT_BUFFER_PADDING_SIZE;
                if self.buf.len() < need_alloc {
                    self.buf.resize(need_alloc, 0);
                    self.buf_alloc_size = need_alloc as u32;
                }
                let src_start = i as usize;
                let src_end = src_start + count as usize;
                let dst_start = self.buf_len as usize;
                let src = buf.get(src_start..src_end).unwrap_or(&[]);
                self.buf[dst_start..dst_start + src.len()].copy_from_slice(src);
                let zero_start = dst_start + count as usize;
                let zero_end = zero_start + AV_INPUT_BUFFER_PADDING_SIZE;
                if zero_end <= self.buf.len() {
                    for b in &mut self.buf[zero_start..zero_end] {
                        *b = 0;
                    }
                }
                self.buf_len = new_len as i32;
                i += count;
            }
        }
    }

    fn close(&mut self) {
        self.buf.clear();
        self.buf_alloc_size = 0;
        self.crc_steps.clear();
        self.crc_steps_size = 0;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_AC4
    }
}

/// `ff_ac4_parser` codec id list.
pub const AC4_PARSER_CODEC_IDS: [i32; 1] = [AV_CODEC_ID_AC4];

/// Error value returned by `parse_toc` for reserved values (kept public for
/// callers that want to assert the C return code).
pub const AVERROR_AC4_INVALID: i32 = AVERROR_INVALIDDATA;
