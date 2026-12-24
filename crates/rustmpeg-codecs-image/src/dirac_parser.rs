//! `libavcodec/dirac_parser.c` - Dirac/VC-2 bitstream parser.
//!
//! Literal port of the upstream parser:
//! * `find_frame_end()` scans for the `BBCD` parse-info prefix and returns the
//!   offset of the end of the next parse-info header (or -1 when more data is
//!   needed).
//! * `unpack_parse_unit()` decodes one 13-byte parse-info unit and validates
//!   its parse code and offsets.
//! * `dirac_combine_frame()` buffers/assembles parse units and emits one
//!   complete Dirac data unit once a picture parse unit is found. It also
//!   updates the parser timestamps / picture type from the picture number.
//! * `dirac_parse()` is the entry point mirroring the C function: the output
//!   selector is either the caller's buffer (`Input`), the internal buffer
//!   (`Buffer`) or none.
//!
//! Traps preserved from C:
//! * `find_frame_end()` enters its scanning loop at the same index where the
//!   first `BBCD` prefix ended, after setting `state = -1`, so that byte is
//!   fed twice.
//! * When an invalid parse unit is found after a candidate frame end,
//!   `dirac_combine_frame()` returns -1 after setting `*buf_size = next - 9`,
//!   and `dirac_parse()` returns that modified `buf_size`, not the original
//!   input size.
//! * The `overread_index` fast path reads `pc->buffer[4]` even when the
//!   remaining buffered data is shorter than five bytes (the C buffer has
//!   padding; the port reads 0 past the allocation).

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_DIRAC;
use rustmpeg_codec_core::traits::Parser;
use rustmpeg_util::{AVPacket, AV_NOPTS_VALUE};

/// `DIRAC_PARSE_INFO_PREFIX` (`0x42424344`, "BBCD").
pub const DIRAC_PARSE_INFO_PREFIX: u32 = 0x4242_4344;

/// `AV_PICTURE_TYPE_I`.
pub const AV_PICTURE_TYPE_I: i32 = 1;
/// `AV_PICTURE_TYPE_B`.
pub const AV_PICTURE_TYPE_B: i32 = 3;

/// `PARSER_FLAG_COMPLETE_FRAMES`.
pub const PARSER_FLAG_COMPLETE_FRAMES: i32 = 0x0001;

/// Valid parse unit types (`valid_pu_types[]`).
const VALID_PU_TYPES: [u8; 17] = [
    0x00, 0x10, 0x20, 0x30, 0x08, 0x48, 0xC8, 0xE8, 0x0A, 0x0C, 0x0D, 0x0E, 0x4C, 0x09, 0xCC, 0x88,
    0xCB,
];

/// What the C parser stored through `*poutbuf` / `*poutbuf_size`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DiracParserOutput {
    /// `*poutbuf = NULL, *poutbuf_size = 0`.
    None,
    /// `*poutbuf = buf, *poutbuf_size = buf_size` (only with
    /// `PARSER_FLAG_COMPLETE_FRAMES`).
    Input,
    /// `*poutbuf = pc->dirac_unit` (or `pc->buffer` for the overread fast
    /// path), `*poutbuf_size = size`.
    Buffer(Vec<u8>),
}

/// `DiracParseContext` (`priv_data` of `ff_dirac_parser`) plus the parser
/// context fields the C code reads/writes.
#[derive(Debug)]
pub struct DiracParser {
    // DiracParseContext
    pub state: u32,
    pub is_synced: i32,
    pub sync_offset: i32,
    pub header_bytes_needed: i32,
    pub overread_index: i32,
    pub index: i32,
    /// `pc->buffer` (allocated lazily, like `av_fast_realloc`).
    pub buffer: Vec<u8>,
    pub dirac_unit_size: i32,
    /// Offset of `pc->dirac_unit` inside `buffer`.
    dirac_unit_pos: i32,

    // AVCodecParserContext fields used by dirac_parser.c
    pub flags: i32,
    pub pts: i64,
    pub dts: i64,
    pub last_pts: i64,
    pub last_dts: i64,
    pub pict_type: i32,
    /// `AVCodecContext.has_b_frames` (mutated by the parser).
    pub has_b_frames: i32,
}

impl Default for DiracParser {
    fn default() -> Self {
        Self::new()
    }
}

impl DiracParser {
    /// Fresh parser state: `av_parser_init()` zeroes the context and sets
    /// `pict_type = AV_PICTURE_TYPE_I`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            state: 0,
            is_synced: 0,
            sync_offset: 0,
            header_bytes_needed: 0,
            overread_index: 0,
            index: 0,
            buffer: Vec::new(),
            dirac_unit_size: 0,
            dirac_unit_pos: 0,
            flags: 0,
            pts: 0,
            dts: 0,
            last_pts: 0,
            last_dts: 0,
            pict_type: AV_PICTURE_TYPE_I,
            has_b_frames: 0,
        }
    }

    /// Set `PARSER_FLAG_COMPLETE_FRAMES`.
    pub fn set_complete_frames(&mut self, complete: bool) {
        if complete {
            self.flags |= PARSER_FLAG_COMPLETE_FRAMES;
        } else {
            self.flags &= !PARSER_FLAG_COMPLETE_FRAMES;
        }
    }

    fn ensure_buffer(&mut self, len: usize) {
        if self.buffer.len() < len {
            self.buffer.resize(len, 0);
        }
    }

    fn buffer_at(&self, pos: i32) -> u8 {
        if pos < 0 {
            0
        } else {
            self.buffer.get(pos as usize).copied().unwrap_or(0)
        }
    }

    fn rb32_buffer(&self, pos: i32) -> i32 {
        let b = |o: i32| u32::from(self.buffer_at(pos + o));
        ((b(0) << 24) | (b(1) << 16) | (b(2) << 8) | b(3)) as i32
    }

    /// `find_frame_end()`.
    fn find_frame_end(&mut self, buf: &[u8]) -> i32 {
        let buf_size = buf.len() as i32;
        let mut state = self.state;
        let mut i: i32 = 0;

        if self.is_synced == 0 {
            while i < buf_size {
                state = (state << 8) | u32::from(buf[i as usize]);
                if state == DIRAC_PARSE_INFO_PREFIX {
                    state = u32::MAX; // state = -1
                    self.is_synced = 1;
                    self.header_bytes_needed = 9;
                    self.sync_offset = i;
                    break;
                }
                i += 1;
            }
        }

        if self.is_synced != 0 {
            self.sync_offset = 0;
            while i < buf_size {
                if state == DIRAC_PARSE_INFO_PREFIX {
                    if (buf_size - i) >= self.header_bytes_needed {
                        self.state = u32::MAX;
                        return i + self.header_bytes_needed;
                    } else {
                        self.header_bytes_needed = 9 - (buf_size - i);
                        break;
                    }
                } else {
                    state = (state << 8) | u32::from(buf[i as usize]);
                }
                i += 1;
            }
        }
        self.state = state;
        -1
    }

    /// `unpack_parse_unit()`: returns `(valid, pu_type, next_pu_offset,
    /// prev_pu_offset)`.
    fn unpack_parse_unit(&self, offset: i32) -> Option<(u8, i32, i32)> {
        if offset < 0 || self.index - 13 < offset {
            return None;
        }
        let pu_type = self.buffer_at(offset + 4);
        let mut next_pu_offset = self.rb32_buffer(offset + 5);
        let prev_pu_offset = self.rb32_buffer(offset + 9);

        if !VALID_PU_TYPES.contains(&pu_type) {
            return None;
        }
        if pu_type == 0x10 && next_pu_offset == 0 {
            next_pu_offset = 13;
        }
        if (next_pu_offset != 0 && next_pu_offset < 13)
            || (prev_pu_offset != 0 && prev_pu_offset < 13)
        {
            return None;
        }
        Some((pu_type, next_pu_offset, prev_pu_offset))
    }

    /// `dirac_combine_frame()`.
    ///
    /// Writes the output selector into `out` only on the success paths, and
    /// updates `buf_size` exactly like the C pointer parameter (including on
    /// the `-1` returns).
    fn dirac_combine_frame(
        &mut self,
        next: i32,
        input: &[u8],
        buf_size: &mut i32,
        out: &mut DiracParserOutput,
    ) -> i32 {
        let parse_timing_info = self.pts == AV_NOPTS_VALUE && self.dts == AV_NOPTS_VALUE;

        if self.overread_index != 0 {
            let oi = self.overread_index;
            let cnt = self.index - oi;
            if cnt > 0 && oi >= 0 {
                let src = oi as usize;
                let end = src.saturating_add(cnt as usize).min(self.buffer.len());
                if src < end {
                    let tmp = self.buffer[src..end].to_vec();
                    self.ensure_buffer(tmp.len());
                    self.buffer[..tmp.len()].copy_from_slice(&tmp);
                }
            }
            self.index -= oi;
            self.overread_index = 0;
            if *buf_size == 0 && self.buffer_at(4) == 0x10 {
                *buf_size = self.index;
                let len = self.index.max(0) as usize;
                self.ensure_buffer(len);
                *out = DiracParserOutput::Buffer(self.buffer[..len].to_vec());
                return 0;
            }
        }

        if next == -1 {
            // Found a possible frame start but not a frame end.
            let n = *buf_size - self.sync_offset;
            if n > 0 {
                let src_start = self.sync_offset.max(0) as usize;
                let src_end = (src_start + n as usize).min(input.len());
                let start = self.index.max(0) as usize;
                self.ensure_buffer(start + (src_end.saturating_sub(src_start)));
                let copy_len = src_end.saturating_sub(src_start);
                self.buffer[start..start + copy_len]
                    .copy_from_slice(&input[src_start..src_end]);
                self.index += copy_len as i32;
            } else {
                self.index += n;
            }
            return -1;
        }

        // Found a possible frame start and a possible frame end.
        if next > 0 {
            let start = self.index.max(0) as usize;
            let copy_len = (next as usize).min(input.len());
            self.ensure_buffer(start + copy_len);
            self.buffer[start..start + copy_len].copy_from_slice(&input[..copy_len]);
            self.index += copy_len as i32;
        }

        // Need to check if we have a valid Parse Unit. C evaluates:
        //   !unpack(&pu1, ...) ||
        //   !unpack(&pu, ...) ||
        //   pu.next_pu_offset != pu1.prev_pu_offset ||
        //   pc->index < pc->dirac_unit_size + 13LL + pu1.prev_pu_offset
        let pu1 = self.unpack_parse_unit(self.index - 13);
        let mut invalid = pu1.is_none();
        let mut pu1_prev = 0i32;
        let mut pu_type = 0u8;
        let mut pu_next = 0i32;
        if let Some((_, _, prev)) = pu1 {
            pu1_prev = prev;
            match self.unpack_parse_unit(self.index - 13 - pu1_prev) {
                None => invalid = true,
                Some((ptype, pnext, _)) => {
                    pu_type = ptype;
                    pu_next = pnext;
                    if pu_next != pu1_prev
                        || (self.index as i64)
                            < (self.dirac_unit_size as i64) + 13i64 + i64::from(pu1_prev)
                    {
                        invalid = true;
                    }
                }
            }
        }
        if invalid {
            self.index -= 9;
            *buf_size = next - 9;
            self.header_bytes_needed = 9;
            return -1;
        }

        let new_pos = self.index - 13 - pu1_prev - self.dirac_unit_size;
        self.dirac_unit_pos = new_pos;
        self.dirac_unit_size += pu_next;

        if (pu_type & 0x08) != 0x08 {
            self.header_bytes_needed = 9;
            *buf_size = next;
            return -1;
        }

        // Get the picture number to set the pts and dts.
        if parse_timing_info && pu1_prev >= 13 {
            let cur_pu = self.index - 13 - pu1_prev;
            let pts = i64::from(self.rb32_buffer(cur_pu + 13));
            if self.last_pts == 0 && self.last_dts == 0 {
                self.dts = pts - 1;
            } else if self.last_dts != AV_NOPTS_VALUE {
                self.dts = self.last_dts + 1;
            }
            self.pts = pts;
            if self.has_b_frames == 0 && (self.buffer_at(cur_pu + 4) & 0x03) != 0 {
                self.has_b_frames = 1;
            }
        }
        if self.has_b_frames != 0 && self.pts == self.dts {
            self.pict_type = AV_PICTURE_TYPE_B;
        }

        // Finally have a complete Dirac data unit.
        let start = self.dirac_unit_pos.max(0) as usize;
        let end = start
            .saturating_add(self.dirac_unit_size.max(0) as usize)
            .min(self.buffer.len());
        let mut data = if start < end {
            self.buffer[start..end].to_vec()
        } else {
            Vec::new()
        };
        if self.dirac_unit_size > 0 && data.len() < self.dirac_unit_size as usize {
            data.resize(self.dirac_unit_size as usize, 0);
        }
        *buf_size = self.dirac_unit_size;
        *out = DiracParserOutput::Buffer(data);

        self.dirac_unit_size = 0;
        self.overread_index = self.index - 13;
        self.header_bytes_needed = 9;
        next
    }

    /// `dirac_parse()` (the `FFCodecParser.parse` callback).
    ///
    /// Returns `(return_value, output)`. The return value is the C function's
    /// return value (bytes consumed, or a negative value in the
    /// [C test](self) only - the parser itself returns non-negative values).
    pub fn parse_buf(&mut self, buf: &[u8]) -> (i32, DiracParserOutput) {
        let buf_size = buf.len().min(i32::MAX as usize) as i32;
        let mut out = DiracParserOutput::None;

        if (self.flags & PARSER_FLAG_COMPLETE_FRAMES) != 0 {
            let next = buf_size;
            out = DiracParserOutput::Input;
            return (next, out);
        }

        let next = self.find_frame_end(buf);
        if self.is_synced == 0 && next == -1 {
            // No frame start found yet. So throw away the entire buffer.
            return (buf_size, out);
        }

        let mut local_size = buf_size;
        let ret = self.dirac_combine_frame(next, buf, &mut local_size, &mut out);
        if ret < 0 {
            return (local_size, DiracParserOutput::None);
        }
        (next, out)
    }
}

impl Parser for DiracParser {
    fn parse(&mut self, data: &[u8]) -> Result<(usize, Option<AVPacket>), i32> {
        let (ret, out) = self.parse_buf(data);
        let consumed = ret.max(0) as usize;
        let pkt = match out {
            DiracParserOutput::None => None,
            DiracParserOutput::Input => {
                if data.is_empty() {
                    None
                } else {
                    Some(AVPacket::new(data))
                }
            }
            DiracParserOutput::Buffer(b) => Some(AVPacket::new(&b)),
        };
        Ok((consumed, pkt))
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_DIRAC
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_input_discards_nothing() {
        let mut p = DiracParser::new();
        let (ret, out) = p.parse_buf(&[]);
        assert_eq!(ret, 0);
        assert_eq!(out, DiracParserOutput::None);
    }

    #[test]
    fn complete_frames_passes_through() {
        let mut p = DiracParser::new();
        p.set_complete_frames(true);
        let (ret, out) = p.parse_buf(&[1, 2, 3, 4]);
        assert_eq!(ret, 4);
        assert_eq!(out, DiracParserOutput::Input);
    }
}
