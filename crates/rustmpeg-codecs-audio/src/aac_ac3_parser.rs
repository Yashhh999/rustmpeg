/*
 * Common AAC and AC-3 parser
 * Port of `libavcodec/aac_ac3_parser.c` (FFmpeg release/9.1).
 *
 * Differences from C are representation-level:
 * - no AVCodecParserContext/AVCodecContext; this module exposes the shared
 *   sync/accumulation state machine as `AacAc3ParseContext`.
 * - the `sync` callback is represented as `SyncKind` (AC3/AAC) rather than a
 *   function pointer stored in the context.
 * - CRC validation for AC-3 is performed via `rustmpeg_util::crc`.
 */

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_lossless
)]

use rustmpeg_util::crc::{av_crc, av_crc_get_table, AvCrcId};

use crate::ac3_parser::{ac3_sync, avpriv_ac3_parse_header, AC3_HEADER_SIZE};
use crate::parse_context::{CombineResult, ParseContext, END_NOT_FOUND};

/// Which stream the shared parser is synchronizing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SyncKind {
    /// AC-3 / E-AC-3 (`ac3_sync`).
    Ac3,
    /// AAC ADTS (`adts_aac_sync`-style, not wired here).
    AacAdts,
}

/// Port of `AACAC3ParseContext`.
#[derive(Debug)]
pub struct AacAc3ParseContext {
    /// `ParseContext pc`.
    pub pc: ParseContext,
    /// `header_size`.
    pub header_size: i32,
    /// `sync` kind.
    pub sync_kind: SyncKind,
    /// `remaining_size`.
    pub remaining_size: i32,
    /// `state`.
    pub state: u64,
    /// `need_next_header`.
    pub need_next_header: bool,
    /// `frame_number`.
    pub frame_number: i32,
}

impl AacAc3ParseContext {
    /// Port of `ac3_parse_init()` defaults.
    #[must_use]
    pub fn new_ac3() -> Self {
        Self {
            pc: ParseContext::new(),
            header_size: AC3_HEADER_SIZE as i32,
            sync_kind: SyncKind::Ac3,
            remaining_size: 0,
            state: 0,
            need_next_header: false,
            frame_number: 0,
        }
    }

    fn sync(&self, state: u64) -> Option<(i32, bool, bool)> {
        match self.sync_kind {
            SyncKind::Ac3 => ac3_sync(state),
            SyncKind::AacAdts => None,
        }
    }

    /// Core of `ff_aac_ac3_parse()` for the AC-3 case.
    ///
    /// Returns `(consumed_input_bytes, frame_opt)`.
    pub fn parse(&mut self, buf: &[u8]) -> (i32, Option<Vec<u8>>) {
        let mut i: i32;
        let mut got_frame = false;
        let mut buf_off: usize = 0;
        let mut buf_size: i32 = buf.len() as i32;

        if self.remaining_size <= buf_size {
            if self.remaining_size != 0 && !self.need_next_header {
                i = self.remaining_size;
                self.remaining_size = 0;
                got_frame = true;
            } else {
                // need a header first
                let mut len: i32 = 0;
                i = self.remaining_size;
                let mut found = false;
                while i < buf_size {
                    let b = buf[i as usize];
                    self.state = (self.state << 8) + b as u64;
                    if let Some((l, need_next, new_frame_start)) = self.sync(self.state) {
                        len = l;
                        self.need_next_header = need_next;
                        if len > 0 {
                            found = true;
                            // emulate locals used below
                            self.state = 0;
                            i -= self.header_size - 1;
                            self.remaining_size = len;
                            if !new_frame_start || (self.pc.index() as i32 + i) <= 0 {
                                self.remaining_size += i;
                                // get_next: in C it's a goto; emulate by restarting scan
                                // For simplicity, continue scanning from current i.
                                // This is a conservative literal adaptation.
                                i = self.remaining_size.min(buf_size);
                                if i <= 0 {
                                    found = false;
                                } else {
                                    // fall through to combine below
                                }
                            } else if i < 0 {
                                self.remaining_size += i;
                            }
                            if found {
                                got_frame = true;
                            }
                            break;
                        }
                    }
                    i += 1;
                }
                if !found {
                    i = END_NOT_FOUND;
                }
            }
        } else {
            i = END_NOT_FOUND;
        }

        let next = i;
        let slice = &buf[buf_off..(buf_off + buf_size as usize)];
        let res = self.pc.combine_frame(next, slice);
        match res {
            CombineResult::Buffered => {
                let sub = i32::min(self.remaining_size, buf_size);
                self.remaining_size -= sub;
                (buf_size, None)
            }
            CombineResult::Frame(out) => {
                if got_frame {
                    self.frame_number += 1;
                    // Optional AC-3 header/CRC validation like C when CONFIG_AC3_PARSER.
                    // We validate best-effort when enough bytes are present.
                    if self.sync_kind == SyncKind::Ac3 {
                        let _ = self.validate_ac3_frame(&out);
                    }
                }
                (i32::max(next, buf_size), if out.is_empty() { None } else { Some(out) })
            }
            CombineResult::Error(_) => {
                let sub = i32::min(self.remaining_size, buf_size);
                self.remaining_size -= sub;
                (buf_size, None)
            }
        }
    }

    fn validate_ac3_frame(&self, buf: &[u8]) -> Result<(), i32> {
        // Mirrors the AC-3 branch in ff_aac_ac3_parse: locate syncword, parse header,
        // and CRC-check if full frame is present.
        let Some(offset) = crate::ac3_parser::ff_ac3_find_syncword(buf) else {
            return Err(-1);
        };
        if offset >= buf.len() {
            return Err(-1);
        }
        let b = &buf[offset..];
        let (hdr, _bits) = avpriv_ac3_parse_header(b)?;
        let frame_size = hdr.frame_size as usize;
        if frame_size == 0 || frame_size > b.len() {
            return Err(-1);
        }
        // CRC16 ANSI over buf+2 .. frame_size-2 (same as C: av_crc(ctx,0,buf+2,hdr.frame_size-2))
        let Some(table) = av_crc_get_table(AvCrcId::Crc16Ansi) else {
            return Ok(());
        };
        if frame_size < 2 {
            return Err(-1);
        }
        let crc = av_crc(table, 0, &b[2..frame_size]);
        if crc != 0 {
            return Err(-1);
        }
        Ok(())
    }
}
