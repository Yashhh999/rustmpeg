//! `libavcodec/dvbsub_parser.c` - DVB subtitle parser.
//!
//! Reassembles DVB subtitle segments (`0x20 0x00` PES header, then
//! `0x0f`-tagged segments terminated by `0xff`) into complete packets. The C
//! code keeps a 64 KiB accumulation buffer and rescans it from the start on
//! every call; both the rescans and the `packet_start` bookkeeping are
//! reproduced literally.
//!
//! Timestamp handling is part of the parser state: a packet is only started
//! when `pts != last_pts && pts != AV_NOPTS_VALUE`; at the end of a call
//! `pts` falls back to `last_pts` when it is `AV_NOPTS_VALUE`.

use rustmpeg_util::AV_NOPTS_VALUE;

/// `PARSE_BUF_SIZE` (`libavcodec/dvbsub_parser.c`).
pub const PARSE_BUF_SIZE: usize = 65536;

/// What the C parser stored through `*poutbuf` / `*poutbuf_size`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DvbSubParserOutput {
    /// `*poutbuf = buf, *poutbuf_size = buf_size`: the caller's buffer is
    /// passed through unchanged.
    Input,
    /// `*poutbuf = pc->packet_buf, *poutbuf_size = out_size`.
    Packet(Vec<u8>),
}

/// `DVBSubParseContext` (`libavcodec/dvbsub_parser.c`) plus the
/// `AVCodecParserContext` fields the parser reads or writes.
#[derive(Debug)]
pub struct DvbSubParseContext {
    pub packet_start: i32,
    pub packet_index: i32,
    pub in_packet: i32,
    packet_buf: [u8; PARSE_BUF_SIZE],
    /// `AVCodecParserContext::pts`.
    pub pts: i64,
    /// `AVCodecParserContext::last_pts`.
    pub last_pts: i64,
    /// `AVCodecParserContext::fetch_timestamp` (only ever set to 1 here).
    pub fetch_timestamp: i32,
}

impl Default for DvbSubParseContext {
    fn default() -> Self {
        Self::new()
    }
}

impl DvbSubParseContext {
    #[must_use]
    pub fn new() -> Self {
        Self {
            packet_start: 0,
            packet_index: 0,
            in_packet: 0,
            packet_buf: [0; PARSE_BUF_SIZE],
            pts: AV_NOPTS_VALUE,
            last_pts: AV_NOPTS_VALUE,
            fetch_timestamp: 0,
        }
    }

    /// `dvbsub_parse()`.
    ///
    /// Returns the output selector and the function's return value (always
    /// `buf.len()`, the number of consumed bytes).
    pub fn parse(&mut self, buf: &[u8]) -> (DvbSubParserOutput, usize) {
        // The C API takes an `int` size; a longer slice cannot be expressed.
        let Ok(buf_size) = i32::try_from(buf.len()) else {
            return (DvbSubParserOutput::Input, buf.len());
        };
        let mut buf_pos = 0usize;
        let mut out_size = 0usize;

        self.fetch_timestamp = 1;

        if self.last_pts != self.pts && self.pts != AV_NOPTS_VALUE {
            // Start of a new packet.
            self.packet_start = 0;
            self.packet_index = 0;
            if buf.len() < 2 || buf[0] != 0x20 || buf[1] != 0x00 {
                return (DvbSubParserOutput::Input, buf.len());
            }
            buf_pos = 2;
            self.in_packet = 1;
        } else if self.packet_start != 0 {
            if self.packet_index != self.packet_start {
                let start = self.packet_start as usize;
                let end = self.packet_index as usize;
                self.packet_buf.copy_within(start..end, 0);
                self.packet_index -= self.packet_start;
                self.packet_start = 0;
            } else {
                self.packet_start = 0;
                self.packet_index = 0;
            }
        }

        // buf_size - buf_pos can exceed the buffer only when in_packet is
        // set; the C comparison is signed int arithmetic.
        if (buf_size - buf_pos as i32) > PARSE_BUF_SIZE as i32 - self.packet_index {
            return (DvbSubParserOutput::Input, buf.len());
        }

        // If not currently in a packet, pass data.
        if self.in_packet == 0 {
            return (DvbSubParserOutput::Input, buf.len());
        }

        let n = buf.len() - buf_pos;
        let start = self.packet_index as usize;
        self.packet_buf[start..start + n].copy_from_slice(&buf[buf_pos..]);
        self.packet_index += n as i32;

        let mut p = 0usize;
        let p_end = self.packet_index as usize;

        while p < p_end {
            if self.packet_buf[p] == 0x0f {
                if p_end - p >= 6 {
                    let len = i32::from(u16::from_be_bytes([
                        self.packet_buf[p + 4],
                        self.packet_buf[p + 5],
                    ]));
                    if len as usize + 6 <= p_end - p {
                        out_size += len as usize + 6;
                        p += len as usize + 6;
                    } else {
                        break;
                    }
                } else {
                    break;
                }
            } else if self.packet_buf[p] == 0xff {
                // Junk at end of packet.
                self.packet_index = p as i32;
                self.in_packet = 0;
                break;
            } else {
                // Junk in packet.
                self.packet_index = p as i32;
                self.in_packet = 0;
                break;
            }
        }

        let out = if out_size > 0 {
            self.packet_start = out_size as i32;
            DvbSubParserOutput::Packet(self.packet_buf[..out_size].to_vec())
        } else {
            DvbSubParserOutput::Input
        };

        if self.pts == AV_NOPTS_VALUE {
            self.pts = self.last_pts;
        }

        (out, buf.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn passes_through_until_packet_start() {
        let mut pc = DvbSubParseContext::new();
        assert_eq!(
            pc.parse(&[0x20, 0x00, 0x0f, 0, 0, 0, 0, 0xff]),
            (DvbSubParserOutput::Input, 8)
        );
        assert_eq!(pc.in_packet, 0);
    }

    #[test]
    fn starts_packet_on_pts_change() {
        let mut pc = DvbSubParseContext::new();
        pc.pts = 1;
        pc.last_pts = 0;
        let (out, _) = pc.parse(&[0x20, 0x00, 0x0f, 1, 2, 0, 0, 0x00]);
        assert_eq!(out, DvbSubParserOutput::Packet(vec![0x0f, 1, 2, 0, 0, 0]));
        // No 0xff terminator yet: the packet stays open.
        assert_eq!(pc.in_packet, 1);
        assert_eq!(pc.packet_index, 6);
        assert_eq!(pc.packet_start, 6);
    }

    #[test]
    fn nopts_pts_is_kept_on_early_return() {
        // The pass-through return happens before the pts fallback at the end
        // of dvbsub_parse, so pts stays AV_NOPTS_VALUE.
        let mut pc = DvbSubParseContext::new();
        pc.last_pts = 7;
        let _ = pc.parse(&[0x20, 0x00, 0xff]);
        assert_eq!(pc.pts, AV_NOPTS_VALUE);
        // Once a packet is being accumulated the fallback runs.
        pc.in_packet = 1;
        let _ = pc.parse(&[0x20, 0x00, 0xff]);
        assert_eq!(pc.pts, 7);
    }
}
