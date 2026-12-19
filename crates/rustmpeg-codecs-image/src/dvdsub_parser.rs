//! `libavcodec/dvdsub_parser.c` - DVD subtitle parser.
//!
//! The parser reassembles the sub-picture packets of a DVD subtitle stream:
//! the first two bytes are a big-endian packet length; for HD-DVD a zero
//! length means the real 32-bit length follows at offset 2. Chunks are
//! accumulated until the declared length is reached, then the whole packet
//! is handed to the decoder.
//!
//! Ported literally from the C, including the output conventions:
//! * the input buffer is passed through (`*poutbuf = buf`) while no packet
//!   is complete - and also for the "too small" and "invalid length" early
//!   returns;
//! * an oversized chunk resets `packet_index` and falls through to a NULL
//!   output;
//! * `packet` stays allocated after a packet is emitted (C frees it on the
//!   next packet header only).

use crate::parse_context::AV_INPUT_BUFFER_PADDING_SIZE;

/// What the C parser stored through `*poutbuf` / `*poutbuf_size`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DvdSubParserOutput {
    /// `*poutbuf = buf, *poutbuf_size = buf_size`: the caller's buffer is
    /// passed through unchanged.
    Input,
    /// `*poutbuf = pc->packet, *poutbuf_size = pc->packet_len` (the size may
    /// be zero for an empty HD-DVD packet, but the pointer is not NULL).
    Packet(Vec<u8>),
    /// `*poutbuf = NULL, *poutbuf_size = 0`.
    None,
}

/// `DVDSubParseContext` (`libavcodec/dvdsub_parser.c`).
#[derive(Debug, Default)]
pub struct DvdSubParseContext {
    packet: Option<Vec<u8>>,
    packet_len: i32,
    packet_index: i32,
}

impl DvdSubParseContext {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `dvdsub_parse()`.
    ///
    /// Returns the output selector and the function's return value (always
    /// `buf.len()`, the number of consumed bytes).
    pub fn parse(&mut self, buf: &[u8]) -> (DvdSubParserOutput, usize) {
        // The C API takes an `int` size; a longer slice cannot be expressed.
        let Ok(buf_size) = i32::try_from(buf.len()) else {
            return (DvdSubParserOutput::Input, buf.len());
        };
        let mut out = DvdSubParserOutput::Input;

        if self.packet_index == 0 {
            let rb16 = |b: &[u8]| i32::from(u16::from_be_bytes([b[0], b[1]]));
            if buf.len() < 2 || (buf.len() >= 2 && rb16(buf) == 0 && buf.len() < 6) {
                return (out, buf.len());
            }
            let packet_len = if rb16(buf) == 0 {
                // HD-DVD subpicture packet: 32-bit length at offset 2.
                if buf.len() < 6 {
                    return (out, buf.len());
                }
                i32::from_be_bytes([buf[2], buf[3], buf[4], buf[5]])
            } else {
                rb16(buf)
            };
            self.packet_len = packet_len;
            // av_freep + av_malloc(packet_len + padding); the unsigned
            // comparison also rejects a negative (wrapped) 32-bit length.
            if (self.packet_len as u32) > i32::MAX as u32 - AV_INPUT_BUFFER_PADDING_SIZE as u32 {
                return (out, buf.len());
            }
            self.packet = None;
            let cap = self.packet_len as usize + AV_INPUT_BUFFER_PADDING_SIZE;
            // av_malloc() only reserves; the C buffer is uninitialised.
            // Keeping the Vec empty and growing it on demand is the exact
            // same observable state while avoiding a multi-GB zero fill for
            // a malformed declared length.
            let mut v = Vec::new();
            if v.try_reserve_exact(cap).is_ok() {
                self.packet = Some(v);
            }
        }
        if let Some(packet) = self.packet.as_mut() {
            if buf_size <= self.packet_len.wrapping_sub(self.packet_index) {
                let start = self.packet_index as usize;
                let n = buf.len();
                if packet.len() < start + n {
                    packet.resize(start + n, 0);
                }
                packet[start..start + n].copy_from_slice(buf);
                self.packet_index = self.packet_index.wrapping_add(buf_size);
                if self.packet_index >= self.packet_len {
                    let len = self.packet_len as usize;
                    out = DvdSubParserOutput::Packet(packet[..len].to_vec());
                    self.packet_index = 0;
                    return (out, buf.len());
                }
            } else {
                // Erroneous size.
                self.packet_index = 0;
            }
        }
        out = DvdSubParserOutput::None;
        (out, buf.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reassembles_split_packet() {
        let mut pc = DvdSubParseContext::new();
        assert_eq!(pc.parse(&[0, 4, 1]), (DvdSubParserOutput::None, 3));
        assert_eq!(
            pc.parse(&[2]),
            (DvdSubParserOutput::Packet(vec![0, 4, 1, 2]), 1)
        );
        // A following packet starts from a fresh header; the declared length
        // includes the two header bytes.
        assert_eq!(
            pc.parse(&[0, 2]),
            (DvdSubParserOutput::Packet(vec![0, 2]), 2)
        );
    }

    #[test]
    fn short_input_passes_through() {
        let mut pc = DvdSubParseContext::new();
        assert_eq!(pc.parse(&[0]), (DvdSubParserOutput::Input, 1));
    }

    #[test]
    fn oversized_chunk_resets() {
        let mut pc = DvdSubParseContext::new();
        assert_eq!(pc.parse(&[0, 2, 7]), (DvdSubParserOutput::None, 3));
        assert_eq!(pc.parse(&[7, 8, 9]), (DvdSubParserOutput::None, 3));
    }
}
