//! `libavcodec/dvd_nav_parser.c` - DVD navigation block parser.
//!
//! A DVD navigation packet is a 980-byte PCI block (containing the LBA and the
//! start/end presentation timestamps) followed by a 1018-byte DSI block with
//! the same LBA. The parser keeps the PCI until the matching DSI arrives, then
//! emits the concatenation as one packet.
//!
//! Ported literally, including the state resets: any invalid block (and every
//! emitted packet) clears `copied`/`lba`. `pict_type` is set to
//! `AV_PICTURE_TYPE_NONE` and the context time base to 1/90000 on every call.

use rustmpeg_util::AV_NOPTS_VALUE;
use rustmpeg_util::rational::AVRational;

/// `PCI_SIZE`.
pub const PCI_SIZE: usize = 980;
/// `DSI_SIZE`.
pub const DSI_SIZE: usize = 1018;

/// `AV_PICTURE_TYPE_NONE`.
pub const AV_PICTURE_TYPE_NONE: i32 = 0;

/// `DVDNavParseContext` plus the `AVCodecParserContext` and
/// `AVCodecContext` fields the parser writes.
#[derive(Debug)]
pub struct DvdNavParseContext {
    pub lba: u32,
    pub buffer: [u8; PCI_SIZE + DSI_SIZE],
    pub copied: i32,
    /// `AVCodecParserContext::pict_type`.
    pub pict_type: i32,
    /// `AVCodecParserContext::pts`.
    pub pts: i64,
    /// `AVCodecParserContext::duration`.
    pub duration: i64,
    /// `AVCodecContext::time_base`.
    pub time_base: AVRational,
}

impl Default for DvdNavParseContext {
    fn default() -> Self {
        Self {
            lba: 0,
            buffer: [0; PCI_SIZE + DSI_SIZE],
            copied: 0,
            pict_type: 0,
            // `AVCodecParserContext::pts` starts at AV_NOPTS_VALUE.
            pts: AV_NOPTS_VALUE,
            duration: 0,
            time_base: AVRational { num: 0, den: 0 },
        }
    }
}

/// What the C parser stored through `*poutbuf` / `*poutbuf_size`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DvdNavParserOutput {
    /// `*poutbuf = NULL, *poutbuf_size = 0`.
    None,
    /// `*poutbuf = pc->buffer, *poutbuf_size = sizeof(pc->buffer)`.
    Packet(Vec<u8>),
}

impl DvdNavParseContext {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `dvd_nav_parse_init()`.
    pub fn init(&mut self) {
        self.lba = 0xFFFF_FFFF;
        self.copied = 0;
    }

    fn rb32(buf: &[u8], off: usize) -> u32 {
        u32::from_be_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
    }

    /// `dvd_nav_parse()`.
    ///
    /// Returns the output selector; the consumed byte count is always
    /// `buf.len()`.
    pub fn parse(&mut self, buf: &[u8]) -> DvdNavParserOutput {
        let mut last_packet = false;
        let mut valid = false;

        self.pict_type = AV_PICTURE_TYPE_NONE;
        self.time_base = AVRational { num: 1, den: 90000 };

        if !buf.is_empty() {
            match buf[0] {
                0x00 => {
                    if buf.len() == PCI_SIZE {
                        // PCI
                        let lba = Self::rb32(buf, 0x01);
                        let startpts = Self::rb32(buf, 0x0D);
                        let endpts = Self::rb32(buf, 0x11);
                        if endpts > startpts {
                            self.lba = lba;
                            self.pts = i64::from(startpts);
                            self.duration = i64::from(endpts) - i64::from(startpts);
                            self.buffer[..PCI_SIZE].copy_from_slice(buf);
                            self.copied = PCI_SIZE as i32;
                            valid = true;
                        }
                    }
                }
                0x01 => {
                    if buf.len() == DSI_SIZE && self.copied == PCI_SIZE as i32 {
                        // DSI
                        let lba = Self::rb32(buf, 0x05);
                        if lba == self.lba {
                            let start = self.copied as usize;
                            self.buffer[start..start + DSI_SIZE].copy_from_slice(buf);
                            last_packet = true;
                            valid = true;
                        }
                    }
                }
                _ => {}
            }
        }

        if !valid || last_packet {
            self.copied = 0;
            self.lba = 0xFFFF_FFFF;
        }

        if last_packet {
            DvdNavParserOutput::Packet(self.buffer.to_vec())
        } else {
            DvdNavParserOutput::None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pci(lba: u32, start: u32, end: u32) -> Vec<u8> {
        let mut b = vec![0u8; PCI_SIZE];
        b[0] = 0x00;
        b[0x01..0x05].copy_from_slice(&lba.to_be_bytes());
        b[0x0D..0x11].copy_from_slice(&start.to_be_bytes());
        b[0x11..0x15].copy_from_slice(&end.to_be_bytes());
        b
    }

    fn dsi(lba: u32) -> Vec<u8> {
        let mut b = vec![0u8; DSI_SIZE];
        b[0] = 0x01;
        b[0x05..0x09].copy_from_slice(&lba.to_be_bytes());
        b
    }

    #[test]
    fn matching_pci_dsi_emits() {
        let mut pc = DvdNavParseContext::new();
        pc.init();
        assert_eq!(pc.parse(&pci(7, 100, 200)), DvdNavParserOutput::None);
        assert_eq!(pc.copied, PCI_SIZE as i32);
        assert_eq!(pc.pts, 100);
        assert_eq!(pc.duration, 100);
        let out = pc.parse(&dsi(7));
        assert_eq!(out, DvdNavParserOutput::Packet(pc.buffer.to_vec()));
        assert_eq!(pc.copied, 0);
        assert_eq!(pc.lba, 0xFFFF_FFFF);
    }

    #[test]
    fn mismatched_dsi_resets() {
        let mut pc = DvdNavParseContext::new();
        pc.init();
        let _ = pc.parse(&pci(7, 100, 200));
        assert_eq!(pc.parse(&dsi(8)), DvdNavParserOutput::None);
        assert_eq!(pc.copied, 0);
    }

    #[test]
    fn pci_without_pts_range_is_rejected() {
        let mut pc = DvdNavParseContext::new();
        pc.init();
        assert_eq!(pc.parse(&pci(7, 200, 100)), DvdNavParserOutput::None);
        assert_eq!(pc.copied, 0);
    }
}
