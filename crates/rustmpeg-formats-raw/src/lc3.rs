//! LC3 (Low Complexity Communication Codec) demuxer and muxer - port of
//! `libavformat/lc3.c` (`ff_lc3_demuxer`, `ff_lc3_muxer`), FFmpeg release/9.1.
//!
//! Based on the Bluetooth SIG LC3 test-suite reference bitstream format and
//! ETSI TS 103 634 LC3plus conformance scripts.
//!
//! Container layout (little-endian unless noted):
//!
//! ```text
//! u16be  tag          0x1CCC
//! u16le  hdr_size     >= 18 (9 * sizeof(uint16_t)); (hdr_size/2 - 9) extra params
//! u16le  srate_hz/100 (8000/16000/24000/32000/48000/96000)
//! u16le  bit_rate/100
//! u16le  channels
//! u16le  frame_us/10  (2500/5000/7500/10000 us)
//! u16le  ep_mode      (0/1)
//! u32le  length       total samples (0 = unknown)
//! u16le  hr_mode      only present when hdr_size implies >= 1 extra param
//! then repeated: u16le payload_size + payload bytes
//! ```
//!
//! The demuxer stores a 6-byte extradata `[frame_us/10, ep_mode, hr_mode]`
//! (three LE16). `frame_samples = rescale(frame_us, srate_hz, 1e6)`; the packet
//! duration is clamped so the stream never exceeds `length + delay` samples
//! (`delay` is 2500 us, or 4000 us for 7500-us frames).
//!
//! The muxer rebuilds the header from `codecpar` (extradata + sample_rate +
//! bit_rate + channels) and `st->duration`/`st->time_base`, then prefixes each
//! packet with its LE16 size.

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_LC3, AVMEDIA_TYPE_AUDIO};
use rustmpeg_format_core::avio::{AvioRead, AvioWrite};
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_util::{av_rescale, av_rescale_q, AVERROR_INVALIDDATA, AVPacket, AVRational};

use crate::muxio::{wb16, wl32};
use crate::pcm::av_get_packet;

/// `AVPROBE_SCORE_MAX` (avformat.h).
const AVPROBE_SCORE_MAX: i32 = 100;

/// `check_frame_length` (libavformat/lc3.c). Returns 0 when valid.
fn check_frame_length(srate_hz: i32, frame_us: i32) -> i32 {
    if !matches!(srate_hz, 8000 | 16000 | 24000 | 32000 | 48000 | 96000) {
        return -1;
    }
    if !matches!(frame_us, 2500 | 5000 | 7500 | 10000) {
        return -1;
    }
    0
}

/// `avio_r8` (returns 0 on a short read / EOF, like the C macro).
fn avio_r8(io: &mut dyn AvioRead) -> u32 {
    let mut b = [0u8; 1];
    match io.avio_read(&mut b) {
        Ok(1) => u32::from(b[0]),
        _ => 0,
    }
}

/// `avio_rb16`.
fn avio_rb16(io: &mut dyn AvioRead) -> u32 {
    (avio_r8(io) << 8) | avio_r8(io)
}

/// `avio_rl16`.
fn avio_rl16(io: &mut dyn AvioRead) -> u32 {
    avio_r8(io) | (avio_r8(io) << 8)
}

/// `avio_rl32`.
fn avio_rl32(io: &mut dyn AvioRead) -> u32 {
    avio_r8(io) | (avio_r8(io) << 8) | (avio_r8(io) << 16) | (avio_r8(io) << 24)
}

/// `avio_wl16`.
fn wl16(io: &mut dyn AvioWrite, v: u32) -> Result<(), i32> {
    let n = io.avio_write(&(v as u16).to_le_bytes())?;
    if n == 2 { Ok(()) } else { Err(-5) }
}

/// `lc3_read_probe` (libavformat/lc3.c).
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    if data.len() < 12 {
        return 0;
    }
    let b = |i: usize| data.get(i).copied().unwrap_or(0);
    let tag = (u16::from(b(0)) << 8) | u16::from(b(1));
    let hdr_size = u16::from(b(2)) | (u16::from(b(3)) << 8);
    if tag != 0x1ccc || hdr_size < 9 * 2 {
        return 0;
    }
    let srate_hz = (u16::from(b(4)) | (u16::from(b(5)) << 8)) as i32 * 100;
    let frame_us = (u16::from(b(10)) | (u16::from(b(11)) << 8)) as i32 * 10;
    if check_frame_length(srate_hz, frame_us) < 0 {
        return 0;
    }
    AVPROBE_SCORE_MAX
}

/// LC3 demuxer (`ff_lc3_demuxer`).
#[derive(Debug)]
pub struct Lc3Demuxer {
    frame_samples: i32,
    end_dts: i64,
    /// `ffstream(st)->cur_dts` (set to 0 by `avpriv_update_cur_dts`).
    cur_dts: i64,
}

impl Default for Lc3Demuxer {
    fn default() -> Self {
        Self { frame_samples: 0, end_dts: -1, cur_dts: 0 }
    }
}

impl Lc3Demuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl InputFormat for Lc3Demuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "lc3"
    }

    fn long_name(&self) -> &'static str {
        "LC3 (Low Complexity Communication Codec)"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let tag = avio_rb16(io);
        let hdr_size = avio_rl16(io) as u32;
        if tag != 0x1ccc || hdr_size < 9 * 2 {
            return Err(AVERROR_INVALIDDATA);
        }
        let num_extra_params = hdr_size / 2 - 9;

        let srate_hz = avio_rl16(io) as i32 * 100;
        let bit_rate = avio_rl16(io) as i32 * 100;
        let channels = avio_rl16(io) as i32;
        let frame_us = avio_rl16(io) as i32 * 10;
        let ep_mode = avio_rl16(io) != 0;
        let length = avio_rl32(io);
        let hr_mode = num_extra_params >= 1 && avio_rl16(io) != 0;

        if check_frame_length(srate_hz, frame_us) < 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        let st = ctx.new_stream();
        st.time_base = AVRational::new(1, srate_hz);
        st.duration = i64::from(length);
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.codec_id = AV_CODEC_ID_LC3;
        st.codecpar.sample_rate = srate_hz;
        st.codecpar.bit_rate = i64::from(bit_rate);
        st.codecpar.ch_layout.nb_channels = channels;

        // ff_alloc_extradata(par, 6) + three AV_WL16.
        let mut extradata = vec![0u8; 6];
        extradata[0..2].copy_from_slice(&((frame_us / 10) as u16).to_le_bytes());
        extradata[2..4].copy_from_slice(&(i32::from(ep_mode) as u16).to_le_bytes());
        extradata[4..6].copy_from_slice(&(i32::from(hr_mode) as u16).to_le_bytes());
        st.codecpar.extradata = extradata;

        self.frame_samples = av_rescale(i64::from(frame_us), i64::from(srate_hz), 1_000_000) as i32;
        let delay = av_rescale(
            i64::from(if frame_us == 7500 { 4000 } else { 2500 }),
            i64::from(srate_hz),
            1_000_000,
        );
        self.end_dts = if length != 0 { i64::from(length) + delay } else { -1 };
        self.cur_dts = 0;

        ctx.format_name = "lc3".to_string();
        ctx.format_long_name = "LC3 (Low Complexity Communication Codec)".to_string();
        Ok(())
    }

    fn read_packet(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<AVPacket, i32> {
        let pos = io.avio_tell();
        let size = avio_rl16(io) as i32;
        let mut pkt = av_get_packet(io, size)?;
        pkt.pos = pos;

        let remaining_samples = if self.end_dts < 0 {
            i64::from(self.frame_samples)
        } else {
            (self.end_dts - self.cur_dts).max(0)
        };
        pkt.duration = i64::from(self.frame_samples).min(remaining_samples);

        // The demux core advances cur_dts by the packet duration (the packets
        // carry no dts of their own); mirror that so the next duration clamp
        // sees the same value upstream would.
        self.cur_dts = self.cur_dts.saturating_add(pkt.duration);
        let _ = ctx;
        Ok(pkt)
    }
}

/// LC3 muxer (`ff_lc3_muxer`).
#[derive(Debug, Default)]
pub struct Lc3Muxer;

impl Lc3Muxer {
    #[must_use]
    pub fn new() -> Self {
        Self
    }
}

impl OutputFormat for Lc3Muxer {
    fn name(&self) -> &'static str {
        "lc3"
    }

    fn long_name(&self) -> &'static str {
        "LC3 (Low Complexity Communication Codec)"
    }

    fn write_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioWrite) -> Result<(), i32> {
        let Some(st) = ctx.streams.first() else {
            return Err(AVERROR_INVALIDDATA);
        };
        let channels = st.codecpar.ch_layout.nb_channels;
        let srate_hz = st.codecpar.sample_rate;
        let bit_rate = st.codecpar.bit_rate;
        let nb_samples = av_rescale_q(st.duration, st.time_base, AVRational::new(1, srate_hz)) as u32;

        if st.codecpar.extradata.len() < 6 {
            return Err(AVERROR_INVALIDDATA);
        }
        let ex = &st.codecpar.extradata;
        let frame_us =
            (u16::from(ex[0]) | (u16::from(ex[1]) << 8)) as i32 * 10;
        let ep_mode = (u16::from(ex[2]) | (u16::from(ex[3]) << 8)) != 0;
        let hr_mode = (u16::from(ex[4]) | (u16::from(ex[5]) << 8)) != 0;

        if check_frame_length(srate_hz, frame_us) < 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        wb16(io, 0x1ccc)?;
        wl16(io, ((9 + i32::from(hr_mode)) * 2) as u32)?;
        wl16(io, (srate_hz / 100) as u32)?;
        wl16(io, (bit_rate / 100) as u32)?;
        wl16(io, channels as u32)?;
        wl16(io, (frame_us / 10) as u32)?;
        wl16(io, i32::from(ep_mode) as u32)?;
        wl32(io, u32::from(nb_samples))?;
        if hr_mode {
            wl16(io, i32::from(hr_mode) as u32)?;
        }
        Ok(())
    }

    fn write_packet(&mut self, _ctx: &mut AVFormatContext, io: &mut dyn AvioWrite, pkt: &AVPacket) -> Result<(), i32> {
        wl16(io, pkt.size() as u32)?;
        let n = io.avio_write(pkt.data())?;
        if n == pkt.size() { Ok(()) } else { Err(-5) }
    }

    fn write_trailer(&mut self, _ctx: &mut AVFormatContext, io: &mut dyn AvioWrite) -> Result<(), i32> {
        io.avio_flush()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_rejects_short() {
        assert_eq!(probe_bytes(&[]), 0);
        assert_eq!(probe_bytes(&[0u8; 11]), 0);
    }

    #[test]
    fn probe_rejects_bad_tag() {
        let mut data = [0u8; 18];
        data[0] = 0x1c;
        data[1] = 0xcd; // wrong tag
        assert_eq!(probe_bytes(&data), 0);
    }

    #[test]
    fn probe_accepts_valid() {
        let mut data = [0u8; 18];
        data[0] = 0x1c;
        data[1] = 0xcc;
        data[2] = 18; // hdr_size
        // srate/100 = 480 = 0x01E0 (LE16 at bytes 4..6)
        data[4] = 0xE0;
        data[5] = 0x01;
        data[10] = 250; // 2500 us (250 * 10)
        data[11] = 0;
        assert_eq!(probe_bytes(&data), AVPROBE_SCORE_MAX);
    }

    #[test]
    fn check_frame_length_table() {
        assert_eq!(check_frame_length(48000, 2500), 0);
        assert_eq!(check_frame_length(44100, 2500), -1);
        assert_eq!(check_frame_length(48000, 3000), -1);
    }
}
