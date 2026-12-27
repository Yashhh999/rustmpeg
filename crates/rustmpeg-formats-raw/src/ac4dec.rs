//! Raw AC-4 demuxer — literal port of `libavformat/ac4dec.c`
//! (`ff_ac4_demuxer`, FFmpeg release/9.1).
//!
//! AC-4 frames start with a 16-bit sync word (`0xAC40` or `0xAC41`) followed
//! by a 16-bit big-endian frame size; a size of `0xFFFF` switches to a
//! 24-bit size field (`3 + (buf[4] << 16 | buf[5] << 8 | buf[6])`).
//! `0xAC41` frames carry two trailing bytes after the payload, which
//! `ac4_read_packet` skips with `avio_skip(pb, 2)`.
//!
//! The probe walks whole frames (`size + 4`, plus 2 for `0xAC41`) and scores
//! 7 points per frame, capped at `AVPROBE_SCORE_MAX` (100). The loop runs
//! while more than 7 bytes remain, so a frame needs at least 4 bytes
//! (a zero size field) to be counted.
//!
//! The demuxer emits one packet per frame: the payload only (the sync word
//! and size field are consumed but not included), matching `av_get_packet`
//! reading exactly `size` bytes after the header. `pkt->pos` is the frame
//! start (the position *before* the sync word), `pkt->stream_index` is 0.
//! A short payload read keeps the bytes read and sets
//! `AV_PKT_FLAG_CORRUPT` (via `av_get_packet`); a zero-length payload emits
//! an empty packet.
//!
//! # EOF semantics (`EofTracked`)
//!
//! C checks the sticky `AVIOContext.eof_reached` flag (`avio_feof`) before
//! every packet and latches it whenever a read actually hits EOF. The
//! stateless local [`AvioRead`] trait has no such flag (`MemoryIo::avio_eof`
//! is positional), so the flag is carried in [`Ac4Demuxer::eof`] through
//! [`EofTracked`], exactly like the other raw demuxers (aix, binka, dhav,
//! fsb, ...). This matters for two observable cases:
//!
//! * a file whose *first* frame header is cut by EOF (e.g. `AC 40 00`)
//!   produces **no** packet: C's `av_get_packet` returns `AVERROR_EOF`
//!   because `avio_read()` of a zero-size buffer latches `eof_reached`
//!   (and a positive size reads zero bytes). The port reproduces this with
//!   an explicit `EofTracked` test after the header reads — see the comment
//!   in [`Ac4Demuxer::read_packet`].
//! * a file ending exactly at a frame boundary still yields one more
//!   `read_packet` call, which returns `AVERROR_EOF` (the sync read latches
//!   the flag).
//!
//! # Not modelled (no local analogue)
//!
//! * `AVFMT_GENERIC_INDEX` (the generic index builder) and the
//!   `extensions = "ac4"` probe hint: the local [`InputFormat`] trait has
//!   no flags/extensions surface.
//! * `NULL_IF_CONFIG_SMALL` (compile-time empty long name): the long name is
//!   always `"raw AC-4"` here.
//! * `AVERROR(ENOMEM)` from `avformat_new_stream`: Rust allocation is
//!   infallible, so `read_header` cannot fail.
//! * The `libavutil/crc.h` and `libavutil/avassert.h` includes of the C
//!   file are unused by this demuxer (no CRC is computed).
//! * `pkt->time_base` is left at the packet default (the C demuxer never
//!   sets it; demux.c owns timestamping).
//! * An external seek of the underlying IO between `read_packet` calls
//!   clears C's `eof_reached` (via `avio_seek`) but cannot clear the port's
//!   latched flag; like every `EofTracked` demuxer, the flag is only reset
//!   by seeks performed *through* the demuxer (the AC-4 `avio_skip`). The
//!   local `InputFormat::read_seek` default (`Err(-22)`) is never called by
//!   the harness.

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_AC4, AVMEDIA_TYPE_AUDIO};
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{AVERROR_EOF, AVPacket};

use crate::avio_ext::{EofTracked, avio_r8, avio_rb16, avio_skip};
use crate::pcm::av_get_packet;

/// `AVPROBE_SCORE_MAX` (avformat.h).
const AVPROBE_SCORE_MAX: i32 = 100;

/// `avio_rb24` (aviobuf.c): three big-endian bytes, 0 at EOF/error.
fn avio_rb24(io: &mut dyn AvioRead) -> u32 {
    (avio_r8(io) << 16) | (avio_r8(io) << 8) | avio_r8(io)
}

/// `ac4_probe` (libavformat/ac4dec.c).
///
/// The C probe buffer is zero-padded (`AVPROBE_PADDING_SIZE`); the loop only
/// reads `buf[0..=6]` while `left > 7`, so every read is in bounds and the
/// padding is never actually observed. `max_frames * 7` is C `int`
/// arithmetic: it can only overflow for a probe buffer larger than
/// `INT_MAX / 7 * 4` bytes (impossible upstream, where `buf_size` is an
/// `int` and `PROBE_BUF_MAX` is 1 MiB), but the wrap is reproduced anyway.
#[must_use]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss, clippy::cast_possible_wrap)] // C integer conversions are part of the bit-exact port
pub fn probe_bytes(data: &[u8]) -> i32 {
    let b = |i: usize| data.get(i).copied().unwrap_or(0);
    let mut left = data.len() as i32;
    let mut off: usize = 0;
    let mut max_frames: i32 = 0;

    while left > 7 {
        if b(off) == 0xAC && (b(off + 1) == 0x40 || b(off + 1) == 0x41) {
            let mut size = (i32::from(b(off + 2)) << 8) | i32::from(b(off + 3));
            if size == 0xFFFF {
                size = 3
                    + ((i32::from(b(off + 4)) << 16)
                        | (i32::from(b(off + 5)) << 8)
                        | i32::from(b(off + 6)));
            }
            size += 4;
            if b(off + 1) == 0x41 {
                size += 2;
            }
            if left < size {
                break;
            }
            max_frames += 1;
            left -= size;
            off += size as usize;
        } else {
            break;
        }
    }

    AVPROBE_SCORE_MAX.min(max_frames.wrapping_mul(7))
}

/// Raw AC-4 demuxer (`ff_ac4_demuxer`).
///
/// The only private state is the C `AVIOContext.eof_reached` flag, latched
/// by [`EofTracked`] and carried across `read_packet` calls (see the module
/// docs).
#[derive(Debug, Default)]
pub struct Ac4Demuxer {
    /// C `AVIOContext.eof_reached`.
    eof: bool,
}

impl Ac4Demuxer {
    /// `avformat_alloc_context` + zeroed demuxer private data.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl InputFormat for Ac4Demuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "ac4"
    }

    fn long_name(&self) -> &'static str {
        "raw AC-4"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, _io: &mut dyn AvioRead) -> Result<(), i32> {
        // st = avformat_new_stream(s, NULL);
        // if (!st) return AVERROR(ENOMEM);
        // (Rust allocation is infallible; the ENOMEM path is not modelled.)
        let st = ctx.new_stream();

        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.codec_id = AV_CODEC_ID_AC4;

        ctx.format_name = "ac4".to_string();
        ctx.format_long_name = "raw AC-4".to_string();
        Ok(())
    }

    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // C integer conversions are part of the bit-exact port
    fn read_packet(&mut self, _ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<AVPacket, i32> {
        // The C demuxer reads s->pb directly; EofTracked reproduces the
        // sticky AVIOContext.eof_reached flag across calls.
        let mut pb = EofTracked::new(io, &mut self.eof);

        // if (avio_feof(s->pb)) return AVERROR_EOF;
        if pb.avio_eof() {
            return Err(AVERROR_EOF);
        }

        let pos = pb.avio_tell();
        let sync = avio_rb16(&mut pb);
        let mut size = avio_rb16(&mut pb) as i32;
        if size == 0xFFFF {
            size = avio_rb24(&mut pb) as i32;
        }

        // C has no explicit check here: whenever the header reads above hit
        // EOF, av_get_packet() below returns AVERROR_EOF — avio_read() of a
        // zero-size buffer latches eof_reached (and returns AVERROR_EOF
        // through avio_feof()), and a positive size reads zero bytes. The
        // stateless AvioRead trait cannot express that latch, so the
        // EofTracked flag is tested directly. Observationally identical.
        if pb.avio_eof() {
            return Err(AVERROR_EOF);
        }

        // ret = av_get_packet(pb, pkt, size);
        // pkt->pos = pos; pkt->stream_index = 0;  (assigned even on error)
        // if (sync == 0xAC41) avio_skip(pb, 2);   (executed even on error)
        let ret = av_get_packet(&mut pb, size);
        if sync == 0xAC41 {
            // avio_skip(pb, 2) == avio_seek(pb, 2, SEEK_CUR); a successful
            // seek clears eof_reached (EofTracked does the same).
            avio_skip(&mut pb, 2);
        }
        let mut pkt = ret?;
        pkt.pos = pos;
        pkt.stream_index = 0;

        Ok(pkt)
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::cast_possible_truncation, clippy::cast_sign_loss, clippy::cast_possible_wrap)]

    use super::*;
    use rustmpeg_format_core::avio::MemoryIo;
    use rustmpeg_format_core::context::AVFormatContext;
    use rustmpeg_util::pkt_flag;

    /// One 0xAC40 frame: sync, BE16 size, payload.
    fn frame_ac40(payload: &[u8]) -> Vec<u8> {
        let mut v = vec![0xAC, 0x40];
        v.extend_from_slice(&(payload.len() as u16).to_be_bytes());
        v.extend_from_slice(payload);
        v
    }

    /// One 0xAC41 frame: sync, BE16 size, payload, 2 trailing bytes.
    fn frame_ac41(payload: &[u8]) -> Vec<u8> {
        let mut v = vec![0xAC, 0x41];
        v.extend_from_slice(&(payload.len() as u16).to_be_bytes());
        v.extend_from_slice(payload);
        v.extend_from_slice(&[0xEE, 0xFF]);
        v
    }

    /// One 0xAC40 frame with the 0xFFFF + BE24 extended size.
    fn frame_ext(payload: &[u8]) -> Vec<u8> {
        let mut v = vec![0xAC, 0x40, 0xFF, 0xFF];
        v.extend_from_slice(&(payload.len() as u32).to_be_bytes()[1..]);
        v.extend_from_slice(payload);
        v
    }

    fn pat(n: usize, seed: u8) -> Vec<u8> {
        (0..n)
            .map(|i| i.wrapping_mul(37).wrapping_add(seed as usize) as u8)
            .collect()
    }

    struct Demuxed {
        /// (data, pos, stream_index, flags) per packet.
        packets: Vec<(Vec<u8>, i64, i32, i32)>,
        end: i32,
    }

    fn demux(data: &[u8]) -> (i32, Demuxed) {
        let probe = probe_bytes(data);
        let mut demux = Ac4Demuxer::new();
        let mut ctx = AVFormatContext::new("ac4");
        let mut io = MemoryIo::from_slice(data);
        demux
            .read_header(&mut ctx, &mut io)
            .unwrap_or_else(|e| panic!("read_header: {e}"));
        let mut packets = Vec::new();
        let end = loop {
            match demux.read_packet(&mut ctx, &mut io) {
                Ok(p) => packets.push((p.data().to_vec(), p.pos, p.stream_index, p.flags)),
                Err(e) => break e,
            }
        };
        (probe, Demuxed { packets, end })
    }

    #[test]
    fn probe_rejects_empty_and_garbage() {
        assert_eq!(probe_bytes(&[]), 0);
        assert_eq!(probe_bytes(&[0u8; 64]), 0);
        assert_eq!(probe_bytes(&pat(64, 0xBB)), 0);
    }

    #[test]
    fn probe_scores_frames() {
        // Two 0xAC40 frames with 4-byte payloads: 2 * 7.
        let mut data = Vec::new();
        for s in [0x11u8, 0x22] {
            data.extend_from_slice(&frame_ac40(&pat(4, s)));
        }
        assert_eq!(probe_bytes(&data), 14);

        // 40 zero-size frames (4 bytes each): 280 capped at 100.
        let many = std::iter::repeat_n(frame_ac40(&[]), 40).flatten().collect::<Vec<_>>();
        assert_eq!(probe_bytes(&many), AVPROBE_SCORE_MAX);
    }

    #[test]
    fn probe_extended_size_and_ac41() {
        assert_eq!(probe_bytes(&frame_ext(&pat(5, 0x11))), 7);
        assert_eq!(probe_bytes(&frame_ac41(&pat(5, 0x11))), 7);
        // Extended-size 0xAC41: 7 + 2 trailing bytes.
        let mut v = vec![0xAC, 0x41, 0xFF, 0xFF, 0, 0, 0x05];
        v.extend_from_slice(&pat(5, 0x22));
        v.extend_from_slice(&[0xEE, 0xFF]);
        assert_eq!(probe_bytes(&v), 7);
    }

    #[test]
    fn probe_zero_payload_frames() {
        // A zero-size frame is 4 bytes; the loop needs left > 7, so a lone
        // 4-byte frame scores 0 but two of them score 7.
        assert_eq!(probe_bytes(&frame_ac40(&[])), 0);
        let mut two = frame_ac40(&[]);
        two.extend_from_slice(&frame_ac40(&[]));
        assert_eq!(probe_bytes(&two), 7);
    }

    #[test]
    fn probe_stops_at_non_sync_and_leftovers() {
        // A valid frame followed by non-sync bytes stops the walk.
        let mut data = frame_ac40(&pat(4, 0xCC));
        data.extend_from_slice(&[0x00, 0x01, 0x02, 0x03]);
        assert_eq!(probe_bytes(&data), 7);

        // A frame whose declared size exceeds the buffer is not counted.
        let mut data = vec![0xAC, 0x40, 0x00, 0x20];
        data.extend_from_slice(&pat(8, 0xAA));
        assert_eq!(probe_bytes(&data), 0);

        // Leftover bytes (< 8) after a frame are ignored.
        let mut data = frame_ac40(&pat(4, 0xDD));
        data.extend_from_slice(&[0x00; 3]);
        assert_eq!(probe_bytes(&data), 7);
    }

    #[test]
    fn probe_short_buffers() {
        // left > 7 never holds for < 8 bytes.
        for n in 0..8 {
            assert_eq!(probe_bytes(&pat(n, 0x11)), 0, "len {n}");
        }
        // Reads past the end see the zero padding of AVProbeData.
        assert_eq!(probe_bytes(&[0xAC, 0x40]), 0);
        assert_eq!(probe_bytes(&[0xAC, 0x40, 0x00]), 0);
    }

    #[test]
    fn read_header_fields() {
        let mut demux = Ac4Demuxer::new();
        let mut ctx = AVFormatContext::new("ac4");
        let mut io = MemoryIo::from_slice(&[]);
        demux
            .read_header(&mut ctx, &mut io)
            .unwrap_or_else(|e| panic!("read_header: {e}"));
        assert_eq!(ctx.streams.len(), 1);
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_AUDIO);
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_AC4);
        assert_eq!(ctx.format_name, "ac4");
        assert_eq!(ctx.format_long_name, "raw AC-4");
    }

    #[test]
    fn demux_ac40_frames() {
        let payloads: Vec<Vec<u8>> = (0..3).map(|i| pat(16, 0x11 * (i + 1) as u8)).collect();
        let mut data = Vec::new();
        for p in &payloads {
            data.extend_from_slice(&frame_ac40(p));
        }
        let (probe, d) = demux(&data);
        assert_eq!(probe, 21);
        assert_eq!(d.packets.len(), 3);
        for (i, (bytes, pos, si, flags)) in d.packets.iter().enumerate() {
            assert_eq!(bytes, &payloads[i]);
            assert_eq!(*pos, 20 * i as i64);
            assert_eq!(*si, 0);
            assert_eq!(*flags, 0);
        }
        assert_eq!(d.end, AVERROR_EOF);
    }

    #[test]
    fn demux_ac41_frames_skip_trailing() {
        let p1 = pat(8, 0x44);
        let p2 = pat(8, 0x55);
        let mut data = frame_ac41(&p1);
        data.extend_from_slice(&frame_ac41(&p2));
        let (probe, d) = demux(&data);
        assert_eq!(probe, 14);
        assert_eq!(d.packets.len(), 2);
        assert_eq!(d.packets[0].0, p1);
        assert_eq!(d.packets[0].1, 0);
        // 2 sync + 2 size + 8 payload + 2 trailing = 14.
        assert_eq!(d.packets[1].0, p2);
        assert_eq!(d.packets[1].1, 14);
        assert_eq!(d.end, AVERROR_EOF);
    }

    #[test]
    fn demux_extended_size() {
        let p1 = pat(300, 0x66);
        let p2 = pat(4, 0x77);
        let mut data = frame_ext(&p1);
        data.extend_from_slice(&frame_ac40(&p2));
        let (probe, d) = demux(&data);
        assert_eq!(probe, 14);
        assert_eq!(d.packets.len(), 2);
        assert_eq!(d.packets[0].0, p1);
        assert_eq!(d.packets[0].1, 0);
        // 2 sync + 2 size + 3 ext-size + 300 payload = 307.
        assert_eq!(d.packets[1].0, p2);
        assert_eq!(d.packets[1].1, 307);
        assert_eq!(d.end, AVERROR_EOF);
    }

    #[test]
    fn demux_zero_payload_emits_empty_packet() {
        let mut data = frame_ac40(&[]);
        data.extend_from_slice(&frame_ac40(&pat(6, 0x99)));
        let (probe, d) = demux(&data);
        assert_eq!(probe, 14);
        assert_eq!(d.packets.len(), 2);
        assert_eq!(d.packets[0].0.len(), 0);
        assert_eq!(d.packets[0].1, 0);
        assert_eq!(d.packets[0].3, 0);
        assert_eq!(d.packets[1].0, pat(6, 0x99));
        assert_eq!(d.packets[1].1, 4);
        assert_eq!(d.end, AVERROR_EOF);
    }

    #[test]
    fn demux_truncated_payload_is_corrupt() {
        // Declared 32 payload bytes, only 8 present.
        let mut data = vec![0xAC, 0x40, 0x00, 0x20];
        data.extend_from_slice(&pat(8, 0xAA));
        let (probe, d) = demux(&data);
        assert_eq!(probe, 0);
        assert_eq!(d.packets.len(), 1);
        assert_eq!(d.packets[0].0, pat(8, 0xAA));
        assert_eq!(d.packets[0].1, 0);
        assert_eq!(d.packets[0].3, pkt_flag::CORRUPT);
        assert_eq!(d.end, AVERROR_EOF);
    }

    #[test]
    fn demux_incomplete_header_yields_no_packet() {
        // The size field cut at EOF: C's av_get_packet returns AVERROR_EOF
        // (avio_read(0) latches eof_reached), so no packet is emitted.
        for data in [
            vec![0xAC],
            vec![0xAC, 0x40],
            vec![0xAC, 0x40, 0x00],
            vec![0xAC, 0x40, 0xFF, 0xFF, 0x00],
            vec![0xAC, 0x40, 0xFF, 0xFF, 0x00, 0x00],
        ] {
            let (probe, d) = demux(&data);
            assert_eq!(probe, 0, "len {}", data.len());
            assert_eq!(d.packets.len(), 0, "len {}", data.len());
            assert_eq!(d.end, AVERROR_EOF, "len {}", data.len());
        }
    }

    #[test]
    fn demux_empty_file() {
        let (probe, d) = demux(&[]);
        assert_eq!(probe, 0);
        assert_eq!(d.packets.len(), 0);
        assert_eq!(d.end, AVERROR_EOF);
    }

    #[test]
    fn demux_file_ending_at_frame_boundary() {
        // One zero-size frame: the packet is emitted, the next call latches
        // eof_reached on the sync read and returns AVERROR_EOF.
        let (probe, d) = demux(&frame_ac40(&[]));
        assert_eq!(probe, 0);
        assert_eq!(d.packets.len(), 1);
        assert_eq!(d.packets[0].0.len(), 0);
        assert_eq!(d.end, AVERROR_EOF);

        // Two zero-size frames: both emitted, then EOF.
        let mut two = frame_ac40(&[]);
        two.extend_from_slice(&frame_ac40(&[]));
        let (probe, d) = demux(&two);
        assert_eq!(probe, 7);
        assert_eq!(d.packets.len(), 2);
        assert_eq!(d.end, AVERROR_EOF);
    }

    #[test]
    fn demux_mixed_flavours() {
        let mut data = Vec::new();
        data.extend_from_slice(&frame_ac40(&pat(4, 0x01)));
        data.extend_from_slice(&frame_ac41(&pat(4, 0x02)));
        data.extend_from_slice(&frame_ext(&pat(4, 0x03)));
        let mut ext_ac41 = vec![0xAC, 0x41, 0xFF, 0xFF, 0, 0, 0x04];
        ext_ac41.extend_from_slice(&pat(4, 0x04));
        ext_ac41.extend_from_slice(&[0xEE, 0xFF]);
        data.extend_from_slice(&ext_ac41);
        data.extend_from_slice(&frame_ac40(&pat(4, 0x05)));

        let (probe, d) = demux(&data);
        assert_eq!(probe, 35);
        assert_eq!(d.packets.len(), 5);
        for (i, p) in d.packets.iter().enumerate() {
            assert_eq!(p.0, pat(4, 0x01 + i as u8), "packet {i}");
            assert_eq!(p.2, 0);
            assert_eq!(p.3, 0);
        }
        // Frame sizes: 8 (AC40), 10 (AC41), 11 (ext), 13 (ext AC41), 8.
        // Frame starts: 0, 8, 18, 29, 42; total 50 bytes.
        assert_eq!(d.packets[0].1, 0);
        assert_eq!(d.packets[1].1, 8);
        assert_eq!(d.packets[2].1, 18);
        assert_eq!(d.packets[3].1, 29);
        assert_eq!(d.packets[4].1, 42);
        assert_eq!(d.end, AVERROR_EOF);
    }

    #[test]
    fn public_api() {
        let data = {
            let mut v = frame_ac40(&pat(4, 0x11));
            v.extend_from_slice(&frame_ac40(&pat(4, 0x22)));
            v
        };
        let demux = Ac4Demuxer::new();
        assert_eq!(demux.name(), "ac4");
        assert_eq!(demux.long_name(), "raw AC-4");
        assert_eq!(demux.probe(&data), 14);
        assert_eq!(probe_bytes(&data), 14);
        assert_eq!(Ac4Demuxer::default().probe(&data), 14);
    }
}
