//! `AVInputFormat` vtable for `ff_flac_demuxer` as seen by the literal
//! `libavformat/seek.c` port (`rustmpeg-format-core::seek`).
//!
//! Upstream `ff_flac_demuxer` wires:
//!
//! * `read_seek` = `flac_seek()` (SEEKTABLE index + `AVFMT_FLAG_FAST_SEEK`),
//! * `read_timestamp` = `flac_read_timestamp()` (FLAC parser driven with
//!   `PARSER_FLAG_USE_CODEC_TS`),
//! * `read_packet` = `ff_raw_read_partial_packet()`.
//!
//! `flac_read_timestamp()` is reached by `ff_seek_frame_binary()` whenever
//! `flac_seek()` fails (no SEEKTABLE, or the fast-seek flag is unset), which
//! is what `avformat_seek_file()` from `ffprobe -read_intervals` does for a
//! regular FLAC file.

use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::AVFormatContext;
use rustmpeg_format_core::format::AVFMT_GENERIC_INDEX;
use rustmpeg_format_core::seek::{SeekCaps, SeekContext, SeekFormat, SeekIo};
use rustmpeg_util::{AVPacket, AVERROR_EOF};

use crate::demux::FlacDemuxer;

/// `SEEK_CUR`.
const SEEK_CUR: i32 = 1;
/// `AVERROR(EINVAL)`.
const AVERROR_EINVAL: i32 = -22;

/// [`SeekIo`] over an [`AvioRead`] (C reaches the demuxer's IO as `s->pb`).
pub struct AvioSeek<'a> {
    pub io: &'a mut dyn AvioRead,
}

impl SeekIo for AvioSeek<'_> {
    fn seek(&mut self, offset: i64, whence: i32) -> i64 {
        match self.io.avio_seek(offset, whence) {
            Ok(p) => p,
            Err(e) => i64::from(e),
        }
    }

    fn read(&mut self, buf: &mut [u8]) -> i32 {
        match self.io.avio_read(buf) {
            Ok(n) => n as i32,
            Err(e) => e,
        }
    }

    fn size(&mut self) -> i64 {
        self.io.avio_size()
    }
}

/// [`AvioRead`] over a [`SeekIo`], tracking the current position.
pub struct SeekIoAvio<'a> {
    io: &'a mut dyn SeekIo,
    pos: i64,
    size: i64,
}

impl<'a> SeekIoAvio<'a> {
    /// Wrap `io`, querying the current position with `SEEK_CUR`.
    pub fn new(io: &'a mut dyn SeekIo) -> Self {
        let size = io.size();
        let pos = io.seek(0, SEEK_CUR).max(0);
        Self { io, pos, size }
    }
}

impl AvioRead for SeekIoAvio<'_> {
    fn avio_read(&mut self, buf: &mut [u8]) -> Result<usize, i32> {
        let n = self.io.read(buf);
        if n < 0 {
            Err(n)
        } else {
            self.pos += i64::from(n);
            Ok(n as usize)
        }
    }

    fn avio_read_line(&mut self, buf: &mut [u8]) -> Result<usize, i32> {
        let mut n = 0usize;
        while n < buf.len() {
            let mut b = [0u8; 1];
            let r = self.io.read(&mut b);
            if r < 0 {
                return Err(r);
            }
            if r == 0 {
                break;
            }
            self.pos += 1;
            buf[n] = b[0];
            n += 1;
            if b[0] == b'\n' {
                break;
            }
        }
        Ok(n)
    }

    fn avio_seek(&mut self, offset: i64, whence: i32) -> Result<i64, i32> {
        let p = self.io.seek(offset, whence);
        if p < 0 {
            Err(i32::try_from(p).unwrap_or(-1))
        } else {
            self.pos = p;
            Ok(p)
        }
    }

    fn avio_tell(&mut self) -> i64 {
        self.pos
    }

    fn avio_size(&self) -> i64 {
        self.size
    }

    fn avio_eof(&self) -> bool {
        self.pos >= self.size
    }
}

/// The FLAC demuxer vtable (`AVInputFormat` callbacks) for `seek.c`.
pub struct FlacSeekFormat<'a> {
    pub demux: &'a mut FlacDemuxer,
    pub ctx: &'a mut AVFormatContext,
    /// Set once [`SeekFormat::read_timestamp`] (`flac_read_timestamp`) ran,
    /// so the caller knows the selected timestamp lives in the seek context's
    /// `cur_dts` (the `read_seek` path sets the demuxer state itself).
    pub used_timestamp: bool,
}

impl SeekFormat for FlacSeekFormat<'_> {
    fn caps(&self) -> SeekCaps {
        // ff_flac_demuxer: read_seek (flac_seek), read_timestamp
        // (flac_read_timestamp), read_packet (ff_raw_read_partial_packet);
        // no read_seek2.
        SeekCaps {
            read_seek: true,
            read_seek2: false,
            read_timestamp: true,
            read_packet: true,
        }
    }

    fn iformat_flags(&self) -> i32 {
        // ff_flac_demuxer.p.flags = AVFMT_GENERIC_INDEX
        AVFMT_GENERIC_INDEX
    }

    fn read_seek(
        &mut self,
        _s: &mut SeekContext,
        io: &mut dyn SeekIo,
        _stream_index: i32,
        timestamp: i64,
        flags: i32,
    ) -> i32 {
        let mut avio = SeekIoAvio::new(io);
        match self
            .demux
            .read_seek_flags(self.ctx, &mut avio, timestamp, flags)
        {
            Ok(()) => 0,
            Err(e) => e,
        }
    }

    fn read_timestamp(
        &mut self,
        _s: &mut SeekContext,
        io: &mut dyn SeekIo,
        stream_index: i32,
        pos: &mut i64,
        pos_limit: i64,
    ) -> i64 {
        self.used_timestamp = true;
        let mut avio = SeekIoAvio::new(io);
        self.demux
            .read_timestamp(self.ctx, &mut avio, stream_index, pos, pos_limit)
    }

    fn read_packet(
        &mut self,
        _s: &mut SeekContext,
        io: &mut dyn SeekIo,
        pkt: &mut AVPacket,
    ) -> i32 {
        // ff_raw_read_partial_packet(): av_new_packet(raw_packet_size),
        // pkt->pos = avio_tell(), pkt->stream_index = 0,
        // avio_read_partial(), av_shrink_packet().
        let size = self.demux.raw_packet_size;
        if size <= 0 {
            return AVERROR_EINVAL;
        }
        let pos = io.seek(0, SEEK_CUR);
        let mut data = vec![0u8; size as usize];
        let n = io.read(&mut data);
        if n < 0 {
            return n;
        }
        if n == 0 {
            // avio_read_partial() reports AVERROR_EOF at end of file.
            return AVERROR_EOF;
        }
        data.truncate(n as usize);
        *pkt = AVPacket::new(&data);
        pkt.pos = pos.max(0);
        pkt.stream_index = 0;
        n
    }
}
