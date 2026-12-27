//! DHAV (Dahua Video DAV) demuxer - port of `libavformat/dhav.c`
//! (`ff_dhav_demuxer`, `FFmpeg` release/9.1).
//!
//! A DHAV file is a sequence of chunks, each starting with the big-endian tag
//! `"DHAV"` and ending with a little-endian `"dhav"` footer:
//!
//! ```text
//! [0..4)     "DHAV" (big-endian tag)
//! [4..5)     type: 0xfd video key, 0xfc video non-key, 0xf0 audio,
//!            0xf1 skip (no packet)
//! [5..6)     subtype
//! [6..7)     channel
//! [7..8)     frame subnumber
//! [8..12)    frame number (u32le)
//! [12..16)   frame length (u32le, total chunk size incl. the 8-byte footer)
//! [16..20)   packed date (u32le, see get_timeinfo)
//! [20..22)   timestamp (u16le, ms within the second)
//! [22..23)   extension length
//! [23..24)   checksum (skipped)
//! [24..24+ext_length)  extension records (parse_ext)
//! [..)       payload
//! [..+8)     "dhav" (u32le tag) + frame length (u32le)
//! ```
//!
//! The extension records carry the stream parameters: 0x80/0x82 set the video
//! width/height, 0x81 the video codec and frame rate, 0x83/0x8c the audio
//! channels/codec/sample rate. Streams are created lazily from the first
//! `0xfd`/`0xf0` chunk (`AVFMTCTX_NOHEADER`); the packet PTS is the packed
//! date in ms plus the timestamp delta within the second (65535 wrap).
//!
//! The file may start with a 0x400-byte `"DAHUA"` header. `get_duration()`
//! scans the last 1 MiB backwards for the final `"dhav"` footer and subtracts
//! the first chunk's date from the last chunk's date (ms). There is no DHAV
//! muxer in `FFmpeg` 9.1: fixtures are crafted from the chunk layout and
//! checked against ffprobe 9.1.
//!
//! Documented limits of the safe port:
//! * `AVFMTCTX_NOHEADER` and the `avpriv_request_sample` logs are not modelled
//!   (the local `AVFormatContext` has no `ctx_flags`; the logs are not
//!   observable in the demux output).
//! * The per-stream `DHAVStream` state lives in the demuxer (the local
//!   `AVStream` has no accessible `priv_data`).
//! * `ffio_ensure_seekback`/`ffio_read_size` are exact reads on the seekable
//!   in-memory AVIO; the non-seekable `avio_skip` fallback reads and discards.
//! * `dhav_read_seek` is not ported: it walks `FFStream.index_entries`, which
//!   the local `AVStream` does not carry, so the trait's default `read_seek`
//!   (an error) is used.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avformat::avpriv_set_pts_info;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{
    AVERROR_EOF, AVERROR_INVALIDDATA, AV_NOPTS_VALUE, AVPacket, AVRational, av_rescale, av_timegm,
    pkt_flag, Tm,
};

use crate::avio_ext::{EofTracked, avio_r8, avio_rl16, avio_rl32};
use crate::pcm::av_get_packet;

/// `MKTAG('d','h','a','v')` (little-endian fourcc).
const DHAV_TAG: u32 = u32::from_le_bytes(*b"dhav");
/// `MAX_DURATION_BUFFER_SIZE`.
const MAX_DURATION_BUFFER_SIZE: i64 = 1024 * 1024;

/// `sample_rates[]`.
const SAMPLE_RATES: [u32; 13] = [
    8000, 4000, 8000, 11025, 16000, 20000, 22050, 32000, 44100, 48000, 96000, 192000, 64000,
];

/// `dhav_probe`, reading the zero-padded probe buffer like the C code does.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let b = |i: usize| data.get(i).copied().unwrap_or(0);
    if b(0) == b'D' && b(1) == b'A' && b(2) == b'H' && b(3) == b'U' && b(4) == b'A' {
        return 100; // AVPROBE_SCORE_MAX
    }
    if b(0) != b'D' || b(1) != b'H' || b(2) != b'A' || b(3) != b'V' {
        return 0;
    }
    match b(4) {
        0xf0 | 0xf1 | 0xfc | 0xfd => 100, // AVPROBE_SCORE_MAX
        _ => 0,
    }
}

/// `get_timeinfo`: unpack the 32-bit date into a `struct tm`.
fn get_timeinfo(date: u32) -> Tm {
    let sec = date & 0x3F;
    let min = (date >> 6) & 0x3F;
    let hour = (date >> 12) & 0x1F;
    let day = (date >> 17) & 0x1F;
    let month = (date >> 22) & 0x0F;
    let year = ((date >> 26) & 0x3F) + 2000;
    Tm {
        tm_year: year as i32 - 1900,
        tm_mon: month as i32 - 1,
        tm_mday: day as i32,
        tm_hour: hour as i32,
        tm_min: min as i32,
        tm_sec: sec as i32,
        ..Tm::default()
    }
}

/// `avio_skip` (`avio_seek(offset, SEEK_CUR)`), returning the new position.
fn avio_skip(io: &mut dyn AvioRead, offset: i64) -> Result<i64, i32> {
    if let Ok(pos) = io.avio_seek(offset, 1) {
        return Ok(pos);
    }
    // Non-seekable fallback: read and discard.
    let mut left = offset;
    let mut buf = [0u8; 64];
    while left > 0 {
        let n = buf.len().min(left as usize);
        match io.avio_read(&mut buf[..n]) {
            Ok(0) | Err(_) => break,
            Ok(read) => left -= read as i64,
        }
    }
    Ok(io.avio_tell())
}

/// `ffio_read_size`: read exactly `buf.len()` bytes or fail.
fn read_size(io: &mut dyn AvioRead, buf: &mut [u8]) -> Result<(), i32> {
    let size = buf.len();
    match io.avio_read(buf) {
        Ok(n) if n == size => Ok(()),
        Ok(_) => Err(AVERROR_INVALIDDATA),
        Err(e) if e == AVERROR_EOF => Err(AVERROR_INVALIDDATA),
        Err(e) => Err(e),
    }
}

/// `DHAVContext`.
#[derive(Debug, Default)]
struct DhavContext {
    typ: u32,
    subtype: u32,
    channel: u32,
    frame_subnumber: u32,
    frame_number: u32,
    date: u32,
    timestamp: u32,
    width: i32,
    height: i32,
    video_codec: i32,
    frame_rate: i32,
    audio_channels: i32,
    audio_codec: i32,
    sample_rate: i32,
    last_good_pos: i64,
    duration: i64,
    video_stream_index: i32,
    audio_stream_index: i32,
}

/// `DHAVStream` (per-stream private state).
#[derive(Debug, Default, Clone, Copy)]
struct DhavStream {
    last_frame_number: i64,
    last_timestamp: i64,
    last_time: i64,
    pts: i64,
}

/// `parse_ext`.
fn parse_ext(ctx: &mut DhavContext, io: &mut dyn AvioRead, length: i32) -> Result<(), i32> {
    let mut length = length;
    let mut ret: i64 = 0;

    while length > 0 {
        let typ = avio_r8(io);
        let index;

        match typ {
            0x80 => {
                ret = avio_skip(io, 1)?;
                ctx.width = 8 * avio_r8(io) as i32;
                ctx.height = 8 * avio_r8(io) as i32;
                length -= 4;
            }
            0x81 => {
                ret = avio_skip(io, 1)?;
                ctx.video_codec = avio_r8(io) as i32;
                ctx.frame_rate = avio_r8(io) as i32;
                length -= 4;
            }
            0x82 => {
                ret = avio_skip(io, 3)?;
                ctx.width = avio_rl16(io) as i32;
                ctx.height = avio_rl16(io) as i32;
                length -= 8;
            }
            0x83 => {
                ctx.audio_channels = avio_r8(io) as i32;
                ctx.audio_codec = avio_r8(io) as i32;
                index = avio_r8(io);
                if index < SAMPLE_RATES.len() as u32 {
                    ctx.sample_rate = SAMPLE_RATES[index as usize] as i32;
                } else {
                    ctx.sample_rate = 8000;
                }
                length -= 4;
            }
            0x88 => {
                ret = avio_skip(io, 7)?;
                length -= 8;
            }
            0x8c => {
                // C assigns ret here but overwrites it before the error check,
                // so the first avio_skip() error is not propagated.
                let _ = avio_skip(io, 1);
                ctx.audio_channels = avio_r8(io) as i32;
                ctx.audio_codec = avio_r8(io) as i32;
                index = avio_r8(io);
                if index < SAMPLE_RATES.len() as u32 {
                    ctx.sample_rate = SAMPLE_RATES[index as usize] as i32;
                } else {
                    ctx.sample_rate = 8000;
                }
                ret = avio_skip(io, 3)?;
                length -= 8;
            }
            0x91 | 0x92 | 0x93 | 0x95 | 0x9a | 0x9b | 0xb3 => {
                ret = avio_skip(io, 7)?;
                length -= 8;
            }
            0x84 | 0x85 | 0x8b | 0x94 | 0x96 | 0xa0 | 0xb2 | 0xb4 => {
                ret = avio_skip(io, 3)?;
                length -= 4;
            }
            _ => {
                // av_log(s, AV_LOG_INFO, "Unknown type: %X, skipping rest of header.\n", type);
                ret = avio_skip(io, i64::from(length) - 1)?;
                length = 0;
            }
        }

        if ret < 0 {
            return Err(ret as i32);
        }
    }

    Ok(())
}

/// `read_chunk`.
fn read_chunk(ctx: &mut DhavContext, io: &mut dyn AvioRead) -> Result<i32, i32> {
    if io.avio_eof() {
        return Err(AVERROR_EOF);
    }

    // C: while (avio_r8 != 'D' || avio_r8 != 'H' || avio_r8 != 'A' || avio_r8 != 'V').
    // The || short-circuits, so each byte is only read while the previous ones
    // matched (a non-overlapping resync scan).
    'resync: loop {
        if avio_r8(io) == u32::from(b'D')
            && avio_r8(io) == u32::from(b'H')
            && avio_r8(io) == u32::from(b'A')
            && avio_r8(io) == u32::from(b'V')
        {
            break 'resync;
        }
        if io.avio_eof() {
            return Err(AVERROR_EOF);
        }
    }

    let start = io.avio_tell() - 4;
    ctx.last_good_pos = start;
    ctx.typ = avio_r8(io);
    ctx.subtype = avio_r8(io);
    ctx.channel = avio_r8(io);
    ctx.frame_subnumber = avio_r8(io);
    ctx.frame_number = avio_rl32(io);
    let frame_length = avio_rl32(io) as i32;
    ctx.date = avio_rl32(io);

    if frame_length < 24 {
        return Err(AVERROR_INVALIDDATA);
    }
    if ctx.typ == 0xf1 {
        let ret = avio_skip(io, i64::from(frame_length - 20))?;
        return Ok(if ret < 0 { ret as i32 } else { 0 });
    }

    ctx.timestamp = avio_rl16(io);
    let ext_length = avio_r8(io);
    let _ = avio_skip(io, 1); // checksum

    parse_ext(ctx, io, ext_length as i32)?;

    let end = io.avio_tell();

    Ok((i64::from(frame_length) - 8 - (end - start)) as i32)
}

/// `get_duration`.
///
/// The C `s->pb->seekable & AVIO_SEEKABLE_NORMAL` guard is modelled by the
/// `start_pos > size - 20` check: a non-seekable source reports a size <= 0.
fn get_duration(io: &mut dyn AvioRead) -> i64 {
    let start_pos = io.avio_tell();
    let size = io.avio_size();
    if start_pos < 0 || start_pos > size - 20 {
        return 0;
    }

    let ret = get_duration_inner(io, size);
    // fail: avio_seek(s->pb, start_pos, SEEK_SET);
    let _ = io.avio_seek(start_pos, 0);
    ret
}

fn get_duration_inner(io: &mut dyn AvioRead, size: i64) -> i64 {
    let mut pos: i64 = -1;

    let _ = avio_skip(io, 16);
    let date = avio_rl32(io);
    let timeinfo = get_timeinfo(date);
    let start = av_timegm(&timeinfo) * 1000;

    let buffer_size = MAX_DURATION_BUFFER_SIZE.min(size);
    let buffer_pos = size - buffer_size;
    let _ = io.avio_seek(buffer_pos, 0);
    let mut buffer = vec![0u8; buffer_size as usize];
    if read_size(io, &mut buffer).is_err() {
        return 0;
    }

    let mut offset = buffer_size - 8;
    while offset > 0 {
        let off = offset as usize;
        let tag = u32::from_le_bytes(buffer[off..off + 4].try_into().unwrap());
        if tag == DHAV_TAG {
            let seek_back =
                i64::from(u32::from_le_bytes(buffer[off + 4..off + 8].try_into().unwrap()));
            pos = buffer_pos + offset - seek_back + 8;
            break;
        } else {
            offset -= 9;
        }
    }

    if pos < buffer_pos || pos - buffer_pos > buffer_size - 20 {
        return 0;
    }

    let date_off = (pos - buffer_pos) as usize + 16;
    let date = u32::from_le_bytes(buffer[date_off..date_off + 4].try_into().unwrap());
    let timeinfo = get_timeinfo(date);

    av_timegm(&timeinfo) * 1000 - start
}

/// `get_pts`.
fn get_pts(ctx: &DhavContext, streams: &mut [DhavStream], stream_index: i32) -> i64 {
    let dst = &mut streams[stream_index as usize];
    let timeinfo = get_timeinfo(ctx.date);
    let t = av_timegm(&timeinfo);
    if dst.last_time == t {
        let mut diff = i64::from(ctx.timestamp) - dst.last_timestamp;
        if diff < 0 {
            diff += 65535;
        }
        if diff == 0 && ctx.frame_rate != 0 {
            diff = av_rescale(
                i64::from(ctx.frame_number) - dst.last_frame_number,
                1000,
                i64::from(ctx.frame_rate),
            );
        }
        dst.pts += diff;
    } else {
        dst.pts = t * 1000;
    }

    dst.last_time = t;
    dst.last_timestamp = i64::from(ctx.timestamp);
    dst.last_frame_number = i64::from(ctx.frame_number);

    dst.pts
}

/// DHAV demuxer (`ff_dhav_demuxer`).
#[derive(Debug, Default)]
pub struct DhavDemuxer {
    /// Sticky `AVIOContext.eof_reached`.
    eof: bool,
    ctx: DhavContext,
    /// Per-stream `DHAVStream` state, indexed by stream index.
    streams: Vec<DhavStream>,
}

impl DhavDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl InputFormat for DhavDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "dhav"
    }

    fn long_name(&self) -> &'static str {
        "Video DAV"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        ctx.format_name = "dhav".to_string();
        ctx.format_long_name = "Video DAV".to_string();

        // ffio_ensure_seekback(s->pb, 5): a no-op for seekable IO.
        // ffio_read_size(s->pb, signature, sizeof(signature)).
        let mut signature = [0u8; 5];
        read_size(io, &mut signature)?;

        if signature.starts_with(b"DAHUA") {
            let _ = avio_skip(io, 0x400 - 5);
            self.ctx.last_good_pos = io.avio_tell();
        } else if signature.starts_with(b"DHAV") {
            let _ = io.avio_seek(-5, 1);
            self.ctx.last_good_pos = io.avio_tell();
        } else {
            // else if (s->pb->seekable): the local AVIO sources are seekable;
            // a non-seekable source makes avio_seek fail, which the C code
            // ignores here too.
            let size = io.avio_size();
            let _ = io.avio_seek(size - 8, 0);
            while avio_rl32(io) == DHAV_TAG {
                let seek_back = avio_rl32(io).wrapping_add(8) as i32;
                if seek_back < 9 {
                    break;
                }
                self.ctx.last_good_pos = io.avio_tell();
                if let Err(e) = io.avio_seek(-i64::from(seek_back), 1) {
                    return Err(e);
                }
            }
            let _ = io.avio_seek(self.ctx.last_good_pos, 0);
        }

        self.ctx.duration = get_duration(io);
        self.ctx.last_good_pos = io.avio_tell();
        // s->ctx_flags |= AVFMTCTX_NOHEADER: streams are created lazily, and
        // the local AVFormatContext has no ctx_flags field.
        self.ctx.video_stream_index = -1;
        self.ctx.audio_stream_index = -1;
        self.streams.clear();

        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let mut io = EofTracked::new(io, &mut self.eof);

        loop {
            // retry:
            let ret: i32 = loop {
                match read_chunk(&mut self.ctx, &mut io) {
                    Ok(0) => continue, // while ((ret = read_chunk(s)) == 0)
                    Ok(n) => break n,
                    Err(e) => return Err(e),
                }
            };

            if self.ctx.typ == 0xfd && self.ctx.video_stream_index == -1 {
                let st = ctx.new_stream();
                st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
                st.codecpar.codec_id = match self.ctx.video_codec {
                    0x1 => AV_CODEC_ID_MPEG4,
                    0x3 => AV_CODEC_ID_MJPEG,
                    0x2 | 0x4 | 0x8 => AV_CODEC_ID_H264,
                    0xc => AV_CODEC_ID_HEVC,
                    // avpriv_request_sample(s, "Unknown video codec %X", ...): log only.
                    _ => AV_CODEC_ID_NONE,
                };
                st.duration = self.ctx.duration;
                st.codecpar.width = self.ctx.width;
                st.codecpar.height = self.ctx.height;
                st.avg_frame_rate = AVRational::new(self.ctx.frame_rate, 1);
                self.streams.push(DhavStream {
                    last_frame_number: 0,
                    last_timestamp: 0,
                    last_time: AV_NOPTS_VALUE,
                    pts: 0,
                });
                self.ctx.video_stream_index = st.index;
                avpriv_set_pts_info(st, 64, 1, 1000);
            } else if self.ctx.typ == 0xf0 && self.ctx.audio_stream_index == -1 {
                let st = ctx.new_stream();
                st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
                st.codecpar.codec_id = match self.ctx.audio_codec {
                    0x07 => AV_CODEC_ID_PCM_S8,
                    0x0c | 0x10 => AV_CODEC_ID_PCM_S16LE,
                    0x0a | 0x16 => AV_CODEC_ID_PCM_MULAW,
                    0x0e => AV_CODEC_ID_PCM_ALAW,
                    0x1a => AV_CODEC_ID_AAC,
                    0x1f => AV_CODEC_ID_MP2,
                    0x21 => AV_CODEC_ID_MP3,
                    0x0d => AV_CODEC_ID_ADPCM_MS,
                    // avpriv_request_sample(s, "Unknown audio codec %X", ...): log only.
                    _ => AV_CODEC_ID_NONE,
                };
                st.duration = self.ctx.duration;
                st.codecpar.ch_layout.nb_channels = self.ctx.audio_channels;
                st.codecpar.sample_rate = self.ctx.sample_rate;
                self.streams.push(DhavStream {
                    last_frame_number: 0,
                    last_timestamp: 0,
                    last_time: AV_NOPTS_VALUE,
                    pts: 0,
                });
                self.ctx.audio_stream_index = st.index;
                avpriv_set_pts_info(st, 64, 1, 1000);
            }

            let stream_index = if self.ctx.typ == 0xf0 {
                self.ctx.audio_stream_index
            } else {
                self.ctx.video_stream_index
            };
            if stream_index < 0 {
                let _ = avio_skip(&mut io, i64::from(ret));
                if avio_rl32(&mut io) == DHAV_TAG {
                    let _ = avio_skip(&mut io, 4);
                }
                continue; // goto retry
            }

            let mut pkt = av_get_packet(&mut io, ret)?;
            pkt.stream_index = stream_index;
            if self.ctx.typ != 0xfc {
                pkt.flags |= pkt_flag::KEY;
            }
            pkt.duration = 1;
            pkt.pts = get_pts(&self.ctx, &mut self.streams, stream_index);
            pkt.pos = self.ctx.last_good_pos;
            if avio_rl32(&mut io) == DHAV_TAG {
                let _ = avio_skip(&mut io, 4);
            }

            return Ok(pkt);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pack_date(year: i32, month: u32, day: u32, hour: u32, min: u32, sec: u32) -> u32 {
        (((year - 2000) as u32) << 26)
            | (month << 22)
            | (day << 17)
            | (hour << 12)
            | (min << 6)
            | sec
    }

    #[test]
    fn probe_scores() {
        let probe = |data: &[u8]| probe_bytes(data);
        assert_eq!(probe(b""), 0);
        assert_eq!(probe(b"XXXX"), 0);
        assert_eq!(probe(b"DHAV"), 0); // no type byte (zero padding)
        assert_eq!(probe(b"DHAV\x00"), 0);
        assert_eq!(probe(b"DHAV\xf0"), 100);
        assert_eq!(probe(b"DHAV\xf1"), 100);
        assert_eq!(probe(b"DHAV\xfc"), 100);
        assert_eq!(probe(b"DHAV\xfd"), 100);
        assert_eq!(probe(b"DAHUA"), 100);
        assert_eq!(probe(b"DAHUA\x00rest"), 100);
        // "DAHUA" wins over the DHAV branch even with a bad type byte
        assert_eq!(probe(b"DAHUA\x00"), 100);
    }

    #[test]
    fn timeinfo_packing() {
        // 2023-11-14 22:13:20
        let tm = get_timeinfo(pack_date(2023, 11, 14, 22, 13, 20));
        assert_eq!(tm.tm_year, 123);
        assert_eq!(tm.tm_mon, 10);
        assert_eq!(tm.tm_mday, 14);
        assert_eq!(tm.tm_hour, 22);
        assert_eq!(tm.tm_min, 13);
        assert_eq!(tm.tm_sec, 20);
        // av_timegm of that date is 1700000000 (2023-11-14T22:13:20Z)
        assert_eq!(av_timegm(&tm), 1_700_000_000);
        // all-zero date -> 2000-00-00 00:00:00 (month 0 -> tm_mon -1)
        let tm = get_timeinfo(0);
        assert_eq!((tm.tm_year, tm.tm_mon, tm.tm_mday), (100, -1, 0));
    }
}
