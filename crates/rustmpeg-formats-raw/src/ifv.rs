//! IFV CCTV DVR demuxer - port of `libavformat/ifv.c` (`ff_ifv_demuxer`,
//! FFmpeg release/9.1).
//!
//! Layout (little-endian):
//!
//! ```text
//! [0x000..0x011)  17-byte magic 11 d2 d3 ab ba a9 cf 11 8e e6 00 c0 0c 20 53 65 44
//! [0x034..0x038)  creation time (u32 seconds since the Unix epoch)
//! [0x05c..0x05e)  width  (u16)
//! [0x05e..0x060)  height (u16)
//! [0x068..0x06c)  video codec tag ("H264"; anything else is a log-only
//!                 avpriv_request_sample)
//! [0x098..0x09c)  audio sample rate (u32)
//! [0x09c..0x0a0)  audio codec tag: "GRAW" = PCM S16LE mono audio present,
//!                 "PCMU" = no audio; anything else is a log-only
//!                 avpriv_request_sample (no audio)
//! [0x0e4..0x0e8)  total video frames (u32)
//! [0x0e8..0x0ec)  total audio frames (u32)
//! [0x0f8..)       video index: 28-byte entries
//!                 (pos u32, size u32, 8 skipped, timestamp u32, 8 skipped)
//! [0x14918..)     audio index: 24-byte entries
//!                 (pos u32, size u32, 8 skipped, timestamp u32, 4 skipped)
//! [data..)        packet payloads referenced by (pos, size)
//! ```
//!
//! The index tables can be extended while the file is still being written
//! (DVR recording): when the entries read so far are exhausted, `read_packet`
//! parses a continuation block at the current file position - 0x1c skipped
//! bytes, the numbers of *additional* video/audio frames (u32 each), 0xc
//! skipped bytes when audio is present (0x10 otherwise) - followed by the new
//! index entries. The continuation block sits right after the last packet of
//! the previous block (in timestamp order), which is where the demuxer's
//! cursor happens to be.
//!
//! Packets are emitted in timestamp order across the video and audio streams
//! (strict `<` on the timestamps, so video wins ties). `pts`/`pos` come from
//! the index entry; `dts`, `duration` and the flags stay at the packet
//! defaults (the index entries are added with flags = 0, so no keyframe
//! flag), and the packet time base is not set (demuxers do not set it
//! upstream).
//!
//! There is no IFV muxer in FFmpeg 9.1, so fixtures are crafted from the
//! header/index logic and checked against ffprobe 9.1.
//!
//! ## AVIO model
//!
//! The demuxer reads through `avio_skip`/`avio_feof`, whose C semantics are
//! stateful: a short forward seek (past EOF but within `SHORT_SEEK_THRESHOLD`
//! = 32768 of the buffer end) fails with `AVERROR_EOF`, sets the sticky
//! `eof_reached` flag and leaves the position untouched, while a successful
//! seek clears the flag. The local `AvioRead` is stateless, so the flag lives
//! in the demuxer and the seek helpers below reproduce the observable outcome
//! (the same model as the WavArc port). `avio_feof` is
//! `eof_reached || io.avio_eof()`.
//!
//! ## Harness limits
//!
//! * After extending the index the C `read_packet` returns 0 without touching
//!   the packet; `ff_read_packet()` emits that as an empty packet (ffprobe
//!   prints one `pts=N/A size=0` packet per continuation block), so the port
//!   returns `Ok(AVPacket::new(&[]))` there.
//! * `read_seek` ignores `stream_index`/`flags` upstream and searches every
//!   stream with `AVSEEK_FLAG_ANY`; the local trait has no flags argument, so
//!   `AVSEEK_FLAG_ANY` is hardcoded.
//! * `avpriv_request_sample` (unknown video/audio codec tag) only logs.
//! * `parse_header` cannot fail upstream (the AVIO readers return 0 at EOF);
//!   it returns `()` here.
//! * A file whose index ends exactly on an entry boundary while claiming more
//!   entries makes C read one bogus zero entry before failing (the buffer
//!   refill that would set `eof_reached` never happens); the stateless local
//!   IO reports EOF one entry earlier. Fixtures avoid that shape.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::ChannelLayout;
use rustmpeg_format_core::avio::{AVSEEK_FLAG_ANY, AvioRead};
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::opt::av_dict_set;
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational};

use crate::avio_ext::{avio_rl16, avio_rl32};
use crate::idx::{IndexEntry, StreamIndex};
use crate::pcm::av_get_packet;

/// `ifv_magic` (ifv.c): the 17-byte probe magic.
pub const IFV_MAGIC: &[u8; 17] = &[
    0x11, 0xd2, 0xd3, 0xab, 0xba, 0xa9, 0xcf, 0x11, 0x8e, 0xe6, 0x00, 0xc0, 0x0c, 0x20, 0x53,
    0x65, 0x44,
];
/// `AVPROBE_SCORE_MAX` (avformat.h).
const AVPROBE_SCORE_MAX: i32 = 100;
/// `MKTAG('H','2','6','4')`.
const VID_MAGIC_H264: u32 = 0x3436_3248;
/// `MKTAG('G','R','A','W')`.
const AUD_MAGIC_GRAW: u32 = 0x5741_5247;
/// `MKTAG('P','C','M','U')`.
const AUD_MAGIC_PCMU: u32 = 0x554d_4350;
/// `avio_seek(s->pb, 0xf8, SEEK_SET)`: the video index table.
const VIDEO_INDEX_OFFSET: i64 = 0xf8;
/// `avio_seek(s->pb, 0x14918, SEEK_SET)`: the audio index table.
const AUDIO_INDEX_OFFSET: i64 = 0x14918;
/// `SHORT_SEEK_THRESHOLD` (aviobuf.c).
const SHORT_SEEK_THRESHOLD: i64 = 32768;
/// `avpriv_set_pts_info(st, 32, 1, 1000)` time base.
const IFV_TIME_BASE: AVRational = AVRational { num: 1, den: 1000 };

/// `ifv_probe`: `memcmp(p->buf, ifv_magic, sizeof(ifv_magic)) == 0`.
///
/// The C probe buffer is zero-padded past `buf_size`, but `ifv_magic` has a
/// non-zero byte at every position past its single zero (index 10), so only a
/// full 17-byte match can score.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let n = IFV_MAGIC.len().min(data.len());
    if data[..n] == IFV_MAGIC[..n] && n == IFV_MAGIC.len() {
        AVPROBE_SCORE_MAX
    } else {
        0
    }
}

/// Days since the Unix epoch -> (year, month, day), Howard Hinnant's
/// `civil_from_days`.
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

/// `ff_dict_set_timestamp()` (utils.c): UTC `%Y-%m-%dT%H:%M:%S.%06dZ`.
fn dict_set_timestamp(
    dict: &mut Option<rustmpeg_util::opt::AVDictionary>,
    key: &str,
    timestamp: i64,
) {
    let microsecs = (timestamp % 1_000_000) as i32;
    let seconds = timestamp / 1_000_000 - i64::from(microsecs < 0);
    let days = seconds.div_euclid(86400);
    let sod = seconds.rem_euclid(86400);
    let (y, mo, d) = civil_from_days(days);
    let (h, mi, se) = (sod / 3600, (sod % 3600) / 60, sod % 60);
    let micro = microsecs + i32::from(microsecs < 0) * 1_000_000;
    let buf = format!("{y:04}-{mo:02}-{d:02}T{h:02}:{mi:02}:{se:02}.{micro:06}Z");
    av_dict_set(dict, Some(key), Some(&buf), 0);
}

/// `avio_skip` = `avio_seek(offset, SEEK_CUR)` plus the `AVIOContext` EOF
/// state.
///
/// The C AVIO layer satisfies short forward seeks by reading through its
/// buffer (`SHORT_SEEK_THRESHOLD` = 32768 in aviobuf.c). When that read hits
/// EOF the seek fails, sets `eof_reached` and leaves the buffer position
/// untouched. Longer seeks go to the protocol, which may move past EOF. The
/// local `AvioRead` is unbuffered, so reproduce the observable outcome with
/// `avio_size()` (the buffer is assumed to start at 0, as it does for this
/// demuxer's sequential index reads).
fn avio_skip(io: &mut dyn AvioRead, eof_reached: &mut bool, offset: i64) {
    if offset == 0 {
        return;
    }
    let cur = io.avio_tell();
    let size = io.avio_size();
    if offset > 0 && size >= 0 {
        let target = cur.saturating_add(offset);
        if target > size && target <= size.saturating_add(SHORT_SEEK_THRESHOLD) {
            // avio_seek()'s read-forward path failed at EOF without
            // advancing; eof_reached stays set until a successful seek.
            *eof_reached = true;
            return;
        }
    }
    if io.avio_seek(offset, 1).is_ok() {
        *eof_reached = false;
        return;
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
    if left > 0 {
        // avio_seek()'s read-forward path sets eof_reached when it cannot
        // reach the target.
        *eof_reached = true;
    }
}

/// `avio_seek(target, SEEK_SET)` plus the `AVIOContext` EOF state (same model
/// as [`avio_skip`]).
fn avio_seek_set(io: &mut dyn AvioRead, eof_reached: &mut bool, target: i64) {
    let size = io.avio_size();
    if size >= 0 && target > size && target <= size.saturating_add(SHORT_SEEK_THRESHOLD) {
        *eof_reached = true;
        return;
    }
    if io.avio_seek(target, 0).is_ok() {
        *eof_reached = false;
    }
}

/// `avio_feof`: the sticky EOF state of the AVIO layer (or the raw position
/// at/after EOF).
fn avio_feof(io: &dyn AvioRead, eof_reached: bool) -> bool {
    eof_reached || io.avio_eof()
}

/// `read_index(AVFormatContext *s, enum AVMediaType frame_type,
/// uint32_t start_index)`: reads the index entries `[start_index, end_index)`
/// into `index`. `video` selects the per-entry trailing skip (8 bytes for
/// video, 4 for audio).
fn read_index(
    index: &mut StreamIndex,
    io: &mut dyn AvioRead,
    eof_reached: &mut bool,
    start_index: u32,
    end_index: u32,
    video: bool,
) -> Result<(), i32> {
    let mut i = start_index;
    while i < end_index {
        if avio_feof(io, *eof_reached) {
            return Err(AVERROR_EOF);
        }
        let pos = i64::from(avio_rl32(io));
        let size = i64::from(avio_rl32(io));
        avio_skip(io, eof_reached, 8);
        let timestamp = i64::from(avio_rl32(io));

        // av_add_index_entry(st, pos, timestamp, size, 0, 0): the int64_t
        // size truncates to the int parameter like C.
        let ret = index.add(pos, timestamp, size as i32, 0, 0);
        if ret < 0 {
            return Err(ret);
        }

        avio_skip(io, eof_reached, if video { 8 } else { 4 });
        i += 1;
    }
    Ok(())
}

/// IFV demuxer (`ff_ifv_demuxer`).
///
/// Upstream keeps the chunk index in `AVStream.index_entries`; the Rust
/// context has no index storage, so it lives in the demuxer (same entries,
/// same order, used only to read packets back).
#[derive(Debug, Default)]
pub struct IfvDemuxer {
    /// `IFVContext.next_video_index`.
    next_video_index: u32,
    /// `IFVContext.next_audio_index`.
    next_audio_index: u32,
    /// `IFVContext.total_vframes`.
    total_vframes: u32,
    /// `IFVContext.total_aframes`.
    total_aframes: u32,
    /// `IFVContext.width`.
    width: i32,
    /// `IFVContext.height`.
    height: i32,
    /// `IFVContext.is_audio_present`.
    is_audio_present: bool,
    /// `IFVContext.sample_rate`.
    sample_rate: i32,
    /// `IFVContext.video_stream_index`.
    video_stream_index: i32,
    /// `IFVContext.audio_stream_index`.
    audio_stream_index: i32,
    /// Sticky `AVIOContext.eof_reached` (see the module docs).
    eof_reached: bool,
    /// Video stream index entries (`AVStream.index_entries` upstream).
    video_index: StreamIndex,
    /// Audio stream index entries.
    audio_index: StreamIndex,
}

impl IfvDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `parse_header(AVFormatContext *s)`: cannot fail upstream (the AVIO
    /// readers return 0 at EOF and every skip is best-effort).
    fn parse_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) {
        avio_skip(io, &mut self.eof_reached, 0x34);
        // ff_dict_set_timestamp(&s->metadata, "creation_time",
        //                         avio_rl32(s->pb) * 1000000LL)
        let creation = avio_rl32(io);
        dict_set_timestamp(
            &mut ctx.metadata,
            "creation_time",
            i64::from(creation) * 1_000_000,
        );
        avio_skip(io, &mut self.eof_reached, 0x24);

        self.width = avio_rl16(io) as i32;
        self.height = avio_rl16(io) as i32;

        avio_skip(io, &mut self.eof_reached, 0x8);
        let vid_magic = avio_rl32(io);
        if vid_magic != VID_MAGIC_H264 {
            // avpriv_request_sample(s, "Unknown video codec %x", vid_magic)
            // - log only.
        }

        avio_skip(io, &mut self.eof_reached, 0x2c);
        self.sample_rate = avio_rl32(io) as i32;
        let aud_magic = avio_rl32(io);

        if aud_magic == AUD_MAGIC_GRAW {
            self.is_audio_present = true;
        } else if aud_magic == AUD_MAGIC_PCMU {
            self.is_audio_present = false;
        } else {
            // avpriv_request_sample(s, "Unknown audio codec %x", aud_magic)
            // - log only; is_audio_present keeps its previous value.
        }

        avio_skip(io, &mut self.eof_reached, 0x44);
        self.total_vframes = avio_rl32(io);
        self.total_aframes = avio_rl32(io);
    }
}

impl InputFormat for IfvDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "ifv"
    }

    fn long_name(&self) -> &'static str {
        "IFV CCTV DVR"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        self.video_index = StreamIndex::default();
        self.audio_index = StreamIndex::default();
        self.eof_reached = false;

        self.parse_header(ctx, io);

        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        st.codecpar.codec_id = AV_CODEC_ID_H264;
        st.codecpar.width = self.width;
        st.codecpar.height = self.height;
        st.start_time = 0;
        self.video_stream_index = st.index;
        // avpriv_set_pts_info(st, 32, 1, 1000): av_reduce(1, 1000) is
        // already reduced, so the time base is 1/1000 and wrap bits 32.
        st.time_base = IFV_TIME_BASE;
        st.pts_wrap_bits = 32;

        if self.is_audio_present {
            let st = ctx.new_stream();
            st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
            st.codecpar.codec_id = AV_CODEC_ID_PCM_S16LE;
            // (AVChannelLayout)AV_CHANNEL_LAYOUT_MONO
            st.codecpar.ch_layout = ChannelLayout::from_mask(0x4);
            st.codecpar.sample_rate = self.sample_rate;
            self.audio_stream_index = st.index;
            st.time_base = IFV_TIME_BASE;
            st.pts_wrap_bits = 32;
        }

        /* read video index */
        // avio_seek(s->pb, 0xf8, SEEK_SET): the return value is ignored
        // upstream; a failed seek leaves the position (and eof state).
        avio_seek_set(io, &mut self.eof_reached, VIDEO_INDEX_OFFSET);
        read_index(
            &mut self.video_index,
            io,
            &mut self.eof_reached,
            0,
            self.total_vframes,
            true,
        )?;

        if self.is_audio_present {
            /* read audio index */
            avio_seek_set(io, &mut self.eof_reached, AUDIO_INDEX_OFFSET);
            read_index(
                &mut self.audio_index,
                io,
                &mut self.eof_reached,
                0,
                self.total_aframes,
                false,
            )?;
        }

        self.next_video_index = 0;
        self.next_audio_index = 0;

        ctx.format_name = "ifv".to_string();
        ctx.format_long_name = "IFV CCTV DVR".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let mut ev: Option<IndexEntry> = None;
        let mut ea: Option<IndexEntry> = None;
        let mut e_next: Option<IndexEntry> = None;
        let mut e_next_video = false;

        if self.next_video_index < self.total_vframes {
            let nb_entries = self.video_index.entries().len() as u32;
            if self.next_video_index < nb_entries {
                if let Some(e) = self.video_index.get(self.next_video_index as i32) {
                    ev = Some(*e);
                    e_next = ev;
                    e_next_video = true;
                }
            }
        }

        if self.is_audio_present && self.next_audio_index < self.total_aframes {
            let nb_entries = self.audio_index.entries().len() as u32;
            if self.next_audio_index < nb_entries {
                if let Some(e) = self.audio_index.get(self.next_audio_index as i32) {
                    ea = Some(*e);
                    let take_audio = match ev {
                        None => true,
                        Some(v) => e.timestamp < v.timestamp,
                    };
                    if take_audio {
                        e_next = ea;
                        e_next_video = false;
                    }
                }
            }
        }

        if ev.is_none() {
            if self.is_audio_present && ea.is_none() {
                /* read new video and audio indexes */
                self.next_video_index = self.total_vframes;
                self.next_audio_index = self.total_aframes;

                avio_skip(io, &mut self.eof_reached, 0x1c);
                let vframes = u64::from(self.total_vframes) + u64::from(avio_rl32(io));
                let aframes = u64::from(self.total_aframes) + u64::from(avio_rl32(io));
                if vframes > i32::MAX as u64 || aframes > i32::MAX as u64 {
                    return Err(AVERROR_INVALIDDATA);
                }
                self.total_vframes = vframes as u32;
                self.total_aframes = aframes as u32;
                avio_skip(io, &mut self.eof_reached, 0xc);

                if avio_feof(io, self.eof_reached) {
                    return Err(AVERROR_EOF);
                }

                read_index(
                    &mut self.video_index,
                    io,
                    &mut self.eof_reached,
                    self.next_video_index,
                    self.total_vframes,
                    true,
                )?;
                read_index(
                    &mut self.audio_index,
                    io,
                    &mut self.eof_reached,
                    self.next_audio_index,
                    self.total_aframes,
                    false,
                )?;

                // C returns 0 without touching the packet: ff_read_packet()
                // emits it as an empty packet (stream_index 0, every field at
                // the av_packet_unref default), which ffprobe prints.
                return Ok(AVPacket::new(&[]));
            } else if !self.is_audio_present {
                /* read new video index */
                self.next_video_index = self.total_vframes;

                avio_skip(io, &mut self.eof_reached, 0x1c);
                let vframes = u64::from(self.total_vframes) + u64::from(avio_rl32(io));
                if vframes > i32::MAX as u64 {
                    return Err(AVERROR_INVALIDDATA);
                }
                self.total_vframes = vframes as u32;
                avio_skip(io, &mut self.eof_reached, 0x10);

                if avio_feof(io, self.eof_reached) {
                    return Err(AVERROR_EOF);
                }

                read_index(
                    &mut self.video_index,
                    io,
                    &mut self.eof_reached,
                    self.next_video_index,
                    self.total_vframes,
                    true,
                )?;

                // C returns 0 without a packet: emit the empty packet.
                return Ok(AVPacket::new(&[]));
            }
        }

        let Some(e) = e_next else {
            return Err(AVERROR_EOF);
        };

        // avio_seek(s->pb, e_next->pos, SEEK_SET)
        avio_seek_set(io, &mut self.eof_reached, e.pos);
        let mut pkt = av_get_packet(io, e.size)?;

        if e_next_video {
            self.next_video_index += 1;
            pkt.stream_index = self.video_stream_index;
        } else {
            self.next_audio_index += 1;
            pkt.stream_index = self.audio_stream_index;
        }

        pkt.pts = e.timestamp;
        pkt.pos = e.pos;

        Ok(pkt)
    }

    fn read_seek(
        &mut self,
        ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
        ts: i64,
        _by_bytes: bool,
    ) -> Result<(), i32> {
        // ifv_read_seek(s, stream_index, ts, flags): stream_index and flags
        // are ignored; every stream is searched with AVSEEK_FLAG_ANY.
        for (i, _st) in ctx.streams.iter().enumerate() {
            let index = if i as i32 == self.video_stream_index {
                self.video_index.search(ts, AVSEEK_FLAG_ANY)
            } else {
                self.audio_index.search(ts, AVSEEK_FLAG_ANY)
            };
            if index < 0 {
                // uint32_t wrap: total - 1 when the total is 0.
                self.next_video_index = self.total_vframes.wrapping_sub(1);
                self.next_audio_index = self.total_aframes.wrapping_sub(1);
                return Ok(());
            }

            if i as i32 == self.video_stream_index {
                self.next_video_index = index as u32;
            } else {
                self.next_audio_index = index as u32;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_format_core::avio::MemoryIo;
    use rustmpeg_format_core::context::AVFormatContext;
    use rustmpeg_util::AV_NOPTS_VALUE;

    fn put16(v: &mut [u8], off: usize, x: u16) {
        v[off..off + 2].copy_from_slice(&x.to_le_bytes());
    }
    fn put32(v: &mut [u8], off: usize, x: u32) {
        v[off..off + 4].copy_from_slice(&x.to_le_bytes());
    }

    /// Minimal video-only IFV: `n` frames of `payload_len` bytes each.
    fn video_ifv(n: u32, payload_len: usize) -> Vec<u8> {
        let mut v = vec![0u8; 0x200 + n as usize * payload_len];
        v[..17].copy_from_slice(IFV_MAGIC);
        put32(&mut v, 0x34, 1_700_000_000);
        put16(&mut v, 0x5c, 640);
        put16(&mut v, 0x5e, 360);
        v[0x68..0x6c].copy_from_slice(b"H264");
        put32(&mut v, 0x98, 48000);
        v[0x9c..0xa0].copy_from_slice(b"PCMU");
        put32(&mut v, 0xe4, n);
        put32(&mut v, 0xe8, 0);
        let mut pos = 0x200u32;
        for i in 0..n as usize {
            let off = 0xf8 + i * 28;
            put32(&mut v, off, pos);
            put32(&mut v, off + 4, payload_len as u32);
            put32(&mut v, off + 16, (i * 40) as u32);
            pos += payload_len as u32;
        }
        for i in 0..n as usize {
            let base = 0x200 + i * payload_len;
            for j in 0..payload_len {
                v[base + j] = (i * 31 + j) as u8;
            }
        }
        v
    }

    #[test]
    fn probe_heuristics() {
        let probe = |data: &[u8]| probe_bytes(data);
        assert_eq!(probe(&[]), 0);
        assert_eq!(probe(&[0u8; 16]), 0);
        assert_eq!(probe(&IFV_MAGIC[..16]), 0);
        assert_eq!(probe(IFV_MAGIC), 100);
        let mut ok = video_ifv(1, 8);
        assert_eq!(probe(&ok), 100);
        // one flipped magic byte
        ok[3] ^= 0xff;
        assert_eq!(probe(&ok), 0);
        // trailing bytes do not matter
        let mut long = video_ifv(1, 8);
        long.extend_from_slice(b"junk");
        assert_eq!(probe(&long), 100);
    }

    #[test]
    fn video_only_demux() {
        let data = video_ifv(3, 12);
        let mut demux = IfvDemuxer::new();
        assert_eq!(demux.probe(&data), 100);
        let mut ctx = AVFormatContext::new("test.ifv");
        let mut io = MemoryIo::from_slice(&data);
        demux.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(ctx.format_name, "ifv");
        assert_eq!(ctx.format_long_name, "IFV CCTV DVR");
        assert_eq!(ctx.streams.len(), 1);
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_VIDEO);
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_H264);
        assert_eq!(st.codecpar.width, 640);
        assert_eq!(st.codecpar.height, 360);
        assert_eq!(st.time_base, AVRational::new(1, 1000));
        assert_eq!(st.pts_wrap_bits, 32);
        assert_eq!(st.start_time, 0);
        let creation = rustmpeg_util::opt::av_dict_get(
            ctx.metadata.as_ref(),
            "creation_time",
            None,
            0,
        )
        .and_then(|e| e.value.clone());
        assert_eq!(
            creation.as_deref(),
            Some("2023-11-14T22:13:20.000000Z")
        );

        let mut packets = Vec::new();
        let end = loop {
            match demux.read_packet(&mut ctx, &mut io) {
                Ok(p) => packets.push(p),
                Err(e) => break e,
            }
        };
        assert_eq!(end, AVERROR_EOF);
        assert_eq!(packets.len(), 3);
        for (i, p) in packets.iter().enumerate() {
            assert_eq!(p.stream_index, 0);
            assert_eq!(p.pts, (i * 40) as i64);
            assert_eq!(p.pos, 0x200 + i as i64 * 12);
            assert_eq!(p.size(), 12);
            assert_eq!(p.dts, AV_NOPTS_VALUE);
            assert_eq!(p.duration, 0);
            assert_eq!(p.flags, 0);
        }
    }

    #[test]
    fn zero_frames_terminates() {
        // Header only: the continuation path must report EOF, not loop.
        let mut v = vec![0u8; 0xec];
        v[..17].copy_from_slice(IFV_MAGIC);
        put16(&mut v, 0x5c, 640);
        put16(&mut v, 0x5e, 360);
        v[0x68..0x6c].copy_from_slice(b"H264");
        v[0x9c..0xa0].copy_from_slice(b"PCMU");
        let mut demux = IfvDemuxer::new();
        let mut ctx = AVFormatContext::new("empty.ifv");
        let mut io = MemoryIo::from_slice(&v);
        demux.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(ctx.streams.len(), 1);
        let end = loop {
            match demux.read_packet(&mut ctx, &mut io) {
                Ok(_) => panic!("unexpected packet"),
                Err(e) => break e,
            }
        };
        assert_eq!(end, AVERROR_EOF);
    }

    #[test]
    fn truncated_index_fails_header() {
        // Claim 4 entries but only carry 2 full + a partial one.
        let mut v = video_ifv(4, 12);
        v.truncate(0xf8 + 2 * 28 + 10);
        let mut demux = IfvDemuxer::new();
        let mut ctx = AVFormatContext::new("trunc.ifv");
        let mut io = MemoryIo::from_slice(&v);
        let err = demux.read_header(&mut ctx, &mut io).unwrap_err();
        assert_eq!(err, AVERROR_EOF);
    }

    /// Minimal video+audio IFV. `vts`/`ats` are the frame timestamps; the
    /// payloads are 4 bytes each, laid out in timestamp order.
    fn audio_ifv(vts: &[u32], ats: &[u32]) -> Vec<u8> {
        let mut v = vec![0u8; 0x14a10];
        v[..17].copy_from_slice(IFV_MAGIC);
        put32(&mut v, 0x34, 1_700_000_000);
        put16(&mut v, 0x5c, 640);
        put16(&mut v, 0x5e, 360);
        v[0x68..0x6c].copy_from_slice(b"H264");
        put32(&mut v, 0x98, 48000);
        v[0x9c..0xa0].copy_from_slice(b"GRAW");
        put32(&mut v, 0xe4, vts.len() as u32);
        put32(&mut v, 0xe8, ats.len() as u32);
        // Packets laid out in (timestamp, video-first) order, 4 bytes each.
        let mut order: Vec<(u32, bool)> = Vec::new();
        for t in vts {
            order.push((*t, true));
        }
        for t in ats {
            order.push((*t, false));
        }
        // Video before audio on equal timestamps.
        order.sort_by_key(|(t, video)| (*t, !*video));
        let mut pos = 0x14a00u32;
        let mut vpos = Vec::new();
        let mut apos = Vec::new();
        let mut vi = 0;
        let mut ai = 0;
        for (_, video) in &order {
            if *video {
                vpos.push((pos, vts[vi]));
                vi += 1;
            } else {
                apos.push((pos, ats[ai]));
                ai += 1;
            }
            pos += 4;
        }
        for (i, (p, t)) in vpos.iter().enumerate() {
            let off = 0xf8 + i * 28;
            put32(&mut v, off, *p);
            put32(&mut v, off + 4, 4);
            put32(&mut v, off + 16, *t);
        }
        for (i, (p, t)) in apos.iter().enumerate() {
            let off = 0x14918 + i * 24;
            put32(&mut v, off, *p);
            put32(&mut v, off + 4, 4);
            put32(&mut v, off + 16, *t);
        }
        for i in 0..(pos - 0x14a00) as usize {
            v[0x14a00 + i] = i as u8;
        }
        v
    }

    #[test]
    fn audio_demux_and_tie_break() {
        // Ties on purpose: video must win (strict < on the timestamps).
        let data = audio_ifv(&[0, 80], &[0, 80]);
        let mut demux = IfvDemuxer::new();
        let mut ctx = AVFormatContext::new("audio.ifv");
        let mut io = MemoryIo::from_slice(&data);
        demux.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(ctx.streams.len(), 2);
        let a = &ctx.streams[1];
        assert_eq!(a.codecpar.codec_type, AVMEDIA_TYPE_AUDIO);
        assert_eq!(a.codecpar.codec_id, AV_CODEC_ID_PCM_S16LE);
        assert_eq!(a.codecpar.sample_rate, 48000);
        assert_eq!(a.codecpar.ch_layout.mask, 0x4);
        assert_eq!(a.codecpar.ch_layout.nb_channels, 1);
        assert_eq!(a.time_base, AVRational::new(1, 1000));
        assert_eq!(a.pts_wrap_bits, 32);
        assert_eq!(a.start_time, AV_NOPTS_VALUE);

        let mut got = Vec::new();
        let end = loop {
            match demux.read_packet(&mut ctx, &mut io) {
                Ok(p) => got.push((p.stream_index, p.pts)),
                Err(e) => break e,
            }
        };
        assert_eq!(end, AVERROR_EOF);
        assert_eq!(
            got,
            vec![(0, 0), (1, 0), (0, 80), (1, 80)],
            "video wins timestamp ties"
        );
    }

    #[test]
    fn audio_interleaves_by_timestamp() {
        let data = audio_ifv(&[0, 80], &[40, 120]);
        let mut demux = IfvDemuxer::new();
        let mut ctx = AVFormatContext::new("audio.ifv");
        let mut io = MemoryIo::from_slice(&data);
        demux.read_header(&mut ctx, &mut io).unwrap();
        let mut got = Vec::new();
        let end = loop {
            match demux.read_packet(&mut ctx, &mut io) {
                Ok(p) => got.push((p.stream_index, p.pts)),
                Err(e) => break e,
            }
        };
        assert_eq!(end, AVERROR_EOF);
        assert_eq!(got, vec![(0, 0), (1, 40), (0, 80), (1, 120)]);
    }
}
