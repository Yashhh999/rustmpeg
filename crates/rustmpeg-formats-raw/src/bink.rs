//! Bink demuxer - port of `libavformat/bink.c` (`ff_bink_demuxer`,
//! `FFmpeg` release/9.1).
//!
//! Technical details: <http://wiki.multimedia.cx/index.php?title=Bink_Container>
//!
//! # Container layout
//!
//! A Bink file starts with a 4-byte fourcc followed by a little-endian
//! header. Two video generations are recognised by the probe:
//!
//! * Bink 1: `BIK` + one of `b f g h i k` (e.g. `BIKb`).
//! * Bink 2: `KB2` + one of `a d f g h i j k` (e.g. `KB2i`).
//!
//! ```text
//! [0x00] codec_tag            u32le fourcc ("BIKb", "KB2i", ...)
//! [0x04] file_size            u32le (file size - 8; last frame end)
//! [0x08] num_frames           u32le (video stream duration)
//! [0x0C] largest_frame_size   u32le (must be <= file_size)
//! [0x10] skipped              4
//! [0x14] width                u32le
//! [0x18] height               u32le
//! [0x1C] fps_num              u32le
//! [0x20] fps_den              u32le
//! [0x24] extradata            4 bytes (ff_get_extradata)
//! [0x28] num_audio_tracks     u32le (<= 256)
//! [0x2C] unknown new field    4 bytes, only for BIKk / KB2i-j-k
//! [..]   max decoded size     4 * num_audio_tracks
//! [..]   per track            u16 sample_rate, u16 flags
//! [..]   per track            u32 stream id
//! [..]   frame index          num_frames * u32le
//! [..]   frame data
//! ```
//!
//! The frame index holds `num_frames` u32 positions; entry `i` is the start
//! of frame `i` and its low bit is frame `i`'s keyframe flag (entry 0 is
//! always a keyframe). Frame `i` spans `[pos_i & ~1, pos_{i+1} & ~1)`; the
//! last frame ends at `file_size`. Each frame payload is a sequence of
//! `num_audio_tracks` audio chunks (`u32le size` + `size` bytes; a chunk
//! with `size >= 4` becomes a packet, smaller chunks are skipped) followed
//! by the video packet made of the remaining bytes.
//!
//! The audio chunk payload's first u32le word is the number of decompressed
//! sample *bytes*; dividing it by `2 * channels` advances that track's PTS.
//!
//! # SMUSH wrapper
//!
//! When the first fourcc is `SMUS`, the real Bink header lives in the next
//! 512-byte block (and later blocks are scanned until a `BIK` signature is
//! found). `smush_size` accumulates the skipped blocks and is added to every
//! index position when seeking, so the index stays relative to the Bink
//! header.
//!
//! # Bink 2
//!
//! `KB2` video is not implemented upstream: the codec id is forced to
//! `AV_CODEC_ID_NONE` (with a warning) while the header still parses.
//!
//! # Model notes / documented limits
//!
//! * Upstream keeps the frame index in `AVStream.index_entries`; the local
//!   `AVStream` has no index storage, so the entries live in the demuxer
//!   (`StreamIndex`, the literal `ff_add_index_entry` port from `idx.rs`).
//! * `ff_bink_demuxer.p.flags = AVFMT_SHOW_IDS` has no accessor on the local
//!   `InputFormat` trait (same as the mpegps port); it is documented here
//!   only.
//! * `s->pb->seekable & AVIO_SEEKABLE_NORMAL` in `read_seek` has no accessor
//!   on the local `AvioRead`; the seek itself is the observable operation.
//!   A non-seekable source with an empty index returns `AVERROR(EINVAL)`
//!   here where C returns `-1`.
//! * `avformat_new_stream` allocation failure (`AVERROR(ENOMEM)`) is not
//!   modelable with Rust `Vec`s.
//! * `avpriv_set_pts_info`'s `avctx->pkt_timebase` copy is not modelled (no
//!   decoder context); `time_base` and `pts_wrap_bits = 64` are set.
//! * `AV_RN32` is a native-endian read; on the little-endian targets this
//!   workspace builds for it equals `AV_RL32`/`mktag`.
//! * Packet `dts`/`duration` are filled downstream by demux.c
//!   (`compute_pkt_fields`); the demuxer never sets them. `AV_PKT_FLAG_KEY`
//!   may also be added downstream for the intra-only Bink audio codecs.
//!
//! There is no Bink muxer in `FFmpeg` 9.1, so fixtures are crafted from the
//! header logic and checked against ffprobe 9.1.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::ChannelLayout;
use rustmpeg_format_core::avio::{AvioRead, AVSEEK_FLAG_ANY};
use rustmpeg_format_core::context::{AVFormatContext, AVStream, InputFormat};
use rustmpeg_util::{
    av_reduce, mktag, AVRational, AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, pkt_flag,
};

use crate::avio_ext::{avio_rl16, avio_rl32, avio_skip, EofTracked};
use crate::idx::{AVINDEX_KEYFRAME, StreamIndex};
use crate::pcm::av_get_packet;

/// `BINK_EXTRADATA_SIZE` (bink.c). Defined upstream but unused by the
/// demuxer (the video extradata read is a hardcoded 4 bytes).
#[allow(dead_code)]
const BINK_EXTRADATA_SIZE: usize = 1;
/// `BINK_MAX_AUDIO_TRACKS` (bink.c).
const BINK_MAX_AUDIO_TRACKS: usize = 256;
/// `BINK_MAX_WIDTH` (bink.c).
const BINK_MAX_WIDTH: u32 = 7680;
/// `BINK_MAX_HEIGHT` (bink.c).
const BINK_MAX_HEIGHT: u32 = 4800;
/// `SMUSH_BLOCK_SIZE` (bink.c).
const SMUSH_BLOCK_SIZE: i64 = 512;

/// `BINK_AUD_16BITS` (bink.c). Defined upstream but unused by the demuxer.
#[allow(dead_code)]
const BINK_AUD_16BITS: u32 = 0x4000;
/// `BINK_AUD_STEREO` (bink.c): prefer 16-bit output flag is `0x4000`.
const BINK_AUD_STEREO: u32 = 0x2000;
/// `BINK_AUD_USEDCT` (bink.c): select the DCT audio codec.
const BINK_AUD_USEDCT: u32 = 0x1000;

/// `avpriv_set_pts_info()` (avformat.c): reduce the rational, drop invalid
/// time bases, then set `time_base` and `pts_wrap_bits`. The `avctx`
/// `pkt_timebase` copy is not modelled (no decoder context here).
fn set_pts_info(st: &mut AVStream, pts_wrap_bits: i32, pts_num: u32, pts_den: u32) {
    let (num, den, _exact) =
        av_reduce(i64::from(pts_num), i64::from(pts_den), i64::from(i32::MAX));
    if num <= 0 || den <= 0 {
        return;
    }
    st.time_base = AVRational::new(num, den);
    st.pts_wrap_bits = pts_wrap_bits;
}

/// `probe` (bink.c).
///
/// The C probe buffer is zero-padded (`AVPROBE_PADDING_SIZE`), so reads past
/// `data` see 0. The do/while always inspects offset 0 and then strides by
/// `SMUSH_BLOCK_SIZE` while the buffer starts with `SMUS`.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let at = |i: usize| data.get(i).copied().unwrap_or(0);
    // AV_RN32 / AV_RL32: native-endian unaligned read (little-endian on the
    // supported targets).
    let le32 = |off: usize| -> u32 {
        u32::from(at(off))
            | (u32::from(at(off + 1)) << 8)
            | (u32::from(at(off + 2)) << 16)
            | (u32::from(at(off + 3)) << 24)
    };
    let smush = le32(0) == mktag(b'S', b'M', b'U', b'S') as u32;

    let mut off = 0usize;
    loop {
        let b0 = at(off);
        let b1 = at(off + 1);
        let b2 = at(off + 2);
        let b3 = at(off + 3);
        let bink1 = b0 == b'B'
            && b1 == b'I'
            && b2 == b'K'
            && matches!(b3, b'b' | b'f' | b'g' | b'h' | b'i' | b'k');
        let bink2 = b0 == b'K'
            && b1 == b'B'
            && b2 == b'2'
            && matches!(b3, b'a' | b'd' | b'f' | b'g' | b'h' | b'i' | b'j' | b'k');
        if (bink1 || bink2)
            && le32(off + 8) > 0 // num_frames
            && le32(off + 20) > 0
            && le32(off + 20) <= BINK_MAX_WIDTH
            && le32(off + 24) > 0
            && le32(off + 24) <= BINK_MAX_HEIGHT
            && le32(off + 28) > 0
            && le32(off + 32) > 0 // fps num, den
        {
            return 100; // AVPROBE_SCORE_MAX
        }
        off += SMUSH_BLOCK_SIZE as usize;
        // } while (smush && b < p->buf + p->buf_size - 32);
        let limit = data.len() as i64 - 32;
        if !(smush && (off as i64) < limit) {
            break;
        }
    }
    0
}

/// `BinkDemuxContext` (bink.c).
#[derive(Debug)]
pub struct BinkDemuxer {
    file_size: u32,
    num_audio_tracks: u32,
    /// audio track to return in next packet (-1 = read the next frame).
    current_track: i32,
    video_pts: i64,
    audio_pts: [i64; BINK_MAX_AUDIO_TRACKS],
    remain_packet_size: u32,
    flags: i32,
    smush_size: i32,
    /// The video stream's `AVStream.index_entries` (upstream `FFStream`).
    index: StreamIndex,
}

impl BinkDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self {
            file_size: 0,
            num_audio_tracks: 0,
            current_track: 0,
            video_pts: 0,
            audio_pts: [0; BINK_MAX_AUDIO_TRACKS],
            remain_packet_size: 0,
            flags: 0,
            smush_size: 0,
            index: StreamIndex::default(),
        }
    }

    /// `read_header` body. C's sticky `AVIOContext.eof_reached` is modelled
    /// by `EofTracked` (only the `SMUS` scan calls `avio_feof`); the wrapper
    /// lives in the `InputFormat::read_header` impl.
    fn read_header_io(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<(), i32> {
        // AVStream *const vst = avformat_new_stream(s, NULL);
        ctx.new_stream();

        let codec_tag = avio_rl32(io);
        ctx.streams[0].codecpar.codec_tag = codec_tag;
        if codec_tag == mktag(b'S', b'M', b'U', b'S') as u32 {
            loop {
                self.smush_size = self.smush_size.wrapping_add(SMUSH_BLOCK_SIZE as i32);
                avio_skip(io, SMUSH_BLOCK_SIZE - 4);
                let tag = avio_rl32(io);
                ctx.streams[0].codecpar.codec_tag = tag;
                // } while (!avio_feof(pb) && (tag & 0xFFFFFF) != AV_RL32("BIK"));
                if io.avio_eof() || (tag & 0xFFFFFF) == mktag(b'B', b'I', b'K', 0) as u32 {
                    break;
                }
            }
            if io.avio_eof() {
                // av_log: "invalid SMUSH header: BIK not found"
                return Err(AVERROR_INVALIDDATA);
            }
        }

        self.file_size = avio_rl32(io).wrapping_add(8);
        let duration = avio_rl32(io);
        ctx.streams[0].duration = i64::from(duration);
        if duration > 1_000_000 {
            // av_log: "invalid header: more than 1000000 frames"
            return Err(AVERROR_INVALIDDATA);
        }

        if avio_rl32(io) > self.file_size {
            // av_log: "invalid header: largest frame size greater than file size"
            return Err(AVERROR_INVALIDDATA);
        }

        avio_skip(io, 4);

        let width = avio_rl32(io);
        let height = avio_rl32(io);
        let fps_num = avio_rl32(io);
        let fps_den = avio_rl32(io);
        if fps_num == 0 || fps_den == 0 {
            // av_log: "invalid header: invalid fps (%u/%u)"
            return Err(AVERROR_INVALIDDATA);
        }
        {
            let vst = &mut ctx.streams[0];
            // avpriv_set_pts_info(vst, 64, fps_den, fps_num);
            set_pts_info(vst, 64, fps_den, fps_num);
            // vst->avg_frame_rate = av_inv_q(vst->time_base);
            vst.avg_frame_rate = vst.time_base.inv_q();
            vst.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
            vst.codecpar.codec_id = AV_CODEC_ID_BINKVIDEO;
            vst.codecpar.width = width as i32;
            vst.codecpar.height = height as i32;
        }

        let codec_tag = ctx.streams[0].codecpar.codec_tag;
        if (codec_tag & 0xFFFFFF) == mktag(b'K', b'B', b'2', 0) as u32 {
            // av_log(AV_LOG_WARNING, "Bink 2 video is not implemented")
            ctx.streams[0].codecpar.codec_id = AV_CODEC_ID_NONE;
        }

        // ff_get_extradata(s, vst->codecpar, pb, 4): ffio_read_size returns
        // AVERROR_INVALIDDATA on any short read (and frees the extradata).
        let mut extra = [0u8; 4];
        let mut got = 0usize;
        let mut io_err: Option<i32> = None;
        while got < 4 {
            match io.avio_read(&mut extra[got..]) {
                Ok(0) => break,
                Ok(n) => got += n,
                Err(e) => {
                    io_err = Some(e);
                    break;
                }
            }
        }
        if got < 4 {
            if got == 0 {
                if let Some(e) = io_err {
                    return Err(if e == AVERROR_EOF {
                        AVERROR_INVALIDDATA
                    } else {
                        e
                    });
                }
            }
            return Err(AVERROR_INVALIDDATA);
        }
        ctx.streams[0].codecpar.extradata = extra.to_vec();

        self.num_audio_tracks = avio_rl32(io);
        if self.num_audio_tracks > BINK_MAX_AUDIO_TRACKS as u32 {
            // av_log: "invalid header: more than 256 audio tracks (%u)"
            return Err(AVERROR_INVALIDDATA);
        }

        let signature = codec_tag & 0xFFFFFF;
        let revision = ((codec_tag >> 24) % 0xFF) as u8;
        if (signature == mktag(b'B', b'I', b'K', 0) as u32 && revision == b'k')
            || (signature == mktag(b'K', b'B', b'2', 0) as u32
                && matches!(revision, b'i' | b'j' | b'k'))
        {
            avio_skip(io, 4); /* unknown new field */
        }

        if self.num_audio_tracks != 0 {
            avio_skip(io, 4 * i64::from(self.num_audio_tracks)); /* max decoded size */

            for i in 0..self.num_audio_tracks as usize {
                // AVStream *const ast = avformat_new_stream(s, NULL);
                ctx.new_stream();
                let sample_rate = avio_rl16(io);
                let flags = avio_rl16(io);
                let ast = &mut ctx.streams[i + 1];
                ast.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
                ast.codecpar.codec_tag = 0;
                ast.codecpar.sample_rate = sample_rate as i32;
                // avpriv_set_pts_info(ast, 64, 1, ast->codecpar->sample_rate);
                set_pts_info(ast, 64, 1, sample_rate);
                ast.codecpar.codec_id = if flags & BINK_AUD_USEDCT != 0 {
                    AV_CODEC_ID_BINKAUDIO_DCT
                } else {
                    AV_CODEC_ID_BINKAUDIO_RDFT
                };
                ast.codecpar.ch_layout = if flags & BINK_AUD_STEREO != 0 {
                    // (AVChannelLayout)AV_CHANNEL_LAYOUT_STEREO
                    ChannelLayout {
                        mask: 0x3,
                        nb_channels: 2,
                    }
                } else {
                    // (AVChannelLayout)AV_CHANNEL_LAYOUT_MONO
                    ChannelLayout {
                        mask: 0x4,
                        nb_channels: 1,
                    }
                };
                // ff_alloc_extradata(ast->codecpar, 4);
                // AV_WL32(ast->codecpar->extradata, vst->codecpar->codec_tag);
                ast.codecpar.extradata = codec_tag.to_le_bytes().to_vec();
            }

            for i in 0..self.num_audio_tracks as usize {
                // s->streams[i + 1]->id = avio_rl32(pb);
                let id = avio_rl32(io);
                ctx.streams[i + 1].id = id as i32;
            }
        }

        /* frame index table */
        let nframes = ctx.streams[0].duration;
        let mut next_pos = avio_rl32(io);
        let mut next_keyframe: i32 = 1;
        let mut i: i64 = 0;
        while i < nframes {
            let mut pos = next_pos;
            let keyframe = next_keyframe;
            if i == nframes - 1 {
                next_pos = self.file_size;
                next_keyframe = 0;
            } else {
                next_pos = avio_rl32(io);
                next_keyframe = (next_pos & 1) as i32;
            }
            pos &= !1;
            next_pos &= !1;

            if next_pos <= pos {
                // av_log: "invalid frame index table"
                return Err(AVERROR_INVALIDDATA);
            }
            // av_add_index_entry(vst, pos, i, next_pos - pos, 0,
            //                    keyframe ? AVINDEX_KEYFRAME : 0)
            let size = next_pos.wrapping_sub(pos) as i32;
            let ret = self.index.add(
                i64::from(pos),
                i,
                size,
                0,
                if keyframe != 0 { AVINDEX_KEYFRAME } else { 0 },
            );
            if ret < 0 {
                return Err(ret);
            }
            i += 1;
        }

        if !self.index.entries().is_empty() {
            // avio_seek(pb, vsti->index_entries[0].pos + bink->smush_size, SEEK_SET);
            let first = self.index.entries()[0].pos + i64::from(self.smush_size);
            let _ = io.avio_seek(first, 0);
        } else {
            avio_skip(io, 4);
        }

        self.current_track = -1;
        ctx.format_name = "bink".to_string();
        ctx.format_long_name = "Bink".to_string();
        Ok(())
    }

    /// `read_packet` (bink.c).
    fn read_packet_impl(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        if self.current_track < 0 {
            // AVStream *st = s->streams[0]; // stream 0 is video with the index
            if self.video_pts >= ctx.streams[0].duration {
                return Err(AVERROR_EOF);
            }
            // av_index_search_timestamp(st, bink->video_pts, AVSEEK_FLAG_ANY)
            let index_entry = self.index.search(self.video_pts, AVSEEK_FLAG_ANY);
            if index_entry < 0 {
                // av_log: "could not find index entry for frame %"PRId64
                return Err(AVERROR_INVALIDDATA);
            }
            let entry = self
                .index
                .get(index_entry)
                .expect("index search returned a valid entry");
            self.remain_packet_size = entry.size as u32;
            self.flags = entry.flags;
            self.current_track = 0;
        }

        while self.current_track < self.num_audio_tracks as i32 {
            let audio_size = avio_rl32(io);
            if i64::from(audio_size) + 4 > i64::from(self.remain_packet_size) {
                // av_log: "frame %"PRId64": audio size in header (%u) > size of packet left (%u)"
                return Err(AVERROR_INVALIDDATA);
            }
            self.remain_packet_size = self
                .remain_packet_size
                .wrapping_sub(4u32.wrapping_add(audio_size));
            self.current_track += 1;
            if audio_size >= 4 {
                // get one audio packet per track
                let mut pkt = av_get_packet(io, audio_size as i32)?;
                pkt.stream_index = self.current_track;
                pkt.pts = self.audio_pts[(self.current_track - 1) as usize];

                // Each audio packet reports the number of decompressed
                // samples (in bytes). Use it to calculate the audio PTS.
                if pkt.size() >= 4 {
                    let d = pkt.data();
                    let samples = u32::from_le_bytes([d[0], d[1], d[2], d[3]]);
                    let nb_channels =
                        ctx.streams[self.current_track as usize].codecpar.ch_layout.nb_channels;
                    // AV_RL32(pkt->data) / (2 * nb_channels); nb_channels is
                    // 1 (mono) or 2 (stereo), set in read_header.
                    let denom = (2 * nb_channels) as u32;
                    self.audio_pts[(self.current_track - 1) as usize] +=
                        i64::from(samples / denom);
                }
                return Ok(pkt);
            } else {
                avio_skip(io, i64::from(audio_size));
            }
        }

        /* get video packet */
        let mut pkt = av_get_packet(io, self.remain_packet_size as i32)?;
        pkt.stream_index = 0;
        pkt.pts = self.video_pts;
        self.video_pts += 1;
        if self.flags & AVINDEX_KEYFRAME != 0 {
            pkt.flags |= pkt_flag::KEY;
        }

        // -1 instructs the next read_packet() to read the next frame
        self.current_track = -1;
        Ok(pkt)
    }
}

impl Default for BinkDemuxer {
    fn default() -> Self {
        Self::new()
    }
}

impl InputFormat for BinkDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "bink"
    }

    fn long_name(&self) -> &'static str {
        "Bink"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let mut eof = false;
        {
            let mut tracked = EofTracked::new(io, &mut eof);
            self.read_header_io(ctx, &mut tracked)
        }
    }

    fn read_packet(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<AVPacket, i32> {
        self.read_packet_impl(ctx, io)
    }

    /// `read_seek` (bink.c). Upstream ignores `stream_index`, `timestamp`
    /// and `flags` entirely and always seeks to the first frame.
    fn read_seek(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        _ts: i64,
        _by_bytes: bool,
    ) -> Result<(), i32> {
        // if (!(s->pb->seekable & AVIO_SEEKABLE_NORMAL)) return -1;
        // The local AvioRead has no seekable accessor (see module docs).
        // read_header() builds no index when the frame count is zero.
        if self.index.entries().is_empty() {
            return Err(-22); // AVERROR(EINVAL)
        }
        // ret = avio_seek(s->pb, vsti->index_entries[0].pos + bink->smush_size, SEEK_SET);
        let first = self.index.entries()[0].pos + i64::from(self.smush_size);
        io.avio_seek(first, 0).map(drop)?;
        self.video_pts = 0;
        // memset(bink->audio_pts, 0, sizeof(bink->audio_pts));
        self.audio_pts = [0; BINK_MAX_AUDIO_TRACKS];
        self.current_track = -1;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_format_core::avio::MemoryIo;
    use rustmpeg_format_core::context::AVFormatContext;

    fn put32(v: &mut [u8], off: usize, x: u32) {
        v[off..off + 4].copy_from_slice(&x.to_le_bytes());
    }

    /// Minimal video-only Bink with `n` frames of 16 bytes each. Frame `i`
    /// (i >= 1) is a keyframe iff `i` is odd (the index low bit).
    fn video_only(n: u32) -> Vec<u8> {
        let mut v = vec![0u8; 44];
        v[..4].copy_from_slice(b"BIKb");
        let index_size = n as usize * 4;
        let first = 44 + index_size;
        let total = first + 16 * n as usize;
        put32(&mut v, 4, (total - 8) as u32);
        put32(&mut v, 8, n);
        put32(&mut v, 12, 16);
        put32(&mut v, 20, 320);
        put32(&mut v, 24, 240);
        put32(&mut v, 28, 30);
        put32(&mut v, 32, 1);
        let mut index = Vec::new();
        let mut off = first;
        for i in 0..n as usize {
            let mut pos = off as u32;
            if i % 2 == 1 {
                pos |= 1;
            }
            index.extend_from_slice(&pos.to_le_bytes());
            off += 16;
        }
        v.extend_from_slice(&index);
        for i in 0..16 * n as usize {
            v.push((i & 0xFF) as u8);
        }
        v
    }

    fn valid_header(tag: [u8; 4]) -> Vec<u8> {
        let mut h = vec![0u8; 64];
        h[..4].copy_from_slice(&tag);
        put32(&mut h, 8, 1); // num_frames
        put32(&mut h, 20, 320); // width
        put32(&mut h, 24, 240); // height
        put32(&mut h, 28, 30); // fps num
        put32(&mut h, 32, 1); // fps den
        h
    }

    #[test]
    fn probe_accepts_bink_signatures() {
        assert_eq!(probe_bytes(&valid_header(*b"BIKb")), 100);
        assert_eq!(probe_bytes(&valid_header(*b"BIKk")), 100);
        assert_eq!(probe_bytes(&valid_header(*b"KB2i")), 100);
        assert_eq!(probe_bytes(&valid_header(*b"KB2a")), 100);
        assert_eq!(probe_bytes(&valid_header(*b"BIKx")), 0);
        assert_eq!(probe_bytes(&valid_header(*b"KB2z")), 0);
        assert_eq!(probe_bytes(&[]), 0);
    }

    #[test]
    fn probe_field_validity() {
        for (off, val) in [
            (8usize, 0u32),
            (20, 0),
            (20, BINK_MAX_WIDTH + 1),
            (24, 0),
            (24, BINK_MAX_HEIGHT + 1),
            (28, 0),
            (32, 0),
        ] {
            let mut bad = valid_header(*b"BIKb");
            put32(&mut bad, off, val);
            assert_eq!(probe_bytes(&bad), 0, "off {off} val {val}");
        }
        let mut edge = valid_header(*b"BIKb");
        put32(&mut edge, 20, BINK_MAX_WIDTH);
        put32(&mut edge, 24, BINK_MAX_HEIGHT);
        assert_eq!(probe_bytes(&edge), 100);
    }

    #[test]
    fn probe_smush_scans_512_blocks() {
        let h = valid_header(*b"BIKb");
        for base in [512usize, 1024] {
            let mut sm = vec![0u8; base + 64];
            sm[..4].copy_from_slice(b"SMUS");
            sm[base..].copy_from_slice(&h);
            assert_eq!(probe_bytes(&sm), 100, "smush base {base}");
        }
        let mut nobik = vec![0u8; 2048];
        nobik[..4].copy_from_slice(b"SMUS");
        assert_eq!(probe_bytes(&nobik), 0);
    }

    #[test]
    fn demux_video_only_roundtrip() {
        let data = video_only(3);
        let mut ctx = AVFormatContext::new("t.bik");
        let mut io = MemoryIo::from_slice(&data);
        let mut demux = BinkDemuxer::new();
        demux.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(ctx.streams.len(), 1);
        assert_eq!(ctx.format_name, "bink");
        assert_eq!(ctx.format_long_name, "Bink");
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_BINKVIDEO);
        assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_VIDEO);
        assert_eq!(st.codecpar.codec_tag, mktag(b'B', b'I', b'K', b'b') as u32);
        assert_eq!(st.codecpar.width, 320);
        assert_eq!(st.codecpar.height, 240);
        assert_eq!(st.duration, 3);
        assert_eq!(st.time_base, AVRational::new(1, 30));
        assert_eq!(st.avg_frame_rate, AVRational::new(30, 1));
        assert_eq!(st.pts_wrap_bits, 64);
        assert_eq!(st.codecpar.extradata, vec![0u8; 4]);

        let mut pts = Vec::new();
        let mut keys = Vec::new();
        loop {
            match demux.read_packet(&mut ctx, &mut io) {
                Ok(p) => {
                    assert_eq!(p.stream_index, 0);
                    assert_eq!(p.size(), 16);
                    pts.push(p.pts);
                    keys.push(p.flags & pkt_flag::KEY != 0);
                }
                Err(e) => {
                    assert_eq!(e, AVERROR_EOF);
                    break;
                }
            }
        }
        assert_eq!(pts, vec![0, 1, 2]);
        // frame 0 key (implicit initial), frame 1 key (odd), frame 2 not.
        assert_eq!(keys, vec![true, true, false]);
    }

    #[test]
    fn read_seek_resets_to_first_frame() {
        let data = video_only(4);
        let mut ctx = AVFormatContext::new("t.bik");
        let mut io = MemoryIo::from_slice(&data);
        let mut demux = BinkDemuxer::new();
        demux.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(demux.read_packet(&mut ctx, &mut io).unwrap().pts, 0);
        demux.read_seek(&mut ctx, &mut io, 99, false).unwrap();
        assert_eq!(demux.read_packet(&mut ctx, &mut io).unwrap().pts, 0);
    }

    #[test]
    fn read_seek_empty_index_is_einval() {
        let data = video_only(0);
        let mut ctx = AVFormatContext::new("t.bik");
        let mut io = MemoryIo::from_slice(&data);
        let mut demux = BinkDemuxer::new();
        demux.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(demux.read_seek(&mut ctx, &mut io, 0, false), Err(-22));
    }
}
