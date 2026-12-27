//! AVS demuxer — port of `libavformat/avs.c` (FFmpeg release/9.1).
//!
//! Argonaut Games' Creature Shock demuxer. A fixed 16-byte header is followed
//! by a sequence of frames; each frame is a `u16` marker (non-zero) and a
//! `u16` frame size (including the two `u16`s), followed by blocks of
//! `sub_type:u8, type:u8, size:u16` (size includes the 4-byte block header):
//!
//! ```text
//! header (16 bytes)
//!   0  u8[4]  "wW\x10\x00"
//!   4  u16    width  (the format is 318x198 only; other sizes log an error)
//!   6  u16    height
//!   8  u16    bits_per_sample
//!   10 u16    fps
//!   12 u32    nb_frames
//!
//! frame
//!   0  u16    marker (0 = EOF / invalid data)
//!   2  u16    frame_size (including the 4 bytes above)
//!
//! block
//!   0  u8     sub_type (0 = keyframe for video)
//!   1  u8     type: 0x01 video, 0x02 audio, 0x03 palette, 0x04 game data
//!   2  u16    size (including the 4-byte block header)
//!   4  [size-4] payload
//! ```
//!
//! A video packet is `[palette block][video block]` concatenated: the palette
//! block is re-emitted with a synthetic `0x00 0x03 <pal_size>` header and the
//! video block keeps its own header. Audio payloads are VOC blocks parsed by
//! a literal port of `ff_voc_get_packet` (`libavformat/voc_packet.c`); the
//! `VocDecContext` is the first member of `AvsFormat` upstream, so the VOC
//! state lives in this demuxer.
//!
//! # Documented limits
//!
//! * `AVFMTCTX_NOHEADER` has no `ctx_flags` field in the shared context; the
//!   lazy stream creation it enables is modelled directly (streams are only
//!   created when the first video/audio block is seen).
//! * `avformat_new_stream()`'s default `1/90000` time base / 33 wrap bits are
//!   applied explicitly on stream creation (the shared `AVStream::new`
//!   default is `0/1`).
//! * `s->audio_codec_id` has no home in the shared context;
//!   [`AvsDemuxer::audio_codec_id`] (default `AV_CODEC_ID_NONE`) is the
//!   stand-in consulted by the VOC parser for unknown codec tags.
//! * `ff_voc_get_packet`'s `AVIO_SEEKABLE_NORMAL` check (VOC block length 0
//!   = "rest of file") has no accessor on `AvioRead`; the seekable path is
//!   assumed, like the VOC crate.
//! * The audio stream's `AVIndexEntry` list (built by `av_add_index_entry`)
//!   is kept in [`AvsDemuxer::index_entries`]; AVS has no `read_seek`, so it
//!   is never consulted.
//! * Packet `time_base` is filled from the stream (crate convention;
//!   upstream `demux.c` installs it later). Packet `duration` for audio is
//!   the `compute_pkt_fields` value (`av_get_audio_frame_duration2`).
//! * `av_new_packet`'s ENOMEM path is modelled with `try_reserve`; the C
//!   `av_malloc` failure is otherwise unreachable.
//! * The `#if FF_API_R_FRAME_RATE` branch is compiled out in release/9.1
//!   (the macro is gone), so only `avg_frame_rate` is set.
//! * `av_log` calls (wrong dimensions, mid-stream codec change, unknown
//!   codec tag) are not modelled; the corresponding control flow is kept.

use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_ADPCM_CT, AV_CODEC_ID_ADPCM_SBPRO_2, AV_CODEC_ID_ADPCM_SBPRO_3,
    AV_CODEC_ID_ADPCM_SBPRO_4, AV_CODEC_ID_AVS, AV_CODEC_ID_NONE, AV_CODEC_ID_PCM_ALAW,
    AV_CODEC_ID_PCM_MULAW, AV_CODEC_ID_PCM_S8, AV_CODEC_ID_PCM_S16LE, AV_CODEC_ID_PCM_U8,
    AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_VIDEO,
};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, AVStream, InputFormat};
use rustmpeg_util::{
    AVERROR_EOF, AVERROR_INVALIDDATA, AV_NOPTS_VALUE, AVPacket, AVRational, av_reduce, pkt_flag,
};

use crate::pcm::av_get_packet;

/// `AVPROBE_SCORE_EXTENSION` (avformat.h).
const AVPROBE_SCORE_EXTENSION: i32 = 50;
/// `AVERROR(EIO)`.
const AVERROR_EIO: i32 = -5;
/// `AVERROR(EDOM)`.
const AVERROR_EDOM: i32 = -33;
/// `AVERROR(ENOMEM)`.
const AVERROR_ENOMEM: i32 = -12;
/// `AVERROR(EINVAL)`.
const AVERROR_EINVAL: i32 = -22;

/// `sizeof(palette)` in `avs_read_packet`: `4 + 3 * 256`.
const PALETTE_ARRAY_SIZE: usize = 4 + 3 * 256;

/// `AvsBlockType` (avs.c).
mod avs_block_type {
    #![allow(dead_code)]
    pub const NONE: u8 = 0x00;
    pub const VIDEO: u8 = 0x01;
    pub const AUDIO: u8 = 0x02;
    pub const PALETTE: u8 = 0x03;
    pub const GAME_DATA: u8 = 0x04;
}

/// `VocType` (voc.h).
mod voc_type {
    #![allow(dead_code)]
    pub const EOF: u8 = 0x00;
    pub const VOICE_DATA: u8 = 0x01;
    pub const VOICE_DATA_CONT: u8 = 0x02;
    pub const SILENCE: u8 = 0x03;
    pub const MARKER: u8 = 0x04;
    pub const ASCII: u8 = 0x05;
    pub const REPETITION_START: u8 = 0x06;
    pub const REPETITION_END: u8 = 0x07;
    pub const EXTENDED: u8 = 0x08;
    pub const NEW_VOICE_DATA: u8 = 0x09;
}

/// `ff_voc_codec_tags` (voc.c), upstream order, terminated by `AV_CODEC_ID_NONE`.
const VOC_CODEC_TAGS: &[(i32, u32)] = &[
    (AV_CODEC_ID_PCM_U8, 0x00),
    (AV_CODEC_ID_ADPCM_SBPRO_4, 0x01),
    (AV_CODEC_ID_ADPCM_SBPRO_3, 0x02),
    (AV_CODEC_ID_ADPCM_SBPRO_2, 0x03),
    (AV_CODEC_ID_PCM_S16LE, 0x04),
    (AV_CODEC_ID_PCM_ALAW, 0x06),
    (AV_CODEC_ID_PCM_MULAW, 0x07),
    (AV_CODEC_ID_ADPCM_CT, 0x0200),
    (AV_CODEC_ID_NONE, 0),
];

/// `ff_codec_get_id(ff_voc_codec_tags, tag)`.
fn voc_codec_get_id(tag: u32) -> i32 {
    for &(codec_id, t) in VOC_CODEC_TAGS {
        if codec_id == AV_CODEC_ID_NONE {
            break;
        }
        if t == tag {
            return codec_id;
        }
    }
    AV_CODEC_ID_NONE
}

/// `av_get_exact_bits_per_sample` subset for the codecs VOC can carry
/// (libavcodec/utils.c).
fn exact_bits_per_sample(codec_id: i32) -> i32 {
    match codec_id {
        AV_CODEC_ID_ADPCM_CT => 4,
        AV_CODEC_ID_PCM_U8 | AV_CODEC_ID_PCM_S8 | AV_CODEC_ID_PCM_ALAW | AV_CODEC_ID_PCM_MULAW => 8,
        AV_CODEC_ID_PCM_S16LE => 16,
        _ => 0,
    }
}

/// `av_get_bits_per_sample` subset (libavcodec/utils.c), used by
/// `ff_voc_get_packet` for block 1. In practice it is called with
/// `par->codec_id == AV_CODEC_ID_NONE` (the codec byte is processed after
/// this assignment), which returns 0 — exactly like upstream.
fn av_get_bits_per_sample(codec_id: i32) -> i32 {
    match codec_id {
        AV_CODEC_ID_ADPCM_SBPRO_2 => 2,
        AV_CODEC_ID_ADPCM_SBPRO_3 => 3,
        AV_CODEC_ID_ADPCM_SBPRO_4 => 4,
        _ => exact_bits_per_sample(codec_id),
    }
}

/// `av_get_audio_frame_duration2` restricted to the codecs VOC can carry:
/// exact-bits codecs (PCM u8/s8/s16le/a-law/mu-law, `ADPCM_CT`) divide by
/// `bits*channels`; ADPCM SBPRO has no matching upstream case and returns 0.
fn audio_frame_duration(par: &AVCodecParameters, frame_bytes: usize) -> i64 {
    let ch = par.ch_layout.nb_channels;
    let bps = exact_bits_per_sample(par.codec_id);
    if bps > 0 && ch > 0 && frame_bytes > 0 && ch < 32768 && bps < 32768 {
        return frame_bytes as i64 * 8 / (i64::from(bps) * i64::from(ch));
    }
    0
}

/// `avpriv_set_pts_info()`'s new time base (`libavformat/avformat.c`):
/// `av_reduce(num, den, INT_MAX)`, `None` when the reduced time base is
/// invalid (upstream logs "Ignoring attempt to set invalid timebase" and
/// returns without touching the stream).
fn pts_info_time_base(pts_num: u32, pts_den: u32) -> Option<AVRational> {
    let (num, den, _exact) = av_reduce(
        i64::from(pts_num),
        i64::from(pts_den),
        i64::from(i32::MAX),
    );
    if num <= 0 || den <= 0 {
        return None;
    }
    Some(AVRational::new(num, den))
}

/// `avio_r8`: EOF (or a read error) yields 0, like upstream's byte reader.
fn avio_r8_local(io: &mut dyn AvioRead) -> u8 {
    let mut b = [0u8; 1];
    match io.avio_read(&mut b) {
        Ok(1) => b[0],
        _ => 0,
    }
}

/// `avio_rl16`.
fn avio_rl16_local(io: &mut dyn AvioRead) -> u16 {
    let b = [avio_r8_local(io), avio_r8_local(io)];
    u16::from_le_bytes(b)
}

/// `avio_rl24`.
fn avio_rl24_local(io: &mut dyn AvioRead) -> u32 {
    let b = [avio_r8_local(io), avio_r8_local(io), avio_r8_local(io)];
    u32::from_le_bytes([b[0], b[1], b[2], 0])
}

/// `avio_rl32`.
fn avio_rl32_local(io: &mut dyn AvioRead) -> u32 {
    let b = [
        avio_r8_local(io),
        avio_r8_local(io),
        avio_r8_local(io),
        avio_r8_local(io),
    ];
    u32::from_le_bytes(b)
}

/// `avio_skip`: best effort, mirroring upstream callers that ignore errors.
fn avio_skip_local(io: &mut dyn AvioRead, n: i64) {
    if n <= 0 {
        return;
    }
    let pos = io.avio_tell();
    if io.avio_seek(pos.saturating_add(n), 0).is_err() {
        // Non-seekable fallback: read and discard.
        let mut left = n;
        let mut buf = [0u8; 4096];
        while left > 0 {
            let want = left.min(buf.len() as i64) as usize;
            match io.avio_read(&mut buf[..want]) {
                Ok(0) | Err(_) => break,
                Ok(k) => left -= k as i64,
            }
        }
    }
}

/// `ffio_read_size` (aviobuf.c, 9.1): read exactly `buf.len()` bytes.
///
/// C: `ret = avio_read(s, buf, size); if (ret == size) return ret;
/// if (ret < 0 && ret != AVERROR_EOF) return ret; return AVERROR_INVALIDDATA;`
/// — a short read or EOF is `AVERROR_INVALIDDATA`, other errors propagate.
fn ffio_read_size(io: &mut dyn AvioRead, buf: &mut [u8]) -> Result<usize, i32> {
    let mut filled = 0usize;
    while filled < buf.len() {
        match io.avio_read(&mut buf[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(e) if e == AVERROR_EOF => break,
            Err(e) => return Err(e),
        }
    }
    if filled == buf.len() {
        Ok(filled)
    } else {
        Err(AVERROR_INVALIDDATA)
    }
}

/// `avs_probe`: the 4-byte magic. The C probe buffer is zero-padded
/// (`AVPROBE_PADDING_SIZE`), so reads past `data` see 0.
///
/// The `+5` over `AVPROBE_SCORE_EXTENSION` keeps the score above the
/// extension probe so misdetection as an AviSynth script is avoided.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let b = |i: usize| data.get(i).copied().unwrap_or(0);
    if b(0) == b'w' && b(1) == b'W' && b(2) == 0x10 && b(3) == 0 {
        return AVPROBE_SCORE_EXTENSION + 5;
    }
    0
}

/// One `AVIndexEntry` analogue (all AVS audio entries are keyframes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AvsIndexEntry {
    pub pos: i64,
    pub timestamp: i64,
    pub size: i64,
}

/// AVS demuxer state (`AvsFormat` + the embedded `VocDecContext`).
#[derive(Debug, Default)]
pub struct AvsDemuxer {
    /// `VocDecContext.remaining_size` (first member of `AvsFormat` upstream,
    /// so `s->priv_data` aliases it inside `ff_voc_get_packet`).
    voc_remaining_size: i64,
    /// `VocDecContext.pts`.
    voc_pts: i64,
    /// `AvsFormat.st_video`: stream index, `None` until the first video block.
    st_video: Option<i32>,
    /// `AvsFormat.st_audio`: stream index, `None` until the first audio block.
    st_audio: Option<i32>,
    width: i32,
    height: i32,
    bits_per_sample: i32,
    fps: i32,
    nb_frames: i32,
    remaining_frame_size: i32,
    remaining_audio_size: i32,
    /// `AVStream.index_entries` of the audio stream (`av_add_index_entry`).
    index: Vec<AvsIndexEntry>,
    /// `AVFormatContext.audio_codec_id` stand-in (see module docs).
    pub audio_codec_id: i32,
}

impl AvsDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Index entries accumulated on the audio stream so far (dev/test
    /// introspection; upstream `av_add_index_entry` side effect).
    #[must_use]
    pub fn index_entries(&self) -> &[AvsIndexEntry] {
        &self.index
    }

    /// `av_add_index_entry` analogue: entries stay sorted by timestamp;
    /// duplicate timestamps update the existing entry.
    fn add_index_entry(&mut self, pos: i64, timestamp: i64, size: i64) -> i32 {
        if timestamp == AV_NOPTS_VALUE {
            return AVERROR_EINVAL;
        }
        // C truncates `size` to int before the range check.
        let size32 = size as i32;
        if size32 < 0 || size32 > 0x3FFF_FFFF {
            return AVERROR_EINVAL;
        }
        let size = i64::from(size32);
        match self.index.binary_search_by_key(&timestamp, |e| e.timestamp) {
            Ok(i) => {
                self.index[i].pos = pos;
                self.index[i].size = size;
                i as i32
            }
            Err(i) => {
                self.index.insert(
                    i,
                    AvsIndexEntry {
                        pos,
                        timestamp,
                        size,
                    },
                );
                i as i32
            }
        }
    }

    /// `ff_voc_get_packet` (`libavformat/voc_packet.c`), specialised to the
    /// AVS audio stream. `max_size` is `AvsFormat.remaining_audio_size`.
    fn voc_get_packet(
        &mut self,
        st: &mut AVStream,
        io: &mut dyn AvioRead,
        max_size: i32,
    ) -> Result<AVPacket, i32> {
        let par = &mut st.codecpar;
        let _ = self.add_index_entry(io.avio_tell(), self.voc_pts, self.voc_remaining_size);

        let mut tmp_codec: i32 = -1;
        let mut sample_rate: i32 = 0;
        let mut channels: i32 = 1;
        let mut max_size = max_size;

        while self.voc_remaining_size == 0 {
            if max_size < 4 {
                max_size = 0;
            }
            let block_type = avio_r8_local(io);
            if block_type == voc_type::EOF {
                return Err(AVERROR_EOF);
            }
            self.voc_remaining_size = i64::from(avio_rl24_local(io));
            if self.voc_remaining_size == 0 {
                // Length 0 means "up to the end of the file". Upstream
                // requires a seekable AVIOContext (AVIO_SEEKABLE_NORMAL) and
                // returns AVERROR(ENOSYS) otherwise; the local AvioRead has
                // no seekable flag, so the seekable path is assumed.
                let filesize = io.avio_size();
                if filesize - io.avio_tell() > i64::from(i32::MAX) {
                    return Err(AVERROR_INVALIDDATA);
                }
                self.voc_remaining_size = filesize - io.avio_tell();
            }
            max_size = max_size.wrapping_sub(4);

            match block_type {
                voc_type::VOICE_DATA => {
                    if self.voc_remaining_size < 2 {
                        self.voc_remaining_size = 0;
                        return Err(AVERROR_INVALIDDATA);
                    }
                    if par.sample_rate == 0 {
                        let rate_byte = avio_r8_local(io);
                        par.sample_rate = 1_000_000 / (256 - i32::from(rate_byte));
                        if sample_rate != 0 {
                            par.sample_rate = sample_rate;
                        }
                        // avpriv_set_pts_info(st, 64, 1, par->sample_rate):
                        // the rate is an int passed to an unsigned parameter.
                        if let Some(tb) = pts_info_time_base(1, par.sample_rate as u32) {
                            st.time_base = tb;
                            st.pts_wrap_bits = 64;
                        }
                        par.ch_layout.nb_channels = channels;
                        par.bits_per_coded_sample = av_get_bits_per_sample(par.codec_id);
                    } else {
                        avio_r8_local(io);
                    }
                    tmp_codec = i32::from(avio_r8_local(io));
                    self.voc_remaining_size -= 2;
                    max_size = max_size.wrapping_sub(2);
                    channels = 1;
                }
                voc_type::VOICE_DATA_CONT => {}
                voc_type::EXTENDED => {
                    sample_rate = i32::from(avio_rl16_local(io));
                    avio_r8_local(io); // codec, ignored by upstream
                    channels = i32::from(avio_r8_local(io)) + 1;
                    // int: 256000000 / (channels * (65536 - sample_rate)).
                    // The rate is a u16 (so 65536 - rate is 1..=65536) and
                    // channels is 1..=256: the divisor is 1..=16777216 and
                    // the C division can never trap.
                    sample_rate = 256_000_000 / (channels * (65536 - sample_rate));
                    self.voc_remaining_size = 0;
                    max_size = max_size.wrapping_sub(4);
                }
                voc_type::NEW_VOICE_DATA => {
                    if self.voc_remaining_size < 12 {
                        self.voc_remaining_size = 0;
                        return Err(AVERROR_INVALIDDATA);
                    }
                    if par.sample_rate == 0 {
                        par.sample_rate = avio_rl32_local(io) as i32;
                        // avpriv_set_pts_info(st, 64, 1, par->sample_rate).
                        if let Some(tb) = pts_info_time_base(1, par.sample_rate as u32) {
                            st.time_base = tb;
                            st.pts_wrap_bits = 64;
                        }
                        par.bits_per_coded_sample = i32::from(avio_r8_local(io));
                        channels = i32::from(avio_r8_local(io));
                        par.ch_layout.nb_channels = channels;
                    } else {
                        avio_skip_local(io, 6);
                    }
                    tmp_codec = i32::from(avio_rl16_local(io));
                    avio_skip_local(io, 4);
                    self.voc_remaining_size -= 12;
                    max_size = max_size.wrapping_sub(12);
                }
                _ => {
                    // Silence / marker / text / repetition: skipped.
                    avio_skip_local(io, self.voc_remaining_size);
                    // C: max_size -= voc->remaining_size (int64 -> int).
                    max_size = (i64::from(max_size) - self.voc_remaining_size) as i32;
                    self.voc_remaining_size = 0;
                }
            }
        }

        if par.sample_rate <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        if tmp_codec >= 0 {
            let codec = voc_codec_get_id(tmp_codec as u32);
            if par.codec_id == AV_CODEC_ID_NONE {
                par.codec_id = codec;
            } else if par.codec_id != codec {
                // av_log(AV_LOG_WARNING, "Ignoring mid-stream change in audio codec")
            }
            if par.codec_id == AV_CODEC_ID_NONE {
                if self.audio_codec_id == AV_CODEC_ID_NONE {
                    // av_log(error, "unknown codec tag") + AVERROR(EINVAL).
                    return Err(AVERROR_EINVAL);
                }
                // av_log(warning, "unknown codec tag"): the packet is still
                // returned; force_codec_ids() in the core then fills the
                // stream codec from AVFormatContext.audio_codec_id.
            }
        }

        par.bit_rate = i64::from(par.sample_rate)
            * i64::from(par.ch_layout.nb_channels)
            * i64::from(par.bits_per_coded_sample);

        if max_size <= 0 {
            max_size = 2048;
        }
        // C: int size = FFMIN(voc->remaining_size, max_size); (int64 -> int)
        let size = self.voc_remaining_size.min(i64::from(max_size)) as i32;
        self.voc_remaining_size -= i64::from(size);

        // Upstream assigns pkt->dts/pts, then advances voc->pts, even when
        // av_get_packet() fails; only its return value is propagated.
        let pts = self.voc_pts;
        let ret = av_get_packet(io, size);
        let duration = audio_frame_duration(par, size as usize);
        if duration > 0 && self.voc_pts != AV_NOPTS_VALUE {
            self.voc_pts += duration;
        } else {
            self.voc_pts = AV_NOPTS_VALUE;
        }
        let mut pkt = ret?;
        pkt.dts = pts;
        pkt.pts = pts;
        pkt.stream_index = st.index;
        pkt.time_base = st.time_base;
        // compute_pkt_fields fills the packet duration from the codecpar.
        pkt.duration = audio_frame_duration(par, pkt.data().len());
        Ok(pkt)
    }

    /// `avs_read_audio_packet`: returns `Ok((pkt, c_ret))` where `c_ret` is
    /// the C function's return value (0 = EOS, > 0 = bytes consumed), or
    /// `Err(e)` for the negative error paths.
    fn read_audio_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<(AVPacket, i32), i32> {
        let start = io.avio_tell();
        let audio_index = self
            .st_audio
            .expect("AVS audio stream exists before avs_read_audio_packet");
        let max_size = self.remaining_audio_size;
        let st = &mut ctx.streams[audio_index as usize];
        let ret = self.voc_get_packet(st, io, max_size);
        let size = io.avio_tell() - start;
        // C: avs->remaining_audio_size -= size; (int64 -> int truncation)
        self.remaining_audio_size = (i64::from(self.remaining_audio_size) - size) as i32;

        if let Err(e) = ret {
            if e == AVERROR_EIO {
                return Ok((AVPacket::default(), 0)); // this indicates EOS
            }
            return Err(e);
        }
        if size != i64::from(size as i32) {
            // av_packet_unref(pkt); return AVERROR(EDOM);
            return Err(AVERROR_EDOM);
        }

        let mut pkt = ret.expect("audio packet present on success");
        pkt.stream_index = audio_index;
        pkt.flags |= pkt_flag::KEY;
        Ok((pkt, size as i32))
    }

    /// `avs_read_video_packet`: `[palette block][video block]` packet.
    /// `time_base` is the video stream's (crate convention: the demuxer fills
    /// `pkt.time_base`; upstream `demux.c` installs it later).
    fn read_video_packet(
        &mut self,
        io: &mut dyn AvioRead,
        type_: u8,
        sub_type: u8,
        size: i32,
        palette: &[u8],
        palette_size: i32,
        time_base: AVRational,
    ) -> Result<AVPacket, i32> {
        // av_new_packet(pkt, size + palette_size)
        let total = size.wrapping_add(palette_size);
        if total < 0 {
            return Err(AVERROR_EINVAL);
        }
        let mut data: Vec<u8> = Vec::new();
        if data.try_reserve_exact(total as usize).is_err() {
            return Err(AVERROR_ENOMEM);
        }
        data.resize(total as usize, 0);

        if palette_size != 0 {
            data[0] = 0x00;
            data[1] = 0x03;
            data[2] = (palette_size & 0xFF) as u8;
            data[3] = ((palette_size >> 8) & 0xFF) as u8;
            data[4..palette_size as usize]
                .copy_from_slice(&palette[..(palette_size - 4) as usize]);
        }

        let p = palette_size as usize;
        data[p + 0] = sub_type;
        data[p + 1] = type_;
        data[p + 2] = (size & 0xFF) as u8;
        data[p + 3] = ((size >> 8) & 0xFF) as u8;

        // ret = ffio_read_size(pb, data + palette_size + 4, size - 4) + 4;
        let n = ffio_read_size(io, &mut data[p + 4..total as usize]);
        let ret = match n {
            Ok(k) => k as i32 + 4,
            Err(e) => e.wrapping_add(4),
        };
        if ret < 0 {
            return Err(ret);
        }

        // pkt->size = ret + palette_size;
        let pkt_size = ret.wrapping_add(palette_size);
        let mut pkt = AVPacket::new(&data[..pkt_size as usize]);
        let video_index = self
            .st_video
            .expect("AVS video stream exists before avs_read_video_packet");
        pkt.stream_index = video_index;
        pkt.time_base = time_base;
        if sub_type == 0 {
            pkt.flags |= pkt_flag::KEY;
        }
        Ok(pkt)
    }
}

impl InputFormat for AvsDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "avs"
    }

    fn long_name(&self) -> &'static str {
        "Argonaut Games Creature Shock"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        // s->ctx_flags |= AVFMTCTX_NOHEADER: modelled by lazy stream creation.
        // av_mallocz'd priv_data: read_header itself does not touch the VOC
        // state upstream, so reset it to the fresh-allocation value.
        self.voc_remaining_size = 0;
        self.voc_pts = 0;
        self.st_video = None;
        self.st_audio = None;
        self.index.clear();

        avio_skip_local(io, 4);
        self.width = i32::from(avio_rl16_local(io));
        self.height = i32::from(avio_rl16_local(io));
        self.bits_per_sample = i32::from(avio_rl16_local(io));
        self.fps = i32::from(avio_rl16_local(io));
        self.nb_frames = avio_rl32_local(io) as i32;
        self.remaining_frame_size = 0;
        self.remaining_audio_size = 0;

        if self.width != 318 || self.height != 198 {
            // av_log(AV_LOG_ERROR, "This avs pretend to be %dx%d when the avs
            // format is supposed to be 318x198 only.\n", width, height)
        }

        ctx.format_name = self.name().to_string();
        ctx.format_long_name = self.long_name().to_string();
        Ok(())
    }

    #[allow(clippy::too_many_lines)] // mirrors the upstream block loop
    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        if self.remaining_audio_size > 0 {
            if let Ok((pkt, n)) = self.read_audio_packet(ctx, io) {
                if n > 0 {
                    return Ok(pkt);
                }
            }
        }

        let mut palette_size: i32 = 0;
        let mut palette = [0u8; PALETTE_ARRAY_SIZE];

        loop {
            if self.remaining_frame_size <= 0 {
                if avio_rl16_local(io) == 0 {
                    // found EOF
                    return Err(AVERROR_INVALIDDATA);
                }
                // C: unsigned int subtraction assigned to int.
                self.remaining_frame_size = i32::from(avio_rl16_local(io)).wrapping_sub(4);
            }

            while self.remaining_frame_size > 0 {
                let sub_type = avio_r8_local(io);
                let type_ = avio_r8_local(io);
                let size = i32::from(avio_rl16_local(io));
                if size < 4 {
                    return Err(AVERROR_INVALIDDATA);
                }
                self.remaining_frame_size = self.remaining_frame_size.wrapping_sub(size);

                match type_ {
                    avs_block_type::PALETTE => {
                        if size - 4 > PALETTE_ARRAY_SIZE as i32 {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        ffio_read_size(io, &mut palette[..(size - 4) as usize])?;
                        palette_size = size;
                    }
                    avs_block_type::VIDEO => {
                        if self.st_video.is_none() {
                            let st = ctx.new_stream();
                            st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
                            st.codecpar.codec_id = AV_CODEC_ID_AVS;
                            st.codecpar.width = self.width;
                            st.codecpar.height = self.height;
                            st.codecpar.bits_per_coded_sample = self.bits_per_sample;
                            st.nb_frames = i64::from(self.nb_frames);
                            st.avg_frame_rate = AVRational::new(self.fps, 1);
                            // avformat_new_stream() default time base.
                            st.time_base = AVRational::new(1, 90_000);
                            st.pts_wrap_bits = 33;
                            self.st_video = Some(st.index);
                        }
                        let tb = ctx.streams[self.st_video.expect("video stream index") as usize]
                            .time_base;
                        return self.read_video_packet(
                            io, type_, sub_type, size, &palette, palette_size, tb,
                        );
                    }
                    avs_block_type::AUDIO => {
                        if self.st_audio.is_none() {
                            let st = ctx.new_stream();
                            st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
                            // avformat_new_stream() default time base.
                            st.time_base = AVRational::new(1, 90_000);
                            st.pts_wrap_bits = 33;
                            self.st_audio = Some(st.index);
                        }
                        self.remaining_audio_size = size - 4;
                        match self.read_audio_packet(ctx, io) {
                            Ok((pkt, n)) => {
                                if n != 0 {
                                    return Ok(pkt);
                                }
                            }
                            Err(e) => return Err(e),
                        }
                    }
                    _ => {
                        avio_skip_local(io, i64::from(size - 4));
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_format_core::avio::MemoryIo;

    /// 16-byte AVS header: magic, 318x198, 8 bps, 10 fps, `frames` frames.
    fn header(frames: u32) -> Vec<u8> {
        let mut v = vec![b'w', b'W', 0x10, 0x00];
        v.extend_from_slice(&318u16.to_le_bytes());
        v.extend_from_slice(&198u16.to_le_bytes());
        v.extend_from_slice(&8u16.to_le_bytes());
        v.extend_from_slice(&10u16.to_le_bytes());
        v.extend_from_slice(&frames.to_le_bytes());
        v
    }

    /// One frame: marker 1, frame_size, then the given blocks.
    fn frame(blocks: &[Vec<u8>]) -> Vec<u8> {
        let body = blocks.concat();
        let mut v = Vec::new();
        v.extend_from_slice(&1u16.to_le_bytes());
        v.extend_from_slice(&((body.len() + 4) as u16).to_le_bytes());
        v.extend_from_slice(&body);
        v
    }

    /// A block: sub_type, type, size (including the 4-byte header), payload.
    fn block(sub_type: u8, type_: u8, payload: &[u8]) -> Vec<u8> {
        let mut v = vec![sub_type, type_];
        v.extend_from_slice(&((payload.len() + 4) as u16).to_le_bytes());
        v.extend_from_slice(payload);
        v
    }

    fn run(data: &[u8]) -> (AvsDemuxer, AVFormatContext, Vec<AVPacket>, i32) {
        let mut demux = AvsDemuxer::new();
        let mut ctx = AVFormatContext::new("t.avs");
        let mut io = MemoryIo::from_slice(data);
        demux.read_header(&mut ctx, &mut io).unwrap();
        let mut packets = Vec::new();
        let end = loop {
            match demux.read_packet(&mut ctx, &mut io) {
                Ok(p) => packets.push(p),
                Err(e) => break e,
            }
        };
        (demux, ctx, packets, end)
    }

    #[test]
    fn probe_scores() {
        // The C probe buffer is zero-padded: a 3-byte "wW\x10" prefix reads
        // d[3] == 0 and matches, exactly like upstream.
        assert_eq!(
            probe_bytes(&[b'w', b'W', 0x10, 0x00]),
            AVPROBE_SCORE_EXTENSION + 5
        );
        assert_eq!(probe_bytes(&[b'w', b'W', 0x10]), AVPROBE_SCORE_EXTENSION + 5);
        assert_eq!(probe_bytes(&[b'w', b'W']), 0);
        assert_eq!(probe_bytes(&[b'w', b'W', 0x11, 0x00]), 0);
        assert_eq!(probe_bytes(&[]), 0);
        assert_eq!(
            AvsDemuxer::new().probe(&[b'w', b'W', 0x10, 0x00]),
            55
        );
        assert_eq!(AvsDemuxer::new().name(), "avs");
        assert_eq!(
            AvsDemuxer::new().long_name(),
            "Argonaut Games Creature Shock"
        );
    }

    #[test]
    fn header_fields() {
        let mut v = vec![b'w', b'W', 0x10, 0x00];
        v.extend_from_slice(&320u16.to_le_bytes());
        v.extend_from_slice(&200u16.to_le_bytes());
        v.extend_from_slice(&16u16.to_le_bytes());
        v.extend_from_slice(&25u16.to_le_bytes());
        v.extend_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
        let mut demux = AvsDemuxer::new();
        let mut ctx = AVFormatContext::new("t.avs");
        let mut io = MemoryIo::from_slice(&v);
        demux.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(demux.width, 320);
        assert_eq!(demux.height, 200);
        assert_eq!(demux.bits_per_sample, 16);
        assert_eq!(demux.fps, 25);
        assert_eq!(demux.nb_frames, 0xDEAD_BEEFu32 as i32);
        assert_eq!(demux.remaining_frame_size, 0);
        assert_eq!(demux.remaining_audio_size, 0);
        assert!(demux.st_video.is_none());
        assert!(demux.st_audio.is_none());
        assert_eq!(ctx.format_name, "avs");
        assert_eq!(ctx.format_long_name, "Argonaut Games Creature Shock");
    }

    #[test]
    fn video_packet_with_palette() {
        // Palette block: 4-byte header + 6 payload bytes; video block: 4-byte
        // header + 4 payload bytes.
        let mut pal = block(0, avs_block_type::PALETTE, &[0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF]);
        pal[0] = 0; // sub_type of the palette block is irrelevant
        let vid = block(0, avs_block_type::VIDEO, &[1, 2, 3, 4]);
        let data = {
            let mut v = header(1);
            v.extend_from_slice(&frame(&[pal, vid]));
            v
        };
        let (demux, ctx, packets, end) = run(&data);
        assert_eq!(end, AVERROR_INVALIDDATA, "EOF after the frame");
        assert_eq!(packets.len(), 1);
        let p = &packets[0];
        // [00 03 0A 00 | palette payload | 00 01 08 00 | video payload]
        assert_eq!(
            p.data(),
            &[0x00, 0x03, 0x0A, 0x00, 0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF, 0x00, 0x01, 0x08, 0x00, 1, 2, 3, 4]
        );
        assert_eq!(p.stream_index, 0);
        assert_eq!(p.flags & pkt_flag::KEY, pkt_flag::KEY, "sub_type 0 = key");
        assert_eq!(p.pts, AV_NOPTS_VALUE);
        assert_eq!(p.dts, AV_NOPTS_VALUE);
        assert_eq!(p.pos, -1, "av_new_packet leaves pos at -1");
        assert_eq!(p.time_base, AVRational::new(1, 90_000));
        assert_eq!(ctx.streams.len(), 1);
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_VIDEO);
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_AVS);
        assert_eq!(st.codecpar.width, 318);
        assert_eq!(st.codecpar.height, 198);
        assert_eq!(st.codecpar.bits_per_coded_sample, 8);
        assert_eq!(st.nb_frames, 1);
        assert_eq!(st.avg_frame_rate, AVRational::new(10, 1));
        assert_eq!(st.r_frame_rate, AVRational::new(0, 1));
        assert_eq!(st.time_base, AVRational::new(1, 90_000));
        assert_eq!(st.pts_wrap_bits, 33);
        assert!(demux.st_video.is_some());
        assert!(demux.st_audio.is_none());
    }

    #[test]
    fn video_non_key_and_last_palette_wins() {
        // Two palette blocks before the video: the second one is emitted.
        let pal1 = block(0, avs_block_type::PALETTE, &[0x11, 0x22]);
        let pal2 = block(0, avs_block_type::PALETTE, &[0x33, 0x44, 0x55]);
        let vid = block(1, avs_block_type::VIDEO, &[9]);
        let data = {
            let mut v = header(1);
            v.extend_from_slice(&frame(&[pal1, pal2, vid]));
            v
        };
        let (_, _, packets, _) = run(&data);
        assert_eq!(packets.len(), 1);
        let p = &packets[0];
        // Second palette (size 7) wins: 00 03 07 00 | 33 44 55 | 01 01 05 00 | 09
        assert_eq!(
            p.data(),
            &[0x00, 0x03, 0x07, 0x00, 0x33, 0x44, 0x55, 0x01, 0x01, 0x05, 0x00, 9]
        );
        assert_eq!(p.flags & pkt_flag::KEY, 0, "sub_type 1 = not key");
    }

    #[test]
    fn audio_voc_block1() {
        // VOC block 1: rate byte 0x83 (8000 Hz), codec 0 (PCM U8), 4 payload.
        let voc = [0x01u8, 6, 0, 0, 0x83, 0x00, 1, 2, 3, 4];
        let aud = block(0, avs_block_type::AUDIO, &voc);
        let data = {
            let mut v = header(1);
            v.extend_from_slice(&frame(&[aud]));
            v
        };
        let (demux, ctx, packets, end) = run(&data);
        assert_eq!(end, AVERROR_INVALIDDATA, "EOF after the frame");
        assert_eq!(packets.len(), 1);
        let p = &packets[0];
        assert_eq!(p.data(), &[1, 2, 3, 4]);
        assert_eq!(p.stream_index, 0, "audio-only file: first stream");
        assert_eq!(p.flags & pkt_flag::KEY, pkt_flag::KEY);
        assert_eq!(p.pts, 0);
        assert_eq!(p.dts, 0);
        assert_eq!(p.duration, 4, "PCM U8: 4 bytes / 1 channel");
        // 16 header + 4 frame + 4 AVS block + 4 VOC block + 2 rate/codec.
        assert_eq!(p.pos, 30, "av_get_packet pos");
        assert_eq!(p.time_base, AVRational::new(1, 8000));
        assert_eq!(ctx.streams.len(), 1);
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_AUDIO);
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_PCM_U8);
        assert_eq!(st.codecpar.sample_rate, 8000);
        assert_eq!(st.codecpar.ch_layout.nb_channels, 1);
        assert_eq!(
            st.codecpar.bits_per_coded_sample, 0,
            "block 1 reads it before the codec byte"
        );
        assert_eq!(st.codecpar.bit_rate, 0);
        assert_eq!(st.time_base, AVRational::new(1, 8000));
        assert_eq!(st.pts_wrap_bits, 64);
        assert_eq!(demux.voc_pts, 4);
        assert_eq!(demux.remaining_audio_size, 0);
        assert_eq!(demux.index_entries().len(), 1);
        // av_add_index_entry runs before the VOC block header is consumed.
        assert_eq!(demux.index_entries()[0].pos, 24);
        assert_eq!(demux.index_entries()[0].timestamp, 0);
        assert_eq!(demux.index_entries()[0].size, 0);
    }

    #[test]
    fn audio_fast_path_and_packetization() {
        // VOC block 1 with 10 payload bytes; the AVS audio block is 16 bytes
        // (4 header + 12). max_size = 12, so one packet of 10 bytes.
        let voc = [0x01u8, 12, 0, 0, 0x83, 0x00, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
        let aud = block(0, avs_block_type::AUDIO, &voc);
        let data = {
            let mut v = header(1);
            v.extend_from_slice(&frame(&[aud]));
            v
        };
        let (demux, _, packets, _) = run(&data);
        assert_eq!(packets.len(), 1);
        assert_eq!(packets[0].data(), &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]);
        assert_eq!(demux.remaining_audio_size, 0);
    }

    #[test]
    fn audio_voc_eof_terminates() {
        // VOC EOF block (type 0) inside the audio block: ff_voc_get_packet
        // returns AVERROR_EOF (not EIO), so avs_read_audio_packet propagates
        // it and the whole AVS demux ends — the video block after it is not
        // read (upstream quirk).
        let voc = [0x00u8];
        let aud = block(0, avs_block_type::AUDIO, &voc);
        let vid = block(0, avs_block_type::VIDEO, &[7]);
        let data = {
            let mut v = header(1);
            v.extend_from_slice(&frame(&[aud, vid]));
            v
        };
        let (_, ctx, packets, end) = run(&data);
        assert_eq!(end, AVERROR_EOF);
        assert!(packets.is_empty());
        assert_eq!(ctx.streams.len(), 1, "only the audio stream was created");
    }

    #[test]
    fn audio_voc_block8_extended_then_block1() {
        // Extended block (8): rate 0x0600 -> 256000000/(1*(65536-1536)) =
        // 4000 Hz, then a voice-data block (1) whose rate byte is overridden
        // by the extended block's sample rate.
        let ext = [0x08u8, 4, 0, 0, 0x00, 0x06, 0x00, 0x00];
        let voice = [0x01u8, 6, 0, 0, 0x83, 0x00, 0xAA, 0xBB, 0xCC, 0xDD];
        let mut voc = Vec::new();
        voc.extend_from_slice(&ext);
        voc.extend_from_slice(&voice);
        let aud = block(0, avs_block_type::AUDIO, &voc);
        let data = {
            let mut v = header(1);
            v.extend_from_slice(&frame(&[aud]));
            v
        };
        let (demux, ctx, packets, _) = run(&data);
        assert_eq!(packets.len(), 1);
        assert_eq!(packets[0].data(), &[0xAA, 0xBB, 0xCC, 0xDD]);
        assert_eq!(packets[0].pts, 0);
        assert_eq!(packets[0].duration, 4);
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.sample_rate, 4000);
        assert_eq!(st.time_base, AVRational::new(1, 4000));
        assert_eq!(st.codecpar.ch_layout.nb_channels, 1);
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_PCM_U8);
        assert_eq!(st.codecpar.bits_per_coded_sample, 0);
        assert_eq!(demux.voc_pts, 4);
    }

    #[test]
    fn audio_voc_block2_cont() {
        // A continuation block (2) carries payload without a header; the
        // sample rate must already be set by a previous block.
        let voice = [0x01u8, 4, 0, 0, 0x83, 0x00, 1, 2];
        let cont = [0x02u8, 4, 0, 0, 0xAA, 0xBB, 0xCC, 0xDD];
        let mut voc = Vec::new();
        voc.extend_from_slice(&voice);
        voc.extend_from_slice(&cont);
        let aud = block(0, avs_block_type::AUDIO, &voc);
        let data = {
            let mut v = header(1);
            v.extend_from_slice(&frame(&[aud]));
            v
        };
        let (_, ctx, packets, _) = run(&data);
        assert_eq!(packets.len(), 2);
        assert_eq!(packets[0].data(), &[1, 2]);
        assert_eq!(packets[1].data(), &[0xAA, 0xBB, 0xCC, 0xDD]);
        assert_eq!(packets[1].pts, 2);
        assert_eq!(ctx.streams[0].codecpar.sample_rate, 8000);
    }

    #[test]
    fn audio_voc_block9_new_voice_data() {
        // VOC block 9: rate 8000, bps 8, channels 1, codec 0, 4 payload bytes.
        let voc = [
            0x09u8, 16, 0, 0, // type + length (12 header + 4 payload)
            0x40, 0x1F, 0x00, 0x00, // rate 8000
            0x08, // bits per sample
            0x01, // channels
            0x00, 0x00, // codec 0
            0x00, 0x00, 0x00, 0x00, // 4 skipped bytes
            0x01, 0x02, 0x03, 0x04, // payload
        ];
        let aud = block(0, avs_block_type::AUDIO, &voc);
        let data = {
            let mut v = header(1);
            v.extend_from_slice(&frame(&[aud]));
            v
        };
        let (demux, ctx, packets, _) = run(&data);
        assert_eq!(packets.len(), 1);
        assert_eq!(packets[0].data(), &[1, 2, 3, 4]);
        assert_eq!(packets[0].duration, 4);
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.sample_rate, 8000);
        assert_eq!(st.codecpar.bits_per_coded_sample, 8);
        assert_eq!(st.codecpar.ch_layout.nb_channels, 1);
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_PCM_U8);
        assert_eq!(st.codecpar.bit_rate, 8000 * 1 * 8);
        assert_eq!(demux.voc_pts, 4);
    }

    #[test]
    fn audio_voc_skipped_blocks() {
        // Silence (3), marker (4), ASCII (5), repetition start/end (6/7) are
        // skipped; a non-zero repetition length keeps the voice block after.
        let sil = [0x03u8, 2, 0, 0, 0x00, 0x00];
        let marker = [0x04u8, 1, 0, 0, 0x00];
        let ascii = [0x05u8, 2, 0, 0, b'h', b'i'];
        let rep = [0x06u8, 2, 0, 0, 0x01, 0x00];
        let rend = [0x07u8, 1, 0, 0, 0x00];
        let voice = [0x01u8, 4, 0, 0, 0x83, 0x00, 1, 2];
        let mut voc = Vec::new();
        voc.extend_from_slice(&sil);
        voc.extend_from_slice(&marker);
        voc.extend_from_slice(&ascii);
        voc.extend_from_slice(&rep);
        voc.extend_from_slice(&rend);
        voc.extend_from_slice(&voice);
        let aud = block(0, avs_block_type::AUDIO, &voc);
        let data = {
            let mut v = header(1);
            v.extend_from_slice(&frame(&[aud]));
            v
        };
        let (_, ctx, packets, _) = run(&data);
        assert_eq!(packets.len(), 1);
        assert_eq!(packets[0].data(), &[1, 2]);
        assert_eq!(ctx.streams[0].codecpar.sample_rate, 8000);
    }

    #[test]
    fn audio_voc_length_zero_rest_of_file() {
        // VOC block 1 with length 0: the payload is the rest of the file.
        let voc = [0x01u8, 0, 0, 0, 0x83, 0x00, 0xAA, 0xBB];
        let aud = block(0, avs_block_type::AUDIO, &voc);
        let data = {
            let mut v = header(1);
            v.extend_from_slice(&frame(&[aud]));
            v
        };
        let (_, _, packets, _) = run(&data);
        assert_eq!(packets.len(), 1);
        // remaining_size = filesize - tell = 2 payload bytes.
        assert_eq!(packets[0].data(), &[0xAA, 0xBB]);
    }

    #[test]
    fn audio_voc_invalid_sample_rate() {
        // VOC block 9 with sample_rate 0: avpriv_set_pts_info is ignored and
        // the parser fails with AVERROR_INVALIDDATA.
        let voc = [
            0x09u8, 13, 0, 0, // type + length (12 header + 1 payload)
            0x00, 0x00, 0x00, 0x00, // rate 0
            0x08, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01,
        ];
        let aud = block(0, avs_block_type::AUDIO, &voc);
        let data = {
            let mut v = header(1);
            v.extend_from_slice(&frame(&[aud]));
            v
        };
        let mut demux = AvsDemuxer::new();
        let mut ctx = AVFormatContext::new("t.avs");
        let mut io = MemoryIo::from_slice(&data);
        demux.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(
            demux.read_packet(&mut ctx, &mut io).unwrap_err(),
            AVERROR_INVALIDDATA
        );
        // The time base stays at the avformat_new_stream default.
        assert_eq!(ctx.streams[0].time_base, AVRational::new(1, 90_000));
        assert_eq!(ctx.streams[0].codecpar.sample_rate, 0);
        assert_eq!(ctx.streams[0].codecpar.ch_layout.nb_channels, 1);
    }

    #[test]
    fn audio_voc_unknown_codec_tag() {
        // VOC block 1 with codec byte 5 (not in ff_voc_codec_tags).
        let voc = [0x01u8, 6, 0, 0, 0x83, 0x05, 1, 2, 3, 4];
        let aud = block(0, avs_block_type::AUDIO, &voc);
        let data = {
            let mut v = header(1);
            v.extend_from_slice(&frame(&[aud]));
            v
        };
        let mut demux = AvsDemuxer::new();
        let mut ctx = AVFormatContext::new("t.avs");
        let mut io = MemoryIo::from_slice(&data);
        demux.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(
            demux.read_packet(&mut ctx, &mut io).unwrap_err(),
            AVERROR_EINVAL
        );
        // The VOC parser set voc_remaining_size before the codec check, so the
        // next call (the audio fast path) reads the payload: this is why
        // ffprobe 9.1 still lists the packet after logging the error.
        let p = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.data(), &[1, 2, 3, 4]);
        assert_eq!(p.pts, 0);
        assert_eq!(p.pos, 30);
        assert_eq!(ctx.streams[0].codecpar.codec_id, AV_CODEC_ID_NONE);
        // With audio_codec_id set, the packet is returned on the first call.
        let mut demux = AvsDemuxer::new();
        demux.audio_codec_id = AV_CODEC_ID_PCM_U8;
        let mut ctx = AVFormatContext::new("t.avs");
        let mut io = MemoryIo::from_slice(&data);
        demux.read_header(&mut ctx, &mut io).unwrap();
        let p = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.data(), &[1, 2, 3, 4]);
        assert_eq!(ctx.streams[0].codecpar.codec_id, AV_CODEC_ID_NONE);
    }

    #[test]
    fn audio_voc_midstream_codec_change() {
        // Block 1 sets PCM U8; a second block 1 with codec 4 (S16LE) is
        // ignored (upstream logs a warning).
        let v1 = [0x01u8, 4, 0, 0, 0x83, 0x00, 1, 2];
        let v2 = [0x01u8, 4, 0, 0, 0x83, 0x04, 3, 4];
        let mut voc = Vec::new();
        voc.extend_from_slice(&v1);
        voc.extend_from_slice(&v2);
        let aud = block(0, avs_block_type::AUDIO, &voc);
        let data = {
            let mut v = header(1);
            v.extend_from_slice(&frame(&[aud]));
            v
        };
        let (_, ctx, packets, _) = run(&data);
        assert_eq!(packets.len(), 2);
        assert_eq!(packets[0].data(), &[1, 2]);
        assert_eq!(packets[1].data(), &[3, 4]);
        assert_eq!(ctx.streams[0].codecpar.codec_id, AV_CODEC_ID_PCM_U8);
    }

    #[test]
    fn errors() {
        // Block size < 4.
        let vid = [0u8, avs_block_type::VIDEO, 0x03, 0x00];
        let data = {
            let mut v = header(1);
            v.extend_from_slice(&frame(&[vid.to_vec()]));
            v
        };
        let mut demux = AvsDemuxer::new();
        let mut ctx = AVFormatContext::new("t.avs");
        let mut io = MemoryIo::from_slice(&data);
        demux.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(
            demux.read_packet(&mut ctx, &mut io).unwrap_err(),
            AVERROR_INVALIDDATA
        );

        // Frame marker 0 (EOF).
        let data = header(0);
        let mut demux = AvsDemuxer::new();
        let mut ctx = AVFormatContext::new("t.avs");
        let mut io = MemoryIo::from_slice(&data);
        demux.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(
            demux.read_packet(&mut ctx, &mut io).unwrap_err(),
            AVERROR_INVALIDDATA
        );

        // Empty file (no header): avio_rl16 returns 0 -> INVALIDDATA.
        let mut demux = AvsDemuxer::new();
        let mut ctx = AVFormatContext::new("t.avs");
        let mut io = MemoryIo::from_slice(&[]);
        demux.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(
            demux.read_packet(&mut ctx, &mut io).unwrap_err(),
            AVERROR_INVALIDDATA
        );

        // Palette larger than 4 + 3*256.
        let pal = block(0, avs_block_type::PALETTE, &[0u8; 773]);
        let data = {
            let mut v = header(1);
            v.extend_from_slice(&frame(&[pal]));
            v
        };
        let mut demux = AvsDemuxer::new();
        let mut ctx = AVFormatContext::new("t.avs");
        let mut io = MemoryIo::from_slice(&data);
        demux.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(
            demux.read_packet(&mut ctx, &mut io).unwrap_err(),
            AVERROR_INVALIDDATA
        );

        // Truncated video payload: ffio_read_size + 4 -> INVALIDDATA + 4.
        let vid = block(0, avs_block_type::VIDEO, &[1, 2, 3, 4]);
        let mut data = header(1);
        data.extend_from_slice(&frame(&[vid]));
        data.truncate(data.len() - 2); // cut two payload bytes
        let mut demux = AvsDemuxer::new();
        let mut ctx = AVFormatContext::new("t.avs");
        let mut io = MemoryIo::from_slice(&data);
        demux.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(
            demux.read_packet(&mut ctx, &mut io).unwrap_err(),
            AVERROR_INVALIDDATA.wrapping_add(4)
        );
    }

    #[test]
    fn game_data_and_unknown_blocks_skipped() {
        let game = block(0, avs_block_type::GAME_DATA, &[1, 2, 3]);
        let unk = block(0, 0x05, &[4, 5]);
        let vid = block(0, avs_block_type::VIDEO, &[6]);
        let data = {
            let mut v = header(1);
            v.extend_from_slice(&frame(&[game, unk, vid]));
            v
        };
        let (_, _, packets, _) = run(&data);
        assert_eq!(packets.len(), 1);
        // The video packet always carries its own 4-byte block header.
        assert_eq!(packets[0].data(), &[0, 1, 5, 0, 6]);
    }

    #[test]
    fn frame_size_smaller_than_four() {
        // Frame size 1..=3 leaves remaining_frame_size negative: the outer
        // loop reads the next u16 as a new frame marker.
        let mut v = header(1);
        v.extend_from_slice(&1u16.to_le_bytes()); // marker
        v.extend_from_slice(&2u16.to_le_bytes()); // frame_size = 2 -> -2
        v.extend_from_slice(&1u16.to_le_bytes()); // next marker
        v.extend_from_slice(&9u16.to_le_bytes()); // frame_size = 9
        v.extend_from_slice(&[0u8, avs_block_type::VIDEO, 0x05, 0x00, 0xAA]);
        let mut demux = AvsDemuxer::new();
        let mut ctx = AVFormatContext::new("t.avs");
        let mut io = MemoryIo::from_slice(&v);
        demux.read_header(&mut ctx, &mut io).unwrap();
        let p = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.data(), &[0, 1, 5, 0, 0xAA]);
    }

    #[test]
    fn eio_is_eos() {
        // A protocol error (EIO) from av_get_packet is turned into EOS (0).
        struct EioIo {
            data: Vec<u8>,
            pos: usize,
        }
        impl AvioRead for EioIo {
            fn avio_read(&mut self, buf: &mut [u8]) -> Result<usize, i32> {
                if self.pos >= 16 + 4 + 4 + 4 {
                    return Err(AVERROR_EIO);
                }
                let n = buf.len().min(self.data.len() - self.pos);
                buf[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
                self.pos += n;
                Ok(n)
            }
            fn avio_read_line(&mut self, buf: &mut [u8]) -> Result<usize, i32> {
                self.avio_read(buf)
            }
            fn avio_seek(&mut self, offset: i64, whence: i32) -> Result<i64, i32> {
                let base = match whence {
                    0 => 0,
                    1 => self.pos as i64,
                    2 => self.data.len() as i64,
                    _ => return Err(-22),
                };
                let target = base + offset;
                if target < 0 {
                    return Err(-22);
                }
                self.pos = target as usize;
                Ok(target)
            }
            fn avio_tell(&mut self) -> i64 {
                self.pos as i64
            }
            fn avio_size(&self) -> i64 {
                self.data.len() as i64
            }
            fn avio_eof(&self) -> bool {
                self.pos >= self.data.len()
            }
        }
        // VOC block 1 with 8 payload bytes; the IO errors after the 4-byte
        // VOC header (16 header + 4 frame + 4 block + 4 voc = 28).
        let voc = [0x01u8, 10, 0, 0, 0x83, 0x00, 1, 2, 3, 4, 5, 6, 7, 8];
        let aud = block(0, avs_block_type::AUDIO, &voc);
        let mut data = header(1);
        data.extend_from_slice(&frame(&[aud]));
        let mut demux = AvsDemuxer::new();
        let mut ctx = AVFormatContext::new("t.avs");
        let mut io = EioIo { data, pos: 0 };
        demux.read_header(&mut ctx, &mut io).unwrap();
        // The audio packet read hits EIO -> EOS -> the block loop continues
        // and then finds EOF -> INVALIDDATA.
        assert_eq!(
            demux.read_packet(&mut ctx, &mut io).unwrap_err(),
            AVERROR_INVALIDDATA
        );
    }

    #[test]
    fn voc_helpers() {
        assert_eq!(voc_codec_get_id(0x00), AV_CODEC_ID_PCM_U8);
        assert_eq!(voc_codec_get_id(0x01), AV_CODEC_ID_ADPCM_SBPRO_4);
        assert_eq!(voc_codec_get_id(0x02), AV_CODEC_ID_ADPCM_SBPRO_3);
        assert_eq!(voc_codec_get_id(0x03), AV_CODEC_ID_ADPCM_SBPRO_2);
        assert_eq!(voc_codec_get_id(0x04), AV_CODEC_ID_PCM_S16LE);
        assert_eq!(voc_codec_get_id(0x06), AV_CODEC_ID_PCM_ALAW);
        assert_eq!(voc_codec_get_id(0x07), AV_CODEC_ID_PCM_MULAW);
        assert_eq!(voc_codec_get_id(0x0200), AV_CODEC_ID_ADPCM_CT);
        assert_eq!(voc_codec_get_id(0x05), AV_CODEC_ID_NONE);
        assert_eq!(av_get_bits_per_sample(AV_CODEC_ID_NONE), 0);
        assert_eq!(av_get_bits_per_sample(AV_CODEC_ID_ADPCM_SBPRO_2), 2);
        assert_eq!(av_get_bits_per_sample(AV_CODEC_ID_ADPCM_SBPRO_3), 3);
        assert_eq!(av_get_bits_per_sample(AV_CODEC_ID_ADPCM_SBPRO_4), 4);
        assert_eq!(av_get_bits_per_sample(AV_CODEC_ID_PCM_U8), 8);
        assert_eq!(av_get_bits_per_sample(AV_CODEC_ID_PCM_S16LE), 16);
        assert_eq!(av_get_bits_per_sample(AV_CODEC_ID_ADPCM_CT), 4);
        let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_U8);
        par.ch_layout.nb_channels = 1;
        assert_eq!(audio_frame_duration(&par, 100), 100);
        let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S16LE);
        par.ch_layout.nb_channels = 1;
        assert_eq!(audio_frame_duration(&par, 100), 50);
        let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_ADPCM_SBPRO_4);
        par.ch_layout.nb_channels = 1;
        assert_eq!(audio_frame_duration(&par, 100), 0);
        assert_eq!(
            pts_info_time_base(1, 8000),
            Some(AVRational::new(1, 8000))
        );
        assert_eq!(pts_info_time_base(1, 0), None);
        assert_eq!(pts_info_time_base(1, u32::MAX), None);
    }

    #[test]
    fn add_index_entry_semantics() {
        let mut d = AvsDemuxer::new();
        assert_eq!(d.add_index_entry(10, 0, 5), 0);
        assert_eq!(d.add_index_entry(20, 10, 6), 1);
        // Duplicate timestamp updates the entry.
        assert_eq!(d.add_index_entry(30, 0, 7), 0);
        assert_eq!(d.index_entries().len(), 2);
        assert_eq!(d.index_entries()[0].pos, 30);
        assert_eq!(d.index_entries()[0].size, 7);
        // NOPTS and out-of-range sizes are rejected.
        assert_eq!(d.add_index_entry(0, AV_NOPTS_VALUE, 0), AVERROR_EINVAL);
        assert_eq!(d.add_index_entry(0, 0, -1), AVERROR_EINVAL);
        assert_eq!(d.add_index_entry(0, 0, 0x4000_0000), AVERROR_EINVAL);
        // Insertion keeps the timestamp order.
        assert_eq!(d.add_index_entry(40, 5, 8), 1);
        assert_eq!(
            d.index_entries()
                .iter()
                .map(|e| e.timestamp)
                .collect::<Vec<_>>(),
            [0, 5, 10]
        );
    }

    #[test]
    fn local_avio_helpers() {
        let data = [1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13];
        let mut io = MemoryIo::from_slice(&data);
        assert_eq!(avio_r8_local(&mut io), 1);
        assert_eq!(avio_rl16_local(&mut io), 0x0302);
        assert_eq!(avio_rl24_local(&mut io), 0x060504);
        assert_eq!(avio_rl32_local(&mut io), 0x0A090807);
        avio_skip_local(&mut io, 1);
        assert_eq!(io.avio_tell(), 11);
        assert_eq!(ffio_read_size(&mut io, &mut [0u8; 1]), Ok(1));
        assert_eq!(io.avio_tell(), 12);
        assert_eq!(
            ffio_read_size(&mut io, &mut [0u8; 4]),
            Err(AVERROR_INVALIDDATA)
        );
    }
}
