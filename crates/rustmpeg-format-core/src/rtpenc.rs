//! `libavformat/rtpenc.c` + `libavformat/rtpenc.h` + `libavformat/rtpenc_aac.c`
//! -- the RTP muxer context and the pure-CPU payloader core (FFmpeg
//! release/9.1).
//!
//! Ported literally:
//! - [`RTPMuxContext`] (all `rtpenc.h` fields) and the `FF_RTP_FLAG_*` flags
//! - [`is_supported`]
//! - [`ff_rtp_send_data`] (the RTP header writer)
//! - [`ff_rtp_send_aac`] (`rtpenc_aac.c`, RFC 3640 MPEG4-GENERIC)
//! - [`rtp_send_raw`], [`rtp_send_mpegaudio`], [`rtp_send_samples`],
//!   [`rtp_send_mpegts_raw`], [`rtp_send_ilbc`]
//!
//! # Rust model
//!
//! * The C `AVFormatContext *s1` / `AVStream *st` are not threaded through:
//!   the local [`AVFormatContext`](crate::context::AVFormatContext) is a
//!   reduced model with no `pb`/`max_delay`/`packet_size`/`strict_std_compliance`
//!   and no `start_time_realtime`. Instead [`RTPMuxContext`] carries two
//!   documented extra fields â€” [`RTPMuxContext::max_delay`] (copied from
//!   `AVFormatContext.max_delay`) and [`RTPMuxContext::stream_time_base`]
//!   (copied from `AVStream.time_base`) â€” and every send function takes the
//!   output [`AVIOContext`](crate::aviobuf::AVIOContext) explicitly:
//!   `ff_rtp_send_data(s, pb, buf, len, m)`.
//! * `s->buf` / `s->buf_ptr` are a `Vec<u8>` plus a byte offset
//!   (`buf_ptr`), preserving the C pointer arithmetic (`buf_ptr - buf`,
//!   `buf + off`).
//! * `av_malloc(packet_size)` is `vec![0; packet_size]`; the C buffer is
//!   uninitialized but every byte read is written first.
//! * `s->cname` is `Option<String>` (C `const char *`, NULL = none).
//! * The C payloaders pass a pointer into `s->buf` straight to
//!   `ff_rtp_send_data` (zero copy). Safe Rust cannot borrow `self.buf`
//!   immutably while `ff_rtp_send_data` mutates `self`, so the
//!   `send_buf`/`send_range` helpers copy the payload out first. The bytes
//!   on the wire are identical.
//!
//! # Documented skips
//!
//! * The container muxer glue (`rtp_write_header`, `rtp_write_packet`,
//!   `rtp_write_trailer`, `rtp_deinit`, `rtcp_send_sr`, the `ff_rtp_muxer`
//!   `FFOutputFormat` and its AVOption/AVClass tables) is not ported: it
//!   needs the full `AVFormatContext` (packet_size, strict_std_compliance,
//!   start_time_realtime, pb, streams[0]->codecpar) which the local model
//!   does not carry. Callers drive the payloaders directly.
//! * `ff_rtp_chain_mux_open` (`rtpenc_chain.c`) is not ported (needs
//!   `av_guess_format("rtp")` + `avformat_write_header`).
//! * `av_log` calls are dropped.
//! * `ff_ntp_time` / `av_get_random_seed` (only used by the skipped
//!   write_header/rtcp paths) are not needed here.
//!
//! # Traps
//!
//! * [`ff_rtp_send_aac`] computes `len = buf_ptr - buf` (the *current*
//!   fill level) but the flush condition compares `len + size` against
//!   `max_payload_size` (not `max_packet_size`), and the AU-header
//!   memmove shifts by `au_size` bytes leaving a 2-byte hole that the
//!   `AV_WB16(p, au_size * 8)` fills.
//! * The `av_compare_ts(cur_timestamp - timestamp, ...)` subtraction is
//!   **unsigned** u32 wraparound before the i64 conversion.
//! * In the fragmentation branch `max_packet_size` is recomputed as
//!   `max_payload_size - 4` (not `- max_au_headers_size`), and the marker
//!   bit is `len == size` *after* `size -= len`... actually the C passes
//!   `len == size` evaluated before the subtraction (the original `size`).
//! * [`rtp_send_samples`] aligns the packet size down to a whole number of
//!   samples (`aligned_samples_size = sample_size_bits / gcd(sample_size_bits, 8)`).
//! * [`rtp_send_mpegaudio`] only flushes when `len > 4` (a bare 4-byte
//!   header is kept), and fragments with a 4-byte `{0,0,count>>8,count}`
//!   header.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::missing_errors_doc,
    clippy::must_use_candidate,
    clippy::similar_names,
    clippy::too_many_lines
)]

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_util::mathematics::{av_compare_ts, av_gcd};
use rustmpeg_util::AVRational;

use crate::aviobuf::AVIOContext;
use crate::context::AV_TIME_BASE_Q;

/// `FF_RTP_FLAG_MP4A_LATM` (rtpenc.h).
pub const FF_RTP_FLAG_MP4A_LATM: i32 = 1;
/// `FF_RTP_FLAG_RFC2190` (rtpenc.h).
pub const FF_RTP_FLAG_RFC2190: i32 = 2;
/// `FF_RTP_FLAG_SKIP_RTCP` (rtpenc.h).
pub const FF_RTP_FLAG_SKIP_RTCP: i32 = 4;
/// `FF_RTP_FLAG_H264_MODE0` (rtpenc.h).
pub const FF_RTP_FLAG_H264_MODE0: i32 = 8;
/// `FF_RTP_FLAG_SEND_BYE` (rtpenc.h).
pub const FF_RTP_FLAG_SEND_BYE: i32 = 16;

/// `RTCP_SR_SIZE` (rtpenc.c).
pub const RTCP_SR_SIZE: i32 = 28;

/// `RTPMuxContext` (rtpenc.h).
///
/// `max_delay` and `stream_time_base` are documented local additions: the C
/// reads them from `s1->max_delay` and `s1->streams[0]->time_base`; the
/// local `AVFormatContext` has neither, so the caller copies them in (the
/// RTP muxer's `rtp_write_header` would do this).
#[derive(Debug, Clone)]
pub struct RTPMuxContext {
    pub payload_type: i32,
    pub ssrc: u32,
    pub cname: Option<String>,
    pub seq: i32,
    pub seq_high: u16,
    pub timestamp: u32,
    pub base_timestamp: u32,
    pub cur_timestamp: u32,
    pub max_payload_size: i32,
    pub num_frames: i32,
    // rtcp sender statistics
    pub last_rtcp_ntp_time: i64,
    pub first_rtcp_ntp_time: i64,
    pub packet_count: u32,
    pub octet_count: u32,
    pub last_octet_count: u32,
    pub first_packet: i32,
    // buffer for output
    pub buf: Vec<u8>,
    pub buf_ptr: usize,
    pub max_frames_per_packet: i32,
    /// Number of bytes used for H.264 NAL length, if the MP4 syntax is used
    /// (1, 2 or 4).
    pub nal_length_size: i32,
    pub buffered_nals: i32,
    pub flags: i32,
    pub frame_count: u32,
    /// Local: `AVFormatContext.max_delay` (see struct docs).
    pub max_delay: i64,
    /// Local: `AVStream.time_base` of `streams[0]` (see struct docs).
    pub stream_time_base: AVRational,
}

impl Default for RTPMuxContext {
    fn default() -> Self {
        // av_mallocz(sizeof(RTPMuxContext))
        Self {
            payload_type: 0,
            ssrc: 0,
            cname: None,
            seq: 0,
            seq_high: 0,
            timestamp: 0,
            base_timestamp: 0,
            cur_timestamp: 0,
            max_payload_size: 0,
            num_frames: 0,
            last_rtcp_ntp_time: 0,
            first_rtcp_ntp_time: 0,
            packet_count: 0,
            octet_count: 0,
            last_octet_count: 0,
            first_packet: 0,
            buf: Vec::new(),
            buf_ptr: 0,
            max_frames_per_packet: 0,
            nal_length_size: 0,
            buffered_nals: 0,
            flags: 0,
            frame_count: 0,
            max_delay: 0,
            stream_time_base: AVRational::new(0, 1),
        }
    }
}

/// `is_supported()` (rtpenc.c).
#[must_use]
pub fn is_supported(id: i32) -> bool {
    matches!(
        id,
        AV_CODEC_ID_DIRAC
            | AV_CODEC_ID_H261
            | AV_CODEC_ID_H263
            | AV_CODEC_ID_H263P
            | AV_CODEC_ID_H264
            | AV_CODEC_ID_HEVC
            | AV_CODEC_ID_MPEG1VIDEO
            | AV_CODEC_ID_MPEG2VIDEO
            | AV_CODEC_ID_MPEG4
            | AV_CODEC_ID_AAC
            | AV_CODEC_ID_MP2
            | AV_CODEC_ID_MP3
            | AV_CODEC_ID_PCM_ALAW
            | AV_CODEC_ID_PCM_MULAW
            | AV_CODEC_ID_PCM_S8
            | AV_CODEC_ID_PCM_S16BE
            | AV_CODEC_ID_PCM_S16LE
            | AV_CODEC_ID_PCM_S24BE
            | AV_CODEC_ID_PCM_U16BE
            | AV_CODEC_ID_PCM_U16LE
            | AV_CODEC_ID_PCM_U8
            | AV_CODEC_ID_MPEG2TS
            | AV_CODEC_ID_AMR_NB
            | AV_CODEC_ID_AMR_WB
            | AV_CODEC_ID_VORBIS
            | AV_CODEC_ID_THEORA
            | AV_CODEC_ID_VP8
            | AV_CODEC_ID_VP9
            | AV_CODEC_ID_AV1
            | AV_CODEC_ID_ADPCM_G722
            | AV_CODEC_ID_ADPCM_G726
            | AV_CODEC_ID_ADPCM_G726LE
            | AV_CODEC_ID_ILBC
            | AV_CODEC_ID_MJPEG
            | AV_CODEC_ID_SPEEX
            | AV_CODEC_ID_OPUS
            | AV_CODEC_ID_RAWVIDEO
            | AV_CODEC_ID_BITPACKED
            | AV_CODEC_ID_G728
    )
}

/// `ff_rtp_send_data()`: build the 12-byte RTP header and write the payload.
///
/// The C `s1->pb` is the explicit `pb`; `s` is `s1->priv_data`.
pub fn ff_rtp_send_data<O>(s: &mut RTPMuxContext, pb: &mut AVIOContext<O>, buf1: &[u8], len: i32, m: i32) {
    // build the RTP header
    pb.avio_w8(crate::rtp::RTP_VERSION << 6);
    pb.avio_w8((s.payload_type & 0x7f) | ((m & 0x01) << 7));
    pb.avio_wb16(s.seq as u32);
    pb.avio_wb32(s.timestamp);
    pb.avio_wb32(s.ssrc);

    pb.avio_write(&buf1[..len as usize]);
    pb.avio_flush();

    s.seq = (s.seq + 1) & 0xffff;
    if s.seq == 0 {
        s.seq_high += 1;
    }
    s.octet_count += len as u32;
    s.packet_count += 1;
}

impl RTPMuxContext {
    /// Send `self.buf[..len]` (the C `s->buf` pointer). The payload is
    /// copied out first: safe Rust cannot borrow `self.buf` immutably while
    /// `ff_rtp_send_data` mutates `self`.
    fn send_buf<O>(&mut self, pb: &mut AVIOContext<O>, len: i32, m: i32) {
        let data = self.buf[..len as usize].to_vec();
        ff_rtp_send_data(self, pb, &data, len, m);
    }

    /// Send `self.buf[start..start+len]` (the C `s->buf + start` pointer).
    fn send_range<O>(&mut self, pb: &mut AVIOContext<O>, start: usize, len: i32, m: i32) {
        let data = self.buf[start..start + len as usize].to_vec();
        ff_rtp_send_data(self, pb, &data, len, m);
    }
}

/// `ff_rtp_send_aac()` (rtpenc_aac.c): RFC 3640 MPEG4-GENERIC packetization.
pub fn ff_rtp_send_aac<O>(s: &mut RTPMuxContext, pb: &mut AVIOContext<O>, buff: &[u8], size: i32) {
    let max_au_headers_size: i32 = 2 + 2 * s.max_frames_per_packet;
    let mut max_packet_size: i32 = s.max_payload_size - max_au_headers_size;
    let mut size = size;
    let mut buff = buff;

    // test if the packet must be sent
    let len = s.buf_ptr as i32; // s->buf_ptr - s->buf
    if s.num_frames != 0
        && (s.num_frames == s.max_frames_per_packet
            || (len + size) > s.max_payload_size
            || av_compare_ts(
                i64::from(s.cur_timestamp.wrapping_sub(s.timestamp)),
                s.stream_time_base,
                s.max_delay,
                AV_TIME_BASE_Q,
            ) >= 0)
    {
        let au_size = s.num_frames * 2;

        let p = (max_au_headers_size - au_size - 2) as usize;
        if p != 0 {
            // memmove(p + 2, s->buf + 2, au_size)
            let au = s.buf[2..2 + au_size as usize].to_vec();
            s.buf[p + 2..p + 2 + au_size as usize].copy_from_slice(&au);
        }
        // Write the AU header size
        let v = (au_size * 8) as u32;
        s.buf[p] = (v >> 8) as u8;
        s.buf[p + 1] = v as u8;

        let send_len = s.buf_ptr as i32 - p as i32;
        s.send_range(pb, p, send_len, 1);

        s.num_frames = 0;
    }
    if s.num_frames == 0 {
        s.buf_ptr = max_au_headers_size as usize;
        s.timestamp = s.cur_timestamp;
    }

    if size <= max_packet_size {
        let p = s.num_frames * 2 + 2;
        s.num_frames += 1;
        let v = (size * 8) as u32;
        s.buf[p as usize] = (v >> 8) as u8;
        s.buf[p as usize + 1] = v as u8;
        let off = s.buf_ptr;
        s.buf[off..off + size as usize].copy_from_slice(&buff[..size as usize]);
        s.buf_ptr += size as usize;
    } else {
        let au_size = size;

        max_packet_size = s.max_payload_size - 4;
        let p = 0usize;
        s.buf[p] = 0;
        s.buf[p + 1] = 2 * 8;
        while size > 0 {
            let len = size.min(max_packet_size);
            let v = (au_size * 8) as u32;
            s.buf[p + 2] = (v >> 8) as u8;
            s.buf[p + 3] = v as u8;
            s.buf[p + 4..p + 4 + len as usize].copy_from_slice(&buff[..len as usize]);
            s.send_range(pb, p, len + 4, i32::from(len == size));
            size -= len;
            buff = &buff[len as usize..];
        }
    }
}

/// `rtp_send_raw()` (rtpenc.c): send the codec raw data, fragmented to
/// `max_payload_size`.
pub fn rtp_send_raw<O>(s: &mut RTPMuxContext, pb: &mut AVIOContext<O>, buf1: &[u8], size: i32) {
    let max_packet_size = s.max_payload_size;
    let mut size = size;
    let mut off = 0usize;

    while size > 0 {
        let mut len = max_packet_size;
        if len > size {
            len = size;
        }

        s.timestamp = s.cur_timestamp;
        ff_rtp_send_data(s, pb, &buf1[off..off + len as usize], len, i32::from(len == size));

        off += len as usize;
        size -= len;
    }
}

/// `rtp_send_mpegaudio()` (rtpenc.c): MP2/MP3 packetization with the 4-byte
/// `{0,0,count>>8,count}` fragmentation header.
pub fn rtp_send_mpegaudio<O>(s: &mut RTPMuxContext, pb: &mut AVIOContext<O>, buf1: &[u8], size: i32) {
    let max_packet_size = s.max_payload_size;
    let mut size = size;
    let mut off = 0usize;

    // test if we must flush because not enough space
    let len = s.buf_ptr as i32; // s->buf_ptr - s->buf
    if len + size > max_packet_size {
        if len > 4 {
            let send_len = s.buf_ptr as i32;
            s.send_buf(pb, send_len, 0);
            s.buf_ptr = 4;
        }
    }
    if s.buf_ptr == 4 {
        s.timestamp = s.cur_timestamp;
    }

    // add the packet
    if size > max_packet_size - 4 {
        // big packet: fragment
        let mut count = 0i32;
        while size > 0 {
            let mut len = max_packet_size - 4;
            if len > size {
                len = size;
            }
            // build fragmented packet
            s.buf[0] = 0;
            s.buf[1] = 0;
            s.buf[2] = (count >> 8) as u8;
            s.buf[3] = count as u8;
            s.buf[4..4 + len as usize].copy_from_slice(&buf1[off..off + len as usize]);
            s.send_buf(pb, len + 4, 0);
            size -= len;
            off += len as usize;
            count += len;
        }
    } else {
        if s.buf_ptr == 4 {
            // no fragmentation possible
            s.buf[0] = 0;
            s.buf[1] = 0;
            s.buf[2] = 0;
            s.buf[3] = 0;
        }
        let off2 = s.buf_ptr;
        s.buf[off2..off2 + size as usize].copy_from_slice(&buf1[off..off + size as usize]);
        s.buf_ptr += size as usize;
    }
}

/// `rtp_send_samples()` (rtpenc.c): PCM packetization aligned to whole
/// samples. `bits_per_sample` is per channel; the channel count is
/// [`RTPMuxContext::nb_channels`]... modelled by the `nb_channels` argument
/// (the C reads `s1->streams[0]->codecpar->ch_layout.nb_channels`).
pub fn rtp_send_samples<O>(
    s: &mut RTPMuxContext,
    pb: &mut AVIOContext<O>,
    buf1: &[u8],
    size: i32,
    bits_per_sample: i32,
    nb_channels: i32,
) -> i32 {
    let mut size = size;
    let mut off = 0usize;

    if bits_per_sample <= 0 || nb_channels <= 0 || nb_channels > i32::MAX / bits_per_sample {
        return -crate::errno::EINVAL;
    }
    let sample_size_bits = bits_per_sample * nb_channels;
    // Calculate the number of bytes to get samples aligned on a byte border
    let aligned_samples_size = (sample_size_bits as i64 / av_gcd(sample_size_bits as i64, 8)) as i32;

    let max_packet_size = (s.max_payload_size / aligned_samples_size) * aligned_samples_size;
    if max_packet_size == 0 {
        return -crate::errno::EINVAL;
    }
    // Not needed, but who knows. Don't check if samples aren't an even number of bytes.
    if (sample_size_bits % 8) == 0 && ((8 * size) % sample_size_bits) != 0 {
        return -crate::errno::EINVAL;
    }
    let mut n = 0i32;
    while size > 0 {
        s.buf_ptr = 0;
        let len = max_packet_size.min(size);

        // copy data
        s.buf[..len as usize].copy_from_slice(&buf1[off..off + len as usize]);
        s.buf_ptr += len as usize;
        off += len as usize;
        size -= len;
        s.timestamp = s.cur_timestamp.wrapping_add((n * 8 / sample_size_bits) as u32);
        let send_len = s.buf_ptr as i32;
        s.send_buf(pb, send_len, 0);
        n += send_len;
    }
    0
}

/// `rtp_send_mpegts_raw()` (rtpenc.c): MPEG-TS packetization (input size
/// is an integer multiple of `TS_PACKET_SIZE` = 188).
pub fn rtp_send_mpegts_raw<O>(s: &mut RTPMuxContext, pb: &mut AVIOContext<O>, buf1: &[u8], size: i32) {
    const TS_PACKET_SIZE: i32 = 188;
    let mut size = size;
    let mut off = 0usize;

    s.timestamp = s.cur_timestamp;
    while size >= TS_PACKET_SIZE {
        let mut len = s.max_payload_size - s.buf_ptr as i32;
        if len > size {
            len = size;
        }
        s.buf[s.buf_ptr..s.buf_ptr + len as usize].copy_from_slice(&buf1[off..off + len as usize]);
        off += len as usize;
        size -= len;
        s.buf_ptr += len as usize;

        let out_len = s.buf_ptr as i32;
        if out_len >= s.max_payload_size {
            s.send_buf(pb, out_len, 0);
            s.buf_ptr = 0;
        }
    }
}

/// `rtp_send_ilbc()` (rtpenc.c): iLBC packetization. `frame_duration` is
/// `av_get_audio_frame_duration2(st->codecpar, 0)` and `frame_size` is
/// `st->codecpar->block_align` (the C reads both from the stream).
pub fn rtp_send_ilbc<O>(
    s: &mut RTPMuxContext,
    pb: &mut AVIOContext<O>,
    buf: &[u8],
    size: i32,
    frame_duration: i32,
    frame_size: i32,
) -> i32 {
    let mut frames = size / frame_size;
    let mut off = 0usize;

    while frames > 0 {
        if s.num_frames > 0
            && av_compare_ts(
                i64::from(s.cur_timestamp.wrapping_sub(s.timestamp)),
                s.stream_time_base,
                s.max_delay,
                AV_TIME_BASE_Q,
            ) >= 0
        {
            let send_len = s.buf_ptr as i32;
            s.send_buf(pb, send_len, 1);
            s.num_frames = 0;
        }

        if s.num_frames == 0 {
            s.buf_ptr = 0;
            s.timestamp = s.cur_timestamp;
        }
        s.buf[s.buf_ptr..s.buf_ptr + frame_size as usize]
            .copy_from_slice(&buf[off..off + frame_size as usize]);
        frames -= 1;
        s.num_frames += 1;
        s.buf_ptr += frame_size as usize;
        off += frame_size as usize;
        s.cur_timestamp = s.cur_timestamp.wrapping_add(frame_duration as u32);

        if s.num_frames == s.max_frames_per_packet {
            let send_len = s.buf_ptr as i32;
            s.send_buf(pb, send_len, 1);
            s.num_frames = 0;
        }
    }
    0
}
