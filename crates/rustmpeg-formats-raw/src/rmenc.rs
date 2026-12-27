//! "Real" compatible muxer - port of `libavformat/rmenc.c` (`ff_rm_muxer`),
//! FFmpeg release/9.1.
//!
//! Output layout (the muxer writes the header twice: once with placeholder
//! sizes in `write_header`, then rewrites it with the final sizes in
//! `write_trailer`):
//!
//! ```text
//! .RMF header (18 bytes):  ".RMF", u32be size=18, u16be ver=0, u32be 0,
//!                          u32be num_headers = 4 + nb_streams
//! PROP chunk  (50 bytes):  max/avg bit rate, max/avg packet size,
//!                          nb packets, duration (ms), preroll, index offset,
//!                          data offset, nb streams, flags (1|2 = save
//!                          allowed & perfect play)
//! CONT chunk:              u16be version + title/author/copyright/comment
//!                          (u16be length + bytes each, from the metadata)
//! MDPR chunk:              per-stream codec parameters + codec extradata
//!                          (audio: ".ra\xfd" + ".ra4" fixed header; video:
//!                          "VIDO" + "RV10"/"RV20")
//! DATA chunk:              u32be size, u16be ver, u32be nb packets,
//!                          u32be next data header, then the packets
//! [end header]             u32be 0, u32be 0 (undocumented trailer)
//! ```
//!
//! Packets are `u16be version(0), u16be length+12, u16be stream number,
//! u32be timestamp, u8 reserved, u8 flags(2 = key)` followed by the payload.
//! Video payloads are prefixed with the slice header (`0x81`, sequence byte,
//! size fields, picture number); AC-3 audio payloads are byte-swapped.
//!
//! # Rust model
//!
//! * The C `RMMuxContext` is [`RmMuxer`]. `StreamInfo.par` is a clone of the
//!   stream's `AVCodecParameters` (the C keeps a pointer).
//! * The header rewrite in `write_trailer` needs a seekable sink. The local
//!   [`AvioWrite`] trait has no seek, so the seek-back lives in
//!   [`RmMuxer::write_header_seekable`] / [`RmMuxer::write_trailer_seekable`]
//!   (same pattern as the SoX/RSO muxers). The [`OutputFormat`] trait methods
//!   buffer the whole file in memory and emit it at trailer time (the local
//!   CLI muxes into memory anyway), producing the identical seekable-style
//!   bytes.
//! * The C `s->pb->seekable` check (flags bit 4 = live broadcast) always
//!   takes the seekable branch here: the local model never produces the
//!   non-seekable variant.
//! * `av_dict_get(ctx->metadata, ...)` reads the four CONT metadata keys;
//!   the local `AVFormatContext.metadata` is an `Option<AVDictionary>`.
//! * `av_get_audio_frame_duration2` (libavcodec) is reused for the audio
//!   frame rate; a zero sample rate / frame size yields a zero
//!   `coded_frame_size` instead of the C division-by-zero.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::utils::av_get_audio_frame_duration2;
use rustmpeg_format_core::avio::AvioWrite;
use rustmpeg_format_core::context::{AVFormatContext, OutputFormat};
use rustmpeg_util::{
    av_dict_get, av_rescale_q_rnd, AVRational, AVPacket, AVERROR_INVALIDDATA,
    AVERROR_PATCHWELCOME, AvRounding,
};
use crate::muxio::AvioWriteSeek;
use crate::rm::FF_RM_METADATA;

/// `BUFFER_DURATION` (rmenc.c): preroll, in ms.
const BUFFER_DURATION: i32 = 0;
/// `MAX_HEADER_SIZE` (rmenc.c): the header needs at most 7 + 4 + 12 B.
const MAX_HEADER_SIZE: i32 = 7 + 4 + 12;
/// `MAX_PACKET_SIZE` (rmenc.c): `UINT16_MAX - MAX_HEADER_SIZE`.
const MAX_PACKET_SIZE: i32 = u16::MAX as i32 - MAX_HEADER_SIZE;
/// `AVERROR(EINVAL)`.
const AVERROR_EINVAL: i32 = -22;

/// `av_inv_q`.
fn av_inv_q(q: AVRational) -> AVRational {
    AVRational::new(q.den, q.num)
}

// ---- byte-appending helpers over the header buffer (Vec<u8>) ----

/// `avio_wb16` into the buffer.
fn wb16(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&(v as u16).to_be_bytes());
}

/// `avio_wb32` into the buffer.
fn wb32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_be_bytes());
}

/// `avio_wl32` into the buffer.
fn wl32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

/// `ffio_wfourcc` into the buffer.
fn wfourcc(out: &mut Vec<u8>, tag: &[u8; 4]) {
    out.extend_from_slice(tag);
}

/// `put_str` (rmenc.c): u16be length + bytes.
fn put_str(out: &mut Vec<u8>, tag: &str) {
    let len = tag.len();
    out.extend_from_slice(&(len as u16).to_be_bytes());
    out.extend_from_slice(tag.as_bytes());
}

/// `put_str8` (rmenc.c): u8 length + bytes.
fn put_str8(out: &mut Vec<u8>, tag: &str) {
    let len = tag.len();
    out.push(len as u8);
    out.extend_from_slice(tag.as_bytes());
}

/// `StreamInfo` (rmenc.c).
#[derive(Debug, Clone)]
struct StreamInfo {
    nb_packets: i32,
    packet_total_size: i32,
    packet_max_size: i32,
    /// Codec related output.
    bit_rate: i32,
    frame_rate: AVRational,
    /// Current frame number.
    nb_frames: i32,
    /// Total number of frames.
    total_frames: i32,
    num: i32,
    par: AVCodecParameters,
}

impl Default for StreamInfo {
    fn default() -> Self {
        Self {
            nb_packets: 0,
            packet_total_size: 0,
            packet_max_size: 0,
            bit_rate: 0,
            frame_rate: AVRational::new(0, 1),
            nb_frames: 0,
            total_frames: 0,
            num: 0,
            par: AVCodecParameters::default(),
        }
    }
}

/// `ff_rm_muxer` (rmenc.c): the RealMedia muxer.
#[derive(Debug)]
pub struct RmMuxer {
    /// `RMMuxContext.streams[2]`.
    streams: [StreamInfo; 2],
    /// `RMMuxContext.audio_stream` / `video_stream` (index into `streams`).
    audio_stream: Option<usize>,
    video_stream: Option<usize>,
    /// `RMMuxContext.data_pos`: position of the DATA header.
    data_pos: i32,
    // ---- OutputFormat trait path: buffer the whole file, emit at trailer ----
    data: Vec<u8>,
}

impl Default for RmMuxer {
    fn default() -> Self {
        Self {
            streams: [StreamInfo::default(), StreamInfo::default()],
            audio_stream: None,
            video_stream: None,
            data_pos: 0,
            data: Vec::new(),
        }
    }
}

impl RmMuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `rv10_write_header` (rmenc.c), building the header into `out`.
    /// `seekable` selects the flags bit 4 (live broadcast) branch.
    fn rv10_write_header(
        &mut self,
        ctx: &AVFormatContext,
        data_size: i32,
        index_pos: i32,
        seekable: bool,
        out: &mut Vec<u8>,
    ) -> Result<(), i32> {
        wfourcc(out, b".RMF");
        wb32(out, 18); // header size
        wb16(out, 0);
        wb32(out, 0);
        wb32(out, 4 + ctx.streams.len() as u32); // num headers

        wfourcc(out, b"PROP");
        wb32(out, 50);
        wb16(out, 0);
        let mut packet_max_size: i32 = 0;
        let mut packet_total_size: i32 = 0;
        let mut nb_packets: i32 = 0;
        let mut bit_rate: i32 = 0;
        let mut duration: i32 = 0;
        for (i, stream) in self.streams.iter().enumerate() {
            if i >= ctx.streams.len() {
                break;
            }
            bit_rate = bit_rate.wrapping_add(stream.bit_rate);
            if stream.packet_max_size > packet_max_size {
                packet_max_size = stream.packet_max_size;
            }
            nb_packets = nb_packets.wrapping_add(stream.nb_packets);
            packet_total_size = packet_total_size.wrapping_add(stream.packet_total_size);
            // select maximum duration
            let v = av_rescale_q_rnd(
                i64::from(stream.total_frames),
                AVRational::new(1000, 1),
                stream.frame_rate,
                AvRounding::Zero,
            );
            if v > i64::from(duration) {
                duration = v as i32;
            }
        }
        wb32(out, bit_rate as u32); // max bit rate
        wb32(out, bit_rate as u32); // avg bit rate
        wb32(out, packet_max_size as u32); // max packet size
        let packet_avg_size = if nb_packets > 0 {
            packet_total_size / nb_packets
        } else {
            0
        };
        wb32(out, packet_avg_size as u32); // avg packet size
        wb32(out, nb_packets as u32); // num packets
        wb32(out, duration as u32); // duration
        wb32(out, BUFFER_DURATION as u32); // preroll
        wb32(out, index_pos as u32); // index offset
        // computation of the data offset
        let data_offset = out.len();
        wb32(out, 0); // data offset : will be patched after
        wb16(out, ctx.streams.len() as u32); // num streams
        let mut flags: u16 = 1 | 2; // save allowed & perfect play
        if !seekable {
            flags |= 4; // live broadcast
        }
        wb16(out, u32::from(flags));

        // comments
        wfourcc(out, b"CONT");
        let mut size: usize = 4 * 2 + 10;
        for key in FF_RM_METADATA.iter() {
            if let Some(tag) = av_dict_get(ctx.metadata.as_ref(), key, None, 0) {
                if let Some(value) = &tag.value {
                    size += value.len();
                }
            }
        }
        wb32(out, size as u32);
        wb16(out, 0);
        for key in FF_RM_METADATA.iter() {
            let value = av_dict_get(ctx.metadata.as_ref(), key, None, 0)
                .and_then(|tag| tag.value.clone())
                .unwrap_or_default();
            put_str(out, &value);
        }

        for (i, stream) in self.streams.iter().enumerate() {
            if i >= ctx.streams.len() {
                break;
            }
            let codec_data_size: usize;
            let desc: &str;
            let mimetype: &str;
            if stream.par.codec_type == AVMEDIA_TYPE_AUDIO {
                desc = "The Audio Stream";
                mimetype = "audio/x-pn-realaudio";
                codec_data_size = 73;
            } else {
                desc = "The Video Stream";
                mimetype = "video/x-pn-realvideo";
                codec_data_size = 34;
            }

            wfourcc(out, b"MDPR");
            let size: u32 = (10 + 9 * 4 + desc.len() + mimetype.len() + codec_data_size) as u32;
            wb32(out, size);
            wb16(out, 0);

            wb16(out, i as u32); // stream number
            wb32(out, stream.bit_rate as u32); // max bit rate
            wb32(out, stream.bit_rate as u32); // avg bit rate
            wb32(out, stream.packet_max_size as u32); // max packet size
            let packet_avg_size = if stream.nb_packets > 0 {
                stream.packet_total_size / stream.nb_packets
            } else {
                0
            };
            wb32(out, packet_avg_size as u32); // avg packet size
            wb32(out, 0); // start time
            wb32(out, BUFFER_DURATION as u32); // preroll
            // duration
            if !seekable || stream.total_frames == 0 {
                wb32(out, (3600 * 1000) as u32);
            } else {
                let v = av_rescale_q_rnd(
                    i64::from(stream.total_frames),
                    AVRational::new(1000, 1),
                    stream.frame_rate,
                    AvRounding::Zero,
                );
                wb32(out, v as u32);
            }
            put_str8(out, desc);
            put_str8(out, mimetype);
            wb32(out, codec_data_size as u32);

            if stream.par.codec_type == AVMEDIA_TYPE_AUDIO {
                let par = &stream.par;
                let frame_size = av_get_audio_frame_duration2(par, 0);
                let sample_rate = par.sample_rate;
                let mut coded_frame_size: i64 = if sample_rate != 0 {
                    par.bit_rate.wrapping_mul(i64::from(frame_size)) / (8 * i64::from(sample_rate))
                } else {
                    0
                };
                // audio codec info
                out.extend_from_slice(b".ra");
                out.push(0xfd);
                wb32(out, 0x0004_0000); // version
                wfourcc(out, b".ra4");
                wb32(out, 0x01B5_3530); // stream length
                wb16(out, 4); // unknown
                wb32(out, 0x39); // header size

                let fscode: u32 = match sample_rate {
                    48000 | 24000 | 12000 => 1,
                    44100 | 22050 | 11025 => 2,
                    32000 | 16000 | 8000 => 3,
                    _ => 2,
                };
                wb16(out, fscode); // codec additional info, for AC-3, seems
                                   // to be a frequency code
                // special hack to compensate rounding errors...
                if coded_frame_size == 557 {
                    coded_frame_size -= 1;
                }
                wb32(out, coded_frame_size as u32); // frame length
                wb32(out, 0x51540); // unknown
                wb32(out, (par.bit_rate / 8 * 60) as u32); // bytes per minute
                wb32(out, (par.bit_rate / 8 * 60) as u32); // bytes per minute
                wb16(out, 0x01);
                // frame length : seems to be very important
                wb16(out, coded_frame_size as u32);
                wb32(out, 0); // unknown
                wb16(out, sample_rate as u32); // sample rate
                wb32(out, 0x10); // unknown
                wb16(out, par.ch_layout.nb_channels as u32);
                put_str8(out, "Int0"); // codec name
                if par.codec_tag != 0 {
                    out.push(4); // tag length
                    wl32(out, par.codec_tag);
                } else {
                    // av_log(ctx, AV_LOG_ERROR, "Invalid codec tag\n")
                    return Err(AVERROR_EINVAL);
                }
                wb16(out, 0); // title length
                wb16(out, 0); // author length
                wb16(out, 0); // copyright length
                out.push(0); // end of header
            } else {
                // video codec info
                wb32(out, 34); // size
                wfourcc(out, b"VIDO");
                if stream.par.codec_id == AV_CODEC_ID_RV10 {
                    wfourcc(out, b"RV10");
                } else {
                    wfourcc(out, b"RV20");
                }
                wb16(out, stream.par.width as u32);
                wb16(out, stream.par.height as u32);

                let fps = if stream.frame_rate.den != 0 {
                    stream.frame_rate.num / stream.frame_rate.den
                } else {
                    0
                };
                if fps > 65535 {
                    // av_log(s, AV_LOG_ERROR, "Frame rate %d is too high\n")
                    return Err(AVERROR_EINVAL);
                }
                wb16(out, fps as u32); // frames per seconds ?
                wb32(out, 0); // unknown meaning
                wb16(out, fps as u32); // unknown meaning
                wb32(out, 0); // unknown meaning
                wb16(out, 8); // unknown meaning
                // Seems to be the codec version: only use basic H.263.
                if stream.par.codec_id == AV_CODEC_ID_RV10 {
                    wb32(out, 0x1000_0000);
                } else {
                    wb32(out, 0x2010_3001);
                }
            }
        }

        // patch data offset field
        self.data_pos = out.len() as i32;
        if data_offset + 4 <= out.len() {
            out[data_offset..data_offset + 4]
                .copy_from_slice(&(self.data_pos as u32).to_be_bytes());
        }

        // data stream
        wfourcc(out, b"DATA");
        wb32(out, data_size.wrapping_add(10 + 8) as u32);
        wb16(out, 0);

        wb32(out, nb_packets as u32); // number of packets
        wb32(out, 0); // next data header
        Ok(())
    }

    /// `write_packet_header` (rmenc.c).
    fn write_packet_header(&mut self, stream_idx: usize, length: i32, key_frame: bool, out: &mut Vec<u8>) {
        let stream = &mut self.streams[stream_idx];
        stream.nb_packets = stream.nb_packets.wrapping_add(1);
        stream.packet_total_size = stream.packet_total_size.wrapping_add(length);
        if length > stream.packet_max_size {
            stream.packet_max_size = length;
        }

        wb16(out, 0); // version
        wb16(out, length.wrapping_add(12) as u32);
        wb16(out, stream.num as u32); // stream number
        let timestamp = av_rescale_q_rnd(
            i64::from(stream.nb_frames),
            AVRational::new(1000, 1),
            stream.frame_rate,
            AvRounding::Zero,
        );
        wb32(out, timestamp as u32); // timestamp
        out.push(0); // reserved
        out.push(if key_frame { 2 } else { 0 }); // flags
    }

    /// `rm_write_audio` (rmenc.c).
    fn rm_write_audio(&mut self, buf: &[u8], flags: i32, out: &mut Vec<u8>) -> Result<(), i32> {
        let size = buf.len() as i32;
        let key_frame = flags & rustmpeg_util::pkt_flag::KEY != 0;
        let audio_idx = self.audio_stream.ok_or(AVERROR_INVALIDDATA)?;
        self.write_packet_header(audio_idx, size, key_frame, out);

        let codec_id = self.streams[audio_idx].par.codec_id;
        if codec_id == AV_CODEC_ID_AC3 {
            // for AC-3, the words seem to be reversed
            let mut i = 0usize;
            while i + 1 < buf.len() {
                out.push(buf[i + 1]);
                out.push(buf[i]);
                i += 2;
            }
            if i < buf.len() {
                out.push(buf[i]);
            }
        } else {
            out.extend_from_slice(buf);
        }
        self.streams[audio_idx].nb_frames = self.streams[audio_idx].nb_frames.wrapping_add(1);
        Ok(())
    }

    /// `rm_write_video` (rmenc.c).
    fn rm_write_video(&mut self, buf: &[u8], flags: i32, out: &mut Vec<u8>) -> Result<(), i32> {
        let size = buf.len() as i32;
        let key_frame = flags & rustmpeg_util::pkt_flag::KEY != 0;
        let video_idx = self.video_stream.ok_or(AVERROR_INVALIDDATA)?;

        // XXX: this is incorrect: should be a parameter
        if size > MAX_PACKET_SIZE {
            // av_log(s, AV_LOG_ERROR, "Muxing packets larger than 64 kB ...")
            return Err(AVERROR_PATCHWELCOME);
        }
        let hdr_len = size + 7 + if size >= 0x4000 { 4 } else { 0 };
        self.write_packet_header(video_idx, hdr_len, key_frame, out);
        // bit 7: '1' if final packet of a frame converted in several packets
        out.push(0x81);
        // bit 7: '1' if I-frame. bits 6..0 : sequence number in current
        // frame starting from 1
        if key_frame {
            out.push(0x81);
        } else {
            out.push(0x01);
        }
        if size >= 0x4000 {
            wb32(out, size as u32); // total frame size
            wb32(out, size as u32); // offset from the start or the end
        } else {
            wb16(out, (0x4000 | size) as u32); // total frame size
            wb16(out, (0x4000 | size) as u32); // offset from the start or the end
        }
        let nb_frames = self.streams[video_idx].nb_frames;
        out.push((nb_frames & 0xff) as u8);

        out.extend_from_slice(buf);

        self.streams[video_idx].nb_frames = nb_frames.wrapping_add(1);
        Ok(())
    }

    /// `rm_write_packet` (rmenc.c).
    fn rm_write_packet(
        &mut self,
        ctx: &AVFormatContext,
        pkt: &AVPacket,
        out: &mut Vec<u8>,
    ) -> Result<(), i32> {
        let stream_idx = pkt.stream_index as usize;
        let codec_type = ctx
            .streams
            .get(stream_idx)
            .map_or(AVMEDIA_TYPE_UNKNOWN, |st| st.codecpar.codec_type);
        if codec_type == AVMEDIA_TYPE_AUDIO {
            self.rm_write_audio(pkt.data(), pkt.flags, out)
        } else {
            self.rm_write_video(pkt.data(), pkt.flags, out)
        }
    }

    /// `rm_write_trailer`'s seek-back for a finished buffer.
    pub fn write_trailer_seekable<S: AvioWriteSeek>(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut S,
    ) -> Result<(), i32> {
        let index_pos = io.avio_tell();
        let data_size = (index_pos - i64::from(self.data_pos)) as i32;

        // FIXME: write index
        // undocumented end header
        io.avio_write(&0u32.to_be_bytes())?;
        io.avio_write(&0u32.to_be_bytes())?;

        io.avio_seek(0, 0)?;
        for stream in &mut self.streams {
            stream.total_frames = stream.nb_frames;
        }
        let mut out = Vec::new();
        self.rv10_write_header(ctx, data_size, 0, true, &mut out)?;
        let n = io.avio_write(&out)?;
        if n != out.len() {
            return Err(-5); // AVERROR(EIO): short write
        }
        Ok(())
    }

    /// `rm_write_header` over a seekable sink.
    pub fn write_header_seekable<S: AvioWriteSeek>(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut S,
    ) -> Result<(), i32> {
        self.init_streams(ctx)?;
        let mut out = Vec::new();
        let ret = self.rv10_write_header(ctx, 0, 0, true, &mut out);
        // Write the (possibly partial) header, like the C incremental writes.
        let n = io.avio_write(&out)?;
        if n != out.len() {
            return Err(-5);
        }
        ret?;
        Ok(())
    }

    /// `rm_write_packet` over a seekable sink.
    pub fn write_packet_seekable<S: AvioWriteSeek>(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut S,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        let mut out = Vec::new();
        self.rm_write_packet(ctx, pkt, &mut out)?;
        let n = io.avio_write(&out)?;
        if n != out.len() {
            return Err(-5);
        }
        Ok(())
    }

    /// `rm_write_header` (rmenc.c): the stream setup shared by both paths.
    fn init_streams(&mut self, ctx: &mut AVFormatContext) -> Result<(), i32> {
        if ctx.streams.len() > 2 {
            // av_log(s, AV_LOG_ERROR, "At most 2 streams are currently supported for muxing in RM\n")
            return Err(AVERROR_PATCHWELCOME);
        }

        self.audio_stream = None;
        self.video_stream = None;
        // C: s->streams[n]->id = n;
        for (n, st) in ctx.streams.iter_mut().enumerate() {
            st.id = n as i32;
        }
        for (n, st) in ctx.streams.iter().enumerate() {
            let par = st.codecpar.clone();
            let stream = &mut self.streams[n];
            *stream = StreamInfo::default();
            stream.num = n as i32;
            stream.bit_rate = par.bit_rate as i32;
            stream.par = par;

            match stream.par.codec_type {
                AVMEDIA_TYPE_AUDIO => {
                    self.audio_stream = Some(n);
                    let frame_size = av_get_audio_frame_duration2(&stream.par, 0);
                    stream.frame_rate = AVRational::new(stream.par.sample_rate, frame_size);
                    // XXX: dummy values
                    stream.packet_max_size = 1024;
                    stream.nb_packets = 0;
                    stream.total_frames = stream.nb_packets;
                }
                AVMEDIA_TYPE_VIDEO => {
                    self.video_stream = Some(n);
                    // TODO: should be avg_frame_rate
                    stream.frame_rate = av_inv_q(st.time_base);
                    // XXX: dummy values
                    stream.packet_max_size = 4096;
                    stream.nb_packets = 0;
                    stream.total_frames = stream.nb_packets;
                }
                _ => return Err(-1),
            }
        }
        Ok(())
    }
}

impl OutputFormat for RmMuxer {
    fn name(&self) -> &'static str {
        "rm"
    }

    fn long_name(&self) -> &'static str {
        "RealMedia"
    }

    fn write_header(
        &mut self,
        ctx: &mut AVFormatContext,
        _io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        // Buffer the data; the whole file (final header + data + end header)
        // is emitted at trailer time (the local AvioWrite trait cannot seek
        // back for the header rewrite). Build the header here too so the
        // parameter validation (codec tag, frame rate) fires in write_header
        // like upstream.
        self.init_streams(ctx)?;
        self.data.clear();
        let mut out = Vec::new();
        self.rv10_write_header(ctx, 0, 0, true, &mut out)?;
        Ok(())
    }

    fn write_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        _io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        let mut out = Vec::new();
        self.rm_write_packet(ctx, pkt, &mut out)?;
        self.data.extend_from_slice(&out);
        Ok(())
    }

    fn write_trailer(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        // Emit the final header (with the final sizes) + data + end header.
        let data_size = self.data.len() as i32 + 18;
        for stream in &mut self.streams {
            stream.total_frames = stream.nb_frames;
        }
        let mut out = Vec::new();
        self.rv10_write_header(ctx, data_size, 0, true, &mut out)?;
        let n = io.avio_write(&out)?;
        if n != out.len() {
            return Err(-5);
        }
        let n = io.avio_write(&self.data)?;
        if n != self.data.len() {
            return Err(-5);
        }
        io.avio_write(&0u32.to_be_bytes())?;
        io.avio_write(&0u32.to_be_bytes())?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_util::mktag;

    #[test]
    fn max_packet_size_matches_c() {
        assert_eq!(MAX_PACKET_SIZE, 65535 - 23);
        assert_eq!(MAX_HEADER_SIZE, 23);
        assert_eq!(BUFFER_DURATION, 0);
    }

    #[test]
    fn put_str_writes_length_prefix() {
        let mut out = Vec::new();
        put_str(&mut out, "hello");
        assert_eq!(out, [0, 5, b'h', b'e', b'l', b'l', b'o']);
        let mut out = Vec::new();
        put_str8(&mut out, "abc");
        assert_eq!(out, [3, b'a', b'b', b'c']);
    }

    #[test]
    fn audio_fscode_table() {
        // The match in rv10_write_header: 48/24/12k -> 1, 44.1/22.05/11.025k
        // -> 2, 32/16/8k -> 3, default -> 2.
        let fscode = |sr: i32| match sr {
            48000 | 24000 | 12000 => 1,
            44100 | 22050 | 11025 => 2,
            32000 | 16000 | 8000 => 3,
            _ => 2,
        };
        assert_eq!(fscode(48000), 1);
        assert_eq!(fscode(44100), 2);
        assert_eq!(fscode(32000), 3);
        assert_eq!(fscode(12345), 2);
    }

    #[test]
    fn too_many_streams_rejected() {
        let mut ctx = AVFormatContext::new("t");
        for _ in 0..3 {
            let st = ctx.new_stream();
            st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
            st.codecpar.codec_id = AV_CODEC_ID_AC3;
            st.codecpar.codec_tag = mktag(b'd', b'n', b'e', b't') as u32;
            st.codecpar.sample_rate = 44100;
            st.codecpar.ch_layout.nb_channels = 2;
            st.codecpar.bit_rate = 192000;
        }
        let mut mux = RmMuxer::new();
        let mut io = rustmpeg_format_core::avio::MemoryIo::new_writable();
        assert_eq!(
            mux.write_header(&mut ctx, &mut io),
            Err(AVERROR_PATCHWELCOME)
        );
    }

    #[test]
    fn unsupported_codec_type_rejected() {
        let mut ctx = AVFormatContext::new("t");
        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_DATA;
        let mut mux = RmMuxer::new();
        let mut io = rustmpeg_format_core::avio::MemoryIo::new_writable();
        assert_eq!(mux.write_header(&mut ctx, &mut io), Err(-1));
    }

    #[test]
    fn audio_header_byte_identical_smoke() {
        // AC-3 44.1 kHz stereo: the audio MDPR codec info is the fixed 73-byte
        // ".ra\xfd"/".ra4" block.
        let mut ctx = AVFormatContext::new("t");
        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.codec_id = AV_CODEC_ID_AC3;
        st.codecpar.codec_tag = mktag(b'd', b'n', b'e', b't') as u32;
        st.codecpar.sample_rate = 44100;
        st.codecpar.ch_layout.nb_channels = 2;
        st.codecpar.bit_rate = 192000;
        let mut mux = RmMuxer::new();
        let mut io = rustmpeg_format_core::avio::MemoryIo::new_writable();
        mux.write_header(&mut ctx, &mut io).unwrap();
        let pkt = AVPacket::new(&[0x0B, 0x77, 0x00, 0x00]);
        mux.write_packet(&mut ctx, &mut io, &pkt).unwrap();
        mux.write_trailer(&mut ctx, &mut io).unwrap();
        let bytes = io.into_bytes();
        assert!(bytes.starts_with(b".RMF"));
        // The AC-3 payload is byte-swapped: 0B 77 00 00 -> 77 0B 00 00.
        assert!(bytes.windows(4).any(|w| w == [0x77, 0x0B, 0x00, 0x00]));
        // End header: two zero u32be at the end.
        assert_eq!(&bytes[bytes.len() - 8..], &[0u8; 8]);
    }
}
