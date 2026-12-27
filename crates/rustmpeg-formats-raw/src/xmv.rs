//! Microsoft XMV demuxer - port of `libavformat/xmv.c` (`ff_xmv_demuxer`,
//! `FFmpeg` release/9.1).
//!
//! XMV is the Xbox Media Video container used by the original Xbox console.
//! It multiplexes a single WMV2 video stream with up to 65534 audio tracks
//! (typically PCM or ADPCM IMA Xbox). There is no XMV muxer in `FFmpeg` 9.1,
//! so fixtures are crafted from the header logic and checked against
//! ffprobe 9.1.
//!
//! # File layout (all integers little-endian)
//!
//! ```text
//! header (36 + 12 * audio_track_count bytes):
//!   u32 next_packet_size          (ignored by read_header)
//!   u32 this_packet_size          (offset of the end of the first packet)
//!   u32 max_packet_size           (ignored)
//!   "xobX"                        (probe magic at offset 12)
//!   u32 file_version              (probe accepts 1..=4; read_header warns
//!                                  unless it is 2 or 4)
//!   u32 video_width
//!   u32 video_height
//!   u32 video_duration            (milliseconds; stream duration)
//!   u16 audio_track_count
//!   u16 padding
//!   [audio track descriptor] * audio_track_count:
//!       u16 compression           (WAV codec tag)
//!       u16 channels
//!       u32 sample_rate
//!       u16 bits_per_sample
//!       u16 flags                 (5.1 ADPCM flags 1|2|4 are unsupported)
//!
//! packet (chained through the leading u32):
//!   u32 next_packet_size          (size of the next packet, 0 = EOF)
//!   u32 video_header              (bits 0..22 video data size,
//!                                  bits 23..30 frame count, bit 31 extradata)
//!   u32 padding                   (the video header is read as 8 bytes)
//!   [u32 audio data size] * audio_track_count
//!   [4-byte XMV extradata]        (only when bit 31 is set)
//!   video frames: u32 frame_header + frame_size bytes
//!   audio data
//! ```
//!
//! The video data size *field* is 4 bytes larger than the actual video data
//! per audio track (`video.data_size -= audio_track_count * 4`), an upstream
//! quirk documented in xmv.c. The packet size is therefore
//! `12 + 4 * audio_track_count + actual_video_bytes + sum(audio_sizes)`.
//!
//! Each video frame header packs `(frame_size - 4) / 4` in bits 0..16 and a
//! millisecond timestamp in bits 17..31. The frame payload is stored
//! little-endian and byte-swapped in 4-byte groups on the way out (XMV's WMV2
//! bitstream is little-endian, unlike normal WMV2). Video PTS values
//! accumulate the frame timestamps across packets; `dts` is `AV_NOPTS_VALUE`
//! and `duration` is 0. A frame is a keyframe when the first byte of the
//! *swapped* payload has bit 0x80 clear.
//!
//! Audio packets are `av_get_packet` reads of `frame_size` bytes (the last
//! frame of a packet takes the remainder), where
//! `frame_size = data_size / frame_count` rounded down to `block_align`
//! (`36 * channels`). Audio PTS/DTS/duration are left to `demux.c`.
//!
//! # Streams
//!
//! Streams are created lazily from the first packet (`AVFMTCTX_NOHEADER`):
//!
//! * video: `AV_CODEC_ID_WMV2`, codec tag `MKBETAG('W','M','V','2')`
//!   (0x574D5632, note the byte order), width/height from the header,
//!   time base 1/1000, duration `video_duration`.
//! * audio: codec from `ff_wav_codec_get_id(compression, bits_per_sample)`,
//!   codec tag `compression`, channels/sample_rate/bits_per_coded_sample/
//!   bit_rate/block_align from the descriptor, time base 1/sample_rate,
//!   duration `video_duration`. Only `nb_channels` is set on the channel
//!   layout (mask stays 0).
//!
//! # Extradata
//!
//! When the video header's bit 31 is set, the first 4 video bytes are an XMV
//! extradata word that is rewritten into the standard WMV2 extradata layout
//! (bits 15..10 = mspel/loop/abt/j_type/top_left/per_mb_rl, bits 9..7 =
//! slice count) and stored big-endian on the video codecpar.
//!
//! # Documented limits
//!
//! * `s->ctx_flags |= AVFMTCTX_NOHEADER` has no local analogue (the context
//!   has no `ctx_flags` field); streams are still created lazily, which is
//!   the observable behavior.
//! * `avpriv_request_sample` / `av_log` diagnostics (uncommon version,
//!   unsupported 5.1 ADPCM, invalid audio parameters) are not modelled.
//! * `xmv_read_close` (freeing the audio array) is the Rust `Vec` drop.
//! * The 5.1 ADPCM interleaving TODO from upstream is not implemented
//!   (upstream does not implement it either).

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::ChannelLayout;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, AVStream, InputFormat};
use rustmpeg_util::{
    AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational, AV_NOPTS_VALUE, av_reduce,
    pkt_flag,
};

use crate::pcm::av_get_packet;

/// `XMV_MIN_HEADER_SIZE` (xmv.c).
const XMV_MIN_HEADER_SIZE: usize = 36;

/// `XMV_AUDIO_ADPCM51_FRONTLEFTRIGHT`.
const XMV_AUDIO_ADPCM51_FRONTLEFTRIGHT: u16 = 1;
/// `XMV_AUDIO_ADPCM51_FRONTCENTERLOW`.
const XMV_AUDIO_ADPCM51_FRONTCENTERLOW: u16 = 2;
/// `XMV_AUDIO_ADPCM51_REARLEFTRIGHT`.
const XMV_AUDIO_ADPCM51_REARLEFTRIGHT: u16 = 4;
/// `XMV_AUDIO_ADPCM51`.
const XMV_AUDIO_ADPCM51: u16 = XMV_AUDIO_ADPCM51_FRONTLEFTRIGHT
    | XMV_AUDIO_ADPCM51_FRONTCENTERLOW
    | XMV_AUDIO_ADPCM51_REARLEFTRIGHT;

/// `XMV_BLOCK_ALIGN_SIZE` (xmv.c).
const XMV_BLOCK_ALIGN_SIZE: u32 = 36;

/// `AVPROBE_SCORE_MAX`.
const AVPROBE_SCORE_MAX: i32 = 100;

/// `MKBETAG('W', 'M', 'V', '2')` = 0x574D5632 (big-endian tag, unlike
/// `mktag`'s little-endian packing).
const WMV2_TAG: u32 = (b'W' as u32) << 24 | (b'M' as u32) << 16 | (b'V' as u32) << 8
    | (b'2' as u32);

/// `avio_r8`: returns 0 at EOF/error.
fn avio_r8(io: &mut dyn AvioRead) -> u32 {
    let mut b = [0u8; 1];
    match io.avio_read(&mut b) {
        Ok(1) => u32::from(b[0]),
        _ => 0,
    }
}

/// `avio_rl16`.
fn avio_rl16(io: &mut dyn AvioRead) -> u32 {
    let lo = avio_r8(io);
    let hi = avio_r8(io);
    lo | (hi << 8)
}

/// `avio_rl32`.
fn avio_rl32(io: &mut dyn AvioRead) -> u32 {
    let lo = avio_rl16(io);
    let hi = avio_rl16(io);
    lo | (hi << 16)
}

/// `avio_skip`: seek when possible, otherwise read and discard.
fn avio_skip(io: &mut dyn AvioRead, offset: i64) {
    if io.avio_seek(offset, 1).is_ok() {
        return;
    }
    let mut left = offset;
    let mut buf = [0u8; 64];
    while left > 0 {
        let n = buf.len().min(left as usize);
        match io.avio_read(&mut buf[..n]) {
            Ok(0) | Err(_) => break,
            Ok(read) => left -= read as i64,
        }
    }
}

/// `ffio_read_size` (aviobuf.c): fill the buffer or fail with
/// `AVERROR_INVALIDDATA`.
fn ffio_read_size(io: &mut dyn AvioRead, buf: &mut [u8]) -> Result<(), i32> {
    let mut filled = 0usize;
    while filled < buf.len() {
        match io.avio_read(&mut buf[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(e) if e != AVERROR_EOF => return Err(e),
            Err(_) => break,
        }
    }
    if filled == buf.len() {
        Ok(())
    } else {
        Err(AVERROR_INVALIDDATA)
    }
}

/// `avpriv_set_pts_info(st, wrap, num, den)`: reduced time base, kept at the
/// stream default when the reduction is not a valid rational.
fn set_pts_info(st: &mut AVStream, num: u32, den: u32) {
    let (n, d, _exact) = av_reduce(i64::from(num), i64::from(den), i64::from(i32::MAX));
    if n > 0 && d > 0 {
        st.time_base = AVRational::new(n, d);
    }
}

/// `ff_get_pcm_codec_id` (libavformat/utils.c) — the PCM subset used by
/// `ff_wav_codec_get_id`. The `sflags` bit selects the signed variant; the
/// clear branch returns the unsigned PCM codecs (this is what makes WAV tag
/// 0x0001 with 8 bits map to `PCM_U8`).
fn get_pcm_codec_id(bps_in: i32, flt: bool, be: bool, sflags: i32) -> i32 {
    if bps_in <= 0 || bps_in > 64 {
        return AV_CODEC_ID_NONE;
    }
    if flt {
        return match bps_in {
            32 if be => AV_CODEC_ID_PCM_F32BE,
            32 => AV_CODEC_ID_PCM_F32LE,
            64 if be => AV_CODEC_ID_PCM_F64BE,
            64 => AV_CODEC_ID_PCM_F64LE,
            _ => AV_CODEC_ID_NONE,
        };
    }
    let bps = (bps_in + 7) >> 3;
    if sflags & (1 << (bps - 1)) != 0 {
        match bps {
            1 => AV_CODEC_ID_PCM_S8,
            2 if be => AV_CODEC_ID_PCM_S16BE,
            2 => AV_CODEC_ID_PCM_S16LE,
            3 if be => AV_CODEC_ID_PCM_S24BE,
            3 => AV_CODEC_ID_PCM_S24LE,
            4 if be => AV_CODEC_ID_PCM_S32BE,
            4 => AV_CODEC_ID_PCM_S32LE,
            8 if be => AV_CODEC_ID_PCM_S64BE,
            8 => AV_CODEC_ID_PCM_S64LE,
            _ => AV_CODEC_ID_NONE,
        }
    } else {
        match bps {
            1 => AV_CODEC_ID_PCM_U8,
            2 if be => AV_CODEC_ID_PCM_U16BE,
            2 => AV_CODEC_ID_PCM_U16LE,
            3 if be => AV_CODEC_ID_PCM_U24BE,
            3 => AV_CODEC_ID_PCM_U24LE,
            4 if be => AV_CODEC_ID_PCM_U32BE,
            4 => AV_CODEC_ID_PCM_U32LE,
            _ => AV_CODEC_ID_NONE,
        }
    }
}

/// `ff_codec_wav_tags` (libavformat/riff.c): tag -> codec, first match wins.
const WAV_TAGS: &[(i32, u32)] = &[
    (AV_CODEC_ID_PCM_S16LE, 0x0001),
    (AV_CODEC_ID_PCM_U8, 0x0001),
    (AV_CODEC_ID_PCM_S24LE, 0x0001),
    (AV_CODEC_ID_PCM_S32LE, 0x0001),
    (AV_CODEC_ID_PCM_S64LE, 0x0001),
    (AV_CODEC_ID_ADPCM_MS, 0x0002),
    (AV_CODEC_ID_PCM_F32LE, 0x0003),
    (AV_CODEC_ID_PCM_F64LE, 0x0003),
    (AV_CODEC_ID_PCM_ALAW, 0x0006),
    (AV_CODEC_ID_PCM_MULAW, 0x0007),
    (AV_CODEC_ID_WMAVOICE, 0x000A),
    (AV_CODEC_ID_ADPCM_IMA_OKI, 0x0010),
    (AV_CODEC_ID_ADPCM_IMA_WAV, 0x0011),
    (AV_CODEC_ID_ADPCM_ZORK, 0x0011),
    (AV_CODEC_ID_ADPCM_IMA_OKI, 0x0017),
    (AV_CODEC_ID_ADPCM_YAMAHA, 0x0020),
    (AV_CODEC_ID_TRUESPEECH, 0x0022),
    (AV_CODEC_ID_GSM_MS, 0x0031),
    (AV_CODEC_ID_GSM_MS, 0x0032),
    (AV_CODEC_ID_AMR_NB, 0x0038),
    (AV_CODEC_ID_G723_1, 0x0042),
    (AV_CODEC_ID_ADPCM_G726, 0x0045),
    (AV_CODEC_ID_ADPCM_G726, 0x0014),
    (AV_CODEC_ID_ADPCM_G726, 0x0040),
    (AV_CODEC_ID_G728, 0x0041),
    (AV_CODEC_ID_MP2, 0x0050),
    (AV_CODEC_ID_MP3, 0x0055),
    (AV_CODEC_ID_AMR_NB, 0x0057),
    (AV_CODEC_ID_AMR_WB, 0x0058),
    (AV_CODEC_ID_ADPCM_IMA_DK4, 0x0061),
    (AV_CODEC_ID_ADPCM_IMA_DK3, 0x0062),
    (AV_CODEC_ID_ADPCM_G726, 0x0064),
    (AV_CODEC_ID_ADPCM_IMA_XBOX, 0x0069),
    (AV_CODEC_ID_METASOUND, 0x0075),
    (AV_CODEC_ID_G729, 0x0083),
    (AV_CODEC_ID_AAC, 0x00ff),
    (AV_CODEC_ID_ADPCM_RHETOREX, 0x0100),
    (AV_CODEC_ID_G723_1, 0x0111),
    (AV_CODEC_ID_ADPCM_SANYO, 0x0125),
    (AV_CODEC_ID_SIPR, 0x0130),
    (AV_CODEC_ID_ACELP_KELVIN, 0x0135),
    (AV_CODEC_ID_WMAV1, 0x0160),
    (AV_CODEC_ID_WMAV2, 0x0161),
    (AV_CODEC_ID_WMAPRO, 0x0162),
    (AV_CODEC_ID_WMALOSSLESS, 0x0163),
    (AV_CODEC_ID_XMA1, 0x0165),
    (AV_CODEC_ID_XMA2, 0x0166),
    (AV_CODEC_ID_FTR, 0x0180),
    (AV_CODEC_ID_ADPCM_CT, 0x0200),
    (AV_CODEC_ID_DVAUDIO, 0x0215),
    (AV_CODEC_ID_DVAUDIO, 0x0216),
    (AV_CODEC_ID_ATRAC3, 0x0270),
    (AV_CODEC_ID_MSNSIREN, 0x028E),
    (AV_CODEC_ID_ADPCM_G722, 0x028F),
    (AV_CODEC_ID_MISC4, 0x0350),
    (AV_CODEC_ID_ADPCM_IMA_CITRIX, 0x0400),
    (AV_CODEC_ID_IMC, 0x0401),
    (AV_CODEC_ID_IAC, 0x0402),
    (AV_CODEC_ID_ON2AVC, 0x0500),
    (AV_CODEC_ID_ON2AVC, 0x0501),
    (AV_CODEC_ID_GSM_MS, 0x1500),
    (AV_CODEC_ID_TRUESPEECH, 0x1501),
    (AV_CODEC_ID_AAC, 0x1600),
    (AV_CODEC_ID_AAC_LATM, 0x1602),
    (AV_CODEC_ID_AAC, 0x1610),
    (AV_CODEC_ID_AC3, 0x2000),
    (AV_CODEC_ID_EAC3, 0x2000),
    (AV_CODEC_ID_DTS, 0x2001),
    (AV_CODEC_ID_SONIC, 0x2048),
    (AV_CODEC_ID_SONIC_LS, 0x2048),
    (AV_CODEC_ID_G729, 0x2222),
    (AV_CODEC_ID_PCM_MULAW, 0x6c75),
    (AV_CODEC_ID_AAC, 0x706d),
    (AV_CODEC_ID_AAC, 0x4143),
    (AV_CODEC_ID_FTR, 0x4180),
    (AV_CODEC_ID_XAN_DPCM, 0x594a),
    (AV_CODEC_ID_G729, 0x729A),
    (AV_CODEC_ID_FTR, 0x8180),
    (AV_CODEC_ID_G723_1, 0xA100),
    (AV_CODEC_ID_AAC, 0xA106),
    (AV_CODEC_ID_SPEEX, 0xA109),
    (AV_CODEC_ID_G728, 0xCD02),
    (AV_CODEC_ID_FLAC, 0xF1AC),
    (AV_CODEC_ID_OPUS, 0x704F),
    (AV_CODEC_ID_DFPWM, 0xFFFE),
];

/// `ff_codec_get_id(tags, tag)`.
fn codec_get_id(tags: &[(i32, u32)], tag: u32) -> i32 {
    tags.iter()
        .find(|(_, t)| *t == tag)
        .map_or(AV_CODEC_ID_NONE, |(id, _)| *id)
}

/// `ff_wav_codec_get_id` (libavformat/riffdec.c).
fn wav_codec_get_id(tag: u32, bps: i32) -> i32 {
    let id = codec_get_id(WAV_TAGS, tag);
    if id <= 0 {
        return id;
    }
    if id == AV_CODEC_ID_PCM_S16LE {
        get_pcm_codec_id(bps, false, false, !1)
    } else if id == AV_CODEC_ID_PCM_F32LE {
        get_pcm_codec_id(bps, true, false, 0)
    } else if id == AV_CODEC_ID_ADPCM_IMA_WAV && bps == 8 {
        AV_CODEC_ID_ADPCM_ZORK
    } else {
        id
    }
}

/// `xmv_probe`: "xobX" magic at offset 12 and a file version in 1..=4.
///
/// The C probe buffer is zero-padded, so reads past `data` see 0.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let b = |i: usize| data.get(i).copied().unwrap_or(0);
    if data.len() < XMV_MIN_HEADER_SIZE {
        return 0;
    }
    let file_version = u32::from(b(16)) | (u32::from(b(17)) << 8)
        | (u32::from(b(18)) << 16)
        | (u32::from(b(19)) << 24);
    if file_version == 0 || file_version > 4 {
        return 0;
    }
    if b(12) == b'x' && b(13) == b'o' && b(14) == b'b' && b(15) == b'X' {
        AVPROBE_SCORE_MAX
    } else {
        0
    }
}

/// `xmv_read_extradata`: read the 4-byte XMV extradata word and rewrite it
/// as standard WMV2 extradata (big-endian).
fn xmv_read_extradata(io: &mut dyn AvioRead, extradata: &mut [u8; 4]) {
    let data = avio_rl32(io);

    let mspel_bit = data & 0x01 != 0;
    let loop_filter = data & 0x02 != 0;
    let abt_flag = data & 0x04 != 0;
    let j_type_bit = data & 0x08 != 0;
    let top_left_mv_flag = data & 0x10 != 0;
    let per_mb_rl_bit = data & 0x20 != 0;
    let slice_count = (data >> 6) & 7;

    let mut out = 0u32;
    if mspel_bit {
        out |= 1 << 15;
    }
    if loop_filter {
        out |= 1 << 14;
    }
    if abt_flag {
        out |= 1 << 13;
    }
    if j_type_bit {
        out |= 1 << 12;
    }
    if top_left_mv_flag {
        out |= 1 << 11;
    }
    if per_mb_rl_bit {
        out |= 1 << 10;
    }
    out |= slice_count << 7;

    extradata.copy_from_slice(&out.to_be_bytes());
}

/// A video packet with an XMV file (`XMVVideoPacket`).
#[derive(Debug, Default, Clone, Copy)]
struct XMVVideoPacket {
    created: bool,
    /// The decoder stream index for this video packet.
    stream_index: i32,
    /// The size of the remaining video data.
    data_size: u32,
    /// The offset of the video data within the file.
    data_offset: u64,
    /// The current frame within this video packet.
    current_frame: u32,
    /// The amount of frames within this video packet.
    frame_count: u32,
    /// Does the video packet contain extra data?
    has_extradata: bool,
    /// The extra data.
    extradata: [u8; 4],
    /// PTS of the last video frame.
    last_pts: i64,
    /// PTS of the most current video frame.
    pts: i64,
}

/// An audio packet with an XMV file (`XMVAudioPacket`).
#[derive(Debug, Default, Clone, Copy)]
struct XMVAudioPacket {
    created: bool,
    /// The decoder stream index for this audio packet.
    stream_index: i32,
    /// The type of compression.
    compression: u16,
    /// Number of channels.
    channels: u16,
    /// Sampling rate.
    sample_rate: i32,
    /// Bits per compressed sample.
    bits_per_sample: u16,
    /// Bits of compressed data per second.
    bit_rate: u64,
    /// Flags.
    flags: u16,
    /// Bytes per compressed block.
    block_align: u32,
    /// The codec ID of the compression scheme.
    codec_id: i32,
    /// The size of the remaining audio data.
    data_size: u32,
    /// The offset of the audio data within the file.
    data_offset: u64,
    /// Number of bytes to put into an audio frame.
    frame_size: u32,
}

/// Result of a fetch: `Packet` is a normal success, `Short` is the C
/// positive-return path of `xmv_fetch_video_packet` (a short `av_get_packet`
/// read). Upstream delivers the short packet as-is and `xmv_read_packet`
/// resets the stream state instead of advancing the counters.
enum Fetched {
    Packet(AVPacket),
    Short(AVPacket),
}

/// Microsoft XMV demuxer (`ff_xmv_demuxer`).
#[derive(Debug, Default)]
pub struct XmvDemuxer {
    /// Number of audio track in this file.
    audio_track_count: u16,
    /// Size of the current packet.
    this_packet_size: u32,
    /// Size of the next packet.
    next_packet_size: u32,
    /// Offset of the current packet.
    this_packet_offset: u64,
    /// Offset of the next packet.
    next_packet_offset: u64,
    /// The index of the stream currently handling.
    current_stream: u16,
    /// The number of streams in this file.
    stream_count: u16,
    video_duration: u32,
    video_width: u32,
    video_height: u32,
    /// The video packet contained in each packet.
    video: XMVVideoPacket,
    /// The audio packets contained in each packet.
    audio: Vec<XMVAudioPacket>,
}

impl XmvDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `xmv_process_packet_header`.
    fn process_packet_header(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<(), i32> {
        /* Next packet size */
        self.next_packet_size = avio_rl32(io);

        /* Packet video header */
        let mut data = [0u8; 8];
        ffio_read_size(io, &mut data)?;

        let vh = u32::from_le_bytes([data[0], data[1], data[2], data[3]]);
        self.video.data_size = vh & 0x007F_FFFF;
        self.video.current_frame = 0;
        self.video.frame_count = (vh >> 23) & 0xFF;
        self.video.has_extradata = data[3] & 0x80 != 0;

        if !self.video.created {
            let vst = ctx.new_stream();

            set_pts_info(vst, 1, 1000);

            vst.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
            vst.codecpar.codec_id = AV_CODEC_ID_WMV2;
            vst.codecpar.codec_tag = WMV2_TAG;
            vst.codecpar.width = self.video_width as i32;
            vst.codecpar.height = self.video_height as i32;

            vst.duration = i64::from(self.video_duration);

            self.video.stream_index = vst.index;

            self.video.created = true;
        }

        /* Adding the audio data sizes and the video data size keeps you 4 bytes
         * short for every audio track. But as playing around with XMV files with
         * ADPCM audio showed, taking the extra 4 bytes from the audio data gives
         * you either completely distorted audio or click (when skipping the
         * remaining 68 bytes of the ADPCM block). Subtracting 4 bytes for every
         * audio track from the video data works at least for the audio. Probably
         * some alignment thing?
         * The video data has (always?) lots of padding, so it should work out...
         */
        self.video.data_size = self
            .video
            .data_size
            .wrapping_sub(self.audio_track_count as u32 * 4);

        self.current_stream = 0;
        if self.video.frame_count == 0 {
            self.video.frame_count = 1;
            self.current_stream = u16::from(self.stream_count > 1);
        }

        /* Packet audio header */
        for audio_track in 0..self.audio_track_count as usize {
            let mut adata = [0u8; 4];
            ffio_read_size(io, &mut adata)?;

            if !self.audio[audio_track].created {
                let ast = ctx.new_stream();

                ast.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
                ast.codecpar.codec_id = self.audio[audio_track].codec_id;
                ast.codecpar.codec_tag = u32::from(self.audio[audio_track].compression);
                ast.codecpar.ch_layout = ChannelLayout {
                    mask: 0,
                    nb_channels: self.audio[audio_track].channels as i32,
                };
                ast.codecpar.sample_rate = self.audio[audio_track].sample_rate;
                ast.codecpar.bits_per_coded_sample =
                    self.audio[audio_track].bits_per_sample as i32;
                ast.codecpar.bit_rate = self.audio[audio_track].bit_rate as i64;
                ast.codecpar.block_align =
                    (XMV_BLOCK_ALIGN_SIZE * u32::from(self.audio[audio_track].channels)) as i32;

                set_pts_info(ast, 1, self.audio[audio_track].sample_rate as u32);

                self.audio[audio_track].stream_index = ast.index;

                ast.duration = i64::from(self.video_duration);

                self.audio[audio_track].created = true;
            }

            self.audio[audio_track].data_size =
                u32::from_le_bytes(adata) & 0x007F_FFFF;
            if self.audio[audio_track].data_size == 0 && audio_track != 0 {
                /* This happens when I create an XMV with several identical audio
                 * streams. From the size calculations, duplicating the previous
                 * stream's size works out, but the track data itself is silent.
                 * Maybe this should also redirect the offset to the previous track?
                 */
                self.audio[audio_track].data_size = self.audio[audio_track - 1].data_size;
            }

            /* Carve up the audio data in frame_count slices */
            self.audio[audio_track].frame_size =
                self.audio[audio_track].data_size / self.video.frame_count;
            self.audio[audio_track].frame_size -=
                self.audio[audio_track].frame_size % self.audio[audio_track].block_align;
        }

        /* Packet data offsets */
        let mut data_offset = io.avio_tell() as u64;

        self.video.data_offset = data_offset;
        data_offset = data_offset.wrapping_add(u64::from(self.video.data_size));

        for audio_track in 0..self.audio_track_count as usize {
            self.audio[audio_track].data_offset = data_offset;
            data_offset = data_offset.wrapping_add(u64::from(self.audio[audio_track].data_size));
        }

        /* Video frames header */

        /* Read new video extra data */
        if self.video.data_size > 0 && self.video.has_extradata {
            let mut extradata = [0u8; 4];
            xmv_read_extradata(io, &mut extradata);
            self.video.extradata = extradata;

            self.video.data_size = self.video.data_size.wrapping_sub(4);
            self.video.data_offset = self.video.data_offset.wrapping_add(4);

            if self.video.stream_index >= 0 {
                let vst = &mut ctx.streams[self.video.stream_index as usize];

                if vst.codecpar.extradata.len() < 4 {
                    vst.codecpar.extradata = vec![0u8; 4];
                }
                vst.codecpar.extradata[..4].copy_from_slice(&extradata);
            }
        }

        Ok(())
    }

    /// `xmv_fetch_new_packet`.
    fn fetch_new_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<(), i32> {
        if self.next_packet_size == 0 {
            return Err(AVERROR_EOF);
        }

        /* Seek to it */
        self.this_packet_offset = self.next_packet_offset;
        if io
            .avio_seek(self.this_packet_offset as i64, 0)
            .map_or(true, |p| p != self.this_packet_offset as i64)
        {
            return Err(AVERROR_INVALIDDATA);
        }

        /* Update the size */
        self.this_packet_size = self.next_packet_size;
        if self.this_packet_size < 12 + self.audio_track_count as u32 * 4 {
            return Err(AVERROR_INVALIDDATA);
        }

        /* Process the header */
        self.process_packet_header(ctx, io)?;

        /* Update the offset */
        self.next_packet_offset =
            self.this_packet_offset.wrapping_add(u64::from(self.this_packet_size));

        Ok(())
    }

    /// `xmv_fetch_audio_packet`.
    fn fetch_audio_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        stream: u16,
    ) -> Result<Fetched, i32> {
        let idx = stream as usize;

        /* Seek to it */
        if io
            .avio_seek(self.audio[idx].data_offset as i64, 0)
            .map_or(true, |p| p != self.audio[idx].data_offset as i64)
        {
            return Err(AVERROR_INVALIDDATA);
        }

        let data_size = if (self.video.current_frame + 1) < self.video.frame_count {
            /* Not the last frame, get at most frame_size bytes. */
            self.audio[idx].frame_size.min(self.audio[idx].data_size)
        } else {
            /* Last frame, get the rest. */
            self.audio[idx].data_size
        };

        /* Read the packet */
        let mut pkt = av_get_packet(io, data_size as i32)?;

        pkt.stream_index = self.audio[idx].stream_index;

        /* Advance offset (by the requested size, like upstream) */
        self.audio[idx].data_size = self.audio[idx].data_size.wrapping_sub(data_size);
        self.audio[idx].data_offset = self.audio[idx]
            .data_offset
            .wrapping_add(u64::from(data_size));

        Ok(Fetched::Packet(pkt))
    }

    /// `xmv_fetch_video_packet`.
    fn fetch_video_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<Fetched, i32> {
        /* Seek to it */
        if io
            .avio_seek(self.video.data_offset as i64, 0)
            .map_or(true, |p| p != self.video.data_offset as i64)
        {
            return Err(AVERROR_INVALIDDATA);
        }

        /* Read the frame header */
        let frame_header = avio_rl32(io);

        let frame_size = (frame_header & 0x1FFFF) * 4 + 4;
        let frame_timestamp = frame_header >> 17;

        if frame_size.wrapping_add(4) > self.video.data_size {
            return Err(AVERROR_INVALIDDATA);
        }

        /* Get the packet data */
        let mut pkt = av_get_packet(io, frame_size as i32)?;
        if pkt.size() != frame_size as usize {
            /* C returns the short byte count (a positive value): ff_read_packet
             * delivers the packet as-is and xmv_read_packet resets the stream
             * state instead of advancing the counters. */
            return Ok(Fetched::Short(pkt));
        }

        /* Contrary to normal WMV2 video, the bit stream in XMV's
         * WMV2 is little-endian.
         * TODO: This manual swap is of course suboptimal.
         */
        {
            let data = pkt.make_writable();
            for chunk in data.chunks_exact_mut(4) {
                let v = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                chunk.copy_from_slice(&v.to_be_bytes());
            }
        }

        pkt.stream_index = self.video.stream_index;

        /* Calculate the PTS */
        self.video.last_pts = self
            .video
            .pts
            .wrapping_add(i64::from(frame_timestamp));

        pkt.duration = 0;
        pkt.pts = self.video.last_pts;
        pkt.dts = AV_NOPTS_VALUE;

        self.video.pts = self.video.pts.wrapping_add(i64::from(frame_timestamp));

        /* Keyframe? */
        pkt.flags = if pkt.data()[0] & 0x80 != 0 {
            0
        } else {
            pkt_flag::KEY
        };

        /* Advance offset */
        self.video.data_size = self
            .video
            .data_size
            .wrapping_sub(frame_size.wrapping_add(4));
        self.video.data_offset = self
            .video
            .data_offset
            .wrapping_add(u64::from(frame_size.wrapping_add(4)));

        Ok(Fetched::Packet(pkt))
    }
}

impl InputFormat for XmvDemuxer {
    /// `xmv_probe`.
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "xmv"
    }

    fn long_name(&self) -> &'static str {
        "Microsoft XMV"
    }

    fn read_header(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<(), i32> {
        // s->ctx_flags |= AVFMTCTX_NOHEADER;  (no local analogue)

        avio_skip(io, 4); /* Next packet size */

        let this_packet_size = avio_rl32(io);

        avio_skip(io, 4); /* Max packet size */
        avio_skip(io, 4); /* "xobX" */

        let file_version = avio_rl32(io);
        if file_version != 4 && file_version != 2 {
            // avpriv_request_sample(s, "Uncommon version %"PRIu32"", file_version);
        }

        /* Video tracks */

        self.video_width = avio_rl32(io);
        self.video_height = avio_rl32(io);
        self.video_duration = avio_rl32(io);

        /* Audio tracks */

        self.audio_track_count = avio_rl16(io) as u16;

        avio_skip(io, 2); /* Unknown (padding?) */

        self.audio = vec![XMVAudioPacket::default(); self.audio_track_count as usize];

        for audio_track in 0..self.audio_track_count as usize {
            self.audio[audio_track].compression = avio_rl16(io) as u16;
            self.audio[audio_track].channels = avio_rl16(io) as u16;
            self.audio[audio_track].sample_rate = avio_rl32(io) as i32;
            self.audio[audio_track].bits_per_sample = avio_rl16(io) as u16;
            self.audio[audio_track].flags = avio_rl16(io) as u16;

            self.audio[audio_track].bit_rate = u64::from(
                self.audio[audio_track].bits_per_sample,
            )
            .wrapping_mul(self.audio[audio_track].sample_rate as i64 as u64)
            .wrapping_mul(u64::from(self.audio[audio_track].channels));
            self.audio[audio_track].block_align =
                XMV_BLOCK_ALIGN_SIZE * u32::from(self.audio[audio_track].channels);
            self.audio[audio_track].codec_id = wav_codec_get_id(
                u32::from(self.audio[audio_track].compression),
                self.audio[audio_track].bits_per_sample as i32,
            );

            self.audio[audio_track].stream_index = -1;

            self.audio[audio_track].frame_size = 0;

            /* TODO: ADPCM'd 5.1 sound is encoded in three separate streams.
             *       Those need to be interleaved to a proper 5.1 stream. */
            if self.audio[audio_track].flags & XMV_AUDIO_ADPCM51 != 0 {
                // av_log(s, AV_LOG_WARNING, "Unsupported 5.1 ADPCM audio stream (0x%04X)\n", ...);
            }

            if self.audio[audio_track].channels == 0
                || self.audio[audio_track].sample_rate <= 0
                || u32::from(self.audio[audio_track].channels)
                    >= u32::from(u16::MAX) / XMV_BLOCK_ALIGN_SIZE
            {
                // av_log(s, AV_LOG_ERROR, "Invalid parameters for audio track %"PRIu16".\n", ...);
                return Err(AVERROR_INVALIDDATA);
            }
        }

        /* Initialize the packet context */

        self.next_packet_offset = io.avio_tell() as u64;
        if u64::from(this_packet_size) < self.next_packet_offset {
            return Err(AVERROR_INVALIDDATA);
        }
        self.next_packet_size =
            u64::from(this_packet_size).wrapping_sub(self.next_packet_offset) as u32;
        self.stream_count = self.audio_track_count.wrapping_add(1);

        ctx.format_name = "xmv".to_string();
        ctx.format_long_name = "Microsoft XMV".to_string();
        Ok(())
    }

    /// `xmv_read_packet`.
    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        if self.video.current_frame == self.video.frame_count {
            /* No frames left in this packet, so we fetch a new one */
            self.fetch_new_packet(ctx, io)?;
        }

        let fetched = if self.current_stream == 0 {
            /* Fetch a video frame */
            self.fetch_video_packet(ctx, io)
        } else {
            /* Fetch an audio frame */
            self.fetch_audio_packet(ctx, io, self.current_stream - 1)
        };

        let mut pkt = match fetched {
            Ok(Fetched::Packet(p)) => p,
            Ok(Fetched::Short(p)) => {
                /* C: if (result) { current_stream = 0; current_frame = frame_count; return result; }
                 * The short packet is delivered with the av_get_packet defaults
                 * (stream_index 0, no timestamps, no key flag). */
                self.current_stream = 0;
                self.video.current_frame = self.video.frame_count;
                let mut p = p;
                p.time_base = ctx
                    .streams
                    .get(p.stream_index as usize)
                    .map_or(AVRational::new(0, 1), |st| st.time_base);
                return Ok(p);
            }
            Err(e) => {
                self.current_stream = 0;
                self.video.current_frame = self.video.frame_count;
                return Err(e);
            }
        };

        /* Increase our counters */
        self.current_stream = self.current_stream.wrapping_add(1);
        if self.current_stream >= self.stream_count {
            self.current_stream = 0;
            self.video.current_frame = self.video.current_frame.wrapping_add(1);
        }

        // Local harness convention: the packet carries the stream time base
        // (upstream sets AVPacket.time_base in the mux path only).
        pkt.time_base = ctx
            .streams
            .get(pkt.stream_index as usize)
            .map_or(AVRational::new(0, 1), |st| st.time_base);
        Ok(pkt)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_heuristics() {
        let mut hdr = vec![0u8; XMV_MIN_HEADER_SIZE];
        hdr[12..16].copy_from_slice(b"xobX");
        hdr[16..20].copy_from_slice(&4u32.to_le_bytes());
        assert_eq!(probe_bytes(&hdr), AVPROBE_SCORE_MAX);

        // Version 0 and > 4 are rejected.
        for v in [0u32, 5, 6, u32::MAX] {
            let mut bad = hdr.clone();
            bad[16..20].copy_from_slice(&v.to_le_bytes());
            assert_eq!(probe_bytes(&bad), 0, "version {v}");
        }
        // Versions 1..=4 are accepted.
        for v in 1u32..=4 {
            let mut ok = hdr.clone();
            ok[16..20].copy_from_slice(&v.to_le_bytes());
            assert_eq!(probe_bytes(&ok), AVPROBE_SCORE_MAX, "version {v}");
        }
        // Bad magic.
        let mut bad = hdr.clone();
        bad[12..16].copy_from_slice(b"XXXX");
        assert_eq!(probe_bytes(&bad), 0);
        // Short buffer.
        assert_eq!(probe_bytes(&hdr[..XMV_MIN_HEADER_SIZE - 1]), 0);
        assert_eq!(probe_bytes(&[]), 0);
    }

    #[test]
    fn extradata_transform() {
        // 0x7F: all six flag bits + slice_count 1 -> 0xFC80.
        let mut io = rustmpeg_format_core::avio::MemoryIo::from_slice(&0x0000_007Fu32.to_le_bytes());
        let mut ed = [0u8; 4];
        xmv_read_extradata(&mut io, &mut ed);
        assert_eq!(ed, 0x0000_FC80u32.to_be_bytes());

        // 0x41: mspel + slice_count 1 -> 0x8080.
        let mut io = rustmpeg_format_core::avio::MemoryIo::from_slice(&0x0000_0041u32.to_le_bytes());
        let mut ed = [0u8; 4];
        xmv_read_extradata(&mut io, &mut ed);
        assert_eq!(ed, 0x0000_8080u32.to_be_bytes());

        // 0x02: loop_filter -> 0x4000.
        let mut io = rustmpeg_format_core::avio::MemoryIo::from_slice(&0x0000_0002u32.to_le_bytes());
        let mut ed = [0u8; 4];
        xmv_read_extradata(&mut io, &mut ed);
        assert_eq!(ed, 0x0000_4000u32.to_be_bytes());
    }

    #[test]
    fn wav_codec_ids() {
        assert_eq!(wav_codec_get_id(0x0001, 16), AV_CODEC_ID_PCM_S16LE);
        assert_eq!(wav_codec_get_id(0x0001, 8), AV_CODEC_ID_PCM_U8);
        assert_eq!(wav_codec_get_id(0x0069, 4), AV_CODEC_ID_ADPCM_IMA_XBOX);
        assert_eq!(wav_codec_get_id(0x0002, 4), AV_CODEC_ID_ADPCM_MS);
        assert_eq!(wav_codec_get_id(0x0011, 8), AV_CODEC_ID_ADPCM_ZORK);
        assert_eq!(wav_codec_get_id(0x0011, 4), AV_CODEC_ID_ADPCM_IMA_WAV);
        assert_eq!(wav_codec_get_id(0xFFFF, 16), AV_CODEC_ID_NONE);
    }

    #[test]
    fn wmv2_tag_is_big_endian() {
        assert_eq!(WMV2_TAG, 0x574D_5632);
    }
}
