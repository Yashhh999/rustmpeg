//! LXF demuxer - port of `libavformat/lxfdec.c` (`ff_lxf_demuxer`,
//! FFmpeg release/9.1).
//!
//! LXF ("VR native stream") is the raw capture format of Leitch/DVS video
//! servers. The file is a sequence of packets, each with a `header_size`-
//! byte header followed by VBI data, metadata and the payload:
//!
//! ```text
//! [0..8)    "LEITCH\0\0" ident (probed, AVPROBE_SCORE_MAX)
//! [8..12)   version (LE32; 0 or 1, larger values only warn)
//! [12..16)  header size (LE32; >= 60/72, <= 256, multiple of 4)
//! [16..20)  packet type (LE32: 0 = video, 1 = audio, other = skipped)
//! [20..32)  reserved (12 bytes v0 / 20 bytes v1+)
//! [32..36)  video_format (LE32, video v0)
//! [36..40)  payload size (LE32, video v0)
//! [40..44)  VBI data size (LE32, video v0) / audio_format (LE32, audio)
//! [44..48)  VBI data size (LE32, video v1+) / channels mask (LE32, audio)
//! [48..52)  metadata size (LE32, video v0) / track_size (LE32, audio)
//! [52..56)  metadata size (LE32, video v1+)
//! ```
//!
//! The header's LE32 words must sum to 0 (checksum; a mismatch is log-only).
//! After the header come `vbi_size` bytes of VBI data and `metadata_size`
//! bytes of metadata (video packets only), then the payload. Audio fields
//! sit at 40/44/48 for every version (v0 skips 32..40 via `p += 8`, v1+
//! via `p += 20`); video fields at 32/36/44/52 (v0) or 40/44/52/60 (v1+).
//!
//! The first packet is the file header: a type-0 packet whose 120-byte
//! payload holds the stream parameters:
//!
//! ```text
//! [32..36)  duration (LE32) -> AVStream.duration
//! [40..44)  video_params (LE32): bits 0..3 codec tag (lxf_tags),
//!            bits 14..21 bit rate in Mbps, bit 22 VBI flag
//! [56..58)  record date (LE16, debug log only)
//! [58..60)  expiration date (LE16, debug log only)
//! [116..120) disk_params (LE32): bits 4..5 audio channel exponent
//!            (channels = 1 << (((disk_params >> 4) & 3) + 1))
//! ```
//!
//! The video stream is always created; the audio stream (48 kHz PCM with
//! 2/4/8/16 channels) is created when `channels != 0` (always true: the
//! exponent is 1..=4). Audio packet headers carry the tightly-packed PCM
//! bit depth (16/20/24/32) and the per-track byte size; the sample count
//! selects the video time base (NTSC 1001/30000 for 8008 samples, PAL
//! 1/25 otherwise). Video packets get `dts = frame_number++` and the KEY
//! flag when `((video_format >> 22) & 3) < 2` (closed/open I frame).
//!
//! Not modelled (demux.c consumer concerns or log-only): `need_parsing =
//! AVSTREAM_PARSE_HEADERS`, the `avpriv_request_sample` version warning,
//! the `avpriv_report_missing_feature` messages, the debug date logs and
//! the log-only checksum/VBI warnings. `FFERROR_REDO` (illegal packet
//! type) is handled by an internal retry loop, mirroring demux.c.
//!
//! Harness limits: `av_new_packet` allocation failure (`ENOMEM`) aborts in
//! Rust (`AVPacket::with_capacity`) instead of returning an error, like the
//! ipmovie port; the `(unsigned)size > INT_MAX - AV_INPUT_BUFFER_PADDING_SIZE`
//! `EINVAL` check is ported. `avio_read` is a looping fill (C semantics);
//! a mid-read IO error is returned as the error instead of the partial byte
//! count (the local `AvioRead` channel is `Result`).

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avformat::avpriv_set_pts_info;
use rustmpeg_format_core::aviobuf::AV_INPUT_BUFFER_PADDING_SIZE;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{
    AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, AVPacket, pkt_flag,
};

use crate::avio_ext::{EofTracked, avio_r8, avio_skip};

/// `LXF_MAX_PACKET_HEADER_SIZE` (lxfdec.c).
const LXF_MAX_PACKET_HEADER_SIZE: usize = 256;
/// `LXF_HEADER_DATA_SIZE` (lxfdec.c).
const LXF_HEADER_DATA_SIZE: usize = 120;
/// `LXF_IDENT` / `LXF_IDENT_LENGTH` (lxfdec.c): "LEITCH" plus two NULs.
const LXF_IDENT: [u8; 8] = *b"LEITCH\0\0";
const LXF_IDENT_LENGTH: usize = 8;
/// `LXF_SAMPLERATE` (lxfdec.c).
const LXF_SAMPLERATE: u32 = 48000;

/// `lxf_tags` (lxfdec.c), in table order.
pub const LXF_TAGS: [(i32, u32); 11] = [
    (AV_CODEC_ID_MJPEG, 0),
    (AV_CODEC_ID_MPEG1VIDEO, 1),
    (AV_CODEC_ID_MPEG2VIDEO, 2), // MpMl, 4:2:0
    (AV_CODEC_ID_MPEG2VIDEO, 3), // MpPl, 4:2:2
    (AV_CODEC_ID_DVVIDEO, 4),    // DV25
    (AV_CODEC_ID_DVVIDEO, 5),    // DVCPRO
    (AV_CODEC_ID_DVVIDEO, 6),    // DVCPRO50
    (AV_CODEC_ID_RAWVIDEO, 7),   // AV_PIX_FMT_ARGB, alpha for chroma keying
    (AV_CODEC_ID_RAWVIDEO, 8),   // 16-bit chroma key
    (AV_CODEC_ID_MPEG2VIDEO, 9), // 4:2:2 CBP ("Constrained Bytes per Gop")
    (AV_CODEC_ID_NONE, 0),
];

/// `ff_codec_get_id` over the numeric LXF tags: exact match, stopping at
/// the `AV_CODEC_ID_NONE` sentinel (no case-insensitive pass is needed,
/// every tag is a small integer).
#[must_use]
pub fn codec_get_id(tags: &[(i32, u32)], tag: u32) -> i32 {
    for &(id, t) in tags {
        if id == AV_CODEC_ID_NONE {
            break;
        }
        if tag == t {
            return id;
        }
    }
    AV_CODEC_ID_NONE
}

/// `AV_RL32` over the header buffer.
fn rd32(header: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(header[off..off + 4].try_into().unwrap())
}

/// `check_checksum` (lxfdec.c): sum of the LE32 words, zero when valid.
#[must_use]
fn check_checksum(header: &[u8], size: usize) -> u32 {
    let mut sum = 0u32;
    let mut x = 0;
    while x < size {
        sum = sum.wrapping_add(rd32(header, x));
        x += 4;
    }
    sum
}

/// `avio_read` (aviobuf.c): loop until the buffer is full or EOF/error.
fn avio_read_full(io: &mut dyn AvioRead, buf: &mut [u8]) -> Result<usize, i32> {
    let mut filled = 0usize;
    while filled < buf.len() {
        match io.avio_read(&mut buf[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(e) => return Err(e),
        }
    }
    Ok(filled)
}

/// `lxf_sync` (lxfdec.c): read input until the next ident, copy it to
/// `header`. Returns `AVERROR_EOF` when the ident is not found.
fn lxf_sync(io: &mut dyn AvioRead, header: &mut [u8]) -> Result<(), i32> {
    // C's sticky AVIOContext.eof_reached, local to this scan (a successful
    // sync never leaves it set, and a failed one aborts the demuxer).
    let mut eof = false;
    let mut tr = EofTracked::new(io, &mut eof);
    let mut buf = [0u8; LXF_IDENT_LENGTH];

    let n = avio_read_full(&mut tr, &mut buf)?;
    if n != LXF_IDENT_LENGTH {
        return Err(AVERROR_EOF);
    }

    while buf != LXF_IDENT {
        if tr.avio_eof() {
            return Err(AVERROR_EOF);
        }
        buf.copy_within(1.., 0);
        buf[LXF_IDENT_LENGTH - 1] = avio_r8(&mut tr) as u8;
    }

    header.copy_from_slice(&LXF_IDENT);
    Ok(())
}

/// `LXFDemuxContext` (lxfdec.c).
#[derive(Debug, Default, Clone, Copy)]
struct LxfState {
    /// Number of audio channels (zero means no audio).
    channels: i32,
    /// Current video frame.
    frame_number: i64,
    video_format: u32,
    packet_type: u32,
    extended_size: u32,
}

/// LXF demuxer (`ff_lxf_demuxer`).
#[derive(Debug, Default)]
pub struct LxfDemuxer {
    state: LxfState,
}

impl LxfDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

/// `lxf_probe` (lxfdec.c): the ident alone wins with AVPROBE_SCORE_MAX.
///
/// The C probe buffer is zero-padded, so short inputs read as zeros.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let matches = (0..LXF_IDENT_LENGTH)
        .all(|i| data.get(i).copied().unwrap_or(0) == LXF_IDENT[i]);
    if matches {
        100 // AVPROBE_SCORE_MAX
    } else {
        0
    }
}

/// `get_packet_header` (lxfdec.c): read and checksum the next packet
/// header. Returns the size of the payload following the header.
fn get_packet_header(
    ctx: &mut AVFormatContext,
    state: &mut LxfState,
    io: &mut dyn AvioRead,
) -> Result<i32, i32> {
    let mut header = [0u8; LXF_MAX_PACKET_HEADER_SIZE];
    let mut p = LXF_IDENT_LENGTH;

    // find and read the ident
    lxf_sync(io, &mut header[..LXF_IDENT_LENGTH])?;

    let n = avio_read_full(io, &mut header[p..p + 8])?;
    if n != 8 {
        return Err(AVERROR_EOF);
    }
    let version = rd32(&header, 8);
    let header_size = rd32(&header, 12);
    p += 8;

    if version > 1 {
        // avpriv_request_sample(s, "Format version %"PRIu32, version);
    }

    let min_header_size: u32 = if version != 0 { 72 } else { 60 };
    if header_size < min_header_size
        || header_size > LXF_MAX_PACKET_HEADER_SIZE as u32
        || (header_size & 3) != 0
    {
        // av_log(s, AV_LOG_ERROR, "Invalid header size 0x%"PRIx32"\n", header_size);
        return Err(AVERROR_INVALIDDATA);
    }

    // read the rest of the packet header
    let rest = header_size as usize - p;
    let n = avio_read_full(io, &mut header[p..p + rest])?;
    if n != rest {
        return Err(AVERROR_EOF);
    }

    if check_checksum(&header[..header_size as usize], header_size as usize) != 0 {
        // av_log(s, AV_LOG_ERROR, "checksum error\n");
    }

    state.packet_type = rd32(&header, 16);
    p += 4;
    p += if version != 0 { 20 } else { 12 };

    state.extended_size = 0;
    let ret: i32 = match state.packet_type {
        0 => {
            // video
            state.video_format = rd32(&header, p);
            let payload_size = rd32(&header, p + 4) as i32;
            // skip VBI data and metadata (C reads them at p + 4 / p + 12
            // after advancing p past video_format and the payload size)
            let vbi = rd32(&header, p + 12);
            let metadata = rd32(&header, p + 20);
            avio_skip(io, i64::from(vbi) + i64::from(metadata));
            payload_size
        }
        1 => {
            // audio
            if ctx.streams.len() < 2 {
                // av_log(s, AV_LOG_INFO, "got audio packet, but no audio stream present\n");
                // ret keeps the avio_read() byte count (header_size - 16).
                rest as i32
            } else {
                let base = p + usize::from(version == 0) * 8;
                let audio_format = rd32(&header, base);
                let channels = rd32(&header, base + 4);
                let track_size = rd32(&header, base + 8) as i32;

                let st = &mut ctx.streams[1];
                // set codec based on specified audio bitdepth
                // we only support tightly packed 16-, 20-, 24- and 32-bit PCM
                st.codecpar.bits_per_coded_sample = ((audio_format >> 6) & 0x3F) as i32;
                if st.codecpar.bits_per_coded_sample != (audio_format & 0x3F) as i32 {
                    // avpriv_report_missing_feature(s, "Not tightly packed PCM");
                    return Err(AVERROR_PATCHWELCOME);
                }
                match st.codecpar.bits_per_coded_sample {
                    16 => st.codecpar.codec_id = AV_CODEC_ID_PCM_S16LE_PLANAR,
                    20 => st.codecpar.codec_id = AV_CODEC_ID_PCM_LXF,
                    24 => st.codecpar.codec_id = AV_CODEC_ID_PCM_S24LE_PLANAR,
                    32 => st.codecpar.codec_id = AV_CODEC_ID_PCM_S32LE_PLANAR,
                    _ => {
                        // avpriv_report_missing_feature(s, "PCM not 16-, 20-, 24- or 32-bits");
                        return Err(AVERROR_PATCHWELCOME);
                    }
                }

                let samples = i64::from(track_size) * 8 / i64::from(st.codecpar.bits_per_coded_sample);

                // use audio packet size to determine video standard
                // for NTSC we have one 8008-sample audio frame per five video frames
                if samples == i64::from(LXF_SAMPLERATE) * 5005 / 30000 {
                    avpriv_set_pts_info(&mut ctx.streams[0], 64, 1001, 30000);
                } else {
                    // assume PAL, but warn if we don't have 1920 samples
                    if samples != i64::from(LXF_SAMPLERATE) / 25 {
                        // av_log(s, AV_LOG_WARNING, "video doesn't seem to be PAL or NTSC. guessing PAL\n");
                    }
                    avpriv_set_pts_info(&mut ctx.streams[0], 64, 1, 25);
                }

                // TODO: warning if track mask != (1 << channels) - 1?
                let pop = u64::from(channels.count_ones()); // av_popcount
                let track_size_u = track_size as u64; // (uint64_t)int
                if pop.wrapping_mul(track_size_u) > u64::from(i32::MAX as u32) {
                    return Err(AVERROR_INVALIDDATA);
                }
                (pop as i32).wrapping_mul(track_size)
            }
        }
        _ => {
            let tmp = rd32(&header, p);
            let payload_size = rd32(&header, p + 4) as i32;
            if tmp == 1 {
                state.extended_size = rd32(&header, p + 8);
            }
            payload_size
        }
    };

    Ok(ret)
}

impl InputFormat for LxfDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "lxf"
    }

    fn long_name(&self) -> &'static str {
        "VR native stream (LXF)"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let ret = get_packet_header(ctx, &mut self.state, io)?;
        if ret != LXF_HEADER_DATA_SIZE as i32 {
            // av_log(s, AV_LOG_ERROR, "expected %d B size header, got %d\n", ...);
            return Err(AVERROR_INVALIDDATA);
        }

        let mut header_data = [0u8; LXF_HEADER_DATA_SIZE];
        let n = avio_read_full(io, &mut header_data)?;
        if n != LXF_HEADER_DATA_SIZE {
            return Err(AVERROR_EOF);
        }

        let duration = rd32(&header_data, 32);
        let video_params = rd32(&header_data, 40);
        // record_date / expiration_date (LE16 at 56/58) only feed debug logs.
        let _record_date = u16::from_le_bytes(header_data[56..58].try_into().unwrap());
        let _expiration_date = u16::from_le_bytes(header_data[58..60].try_into().unwrap());
        let disk_params = rd32(&header_data, 116);

        let st = ctx.new_stream();
        st.duration = i64::from(duration);
        st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        st.codecpar.bit_rate = 1_000_000 * i64::from((video_params >> 14) & 0xFF);
        st.codecpar.codec_tag = video_params & 0xF;
        st.codecpar.codec_id = codec_get_id(&LXF_TAGS, st.codecpar.codec_tag);
        // ffstream(st)->need_parsing = AVSTREAM_PARSE_HEADERS; parser setup
        // is demux.c's job and is not part of the demuxer port.

        // av_log(s, AV_LOG_DEBUG, "record: %x = %i-%02i-%02i\n", record_date, ...);
        // av_log(s, AV_LOG_DEBUG, "expire: %x = %i-%02i-%02i\n", expiration_date, ...);

        if (video_params >> 22) & 1 != 0 {
            // av_log(s, AV_LOG_WARNING, "VBI data not yet supported\n");
        }

        self.state.channels = 1i32 << (((disk_params >> 4) & 3) + 1);
        if self.state.channels != 0 {
            let sample_rate = LXF_SAMPLERATE as i32;
            let st = ctx.new_stream();
            st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
            st.codecpar.sample_rate = sample_rate;
            st.codecpar.ch_layout.nb_channels = self.state.channels;

            avpriv_set_pts_info(st, 64, 1, sample_rate as u32);
        }

        avio_skip(io, i64::from(self.state.extended_size));

        ctx.format_name = "lxf".to_string();
        ctx.format_long_name = "VR native stream (LXF)".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        loop {
            let ret = get_packet_header(ctx, &mut self.state, io)?;
            let stream = self.state.packet_type;

            if stream > 1 {
                // av_log(s, AV_LOG_WARNING, "got packet with illegal stream index %"PRIu32"\n", stream);
                // return FFERROR_REDO; demux.c retries read_packet from the top.
                continue;
            }

            if stream == 1 && ctx.streams.len() < 2 {
                // av_log(s, AV_LOG_ERROR, "got audio packet without having an audio stream\n");
                return Err(AVERROR_INVALIDDATA);
            }

            // av_new_packet(pkt, ret): (unsigned)size > INT_MAX - padding
            if (ret as u32) > (i32::MAX - AV_INPUT_BUFFER_PADDING_SIZE) as u32 {
                return Err(-22); // AVERROR(EINVAL)
            }
            let mut pkt = AVPacket::with_capacity(ret as usize);

            // avio_read(pb, pkt->data, ret)
            match avio_read_full(io, pkt.make_writable()) {
                Ok(n) if n == ret as usize => {}
                Ok(_) => return Err(AVERROR_EOF),
                Err(e) => return Err(e),
            }

            pkt.stream_index = stream as i32;

            if stream == 0 {
                // picture type (0 = closed I, 1 = open I, 2 = P, 3 = B)
                if ((self.state.video_format >> 22) & 0x3) < 2 {
                    pkt.flags |= pkt_flag::KEY;
                }
                pkt.dts = self.state.frame_number;
                self.state.frame_number += 1;
            }

            return Ok(pkt);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_util::AVRational;

    #[test]
    fn probe_scores() {
        let probe = |data: &[u8]| probe_bytes(data);
        assert_eq!(probe(&[]), 0);
        assert_eq!(probe(&LXF_IDENT), 100);
        // The C probe buffer is zero-padded, so a short ident still matches.
        assert_eq!(probe(b"LEITCH"), 100);
        assert_eq!(probe(b"LEITCHE"), 0);
        let mut bad = LXF_IDENT;
        bad[7] = 1;
        assert_eq!(probe(&bad), 0);
        assert_eq!(probe(b"LEITCH\0\0trailing"), 100);
    }

    #[test]
    fn checksum_sums_le32_words() {
        // An all-zero header sums to zero.
        let h = [0u8; 60];
        assert_eq!(check_checksum(&h, 60), 0);
        let mut h = [0u8; 60];
        h[20] = 1;
        assert_eq!(check_checksum(&h, 60), 1);
        // Wrapping u32 sum.
        let w = [0xFFu8; 8];
        assert_eq!(check_checksum(&w, 8), 0xFFFF_FFFFu32.wrapping_mul(2));
    }

    #[test]
    fn codec_tag_lookup() {
        assert_eq!(codec_get_id(&LXF_TAGS, 0), AV_CODEC_ID_MJPEG);
        assert_eq!(codec_get_id(&LXF_TAGS, 1), AV_CODEC_ID_MPEG1VIDEO);
        assert_eq!(codec_get_id(&LXF_TAGS, 2), AV_CODEC_ID_MPEG2VIDEO);
        assert_eq!(codec_get_id(&LXF_TAGS, 3), AV_CODEC_ID_MPEG2VIDEO);
        assert_eq!(codec_get_id(&LXF_TAGS, 4), AV_CODEC_ID_DVVIDEO);
        assert_eq!(codec_get_id(&LXF_TAGS, 5), AV_CODEC_ID_DVVIDEO);
        assert_eq!(codec_get_id(&LXF_TAGS, 6), AV_CODEC_ID_DVVIDEO);
        assert_eq!(codec_get_id(&LXF_TAGS, 7), AV_CODEC_ID_RAWVIDEO);
        assert_eq!(codec_get_id(&LXF_TAGS, 8), AV_CODEC_ID_RAWVIDEO);
        assert_eq!(codec_get_id(&LXF_TAGS, 9), AV_CODEC_ID_MPEG2VIDEO);
        assert_eq!(codec_get_id(&LXF_TAGS, 10), AV_CODEC_ID_NONE);
        assert_eq!(codec_get_id(&LXF_TAGS, 0xFFFF_FFFF), AV_CODEC_ID_NONE);
    }

    /// Minimal version-0 file: file header + one 16-byte video packet.
    fn minimal_file() -> Vec<u8> {
        fn le32(v: u32) -> [u8; 4] {
            v.to_le_bytes()
        }
        let mut out = Vec::new();
        // File header: ident, version 0, header_size 60, type 0.
        let mut h = [0u8; 60];
        h[0..8].copy_from_slice(&LXF_IDENT);
        h[8..12].copy_from_slice(&le32(0));
        h[12..16].copy_from_slice(&le32(60));
        h[16..20].copy_from_slice(&le32(0));
        h[32..36].copy_from_slice(&le32(0)); // video_format
        h[36..40].copy_from_slice(&le32(120)); // payload size
        // checksum fix word at 20
        let mut sum = 0u32;
        for i in (0..60).step_by(4) {
            sum = sum.wrapping_add(u32::from_le_bytes(h[i..i + 4].try_into().unwrap()));
        }
        h[20..24].copy_from_slice(&le32(sum.wrapping_neg()));
        out.extend_from_slice(&h);
        // 120-byte payload: video_params at 40 (tag 1, 10 Mbps), disk_params at 116.
        let mut payload = [0u8; 120];
        payload[40..44].copy_from_slice(&le32((10 << 14) | 1));
        payload[116..120].copy_from_slice(&le32(0));
        out.extend_from_slice(&payload);
        // Video packet: 16-byte payload, video_format 0 (closed I).
        let mut vh = [0u8; 60];
        vh[0..8].copy_from_slice(&LXF_IDENT);
        vh[8..12].copy_from_slice(&le32(0));
        vh[12..16].copy_from_slice(&le32(60));
        vh[16..20].copy_from_slice(&le32(0));
        vh[32..36].copy_from_slice(&le32(0));
        vh[36..40].copy_from_slice(&le32(16));
        let mut sum = 0u32;
        for i in (0..60).step_by(4) {
            sum = sum.wrapping_add(u32::from_le_bytes(vh[i..i + 4].try_into().unwrap()));
        }
        vh[20..24].copy_from_slice(&le32(sum.wrapping_neg()));
        out.extend_from_slice(&vh);
        out.extend_from_slice(&[0xAAu8; 16]);
        out
    }

    #[test]
    fn minimal_demux() {
        let data = minimal_file();
        let mut demux = LxfDemuxer::new();
        assert_eq!(demux.probe(&data), 100);
        let mut ctx = AVFormatContext::new("test.lxf");
        let mut io = rustmpeg_format_core::avio::MemoryIo::from_slice(&data);
        demux.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(ctx.streams.len(), 2);
        assert_eq!(ctx.streams[0].codecpar.codec_id, AV_CODEC_ID_MPEG1VIDEO);
        assert_eq!(ctx.streams[0].codecpar.bit_rate, 10_000_000);
        assert_eq!(ctx.streams[0].codecpar.codec_tag, 1);
        assert_eq!(ctx.streams[1].codecpar.sample_rate, 48000);
        assert_eq!(ctx.streams[1].codecpar.ch_layout.nb_channels, 2);
        assert_eq!(ctx.streams[1].time_base, AVRational::new(1, 48000));
        assert_eq!(ctx.streams[1].pts_wrap_bits, 64);

        let pkt = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(pkt.stream_index, 0);
        assert_eq!(pkt.size(), 16);
        assert_eq!(pkt.dts, 0);
        assert_eq!(pkt.pts, rustmpeg_util::AV_NOPTS_VALUE);
        assert_eq!(pkt.flags & pkt_flag::KEY, pkt_flag::KEY);
        assert_eq!(pkt.data(), &[0xAAu8; 16]);
        assert_eq!(io.avio_tell(), data.len() as i64);

        assert_eq!(
            demux.read_packet(&mut ctx, &mut io).unwrap_err(),
            AVERROR_EOF
        );
    }
}
