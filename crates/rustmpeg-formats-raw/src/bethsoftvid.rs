//! Bethesda Softworks VID demuxer - port of `libavformat/bethsoftvid.c`
//! (`ff_bethsoftvid_demuxer`, FFmpeg release/9.1).
//!
//! Header (all little-endian, after 5 skipped bytes):
//!
//! ```text
//! 5    'V' 'I' 'D' 0 version          (only the first four are probed)
//! 5    u16 nframes
//! 7    u16 width
//! 9    u16 height
//! 11   u16 global frame delay
//! 13   u16 unused
//! ```
//!
//! The stream table is built lazily from block records
//! (`u8 block_type` then block data), exactly like upstream
//! (`AVFMTCTX_NOHEADER`): palette blocks (0x02) feed packet side data,
//! 0x7c/0x7d are audio, 0x03/0x01/0x04 are video and 0x14 terminates.
//!
//! No FFmpeg muxer writes this container in 9.1, so the fixtures are
//! crafted from the C logic and checked against ffprobe 9.1.
//!
//! Documented limits: `AVFMTCTX_NOHEADER` and the `avpriv_request_sample`
//! log line have no local model, and the palette side data is carried in
//! `AVPacket.side_data` as `(AV_PKT_DATA_PALETTE, 768 bytes)` (ffprobe prints
//! it as a `[SIDE_DATA]` block).

use rustmpeg_codec_core::avcodec::{av_image_check_size2, AV_PKT_DATA_PALETTE};
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::ChannelLayout;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::pixfmt::AV_PIX_FMT_NONE;
use rustmpeg_util::{
    av_reduce, pkt_flag, AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational,
};

use crate::avio_ext::{avio_r8, avio_rl16, avio_skip, EofTracked};
use crate::pcm::av_get_packet;

/// `BVID_PALETTE_SIZE` (bethsoftvideo.h): 3 * 256.
pub const BVID_PALETTE_SIZE: usize = 3 * 256;

/// `DEFAULT_SAMPLE_RATE`.
const DEFAULT_SAMPLE_RATE: i32 = 11111;

/// `BethsoftVidBlockType` (libavcodec/bethsoftvideo.h).
pub mod block {
    pub const PALETTE_BLOCK: u8 = 0x02;
    pub const FIRST_AUDIO_BLOCK: u8 = 0x7c;
    pub const AUDIO_BLOCK: u8 = 0x7d;
    pub const VIDEO_I_FRAME: u8 = 0x03;
    pub const VIDEO_P_FRAME: u8 = 0x01;
    pub const VIDEO_YOFF_P_FRAME: u8 = 0x04;
    pub const EOF_BLOCK: u8 = 0x14;
}

/// `avpriv_set_pts_info(st, 64, num, den)`: the reduced time base, or the
/// stream default 0/1 when the reduction is not a valid rational.
fn set_pts_info(num: i32, den: i32) -> AVRational {
    let (n, d, _exact) = av_reduce(i64::from(num), i64::from(den), i64::from(i32::MAX));
    if n > 0 && d > 0 {
        AVRational::new(n, d)
    } else {
        AVRational::new(0, 1)
    }
}

/// `vid_probe`: the little-endian "VID\0" tag, full score when the version
/// byte is 2, a quarter otherwise.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let b = |i: usize| data.get(i).copied().unwrap_or(0);
    let tag = u32::from_le_bytes([b(0), b(1), b(2), b(3)]);
    if tag != u32::from_le_bytes(*b"VID\0") {
        return 0;
    }
    if b(4) != 2 {
        return 100 / 4;
    }
    100
}

/// Bethesda VID demuxer (`ff_bethsoftvid_demuxer`).
#[derive(Debug)]
pub struct BethsoftVidDemuxer {
    nframes: i32,
    sample_rate: i32,
    width: i32,
    height: i32,
    /// Delay added to every frame duration, in custom units.
    bethsoft_global_delay: i32,
    video_index: i32,
    audio_index: i32,
    has_palette: bool,
    palette: [u8; BVID_PALETTE_SIZE],
    is_finished: bool,
    /// C `AVIOContext.eof_reached` (sticky until a successful seek).
    eof: bool,
}

impl Default for BethsoftVidDemuxer {
    fn default() -> Self {
        Self {
            nframes: 0,
            sample_rate: 0,
            width: 0,
            height: 0,
            bethsoft_global_delay: 0,
            video_index: 0,
            audio_index: 0,
            has_palette: false,
            palette: [0; BVID_PALETTE_SIZE],
            is_finished: false,
            eof: false,
        }
    }
}

impl BethsoftVidDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `read_frame`: copy one video block (RLE payload) into a packet.
    fn read_frame(
        &mut self,
        ctx: &mut AVFormatContext,
        pb: &mut EofTracked<'_>,
        block_type: u8,
    ) -> Result<AVPacket, i32> {
        if self.video_index < 0 {
            let st = ctx.new_stream();
            self.video_index = st.index;
            // if (vid->audio_index < 0) avpriv_request_sample(...) - log only.
            st.time_base = set_pts_info(185, self.sample_rate);
            st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
            st.codecpar.codec_id = AV_CODEC_ID_BETHSOFTVID;
            st.codecpar.width = self.width;
            st.codecpar.height = self.height;
        }
        // C int multiplication wraps.
        let npixels = {
            let st = &ctx.streams[self.video_index as usize];
            st.codecpar.width.wrapping_mul(st.codecpar.height)
        };

        // save the file position for the packet, include block type
        let position = pb.avio_tell() - 1;

        let mut vidbuf: Vec<u8> = Vec::new();
        vidbuf.push(block_type);

        // get the current packet duration
        let duration = self.bethsoft_global_delay.wrapping_add(avio_rl16(pb) as i32);

        // set the y offset if it exists (decoder header data should be in
        // data section)
        if block_type == block::VIDEO_YOFF_P_FRAME {
            let mut yoff = [0u8; 2];
            read_exact(pb, &mut yoff)?;
            vidbuf.extend_from_slice(&yoff);
        }

        let mut bytes_copied: i32 = 0;
        loop {
            let code = avio_r8(pb);
            vidbuf.push(code as u8);

            if code >= 0x80 {
                // rle sequence
                if block_type == block::VIDEO_I_FRAME {
                    vidbuf.push(avio_r8(pb) as u8);
                }
            } else if code != 0 {
                // plain sequence
                let start = vidbuf.len();
                vidbuf.resize(start + code as usize, 0);
                read_exact(pb, &mut vidbuf[start..])?;
            }
            bytes_copied = bytes_copied.wrapping_add((code & 0x7F) as i32);
            if bytes_copied == npixels {
                // sometimes no stop character is given, need to keep track of
                // bytes copied; may contain a 0 byte even if read all pixels
                if avio_r8(pb) != 0 {
                    let _ = pb.avio_seek(-1, 1);
                }
                break;
            }
            if bytes_copied > npixels {
                return Err(AVERROR_INVALIDDATA);
            }
            if code == 0 {
                break;
            }
        }

        let mut pkt = AVPacket::new(&vidbuf);
        pkt.pos = position;
        pkt.stream_index = self.video_index;
        pkt.duration = i64::from(duration);
        if block_type == block::VIDEO_I_FRAME {
            pkt.flags |= pkt_flag::KEY;
        }

        // if there is a new palette available, add it to packet side data
        if self.has_palette {
            pkt.side_data
                .push((AV_PKT_DATA_PALETTE as i32, self.palette.to_vec()));
            self.has_palette = false;
        }

        self.nframes -= 1; // used to check if all the frames were read
        Ok(pkt)
    }
}

/// `ffio_read_size`: exactly `size` bytes or `AVERROR_INVALIDDATA`
/// (EOF included), propagating other errors.
fn read_exact(io: &mut dyn AvioRead, buf: &mut [u8]) -> Result<(), i32> {
    let size = buf.len();
    match io.avio_read(buf) {
        Ok(n) if n == size => Ok(()),
        Ok(_) => Err(AVERROR_INVALIDDATA),
        Err(e) if e == AVERROR_EOF => Err(AVERROR_INVALIDDATA),
        Err(e) => Err(e),
    }
}

impl InputFormat for BethsoftVidDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "bethsoftvid"
    }

    fn long_name(&self) -> &'static str {
        "Bethesda Softworks VID"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        avio_skip(io, 5);
        self.nframes = avio_rl16(io) as i32;
        self.width = avio_rl16(io) as i32;
        self.height = avio_rl16(io) as i32;
        self.bethsoft_global_delay = avio_rl16(io) as i32;
        avio_rl16(io);

        let ret = av_image_check_size2(
            self.width as u32,
            self.height as u32,
            i64::from(i32::MAX),
            AV_PIX_FMT_NONE,
        );
        if ret < 0 {
            return Err(ret);
        }

        // wait until the first packet to create each stream
        self.video_index = -1;
        self.audio_index = -1;
        self.sample_rate = DEFAULT_SAMPLE_RATE;
        // s->ctx_flags |= AVFMTCTX_NOHEADER - not modelled locally.
        ctx.format_name = "bethsoftvid".to_string();
        ctx.format_long_name = "Bethesda Softworks VID".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        // Keep the sticky eof flag outside `self` so the tracked IO wrapper and
        // `&mut self` never alias.
        let mut eof = self.eof;
        let result = self.read_packet_impl(ctx, io, &mut eof);
        self.eof = eof;
        result
    }
}

impl BethsoftVidDemuxer {
    fn read_packet_impl(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        eof: &mut bool,
    ) -> Result<AVPacket, i32> {
        if self.is_finished || *eof {
            return Err(AVERROR_EOF);
        }
        let mut pb = EofTracked::new(io, eof);

        loop {
            let block_type = avio_r8(&mut pb) as u8;
            match block_type {
                block::PALETTE_BLOCK => {
                    if self.has_palette {
                        // av_log(AV_LOG_WARNING, "discarding unused palette")
                        self.has_palette = false;
                    }
                    read_exact(&mut pb, &mut self.palette)?;
                    self.has_palette = true;
                    // upstream recurses into vid_read_packet()
                    continue;
                }
                block::FIRST_AUDIO_BLOCK | block::AUDIO_BLOCK => {
                    if block_type == block::FIRST_AUDIO_BLOCK {
                        avio_rl16(&mut pb);
                        // soundblaster DAC used for sample rate
                        let dac = avio_r8(&mut pb) as i32;
                        self.sample_rate = 1_000_000i32.wrapping_div(256i32.wrapping_sub(dac));
                    }
                    if self.audio_index < 0 {
                        let st = ctx.new_stream();
                        self.audio_index = st.index;
                        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
                        st.codecpar.codec_id = AV_CODEC_ID_PCM_U8;
                        // av_channel_layout_default(&ch_layout, 1) = MONO;
                        // AV_CH_LAYOUT_MONO = AV_CH_FRONT_CENTER = 0x4.
                        st.codecpar.ch_layout = ChannelLayout::from_mask(0x4);
                        st.codecpar.bits_per_coded_sample = 8;
                        st.codecpar.sample_rate = self.sample_rate;
                        st.codecpar.bit_rate = i64::from(8i32.wrapping_mul(self.sample_rate));
                        st.start_time = 0;
                        st.time_base = set_pts_info(1, self.sample_rate);
                    }
                    let audio_length = avio_rl16(&mut pb) as i32;
                    let mut pkt = match av_get_packet(&mut pb, audio_length) {
                        Ok(pkt) => pkt,
                        Err(e) => return Err(e),
                    };
                    if pkt.size() as i32 != audio_length {
                        // "incomplete audio block" - C falls through to
                        // AVERROR_INVALIDDATA for a non-negative short read.
                        return Err(AVERROR_INVALIDDATA);
                    }
                    pkt.stream_index = self.audio_index;
                    pkt.duration = i64::from(audio_length);
                    pkt.flags |= pkt_flag::KEY;
                    return Ok(pkt);
                }
                block::VIDEO_P_FRAME | block::VIDEO_YOFF_P_FRAME | block::VIDEO_I_FRAME => {
                    return self.read_frame(ctx, &mut pb, block_type);
                }
                block::EOF_BLOCK => {
                    // "reached terminating character but not all frames read"
                    self.is_finished = true;
                    return Err(AVERROR_INVALIDDATA);
                }
                _ => {
                    return Err(AVERROR_INVALIDDATA);
                }
            }
        }
    }
}
