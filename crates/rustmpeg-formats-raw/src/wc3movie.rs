//! Wing Commander III movie (.mve) demuxer - port of
//! `libavformat/wc3movie.c` (`ff_wc3_demuxer`, FFmpeg release/9.1).
//!
//! IFF-style `FORM....MOVE` container. The header walks chunks until the
//! first `BRCH`:
//!
//! * `BNAM` - title metadata;
//! * `SIZE` - video width/height (defaults 320x165);
//! * `PALT` - palette bytes appended to the video packet buffer;
//! * `SOND`/`INDX` - skipped;
//! * `_PC_` - 12 bytes skipped regardless of the chunk size.
//!
//! Two streams are created: XAN_WC3 video and mono 16-bit PCM audio at
//! 22050 Hz, both with time base 1/15. In the data section `VGA ` chunks are
//! emitted as video packets (including the 8-byte chunk header), `AUDI`
//! chunks as audio packets with an increasing pts, `SHOT`/`PALT` palettes are
//! accumulated into the next video packet and `TEXT` subtitles are consumed.
//!
//! There is no WC3 muxer in FFmpeg 9.1, so fixtures are crafted from the
//! chunk logic and checked against ffprobe 9.1.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::ChannelLayout;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::opt::av_dict_set;
use rustmpeg_util::{AVERROR_INVALIDDATA, AVPacket, AVRational, av_reduce};

use crate::avio_ext::{EofTracked, avio_rb32, avio_rl32, avio_skip};
use crate::pcm::{av_append_packet, av_get_packet};

const FORM_TAG: u32 = u32::from_le_bytes(*b"FORM");
const MOVE_TAG: u32 = u32::from_le_bytes(*b"MOVE");
const PC__TAG: u32 = u32::from_le_bytes(*b"_PC_");
const SOND_TAG: u32 = u32::from_le_bytes(*b"SOND");
const BNAM_TAG: u32 = u32::from_le_bytes(*b"BNAM");
const SIZE_TAG: u32 = u32::from_le_bytes(*b"SIZE");
const PALT_TAG: u32 = u32::from_le_bytes(*b"PALT");
const INDX_TAG: u32 = u32::from_le_bytes(*b"INDX");
const BRCH_TAG: u32 = u32::from_le_bytes(*b"BRCH");
const SHOT_TAG: u32 = u32::from_le_bytes(*b"SHOT");
const VGA__TAG: u32 = u32::from_le_bytes(*b"VGA ");
const TEXT_TAG: u32 = u32::from_le_bytes(*b"TEXT");
const AUDI_TAG: u32 = u32::from_le_bytes(*b"AUDI");

const WC3_DEFAULT_WIDTH: i32 = 320;
const WC3_DEFAULT_HEIGHT: i32 = 165;
const WC3_SAMPLE_RATE: i32 = 22050;
const WC3_AUDIO_BITS: i32 = 16;
const WC3_FRAME_FPS: i32 = 15;
const PALETTE_SIZE: usize = 256 * 3;

/// `ffio_read_size` (aviobuf.c): read exactly `buf.len()` bytes, else the
/// error (`AVERROR_INVALIDDATA` on a short read/EOF).
fn ffio_read_size(io: &mut dyn AvioRead, buf: &mut [u8]) -> Result<(), i32> {
    let mut filled = 0usize;
    while filled < buf.len() {
        match io.avio_read(&mut buf[filled..]) {
            Ok(0) => return Err(AVERROR_INVALIDDATA),
            Ok(n) => filled += n,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

/// `avpriv_set_pts_info`: reduce the rational, keep 0/1 when invalid.
fn set_pts_info(num: i32, den: i32) -> AVRational {
    let (n, d, _exact) = av_reduce(i64::from(num), i64::from(den), i64::from(i32::MAX));
    if n > 0 && d > 0 {
        AVRational::new(n, d)
    } else {
        AVRational::new(0, 1)
    }
}

/// `wc3_probe`: `FORM` at 0 and `MOVE` at 8.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    if data.len() < 12 {
        return 0;
    }
    if u32::from_le_bytes([data[0], data[1], data[2], data[3]]) != FORM_TAG
        || u32::from_le_bytes([data[8], data[9], data[10], data[11]]) != MOVE_TAG
    {
        return 0;
    }
    100
}

/// Wing Commander III movie demuxer (`ff_wc3_demuxer`).
#[derive(Debug)]
pub struct Wc3Demuxer {
    width: i32,
    height: i32,
    pts: i64,
    video_stream_index: i32,
    audio_stream_index: i32,
    /// `Wc3DemuxContext.vpkt`: accumulated palette/shot bytes.
    vpkt: AVPacket,
    eof: bool,
}

impl Wc3Demuxer {
    #[must_use]
    pub fn new() -> Self {
        Self {
            width: WC3_DEFAULT_WIDTH,
            height: WC3_DEFAULT_HEIGHT,
            pts: 0,
            video_stream_index: 0,
            audio_stream_index: 0,
            vpkt: AVPacket::default(),
            eof: false,
        }
    }
}

impl Default for Wc3Demuxer {
    fn default() -> Self {
        Self::new()
    }
}

impl InputFormat for Wc3Demuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "wc3movie"
    }

    fn long_name(&self) -> &'static str {
        "Wing Commander III movie"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        self.width = WC3_DEFAULT_WIDTH;
        self.height = WC3_DEFAULT_HEIGHT;
        self.pts = 0;
        self.video_stream_index = 0;
        self.audio_stream_index = 0;
        self.vpkt = AVPacket::default();
        self.eof = false;

        {
            let mut eof = self.eof;
            let mut io = EofTracked::new(io, &mut eof);

            avio_skip(&mut io, 12);

            let mut fourcc_tag = avio_rl32(&mut io);
            let mut size = (avio_rb32(&mut io).wrapping_add(1)) & !1;

            'chunks: loop {
                match fourcc_tag {
                    SOND_TAG | INDX_TAG => avio_skip(&mut io, i64::from(size)),
                    PC__TAG => avio_skip(&mut io, 12),
                    BNAM_TAG => {
                        // av_malloc(size + 1): report ENOMEM instead of aborting.
                        let mut buffer = Vec::new();
                        if buffer.try_reserve_exact(size as usize).is_err() {
                            return Err(-12);
                        }
                        buffer.resize(size as usize, 0u8);
                        ffio_read_size(&mut io, &mut buffer)?;
                        let end = buffer.iter().position(|&b| b == 0).unwrap_or(buffer.len());
                        let title = String::from_utf8_lossy(&buffer[..end]).into_owned();
                        av_dict_set(&mut ctx.metadata, Some("title"), Some(&title), 0);
                    }
                    SIZE_TAG => {
                        self.width = avio_rl32(&mut io) as i32;
                        self.height = avio_rl32(&mut io) as i32;
                    }
                    PALT_TAG => {
                        io.avio_seek(-8, 1)?;
                        let _ = av_append_packet(&mut io, &mut self.vpkt, 8 + PALETTE_SIZE as i32);
                    }
                    _ => return Err(AVERROR_INVALIDDATA),
                }

                fourcc_tag = avio_rl32(&mut io);
                size = (avio_rb32(&mut io).wrapping_add(1)) & !1;
                if io.avio_eof() {
                    return Err(AVERROR_INVALIDDATA);
                }
                if fourcc_tag == BRCH_TAG {
                    break 'chunks;
                }
            }
            self.eof = eof;
        }

        let st = ctx.new_stream();
        st.time_base = set_pts_info(1, WC3_FRAME_FPS);
        st.pts_wrap_bits = 33;
        self.video_stream_index = st.index;
        st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        st.codecpar.codec_id = AV_CODEC_ID_XAN_WC3;
        st.codecpar.codec_tag = 0;
        st.codecpar.width = self.width;
        st.codecpar.height = self.height;

        let st = ctx.new_stream();
        st.time_base = set_pts_info(1, WC3_FRAME_FPS);
        st.pts_wrap_bits = 33;
        self.audio_stream_index = st.index;
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.codec_id = AV_CODEC_ID_PCM_S16LE;
        st.codecpar.codec_tag = 1;
        st.codecpar.ch_layout = ChannelLayout::from_mask(0x4); // MONO
        st.codecpar.bits_per_coded_sample = WC3_AUDIO_BITS;
        st.codecpar.sample_rate = WC3_SAMPLE_RATE;
        st.codecpar.bit_rate = i64::from(st.codecpar.ch_layout.nb_channels)
            * i64::from(st.codecpar.sample_rate)
            * i64::from(st.codecpar.bits_per_coded_sample);
        // Upstream multiplies by the channel count, not by bits/8.
        st.codecpar.block_align = WC3_AUDIO_BITS * st.codecpar.ch_layout.nb_channels;

        ctx.format_name = "wc3movie".to_string();
        ctx.format_long_name = "Wing Commander III movie".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let mut eof = self.eof;
        let mut io = EofTracked::new(io, &mut eof);
        let result = 'chunks: loop {
            let fourcc_tag = avio_rl32(&mut io);
            let size = (avio_rb32(&mut io).wrapping_add(1)) & !1;
            if io.avio_eof() {
                break Err(AVERROR_INVALIDDATA);
            }

            match fourcc_tag {
                BRCH_TAG => {}
                SHOT_TAG => {
                    io.avio_seek(-8, 1)?;
                    let _ = av_append_packet(&mut io, &mut self.vpkt, 8 + 4);
                }
                VGA__TAG => {
                    io.avio_seek(-8, 1)?;
                    let mut ret = av_append_packet(&mut io, &mut self.vpkt, 8 + size as i32);
                    if self.vpkt.size() > 0 {
                        ret = Ok(0);
                    }
                    let mut pkt = std::mem::take(&mut self.vpkt);
                    pkt.stream_index = self.video_stream_index;
                    pkt.pts = self.pts;
                    break 'chunks match ret {
                        Ok(_) => Ok(pkt),
                        Err(e) => Err(e),
                    };
                }
                TEXT_TAG => {
                    if size as usize > 1024 {
                        // ret = AVERROR_INVALIDDATA; the C loop keeps going.
                    } else {
                        let mut text = vec![0u8; size as usize];
                        if ffio_read_size(&mut io, &mut text).is_ok() {
                            let size = text.len() as i64;
                            let mut i: i64 = 0;
                            for _ in 0..3 {
                                if i >= size
                                    || av_strnlen(
                                        &text[(i + 1) as usize..],
                                        (size - i - 1) as usize,
                                    ) >= (size - i - 1) as usize
                                {
                                    break 'chunks Err(AVERROR_INVALIDDATA);
                                }
                                i += i64::from(text[i as usize]) + 1;
                            }
                        }
                    }
                }
                AUDI_TAG => {
                    // The C code assigns the packet fields and bumps pts even
                    // when av_get_packet fails, then returns the error.
                    let pts = self.pts;
                    let ret = av_get_packet(&mut io, size as i32);
                    self.pts += 1;
                    match ret {
                        Ok(mut pkt) => {
                            pkt.stream_index = self.audio_stream_index;
                            pkt.pts = pts;
                            break 'chunks Ok(pkt);
                        }
                        Err(e) => break 'chunks Err(e),
                    }
                }
                _ => break 'chunks Err(AVERROR_INVALIDDATA),
            }
        };
        self.eof = eof;
        result
    }
}

/// `av_strnlen` (avstring.c): length of `s` up to `max` bytes or the first NUL.
fn av_strnlen(s: &[u8], max: usize) -> usize {
    let end = s.len().min(max);
    s[..end].iter().position(|&b| b == 0).unwrap_or(end)
}
