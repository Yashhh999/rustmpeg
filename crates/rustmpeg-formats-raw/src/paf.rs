//! Packed Animation File demuxer - port of `libavformat/paf.c`
//! (`ff_paf_demuxer`, FFmpeg release/9.1).
//!
//! Header: 132 bytes of magic (`Packed Animation File V1.0\n...`), then
//! frame count, frame duration in ms, width/height, a skipped word and the
//! block-table geometry (`buffer_size`, `preload_count`, `frame_blks`,
//! `start_offset`, `max_video_blks`, `max_audio_blks`).
//!
//! At `buffer_size` three tables follow, each padded to a 512-entry
//! boundary: per-frame block counts, per-frame video offsets and per-block
//! offsets (bit 31 = audio block). Blocks are `buffer_size` bytes; the
//! video packet of a frame is everything from its offset to the end of the
//! video buffer, and audio is emitted from a temporary buffer once the
//! second-to-last audio block was filled.
//!
//! There is no PAF muxer in FFmpeg 9.1, so fixtures are crafted from the
//! header logic and checked against ffprobe 9.1.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::ChannelLayout;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational, av_reduce};

use crate::avio_ext::{EofTracked, avio_rl32, avio_skip};

/// `MAGIC` from paf.c (`\x0a` is a literal newline, `\x1a` a literal SUB).
const MAGIC: &[u8] = b"Packed Animation File V1.0\n(c) 1992-96 Amazing Studio\x0a\x1a";

/// `PAF_SOUND_SAMPLES` (libavcodec/paf.h).
const PAF_SOUND_SAMPLES: i32 = 2205;
/// `PAF_SOUND_FRAME_SIZE` = (256 + PAF_SOUND_SAMPLES) * 2.
const PAF_SOUND_FRAME_SIZE: i32 = (256 + PAF_SOUND_SAMPLES) * 2;

/// `avpriv_set_pts_info`: reduce the rational, keep 0/1 when invalid.
fn set_pts_info(num: i32, den: i32) -> AVRational {
    let (n, d, _exact) = av_reduce(i64::from(num), i64::from(den), i64::from(i32::MAX));
    if n > 0 && d > 0 {
        AVRational::new(n, d)
    } else {
        AVRational::new(0, 1)
    }
}

/// `read_probe`: the 132-byte magic.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    if data.len() >= MAGIC.len() && &data[..MAGIC.len()] == MAGIC {
        100
    } else {
        0
    }
}

/// Packed Animation File demuxer (`ff_paf_demuxer`).
#[derive(Debug, Default)]
pub struct PafDemuxer {
    buffer_size: u32,
    frame_blks: u32,
    nb_frames: u32,
    start_offset: u32,
    preload_count: u32,
    max_video_blks: u32,
    max_audio_blks: u32,

    current_frame: u32,
    current_frame_block: u32,

    blocks_count_table: Vec<u32>,
    frames_offset_table: Vec<u32>,
    blocks_offset_table: Vec<u32>,

    video_frame: Vec<u8>,
    video_size: i32,
    audio_frame: Vec<u8>,
    temp_audio_frame: Vec<u8>,
    audio_size: i32,

    got_audio: bool,
    eof: bool,
}

impl PafDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `read_table`: `count` little-endian u32 entries, then padding to a
    /// 512-entry boundary; EOF before an entry is invalid data.
    fn read_table(io: &mut dyn AvioRead, table: &mut Vec<u32>, count: u32) -> Result<(), i32> {
        table.clear();
        for _ in 0..count {
            if io.avio_eof() {
                return Err(AVERROR_INVALIDDATA);
            }
            table.push(avio_rl32(io));
        }
        avio_skip(io, 4 * (i64::from(align512(count) - count)));
        Ok(())
    }
}

/// `FFALIGN(x, 512)` for a non-negative count.
fn align512(x: u32) -> u32 {
    x.wrapping_add(511) & !511
}

impl InputFormat for PafDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "paf"
    }

    fn long_name(&self) -> &'static str {
        "Amazing Studio Packed Animation File"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let mut eof = false;
        let mut io = EofTracked::new(io, &mut eof);

        avio_skip(&mut io, 132);

        let vst = ctx.new_stream();
        vst.start_time = 0;
        let nb_frames = avio_rl32(&mut io);
        vst.nb_frames = i64::from(nb_frames);
        vst.duration = i64::from(nb_frames);
        self.nb_frames = nb_frames;
        let frame_ms = avio_rl32(&mut io) as i32;
        if frame_ms < 1 {
            return Err(AVERROR_INVALIDDATA);
        }
        vst.codecpar.width = avio_rl32(&mut io) as i32;
        vst.codecpar.height = avio_rl32(&mut io) as i32;
        avio_skip(&mut io, 4);

        vst.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        vst.codecpar.codec_tag = 0;
        vst.codecpar.codec_id = AV_CODEC_ID_PAF_VIDEO;
        vst.time_base = set_pts_info(frame_ms, 1000);

        let ast = ctx.new_stream();
        ast.start_time = 0;
        ast.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        ast.codecpar.codec_tag = 0;
        ast.codecpar.codec_id = AV_CODEC_ID_PAF_AUDIO;
        ast.codecpar.ch_layout = ChannelLayout::from_mask(0x3); // STEREO
        ast.codecpar.sample_rate = 22050;
        ast.time_base = set_pts_info(1, 22050);

        self.buffer_size = avio_rl32(&mut io);
        self.preload_count = avio_rl32(&mut io);
        self.frame_blks = avio_rl32(&mut io);
        self.start_offset = avio_rl32(&mut io);
        self.max_video_blks = avio_rl32(&mut io);
        self.max_audio_blks = avio_rl32(&mut io);

        if io.avio_eof() {
            return Err(AVERROR_INVALIDDATA);
        }

        if self.buffer_size < 175
            || self.max_audio_blks < 2
            || self.max_video_blks < 1
            || self.frame_blks < 1
            || self.nb_frames < 1
            || self.preload_count < 1
            || self.buffer_size > 2048
            || self.max_video_blks > 2048
            || self.max_audio_blks > 2048
            || self.nb_frames > i32::MAX as u32 / 4
            || self.frame_blks > i32::MAX as u32 / 4
        {
            return Err(AVERROR_INVALIDDATA);
        }

        self.video_size = (self.max_video_blks * self.buffer_size) as i32;
        self.video_frame = vec![0u8; self.video_size as usize];

        self.audio_size = (self.max_audio_blks * self.buffer_size) as i32;
        self.audio_frame = vec![0u8; self.audio_size as usize];
        self.temp_audio_frame = vec![0u8; self.audio_size as usize];

        // avio_seek return ignored upstream.
        let _ = io.avio_seek(i64::from(self.buffer_size), 0);

        let nb_frames = self.nb_frames;
        let frame_blks = self.frame_blks;
        Self::read_table(&mut io, &mut self.blocks_count_table, nb_frames)?;
        Self::read_table(&mut io, &mut self.frames_offset_table, nb_frames)?;
        Self::read_table(&mut io, &mut self.blocks_offset_table, frame_blks)?;

        self.got_audio = false;
        self.current_frame = 0;
        self.current_frame_block = 0;

        let _ = io.avio_seek(i64::from(self.start_offset), 0);

        self.eof = eof;
        ctx.format_name = "paf".to_string();
        ctx.format_long_name = "Amazing Studio Packed Animation File".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        if self.current_frame >= self.nb_frames {
            return Err(AVERROR_EOF);
        }

        let mut eof = self.eof;
        let mut io = EofTracked::new(io, &mut eof);
        let result = self.read_packet_inner(&mut io);
        self.eof = eof;
        result
    }
}

impl PafDemuxer {
    fn read_packet_inner(&mut self, io: &mut dyn AvioRead) -> Result<AVPacket, i32> {
        if io.avio_eof() {
            return Err(AVERROR_EOF);
        }

        if self.got_audio {
            let mut pkt = AVPacket::new(&self.temp_audio_frame);
            pkt.duration =
                i64::from(PAF_SOUND_SAMPLES) * i64::from(self.audio_size / PAF_SOUND_FRAME_SIZE);
            pkt.flags |= rustmpeg_util::pkt_flag::KEY;
            pkt.stream_index = 1;
            self.got_audio = false;
            return Ok(pkt);
        }

        let count = if self.current_frame == 0 {
            self.preload_count
        } else {
            self.blocks_count_table[(self.current_frame - 1) as usize]
        };
        for _ in 0..count {
            if self.current_frame_block >= self.frame_blks {
                return Err(AVERROR_INVALIDDATA);
            }

            let entry = self.blocks_offset_table[self.current_frame_block as usize];
            let offset = entry & !(1 << 31);
            let bs = self.buffer_size as usize;
            if entry & (1 << 31) != 0 {
                if offset > (self.audio_size as u32).wrapping_sub(self.buffer_size) {
                    return Err(AVERROR_INVALIDDATA);
                }
                let start = offset as usize;
                let _ = io.avio_read(&mut self.audio_frame[start..start + bs]);
                if offset == (self.max_audio_blks - 2) * self.buffer_size {
                    self.temp_audio_frame.copy_from_slice(&self.audio_frame);
                    self.got_audio = true;
                }
            } else {
                if offset > (self.video_size as u32).wrapping_sub(self.buffer_size) {
                    return Err(AVERROR_INVALIDDATA);
                }
                let start = offset as usize;
                let _ = io.avio_read(&mut self.video_frame[start..start + bs]);
            }
            self.current_frame_block += 1;
        }

        let frame_offset = self.frames_offset_table[self.current_frame as usize];
        if frame_offset >= self.video_size as u32 {
            return Err(AVERROR_INVALIDDATA);
        }

        let size = (self.video_size as u32 - frame_offset) as usize;

        let mut pkt = AVPacket::new(&self.video_frame[frame_offset as usize..][..size]);
        pkt.stream_index = 0;
        pkt.duration = 1;
        if pkt.data()[0] & 0x20 != 0 {
            pkt.flags |= rustmpeg_util::pkt_flag::KEY;
        }
        self.current_frame += 1;

        Ok(pkt)
    }
}
