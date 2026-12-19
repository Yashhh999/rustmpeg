//! Sierra VMD demuxer - port of `libavformat/sierravmd.c` (`ff_vmd_demuxer`,
//! FFmpeg release/9.1).
//!
//! Header layout (all little endian, `VMD_HEADER_SIZE` = 0x330 bytes):
//!
//! ```text
//! 0    u16  header chunk size - 2
//! 6    u16  number of index blocks
//! 12   u16  width           14  u16  height
//! 18   u16  frames per index block
//! 24.. 'iv3' marks Indeo 3 video
//! 804  u16  sample rate     806  u16  block align (bit 15 = 16-bit)
//! 808  u16  sound buffers   811  u8   channel flags
//! 812  u32  offset of the frame table
//! ```
//!
//! The frame table has `frame_count` 6-byte entries (last 4 bytes = payload
//! offset); each entry is followed by `frames_per_block` 16-byte frame
//! records (type, size, payload). Audio and video frames are collected into
//! one dispatch table, audio pts counted in sound buffers, video pts in
//! index-block number.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational, av_reduce};

use crate::westwood_vqa::channel_layout_default;

/// `VMD_HEADER_SIZE`.
pub const VMD_HEADER_SIZE: usize = 0x0330;
/// `BYTES_PER_FRAME_RECORD`.
pub const BYTES_PER_FRAME_RECORD: usize = 16;

/// `vmd_frame`.
#[derive(Debug, Clone, Default)]
pub struct VmdFrame {
    pub stream_index: i32,
    pub frame_size: u32,
    pub frame_offset: i64,
    pub pts: i64,
    pub frame_record: [u8; BYTES_PER_FRAME_RECORD],
}

/// `VmdDemuxContext`.
#[derive(Debug, Default)]
pub struct VmdDemuxer {
    video_stream_index: i32,
    audio_stream_index: i32,
    frame_count: u32,
    frames_per_block: u32,
    frame_table: Vec<VmdFrame>,
    current_frame: u32,
    is_indeo3: bool,
    sample_rate: i32,
    audio_sample_counter: i64,
    vmd_header: Vec<u8>,
}

impl VmdDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `vmd->vmd_header` (the 0x330 bytes read by `read_header`).
    #[must_use]
    pub fn header(&self) -> &[u8] {
        &self.vmd_header
    }

    /// Number of dispatch entries collected by `read_header`.
    #[must_use]
    pub fn frame_table(&self) -> &[VmdFrame] {
        &self.frame_table
    }
}

/// `vmd_probe`.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    if data.len() < 806 {
        return 0;
    }
    let rl16 = |off: usize| u32::from(data[off]) | (u32::from(data[off + 1]) << 8);
    if rl16(0) != (VMD_HEADER_SIZE - 2) as u32 {
        return 0;
    }
    let w = rl16(12) as i32;
    let h = rl16(14) as i32;
    let sample_rate = rl16(804) as i32;
    if (w == 0 || w > 2048 || h == 0 || h > 2048) && sample_rate != 22050 {
        return 0;
    }
    if w != 0 && h != 0 {
        for i in 28..28 + 3 * 256 {
            if data[i] > 0x3F {
                return 0;
            }
        }
    }
    // AVPROBE_SCORE_EXTENSION
    50
}

/// `ffio_read_size` (aviobuf.c, 9.1): fill or fail with INVALIDDATA.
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

/// `avpriv_set_pts_info`: keep the old time base when the reduction fails.
fn set_pts_info(current: AVRational, num: i64, den: i64) -> AVRational {
    let (n, d, _exact) = av_reduce(num, den, i64::from(i32::MAX));
    if n > 0 && d > 0 {
        AVRational::new(n, d)
    } else {
        current
    }
}

/// `AV_RL16` on a byte slice.
fn rl16(data: &[u8], off: usize) -> u32 {
    u32::from(data[off]) | (u32::from(data[off + 1]) << 8)
}

/// `AV_RL32` on a byte slice.
fn rl32(data: &[u8], off: usize) -> u32 {
    u32::from(data[off])
        | (u32::from(data[off + 1]) << 8)
        | (u32::from(data[off + 2]) << 16)
        | (u32::from(data[off + 3]) << 24)
}

impl InputFormat for VmdDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "vmd"
    }

    fn long_name(&self) -> &'static str {
        "Sierra VMD"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let _ = io.avio_seek(0, 0);
        let mut hdr = vec![0u8; VMD_HEADER_SIZE];
        ffio_read_size(io, &mut hdr)?;
        self.vmd_header = hdr;
        let h = &self.vmd_header;

        let width = rl16(h, 12) as i32;
        let height = rl16(h, 14) as i32;
        let mut have_video = false;
        if width != 0 && height != 0 {
            self.is_indeo3 = h[24] == b'i' && h[25] == b'v' && h[26] == b'3';
            let vst = ctx.new_stream();
            self.video_stream_index = vst.index;
            vst.time_base = set_pts_info(AVRational::new(0, 1), 1, 10);
            vst.pts_wrap_bits = 33;
            vst.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
            vst.codecpar.codec_id = if self.is_indeo3 {
                AV_CODEC_ID_INDEO3
            } else {
                AV_CODEC_ID_VMDVIDEO
            };
            vst.codecpar.codec_tag = 0;
            vst.codecpar.width = width;
            vst.codecpar.height = height;
            if self.is_indeo3 && vst.codecpar.width > 320 {
                vst.codecpar.width >>= 1;
                vst.codecpar.height >>= 1;
            }
            vst.codecpar.extradata.clone_from(&self.vmd_header);
            have_video = true;
        }

        // If sample rate is 0, assume no audio.
        self.sample_rate = rl16(h, 804) as i32;
        let mut have_audio = false;
        if self.sample_rate != 0 {
            let st = ctx.new_stream();
            self.audio_stream_index = st.index;
            st.start_time = 0;
            st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
            st.codecpar.codec_id = AV_CODEC_ID_VMDAUDIO;
            st.codecpar.codec_tag = 0;
            st.codecpar.sample_rate = self.sample_rate;
            st.codecpar.block_align = rl16(h, 806) as i32;
            if st.codecpar.block_align & 0x8000 != 0 {
                st.codecpar.bits_per_coded_sample = 16;
                st.codecpar.block_align = -(st.codecpar.block_align - 0x10000);
            } else {
                st.codecpar.bits_per_coded_sample = 8;
            }
            let channels;
            if h[811] & 0x80 != 0 {
                channels = 2;
            } else if h[811] & 0x2 != 0 {
                // Shivers 2 stereo audio: frame length is for one channel.
                channels = 2;
                st.codecpar.block_align <<= 1;
            } else {
                channels = 1;
            }
            st.codecpar.ch_layout = channel_layout_default(channels);
            st.codecpar.bit_rate = i64::from(
                st.codecpar
                    .sample_rate
                    .wrapping_mul(st.codecpar.bits_per_coded_sample)
                    .wrapping_mul(channels),
            );

            // Calculate pts.
            let num = st.codecpar.block_align;
            let den = st.codecpar.sample_rate.wrapping_mul(channels);
            let (num, den, _exact) =
                av_reduce(i64::from(num), i64::from(den), i64::from((1u32 << 31) - 1));
            let tb = set_pts_info(st.time_base, i64::from(num), i64::from(den));
            st.time_base = tb;
            st.pts_wrap_bits = 33;
            if have_video {
                let vidx = self.video_stream_index as usize;
                let vst = &mut ctx.streams[vidx];
                let tb = set_pts_info(vst.time_base, i64::from(num), i64::from(den));
                vst.time_base = tb;
            }
            have_audio = true;
        }
        if !have_video && !have_audio {
            return Err(AVERROR_INVALIDDATA);
        }

        let toc_offset = rl32(h, 812);
        self.frame_count = rl16(h, 6);
        self.frames_per_block = rl16(h, 18);
        io.avio_seek(i64::from(toc_offset), 0)?;

        let sound_buffers = rl16(h, 808) as usize;
        let raw_frame_table_size = self.frame_count as usize * 6;
        // Upstream allocates both tables before reading the raw one.
        let entries = self.frame_count as usize * self.frames_per_block as usize + sound_buffers;
        let mut frame_table: Vec<VmdFrame> = Vec::new();
        if frame_table.try_reserve_exact(entries).is_err() {
            return Err(-12); // AVERROR(ENOMEM)
        }
        let mut raw_frame_table = vec![0u8; raw_frame_table_size];
        ffio_read_size(io, &mut raw_frame_table)?;

        let mut total_frames: u32 = 0;
        let mut current_audio_pts: i64 = 0;
        for i in 0..self.frame_count {
            let mut current_offset = i64::from(rl32(&raw_frame_table, 6 * i as usize + 2));
            for _j in 0..self.frames_per_block {
                let mut chunk = [0u8; BYTES_PER_FRAME_RECORD];
                let ret = match io.avio_read(&mut chunk) {
                    Ok(n) => n as i32,
                    Err(e) => e,
                };
                if ret != BYTES_PER_FRAME_RECORD as i32 {
                    // "Failed to read frame record"
                    return Err(if ret < 0 { ret } else { AVERROR_INVALIDDATA });
                }
                let frame_type = chunk[0];
                let size = rl32(&chunk, 2);
                if size > i32::MAX as u32 / 2 {
                    // "Invalid frame size"
                    return Err(AVERROR_INVALIDDATA);
                }
                if size == 0 && frame_type != 1 {
                    continue;
                }
                match frame_type {
                    1 => {
                        // Audio chunk.
                        if have_audio {
                            frame_table.push(VmdFrame {
                                frame_offset: current_offset,
                                stream_index: self.audio_stream_index,
                                frame_size: size,
                                frame_record: chunk,
                                pts: current_audio_pts,
                            });
                            total_frames += 1;
                            if current_audio_pts == 0 {
                                current_audio_pts += sound_buffers as i64 - 1;
                            } else {
                                current_audio_pts += 1;
                            }
                        }
                    }
                    2 => {
                        // Video chunk.
                        if have_video {
                            frame_table.push(VmdFrame {
                                frame_offset: current_offset,
                                stream_index: self.video_stream_index,
                                frame_size: size,
                                frame_record: chunk,
                                pts: i64::from(i),
                            });
                            total_frames += 1;
                        }
                    }
                    _ => {}
                }
                current_offset += i64::from(size);
            }
        }

        self.current_frame = 0;
        self.frame_count = total_frames;
        self.frame_table = frame_table;
        self.audio_sample_counter = 0;

        ctx.format_name = "vmd".to_string();
        ctx.format_long_name = "Sierra VMD".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        if self.current_frame >= self.frame_count {
            return Err(AVERROR_EOF);
        }
        let frame = self.frame_table[self.current_frame as usize].clone();
        // Position the stream (will probably be there already).
        let _ = io.avio_seek(frame.frame_offset, 0);

        if crate::pcm::ffio_limit(io, frame.frame_size as i32) != frame.frame_size as i32 {
            return Err(AVERROR_INVALIDDATA);
        }
        let record_size = if self.is_indeo3 && frame.frame_record[0] == 0x02 {
            0
        } else {
            BYTES_PER_FRAME_RECORD
        };
        let pos = io.avio_tell();
        let mut payload = vec![0u8; frame.frame_size as usize];
        ffio_read_size(io, &mut payload)?;

        let mut data = Vec::with_capacity(record_size + payload.len());
        data.extend_from_slice(&frame.frame_record[..record_size]);
        data.extend_from_slice(&payload);
        let mut pkt = AVPacket::new(&data);
        pkt.pos = pos;
        pkt.stream_index = frame.stream_index;
        pkt.pts = frame.pts;

        self.current_frame += 1;
        Ok(pkt)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_checks_header_size_and_geometry() {
        let mut data = vec![0u8; 806];
        data[0] = 0x2E;
        data[1] = 0x03; // 0x330 - 2
        // no geometry, no 22050 rate
        assert_eq!(probe_bytes(&data), 0);
        data[12] = 10; // width
        data[14] = 10; // height
        assert_eq!(probe_bytes(&data), 50);
        data[28] = 0x40; // palette entry above 6 bits
        assert_eq!(probe_bytes(&data), 0);
        data[28] = 0x3F;
        assert_eq!(probe_bytes(&data), 50);
        // bad geometry but 22050 Hz passes
        data[12] = 0;
        data[804] = 0x22;
        data[805] = 0x56; // 22050
        assert_eq!(probe_bytes(&data), 50);
        assert_eq!(probe_bytes(&data[..805]), 0);
    }
}
