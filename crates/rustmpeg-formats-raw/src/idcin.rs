//! id Quake II CIN demuxer - port of `libavformat/idcin.c`
//! (`ff_idcin_demuxer`, FFmpeg release/9.1).
//!
//! CIN has no magic; the 20-byte header is validated probabilistically by the
//! probe:
//!
//! ```text
//! u32le width, u32le height,
//! u32le sample rate (0 = no audio), u32le bytes per sample, u32le channels
//! u8    huffman table[64 * 1024]
//! ```
//!
//! Each video chunk is `u32le command` (`1` = palette follows, `2` = invalid,
//! anything else = plain frame), an optional 768-byte palette, then
//! `u32le chunk_size`, `u32le decoded size` and `chunk_size - 4` payload
//! bytes. With audio present, an audio chunk follows every video chunk,
//! alternating between `audio_chunk_size1` and `audio_chunk_size2` to average
//! the 14 fps frame duration exactly.
//!
//! There is no CIN muxer in FFmpeg 9.1, so fixtures are crafted from the
//! header logic and checked against ffprobe 9.1.

use rustmpeg_codec_core::avcodec::av_image_check_size2;
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avformat::avpriv_set_pts_info;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{AV_PIX_FMT_NONE, AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, pkt_flag};

use crate::avio_ext::EofTracked;
use crate::avio_ext::{avio_rl32, avio_skip};
use crate::pcm::av_get_packet;
use crate::xmd::channel_layout_default;

/// `HUFFMAN_TABLE_SIZE` (64 * 1024).
const HUFFMAN_TABLE_SIZE: i32 = 64 * 1024;
/// `IDCIN_FPS`.
const IDCIN_FPS: u32 = 14;
/// `AV_PKT_DATA_PALETTE` (first member of the AVPacketSideDataType enum).
const AV_PKT_DATA_PALETTE: i32 = 0;
/// `AVPALETTE_SIZE` (256 entries of 4 bytes).
const AVPALETTE_SIZE: usize = 1024;

/// Palette scaling from `idcin_read_packet`: 6-bit VGA DAC values are shifted
/// left by two bits (with bit replication) unless any component exceeds 63.
fn scale_palette(palette_buffer: &[u8; 768]) -> [u32; 256] {
    let mut palette_scale = 2;
    for &v in palette_buffer {
        if v > 63 {
            palette_scale = 0;
            break;
        }
    }

    let mut palette = [0u32; 256];
    for i in 0..256 {
        let r = (u32::from(palette_buffer[i * 3]) << palette_scale) as u8;
        let g = (u32::from(palette_buffer[i * 3 + 1]) << palette_scale) as u8;
        let b = (u32::from(palette_buffer[i * 3 + 2]) << palette_scale) as u8;
        palette[i] = (0xFFu32 << 24) | (u32::from(r) << 16) | (u32::from(g) << 8) | u32::from(b);
        if palette_scale == 2 {
            palette[i] |= (palette[i] >> 6) & 0x30303;
        }
    }
    palette
}

/// `ffio_read_size` (libavformat/aviobuf.c).
fn ffio_read_size(io: &mut dyn AvioRead, buf: &mut [u8]) -> Result<(), i32> {
    let mut read = 0usize;
    while read < buf.len() {
        match io.avio_read(&mut buf[read..]) {
            Ok(0) => return Err(AVERROR_INVALIDDATA),
            Ok(n) => read += n,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

/// `idcin_probe`: sanity checks on the five header words plus the first
/// chunk header past the Huffman tables.
///
/// The C probe buffer is zero-padded, so reads past `data` see 0.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let b = |i: usize| data.get(i).copied().unwrap_or(0);
    let rl32 = |i: usize| u32::from_le_bytes([b(i), b(i + 1), b(i + 2), b(i + 3)]);

    if data.len() < 20 + HUFFMAN_TABLE_SIZE as usize + 12 {
        return 0;
    }

    let w = rl32(0);
    if w == 0 || w > 1024 {
        return 0;
    }
    let h = rl32(4);
    if h == 0 || h > 1024 {
        return 0;
    }
    let sample_rate = rl32(8);
    if sample_rate != 0 && !(8000..=48000).contains(&sample_rate) {
        return 0;
    }
    let number = rl32(12);
    if number > 2 || (sample_rate != 0 && number == 0) {
        return 0;
    }
    let number = rl32(16);
    if number > 2 || (sample_rate != 0 && number == 0) {
        return 0;
    }

    let mut i = 20 + HUFFMAN_TABLE_SIZE as usize;
    if rl32(i) == 1 {
        i += 768;
    }

    if i + 12 > data.len() || rl32(i + 8) != (w.wrapping_mul(h)) {
        return 1;
    }

    // return half certainty since this check is a bit sketchy
    50 // AVPROBE_SCORE_EXTENSION
}

/// id CIN demuxer (`ff_idcin_demuxer`).
#[derive(Debug, Default)]
pub struct IdcinDemuxer {
    video_stream_index: i32,
    audio_stream_index: i32,
    audio_chunk_size1: i32,
    audio_chunk_size2: i32,
    block_align: i32,
    current_audio_chunk: i32,
    next_chunk_is_video: i32,
    audio_present: i32,
    first_pkt_pos: i64,
    /// Sticky `AVIOContext.eof_reached`.
    eof: bool,
}

impl IdcinDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl InputFormat for IdcinDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "idcin"
    }

    fn long_name(&self) -> &'static str {
        "id Cinematic"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let mut tracked = EofTracked::new(io, &mut self.eof);

        // get the 5 header parameters
        let width = avio_rl32(&mut tracked);
        let height = avio_rl32(&mut tracked);
        let sample_rate = avio_rl32(&mut tracked);
        let bytes_per_sample = avio_rl32(&mut tracked);
        let channels = avio_rl32(&mut tracked);

        if tracked.avio_eof() {
            return Err(AVERROR_EOF);
        }

        if av_image_check_size2(width, height, i64::MAX, AV_PIX_FMT_NONE) < 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        if sample_rate > 0 {
            if sample_rate < 14 || sample_rate > i32::MAX as u32 {
                return Err(AVERROR_INVALIDDATA);
            }
            if !(1..=2).contains(&bytes_per_sample) {
                return Err(AVERROR_INVALIDDATA);
            }
            if !(1..=2).contains(&channels) {
                return Err(AVERROR_INVALIDDATA);
            }
            self.audio_present = 1;
        } else {
            // if sample rate is 0, assume no audio
            self.audio_present = 0;
        }

        {
            let st = ctx.new_stream();
            avpriv_set_pts_info(st, 33, 1, IDCIN_FPS);
            st.start_time = 0;
            self.video_stream_index = st.index;
            st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
            st.codecpar.codec_id = AV_CODEC_ID_IDCIN;
            st.codecpar.codec_tag = 0; // no fourcc
            st.codecpar.width = width as i32;
            st.codecpar.height = height as i32;

            // load up the Huffman tables into extradata
            let mut extradata = vec![0u8; HUFFMAN_TABLE_SIZE as usize];
            ffio_read_size(&mut tracked, &mut extradata)?;
            st.codecpar.extradata = extradata;
        }

        if self.audio_present != 0 {
            let st = ctx.new_stream();
            avpriv_set_pts_info(st, 63, 1, sample_rate);
            st.start_time = 0;
            self.audio_stream_index = st.index;
            st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
            st.codecpar.codec_tag = 1;
            st.codecpar.ch_layout = channel_layout_default(channels as i32);
            st.codecpar.sample_rate = sample_rate as i32;
            st.codecpar.bits_per_coded_sample = (bytes_per_sample as i32) * 8;
            // C computes this in unsigned 32-bit arithmetic.
            st.codecpar.bit_rate = i64::from(
                sample_rate
                    .wrapping_mul(bytes_per_sample)
                    .wrapping_mul(8)
                    .wrapping_mul(channels),
            );
            self.block_align = (bytes_per_sample * channels) as i32;
            st.codecpar.block_align = self.block_align;
            if bytes_per_sample == 1 {
                st.codecpar.codec_id = AV_CODEC_ID_PCM_U8;
            } else {
                st.codecpar.codec_id = AV_CODEC_ID_PCM_S16LE;
            }

            if sample_rate % 14 != 0 {
                self.audio_chunk_size1 = ((sample_rate / 14) * bytes_per_sample * channels) as i32;
                self.audio_chunk_size2 =
                    ((sample_rate / 14 + 1) * bytes_per_sample * channels) as i32;
            } else {
                self.audio_chunk_size1 = ((sample_rate / 14) * bytes_per_sample * channels) as i32;
                self.audio_chunk_size2 = self.audio_chunk_size1;
            }
            self.current_audio_chunk = 0;
        }

        self.next_chunk_is_video = 1;
        self.first_pkt_pos = tracked.avio_tell();

        ctx.format_name = "idcin".to_string();
        ctx.format_long_name = "id Cinematic".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let mut tracked = EofTracked::new(io, &mut self.eof);

        if tracked.avio_eof() {
            return Err(AVERROR_EOF);
        }

        let mut pkt;
        if self.next_chunk_is_video != 0 {
            let command = avio_rl32(&mut tracked);
            let mut palette_change = false;
            let mut palette = [0u32; 256];
            if command == 2 {
                return Err(AVERROR_INVALIDDATA);
            } else if command == 1 {
                // trigger a palette change
                let mut palette_buffer = [0u8; 768];
                let ret = tracked.avio_read(&mut palette_buffer);
                match ret {
                    Err(e) => return Err(e),
                    Ok(n) if n != 768 => return Err(AVERROR_INVALIDDATA),
                    Ok(_) => {}
                }
                palette = scale_palette(&palette_buffer);
                palette_change = true;
            }

            if tracked.avio_eof() {
                return Err(AVERROR_EOF);
            }
            let chunk_size = avio_rl32(&mut tracked);
            if chunk_size < 4 || chunk_size > i32::MAX as u32 - 4 {
                return Err(AVERROR_INVALIDDATA);
            }
            // skip the number of decoded bytes (always equal to width * height)
            avio_skip(&mut tracked, 4);
            let chunk_size = chunk_size - 4;
            pkt = av_get_packet(&mut tracked, chunk_size as i32)?;
            if pkt.size() as u32 != chunk_size {
                return Err(AVERROR_INVALIDDATA);
            }
            if palette_change {
                let mut pal = Vec::with_capacity(AVPALETTE_SIZE);
                for entry in palette {
                    pal.extend_from_slice(&entry.to_ne_bytes());
                }
                pkt.side_data.push((AV_PKT_DATA_PALETTE, pal));
                pkt.flags |= pkt_flag::KEY;
            }
            pkt.stream_index = self.video_stream_index;
            pkt.duration = 1;
        } else {
            // send out the audio chunk
            let chunk_size = if self.current_audio_chunk != 0 {
                self.audio_chunk_size2
            } else {
                self.audio_chunk_size1
            };
            pkt = av_get_packet(&mut tracked, chunk_size)?;
            pkt.stream_index = self.audio_stream_index;
            pkt.duration = i64::from(chunk_size / self.block_align);

            self.current_audio_chunk ^= 1;
        }

        if self.audio_present != 0 {
            self.next_chunk_is_video ^= 1;
        }

        Ok(pkt)
    }

    fn read_seek(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        _ts: i64,
        _by_bytes: bool,
    ) -> Result<(), i32> {
        if self.first_pkt_pos > 0 {
            io.avio_seek(self.first_pkt_pos, 0)?;
            // avpriv_update_cur_dts(s, video_stream, 0) -- no cur_dts field.
            self.next_chunk_is_video = 1;
            self.current_audio_chunk = 0;
            Ok(())
        } else {
            Err(-1)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn palette_scaling_matches_c() {
        // All components <= 63: shift left by 2 and replicate the low bits.
        let mut buf = [0u8; 768];
        buf[0..3].copy_from_slice(&[16, 32, 48]);
        let pal = scale_palette(&buf);
        assert_eq!(pal[0], 0xFF41_82C3);
        assert_eq!(pal[1], 0xFF00_0000);

        // One component > 63 disables the shift for the whole palette.
        let mut buf = [0u8; 768];
        buf[0..3].copy_from_slice(&[16, 32, 48]);
        buf[7] = 64;
        let pal = scale_palette(&buf);
        assert_eq!(pal[0], 0xFF10_2030);
        assert_eq!(pal[2], 0xFF00_4000);
    }

    fn cin_header(w: u32, h: u32, rate: u32, bps: u32, ch: u32) -> Vec<u8> {
        let mut d = Vec::new();
        for v in [w, h, rate, bps, ch] {
            d.extend_from_slice(&v.to_le_bytes());
        }
        d.extend_from_slice(&vec![0u8; 65536]);
        d
    }

    #[test]
    fn probe_edges() {
        // Too short for the full probe window.
        assert_eq!(probe_bytes(&cin_header(320, 200, 0, 0, 0)), 0);

        // Probabilistic check: decoded size field at i + 8 equals w * h.
        let mut d = cin_header(320, 200, 0, 0, 0);
        d.extend_from_slice(&0u32.to_le_bytes()); // command
        d.extend_from_slice(&4u32.to_le_bytes()); // chunk size
        d.extend_from_slice(&64000u32.to_le_bytes()); // decoded size
        d.extend_from_slice(&[1, 2, 3, 4]);
        assert_eq!(probe_bytes(&d), 50);

        // Mismatch: half certainty.
        let mut d = cin_header(320, 200, 0, 0, 0);
        d.extend_from_slice(&0u32.to_le_bytes());
        d.extend_from_slice(&4u32.to_le_bytes());
        d.extend_from_slice(&1u32.to_le_bytes());
        d.extend_from_slice(&[1, 2, 3, 4]);
        assert_eq!(probe_bytes(&d), 1);

        // A palette command moves the check 768 bytes forward: the probe then
        // compares the first payload word (not the decoded-size field).
        let mut d = cin_header(16, 16, 8000, 1, 1);
        d.extend_from_slice(&1u32.to_le_bytes());
        d.extend_from_slice(&[0u8; 768]);
        d.extend_from_slice(&4u32.to_le_bytes());
        d.extend_from_slice(&256u32.to_le_bytes());
        d.extend_from_slice(&256u32.to_le_bytes());
        d.extend_from_slice(&[1, 2, 3, 4]);
        assert_eq!(probe_bytes(&d), 50);
    }
}
