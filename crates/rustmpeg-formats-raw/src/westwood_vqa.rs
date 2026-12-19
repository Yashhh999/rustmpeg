//! Westwood Studios VQA demuxer - port of `libavformat/westwood_vqa.c`
//! (`ff_wsvqa_demuxer`, FFmpeg release/9.1).
//!
//! A VQA file is a `FORM`/`WVQA` chunk container: a 42-byte VQA header at
//! offset 20 (kept verbatim as the video stream's extradata), one or more
//! chunks up to `FINF`, then interleaved `VQFR`/`VQFL`/`SND0..2` chunks.
//!
//! * The video stream is created in `read_header`; the audio stream is
//!   created lazily by the first sound chunk (upstream
//!   `AVFMTCTX_NOHEADER`).
//! * `VQFL` codebook updates are stashed and prepended to the next `VQFR`
//!   packet, so a packet always carries a whole frame.
//! * `SND1` packet durations come from the unpacked size in the payload,
//!   `SND2` from the chunk size (2 samples per byte, per channel), `VQFR`
//!   is one tick.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::ChannelLayout;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{AVERROR_INVALIDDATA, AVPacket, AVRational, av_reduce};

use crate::avio_ext::avio_skip;

/// `VQA_HEADER_SIZE`.
pub const VQA_HEADER_SIZE: usize = 0x2A;
/// `VQA_PREAMBLE_SIZE`.
pub const VQA_PREAMBLE_SIZE: usize = 8;

const FORM_TAG: u32 = u32::from_be_bytes(*b"FORM");
const WVQA_TAG: u32 = u32::from_be_bytes(*b"WVQA");
const FINF_TAG: u32 = u32::from_be_bytes(*b"FINF");
const SND0_TAG: u32 = u32::from_be_bytes(*b"SND0");
const SND1_TAG: u32 = u32::from_be_bytes(*b"SND1");
const SND2_TAG: u32 = u32::from_be_bytes(*b"SND2");
const VQFR_TAG: u32 = u32::from_be_bytes(*b"VQFR");
const VQFL_TAG: u32 = u32::from_be_bytes(*b"VQFL");

/// `wsvqa_probe`: needs 12 bytes and both signatures.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    if data.len() < 12 {
        return 0;
    }
    let rb32 =
        |off: usize| u32::from_be_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]]);
    if rb32(0) != FORM_TAG || rb32(8) != WVQA_TAG {
        return 0;
    }
    100 // AVPROBE_SCORE_MAX
}

/// `av_channel_layout_default` masks for the common channel counts (first
/// entry of the upstream name-ordered table).
#[must_use]
pub fn channel_layout_default(nb_channels: i32) -> ChannelLayout {
    let mask = match nb_channels {
        1 => 0x4,
        2 => 0x3,
        3 => 0xB,
        4 => 0x107,
        5 => 0x37,
        6 => 0x3F,
        7 => 0x70F,
        8 => 0x63F,
        _ => 0,
    };
    if mask != 0 {
        ChannelLayout::from_mask(mask)
    } else {
        ChannelLayout {
            mask: 0,
            nb_channels,
        }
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

/// `ffio_read_size` (aviobuf.c, 9.1): fill or fail with INVALIDDATA.
fn ffio_read_size(io: &mut dyn AvioRead, buf: &mut [u8]) -> Result<(), i32> {
    let mut filled = 0usize;
    while filled < buf.len() {
        match io.avio_read(&mut buf[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(e) if e != rustmpeg_util::AVERROR_EOF => return Err(e),
            Err(_) => break,
        }
    }
    if filled == buf.len() {
        Ok(())
    } else {
        Err(AVERROR_INVALIDDATA)
    }
}

/// `ff_get_extradata`: read exactly `size` bytes; on failure nothing is
/// installed (upstream frees the extradata).
fn get_extradata(io: &mut dyn AvioRead, size: usize) -> Result<Vec<u8>, i32> {
    let mut extradata = vec![0u8; size];
    ffio_read_size(io, &mut extradata)?;
    Ok(extradata)
}

/// `ffio_ensure_seekback`: a no-op for the seekable in-memory AVIO used here.
fn ensure_seekback(_io: &mut dyn AvioRead, _size: i32) -> Result<(), i32> {
    Ok(())
}

/// `WsVqaDemuxContext`.
#[derive(Debug)]
pub struct WsvqaDemuxer {
    pub version: i32,
    pub bps: i32,
    pub channels: i32,
    pub sample_rate: i32,
    audio_stream_index: i32,
    video_stream_index: i32,
    vqfl_chunk_pos: i64,
    vqfl_chunk_size: i32,
}

impl Default for WsvqaDemuxer {
    fn default() -> Self {
        Self {
            version: 0,
            bps: 0,
            channels: 0,
            sample_rate: 0,
            audio_stream_index: -1,
            video_stream_index: -1,
            vqfl_chunk_pos: 0,
            vqfl_chunk_size: 0,
        }
    }
}

impl WsvqaDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `wsvqa->audio_stream_index` (created lazily, -1 before).
    #[must_use]
    pub fn audio_stream_index(&self) -> i32 {
        self.audio_stream_index
    }

    /// `wsvqa->video_stream_index`.
    #[must_use]
    pub fn video_stream_index(&self) -> i32 {
        self.video_stream_index
    }
}

/// `AV_RL16`.
fn rl16(data: &[u8], off: usize) -> u32 {
    let b = |i: usize| u32::from(data.get(i).copied().unwrap_or(0));
    b(off) | (b(off + 1) << 8)
}

impl InputFormat for WsvqaDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "wsvqa"
    }

    fn long_name(&self) -> &'static str {
        "Westwood Studios VQA"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let st = ctx.new_stream();
        st.start_time = 0;
        self.video_stream_index = st.index;
        st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        st.codecpar.codec_id = AV_CODEC_ID_WS_VQA;
        st.codecpar.codec_tag = 0;

        // Skip to the start of the VQA header; it goes to the decoder.
        // Upstream ignores the avio_seek() return value here.
        let _ = io.avio_seek(20, 0);
        let header = get_extradata(io, VQA_HEADER_SIZE)?;
        st.codecpar.extradata.clone_from(&header);
        st.codecpar.width = rl16(&header, 6) as i32;
        st.codecpar.height = rl16(&header, 8) as i32;
        let fps = i32::from(header[12]);
        let nb_frames = i64::from(rl16(&header, 4));
        st.nb_frames = nb_frames;
        st.duration = nb_frames;
        if !(1..=30).contains(&fps) {
            // "invalid fps"
            return Err(AVERROR_INVALIDDATA);
        }
        let tb = set_pts_info(st.time_base, 1, i64::from(fps));
        st.time_base = tb;
        st.pts_wrap_bits = 64;

        self.version = rl16(&header, 0) as i32;
        self.sample_rate = rl16(&header, 24) as i32;
        self.channels = i32::from(header[26]);
        self.bps = i32::from(header[27]);
        self.audio_stream_index = -1;
        self.vqfl_chunk_pos = 0;
        self.vqfl_chunk_size = 0;

        // There are 0 or more chunks before FINF; skip them all.
        loop {
            let mut scratch = [0u8; VQA_PREAMBLE_SIZE];
            ffio_read_size(io, &mut scratch)?;
            let chunk_tag = u32::from_be_bytes([scratch[0], scratch[1], scratch[2], scratch[3]]);
            let chunk_size = u32::from_be_bytes([scratch[4], scratch[5], scratch[6], scratch[7]]);
            avio_skip(io, i64::from(chunk_size));
            if chunk_tag == FINF_TAG {
                break;
            }
        }

        ctx.format_name = "wsvqa".to_string();
        ctx.format_long_name = "Westwood Studios VQA".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        // `ret` persists across loop iterations in C: a file ending right
        // after a VQFL chunk returns 0 with an empty packet.
        let mut ret: i32 = -1;
        let mut preamble = [0u8; VQA_PREAMBLE_SIZE];
        loop {
            let n = match io.avio_read(&mut preamble) {
                Ok(n) => n,
                Err(_) => 0,
            };
            if n != VQA_PREAMBLE_SIZE {
                break;
            }
            let chunk_type =
                u32::from_be_bytes([preamble[0], preamble[1], preamble[2], preamble[3]]);
            let chunk_size =
                u32::from_be_bytes([preamble[4], preamble[5], preamble[6], preamble[7]]) as i32;
            if chunk_size < 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            let skip_byte = (chunk_size & 1) as u32;

            if chunk_type == VQFL_TAG {
                // Stash the codebook update for the next VQFR.
                self.vqfl_chunk_pos = io.avio_tell();
                if chunk_size > 3 * (1 << 20) {
                    return Err(AVERROR_INVALIDDATA);
                }
                self.vqfl_chunk_size = chunk_size;
                ensure_seekback(io, self.vqfl_chunk_size + (512 + 256) * 1024)?;
                avio_skip(io, i64::from(chunk_size) + i64::from(skip_byte));
                ret = 0;
                continue;
            } else if chunk_type == SND0_TAG
                || chunk_type == SND1_TAG
                || chunk_type == SND2_TAG
                || chunk_type == VQFR_TAG
            {
                let mut pkt = match crate::pcm::av_get_packet(io, chunk_size) {
                    Ok(p) => p,
                    Err(_) => return Err(AVERROR_INVALIDDATA),
                };
                match chunk_type {
                    SND0_TAG | SND1_TAG | SND2_TAG => {
                        if self.audio_stream_index == -1 {
                            let st = ctx.new_stream();
                            self.audio_stream_index = st.index;
                            if self.sample_rate == 0 {
                                self.sample_rate = 22050;
                            }
                            if self.channels == 0 {
                                self.channels = 1;
                            }
                            if self.bps == 0 {
                                self.bps = 8;
                            }
                            st.codecpar.sample_rate = self.sample_rate;
                            st.codecpar.bits_per_coded_sample = self.bps;
                            st.codecpar.ch_layout = channel_layout_default(self.channels);
                            st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
                            let tb =
                                set_pts_info(st.time_base, 1, i64::from(st.codecpar.sample_rate));
                            st.time_base = tb;
                            st.pts_wrap_bits = 64;
                            match chunk_type {
                                SND0_TAG => {
                                    st.codecpar.codec_id = if self.bps == 16 {
                                        AV_CODEC_ID_PCM_S16LE
                                    } else {
                                        AV_CODEC_ID_PCM_U8
                                    };
                                }
                                SND1_TAG => st.codecpar.codec_id = AV_CODEC_ID_WESTWOOD_SND1,
                                _ => {
                                    st.codecpar.codec_id = AV_CODEC_ID_ADPCM_IMA_WS;
                                    // ff_alloc_extradata(2); AV_WL16(version).
                                    st.codecpar.extradata =
                                        (self.version as u16).to_le_bytes().to_vec();
                                }
                            }
                        }
                        pkt.stream_index = self.audio_stream_index;
                        match chunk_type {
                            SND1_TAG => {
                                // Unpacked size is stored in the payload.
                                if !pkt.data().is_empty() && self.channels > 0 {
                                    pkt.duration =
                                        i64::from(rl16(pkt.data(), 0)) / i64::from(self.channels);
                                }
                            }
                            SND2_TAG => {
                                if self.channels > 0 {
                                    pkt.duration =
                                        (i64::from(chunk_size) * 2) / i64::from(self.channels);
                                }
                            }
                            _ => {}
                        }
                    }
                    _ => {
                        // VQFR: prepend a pending codebook update.
                        if self.vqfl_chunk_size > 0 {
                            let current_pos = pkt.pos;
                            io.avio_seek(self.vqfl_chunk_pos, 0)?;
                            // The decoder expects 16-bit alignment.
                            if self.vqfl_chunk_size % 2 == 1 {
                                self.vqfl_chunk_size += 1;
                            }
                            if crate::pcm::av_append_packet(io, &mut pkt, self.vqfl_chunk_size)
                                .is_err()
                            {
                                return Err(AVERROR_INVALIDDATA);
                            }
                            io.avio_seek(current_pos, 0)?;
                            self.vqfl_chunk_pos = 0;
                            self.vqfl_chunk_size = 0;
                        }
                        pkt.stream_index = self.video_stream_index;
                        pkt.duration = 1;
                    }
                }

                // Stay on 16-bit alignment.
                if skip_byte != 0 {
                    avio_skip(io, 1);
                }
                return Ok(pkt);
            } else {
                // CMDS/SN2J/VIEW/ZBUF (and unknown tags) are skipped.
                avio_skip(io, i64::from(chunk_size) + i64::from(skip_byte));
            }
        }

        if ret < 0 {
            Err(ret)
        } else {
            // C returned 0 with the (empty) packet: mirror it so callers can
            // observe the same end-of-stream edge.
            Ok(AVPacket::new(&[]))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_requires_both_tags() {
        let mut data = b"FORM\0\0\0\0WVQA".to_vec();
        assert_eq!(probe_bytes(&data), 100);
        data[8..12].copy_from_slice(b"WVQB");
        assert_eq!(probe_bytes(&data), 0);
        data[8..12].copy_from_slice(b"WVQA");
        data[0..4].copy_from_slice(b"FORN");
        assert_eq!(probe_bytes(&data), 0);
        assert_eq!(probe_bytes(b"FORM"), 0);
        assert_eq!(probe_bytes(b""), 0);
    }

    #[test]
    fn default_layout_is_first_named_entry() {
        assert_eq!(channel_layout_default(1), ChannelLayout::from_mask(0x4));
        assert_eq!(channel_layout_default(2), ChannelLayout::from_mask(0x3));
        assert_eq!(channel_layout_default(6), ChannelLayout::from_mask(0x3F));
        let odd = channel_layout_default(9);
        assert_eq!((odd.mask, odd.nb_channels), (0, 9));
    }
}
