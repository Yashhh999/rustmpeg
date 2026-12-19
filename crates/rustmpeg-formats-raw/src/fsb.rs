//! FSB demuxer - port of `libavformat/fsb.c` (`ff_fsb_demuxer`, FFmpeg
//! release/9.1).
//!
//! FMOD Sample Bank: an audio-only container with two header layouts.
//!
//! FSB3 (`"FSB3"`):
//!
//! ```text
//! [0..4)   "FSB" + version digit
//! [4..8)   must be 1 (probe)
//! [8..12)  u32le data offset - 0x18
//! [12..56) skipped
//! [56..60) u32le duration
//! [60..72) skipped
//! [72..76) u32le format flags
//! [76..80) u32le sample rate
//! [80..86) skipped
//! [86..88) u16le channels
//! ```
//!
//! FSB4 (`"FSB4"`) reads the offset at 8 (`+ 0x30`), the duration at 92, a
//! big-endian format word at 96, the sample rate at 100 and the channel
//! count at 110. ADPCM_THP extradata is stored at 0x68 (FSB3) / 0x80 (FSB4),
//! 32 bytes per channel plus 14 skipped bytes.
//!
//! There is no FSB muxer in FFmpeg 9.1, so fixtures are crafted from the
//! header logic and checked against ffprobe 9.1.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avformat::avpriv_set_pts_info;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, AVPacket};

use crate::avio_ext::{EofTracked, avio_r8, avio_rb32, avio_rl16, avio_rl32, avio_skip};
use crate::pcm::av_get_packet;

/// `ffio_read_size` (libavformat/aviobuf.c): exactly `buf.len()` bytes or an
/// error (`AVERROR_INVALIDDATA` on a short read).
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

/// `fsb_probe`: "FSB" + version digit 1..=5 + little-endian 1 at offset 4.
///
/// The C probe buffer is zero-padded, so reads past `data` see 0.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let b = |i: usize| data.get(i).copied().unwrap_or(0);
    if b(0) != b'F' || b(1) != b'S' || b(2) != b'B' {
        return 0;
    }
    let version = i32::from(b(3)) - i32::from(b'0');
    if !(1..=5).contains(&version) {
        return 0;
    }
    let v = u32::from_le_bytes([b(4), b(5), b(6), b(7)]);
    if v != 1 {
        return 0;
    }
    100 // AVPROBE_SCORE_MAX
}

/// FSB demuxer (`ff_fsb_demuxer`).
#[derive(Debug, Default)]
pub struct FsbDemuxer {
    /// Sticky `AVIOContext.eof_reached` (the ADPCM_THP interleave path reads
    /// past EOF and still returns one zero packet, exactly like the C code).
    eof: bool,
}

impl FsbDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl InputFormat for FsbDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "fsb"
    }

    fn long_name(&self) -> &'static str {
        "FMOD Sample Bank"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let mut tracked = EofTracked::new(io, &mut self.eof);

        avio_skip(&mut tracked, 3); // "FSB"
        let version = avio_r8(&mut tracked) as i32 - i32::from(b'0');
        if version != 4 && version != 3 {
            // avpriv_request_sample(s, "version %d", version);
            return Err(AVERROR_PATCHWELCOME);
        }

        avio_skip(&mut tracked, 4);

        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.codec_tag = 0;

        let offset: i64;
        if version == 3 {
            offset = i64::from(avio_rl32(&mut tracked)) + 0x18;
            avio_skip(&mut tracked, 44);
            st.duration = i64::from(avio_rl32(&mut tracked));
            avio_skip(&mut tracked, 12);
            let format = avio_rl32(&mut tracked);
            st.codecpar.sample_rate = avio_rl32(&mut tracked) as i32;
            if st.codecpar.sample_rate <= 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            avio_skip(&mut tracked, 6);
            st.codecpar.ch_layout.nb_channels = avio_rl16(&mut tracked) as i32;
            if st.codecpar.ch_layout.nb_channels == 0 {
                return Err(AVERROR_INVALIDDATA);
            }

            if format & 0x0000_0100 != 0 {
                st.codecpar.codec_id = AV_CODEC_ID_PCM_S16LE;
                st.codecpar.block_align = 4096 * st.codecpar.ch_layout.nb_channels;
            } else if format & 0x0040_0000 != 0 {
                st.codecpar.bits_per_coded_sample = 4;
                st.codecpar.codec_id = AV_CODEC_ID_ADPCM_IMA_WAV;
                st.codecpar.block_align = 36 * st.codecpar.ch_layout.nb_channels;
            } else if format & 0x0080_0000 != 0 {
                st.codecpar.codec_id = AV_CODEC_ID_ADPCM_PSX;
                st.codecpar.block_align = 16 * st.codecpar.ch_layout.nb_channels;
            } else if format & 0x0200_0000 != 0 {
                let channels = st.codecpar.ch_layout.nb_channels;
                st.codecpar.codec_id = AV_CODEC_ID_ADPCM_THP;
                st.codecpar.block_align = 8 * channels;
                if channels > i32::MAX / 32 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let mut extradata = vec![0u8; (32 * channels) as usize];
                // avio_seek() is unchecked in the C header parser.
                let _ = tracked.avio_seek(0x68, 0);
                for c in 0..channels {
                    let start = (32 * c) as usize;
                    ffio_read_size(&mut tracked, &mut extradata[start..start + 32])?;
                    avio_skip(&mut tracked, 14);
                }
                st.codecpar.extradata = extradata;
            } else {
                // avpriv_request_sample(s, "format 0x%X", format);
                return Err(AVERROR_PATCHWELCOME);
            }
        } else {
            // version == 4
            offset = i64::from(avio_rl32(&mut tracked)) + 0x30;
            avio_skip(&mut tracked, 80);
            st.duration = i64::from(avio_rl32(&mut tracked));

            let format = avio_rb32(&mut tracked);
            match format {
                0x4000_1001 | 0x0000_1005 | 0x4000_1081 | 0x4020_0001 => {
                    st.codecpar.codec_id = AV_CODEC_ID_XMA2;
                }
                0x4000_0802 => {
                    st.codecpar.codec_id = AV_CODEC_ID_ADPCM_THP;
                }
                _ => {
                    // avpriv_request_sample(s, "format 0x%X", format);
                    return Err(AVERROR_PATCHWELCOME);
                }
            }

            st.codecpar.sample_rate = avio_rl32(&mut tracked) as i32;
            if st.codecpar.sample_rate <= 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            avio_skip(&mut tracked, 6);

            st.codecpar.ch_layout.nb_channels = avio_rl16(&mut tracked) as i32;
            if st.codecpar.ch_layout.nb_channels == 0 {
                return Err(AVERROR_INVALIDDATA);
            }

            match st.codecpar.codec_id {
                AV_CODEC_ID_XMA2 => {
                    st.codecpar.extradata = vec![0u8; 34];
                    st.codecpar.block_align = 2048;
                }
                AV_CODEC_ID_ADPCM_THP => {
                    let channels = st.codecpar.ch_layout.nb_channels;
                    if channels > i32::MAX / 32 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let mut extradata = vec![0u8; (32 * channels) as usize];
                    let _ = tracked.avio_seek(0x80, 0);
                    for c in 0..channels {
                        let start = (32 * c) as usize;
                        ffio_read_size(&mut tracked, &mut extradata[start..start + 32])?;
                        avio_skip(&mut tracked, 14);
                    }
                    st.codecpar.extradata = extradata;
                    st.codecpar.block_align = 8 * channels;
                }
                _ => {}
            }
        }

        let pos = tracked.avio_tell();
        avio_skip(&mut tracked, offset - pos);

        let rate = st.codecpar.sample_rate as u32;
        avpriv_set_pts_info(st, 64, 1, rate);

        ctx.format_name = "fsb".to_string();
        ctx.format_long_name = "FMOD Sample Bank".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let mut tracked = EofTracked::new(io, &mut self.eof);
        let par = &ctx.streams[0].codecpar;

        if tracked.avio_eof() {
            return Err(AVERROR_EOF);
        }

        let pos = tracked.avio_tell();
        let mut pkt;
        if par.codec_id == AV_CODEC_ID_ADPCM_THP && par.ch_layout.nb_channels > 1 {
            let mut data = vec![0u8; par.block_align.max(0) as usize];
            for i in 0..4 {
                for ch in 0..par.ch_layout.nb_channels {
                    let at = (ch * 8 + i * 2) as usize;
                    data[at] = avio_r8(&mut tracked) as u8;
                    data[at + 1] = avio_r8(&mut tracked) as u8;
                }
            }
            pkt = AVPacket::new(&data);
        } else {
            pkt = av_get_packet(&mut tracked, par.block_align)?;
        }

        if par.codec_id == AV_CODEC_ID_XMA2 && pkt.size() >= 1 {
            pkt.duration = i64::from(pkt.data()[0] >> 2) * 512;
        }
        pkt.pos = pos;
        pkt.stream_index = 0;

        Ok(pkt)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_format_core::avio::MemoryIo;
    use rustmpeg_util::{AVERROR_EOF, AVRational};

    /// Minimal FSB4 header for the XMA2 branch (the one codec fsb.c zeroes
    /// extradata for; ffprobe cannot open its decoder, so it has no oracle).
    fn fsb4_xma2() -> Vec<u8> {
        let mut h = vec![0u8; 0x100];
        h[0..4].copy_from_slice(b"FSB4");
        h[4..8].copy_from_slice(&1u32.to_le_bytes());
        h[8..12].copy_from_slice(&(0x100u32 - 0x30).to_le_bytes());
        h[92..96].copy_from_slice(&2048u32.to_le_bytes());
        h[96..100].copy_from_slice(&0x4000_1001u32.to_be_bytes());
        h[100..104].copy_from_slice(&44100u32.to_le_bytes());
        h[110..112].copy_from_slice(&2u16.to_le_bytes());
        h
    }

    #[test]
    fn fsb4_xma2_header() {
        let data = fsb4_xma2();
        let mut ctx = AVFormatContext::new("xma2.fsb");
        let mut io = MemoryIo::from_slice(&data);
        let mut demux = FsbDemuxer::new();
        demux.read_header(&mut ctx, &mut io).unwrap();

        assert_eq!(ctx.format_name, "fsb");
        assert_eq!(ctx.format_long_name, "FMOD Sample Bank");
        assert_eq!(ctx.streams.len(), 1);
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_AUDIO);
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_XMA2);
        assert_eq!(st.codecpar.sample_rate, 44100);
        assert_eq!(st.codecpar.ch_layout.nb_channels, 2);
        assert_eq!(st.codecpar.ch_layout.mask, 0);
        assert_eq!(st.codecpar.block_align, 2048);
        assert_eq!(st.codecpar.extradata, vec![0u8; 34]);
        assert_eq!(st.duration, 2048);
        assert_eq!(st.time_base, AVRational::new(1, 44100));
        assert_eq!(io.avio_tell(), 0x100);

        assert_eq!(
            demux.read_packet(&mut ctx, &mut io).unwrap_err(),
            AVERROR_EOF
        );
    }

    #[test]
    fn probe_edges() {
        assert_eq!(probe_bytes(b"FSB3\x01\x00\x00\x00"), 100);
        assert_eq!(probe_bytes(b"FSB5\x01\x00\x00\x00"), 100);
        assert_eq!(probe_bytes(b"FSB0\x01\x00\x00\x00"), 0);
        assert_eq!(probe_bytes(b"FSB6\x01\x00\x00\x00"), 0);
        assert_eq!(probe_bytes(b"FSB3\x02\x00\x00\x00"), 0);
        assert_eq!(probe_bytes(b"FS"), 0);
    }
}
