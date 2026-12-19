//! WAV demuxer — port of `wav_probe` / `wav_read_header` (core paths) /
//! `wav_read_packet` / `wav_read_seek` (PCM path via ff_pcm_read_seek).

use crate::wav_tags::wav_codec_get_id;
use rustmpeg_codec_core::avcodec::{av_get_bits_per_sample, av_get_exact_bits_per_sample};
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::ChannelLayout;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{InputFormat, AVFormatContext};
use rustmpeg_format_core::demux::RELATIVE_TS_BASE;
use rustmpeg_util::intreadwrite::{av_rl16, av_rl32, av_rb16, av_rb32};
use rustmpeg_util::{
    averror, av_compare_ts, mktag, AVRational, AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket,
    AV_NOPTS_VALUE,
};

/// `AVPROBE_SCORE_MAX` (avformat.h).
pub const AVPROBE_SCORE_MAX: i32 = 100;


/// `ff_pcm_default_packet_size` (libavformat/pcm.c): block_align * pow2(samples per ~0.1s).
pub fn default_packet_size(par: &rustmpeg_codec_core::codec_par::AVCodecParameters) -> i64 {
    if par.block_align <= 0 {
        return 4096;
    }
    let ba = par.block_align as i64;
    let max_samples = i32::MAX as i64 / ba;
    let mut bitrate = par.bit_rate;
    // bits_per_sample for PCM codecs: use bits_per_coded_sample as proxy when codec is PCM-family
    let bps = par.bits_per_coded_sample;
    if bps > 0 && par.sample_rate > 0 && par.ch_layout.nb_channels > 0 {
        bitrate = (bps as i64) * par.sample_rate as i64 * par.ch_layout.nb_channels as i64;
    }
    let nb_samples = if bitrate > 0 {
        let v = bitrate / 8 / 10 / ba;
        let v = v.clamp(1, max_samples);
        1i64 << (63 - v.leading_zeros())
    } else {
        (4096 / ba).clamp(1, max_samples)
    };
    ba * nb_samples
}

/// Max packet bytes per read (upstream `set_max_size`/`ff_pcm_read_seek`
/// chunking: `wav->max_size` defaults via ffio helpers; we use 64 KiB
/// block-aligned reads like av_get_packet callers in fftools).
const MAX_PACKET: i64 = 65536;

/// `WAVDemuxContext` subset.
#[derive(Debug, Default)]
pub struct WavDemuxState {
    pub rifx: bool,
    pub data_end: i64,
    pub data_ofs: i64,
    pub ignore_length: bool,
    /// `wav->unaligned`: parity of the stream start offset.
    pub unaligned: i64,
    /// `FormatContextInternal.chapter_ids_monotonic` for `avpriv_new_chapter`.
    pub chapter_ids: crate::chapters::ChapterIdState,
    /// `wav->vst`: index of the SMV video stream (`None` = `vst == NULL`).
    pub vst: Option<usize>,
    /// `wav->smv_data_ofs` (-1 when not an SMV file).
    pub smv_data_ofs: i64,
    /// `wav->smv_block_size`.
    pub smv_block_size: i32,
    /// `wav->smv_frames_per_jpeg`.
    pub smv_frames_per_jpeg: i32,
    /// `wav->smv_block`.
    pub smv_block: i32,
    /// `wav->smv_last_stream`.
    pub smv_last_stream: bool,
    /// `wav->smv_eof`.
    pub smv_eof: bool,
    /// `wav->audio_eof`.
    pub audio_eof: bool,
    /// `wav->smv_given_first`.
    pub smv_given_first: bool,
    /// `FFStream.cur_dts` of the audio stream. The generic demux layer owns
    /// that field upstream; this crate's `AVStream` has no `cur_dts`, so the
    /// demuxer tracks the same values itself (starts at `RELATIVE_TS_BASE`).
    pub audio_cur_dts: i64,
    /// `FFStream.cur_dts` of the SMV video stream.
    pub video_cur_dts: i64,
    started: bool,
    pts_accum: i64,
}

impl WavDemuxState {
    fn new() -> Self {
        Self {
            smv_data_ofs: -1,
            audio_cur_dts: RELATIVE_TS_BASE,
            video_cur_dts: RELATIVE_TS_BASE,
            ..Self::default()
        }
    }
}

/// WAV demuxer.
#[derive(Debug)]
pub struct WavDemuxer {
    state: WavDemuxState,
}

impl Default for WavDemuxer {
    fn default() -> Self {
        Self::new()
    }
}

impl WavDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self {
            state: WavDemuxState::new(),
        }
    }

    /// `wav_probe`.
    pub fn probe_bytes(data: &[u8]) -> i32 {
        if data.len() <= 32 {
            return 0;
        }
        if &data[8..12] == b"WAVE" {
            if &data[0..4] == b"RIFF" || &data[0..4] == b"RIFX" {
                return AVPROBE_SCORE_MAX - 1;
            } else if (&data[0..4] == b"RF64" || &data[0..4] == b"BW64") && &data[12..16] == b"ds64" {
                return AVPROBE_SCORE_MAX;
            }
        }
        0
    }

    fn read_u32_le(io: &mut dyn AvioRead) -> Result<u32, i32> {
        let mut b = [0u8; 4];
        let n = io.avio_read(&mut b)?;
        if n < 4 {
            return Err(AVERROR_EOF);
        }
        Ok(av_rl32(&b))
    }

    /// `avio_rl32()`: at EOF/short read the missing bytes are zero (avio_r8
    /// returns 0), never an error.
    fn read_u32_le_padded(io: &mut dyn AvioRead) -> u32 {
        let mut b = [0u8; 4];
        for byte in &mut b {
            *byte = Self::read_u8(io);
        }
        av_rl32(&b)
    }

    /// `avio_rl24()`: 3 little-endian bytes, zero at EOF.
    fn read_u24_le(io: &mut dyn AvioRead) -> u32 {
        let a = u32::from(Self::read_u8(io));
        let b = u32::from(Self::read_u8(io)) << 8;
        let c = u32::from(Self::read_u8(io)) << 16;
        a | b | c
    }

    fn read_u16_le(io: &mut dyn AvioRead) -> Result<u16, i32> {
        let mut b = [0u8; 2];
        let n = io.avio_read(&mut b)?;
        if n < 2 {
            return Err(AVERROR_EOF);
        }
        Ok(av_rl16(&b))
    }

    fn read_u64_le(io: &mut dyn AvioRead) -> Result<u64, i32> {
        let mut b = [0u8; 8];
        let n = io.avio_read(&mut b)?;
        if n < 8 {
            return Err(AVERROR_EOF);
        }
        Ok(u64::from_le_bytes(b))
    }

    fn read_u8(io: &mut dyn AvioRead) -> u8 {
        let mut b = [0u8; 1];
        match io.avio_read(&mut b) {
            Ok(1) => b[0],
            _ => 0, // avio_r8() at EOF returns 0 and latches eof_reached
        }
    }

    fn read_u32_be(io: &mut dyn AvioRead) -> u32 {
        let mut b = [0u8; 4];
        let n = io.avio_read(&mut b).unwrap_or(0);
        let mut v = [0u8; 4];
        v[..n].copy_from_slice(&b[..n]);
        u32::from_be_bytes(v) // avio_rb32(): short reads are zero padded
    }

    fn skip(io: &mut dyn AvioRead, n: i64) -> Result<(), i32> {
        if n <= 0 {
            return Ok(());
        }
        io.avio_seek(n, 1).map(|_| ()).map_err(|_| AVERROR_INVALIDDATA)
    }

    /// `av_get_packet()`: read `size` bytes; a short read is returned as a
    /// smaller packet, a zero-length read is `AVERROR_EOF` (`avio_read`
    /// returns `AVERROR_EOF` at EOF upstream; this crate's `AvioRead` returns
    /// `Ok(0)`).
    fn av_get_packet(io: &mut dyn AvioRead, size: i64) -> Result<AVPacket, i32> {
        if size < 0 {
            return Err(averror(22)); // AVERROR(EINVAL) from av_new_packet
        }
        let pos = io.avio_tell();
        let mut buf = vec![0u8; size as usize];
        let n = io.avio_read(&mut buf)?;
        if n == 0 {
            return Err(AVERROR_EOF);
        }
        buf.truncate(n);
        let mut pkt = AVPacket::new(&buf);
        pkt.pos = pos;
        Ok(pkt)
    }

    /// `find_tag()`: scan forward for the next chunk with tag `tag1`,
    /// returning its payload size (`AVERROR_EOF` when none is found).
    fn find_tag(&self, io: &mut dyn AvioRead, tag1: u32) -> i64 {
        if (io.avio_tell() + self.state.unaligned) & 1 != 0 {
            let _ = io.avio_seek(1, 1);
        }
        loop {
            if io.avio_eof() {
                return i64::from(AVERROR_EOF);
            }
            let tag = Self::read_u32_le_padded(io);
            let size = if self.state.rifx {
                i64::from(Self::read_u32_be(io))
            } else {
                i64::from(Self::read_u32_le_padded(io))
            };
            if tag == tag1 {
                return size;
            }
            let _ = io.avio_seek(size + (size & 1), 1);
        }
    }

    /// `wav_seek_tag()`: RIFF chunks sit at even offsets relative to the
    /// stream start (`wav->unaligned` compensates a leading odd offset).
    fn wav_seek_tag(&self, io: &mut dyn AvioRead, offset: i64) -> Result<i64, i32> {
        let mut offset = offset;
        if offset < i64::MAX && ((offset + self.state.unaligned) & 1) != 0 {
            offset += 1;
        }
        io.avio_seek(offset, 0)
    }

    /// `ff_get_wav_header` (core WAVEFORMAT/WAVEFORMATEX; extensible GUID
    /// channel-mask + subformat tag supported).
    fn parse_fmt(
        &self,
        io: &mut dyn AvioRead,
        par: &mut rustmpeg_codec_core::codec_par::AVCodecParameters,
        mut size: i64,
        big_endian: bool,
    ) -> Result<(), i32> {
        if size < 14 {
            return Err(AVERROR_INVALIDDATA);
        }
        par.codec_type = AVMEDIA_TYPE_AUDIO;
        let (id, channels, sample_rate, bitrate, block_align);
        if !big_endian {
            id = Self::read_u16_le(io)? as i32;
            if id != 0x0165 {
                channels = Self::read_u16_le(io)? as i32;
                sample_rate = Self::read_u32_le(io)? as i32;
                bitrate = Self::read_u32_le(io)? as u64 * 8;
                block_align = Self::read_u16_le(io)? as i32;
            } else {
                channels = 0;
                sample_rate = 0;
                bitrate = 0;
                block_align = 0;
            }
        } else {
            let mut b2 = [0u8; 2];
            let mut b4 = [0u8; 4];
            io.avio_read(&mut b2)?;
            id = av_rb16(&b2) as i32;
            io.avio_read(&mut b2)?;
            channels = av_rb16(&b2) as i32;
            io.avio_read(&mut b4)?;
            sample_rate = av_rb32(&b4) as i32;
            io.avio_read(&mut b4)?;
            bitrate = av_rb32(&b4) as u64 * 8;
            io.avio_read(&mut b2)?;
            block_align = av_rb16(&b2) as i32;
        }
        par.sample_rate = sample_rate;
        par.block_align = block_align;
        par.bit_rate = bitrate as i64;
        if size == 14 {
            par.bits_per_coded_sample = 8;
        } else if !big_endian {
            par.bits_per_coded_sample = Self::read_u16_le(io)? as i32;
        } else {
            let mut b2 = [0u8; 2];
            io.avio_read(&mut b2)?;
            par.bits_per_coded_sample = av_rb16(&b2) as i32;
        }
        if id == 0xFFFE {
            par.codec_tag = 0;
        } else {
            par.codec_tag = id as u32;
            par.codec_id = ff_wav_codec_get_id_full(par.codec_tag, par.bits_per_coded_sample);
        }
        if size >= 18 && id != 0x0165 {
            let cb_size_raw = Self::read_u16_le(io)? as i64;
            size -= 18;
            let mut cb_size = cb_size_raw.min(size);
            if cb_size >= 22 && id == 0xFFFE {
                // WAVEFORMATEXTENSIBLE: validBits(2) + mask(4) + GUID(16)
                let _valid_bits = Self::read_u16_le(io)?;
                let mask = Self::read_u32_le(io)?;
                let mut guid = [0u8; 16];
                io.avio_read(&mut guid)?;
                let sub = u16::from_le_bytes([guid[0], guid[1]]);
                par.codec_tag = sub as u32;
                par.codec_id = ff_wav_codec_get_id_full(par.codec_tag, par.bits_per_coded_sample);
                par.ch_layout = ChannelLayout {
                    mask: mask as u64,
                    nb_channels: channels,
                };
                cb_size -= 22;
                size -= 22;
            }
            if cb_size > 0 {
                let mut extra = vec![0u8; cb_size as usize];
                io.avio_read(&mut extra)?;
                par.extradata = extra;
                size -= cb_size;
            }
            if size > 0 {
                Self::skip(io, size)?;
            }
        } else if id == 0x0165 && size >= 32 {
            // XMA1: whole rest is extradata
            let n = (size - 4).max(0) as usize;
            let mut extra = vec![0u8; n];
            io.avio_read(&mut extra)?;
            par.extradata = extra;
            par.codec_id = AV_CODEC_ID_XMA1;
        }
        if par.sample_rate <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        if par.codec_id == AV_CODEC_ID_ADPCM_G726 && par.sample_rate != 0 {
            par.bits_per_coded_sample = (par.bit_rate / par.sample_rate as i64) as i32;
        }
        par.ch_layout.nb_channels = if par.ch_layout.mask != 0 {
            par.ch_layout.nb_channels
        } else {
            channels
        };
        if par.ch_layout.mask != 0 && par.ch_layout.nb_channels == 0 {
            par.ch_layout.nb_channels = par.ch_layout.mask.count_ones() as i32;
        }
        // Upstream ff_get_wav_header leaves the layout mask unset (0) for
        // plain WAVEFORMATEX -- only WAVEFORMATEXTENSIBLE carries a mask.
        // (Consumers that need a mask derive av_channel_layout_default.)
        par.format = pcm_format_for(par.codec_id);
        Ok(())
    }

    /// `ffio_read_size()`: read exactly `buf.len()` bytes; a short read is
    /// `AVERROR_INVALIDDATA` (the C helper returns the underlying error when
    /// negative, but `AVIOContext` short reads surface as EOF/0).
    fn read_size(io: &mut dyn AvioRead, buf: &mut [u8]) -> Result<(), i32> {
        match io.avio_read(buf) {
            Ok(n) if n == buf.len() => Ok(()),
            Err(e) if e != AVERROR_EOF => Err(e),
            _ => Err(AVERROR_INVALIDDATA),
        }
    }

    /// `wav_parse_xma2_tag()`: parse an `XMA2` chunk (Xbox 360 XMA2 WAV).
    ///
    /// Only the first `fmt `/`XMA2` tag seen is parsed (see the header loop),
    /// so an `XMA2` chunk after `fmt ` is ignored exactly like upstream. The
    /// whole payload is copied to the codec extradata (upstream seeks back and
    /// calls `ff_get_extradata`).
    fn parse_xma2(
        io: &mut dyn AvioRead,
        st: &mut rustmpeg_format_core::context::AVStream,
        size: i64,
    ) -> Result<(), i32> {
        if size < 36 {
            return Err(AVERROR_INVALIDDATA);
        }
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.codec_id = AV_CODEC_ID_XMA2;
        // ffstream(st)->need_parsing = AVSTREAM_PARSE_FULL_RAW;
        let version = Self::read_u8(io);
        if version != 3 && version != 4 {
            return Err(AVERROR_INVALIDDATA);
        }
        let num_streams = Self::read_u8(io);
        if size != 32 + if version == 3 { 0 } else { 8 } + 4 * i64::from(num_streams) {
            return Err(AVERROR_INVALIDDATA);
        }
        Self::skip(io, 10)?;
        st.codecpar.sample_rate = Self::read_u32_be(io) as i32;
        if version == 4 {
            Self::skip(io, 8)?;
        }
        Self::skip(io, 4)?;
        st.duration = i64::from(Self::read_u32_be(io));
        Self::skip(io, 8)?;

        let mut channels = 0i32;
        for _ in 0..num_streams {
            channels += i32::from(Self::read_u8(io));
            Self::skip(io, 3)?;
        }
        st.codecpar.ch_layout = ChannelLayout {
            mask: 0,
            nb_channels: channels,
        };

        if st.codecpar.ch_layout.nb_channels <= 0 || st.codecpar.sample_rate <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        // avpriv_set_pts_info(st, 64, 1, sample_rate) is applied by the
        // caller from the final codecpar (time_base = 1/sample_rate).

        io.avio_seek(-size, 1)?;
        let mut extra = vec![0u8; size as usize];
        Self::read_size(io, &mut extra)?;
        st.codecpar.extradata = extra;
        Ok(())
    }
}

fn default_channel_mask(nb: i32) -> u64 {
    // libavutil/channel_layout.c av_channel_layout_default (native order):
    // 1: FC, 2: FL|FR, 3: FL|FR|FC, 4: FL|FR|FC|LFE, 5: FL|FR|FC|LFE|BL,
    // 6: FL|FR|FC|LFE|BL|BR, 7: +BC, 8: +SL|SR ...
    const BACK: [u64; 9] = [
        0,
        0x4,        // FC (bit 2)
        0x3,        // FL|FR
        0x3 | 0x4,  // +FC
        0x3 | 0x4 | 0x8, // +LFE (bit 3)
        0x3 | 0x4 | 0x8 | 0x10, // +BL (bit 4)
        0x3 | 0x4 | 0x8 | 0x10 | 0x20, // +BR (bit 5)
        0x3 | 0x4 | 0x8 | 0x10 | 0x20 | 0x200, // +BC (bit 9)
        0x3 | 0x4 | 0x8 | 0x10 | 0x20 | 0x200 | 0x2000 | 0x1000, // +SL|SR
    ];
    if nb >= 0 && (nb as usize) < BACK.len() {
        BACK[nb as usize]
    } else {
        (1u64 << nb.min(63)) - 1
    }
}

/// C string view of `bytes`: everything up to the first NUL (lossy UTF-8).
fn c_string(bytes: &[u8]) -> String {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).into_owned()
}

fn pcm_format_for(codec_id: i32) -> i32 {
    use rustmpeg_util::*;
    match codec_id {
        AV_CODEC_ID_PCM_S16LE | AV_CODEC_ID_PCM_S16BE => AV_SAMPLE_FMT_S16,
        AV_CODEC_ID_PCM_S32LE | AV_CODEC_ID_PCM_S32BE => AV_SAMPLE_FMT_S32,
        AV_CODEC_ID_PCM_S64LE | AV_CODEC_ID_PCM_S64BE => AV_SAMPLE_FMT_S64,
        AV_CODEC_ID_PCM_U8 => AV_SAMPLE_FMT_U8,
        AV_CODEC_ID_PCM_F32LE | AV_CODEC_ID_PCM_F32BE => AV_SAMPLE_FMT_FLT,
        AV_CODEC_ID_PCM_F64LE | AV_CODEC_ID_PCM_F64BE => AV_SAMPLE_FMT_DBL,
        AV_CODEC_ID_PCM_S24LE | AV_CODEC_ID_PCM_S24BE => AV_SAMPLE_FMT_S32,
        x if (278..=330).contains(&x) => -1, // other PCM variants: filled by decoder open
        _ => AV_SAMPLE_FMT_NONE,
    }
}

/// `ff_wav_codec_get_id(tag, bps)` = tag lookup + PCM bps refinement.
pub fn ff_wav_codec_get_id_full(tag: u32, bps: i32) -> i32 {
    let id = wav_codec_get_id(tag);
    if id <= 0 {
        return id;
    }
    if id == AV_CODEC_ID_PCM_S16LE {
        return ff_get_pcm_codec_id(bps, false, false, !1);
    }
    if id == AV_CODEC_ID_PCM_F32LE {
        return ff_get_pcm_codec_id(bps, true, false, 0);
    }
    if id == AV_CODEC_ID_ADPCM_IMA_WAV && bps == 8 {
        return AV_CODEC_ID_ADPCM_ZORK;
    }
    id
}

/// `ff_get_pcm_codec_id(bps, flt, be, sflags)` (libavformat/utils.c).
pub fn ff_get_pcm_codec_id(bps_in: i32, flt: bool, be: bool, sflags: i32) -> i32 {
    if bps_in <= 0 || bps_in > 64 {
        return AV_CODEC_ID_NONE;
    }
    if flt {
        return match bps_in {
            32 => {
                if be { AV_CODEC_ID_PCM_F32BE } else { AV_CODEC_ID_PCM_F32LE }
            }
            64 => {
                if be { AV_CODEC_ID_PCM_F64BE } else { AV_CODEC_ID_PCM_F64LE }
            }
            _ => AV_CODEC_ID_NONE,
        };
    }
    let bps = (bps_in + 7) >> 3;
    if sflags & (1 << (bps - 1)) != 0 {
        return match bps {
            1 => AV_CODEC_ID_PCM_S8,
            2 => {
                if be { AV_CODEC_ID_PCM_S16BE } else { AV_CODEC_ID_PCM_S16LE }
            }
            3 => {
                if be { AV_CODEC_ID_PCM_S24BE } else { AV_CODEC_ID_PCM_S24LE }
            }
            4 => {
                if be { AV_CODEC_ID_PCM_S32BE } else { AV_CODEC_ID_PCM_S32LE }
            }
            8 => {
                if be { AV_CODEC_ID_PCM_S64BE } else { AV_CODEC_ID_PCM_S64LE }
            }
            _ => AV_CODEC_ID_NONE,
        };
    }
    match bps {
        1 => AV_CODEC_ID_PCM_U8,
        2 => {
            if be { AV_CODEC_ID_PCM_U16BE } else { AV_CODEC_ID_PCM_U16LE }
        }
        3 => {
            if be { AV_CODEC_ID_PCM_U24BE } else { AV_CODEC_ID_PCM_U24LE }
        }
        4 => {
            if be { AV_CODEC_ID_PCM_U32BE } else { AV_CODEC_ID_PCM_U32LE }
        }
        _ => AV_CODEC_ID_NONE,
    }
}

impl InputFormat for WavDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        Self::probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "wav"
    }

    fn long_name(&self) -> &'static str {
        "WAV / WAVE (Waveform Audio)"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        self.state.unaligned = io.avio_tell() & 1;
        let tag = Self::read_u32_le(io)?;
        let mut rf64 = false;
        let mut bw64 = false;
        let mut data_size: i64 = 0;
        let mut sample_count: i64 = 0;
        match tag {
            x if x == mktag(b'R', b'I', b'F', b'F') as u32 => {}
            x if x == mktag(b'R', b'I', b'F', b'X') as u32 => {
                self.state.rifx = true;
            }
            x if x == mktag(b'R', b'F', b'6', b'4') as u32 => {
                rf64 = true;
            }
            x if x == mktag(b'B', b'W', b'6', b'4') as u32 => {
                bw64 = true;
            }
            _ => return Err(AVERROR_INVALIDDATA),
        }
        let _riff_size = Self::read_u32_le(io)?;
        let fmt_tag = Self::read_u32_le(io)?;
        if fmt_tag != mktag(b'W', b'A', b'V', b'E') as u32 {
            return Err(AVERROR_INVALIDDATA);
        }
        if rf64 || bw64 {
            let t = Self::read_u32_le(io)?;
            if t != mktag(b'd', b's', b'6', b'4') as u32 {
                return Err(AVERROR_INVALIDDATA);
            }
            let size = Self::read_u32_le(io)? as i64;
            if size < 24 {
                return Err(AVERROR_INVALIDDATA);
            }
            let _riff64 = Self::read_u64_le(io)?;
            data_size = Self::read_u64_le(io)? as i64;
            sample_count = Self::read_u64_le(io)? as i64;
            if data_size < 0 || sample_count < 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            Self::skip(io, size - 24)?;
        }

        let st_idx = ctx.streams.len();
        ctx.new_stream();
        ctx.streams[st_idx].codecpar.codec_type = AVMEDIA_TYPE_AUDIO;

        let mut got_fmt = false;
        let mut got_xma2 = false;
        let mut data_ofs: i64 = -1;
        let filesize = io.avio_size();
        loop {
            let mut tagb = [0u8; 4];
            let n = io.avio_read(&mut tagb)?;
            if n < 4 {
                break;
            }
            let size_raw = match Self::read_u32_le(io) {
                Ok(v) => v,
                Err(_) => break,
            };
            // next_tag(): the chunk size is big-endian for RIFX.
            let size = if self.state.rifx {
                size_raw.swap_bytes() as i64
            } else {
                size_raw as i64
            };
            let data_pos = io.avio_tell();
            let mut next_tag_ofs = data_pos + size + (size & 1);
            let tag4 = &tagb;
            if tag4 == b"fmt " {
                // only parse the first 'fmt ' tag found (unless XMA2 came first)
                if !got_xma2 && !got_fmt {
                    self.parse_fmt(io, &mut ctx.streams[st_idx].codecpar, size, self.state.rifx)?;
                }
                // upstream warns when got_fmt was already set: "found more than one 'fmt ' tag"
                got_fmt = true;
            } else if tag4 == b"XMA2" {
                // only parse the first 'XMA2' tag found
                if !got_fmt && !got_xma2 {
                    Self::parse_xma2(io, &mut ctx.streams[st_idx], size)?;
                }
                // upstream warns when got_xma2 was already set: "found more than one 'XMA2' tag"
                got_xma2 = true;
            } else if tag4 == b"data" {
                if rf64 || bw64 {
                    self.state.data_end = data_pos.saturating_add(data_size);
                    next_tag_ofs = self.state.data_end.saturating_add(data_size & 1);
                } else if size > 0 && size != 0xFFFF_FFFF {
                    data_size = size;
                    self.state.data_end = data_pos + size;
                    next_tag_ofs = self.state.data_end + (size & 1);
                } else {
                    // Ignoring maximum wav data size, file may be invalid.
                    data_size = 0;
                    self.state.data_end = i64::MAX;
                    next_tag_ofs = i64::MAX;
                }
                data_ofs = data_pos;
                // Keep scanning for footer metadata when the source is
                // seekable, except for an unknown-size plain RIFF data chunk
                // (upstream: `!(rf64 && !bw64) && !size` -> break_loop).
                if !(rf64 && !bw64) && size == 0 {
                    break;
                }
            } else if tag4 == b"fact" {
                // `if (!sample_count) sample_count = avio_rl32/rb32(pb);`
                if sample_count == 0 {
                    sample_count = if self.state.rifx {
                        i64::from(Self::read_u32_be(io))
                    } else {
                        i64::from(Self::read_u32_le_padded(io))
                    };
                }
            } else if tag4 == b"LIST" || tag4 == b"list" {
                if size < 4 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let list_type = Self::read_u32_le(io)?;
                if list_type == mktag(b'I', b'N', b'F', b'O') as u32 {
                    // Upstream ignores ff_read_riff_info's return value.
                    let _ = crate::riff_info::read_riff_info(io, &mut ctx.metadata, size - 4);
                } else if list_type == mktag(b'a', b'd', b't', b'l') as u32 {
                    // 'adtl' cue labels only attach to chapters an earlier
                    // 'cue ' chunk created.
                    if !ctx.chapters.is_empty() {
                        let mut eof = false;
                        while io.avio_tell() < next_tag_ofs && !eof {
                            let mut cue_label = [0u8; 512];
                            if crate::chapters::rl32_eof(io, &mut eof)
                                != mktag(b'l', b'a', b'b', b'l') as u32
                            {
                                break;
                            }
                            let sub_size = crate::chapters::rl32_eof(io, &mut eof);
                            if sub_size < 5 {
                                break;
                            }
                            let id = crate::chapters::rl32_eof(io, &mut eof);
                            crate::chapters::avio_get_str(
                                io,
                                sub_size.wrapping_sub(4) as i32,
                                &mut cue_label,
                                &mut eof,
                            );
                            // avio_skip(pb, avio_tell(pb) & 1): absolute parity.
                            let pos = io.avio_tell();
                            if pos & 1 != 0 {
                                let _ = io.avio_seek(1, 1);
                            }
                            let label = c_string(&cue_label);
                            for ch in &mut ctx.chapters {
                                if ch.id == i64::from(id) {
                                    crate::chapters::dict_set(
                                        &mut ch.metadata,
                                        "title",
                                        Some(&label),
                                    );
                                    break;
                                }
                            }
                        }
                    }
                }
                // 'id3 '/'ID3 ' chunks are not modelled.
            } else if tag4 == b"bext" {
                crate::bext::read_bext_tag(io, &mut ctx.metadata, size)?;
            } else if tag4 == b"SMV0" {
                if !got_fmt {
                    // "found no 'fmt ' tag before the 'SMV0' tag"
                    return Err(AVERROR_INVALIDDATA);
                }
                // SMV file, a wav file with video appended.
                if size != i64::from(mktag(b'0', b'2', b'0', b'0') as u32) {
                    // "Unknown SMV version found": upstream goto break_loop.
                    break;
                }
                self.state.smv_given_first = false;
                let vst = ctx.streams.len();
                ctx.new_stream();
                self.state.vst = Some(vst);
                let _ = Self::read_u8(io); // avio_r8(pb): version byte
                ctx.streams[vst].id = 1;
                ctx.streams[vst].codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
                ctx.streams[vst].codecpar.codec_id = AV_CODEC_ID_SMVJPEG;
                ctx.streams[vst].codecpar.width = Self::read_u24_le(io) as i32;
                ctx.streams[vst].codecpar.height = Self::read_u24_le(io) as i32;
                // ff_alloc_extradata(vst->codecpar, 4)
                ctx.streams[vst].codecpar.extradata = vec![0u8; 4];
                let s = Self::read_u24_le(io);
                self.state.smv_data_ofs = io.avio_tell() + (i64::from(s) - 5) * 3;
                let _ = Self::read_u24_le(io);
                self.state.smv_block_size = Self::read_u24_le(io) as i32;
                if self.state.smv_block_size == 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
                // avpriv_set_pts_info(vst, 32, 1, avio_rl24(pb))
                let rate = Self::read_u24_le(io) as i32;
                ctx.streams[vst].time_base = AVRational::new(1, rate);
                ctx.streams[vst].pts_wrap_bits = 32;
                ctx.streams[vst].duration = i64::from(Self::read_u24_le(io));
                let _ = Self::read_u24_le(io);
                let _ = Self::read_u24_le(io);
                self.state.smv_frames_per_jpeg = Self::read_u24_le(io) as i32;
                if self.state.smv_frames_per_jpeg > 65536 {
                    // "too many frames per jpeg"
                    return Err(AVERROR_INVALIDDATA);
                }
                // AV_WL32(vst->codecpar->extradata, smv_frames_per_jpeg)
                let fpj = (self.state.smv_frames_per_jpeg as u32).to_le_bytes();
                ctx.streams[vst].codecpar.extradata.copy_from_slice(&fpj);
                break;
            } else if tag4 == b"cue " {
                let sample_rate = ctx.streams[st_idx].codecpar.sample_rate;
                if size >= 4 && got_fmt && sample_rate > 0 {
                    let tb = AVRational::new(1, sample_rate);
                    let mut eof = false;
                    let nb_cues = crate::chapters::rl32_eof(io, &mut eof);
                    if size >= i64::from(nb_cues) * 24 + 4 {
                        for _ in 0..nb_cues {
                            let id = crate::chapters::rl32_eof(io, &mut eof);
                            if eof {
                                return Err(AVERROR_INVALIDDATA);
                            }
                            // dwPosition, dwBlockAlign, dwDataChunkId, dwChunkStart
                            let _ = io.avio_seek(16, 1);
                            let offset = crate::chapters::rl32_eof(io, &mut eof);
                            if crate::chapters::new_chapter(
                                ctx,
                                &mut self.state.chapter_ids,
                                i64::from(id),
                                tb,
                                i64::from(offset),
                                AV_NOPTS_VALUE,
                                None,
                            )
                            .is_none()
                            {
                                return Err(averror(12)); // AVERROR(ENOMEM)
                            }
                        }
                    }
                }
            }
            // seek to next tag unless we know that we'll run into EOF
            if (filesize > 0 && next_tag_ofs >= filesize)
                || self.wav_seek_tag(io, next_tag_ofs).is_err()
            {
                break;
            }
        }
        if !got_fmt && !got_xma2 {
            return Err(AVERROR_INVALIDDATA);
        }
        if data_ofs < 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        io.avio_seek(data_ofs, 0)?;
        // time_base = 1/sample_rate (avpriv_set_pts_info 64-bit ts)
        let sr = ctx.streams[st_idx].codecpar.sample_rate;
        ctx.streams[st_idx].time_base = AVRational::new(1, sr);
        // wavdec.c: reject absurd data sizes before they are shifted.
        if data_size > (i64::MAX >> 3) {
            // "Data size ... is too large"
            data_size = 0;
        }
        {
            let par = &ctx.streams[st_idx].codecpar;
            let channels = i64::from(par.ch_layout.nb_channels);
            // Some files store the sample count summed over all channels.
            // Detect that from the average bitrate and divide it out.
            if par.bit_rate > 0
                && data_size > 0
                && par.sample_rate > 0
                && sample_count > 0
                && par.ch_layout.nb_channels > 1
                && sample_count % channels == 0
            {
                // C: fabs(8.0 * data_size * channels * sample_rate /
                //         sample_count / bit_rate - 1.0) < 0.3
                let ratio = 8.0 * data_size as f64 * channels as f64
                    * f64::from(par.sample_rate)
                    / sample_count as f64
                    / par.bit_rate as f64;
                if (ratio - 1.0).abs() < 0.3 {
                    sample_count /= channels;
                }
            }
            // Ignore a sample count that cannot fit the data at all.
            if data_size > 0
                && sample_count != 0
                && par.ch_layout.nb_channels != 0
                && (data_size << 3) / sample_count / channels
                    > i64::from(par.bits_per_coded_sample) + 1
            {
                // "ignoring wrong sample_count"
                sample_count = 0;
            }
            // G.729 hack (Ticket4577).
            if par.codec_id == AV_CODEC_ID_G729
                && sample_count != 0
                && (data_size << 3) > sample_count
            {
                sample_count = 0;
            }
            // Derive the sample count from the data size for uncompressed
            // formats (or when no fact count was stored).
            if sample_count == 0 || av_get_exact_bits_per_sample(par.codec_id) > 0 {
                let bits = av_get_bits_per_sample(par.codec_id);
                if par.ch_layout.nb_channels != 0
                    && data_size != 0
                    && bits != 0
                    && self.state.data_end <= filesize
                {
                    sample_count = ((data_size << 3) as u64
                        / (par.ch_layout.nb_channels as u64 * bits as u64))
                        as i64;
                }
            }
        }
        // Upstream only assigns a non-zero count; the XMA2 tag sets
        // st->duration directly and must not be clobbered by a zero.
        if sample_count != 0 {
            ctx.streams[st_idx].duration = sample_count;
        }
        ctx.streams[st_idx].start_time = 0;
        // XMA1/XMA2 packets are fixed 2048-byte blocks (wavdec.c).
        if ctx.streams[st_idx].codecpar.codec_id == AV_CODEC_ID_XMA1
            || ctx.streams[st_idx].codecpar.codec_id == AV_CODEC_ID_XMA2
        {
            ctx.streams[st_idx].codecpar.block_align = 2048;
        }
        self.state.data_ofs = data_ofs;
        if self.state.data_end > filesize && filesize > 0 {
            self.state.data_end = filesize;
        }
        // ff_metadata_conv_ctx(s, NULL, wav_metadata_conv):
        // bext names first, then the RIFF INFO names.
        crate::bext::wav_metadata_to_generic(&mut ctx.metadata);
        crate::riff_info::metadata_to_generic(&mut ctx.metadata);
        self.state.started = true;
        ctx.format_name = "wav".to_string();
        ctx.format_long_name = "WAV / WAVE (Waveform Audio)".to_string();
        Ok(())
    }

    fn read_packet(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<AVPacket, i32> {
        'smv: loop {
            // ---- SMV interleaving (wavdec.c) ----
            if self.state.smv_data_ofs > 0 {
                let audio_tb = ctx.streams[0].time_base;
                let audio_dts = i64::from(self.state.audio_cur_dts as i32);
                let video_dts = i64::from(self.state.video_cur_dts as i32);
                if audio_dts != AV_NOPTS_VALUE && video_dts != AV_NOPTS_VALUE {
                    // We always return a video frame first to get the pixel
                    // format first.
                    self.state.smv_last_stream = if self.state.smv_given_first {
                        match self.state.vst {
                            Some(vst) => av_compare_ts(
                                video_dts,
                                ctx.streams[vst].time_base,
                                audio_dts,
                                audio_tb,
                            ) > 0,
                            None => false,
                        }
                    } else {
                        false
                    };
                    self.state.smv_given_first = true;
                }
                let mut last = !self.state.smv_last_stream;
                last |= self.state.audio_eof;
                last &= !self.state.smv_eof;
                self.state.smv_last_stream = last;
                if last {
                    let old_pos = io.avio_tell();
                    let new_pos = self.state.smv_data_ofs.saturating_add(
                        i64::from(self.state.smv_block) * i64::from(self.state.smv_block_size),
                    );
                    let ret = if io.avio_seek(new_pos, 0).is_err() {
                        Err(AVERROR_EOF)
                    } else {
                        let size = Self::read_u24_le(io);
                        if size > self.state.smv_block_size as u32 {
                            Err(AVERROR_EOF)
                        } else {
                            Self::av_get_packet(io, i64::from(size)).map(|mut pkt| {
                                pkt.pos -= 3;
                                pkt.pts = i64::from(self.state.smv_block)
                                    * i64::from(self.state.smv_frames_per_jpeg);
                                pkt.duration = i64::from(self.state.smv_frames_per_jpeg);
                                self.state.smv_block += 1;
                                let vst = self.state.vst.unwrap_or(0);
                                pkt.stream_index = vst as i32;
                                pkt.dts = pkt.pts;
                                pkt.time_base = ctx.streams[vst].time_base;
                                pkt
                            })
                        }
                    };
                    let _ = io.avio_seek(old_pos, 0);
                    match ret {
                        Err(AVERROR_EOF) => {
                            self.state.smv_eof = true;
                            continue 'smv; // goto smv_retry
                        }
                        Ok(pkt) => {
                            // FFStream.cur_dts after compute_pkt_fields.
                            self.state.video_cur_dts =
                                pkt.pts.saturating_add(pkt.duration);
                            return Ok(pkt);
                        }
                        Err(e) => return Err(e),
                    }
                }
            }

            // ---- audio packet (wavdec.c) ----
            let pos = io.avio_tell();
            let mut left = self.state.data_end - pos;
            if self.state.ignore_length {
                left = i64::from(i32::MAX);
            }
            if left <= 0 {
                left = self.find_tag(io, mktag(b'd', b'a', b't', b'a') as u32);
                if left < 0 {
                    self.state.audio_eof = true;
                    if self.state.smv_data_ofs > 0 && !self.state.smv_eof {
                        continue 'smv; // goto smv_retry
                    }
                    return Err(AVERROR_EOF);
                }
                if i64::MAX - left < io.avio_tell() {
                    return Err(AVERROR_INVALIDDATA);
                }
                self.state.data_end = io.avio_tell() + left;
            }
            let st = &ctx.streams[0];
            let ba = st.codecpar.block_align;
            let max_size = default_packet_size(&st.codecpar);
            let mut size = max_size.min(MAX_PACKET).min(left);
            if ba > 1 {
                if size < ba as i64 {
                    size = ba as i64;
                }
                size = (size / ba as i64) * ba as i64;
                if size == 0 {
                    size = ba as i64;
                }
            }
            size = size.min(left);
            let mut pkt = Self::av_get_packet(io, size)?;
            pkt.stream_index = 0;
            // This port additionally reports the running sample position and
            // the packet duration (upstream leaves both to the generic demux
            // layer's compute_pkt_fields).
            pkt.pts = self.state.pts_accum;
            pkt.dts = self.state.pts_accum;
            if ba > 0 {
                pkt.duration = pkt.size() as i64 / i64::from(ba);
            }
            pkt.time_base = st.time_base;
            pkt.flags = rustmpeg_util::pkt_flag::KEY;
            self.state.pts_accum += pkt.duration;
            // FFStream.cur_dts after compute_pkt_fields: the audio stream stays
            // relative to RELATIVE_TS_BASE.
            self.state.audio_cur_dts = RELATIVE_TS_BASE.saturating_add(self.state.pts_accum);
            return Ok(pkt);
        }
    }

    fn read_seek(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead, ts: i64, by_bytes: bool) -> Result<(), i32> {
        // wavdec.c: wav->smv_eof = 0; wav->audio_eof = 0;
        self.state.smv_eof = false;
        self.state.audio_eof = false;
        // Upstream also takes a stream_index; this trait's read_seek has no
        // stream selector, so the SMV timestamp is always converted from the
        // audio stream (upstream's stream_index == 0 case).
        if self.state.smv_data_ofs > 0 {
            if let Some(vst) = self.state.vst {
                let smv_timestamp =
                    rustmpeg_util::av_rescale_q(ts, ctx.streams[0].time_base, ctx.streams[vst].time_base);
                if self.state.smv_frames_per_jpeg > 0 {
                    self.state.smv_block =
                        (smv_timestamp / i64::from(self.state.smv_frames_per_jpeg)) as i32;
                }
            }
        }
        // Compressed streams use generic seeking with dynamically generated
        // indexes upstream (return -1 to the caller's seek).
        match ctx.streams[0].codecpar.codec_id {
            AV_CODEC_ID_MP2
            | AV_CODEC_ID_MP3
            | AV_CODEC_ID_AC3
            | AV_CODEC_ID_DTS
            | AV_CODEC_ID_XMA2 => return Err(-1),
            _ => {}
        }
        // ff_pcm_read_seek analogue: align to block boundary from data start.
        let st = &ctx.streams[0];
        let ba = st.codecpar.block_align.max(1) as i64;
        let byte_pos = if by_bytes {
            ts
        } else {
            ts.saturating_mul(ba)
        };
        let aligned = byte_pos / ba * ba;
        let target = self.state.data_ofs + aligned;
        if target < self.state.data_ofs || target > self.state.data_end {
            return Err(-22);
        }
        io.avio_seek(target, 0)?;
        self.state.pts_accum = aligned / ba;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_format_core::avio::MemoryIo;
    use rustmpeg_util::AV_SAMPLE_FMT_S16;

    fn test_wav_bytes() -> Vec<u8> {
        // RIFF/WAVE fmt(16) PCM s16le mono 8000Hz + fact? (no: PCM tag 1 -> no fact) + data 8 samples
        let mut v = Vec::new();
        v.extend_from_slice(b"RIFF");
        v.extend_from_slice(&u32::MAX.to_le_bytes()); // patched size (reader ignores)
        v.extend_from_slice(b"WAVE");
        v.extend_from_slice(b"fmt ");
        v.extend_from_slice(&16u32.to_le_bytes());
        v.extend_from_slice(&1u16.to_le_bytes()); // PCM
        v.extend_from_slice(&1u16.to_le_bytes()); // mono
        v.extend_from_slice(&8000u32.to_le_bytes());
        v.extend_from_slice(&16000u32.to_le_bytes()); // byte rate
        v.extend_from_slice(&2u16.to_le_bytes()); // block align
        v.extend_from_slice(&16u16.to_le_bytes()); // bits
        v.extend_from_slice(b"data");
        let samples: [i16; 8] = [0, 1000, -1000, 32767, -32768, 12345, -2222, 0];
        let mut data = Vec::new();
        for s in samples {
            data.extend_from_slice(&s.to_le_bytes());
        }
        v.extend_from_slice(&(data.len() as u32).to_le_bytes());
        v.extend_from_slice(&data);
        v
    }

    #[test]
    fn probe_scores() {
        let wav = test_wav_bytes();
        assert_eq!(WavDemuxer::probe_bytes(&wav), 99);
        assert_eq!(WavDemuxer::probe_bytes(b"not a wav file at all........."), 0);
        assert_eq!(WavDemuxer::probe_bytes(&wav[..10]), 0);
    }

    #[test]
    fn header_and_packets() {
        let wav = test_wav_bytes();
        let mut demux = WavDemuxer::new();
        let mut ctx = AVFormatContext::new("test.wav");
        let mut io = MemoryIo::from_slice(&wav);
        demux.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(ctx.streams.len(), 1);
        let par = &ctx.streams[0].codecpar;
        assert_eq!(par.codec_id, AV_CODEC_ID_PCM_S16LE);
        assert_eq!(par.sample_rate, 8000);
        assert_eq!(par.ch_layout.nb_channels, 1);
        assert_eq!(par.format, AV_SAMPLE_FMT_S16);
        assert_eq!(par.block_align, 2);
        let p1 = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p1.pts, 0);
        assert_eq!(p1.duration, 8);
        assert_eq!(p1.data().len(), 16);
        assert_eq!(demux.read_packet(&mut ctx, &mut io).unwrap_err(), AVERROR_EOF);
    }

    #[test]
    fn seek_packet() {
        let wav = test_wav_bytes();
        let mut demux = WavDemuxer::new();
        let mut ctx = AVFormatContext::new("test.wav");
        let mut io = MemoryIo::from_slice(&wav);
        demux.read_header(&mut ctx, &mut io).unwrap();
        demux.read_packet(&mut ctx, &mut io).unwrap(); // drain (8 samples, one packet)
        demux.read_seek(&mut ctx, &mut io, 4, false).unwrap();
        let p = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.pts, 4);
        assert_eq!(p.duration, 4);
    }

    #[test]
    fn tags_and_pcm_ids() {
        assert_eq!(ff_wav_codec_get_id_full(0x0001, 16), AV_CODEC_ID_PCM_S16LE);
        // 8-bit tag 1 is unsigned PCM (the signed mask misses bps-byte 1).
        assert_eq!(ff_wav_codec_get_id_full(0x0001, 8), AV_CODEC_ID_PCM_U8);
        assert_eq!(ff_wav_codec_get_id_full(0x0001, 24), AV_CODEC_ID_PCM_S24LE);
        assert_eq!(ff_wav_codec_get_id_full(0x0003, 32), AV_CODEC_ID_PCM_F32LE);
        assert_eq!(ff_wav_codec_get_id_full(0x0055, 0), AV_CODEC_ID_MP3);
        assert_eq!(ff_get_pcm_codec_id(0, false, false, !1), AV_CODEC_ID_NONE);
        assert_eq!(ff_get_pcm_codec_id(32, true, true, 0), AV_CODEC_ID_PCM_F32BE);
    }

    /// XMA2 chunk payload: `wav_parse_xma2_tag` layout for `version`
    /// 3 (`32 + 4*streams`) or 4 (`40 + 4*streams`).
    fn xma2_payload(version: u8, channels: &[u8]) -> Vec<u8> {
        let mut p = Vec::new();
        p.push(version);
        p.push(channels.len() as u8);
        p.extend_from_slice(&[0u8; 10]);
        p.extend_from_slice(&48000u32.to_be_bytes());
        if version == 4 {
            p.extend_from_slice(&[0u8; 8]);
        }
        p.extend_from_slice(&[0u8; 4]);
        p.extend_from_slice(&960u32.to_be_bytes());
        p.extend_from_slice(&[0u8; 8]);
        for &c in channels {
            p.push(c);
            p.extend_from_slice(&[0u8; 3]);
        }
        p
    }

    fn build_wav_with(extra: &[(&[u8; 4], &[u8])]) -> Vec<u8> {
        let mut v = Vec::new();
        v.extend_from_slice(b"RIFF");
        v.extend_from_slice(&u32::MAX.to_le_bytes());
        v.extend_from_slice(b"WAVE");
        for (tag, payload) in extra {
            v.extend_from_slice(*tag);
            v.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            v.extend_from_slice(payload);
            if payload.len() & 1 != 0 {
                v.push(0);
            }
        }
        let mut fmt = Vec::new();
        fmt.extend_from_slice(&1u16.to_le_bytes()); // PCM
        fmt.extend_from_slice(&1u16.to_le_bytes()); // mono
        fmt.extend_from_slice(&8000u32.to_le_bytes());
        fmt.extend_from_slice(&16000u32.to_le_bytes());
        fmt.extend_from_slice(&2u16.to_le_bytes());
        fmt.extend_from_slice(&16u16.to_le_bytes());
        v.extend_from_slice(b"fmt ");
        v.extend_from_slice(&(fmt.len() as u32).to_le_bytes());
        v.extend_from_slice(&fmt);
        v.extend_from_slice(b"data");
        v.extend_from_slice(&4u32.to_le_bytes());
        v.extend_from_slice(&[0u8; 4]);
        v
    }

    #[test]
    fn xma2_before_fmt_sets_stream() {
        let payload = xma2_payload(3, &[2]);
        assert_eq!(payload.len(), 36);
        let wav = build_wav_with(&[(b"XMA2", &payload)]);
        let mut demux = WavDemuxer::new();
        let mut ctx = AVFormatContext::new("x.wav");
        let mut io = MemoryIo::from_slice(&wav);
        demux.read_header(&mut ctx, &mut io).unwrap();
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_XMA2);
        assert_eq!(st.codecpar.sample_rate, 48000);
        assert_eq!(st.codecpar.ch_layout.nb_channels, 2);
        assert_eq!(st.codecpar.block_align, 2048);
        assert_eq!(st.codecpar.extradata, payload);
        assert_eq!(st.duration, 960);
        assert_eq!(st.time_base, AVRational::new(1, 48000));
    }

    #[test]
    fn xma2_version4_sums_stream_channels() {
        let payload = xma2_payload(4, &[1, 3]);
        assert_eq!(payload.len(), 40 + 8);
        let wav = build_wav_with(&[(b"XMA2", &payload)]);
        let mut demux = WavDemuxer::new();
        let mut ctx = AVFormatContext::new("x.wav");
        let mut io = MemoryIo::from_slice(&wav);
        demux.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(ctx.streams[0].codecpar.codec_id, AV_CODEC_ID_XMA2);
        assert_eq!(ctx.streams[0].codecpar.ch_layout.nb_channels, 4);
        assert_eq!(ctx.streams[0].codecpar.sample_rate, 48000);
    }

    #[test]
    fn xma2_after_fmt_is_ignored() {
        // The first of fmt/XMA2 wins: a later XMA2 leaves the PCM stream alone.
        let payload = xma2_payload(3, &[2]);
        let mut v = Vec::new();
        v.extend_from_slice(b"RIFF");
        v.extend_from_slice(&u32::MAX.to_le_bytes());
        v.extend_from_slice(b"WAVE");
        let mut fmt = Vec::new();
        fmt.extend_from_slice(&1u16.to_le_bytes());
        fmt.extend_from_slice(&1u16.to_le_bytes());
        fmt.extend_from_slice(&8000u32.to_le_bytes());
        fmt.extend_from_slice(&16000u32.to_le_bytes());
        fmt.extend_from_slice(&2u16.to_le_bytes());
        fmt.extend_from_slice(&16u16.to_le_bytes());
        v.extend_from_slice(b"fmt ");
        v.extend_from_slice(&(fmt.len() as u32).to_le_bytes());
        v.extend_from_slice(&fmt);
        v.extend_from_slice(b"XMA2");
        v.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        v.extend_from_slice(&payload);
        v.extend_from_slice(b"data");
        v.extend_from_slice(&4u32.to_le_bytes());
        v.extend_from_slice(&[0u8; 4]);
        let mut demux = WavDemuxer::new();
        let mut ctx = AVFormatContext::new("x.wav");
        let mut io = MemoryIo::from_slice(&v);
        demux.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(ctx.streams[0].codecpar.codec_id, AV_CODEC_ID_PCM_S16LE);
        assert_eq!(ctx.streams[0].codecpar.block_align, 2);
        assert_eq!(ctx.streams[0].codecpar.sample_rate, 8000);
    }

    #[test]
    fn xma2_invalid_payloads_are_invalid_data() {
        let mut bad_version = xma2_payload(5, &[2]);
        bad_version[0] = 5;
        let cases: Vec<Vec<u8>> = vec![
            // size < 36
            xma2_payload(3, &[2])[..35].to_vec(),
            // unsupported version (neither 3 nor 4)
            bad_version,
            // size mismatch: v3 payload with an extra stream byte
            {
                let mut p = xma2_payload(3, &[2]);
                p.push(0);
                p
            },
            // no channels
            xma2_payload(3, &[0]),
        ];
        for payload in cases {
            let wav = build_wav_with(&[(b"XMA2", &payload)]);
            let mut demux = WavDemuxer::new();
            let mut ctx = AVFormatContext::new("x.wav");
            let mut io = MemoryIo::from_slice(&wav);
            assert_eq!(
                demux.read_header(&mut ctx, &mut io).unwrap_err(),
                AVERROR_INVALIDDATA,
                "payload {payload:?}"
            );
        }
    }

    /// RIFF/WAVE file from `chunks` (already including `fmt ` and `data`).
    fn riff_file(chunks: &[(&[u8; 4], &[u8])]) -> Vec<u8> {
        let mut body = Vec::new();
        body.extend_from_slice(b"WAVE");
        for (tag, payload) in chunks {
            body.extend_from_slice(*tag);
            body.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            body.extend_from_slice(payload);
            if payload.len() & 1 != 0 {
                body.push(0);
            }
        }
        let mut out = Vec::new();
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(body.len() as u32).to_le_bytes());
        out.extend_from_slice(&body);
        out
    }

    /// WAVE fmt payload for tag `codec_tag`.
    fn fmt_payload(codec_tag: u16, channels: u16, bits: u16, byte_rate: u32, block_align: u16) -> Vec<u8> {
        let mut fmt = Vec::new();
        fmt.extend_from_slice(&codec_tag.to_le_bytes());
        fmt.extend_from_slice(&channels.to_le_bytes());
        fmt.extend_from_slice(&8000u32.to_le_bytes());
        fmt.extend_from_slice(&byte_rate.to_le_bytes());
        fmt.extend_from_slice(&block_align.to_le_bytes());
        fmt.extend_from_slice(&bits.to_le_bytes());
        fmt
    }

    fn header_of(wav: &[u8]) -> (AVFormatContext, WavDemuxer, MemoryIo) {
        let mut demux = WavDemuxer::new();
        let mut ctx = AVFormatContext::new("t.wav");
        let mut io = MemoryIo::from_slice(wav);
        demux.read_header(&mut ctx, &mut io).unwrap();
        (ctx, demux, io)
    }

    #[test]
    fn sample_count_from_data_size_for_pcm() {
        // PCM s16 mono: 128 bytes -> 64 samples, exactly ffprobe's duration_ts
        // for the oracle fixtures.
        let fmt = fmt_payload(1, 1, 16, 16000, 2);
        let data = [0u8; 128];
        let wav = riff_file(&[(b"fmt ", &fmt), (b"data", &data)]);
        let (ctx, _, _) = header_of(&wav);
        assert_eq!(ctx.streams[0].duration, 64);
    }

    #[test]
    fn fact_sample_count_used_for_non_pcm() {
        // MP3-in-WAV with a fact count: exact bits per sample is 0 and
        // av_get_bits_per_sample() is 0, so the fact value survives.
        let fmt = fmt_payload(0x0055, 1, 16, 16000, 2);
        let fact = 500u32.to_le_bytes();
        let data = [0u8; 1024];
        let wav = riff_file(&[(b"fmt ", &fmt), (b"fact", &fact), (b"data", &data)]);
        let (ctx, _, _) = header_of(&wav);
        assert_eq!(ctx.streams[0].duration, 500);
    }

    #[test]
    fn fact_sample_count_recomputed_for_exact_bits() {
        // PCM s16: av_get_exact_bits_per_sample() > 0, so a bogus fact count
        // is replaced by the data-size heuristic.
        let fmt = fmt_payload(1, 1, 16, 16000, 2);
        let fact = 999u32.to_le_bytes();
        let data = [0u8; 16];
        let wav = riff_file(&[(b"fmt ", &fmt), (b"fact", &fact), (b"data", &data)]);
        let (ctx, _, _) = header_of(&wav);
        assert_eq!(ctx.streams[0].duration, 8);
    }

    #[test]
    fn fact_sample_count_divided_by_channel_count() {
        // ADPCM MS stereo: byte_rate == 8000 (64000 bit/s), data 1024,
        // fact 2048 = 1024 frames * 2 channels -> the bitrate heuristic
        // divides it back to 1024.
        let fmt = fmt_payload(2, 2, 4, 8000, 512);
        let fact = 2048u32.to_le_bytes();
        let data = [0u8; 1024];
        let wav = riff_file(&[(b"fmt ", &fmt), (b"fact", &fact), (b"data", &data)]);
        let (ctx, _, _) = header_of(&wav);
        assert_eq!(ctx.streams[0].duration, 1024);
    }

    #[test]
    fn wrong_fact_sample_count_is_ignored() {
        // MP3 has bits_per_sample 0: a fact count too large for the data
        // (8192 bits / 1 sample / 1 channel > 0 + 1) is dropped and nothing
        // can recompute it -> duration stays unset.
        let fmt = fmt_payload(0x0055, 1, 0, 16000, 2);
        let fact = 1u32.to_le_bytes();
        let data = [0u8; 1024];
        let wav = riff_file(&[(b"fmt ", &fmt), (b"fact", &fact), (b"data", &data)]);
        let (ctx, _, _) = header_of(&wav);
        assert_eq!(ctx.streams[0].duration, AV_NOPTS_VALUE);
    }

    #[test]
    fn sample_count_needs_data_end_within_file() {
        // The data chunk claims more bytes than the file holds: wav->data_end
        // > filesize disables the size-derived count (duration stays unset).
        let fmt = fmt_payload(1, 1, 16, 16000, 2);
        let data = [0u8; 16];
        let mut wav = riff_file(&[(b"fmt ", &fmt)]);
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&1024u32.to_le_bytes());
        wav.extend_from_slice(&data);
        let (ctx, _, _) = header_of(&wav);
        assert_eq!(ctx.streams[0].duration, AV_NOPTS_VALUE);
    }

    #[test]
    fn smv0_creates_video_stream_and_interleaves() {
        // Hand-built SMV: fmt, 16-byte data, SMV0 (320x240, 25 fps, 2 blocks of
        // 32 bytes, 2 frames per JPEG), then two video blocks.
        let fmt = fmt_payload(1, 1, 16, 16000, 2);
        let data = [0u8; 16];
        let mut smv = Vec::new();
        smv.push(0); // version
        for v in [320u32, 240, 12, 0, 32, 25, 100, 0, 0, 2] {
            smv.extend_from_slice(&v.to_le_bytes()[..3]);
        }
        let mut video = Vec::new();
        for size in [10u32, 12] {
            video.extend_from_slice(&size.to_le_bytes()[..3]);
            video.extend(std::iter::repeat_n(0xAAu8, size as usize));
            video.extend(std::iter::repeat_n(0u8, 32 - 3 - size as usize));
        }
        let mut payload = smv;
        payload.extend_from_slice(&video);

        // The SMV0 chunk size field is the ASCII "0200", not the payload size.
        let mut body = Vec::new();
        body.extend_from_slice(b"WAVE");
        for (tag, p) in [(&b"fmt "[..], &fmt[..]), (&b"data"[..], &data[..])] {
            body.extend_from_slice(tag);
            body.extend_from_slice(&(p.len() as u32).to_le_bytes());
            body.extend_from_slice(p);
        }
        body.extend_from_slice(b"SMV0");
        body.extend_from_slice(&mktag(b'0', b'2', b'0', b'0').to_le_bytes());
        body.extend_from_slice(&payload);
        if payload.len() & 1 != 0 {
            body.push(0);
        }
        let mut wav = Vec::new();
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(body.len() as u32).to_le_bytes());
        wav.extend_from_slice(&body);

        let (mut ctx, mut demux, mut io) = header_of(&wav);
        assert_eq!(ctx.streams.len(), 2);
        let vst = &ctx.streams[1];
        assert_eq!(vst.id, 1);
        assert_eq!(vst.codecpar.codec_type, AVMEDIA_TYPE_VIDEO);
        assert_eq!(vst.codecpar.codec_id, AV_CODEC_ID_SMVJPEG);
        assert_eq!((vst.codecpar.width, vst.codecpar.height), (320, 240));
        assert_eq!(vst.time_base, AVRational::new(1, 25));
        assert_eq!(vst.duration, 100);
        assert_eq!(vst.codecpar.extradata, 2u32.to_le_bytes());

        // wavdec-level interleaving (see the cur_dts model in read_packet):
        // cur_dts starts at RELATIVE_TS_BASE, whose (int32_t) cast is -1, so
        // the first comparison is (-1 @1/25) vs (-1 @1/8000) -> video first.
        // After the video packet the audio stream wins until its data is
        // exhausted, then the retry logic returns the second video block.
        let p = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!((p.stream_index, p.size(), p.pts, p.duration), (1, 10, 0, 2));
        assert_eq!(p.pos, 99);
        assert_eq!(&p.data()[..], &[0xAAu8; 10]);
        let p = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!((p.stream_index, p.size()), (0, 16));
        let p = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!((p.stream_index, p.size(), p.pts, p.duration), (1, 12, 2, 2));
        assert_eq!(p.pos, 131);
        assert_eq!(demux.read_packet(&mut ctx, &mut io).unwrap_err(), AVERROR_EOF);
    }

    #[test]
    fn smv0_requires_fmt() {
        let payload = [0u8; 32];
        let wav = riff_file(&[(b"SMV0", &payload)]);
        let mut demux = WavDemuxer::new();
        let mut ctx = AVFormatContext::new("t.wav");
        let mut io = MemoryIo::from_slice(&wav);
        assert_eq!(
            demux.read_header(&mut ctx, &mut io).unwrap_err(),
            AVERROR_INVALIDDATA
        );
    }

    #[test]
    fn smv0_unknown_version_stops_scan() {
        // size != MKTAG('0','2','0','0'): goto break_loop, then the missing
        // 'data' tag is the error.
        let fmt = fmt_payload(1, 1, 16, 16000, 2);
        let payload = [0u8; 4];
        let wav = riff_file(&[(b"fmt ", &fmt), (b"SMV0", &payload)]);
        let mut demux = WavDemuxer::new();
        let mut ctx = AVFormatContext::new("t.wav");
        let mut io = MemoryIo::from_slice(&wav);
        assert_eq!(
            demux.read_header(&mut ctx, &mut io).unwrap_err(),
            AVERROR_INVALIDDATA
        );
    }
}
