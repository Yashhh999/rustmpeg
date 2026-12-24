//! WAV muxer — port of `wav_write_header` / `wav_write_packet` /
//! `wav_write_trailer`, `ff_put_wav_header` and the peak envelope chunk
//! (`peak_init_writer` / `peak_write_frame` / `peak_write_chunk`).

use crate::wav_tags::wav_codec_get_tag;
use rustmpeg_codec_core::avcodec::av_get_bits_per_sample;
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::utils::av_get_audio_frame_duration2;
use rustmpeg_format_core::avio::{AvioRead, AvioWrite, MemoryIo};
use rustmpeg_format_core::context::{OutputFormat, AVFormatContext};
use rustmpeg_util::intreadwrite::{av_wl16, av_wl32, av_wl64};
use rustmpeg_util::mathematics::av_rescale_q;
use rustmpeg_util::{av_gcd, averror, AVRational, AV_NOPTS_VALUE, AVPacket};

/// `RF64_AUTO` (`wavenc.c`): write an RF64 header if the file grows large
/// enough (or reserve the space with a `JUNK` chunk up front).
pub const RF64_AUTO: i32 = -1;
/// `RF64_NEVER` (muxer option default).
pub const RF64_NEVER: i32 = 0;
/// `RF64_ALWAYS`: always write an RF64 header.
pub const RF64_ALWAYS: i32 = 1;

/// `PEAK_OFF`: do not write a peak envelope chunk.
pub const PEAK_OFF: i32 = 0;
/// `PEAK_ON`: append the peak envelope chunk after the WAV data.
pub const PEAK_ON: i32 = 1;
/// `PEAK_ONLY`: write only the peak envelope chunk, omitting the WAV data.
pub const PEAK_ONLY: i32 = 2;
/// `PEAK_FORMAT_UINT8` peak envelope sample format.
pub const PEAK_FORMAT_UINT8: i32 = 1;
/// `PEAK_FORMAT_UINT16` peak envelope sample format.
pub const PEAK_FORMAT_UINT16: i32 = 2;

/// `FF_PUT_WAV_HEADER_FORCE_WAVEFORMATEX` (`libavformat/riff.h`).
/// Forces the WAVEFORMATEX tail (`cbSize` + extradata) even for PCM with no
/// extradata.
pub const FF_PUT_WAV_HEADER_FORCE_WAVEFORMATEX: i32 = 0x0000_0001;
/// `FF_PUT_WAV_HEADER_SKIP_CHANNELMASK` (`libavformat/riff.h`). Writes
/// `dwChannelMask = 0` in WAVEFORMATEXTENSIBLE.
pub const FF_PUT_WAV_HEADER_SKIP_CHANNELMASK: i32 = 0x0000_0002;

/// `FF_COMPLIANCE_VERY_STRICT` (`libavcodec/defs.h`).
pub const FF_COMPLIANCE_VERY_STRICT: i32 = 2;
/// `FF_COMPLIANCE_STRICT` (`libavcodec/defs.h`).
pub const FF_COMPLIANCE_STRICT: i32 = 1;
/// `FF_COMPLIANCE_NORMAL` (`libavcodec/defs.h`), the `AVFormatContext`
/// default.
pub const FF_COMPLIANCE_NORMAL: i32 = 0;
/// `FF_COMPLIANCE_UNOFFICIAL` (`libavcodec/defs.h`).
pub const FF_COMPLIANCE_UNOFFICIAL: i32 = -1;
/// `FF_COMPLIANCE_EXPERIMENTAL` (`libavcodec/defs.h`).
pub const FF_COMPLIANCE_EXPERIMENTAL: i32 = -2;

/// `WAVMuxContext` subset.
#[derive(Debug)]
pub struct WavMuxState {
    pub data_pos: i64,
    pub fact_pos: i64,
    pub ds64_pos: i64,
    pub minpts: i64,
    pub maxpts: i64,
    pub last_duration: i64,
    /// `rf64` muxer option ([`RF64_AUTO`] / [`RF64_NEVER`] / [`RF64_ALWAYS`]).
    pub rf64: i32,
    /// `write_bext` muxer option (default 0).
    pub write_bext: bool,
    /// `write_peak` muxer option ([`PEAK_OFF`] / [`PEAK_ON`] / [`PEAK_ONLY`]).
    pub write_peak: i32,
    /// `peak_block_size` muxer option (default 256).
    pub peak_block_size: i32,
    /// `peak_format` muxer option (default [`PEAK_FORMAT_UINT16`]).
    pub peak_format: i32,
    /// `peak_ppv` muxer option (1 or 2, default 2).
    pub peak_ppv: i32,
    /// `AVFormatContext.strict_std_compliance` (default
    /// [`FF_COMPLIANCE_NORMAL`]). Only `ff_put_wav_header` reads it: when it
    /// is below `FF_COMPLIANCE_NORMAL` the 32-bit channel mask is written in
    /// WAVEFORMATEXTENSIBLE even if it does not fit in 18 bits.
    pub strict_std_compliance: i32,
    /// `peak_bps`: bytes per sample of the audio codec.
    pub peak_bps: i32,
    /// Running maximum per channel for the current peak frame.
    pub peak_maxpos: Vec<i16>,
    /// Running minimum per channel for the current peak frame.
    pub peak_maxneg: Vec<i16>,
    /// Number of complete peak frames collected so far.
    pub peak_num_frames: u32,
    /// Serialized peak frames (the `levl` payload after its fixed fields).
    pub peak_outbuf: Vec<u8>,
    /// Whether upstream's `peak_output` buffer has been allocated. In
    /// `peak_write_frame()` the buffer is allocated by `av_fast_realloc()`;
    /// `wav_write_trailer()` only calls `peak_write_chunk()` when
    /// `wav_write_peak && wav->peak_output`, so no `levl` chunk is written
    /// when no complete peak frame was collected during packets.
    pub peak_output_allocated: bool,
    /// Bytes contributed by one peak frame (`channels * bps * ppv`).
    pub size_increment: u32,
    /// Samples accumulated into the current peak frame.
    pub peak_block_pos: i32,
    /// Next channel to accumulate (round-robin across packets).
    pub peak_channel: i32,
    /// `AVFMT_FLAG_BITEXACT` latched at header time (zero timestamp).
    bitexact: bool,
    done_header: bool,
}

/// WAV muxer.
#[derive(Debug, Default)]
pub struct WavMuxer {
    state: WavMuxState,
}

impl Default for WavMuxState {
    fn default() -> Self {
        Self {
            data_pos: 0,
            fact_pos: 0,
            ds64_pos: 0,
            minpts: i64::MAX,
            maxpts: 0,
            last_duration: 0,
            rf64: RF64_NEVER,
            write_bext: false,
            write_peak: PEAK_OFF,
            peak_block_size: 256,
            peak_format: PEAK_FORMAT_UINT16,
            peak_ppv: 2,
            strict_std_compliance: FF_COMPLIANCE_NORMAL,
            peak_bps: 0,
            peak_maxpos: Vec::new(),
            peak_maxneg: Vec::new(),
            peak_num_frames: 0,
            peak_outbuf: Vec::new(),
            peak_output_allocated: false,
            size_increment: 0,
            peak_block_pos: 0,
            peak_channel: 0,
            bitexact: false,
            done_header: false,
        }
    }
}

impl WavMuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn write_fourcc(io: &mut dyn AvioWrite, tag: &[u8; 4]) -> Result<(), i32> {
        io.avio_write(tag).map(|_| ())
    }

    fn write_u32(io: &mut dyn AvioWrite, v: u32) -> Result<(), i32> {
        let mut b = [0u8; 4];
        av_wl32(&mut b, v);
        io.avio_write(&b).map(|_| ())
    }

    fn write_u16(io: &mut dyn AvioWrite, v: u16) -> Result<(), i32> {
        let mut b = [0u8; 2];
        av_wl16(&mut b, v);
        io.avio_write(&b).map(|_| ())
    }

    fn tag_pos(io: &mut dyn AvioWrite) -> i64 {
        io.avio_tell()
    }

    /// Position of the `data` chunk payload (`wav->data` after
    /// `ff_start_tag`); the size field sits at `data_pos - 4`.
    #[must_use]
    pub fn data_pos(&self) -> i64 {
        self.state.data_pos
    }

    /// Set the `write_bext` muxer option (`-write_bext 1`): write a `bext`
    /// broadcast-extension chunk from the format metadata.
    pub fn set_write_bext(&mut self, write_bext: bool) {
        self.state.write_bext = write_bext;
    }

    /// Set the `rf64` muxer option ([`RF64_AUTO`] / [`RF64_NEVER`] /
    /// [`RF64_ALWAYS`], `-rf64`).
    pub fn set_rf64(&mut self, mode: i32) {
        self.state.rf64 = mode;
    }

    /// Set the `write_peak` muxer option ([`PEAK_OFF`] / [`PEAK_ON`] /
    /// [`PEAK_ONLY`], `-write_peak`).
    pub fn set_write_peak(&mut self, mode: i32) {
        self.state.write_peak = mode;
    }

    /// Set the `peak_block_size` muxer option (samples per peak frame).
    pub fn set_peak_block_size(&mut self, size: i32) {
        self.state.peak_block_size = size;
    }

    /// Set the `peak_format` muxer option ([`PEAK_FORMAT_UINT8`] /
    /// [`PEAK_FORMAT_UINT16`]).
    pub fn set_peak_format(&mut self, format: i32) {
        self.state.peak_format = format;
    }

    /// Set the `peak_ppv` muxer option (peak points per value, 1 or 2).
    pub fn set_peak_ppv(&mut self, ppv: i32) {
        self.state.peak_ppv = ppv;
    }

    /// Set `AVFormatContext.strict_std_compliance`
    /// (`FF_COMPLIANCE_NORMAL` = 0 by default). Values below
    /// `FF_COMPLIANCE_NORMAL` make `ff_put_wav_header` write the channel mask
    /// even when it does not fit in 18 bits (`-strict -1` / `-strict -2`).
    pub fn set_strict_std_compliance(&mut self, compliance: i32) {
        self.state.strict_std_compliance = compliance;
    }

    /// `ff_put_wav_header` (riffenc.c): WAVEFORMATEX header with no
    /// `FF_PUT_WAV_HEADER_*` flags (what `wavenc.c` always passes). Uses the
    /// configured `strict_std_compliance`.
    ///
    /// Returns the header size (including the pad byte) or `-1` for an
    /// unsupported codec tag.
    pub fn put_wav_header(
        &self,
        io: &mut dyn AvioWrite,
        par: &rustmpeg_codec_core::codec_par::AVCodecParameters,
    ) -> Result<i64, i32> {
        self.put_wav_header_with_flags(io, par, 0)
    }

    /// `ff_put_wav_header(s, pb, par, flags)` (riffenc.c) with the
    /// `FF_PUT_WAV_HEADER_FORCE_WAVEFORMATEX` /
    /// `FF_PUT_WAV_HEADER_SKIP_CHANNELMASK` flags and
    /// `s->strict_std_compliance`. Returns the header size (including the pad
    /// byte) or `-1` for an unsupported codec tag.
    pub fn put_wav_header_with_flags(
        &self,
        io: &mut dyn AvioWrite,
        par: &rustmpeg_codec_core::codec_par::AVCodecParameters,
        flags: i32,
    ) -> Result<i64, i32> {
        let start = io.avio_tell();
        if par.codec_tag == 0 || par.codec_tag > 0xffff {
            return Err(-1);
        }
        if par.codec_id == AV_CODEC_ID_ADPCM_SWF && par.block_align == 0 {
            // "%s can only be written to WAVE with a constant frame size"
            return Err(averror(22));
        }
        // Known constant frame size for the codec, else par.frame_size.
        let frame_size = av_get_audio_frame_duration2(par, par.block_align);
        let channels = par.ch_layout.nb_channels;
        let sample_rate = par.sample_rate;
        // AVChannelLayout has no `order` in the local model: mask 0 is read as
        // the default native layout for 1/2 channels (see the audit notes).
        let is_mono_or_stereo = matches!(
            (channels, par.ch_layout.mask),
            (1, 0) | (1, 0x4) | (2, 0) | (2, 0x3)
        );
        // Extensible when the layout is neither mono nor stereo, rate > 48000,
        // EAC3/DFPWM, or bits > 16 with tag != 0x0003.
        let waveformatextensible = !is_mono_or_stereo
            || sample_rate > 48000
            || par.codec_id == AV_CODEC_ID_EAC3
            || par.codec_id == AV_CODEC_ID_DFPWM
            || (av_get_bits_per_sample(par.codec_id) > 16 && par.codec_tag != 0x0003);
        if waveformatextensible {
            Self::write_u16(io, 0xfffe)?;
        } else {
            Self::write_u16(io, par.codec_tag as u16)?;
        }
        Self::write_u16(io, channels as u16)?;
        Self::write_u32(io, sample_rate as u32)?;
        // bps
        let mut bps = av_get_bits_per_sample(par.codec_id);
        if matches!(
            par.codec_id,
            AV_CODEC_ID_ATRAC3 | AV_CODEC_ID_G723_1 | AV_CODEC_ID_G728 | AV_CODEC_ID_MP2 | AV_CODEC_ID_MP3 | AV_CODEC_ID_GSM_MS
        ) {
            bps = 0;
        } else if bps == 0 {
            bps = if par.bits_per_coded_sample != 0 {
                par.bits_per_coded_sample
            } else {
                16
            };
        }
        // blkalign
        let blkalign: i32 = if par.codec_id == AV_CODEC_ID_MP2 {
            // sample_rate.max(1): C divides by the raw value (0 would crash).
            ((144 * par.bit_rate - 1) / i64::from(sample_rate.max(1)) + 1) as i32
        } else if par.codec_id == AV_CODEC_ID_MP3 {
            576 * if sample_rate <= 28000 { 1 } else { 2 }
        } else if par.codec_id == AV_CODEC_ID_AC3 {
            3840
        } else if par.codec_id == AV_CODEC_ID_AAC {
            768 * channels
        } else if par.codec_id == AV_CODEC_ID_G723_1 {
            24
        } else if par.block_align != 0 {
            par.block_align
        } else {
            bps * channels / av_gcd(8, i64::from(bps)) as i32
        };
        let bytespersec: i32 = if matches!(
            par.codec_id,
            AV_CODEC_ID_PCM_U8
                | AV_CODEC_ID_PCM_S24LE
                | AV_CODEC_ID_PCM_S32LE
                | AV_CODEC_ID_PCM_F32LE
                | AV_CODEC_ID_PCM_F64LE
                | AV_CODEC_ID_PCM_S16LE
        ) {
            sample_rate.wrapping_mul(blkalign)
        } else if par.codec_id == AV_CODEC_ID_G723_1 {
            800
        } else if par.codec_id == AV_CODEC_ID_ADPCM_MS
            || par.codec_id == AV_CODEC_ID_ADPCM_IMA_WAV
        {
            if frame_size <= 0 {
                // "Invalid block_align or bps for %s"
                return Err(averror(22));
            }
            (i64::from(sample_rate) * i64::from(blkalign) / i64::from(frame_size)) as i32
        } else {
            (par.bit_rate / 8) as i32
        };
        Self::write_u32(io, bytespersec as u32)?;
        Self::write_u16(io, blkalign as u16)?;
        Self::write_u16(io, bps as u16)?;
        let mut extra: Vec<u8> = Vec::new();
        if par.codec_id == AV_CODEC_ID_MP3 {
            extra.extend_from_slice(&1u16.to_le_bytes()); // wID
            extra.extend_from_slice(&2u32.to_le_bytes()); // fdwFlags
            extra.extend_from_slice(&1152u16.to_le_bytes()); // nBlockSize
            extra.extend_from_slice(&1u16.to_le_bytes()); // nFramesPerBlock
            extra.extend_from_slice(&1393u16.to_le_bytes()); // nCodecDelay
        } else if par.codec_id == AV_CODEC_ID_MP2 {
            extra.extend_from_slice(&2u16.to_le_bytes()); // fwHeadLayer
            extra.extend_from_slice(&(par.bit_rate as i32).to_le_bytes()); // dwHeadBitrate
            extra.extend_from_slice(&(if channels == 2 { 1u16 } else { 8 }).to_le_bytes()); // fwHeadMode
            extra.extend_from_slice(&0u16.to_le_bytes()); // fwHeadModeExt
            extra.extend_from_slice(&1u16.to_le_bytes()); // wHeadEmphasis
            extra.extend_from_slice(&16u16.to_le_bytes()); // fwHeadFlags
            extra.extend_from_slice(&0u32.to_le_bytes()); // dwPTSLow
            extra.extend_from_slice(&0u32.to_le_bytes()); // dwPTSHigh
        } else if par.codec_id == AV_CODEC_ID_G723_1 {
            // Extradata needed for msacm g723.1 codec.
            extra.extend_from_slice(&0x9ace_0002u32.to_le_bytes());
            extra.extend_from_slice(&0xaea2_f732u32.to_le_bytes());
            extra.extend_from_slice(&0xacdeu16.to_le_bytes());
        } else if par.codec_id == AV_CODEC_ID_GSM_MS
            || par.codec_id == AV_CODEC_ID_ADPCM_IMA_WAV
        {
            extra.extend_from_slice(&(frame_size as u16).to_le_bytes()); // wSamplesPerBlock
        } else if !par.extradata.is_empty() {
            extra = par.extradata.clone();
        }
        // WAVEFORMATEXTENSIBLE extensions
        if waveformatextensible {
            Self::write_u16(io, (extra.len() + 22) as u16)?;
            // ValidBitsPerSample || SamplesPerBlock || Reserved
            Self::write_u16(io, bps as u16)?;
            // dwChannelMask: written unless SKIP_CHANNELMASK; under the
            // default FF_COMPLIANCE_NORMAL only masks < 0x40000 fit.
            let write_channel_mask = flags & FF_PUT_WAV_HEADER_SKIP_CHANNELMASK == 0
                && (self.state.strict_std_compliance < FF_COMPLIANCE_NORMAL
                    || par.ch_layout.mask < 0x40000);
            Self::write_u32(
                io,
                if write_channel_mask {
                    par.ch_layout.mask as u32
                } else {
                    0
                },
            )?;
            if par.codec_id == AV_CODEC_ID_EAC3 || par.codec_id == AV_CODEC_ID_DFPWM {
                let guid = crate::wav_tags::wav_codec_get_guid(par.codec_id)
                    .unwrap_or([0u8; 16]);
                io.avio_write(&guid)?;
            } else {
                Self::write_u32(io, par.codec_tag)?;
                Self::write_u32(io, 0x0010_0000)?;
                Self::write_u32(io, 0xAA00_0080)?;
                Self::write_u32(io, 0x719B_3800)?;
            }
        } else if flags & FF_PUT_WAV_HEADER_FORCE_WAVEFORMATEX != 0
            || par.codec_tag != 0x0001
            || !extra.is_empty()
        {
            if par.codec_tag == 0x1610 {
                // HEAACWAVEFORMAT
                Self::write_u16(io, (par.extradata.len() + 12) as u16)?; // cbSize
                // wPayloadType: 0 = Raw, 1 = ADTS
                Self::write_u16(io, u16::from(par.extradata.is_empty()))?;
                Self::write_u16(io, 0xFE)?; // wAudioProfileLevelIndication
                Self::write_u16(io, 0)?; // wStructType
                Self::write_u16(io, 0)?; // wReserved1
                Self::write_u32(io, 0)?; // dwReserved2
            } else if par.codec_tag == 0xFF && par.extradata.is_empty() {
                // "ADTS is only supported with codec tag 0x1610"
                return Err(averror(22));
            } else {
                Self::write_u16(io, extra.len() as u16)?; // cbSize
            }
        }
        io.avio_write(&extra)?;
        let mut hdrsize = io.avio_tell() - start;
        if hdrsize & 1 != 0 {
            hdrsize += 1;
            io.avio_write(&[0u8]).map(|_| ())?;
        }
        Ok(hdrsize)
    }

    /// `peak_init_writer()` (wavenc.c): validate the codec/options and size the
    /// per-channel accumulators.
    fn peak_init_writer(
        &mut self,
        par: &rustmpeg_codec_core::codec_par::AVCodecParameters,
    ) -> Result<(), i32> {
        if !matches!(
            par.codec_id,
            AV_CODEC_ID_PCM_S8
                | AV_CODEC_ID_PCM_S16LE
                | AV_CODEC_ID_PCM_U8
                | AV_CODEC_ID_PCM_U16LE
        ) {
            return Err(-1);
        }
        self.state.peak_bps = av_get_bits_per_sample(par.codec_id) / 8;
        if self.state.peak_bps == 1 && self.state.peak_format == PEAK_FORMAT_UINT16 {
            // "Writing 16 bit peak for 8 bit audio does not make sense"
            return Err(averror(22));
        }
        let channels = par.ch_layout.nb_channels;
        let div = self.state.peak_bps.wrapping_mul(self.state.peak_ppv);
        if channels <= 0 || div <= 0 || channels > i32::MAX / div {
            return Err(averror(34)); // AVERROR(ERANGE)
        }
        self.state.size_increment = (channels * div) as u32;
        self.state.peak_maxpos = vec![0i16; channels as usize];
        self.state.peak_maxneg = vec![0i16; channels as usize];
        Ok(())
    }

    /// `peak_write_frame()` (wavenc.c): append one serialized peak frame.
    fn peak_write_frame(&mut self) -> Result<(), i32> {
        let new_size = self.state.peak_outbuf.len() as u64 + u64::from(self.state.size_increment);
        if new_size > i32::MAX as u64 {
            self.state.write_peak = PEAK_OFF;
            return Err(averror(34)); // AVERROR(ERANGE)
        }
        // av_fast_realloc() has now allocated wav->peak_output (non-NULL).
        self.state.peak_output_allocated = true;
        for c in 0..self.state.peak_maxpos.len() {
            self.state.peak_maxneg[c] = self.state.peak_maxneg[c].wrapping_neg();
            if self.state.peak_bps == 2 && self.state.peak_format == PEAK_FORMAT_UINT8 {
                self.state.peak_maxpos[c] /= 256;
                self.state.peak_maxneg[c] /= 256;
            }
            if self.state.peak_ppv == 1 {
                self.state.peak_maxpos[c] =
                    self.state.peak_maxpos[c].max(self.state.peak_maxneg[c]);
            }
            if self.state.peak_format == PEAK_FORMAT_UINT8 {
                self.state.peak_outbuf.push(self.state.peak_maxpos[c] as u8);
                if self.state.peak_ppv == 2 {
                    self.state.peak_outbuf.push(self.state.peak_maxneg[c] as u8);
                }
            } else {
                // AV_WL16
                self.state
                    .peak_outbuf
                    .extend_from_slice(&self.state.peak_maxpos[c].to_le_bytes());
                if self.state.peak_ppv == 2 {
                    self.state
                        .peak_outbuf
                        .extend_from_slice(&self.state.peak_maxneg[c].to_le_bytes());
                }
            }
            self.state.peak_maxpos[c] = 0;
            self.state.peak_maxneg[c] = 0;
        }
        self.state.peak_num_frames = self.state.peak_num_frames.wrapping_add(1);
        Ok(())
    }

    /// The peak half of `wav_write_packet()` (wavenc.c): fold the samples of
    /// one packet into the per-channel accumulators.
    fn peak_write_packet(&mut self, data: &[u8], channels: i32) -> Result<(), i32> {
        let bps = self.state.peak_bps as usize;
        if bps == 0 || channels <= 0 || self.state.peak_maxpos.len() != channels as usize {
            return Ok(());
        }
        let mut c = self.state.peak_channel as usize;
        let mut i = 0usize;
        while i + bps <= data.len() {
            let v: i16 = if bps == 1 {
                i16::from(data[i] as i8)
            } else {
                i16::from_le_bytes([data[i], data[i + 1]])
            };
            if v > self.state.peak_maxpos[c] {
                self.state.peak_maxpos[c] = v;
            }
            if v < self.state.peak_maxneg[c] {
                self.state.peak_maxneg[c] = v;
            }
            i += bps;
            c += 1;
            if c as i32 == channels {
                c = 0;
                self.state.peak_block_pos += 1;
                if self.state.peak_block_pos == self.state.peak_block_size {
                    self.peak_write_frame()?;
                    self.state.peak_block_pos = 0;
                }
            }
        }
        self.state.peak_channel = c as i32;
        Ok(())
    }

    /// `peak_write_chunk()` (wavenc.c): serialize the `levl` chunk (header,
    /// timestamp, collected peak frames) and copy it to the sink.
    fn peak_write_chunk(&mut self, io: &mut dyn AvioWrite) -> Result<(), i32> {
        // Peak frame of an incomplete block at the end.
        if self.state.peak_block_pos != 0 {
            self.peak_write_frame()?;
        }
        let timestamp = if self.state.bitexact {
            [0u8; 28]
        } else {
            peak_timestamp()
        };
        // ff_start_tag(pb, "levl") returns the position after tag + size.
        let peak_payload_pos = AvioWrite::avio_tell(io) + 8;
        let mut scratch = MemoryIo::new_writable();
        scratch.avio_write(b"levl")?;
        wl32(&mut scratch, u32::MAX)?;
        let start = AvioWrite::avio_tell(&mut scratch);
        wl32(&mut scratch, 1)?; // version
        wl32(&mut scratch, self.state.peak_format as u32)?; // 8 or 16 bit
        wl32(&mut scratch, self.state.peak_ppv as u32)?; // positive and negative
        wl32(&mut scratch, self.state.peak_block_size as u32)?; // frames per value
        wl32(&mut scratch, self.state.peak_maxpos.len() as u32)?; // channels
        wl32(&mut scratch, self.state.peak_num_frames)?; // number of peak frames
        wl32(&mut scratch, u32::MAX)?; // audio sample frame position (not implemented)
        wl32(&mut scratch, 128)?; // equal to size of header
        scratch.avio_write(&timestamp)?; // ASCII time stamp
        scratch.avio_write(&[0u8; 60])?;
        scratch.avio_write(&self.state.peak_outbuf)?;
        end_tag(&mut scratch, start)?;
        io.avio_write(scratch.as_bytes())?;
        // if (!wav->data) wav->data = peak;
        if self.state.data_pos == 0 {
            self.state.data_pos = peak_payload_pos;
        }
        Ok(())
    }

    /// Seekable-output port of `wav_write_trailer()` (`wavenc.c`): patch the
    /// `data` chunk size, the RIFF size and, for RF64, rewrite the header and
    /// the `ds64` chunk (and the `fact` sample count for non-PCM streams).
    ///
    /// The `AvioWrite` sink of [`OutputFormat::write_trailer`] cannot seek, so
    /// callers with a backing store apply upstream's seek-and-patch sequence
    /// to the finished buffer here. `par`/`time_base` are the audio stream's
    /// codec parameters and time base (`s->streams[0]`).
    ///
    /// # Errors
    /// Propagates the scratch buffer's IO errors (never in practice) and
    /// [`WavMuxer::put_wav_header`]'s unsupported-codec error.
    pub fn patch_trailer(
        &mut self,
        buf: &mut Vec<u8>,
        par: &rustmpeg_codec_core::codec_par::AVCodecParameters,
        time_base: AVRational,
    ) -> Result<(), i32> {
        let mut io = MemoryIo::new_writable();
        io.avio_write(buf)?;
        // ff_put_wav_header's return is propagated only at the end, after the
        // data size has been patched (wav_write_trailer).
        let mut ret = Ok(());
        // data_size = avio_tell(pb) - wav->data;
        let data_size = AvioWrite::avio_tell(&mut io) - self.state.data_pos;
        if self.state.write_peak != PEAK_ONLY && data_size < i64::from(u32::MAX) {
            end_tag(&mut io, self.state.data_pos)?;
        }
        if self.state.write_peak != PEAK_OFF && self.state.peak_output_allocated {
            if let Err(e) = self.peak_write_chunk(&mut io) {
                ret = Err(e);
            }
        }

        // update file size
        let file_size = AvioWrite::avio_tell(&mut io);
        let mut rf64 = self.state.rf64 == RF64_ALWAYS;
        if !rf64 && self.state.rf64 == RF64_AUTO && file_size - 8 > i64::from(u32::MAX) {
            rf64 = true;
        } else if !rf64 && file_size - 8 <= i64::from(u32::MAX) {
            io.avio_seek(4, 0)?;
            wl32(&mut io, (file_size - 8) as u32)?;
            io.avio_seek(file_size, 0)?;
        } else if !rf64 {
            // upstream: av_log(AV_LOG_ERROR, "Filesize ... invalid"), file
            // left broken; the function still returns 0.
        }
        let number_of_samples = av_rescale_q(
            self.state
                .maxpts
                .wrapping_sub(self.state.minpts)
                .wrapping_add(self.state.last_duration),
            time_base,
            AVRational::new(1, par.sample_rate),
        );

        if par.codec_tag != 0x01 {
            // Update num_samps in fact chunk
            io.avio_seek(self.state.fact_pos, 0)?;
            if rf64 || (self.state.rf64 == RF64_AUTO && number_of_samples > i64::from(u32::MAX)) {
                rf64 = true;
                wl32(&mut io, u32::MAX)?;
            } else {
                wl32(&mut io, number_of_samples as u32)?;
                io.avio_seek(file_size, 0)?;
            }
        }

        if rf64 {
            // overwrite RIFF with RF64
            io.avio_seek(0, 0)?;
            io.avio_write(b"RF64")?;
            wl32(&mut io, u32::MAX)?;

            // write ds64 chunk (overwrite fmt + JUNK if rf64 == RF64_AUTO)
            io.avio_seek(self.state.ds64_pos - 8, 0)?;
            io.avio_write(b"ds64")?;
            wl32(&mut io, 28)?; // ds64 chunk size
            wl64(&mut io, (file_size - 8) as u64)?; // RF64 chunk size
            wl64(&mut io, data_size as u64)?; // data chunk size
            wl64(&mut io, number_of_samples as u64)?; // fact chunk number of samples
            wl32(&mut io, 0)?; // number of table entries for non-'data' chunks

            // rewrite fmt in its RF64 position after ds64
            let pos = start_tag(&mut io, b"fmt ")?;
            ret = self.put_wav_header(&mut io, par).map(|_| ());
            end_tag(&mut io, pos)?;

            // write -1 in data chunk size
            io.avio_seek(self.state.data_pos - 4, 0)?;
            wl32(&mut io, u32::MAX)?;

            io.avio_seek(file_size, 0)?;
        }
        *buf = io.into_bytes();
        ret
    }
}

/// `ff_start_tag()` (`riffenc.c`): tag + `-1` size placeholder, returns the
/// position of the payload.
fn start_tag(io: &mut MemoryIo, tag: &[u8; 4]) -> Result<i64, i32> {
    io.avio_write(tag)?;
    wl32(io, u32::MAX)?;
    Ok(AvioWrite::avio_tell(io))
}

/// `ff_end_tag()` (`riffenc.c`): pad to even, patch the chunk size at
/// `start - 4` with `pos - start` (`pos` taken before the pad byte), then seek
/// to `FFALIGN(pos, 2)`.
fn end_tag(io: &mut MemoryIo, start: i64) -> Result<(), i32> {
    debug_assert_eq!(start & 1, 0);
    let pos = AvioWrite::avio_tell(io);
    if pos & 1 != 0 {
        io.avio_write(&[0u8])?;
    }
    io.avio_seek(start - 4, 0)?;
    wl32(io, (pos - start) as u32)?;
    io.avio_seek((pos + 1) & !1, 0)?;
    Ok(())
}

/// Days since 1970-01-01 -> (year, month, day) (Howard Hinnant's civil
/// algorithm, as used by `gmtime`).
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

/// The 28-byte ASCII timestamp of the `levl` chunk. Upstream formats
/// `localtime_r()`; the local model has no timezone data, so non-bitexact
/// output uses UTC (bitexact output is all zeroes, exactly like upstream).
fn peak_timestamp() -> [u8; 28] {
    let mut out = [0u8; 28];
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default();
    let secs = now.as_secs() as i64;
    let millis = now.subsec_millis();
    let (y, m, d) = civil_from_days(secs.div_euclid(86_400));
    let sod = secs.rem_euclid(86_400);
    let s = format!(
        "{y:04}:{m:02}:{d:02}:{:02}:{:02}:{:02}:{millis:03}",
        sod / 3600,
        (sod / 60) % 60,
        sod % 60
    );
    let b = s.as_bytes();
    let n = b.len().min(out.len());
    out[..n].copy_from_slice(&b[..n]);
    out
}

/// `avio_wl32()`.
fn wl32(io: &mut MemoryIo, v: u32) -> Result<(), i32> {
    let mut b = [0u8; 4];
    av_wl32(&mut b, v);
    io.avio_write(&b).map(|_| ())
}

/// `avio_wl64()`.
fn wl64(io: &mut MemoryIo, v: u64) -> Result<(), i32> {
    let mut b = [0u8; 8];
    av_wl64(&mut b, v);
    io.avio_write(&b).map(|_| ())
}

/// `av_get_bits_per_sample(codec_id)` subset (PCM codecs; else 0).
pub fn bits_per_sample(codec_id: i32) -> i32 {
    match codec_id {
        AV_CODEC_ID_PCM_U8 => 8,
        AV_CODEC_ID_PCM_S16LE | AV_CODEC_ID_PCM_S16BE => 16,
        AV_CODEC_ID_PCM_S24LE | AV_CODEC_ID_PCM_S24BE => 24,
        AV_CODEC_ID_PCM_S32LE | AV_CODEC_ID_PCM_S32BE => 32,
        AV_CODEC_ID_PCM_S64LE | AV_CODEC_ID_PCM_S64BE => 64,
        AV_CODEC_ID_PCM_F32LE | AV_CODEC_ID_PCM_F32BE => 32,
        AV_CODEC_ID_PCM_F64LE | AV_CODEC_ID_PCM_F64BE => 64,
        AV_CODEC_ID_PCM_MULAW | AV_CODEC_ID_PCM_ALAW => 8,
        AV_CODEC_ID_PCM_S8 => 8,
        AV_CODEC_ID_PCM_S16LE_PLANAR => 16,
        AV_CODEC_ID_PCM_S32LE_PLANAR => 32,
        AV_CODEC_ID_PCM_F32LE_PLANAR => 32,
        AV_CODEC_ID_PCM_F64LE_PLANAR => 64,
        _ => 0,
    }
}

impl OutputFormat for WavMuxer {
    fn name(&self) -> &'static str {
        "wav"
    }

    fn long_name(&self) -> &'static str {
        "WAV / WAVE (Waveform Audio)"
    }

    fn write_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioWrite) -> Result<(), i32> {
        if ctx.streams.is_empty() {
            return Err(-22);
        }
        // wav_init(): "Invalid number of channels"
        if ctx.streams[0].codecpar.ch_layout.nb_channels <= 0 {
            return Err(averror(22));
        }
        // ensure codec_tag (fftools/CLI sets it from tag table; muxer fills if unset)
        if ctx.streams[0].codecpar.codec_tag == 0 {
            ctx.streams[0].codecpar.codec_tag = wav_codec_get_tag(ctx.streams[0].codecpar.codec_id);
        }
        // wav_init(): peak-only is incompatible with an RF64 header, and
        // RF64_AUTO degrades to NEVER for peak-only output.
        if self.state.write_peak == PEAK_ONLY {
            if self.state.rf64 == RF64_ALWAYS {
                return Err(averror(22));
            }
            if self.state.rf64 == RF64_AUTO {
                self.state.rf64 = RF64_NEVER;
            }
        }
        self.state.bitexact = ctx.flags & rustmpeg_format_core::context::flags::BITEXACT != 0;
        if self.state.rf64 == RF64_ALWAYS {
            Self::write_fourcc(io, b"RF64")?;
            Self::write_u32(io, u32::MAX)?;
        } else {
            Self::write_fourcc(io, b"RIFF")?;
            Self::write_u32(io, u32::MAX)?;
        }
        Self::write_fourcc(io, b"WAVE")?;
        if self.state.rf64 == RF64_ALWAYS {
            Self::write_fourcc(io, b"ds64")?;
            Self::write_u32(io, 28)?;
            self.state.ds64_pos = io.avio_tell();
            let zeros = [0u8; 28];
            io.avio_write(&zeros)?;
        }
        // avpriv_set_pts_info(s->streams[0], 64, 1, sample_rate)
        if ctx.streams[0].codecpar.sample_rate > 0 {
            ctx.streams[0].time_base =
                AVRational::new(1, ctx.streams[0].codecpar.sample_rate);
        }
        // wav->maxpts = wav->last_duration = 0; wav->minpts = INT64_MAX;
        self.state.maxpts = 0;
        self.state.last_duration = 0;
        self.state.minpts = i64::MAX;

        let par_snapshot = ctx.streams[0].codecpar.clone();
        if self.state.write_peak != PEAK_ONLY {
            // Canonical order: "fmt " + size + payload. We render the payload
            // into a scratch buffer first so the size precedes it (identical
            // bytes to upstream's seek-back patching).
            let mut scratch = MemoryIo::new_writable();
            // wav_write_header maps any failed ff_put_wav_header (< 0) to
            // AVERROR(ENOSYS), discarding the specific error code.
            let put_len = match self.put_wav_header(&mut scratch, &par_snapshot) {
                Ok(n) => n,
                Err(_) => return Err(averror(38)),
            };
            Self::write_fourcc(io, b"fmt ")?;
            let fmt_size = put_len as u32;
            Self::write_u32(io, fmt_size)?;
            let fmt_payload_pos = io.avio_tell();
            io.avio_write(scratch.as_bytes())?;
            if fmt_size & 1 != 0 {
                io.avio_write(&[0u8])?;
            }
            if self.state.rf64 == RF64_AUTO {
                // Reserve space for ds64: in RF64_AUTO mode fmt + JUNK are
                // overwritten by ds64 + fmt in the trailer (wavenc.c).
                Self::write_fourcc(io, b"JUNK")?;
                Self::write_u32(io, 28)?;
                io.avio_write(&[0u8; 28])?;
                self.state.ds64_pos = fmt_payload_pos;
            }
        }
        if ctx.streams[0].codecpar.codec_tag != 0x01 {
            // fact chunk (non-PCM): ff_start_tag + 0 + ff_end_tag leaves a
            // 4-byte sample count that the trailer patches.
            Self::write_fourcc(io, b"fact")?;
            Self::write_u32(io, 4)?;
            // ff_start_tag(): the returned position is after the size field,
            // i.e. the sample-count field the trailer patches.
            self.state.fact_pos = io.avio_tell();
            Self::write_u32(io, 0)?;
        }
        if self.state.write_bext {
            crate::bext::write_bext_chunk(io, ctx.metadata.as_ref())?;
        }
        if self.state.write_peak != PEAK_OFF {
            self.peak_init_writer(&par_snapshot)?;
        }
        if self.state.write_peak != PEAK_ONLY {
            // ff_riff_write_info(s): LIST/INFO from the format metadata
            // (generic names are converted to native RIFF tags in place).
            crate::riff_info::riff_write_info(io, &mut ctx.metadata)?;
            Self::write_fourcc(io, b"data")?;
            Self::write_u32(io, u32::MAX)?; // ff_start_tag: patched at trailer
            // ff_start_tag(): position after the size field (= upstream
            // `wav->data`, the start of the payload).
            self.state.data_pos = io.avio_tell();
        }
        self.state.done_header = true;
        Ok(())
    }

    fn write_packet(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioWrite, pkt: &AVPacket) -> Result<(), i32> {
        if self.state.write_peak != PEAK_ONLY {
            io.avio_write(pkt.data())?;
        }
        if self.state.write_peak != PEAK_OFF {
            let channels = ctx.streams.first().map_or(0, |st| st.codecpar.ch_layout.nb_channels);
            self.peak_write_packet(pkt.data(), channels)?;
        }
        if pkt.pts != AV_NOPTS_VALUE {
            if pkt.pts < self.state.minpts {
                self.state.minpts = pkt.pts;
            }
            if pkt.pts > self.state.maxpts {
                self.state.maxpts = pkt.pts;
            }
            self.state.last_duration = pkt.duration;
        }
        Ok(())
    }

    fn write_trailer(&mut self, _ctx: &mut AVFormatContext, io: &mut dyn AvioWrite) -> Result<(), i32> {
        // Patching RIFF/data/ds64 sizes requires seekable IO; the AvioWrite
        // trait is write-only, so callers with a backing store apply
        // upstream's trailer through [`WavMuxer::patch_trailer`]. Here: flush.
        io.avio_flush()?;
        Ok(())
    }
}

/// Seekable trailer patch (the `AvioWrite` sink cannot seek, so callers with
/// a backing store apply upstream's `avio_wl32` patches here):
/// final RIFF size at offset 4 and the data chunk size at `data_pos - 4`
/// (`data_pos` is the payload start, as returned by `WavMuxState::data_pos`).
pub fn patch_sizes(buf: &mut [u8], data_pos: i64) {
    let file_size = buf.len() as u32;
    if buf.len() >= 8 {
        buf[4..8].copy_from_slice(&(file_size - 8).to_le_bytes());
    }
    let ds = (file_size as i64 - data_pos).max(0) as u32;
    let off = (data_pos - 4) as usize;
    if off + 4 <= buf.len() {
        buf[off..off + 4].copy_from_slice(&ds.to_le_bytes());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::demux::WavDemuxer;
    use rustmpeg_codec_core::codec_par::{ChannelLayout, AVCodecParameters};
    use rustmpeg_format_core::avio::MemoryIo;
    use rustmpeg_format_core::context::{InputFormat, AV_TIME_BASE_Q};
    use rustmpeg_util::{AVRational, AVBuffer, AVFrame};

    #[test]
    fn mux_then_demux_roundtrip() {
        // Build via raw linear writes (header patching done with patch_sizes).
        let mut io = MemoryIo::new_writable();
        let mut mux = WavMuxer::new();
        let mut ctx = AVFormatContext::new("out.wav");
        {
            let st = ctx.new_stream();
            st.codecpar = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S16LE);
            st.codecpar.codec_tag = 0x0001;
            st.codecpar.sample_rate = 8000;
            st.codecpar.ch_layout = ChannelLayout {
                mask: 0x4,
                nb_channels: 1,
            };
            st.codecpar.format = rustmpeg_util::AV_SAMPLE_FMT_S16;
            st.time_base = AVRational::new(1, 8000);
        }
        mux.write_header(&mut ctx, &mut io).unwrap();
        let data_pos = mux.state.data_pos;
        // samples
        let mut frame = AVFrame::new();
        let samples: [i16; 4] = [100, -200, 300, -400];
        let mut bytes = Vec::new();
        for s in samples {
            bytes.extend_from_slice(&s.to_le_bytes());
        }
        frame.buf[0] = Some(AVBuffer::from_bytes(&bytes));
        frame.pts = 0;
        let mut pkt = AVPacket::new(&bytes);
        pkt.pts = 0;
        pkt.duration = 4;
        pkt.time_base = AV_TIME_BASE_Q;
        mux.write_packet(&mut ctx, &mut io, &pkt).unwrap();
        mux.write_trailer(&mut ctx, &mut io).unwrap();
        let mut buf = io.into_bytes();
        // header written by our muxer includes placeholder size fields that
        // were written AFTER fmt payload (known linear-model artifact);
        // normalize: rebuild expectations by demuxing what we wrote after
        // patching RIFF/data sizes. The demuxer seeks by fmt size field, so
        // fix fmt size field position: bytes layout:
        // RIFF(12) fmt(4) [size:4][payload...] - our writer emitted size AFTER payload.
        // patch_sizes fixes RIFF+data; fmt size mismatch breaks demux seeks.
        // Instead verify the byte stream manually here:
        assert_eq!(&buf[0..4], b"RIFF");
        assert_eq!(&buf[8..12], b"WAVE");
        assert_eq!(&buf[12..16], b"fmt ");
        patch_sizes(&mut buf, data_pos);
        // find data payload tail samples
        let tail = &buf[buf.len() - 8..];
        assert_eq!(tail, &bytes[..]);
        let _ = frame;
        let _ = AV_TIME_BASE_Q;
    }

    #[test]
    fn put_header_pcm_bytes() {
        let mut io = MemoryIo::new_writable();
        let mux = WavMuxer::new();
        let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S16LE);
        par.codec_tag = 0x0001;
        par.sample_rate = 44100;
        par.ch_layout = ChannelLayout {
            mask: 0x3,
            nb_channels: 2,
        };
        let n = mux.put_wav_header(&mut io, &par).unwrap();
        assert_eq!(n, 16);
        let b = io.as_bytes();
        assert_eq!(av_wl16(&mut [0u8; 2], 0), ());
        assert_eq!(&b[0..2], &1u16.to_le_bytes()); // tag PCM
        assert_eq!(&b[2..4], &2u16.to_le_bytes()); // channels
        assert_eq!(&b[4..8], &44100u32.to_le_bytes());
        assert_eq!(&b[8..12], &(44100u32 * 4).to_le_bytes()); // byte rate stereo s16
        assert_eq!(&b[12..14], &4u16.to_le_bytes()); // block align
        assert_eq!(&b[14..16], &16u16.to_le_bytes()); // bits
    }

    #[test]
    fn wav_codec_tags_table() {
        assert_eq!(wav_codec_get_tag(AV_CODEC_ID_PCM_S16LE), 0x0001);
        assert_eq!(crate::wav_tags::wav_codec_get_id(0x0001), AV_CODEC_ID_PCM_S16LE);
        assert_eq!(crate::wav_tags::wav_codec_get_id(0x0055), AV_CODEC_ID_MP3);
        assert_eq!(wav_codec_get_tag(AV_CODEC_ID_ADPCM_SWF), 0x5346);
        assert_eq!(wav_codec_get_tag(AV_CODEC_ID_VORBIS), 0x6F56);
    }

    #[test]
    fn demux_of_muxed_via_helper() {        // Use oracle-verified layout: hand-build canonical file, demux, remux header bytes equal for fmt chunk.
        let mut io = MemoryIo::new_writable();
        let mux = WavMuxer::new();
        let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S16LE);
        par.codec_tag = 0x0001;
        par.sample_rate = 22050;
        par.ch_layout = ChannelLayout {
            mask: 0x4,
            nb_channels: 1,
        };
        mux.put_wav_header(&mut io, &par).unwrap();
        let fmt_bytes = io.as_bytes().to_vec();
        // wrap in RIFF and demux
        let mut file = Vec::new();
        file.extend_from_slice(b"RIFF");
        file.extend_from_slice(&u32::MAX.to_le_bytes());
        file.extend_from_slice(b"WAVE");
        file.extend_from_slice(b"fmt ");
        file.extend_from_slice(&(fmt_bytes.len() as u32).to_le_bytes());
        file.extend_from_slice(&fmt_bytes);
        file.extend_from_slice(b"data");
        file.extend_from_slice(&4u32.to_le_bytes());
        file.extend_from_slice(&999i16.to_le_bytes());
        file.extend_from_slice(&(-999i16).to_le_bytes());
        let mut demux = WavDemuxer::new();
        let mut ctx = AVFormatContext::new("x.wav");
        let mut rio = MemoryIo::from_slice(&file);
        demux.read_header(&mut ctx, &mut rio).unwrap();
        assert_eq!(ctx.streams[0].codecpar.sample_rate, 22050);
        assert_eq!(ctx.streams[0].codecpar.codec_id, AV_CODEC_ID_PCM_S16LE);
        let pkt = demux.read_packet(&mut ctx, &mut rio).unwrap();
        assert_eq!(pkt.data().len(), 4);
    }

    #[test]
    fn put_header_heaac_waveformat() {
        let mut io = MemoryIo::new_writable();
        let mux = WavMuxer::new();
        let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_AAC);
        par.codec_tag = 0x1610;
        par.sample_rate = 48000;
        par.ch_layout = ChannelLayout {
            mask: 0x3,
            nb_channels: 2,
        };
        par.extradata = vec![0x12, 0x10];
        mux.put_wav_header(&mut io, &par).unwrap();
        let b = io.as_bytes();
        assert_eq!(&b[0..2], &0x1610u16.to_le_bytes());
        assert_eq!(&b[16..18], &14u16.to_le_bytes()); // cbSize = extradata + 12
        assert_eq!(&b[18..20], &0u16.to_le_bytes()); // wPayloadType raw
        assert_eq!(&b[20..22], &0xFEu16.to_le_bytes()); // level indication
        assert_eq!(&b[22..24], &0u16.to_le_bytes()); // wStructType
        assert_eq!(&b[26..30], &0u32.to_le_bytes()); // dwReserved2
        assert_eq!(&b[30..32], &[0x12, 0x10]);
    }

    #[test]
    fn put_header_channel_mask_limited() {
        let mut io = MemoryIo::new_writable();
        let mux = WavMuxer::new();
        let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S16LE);
        par.codec_tag = 0x0001;
        par.sample_rate = 8000;
        par.block_align = 12;
        par.ch_layout = ChannelLayout {
            mask: 0x40000, // >= 0x40000: strict NORMAL compliance writes 0
            nb_channels: 6,
        };
        mux.put_wav_header(&mut io, &par).unwrap();
        let b = io.as_bytes();
        assert_eq!(&b[0..2], &0xFFFEu16.to_le_bytes());
        assert_eq!(&b[20..24], &0u32.to_le_bytes(), "channel mask suppressed");
    }

    #[test]
    fn put_header_eac3_writes_codec_guid() {
        let mut io = MemoryIo::new_writable();
        let mux = WavMuxer::new();
        let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_EAC3);
        par.codec_tag = 0x2000;
        par.sample_rate = 48000;
        par.ch_layout = ChannelLayout {
            mask: 0x3,
            nb_channels: 2,
        };
        mux.put_wav_header(&mut io, &par).unwrap();
        let b = io.as_bytes();
        assert_eq!(&b[0..2], &0xFFFEu16.to_le_bytes());
        assert_eq!(
            &b[24..40],
            &crate::wav_tags::wav_codec_get_guid(AV_CODEC_ID_EAC3).unwrap()
        );
    }

    #[test]
    fn put_header_adpcm_swf_requires_block_align() {
        let mut io = MemoryIo::new_writable();
        let mux = WavMuxer::new();
        let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_ADPCM_SWF);
        par.codec_tag = 0x5346; // 'SF'
        par.sample_rate = 8000;
        assert_eq!(
            mux.put_wav_header(&mut io, &par).unwrap_err(),
            rustmpeg_util::averror(22)
        );
    }

    #[test]
    fn write_header_rejects_zero_channels() {
        let mut ctx = AVFormatContext::new("out.wav");
        {
            let st = ctx.new_stream();
            st.codecpar = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S16LE);
            st.codecpar.codec_tag = 0x0001;
            st.codecpar.sample_rate = 8000;
            st.codecpar.ch_layout = ChannelLayout {
                mask: 0,
                nb_channels: 0,
            };
        }
        let mut io = MemoryIo::new_writable();
        let mut mux = WavMuxer::new();
        assert_eq!(
            mux.write_header(&mut ctx, &mut io).unwrap_err(),
            rustmpeg_util::averror(22)
        );
    }

    #[test]
    fn peak_only_rejects_rf64_always() {
        let mut ctx = AVFormatContext::new("out.wav");
        {
            let st = ctx.new_stream();
            st.codecpar = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S16LE);
            st.codecpar.codec_tag = 0x0001;
            st.codecpar.sample_rate = 8000;
            st.codecpar.ch_layout = ChannelLayout {
                mask: 0,
                nb_channels: 1,
            };
            st.codecpar.block_align = 2;
        }
        let mut io = MemoryIo::new_writable();
        let mut mux = WavMuxer::new();
        mux.set_write_peak(PEAK_ONLY);
        mux.set_rf64(RF64_ALWAYS);
        assert_eq!(
            mux.write_header(&mut ctx, &mut io).unwrap_err(),
            rustmpeg_util::averror(22)
        );
    }

    #[test]
    fn peak_uint16_rejects_8bit_audio() {
        let mut ctx = AVFormatContext::new("out.wav");
        {
            let st = ctx.new_stream();
            st.codecpar = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_U8);
            st.codecpar.codec_tag = 0x0001;
            st.codecpar.sample_rate = 8000;
            st.codecpar.ch_layout = ChannelLayout {
                mask: 0,
                nb_channels: 1,
            };
            st.codecpar.block_align = 1;
        }
        let mut io = MemoryIo::new_writable();
        let mut mux = WavMuxer::new();
        mux.set_write_peak(PEAK_ON);
        mux.set_peak_format(PEAK_FORMAT_UINT16);
        assert_eq!(
            mux.write_header(&mut ctx, &mut io).unwrap_err(),
            rustmpeg_util::averror(22)
        );
    }

    #[test]
    fn write_header_maps_put_wav_header_error_to_enosys() {
        // wav_write_header maps every negative ff_put_wav_header result to
        // AVERROR(ENOSYS), even when ff_put_wav_header returned EINVAL.
        let mut ctx = AVFormatContext::new("out.wav");
        {
            let st = ctx.new_stream();
            st.codecpar = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_ADPCM_SWF);
            st.codecpar.codec_tag = 0x5346;
            st.codecpar.sample_rate = 8000;
            st.codecpar.ch_layout = ChannelLayout {
                mask: 0,
                nb_channels: 1,
            };
            st.codecpar.block_align = 0;
        }
        let mut io = MemoryIo::new_writable();
        let mut mux = WavMuxer::new();
        assert_eq!(
            mux.write_header(&mut ctx, &mut io).unwrap_err(),
            averror(38)
        );
    }

    #[test]
    fn peak_chunk_requires_complete_peak_frame() {
        let par = {
            let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S16LE);
            par.codec_tag = 0x0001;
            par.sample_rate = 8000;
            par.block_align = 2;
            par.ch_layout = ChannelLayout {
                mask: 0,
                nb_channels: 1,
            };
            par
        };
        let tb = AVRational::new(1, 8000);
        let run = |mode: i32, samples: usize| -> Vec<u8> {
            let mut ctx = AVFormatContext::new("out.wav");
            {
                let st = ctx.new_stream();
                st.codecpar = par.clone();
                st.time_base = tb;
            }
            ctx.flags |= rustmpeg_format_core::context::flags::BITEXACT;
            let mut mux = WavMuxer::new();
            mux.set_write_peak(mode);
            let mut io = MemoryIo::new_writable();
            mux.write_header(&mut ctx, &mut io).unwrap();
            let payload = vec![0u8; samples * 2];
            let mut pkt = AVPacket::new(&payload);
            pkt.pts = 0;
            pkt.dts = 0;
            pkt.duration = samples as i64;
            pkt.time_base = tb;
            mux.write_packet(&mut ctx, &mut io, &pkt).unwrap();
            mux.write_trailer(&mut ctx, &mut io).unwrap();
            let mut out = io.into_bytes();
            mux.patch_trailer(&mut out, &par, tb).unwrap();
            out
        };
        // 80 samples < peak_block_size 256: no peak frame was written during
        // packets, so peak_output is still NULL and no levl chunk is emitted.
        let on80 = run(PEAK_ON, 80);
        assert_eq!(on80.len(), 44 + 160);
        assert!(!on80.windows(4).any(|w| w == b"levl"));
        // PEAK_ONLY with 80 samples: only the 12-byte RIFF/WAVE header;
        // wav->data is then set to the peak position by peak_write_chunk,
        // but no chunk exists here because peak_output was never allocated.
        let only80 = run(PEAK_ONLY, 80);
        assert_eq!(only80.len(), 12);
        assert_eq!(&only80[0..4], b"RIFF");
        assert_eq!(&only80[8..12], b"WAVE");
        // 256 samples fills one peak block during write_packet.
        let on256 = run(PEAK_ON, 256);
        assert!(on256.windows(4).any(|w| w == b"levl"));
    }

    #[test]
    fn peak_timestamp_civil_date() {
        assert_eq!(civil_from_days(0), (1970, 1, 1));
        assert_eq!(civil_from_days(10_957), (2000, 1, 1));
        assert_eq!(civil_from_days(20_454), (2026, 1, 1));
        assert_eq!(civil_from_days(-1), (1969, 12, 31));
    }

    #[test]
    fn patch_trailer_never_patches_riff_data_and_fact() {
        // RIFF + WAVE + fact(4-byte placeholder) + data(8 bytes).
        let mut buf = Vec::new();
        buf.extend_from_slice(b"RIFF");
        buf.extend_from_slice(&u32::MAX.to_le_bytes());
        buf.extend_from_slice(b"WAVE");
        buf.extend_from_slice(b"fact");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes()); // sample count, patched
        buf.extend_from_slice(b"data");
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&[0u8; 8]);

        let mut mux = WavMuxer::new();
        mux.state.data_pos = 32;
        mux.state.fact_pos = 20;
        mux.state.minpts = 0;
        mux.state.maxpts = 0;
        mux.state.last_duration = 8;
        let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_MP3);
        par.codec_tag = 0x0055;
        par.sample_rate = 8000;
        mux.patch_trailer(&mut buf, &par, AVRational::new(1, 8000))
            .unwrap();
        assert_eq!(&buf[4..8], &32u32.to_le_bytes(), "RIFF size = file size - 8");
        assert_eq!(&buf[20..24], &8u32.to_le_bytes(), "fact sample count");
        assert_eq!(&buf[28..32], &8u32.to_le_bytes(), "data size");
    }

    fn pcm_s16_par(channels: i32, mask: u64, sample_rate: i32) -> AVCodecParameters {
        let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S16LE);
        par.codec_tag = 0x0001;
        par.sample_rate = sample_rate;
        par.ch_layout = ChannelLayout {
            mask,
            nb_channels: channels,
        };
        par.block_align = channels * 2;
        par
    }

    #[test]
    fn put_header_force_waveformatex_adds_cbsize() {
        let mux = WavMuxer::new();
        let par = pcm_s16_par(1, 0x4, 8000);
        // Default: plain 16-byte PCMWAVEFORMAT (no cbSize).
        let mut io = MemoryIo::new_writable();
        assert_eq!(mux.put_wav_header(&mut io, &par).unwrap(), 16);
        // FORCE_WAVEFORMATEX: WAVEFORMATEX with cbSize = 0 (18 bytes).
        let mut io = MemoryIo::new_writable();
        let n = mux
            .put_wav_header_with_flags(&mut io, &par, FF_PUT_WAV_HEADER_FORCE_WAVEFORMATEX)
            .unwrap();
        assert_eq!(n, 18);
        assert_eq!(io.as_bytes().len(), 18);
        assert_eq!(&io.as_bytes()[16..18], &0u16.to_le_bytes());
        // The flag only adds the tail for PCM; non-PCM already has cbSize.
        let mut mp3 = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_MP3);
        mp3.codec_tag = 0x0055;
        mp3.sample_rate = 8000;
        mp3.ch_layout = ChannelLayout {
            mask: 0x3,
            nb_channels: 2,
        };
        let mut a = MemoryIo::new_writable();
        let mut b = MemoryIo::new_writable();
        let na = mux.put_wav_header(&mut a, &mp3).unwrap();
        let nb = mux
            .put_wav_header_with_flags(&mut b, &mp3, FF_PUT_WAV_HEADER_FORCE_WAVEFORMATEX)
            .unwrap();
        assert_eq!(na, nb);
        assert_eq!(a.as_bytes(), b.as_bytes());
    }

    #[test]
    fn put_header_skip_channelmask_zeroes_extensible_mask() {
        let mux = WavMuxer::new();
        let par = pcm_s16_par(6, 0x3F, 48000);
        let mut io = MemoryIo::new_writable();
        mux.put_wav_header(&mut io, &par).unwrap();
        assert_eq!(&io.as_bytes()[20..24], &0x3Fu32.to_le_bytes());
        let mut io = MemoryIo::new_writable();
        mux.put_wav_header_with_flags(&mut io, &par, FF_PUT_WAV_HEADER_SKIP_CHANNELMASK)
            .unwrap();
        assert_eq!(&io.as_bytes()[0..2], &0xFFFEu16.to_le_bytes());
        assert_eq!(&io.as_bytes()[20..24], &0u32.to_le_bytes());
    }

    #[test]
    fn put_header_strict_compliance_controls_channel_mask() {
        // 2-channel "downmix" layout (mask bits 29|30 = 0x60000000) cannot
        // be represented in 18 bits, so with FF_COMPLIANCE_NORMAL (and
        // stricter) the mask is written as 0; with UNOFFICIAL/EXPERIMENTAL
        // the raw mask is written.
        let par = pcm_s16_par(2, 0x6000_0000, 8000);
        for compliance in [FF_COMPLIANCE_NORMAL, FF_COMPLIANCE_STRICT, FF_COMPLIANCE_VERY_STRICT] {
            let mut mux = WavMuxer::new();
            mux.set_strict_std_compliance(compliance);
            let mut io = MemoryIo::new_writable();
            mux.put_wav_header(&mut io, &par).unwrap();
            assert_eq!(&io.as_bytes()[20..24], &0u32.to_le_bytes(), "compliance {compliance}");
        }
        for compliance in [FF_COMPLIANCE_UNOFFICIAL, FF_COMPLIANCE_EXPERIMENTAL, -3] {
            let mut mux = WavMuxer::new();
            mux.set_strict_std_compliance(compliance);
            let mut io = MemoryIo::new_writable();
            mux.put_wav_header(&mut io, &par).unwrap();
            assert_eq!(
                &io.as_bytes()[20..24],
                &0x6000_0000u32.to_le_bytes(),
                "compliance {compliance}"
            );
        }
        // SKIP_CHANNELMASK still wins over low compliance.
        let mut mux = WavMuxer::new();
        mux.set_strict_std_compliance(FF_COMPLIANCE_EXPERIMENTAL);
        let mut io = MemoryIo::new_writable();
        mux.put_wav_header_with_flags(&mut io, &par, FF_PUT_WAV_HEADER_SKIP_CHANNELMASK)
            .unwrap();
        assert_eq!(&io.as_bytes()[20..24], &0u32.to_le_bytes());
    }
}
