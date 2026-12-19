//! Raw PCM demuxers/muxers and the shared PCM helpers.
//!
//! Literal port of FFmpeg release/9.1:
//! - `libavformat/pcm.c`: [`ff_pcm_default_packet_size`],
//!   [`ff_pcm_read_packet`], [`ff_pcm_read_seek`].
//! - `libavformat/pcmdec.c`: `pcm_read_header` + the `PCMDEF` demuxer table
//!   ([`PCM_DEMUX_FORMATS`]) and the `sln` demuxer.
//! - `libavformat/pcmenc.c`: the `PCMDEF` muxer table
//!   ([`PCM_MUX_FORMATS`]) writing through `ff_raw_write_packet`.
//! - `libavcodec/utils.c`: `av_get_exact_bits_per_sample` /
//!   `av_get_bits_per_sample` ([`av_get_bits_per_sample`]).
//!
//! These are the PCM paths the MPEG-PS/VOB demuxer feeds: DVD `LPCM`
//! (`PCM_DVD`/`PCM_DVDA`) and `PRIVATE_STREAM_1` PCM substreams.
//!
//! # Documented limits (vs. the C demuxer)
//!
//! * `av_opt_get(s->pb, "mime_type", ...)` has no AVIOContext option store
//!   here; [`PcmDemuxer::set_io_mime_type`] models the option. The
//!   `audio/L16` parsing (`rate=`, `channels=`, `endianness=`) is the literal
//!   `sscanf` logic from `pcm_read_header`.
//! * `av_assert0(par->bits_per_coded_sample > 0)` aborts in C; the Rust port
//!   returns `AVERROR_INVALIDDATA` for a non-PCM codec id instead.
//! * `av_get_packet()` returning 0 with an empty packet at EOF is surfaced as
//!   `AVERROR_EOF` at the [`InputFormat::read_packet`] boundary (the C demux
//!   loop treats the empty packet as end of file).
//! * `AVFormatContext` has no `data_offset` field; it is an explicit
//!   [`ff_pcm_read_seek`] parameter (0 for file-backed input, matching the
//!   common case).
//! * `ffstream(st)->cur_dts` has no `AVStream` field; the recomputed value is
//!   returned by [`ff_pcm_read_seek`] as `Ok(cur_dts)`.
//! * Logging (`av_log`) is not reproduced.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::{AVCodecParameters, ChannelLayout};
use rustmpeg_format_core::avio::{AvioRead, AvioWrite};
use rustmpeg_format_core::context::{AVFormatContext, AVStream, InputFormat, OutputFormat};
use rustmpeg_util::{
    AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational, AvRounding, av_rescale_rnd,
};

/// `AVERROR(EINVAL)`.
pub const AVERROR_EINVAL: i32 = -22;

/// `AVSEEK_FLAG_BACKWARD`.
pub const AVSEEK_FLAG_BACKWARD: i32 = 1;

/// `PCM_DEMUX_TARGET_FPS` (pcm.c).
const PCM_DEMUX_TARGET_FPS: i64 = 10;

/// `AV_CHANNEL_LAYOUT_MONO` (channel_layout.h): FL.
pub const AV_CHANNEL_LAYOUT_MONO: ChannelLayout = ChannelLayout {
    mask: 0x4,
    nb_channels: 1,
};

// ---------------------------------------------------------------------------
// libavutil/common.h helpers not present in rustmpeg-util
// ---------------------------------------------------------------------------

/// `av_clip64` (libavutil/common.h).
#[must_use]
pub fn av_clip64(a: i64, amin: i64, amax: i64) -> i64 {
    if a < amin {
        amin
    } else if a > amax {
        amax
    } else {
        a
    }
}

/// `av_clip` (libavutil/common.h), `int` domain.
#[must_use]
pub fn av_clip(a: i32, amin: i32, amax: i32) -> i32 {
    if a < amin {
        amin
    } else if a > amax {
        amax
    } else {
        a
    }
}

/// `av_log2` (libavutil/intmath.h): floor(log2(v)), 0 for v < 2.
#[must_use]
pub fn av_log2(v: u32) -> u32 {
    31 - v.leading_zeros()
}

// ---------------------------------------------------------------------------
// libavcodec/utils.c: bits-per-sample helpers
// ---------------------------------------------------------------------------

/// `av_get_exact_bits_per_sample` (libavcodec/utils.c).
///
/// Only codec ids declared by `rustmpeg-codec-core` are listed; every other
/// id falls into upstream's `default: return 0`.
#[must_use]
pub fn av_get_exact_bits_per_sample(codec_id: i32) -> i32 {
    match codec_id {
        AV_CODEC_ID_DFPWM => 1,
        AV_CODEC_ID_8SVX_EXP
        | AV_CODEC_ID_8SVX_FIB
        | AV_CODEC_ID_ADPCM_ARGO
        | AV_CODEC_ID_ADPCM_CT
        | AV_CODEC_ID_ADPCM_IMA_ALP
        | AV_CODEC_ID_ADPCM_IMA_AMV
        | AV_CODEC_ID_ADPCM_IMA_APC
        | AV_CODEC_ID_ADPCM_IMA_APM
        | AV_CODEC_ID_ADPCM_IMA_EA_SEAD
        | AV_CODEC_ID_ADPCM_IMA_MAGIX
        | AV_CODEC_ID_ADPCM_IMA_OKI
        | AV_CODEC_ID_ADPCM_IMA_WS
        | AV_CODEC_ID_ADPCM_IMA_SSI
        | AV_CODEC_ID_ADPCM_G722
        | AV_CODEC_ID_ADPCM_YAMAHA
        | AV_CODEC_ID_ADPCM_AICA
        | AV_CODEC_ID_ADPCM_RHETOREX => 4,
        AV_CODEC_ID_PCM_ALAW
        | AV_CODEC_ID_PCM_MULAW
        | AV_CODEC_ID_PCM_VIDC
        | AV_CODEC_ID_PCM_S8
        | AV_CODEC_ID_PCM_S8_PLANAR
        | AV_CODEC_ID_PCM_SGA
        | AV_CODEC_ID_PCM_U8
        | AV_CODEC_ID_DSD_LSBF
        | AV_CODEC_ID_DSD_MSBF
        | AV_CODEC_ID_DSD_LSBF_PLANAR
        | AV_CODEC_ID_DSD_MSBF_PLANAR
        | AV_CODEC_ID_SDX2_DPCM
        | AV_CODEC_ID_CBD2_DPCM
        | AV_CODEC_ID_DERF_DPCM
        | AV_CODEC_ID_WADY_DPCM
        | AV_CODEC_ID_ADPCM_CIRCUS => 8,
        AV_CODEC_ID_PCM_S16BE
        | AV_CODEC_ID_PCM_S16BE_PLANAR
        | AV_CODEC_ID_PCM_S16LE
        | AV_CODEC_ID_PCM_S16LE_PLANAR
        | AV_CODEC_ID_PCM_U16BE
        | AV_CODEC_ID_PCM_U16LE => 16,
        AV_CODEC_ID_PCM_S24DAUD
        | AV_CODEC_ID_PCM_S24BE
        | AV_CODEC_ID_PCM_S24LE
        | AV_CODEC_ID_PCM_S24LE_PLANAR
        | AV_CODEC_ID_PCM_U24BE
        | AV_CODEC_ID_PCM_U24LE => 24,
        AV_CODEC_ID_PCM_S32BE
        | AV_CODEC_ID_PCM_S32LE
        | AV_CODEC_ID_PCM_S32LE_PLANAR
        | AV_CODEC_ID_PCM_U32BE
        | AV_CODEC_ID_PCM_U32LE
        | AV_CODEC_ID_PCM_F32BE
        | AV_CODEC_ID_PCM_F32LE
        | AV_CODEC_ID_PCM_F24LE
        | AV_CODEC_ID_PCM_F16LE => 32,
        AV_CODEC_ID_PCM_F64BE
        | AV_CODEC_ID_PCM_F64LE
        | AV_CODEC_ID_PCM_S64BE
        | AV_CODEC_ID_PCM_S64LE => 64,
        _ => 0,
    }
}

/// `av_get_bits_per_sample` (libavcodec/utils.c).
#[must_use]
pub fn av_get_bits_per_sample(codec_id: i32) -> i32 {
    match codec_id {
        AV_CODEC_ID_DFPWM => 1,
        AV_CODEC_ID_ADPCM_IMA_CITRIX | AV_CODEC_ID_ADPCM_SBPRO_2 | AV_CODEC_ID_G728 => 2,
        AV_CODEC_ID_ADPCM_SBPRO_3 => 3,
        AV_CODEC_ID_ADPCM_SBPRO_4
        | AV_CODEC_ID_ADPCM_IMA_WAV
        | AV_CODEC_ID_ADPCM_IMA_XBOX
        | AV_CODEC_ID_ADPCM_IMA_QT
        | AV_CODEC_ID_ADPCM_SWF
        | AV_CODEC_ID_ADPCM_MS => 4,
        _ => av_get_exact_bits_per_sample(codec_id),
    }
}

// ---------------------------------------------------------------------------
// libavformat/pcm.c
// ---------------------------------------------------------------------------

/// `ff_pcm_default_packet_size` (pcm.c): packet size in bytes for the raw
/// PCM read loop, or `AVERROR_EINVAL` when `block_align` is unset.
#[must_use]
pub fn ff_pcm_default_packet_size(par: &AVCodecParameters) -> i32 {
    if par.block_align <= 0 {
        return AVERROR_EINVAL;
    }

    let max_samples = i32::MAX / par.block_align;
    let bits_per_sample = av_get_bits_per_sample(par.codec_id);
    let mut bitrate = par.bit_rate;

    // Don't trust the codecpar bitrate if we can calculate it ourselves.
    if bits_per_sample > 0
        && par.sample_rate > 0
        && par.ch_layout.nb_channels > 0
        && i64::from(par.sample_rate) * i64::from(par.ch_layout.nb_channels)
            < i64::MAX / i64::from(bits_per_sample)
    {
        bitrate = i64::from(bits_per_sample)
            * i64::from(par.sample_rate)
            * i64::from(par.ch_layout.nb_channels);
    }

    let nb_samples: i32 = if bitrate > 0 {
        let v = bitrate / 8 / PCM_DEMUX_TARGET_FPS / i64::from(par.block_align);
        let v = av_clip64(v, 1, i64::from(max_samples)) as i32;
        1 << av_log2(v as u32)
    } else {
        // Fallback to a size based method for a non-pcm codec with unknown
        // bitrate.
        av_clip(4096 / par.block_align, 1, max_samples)
    };

    par.block_align * nb_samples
}

/// `av_get_packet()` without the refcounting details: read up to `size`
/// bytes into `pkt`, return the byte count (short at EOF), 0 at EOF, or a
/// negative error. `pkt.pos` is the position before the payload.
fn av_get_packet(io: &mut dyn AvioRead, pkt: &mut AVPacket, size: i32) -> i32 {
    let pos = io.avio_tell();
    let want = size.max(0) as usize;
    let mut data = vec![0u8; want];
    let mut n = 0usize;
    let mut err = 0i32;
    while n < want {
        match io.avio_read(&mut data[n..]) {
            Ok(0) => break,
            Ok(k) => n += k,
            Err(e) => {
                err = e;
                break;
            }
        }
    }
    if n == 0 {
        // av_packet_unref() on a failed/empty read.
        *pkt = AVPacket::default();
        return if err != 0 { err } else { 0 };
    }
    *pkt = AVPacket::new(&data[..n]);
    pkt.pos = pos;
    n as i32
}

/// `ff_pcm_read_packet` (pcm.c): read one raw PCM packet sized by
/// [`ff_pcm_default_packet_size`].
pub fn ff_pcm_read_packet(
    io: &mut dyn AvioRead,
    par: &AVCodecParameters,
    pkt: &mut AVPacket,
) -> i32 {
    let size = ff_pcm_default_packet_size(par);
    if size < 0 {
        return size;
    }

    let ret = av_get_packet(io, pkt, size);

    pkt.flags &= !rustmpeg_util::pkt_flag::CORRUPT;
    pkt.stream_index = 0;

    ret
}

/// `ff_pcm_read_seek` (pcm.c): seek to `timestamp` (in `st.time_base`),
/// aligning to `block_align`, and seek the IO to the corresponding byte.
///
/// Returns the recomputed `ffstream(st)->cur_dts` on success (the field has
/// no `AVStream` equivalent here) or the C error value (`-1` for invalid
/// parameters, `avio_seek`'s error otherwise).
pub fn ff_pcm_read_seek(
    io: &mut dyn AvioRead,
    st: &AVStream,
    data_offset: i64,
    _stream_index: i32,
    timestamp: i64,
    flags: i32,
) -> Result<i64, i32> {
    let par = &st.codecpar;

    let block_align = if par.block_align != 0 {
        par.block_align
    } else {
        (av_get_bits_per_sample(par.codec_id) * par.ch_layout.nb_channels) >> 3
    };
    let byte_rate = if par.bit_rate != 0 {
        par.bit_rate >> 3
    } else {
        i64::from(block_align) * i64::from(par.sample_rate)
    };

    if block_align <= 0
        || byte_rate <= 0
        || timestamp.max(i64::from(st.time_base.num)) > i64::MAX / byte_rate
    {
        return Err(-1);
    }
    let mut timestamp = timestamp;
    if timestamp < 0 {
        timestamp = 0;
    }

    // compute the position by aligning it to block_align
    let pos = av_rescale_rnd(
        timestamp.wrapping_mul(byte_rate),
        i64::from(st.time_base.num),
        i64::from(st.time_base.den) * i64::from(block_align),
        if flags & AVSEEK_FLAG_BACKWARD != 0 {
            AvRounding::Down
        } else {
            AvRounding::Up
        },
    );

    if pos > (i64::MAX - data_offset.max(0)) / i64::from(block_align) {
        return Err(-1);
    }
    let pos = pos * i64::from(block_align);

    // recompute exact position
    let cur_dts = rustmpeg_util::av_rescale(
        pos,
        i64::from(st.time_base.den),
        byte_rate * i64::from(st.time_base.num),
    );
    match io.avio_seek(pos + data_offset, 0) {
        Ok(_) => Ok(cur_dts),
        Err(ret) => Err(ret),
    }
}

// ---------------------------------------------------------------------------
// libavformat/pcmdec.c / pcmenc.c shared descriptor
// ---------------------------------------------------------------------------

/// One `PCMDEF` instantiation: the public fields of an FFInputFormat /
/// FFOutputFormat PCM entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PcmFormat {
    pub name: &'static str,
    pub long_name: &'static str,
    /// `"ext"` or `""` for NULL.
    pub extensions: &'static str,
    /// `.p.mime_type` (`"audio/L16"` for s16be, `""` otherwise).
    pub mime_type: &'static str,
    /// `raw_codec_id` / `audio_codec`.
    pub codec_id: i32,
}

/// `PCMDEF` table from pcmdec.c (little-endian `AV_NE` expansion).
pub const PCM_DEMUX_FORMATS: &[PcmFormat] = &[
    PcmFormat {
        name: "f64be",
        long_name: "PCM 64-bit floating-point big-endian",
        extensions: "",
        mime_type: "",
        codec_id: AV_CODEC_ID_PCM_F64BE,
    },
    PcmFormat {
        name: "f64le",
        long_name: "PCM 64-bit floating-point little-endian",
        extensions: "",
        mime_type: "",
        codec_id: AV_CODEC_ID_PCM_F64LE,
    },
    PcmFormat {
        name: "f32be",
        long_name: "PCM 32-bit floating-point big-endian",
        extensions: "",
        mime_type: "",
        codec_id: AV_CODEC_ID_PCM_F32BE,
    },
    PcmFormat {
        name: "f32le",
        long_name: "PCM 32-bit floating-point little-endian",
        extensions: "",
        mime_type: "",
        codec_id: AV_CODEC_ID_PCM_F32LE,
    },
    PcmFormat {
        name: "s32be",
        long_name: "PCM signed 32-bit big-endian",
        extensions: "",
        mime_type: "",
        codec_id: AV_CODEC_ID_PCM_S32BE,
    },
    PcmFormat {
        name: "s32le",
        long_name: "PCM signed 32-bit little-endian",
        extensions: "",
        mime_type: "",
        codec_id: AV_CODEC_ID_PCM_S32LE,
    },
    PcmFormat {
        name: "s24be",
        long_name: "PCM signed 24-bit big-endian",
        extensions: "",
        mime_type: "",
        codec_id: AV_CODEC_ID_PCM_S24BE,
    },
    PcmFormat {
        name: "s24le",
        long_name: "PCM signed 24-bit little-endian",
        extensions: "",
        mime_type: "",
        codec_id: AV_CODEC_ID_PCM_S24LE,
    },
    PcmFormat {
        name: "s16be",
        long_name: "PCM signed 16-bit big-endian",
        extensions: "",
        mime_type: "audio/L16",
        codec_id: AV_CODEC_ID_PCM_S16BE,
    },
    PcmFormat {
        name: "s16le",
        long_name: "PCM signed 16-bit little-endian",
        extensions: "sw",
        mime_type: "",
        codec_id: AV_CODEC_ID_PCM_S16LE,
    },
    PcmFormat {
        name: "s8",
        long_name: "PCM signed 8-bit",
        extensions: "sb",
        mime_type: "",
        codec_id: AV_CODEC_ID_PCM_S8,
    },
    PcmFormat {
        name: "u32be",
        long_name: "PCM unsigned 32-bit big-endian",
        extensions: "",
        mime_type: "",
        codec_id: AV_CODEC_ID_PCM_U32BE,
    },
    PcmFormat {
        name: "u32le",
        long_name: "PCM unsigned 32-bit little-endian",
        extensions: "",
        mime_type: "",
        codec_id: AV_CODEC_ID_PCM_U32LE,
    },
    PcmFormat {
        name: "u24be",
        long_name: "PCM unsigned 24-bit big-endian",
        extensions: "",
        mime_type: "",
        codec_id: AV_CODEC_ID_PCM_U24BE,
    },
    PcmFormat {
        name: "u24le",
        long_name: "PCM unsigned 24-bit little-endian",
        extensions: "",
        mime_type: "",
        codec_id: AV_CODEC_ID_PCM_U24LE,
    },
    PcmFormat {
        name: "u16be",
        long_name: "PCM unsigned 16-bit big-endian",
        extensions: "",
        mime_type: "",
        codec_id: AV_CODEC_ID_PCM_U16BE,
    },
    PcmFormat {
        name: "u16le",
        long_name: "PCM unsigned 16-bit little-endian",
        extensions: "uw",
        mime_type: "",
        codec_id: AV_CODEC_ID_PCM_U16LE,
    },
    PcmFormat {
        name: "u8",
        long_name: "PCM unsigned 8-bit",
        extensions: "ub",
        mime_type: "",
        codec_id: AV_CODEC_ID_PCM_U8,
    },
    PcmFormat {
        name: "alaw",
        long_name: "PCM A-law",
        extensions: "al",
        mime_type: "",
        codec_id: AV_CODEC_ID_PCM_ALAW,
    },
    PcmFormat {
        name: "mulaw",
        long_name: "PCM mu-law",
        extensions: "ul",
        mime_type: "",
        codec_id: AV_CODEC_ID_PCM_MULAW,
    },
    PcmFormat {
        name: "vidc",
        long_name: "PCM Archimedes VIDC",
        extensions: "",
        mime_type: "",
        codec_id: AV_CODEC_ID_PCM_VIDC,
    },
];

/// `PCMDEF` table from pcmenc.c (same entries as the demuxer table; the
/// muxer table has no mime types).
pub const PCM_MUX_FORMATS: &[PcmFormat] = &[
    PcmFormat {
        name: "f64be",
        long_name: "PCM 64-bit floating-point big-endian",
        extensions: "",
        mime_type: "",
        codec_id: AV_CODEC_ID_PCM_F64BE,
    },
    PcmFormat {
        name: "f64le",
        long_name: "PCM 64-bit floating-point little-endian",
        extensions: "",
        mime_type: "",
        codec_id: AV_CODEC_ID_PCM_F64LE,
    },
    PcmFormat {
        name: "f32be",
        long_name: "PCM 32-bit floating-point big-endian",
        extensions: "",
        mime_type: "",
        codec_id: AV_CODEC_ID_PCM_F32BE,
    },
    PcmFormat {
        name: "f32le",
        long_name: "PCM 32-bit floating-point little-endian",
        extensions: "",
        mime_type: "",
        codec_id: AV_CODEC_ID_PCM_F32LE,
    },
    PcmFormat {
        name: "s32be",
        long_name: "PCM signed 32-bit big-endian",
        extensions: "",
        mime_type: "",
        codec_id: AV_CODEC_ID_PCM_S32BE,
    },
    PcmFormat {
        name: "s32le",
        long_name: "PCM signed 32-bit little-endian",
        extensions: "",
        mime_type: "",
        codec_id: AV_CODEC_ID_PCM_S32LE,
    },
    PcmFormat {
        name: "s24be",
        long_name: "PCM signed 24-bit big-endian",
        extensions: "",
        mime_type: "",
        codec_id: AV_CODEC_ID_PCM_S24BE,
    },
    PcmFormat {
        name: "s24le",
        long_name: "PCM signed 24-bit little-endian",
        extensions: "",
        mime_type: "",
        codec_id: AV_CODEC_ID_PCM_S24LE,
    },
    PcmFormat {
        name: "s16be",
        long_name: "PCM signed 16-bit big-endian",
        extensions: "",
        mime_type: "",
        codec_id: AV_CODEC_ID_PCM_S16BE,
    },
    PcmFormat {
        name: "s16le",
        long_name: "PCM signed 16-bit little-endian",
        extensions: "sw",
        mime_type: "",
        codec_id: AV_CODEC_ID_PCM_S16LE,
    },
    PcmFormat {
        name: "s8",
        long_name: "PCM signed 8-bit",
        extensions: "sb",
        mime_type: "",
        codec_id: AV_CODEC_ID_PCM_S8,
    },
    PcmFormat {
        name: "u32be",
        long_name: "PCM unsigned 32-bit big-endian",
        extensions: "",
        mime_type: "",
        codec_id: AV_CODEC_ID_PCM_U32BE,
    },
    PcmFormat {
        name: "u32le",
        long_name: "PCM unsigned 32-bit little-endian",
        extensions: "",
        mime_type: "",
        codec_id: AV_CODEC_ID_PCM_U32LE,
    },
    PcmFormat {
        name: "u24be",
        long_name: "PCM unsigned 24-bit big-endian",
        extensions: "",
        mime_type: "",
        codec_id: AV_CODEC_ID_PCM_U24BE,
    },
    PcmFormat {
        name: "u24le",
        long_name: "PCM unsigned 24-bit little-endian",
        extensions: "",
        mime_type: "",
        codec_id: AV_CODEC_ID_PCM_U24LE,
    },
    PcmFormat {
        name: "u16be",
        long_name: "PCM unsigned 16-bit big-endian",
        extensions: "",
        mime_type: "",
        codec_id: AV_CODEC_ID_PCM_U16BE,
    },
    PcmFormat {
        name: "u16le",
        long_name: "PCM unsigned 16-bit little-endian",
        extensions: "uw",
        mime_type: "",
        codec_id: AV_CODEC_ID_PCM_U16LE,
    },
    PcmFormat {
        name: "u8",
        long_name: "PCM unsigned 8-bit",
        extensions: "ub",
        mime_type: "",
        codec_id: AV_CODEC_ID_PCM_U8,
    },
    PcmFormat {
        name: "alaw",
        long_name: "PCM A-law",
        extensions: "al",
        mime_type: "",
        codec_id: AV_CODEC_ID_PCM_ALAW,
    },
    PcmFormat {
        name: "mulaw",
        long_name: "PCM mu-law",
        extensions: "ul",
        mime_type: "",
        codec_id: AV_CODEC_ID_PCM_MULAW,
    },
    PcmFormat {
        name: "vidc",
        long_name: "PCM Archimedes VIDC",
        extensions: "",
        mime_type: "",
        codec_id: AV_CODEC_ID_PCM_VIDC,
    },
];

/// Look up a demuxer entry by name (`av_find_input_format` analogue for
/// this family).
#[must_use]
pub fn find_demux_format(name: &str) -> Option<&'static PcmFormat> {
    PCM_DEMUX_FORMATS.iter().find(|f| f.name == name)
}

/// Look up a muxer entry by name.
#[must_use]
pub fn find_mux_format(name: &str) -> Option<&'static PcmFormat> {
    PCM_MUX_FORMATS.iter().find(|f| f.name == name)
}

// ---------------------------------------------------------------------------
// libavformat/pcmdec.c
// ---------------------------------------------------------------------------

/// `PCMAudioDemuxerContext`: AVOption-backed sample rate + channel layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PcmAudioDemuxerContext {
    pub sample_rate: i32,
    pub ch_layout: ChannelLayout,
}

impl Default for PcmAudioDemuxerContext {
    fn default() -> Self {
        // pcm_options: sample_rate 44100, ch_layout "mono".
        Self {
            sample_rate: 44100,
            ch_layout: AV_CHANNEL_LAYOUT_MONO,
        }
    }
}

impl PcmAudioDemuxerContext {
    /// `sln_options`: sample_rate 8000, ch_layout "mono".
    #[must_use]
    pub fn sln() -> Self {
        Self {
            sample_rate: 8000,
            ch_layout: AV_CHANNEL_LAYOUT_MONO,
        }
    }
}

/// `av_stristart` (avstring.c): case-insensitive prefix match. Returns the
/// remainder of `haystack` after `prefix`, or `None`.
#[must_use]
pub fn av_stristart<'a>(haystack: &'a str, prefix: &str) -> Option<&'a str> {
    let h = haystack.as_bytes();
    let p = prefix.as_bytes();
    if h.len() < p.len() {
        return None;
    }
    if h[..p.len()]
        .iter()
        .zip(p)
        .all(|(a, b)| a.to_ascii_lowercase() == b.to_ascii_lowercase())
    {
        Some(&haystack[p.len()..])
    } else {
        None
    }
}

/// Skip leading ASCII whitespace (a leading space in a `sscanf` format
/// matches zero or more whitespace characters).
fn skip_ws(s: &str) -> &str {
    s.trim_start_matches(|c: char| c.is_ascii_whitespace())
}

/// `sscanf(s, "%d", &v) == 1` for an integer at the start of `s`.
fn sscanf_int(s: &str) -> Option<i32> {
    let s = skip_ws(s);
    let bytes = s.as_bytes();
    let mut i = 0usize;
    if i < bytes.len() && (bytes[i] == b'-' || bytes[i] == b'+') {
        i += 1;
    }
    let start_digits = i;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    if i == start_digits {
        return None;
    }
    s[..i].parse::<i32>().ok()
}

/// `sscanf(s, " rate=%d", &rate) == 1`.
fn sscanf_rate(s: &str) -> Option<i32> {
    sscanf_int(skip_ws(s).strip_prefix("rate=")?)
}

/// `sscanf(s, " channels=%d", &channels) == 1`.
fn sscanf_channels(s: &str) -> Option<i32> {
    sscanf_int(skip_ws(s).strip_prefix("channels=")?)
}

/// `sscanf(s, " endianness=%13s", val) == 1`: at most 13 non-space chars.
fn sscanf_endianness(s: &str) -> Option<String> {
    let rest = skip_ws(s).strip_prefix("endianness=")?;
    let val: String = rest
        .chars()
        .take(13)
        .take_while(|c| !c.is_ascii_whitespace())
        .collect();
    if val.is_empty() { None } else { Some(val) }
}

/// The `mime_type` negotiation of `pcm_read_header` (audio/L16).
///
/// Returns `Err(AVERROR_INVALIDDATA)` for an invalid sample rate, exactly
/// like upstream.
pub fn pcm_parse_mime_type(
    mime_type: &str,
    iformat_mime_type: &str,
    par: &mut AVCodecParameters,
) -> Result<(), i32> {
    let Some(mut options) = av_stristart(mime_type, iformat_mime_type) else {
        return Ok(());
    };

    let mut rate = 0i32;
    let mut channels = 0i32;
    let mut little_endian = false;

    // while (options = strchr(options, ';')) { options++; ... }
    while let Some(semi) = options.find(';') {
        options = &options[semi + 1..];
        if rate == 0 {
            if let Some(v) = sscanf_rate(options) {
                rate = v;
            }
        }
        if channels == 0 {
            if let Some(v) = sscanf_channels(options) {
                channels = v;
            }
        }
        if !little_endian {
            if let Some(val) = sscanf_endianness(options) {
                little_endian = val == "little-endian";
            }
        }
    }

    if rate <= 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    par.sample_rate = rate;
    if channels > 0 {
        // av_channel_layout_uninit() then nb_channels = channels.
        par.ch_layout = ChannelLayout {
            mask: 0,
            nb_channels: channels,
        };
    }
    if little_endian {
        par.codec_id = AV_CODEC_ID_PCM_S16LE;
    }
    Ok(())
}

/// Raw PCM demuxer (`ff_pcm_*_demuxer` / `ff_sln_demuxer`).
pub struct PcmDemuxer {
    spec: &'static PcmFormat,
    /// AVOptions (`sample_rate`, `ch_layout`).
    pub opts: PcmAudioDemuxerContext,
    /// `AVFMT_NOTIMESTAMPS` (false for `sln`). The local `InputFormat` trait
    /// carries no format flags, so the flag is exposed here.
    pub notimestamps: bool,
    /// Modelled `AVIOContext` option `mime_type` (see module docs).
    io_mime_type: Option<String>,
}

impl PcmDemuxer {
    /// A `PCMDEF` demuxer (default options: 44100 Hz mono).
    #[must_use]
    pub fn new(spec: &'static PcmFormat) -> Self {
        Self {
            spec,
            opts: PcmAudioDemuxerContext::default(),
            notimestamps: true,
            io_mime_type: None,
        }
    }

    /// The `sln` demuxer (default options: 8000 Hz mono, no
    /// `AVFMT_NOTIMESTAMPS`).
    #[must_use]
    pub fn new_sln() -> Self {
        Self {
            spec: &SLN_FORMAT,
            opts: PcmAudioDemuxerContext::sln(),
            notimestamps: false,
            io_mime_type: None,
        }
    }

    /// Model `av_opt_get(s->pb, "mime_type", ...)`: the AVIO option value.
    pub fn set_io_mime_type(&mut self, mime_type: Option<&str>) {
        self.io_mime_type = mime_type.map(str::to_string);
    }

    #[must_use]
    pub fn spec(&self) -> &'static PcmFormat {
        self.spec
    }

    /// `pcm_read_header`.
    fn pcm_read_header(
        &self,
        ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
    ) -> Result<(), i32> {
        let st = ctx.new_stream();
        let par = &mut st.codecpar;

        par.codec_type = rustmpeg_format_core::format::media_type::AUDIO;
        par.codec_id = self.spec.codec_id;
        par.sample_rate = self.opts.sample_rate;
        // av_channel_layout_copy(): the mask+count pair is copied.
        par.ch_layout = self.opts.ch_layout;

        if let Some(mime_type) = &self.io_mime_type {
            if !self.spec.mime_type.is_empty() {
                pcm_parse_mime_type(mime_type, self.spec.mime_type, par)?;
            }
        }

        par.bits_per_coded_sample = av_get_bits_per_sample(par.codec_id);

        // av_assert0(par->bits_per_coded_sample > 0): abort in C.
        if par.bits_per_coded_sample <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        par.block_align = par.bits_per_coded_sample * par.ch_layout.nb_channels / 8;

        // avpriv_set_pts_info(st, 64, 1, par->sample_rate)
        st.time_base = AVRational::new(1, par.sample_rate);
        st.pts_wrap_bits = 64;
        Ok(())
    }
}

/// `ff_sln_demuxer` (pcmdec.c, `CONFIG_SLN_DEMUXER`).
pub const SLN_FORMAT: PcmFormat = PcmFormat {
    name: "sln",
    long_name: "Asterisk raw pcm",
    extensions: "sln",
    mime_type: "",
    codec_id: AV_CODEC_ID_PCM_S16LE,
};

impl InputFormat for PcmDemuxer {
    fn probe(&self, _data: &[u8]) -> i32 {
        // No read_probe upstream: the raw demuxer never wins by content.
        0
    }

    fn name(&self) -> &'static str {
        self.spec.name
    }

    fn long_name(&self) -> &'static str {
        self.spec.long_name
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        ctx.format_name = self.spec.name.to_string();
        ctx.format_long_name = self.spec.long_name.to_string();
        self.pcm_read_header(ctx, io)
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let Some(st) = ctx.streams.first() else {
            return Err(AVERROR_INVALIDDATA);
        };
        let mut pkt = AVPacket::default();
        let ret = ff_pcm_read_packet(io, &st.codecpar, &mut pkt);
        if ret < 0 {
            return Err(ret);
        }
        if ret == 0 {
            // av_get_packet() returned 0 with an empty packet at EOF.
            return Err(AVERROR_EOF);
        }
        Ok(pkt)
    }

    fn read_seek(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        ts: i64,
        by_bytes: bool,
    ) -> Result<(), i32> {
        let Some(st) = ctx.streams.first() else {
            return Err(AVERROR_INVALIDDATA);
        };
        let flags = if by_bytes { AVSEEK_FLAG_BYTE } else { 0 };
        ff_pcm_read_seek(io, st, 0, 0, ts, flags).map(|_| ())
    }
}

/// `AVSEEK_FLAG_BYTE`.
pub const AVSEEK_FLAG_BYTE: i32 = 2;

// ---------------------------------------------------------------------------
// libavformat/pcmenc.c
// ---------------------------------------------------------------------------

/// `ff_raw_write_packet` (rawenc.c): write the packet payload verbatim.
pub fn ff_raw_write_packet(
    _ctx: &mut AVFormatContext,
    io: &mut dyn AvioWrite,
    pkt: &AVPacket,
) -> Result<(), i32> {
    io.avio_write(pkt.data())?;
    Ok(())
}

/// Raw PCM muxer (`ff_pcm_*_muxer`).
pub struct PcmMuxer {
    spec: &'static PcmFormat,
}

impl PcmMuxer {
    #[must_use]
    pub fn new(spec: &'static PcmFormat) -> Self {
        Self { spec }
    }

    #[must_use]
    pub fn spec(&self) -> &'static PcmFormat {
        self.spec
    }
}

impl OutputFormat for PcmMuxer {
    fn name(&self) -> &'static str {
        self.spec.name
    }

    fn long_name(&self) -> &'static str {
        self.spec.long_name
    }

    fn write_header(
        &mut self,
        ctx: &mut AVFormatContext,
        _io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        ctx.format_name = self.spec.name.to_string();
        ctx.format_long_name = self.spec.long_name.to_string();
        Ok(())
    }

    fn write_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        ff_raw_write_packet(ctx, io, pkt)
    }

    fn write_trailer(
        &mut self,
        _ctx: &mut AVFormatContext,
        _io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_format_core::avio::MemoryIo;
    use rustmpeg_format_core::context::InputFormat;
    use rustmpeg_util::AVERROR_EOF;

    fn codec_par(
        codec_id: i32,
        sample_rate: i32,
        channels: i32,
        block_align: i32,
    ) -> AVCodecParameters {
        AVCodecParameters {
            codec_id,
            sample_rate,
            ch_layout: ChannelLayout {
                mask: 0,
                nb_channels: channels,
            },
            block_align,
            ..AVCodecParameters::default()
        }
    }

    #[test]
    fn bits_per_sample_table() {
        assert_eq!(av_get_bits_per_sample(AV_CODEC_ID_PCM_S16LE), 16);
        assert_eq!(av_get_bits_per_sample(AV_CODEC_ID_PCM_S24BE), 24);
        assert_eq!(av_get_bits_per_sample(AV_CODEC_ID_PCM_F64BE), 64);
        assert_eq!(av_get_bits_per_sample(AV_CODEC_ID_PCM_U8), 8);
        assert_eq!(av_get_bits_per_sample(AV_CODEC_ID_PCM_ALAW), 8);
        assert_eq!(av_get_bits_per_sample(AV_CODEC_ID_PCM_VIDC), 8);
        // 4-bit and 8-bit families from av_get_exact_bits_per_sample.
        assert_eq!(av_get_bits_per_sample(AV_CODEC_ID_8SVX_EXP), 4);
        assert_eq!(av_get_bits_per_sample(AV_CODEC_ID_8SVX_FIB), 4);
        assert_eq!(av_get_bits_per_sample(AV_CODEC_ID_DSD_MSBF), 8);
        assert_eq!(av_get_bits_per_sample(AV_CODEC_ID_DSD_LSBF_PLANAR), 8);
        assert_eq!(av_get_bits_per_sample(AV_CODEC_ID_SDX2_DPCM), 8);
        assert_eq!(av_get_bits_per_sample(AV_CODEC_ID_CBD2_DPCM), 8);
        assert_eq!(av_get_bits_per_sample(AV_CODEC_ID_DERF_DPCM), 8);
        assert_eq!(av_get_bits_per_sample(AV_CODEC_ID_WADY_DPCM), 8);
        // Only av_get_bits_per_sample knows G728 (2 bits).
        assert_eq!(av_get_bits_per_sample(AV_CODEC_ID_G728), 2);
        assert_eq!(av_get_exact_bits_per_sample(AV_CODEC_ID_G728), 0);
        // PCM_DVD is not in upstream's switch.
        assert_eq!(av_get_bits_per_sample(AV_CODEC_ID_PCM_DVD), 0);
        assert_eq!(av_get_bits_per_sample(AV_CODEC_ID_MP2), 0);
    }

    #[test]
    fn default_packet_size_matches_upstream_formula() {
        // 16-bit 44.1 kHz stereo: bitrate = 16*44100*2 = 1411200;
        // 1411200/8/10/4 = 4410 -> 1<<12 = 4096 samples -> 16384 bytes.
        let par = codec_par(AV_CODEC_ID_PCM_S16LE, 44100, 2, 4);
        assert_eq!(ff_pcm_default_packet_size(&par), 16384);

        // 16-bit 8 kHz mono: 128000/8/10/2 = 800 -> 1<<9 = 512 -> 1024.
        let par = codec_par(AV_CODEC_ID_PCM_S16LE, 8000, 1, 2);
        assert_eq!(ff_pcm_default_packet_size(&par), 1024);

        // No bitrate and non-PCM codec: no av_log2 in the fallback branch:
        // 4096/3 = 1365 samples -> 1365*3 = 4095 bytes.
        let par = codec_par(AV_CODEC_ID_MP2, 0, 0, 3);
        assert_eq!(ff_pcm_default_packet_size(&par), 4095);

        // block_align unset: EINVAL.
        let par = codec_par(AV_CODEC_ID_PCM_S16LE, 8000, 1, 0);
        assert_eq!(ff_pcm_default_packet_size(&par), AVERROR_EINVAL);
    }

    #[test]
    fn demux_header_and_packets() {
        let data: Vec<u8> = (0..2000u32).map(|i| (i * 7) as u8).collect();
        let mut d = PcmDemuxer::new(find_demux_format("s16le").unwrap());
        d.opts = PcmAudioDemuxerContext {
            sample_rate: 8000,
            ch_layout: AV_CHANNEL_LAYOUT_MONO,
        };
        let mut ctx = AVFormatContext::new("t.sw");
        let mut io = MemoryIo::from_slice(&data);
        d.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(ctx.streams.len(), 1);
        assert_eq!(ctx.streams[0].codecpar.codec_id, AV_CODEC_ID_PCM_S16LE);
        assert_eq!(ctx.streams[0].codecpar.sample_rate, 8000);
        assert_eq!(ctx.streams[0].codecpar.block_align, 2);
        assert_eq!(ctx.streams[0].time_base, AVRational::new(1, 8000));
        assert_eq!(ctx.streams[0].pts_wrap_bits, 64);

        let mut sizes = Vec::new();
        let mut payload = Vec::new();
        loop {
            match d.read_packet(&mut ctx, &mut io) {
                Ok(p) => {
                    sizes.push(p.size());
                    payload.extend_from_slice(p.data());
                }
                Err(e) => {
                    assert_eq!(e, AVERROR_EOF);
                    break;
                }
            }
        }
        assert_eq!(sizes, vec![1024, 976]);
        assert_eq!(payload, data);
    }

    #[test]
    fn mime_type_parsing() {
        let mut par = codec_par(AV_CODEC_ID_PCM_S16BE, 44100, 1, 2);
        pcm_parse_mime_type(
            "audio/L16; rate=8000; channels=2; endianness=little-endian",
            "audio/L16",
            &mut par,
        )
        .unwrap();
        assert_eq!(par.sample_rate, 8000);
        assert_eq!(par.ch_layout.nb_channels, 2);
        assert_eq!(par.codec_id, AV_CODEC_ID_PCM_S16LE);

        let mut par = codec_par(AV_CODEC_ID_PCM_S16BE, 44100, 1, 2);
        pcm_parse_mime_type("audio/L16; channels=2", "audio/L16", &mut par).unwrap_err();
        // Invalid rate leaves the parameters untouched.
        assert_eq!(par.sample_rate, 44100);

        // Non-matching mime type: no change.
        let mut par = codec_par(AV_CODEC_ID_PCM_S16BE, 44100, 1, 2);
        pcm_parse_mime_type("audio/G722; rate=8000", "audio/L16", &mut par).unwrap();
        assert_eq!(par.sample_rate, 44100);
    }

    #[test]
    fn seek_aligns_to_block() {
        let data = vec![0u8; 4000];
        let mut io = MemoryIo::from_slice(&data);
        let mut st = AVStream::new(0);
        st.codecpar = codec_par(AV_CODEC_ID_PCM_S16LE, 8000, 1, 2);
        st.time_base = AVRational::new(1, 8000);
        // 400 samples = 0.05 s at 8000 Hz -> 800 bytes.
        let cur = ff_pcm_read_seek(&mut io, &st, 0, 0, 400, 0).unwrap();
        assert_eq!(AvioRead::avio_tell(&mut io), 800);
        assert_eq!(cur, 400);

        // Backward rounds down: 399 samples -> 399*2 bytes (exact multiple
        // of block_align anyway); use 401 with DOWN -> floor(401*16000/16000)=401
        // then aligned to 2 bytes -> 802.
        let mut io = MemoryIo::from_slice(&data);
        let cur = ff_pcm_read_seek(&mut io, &st, 0, 0, 401, AVSEEK_FLAG_BACKWARD).unwrap();
        assert_eq!(AvioRead::avio_tell(&mut io), 802);
        assert_eq!(cur, 401);
    }

    #[test]
    fn mux_roundtrip() {
        let mut mux = PcmMuxer::new(find_mux_format("s24be").unwrap());
        let mut ctx = AVFormatContext::new("out.s24be");
        let mut io = MemoryIo::new_writable();
        mux.write_header(&mut ctx, &mut io).unwrap();
        let pkt = AVPacket::new(&[1, 2, 3, 4, 5, 6]);
        mux.write_packet(&mut ctx, &mut io, &pkt).unwrap();
        mux.write_trailer(&mut ctx, &mut io).unwrap();
        assert_eq!(io.into_bytes(), [1, 2, 3, 4, 5, 6]);
    }
}
