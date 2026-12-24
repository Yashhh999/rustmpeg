//! `libavformat/rtp.c` + `libavformat/rtp.h` -- RTP payload-type helpers
//! (FFmpeg release/9.1).
//!
//! Ported literally:
//! - `rtp_payload_types` as [`RTP_PAYLOAD_TYPES`]
//! - [`ff_rtp_get_codec_info`]
//! - [`ff_rtp_get_payload_type`]
//! - [`ff_rtp_enc_name`]
//! - [`ff_rtp_codec_id`]
//! - the `rtp.h` constants [`RTP_PT_PRIVATE`], [`RTP_VERSION`],
//!   [`RTP_MAX_SDES`], [`RTCP_TX_RATIO_NUM`], [`RTCP_TX_RATIO_DEN`],
//!   [`RTP_XIPH_IDENT`], the [`rtcp_type`] enum values and
//!   [`rtp_pt_is_rtcp`] (`RTP_PT_IS_RTCP`).
//!
//! # Rust model
//!
//! * `const AVFormatContext *fmt` is `Option<&RtpMuxerOptions>`: `None`
//!   models `fmt == NULL` or a format context whose `oformat->priv_class` /
//!   `priv_data` is absent. `Some` models the case where both are present, so
//!   the AVOptions read by the C code are the fields of [`RtpMuxerOptions`]:
//!   `payload_type` (`None` = `av_opt_get_int()` fails) and `rtpflags_rfc2190`
//!   (`av_opt_flag_is_set(fmt->priv_data, "rtpflags", "rfc2190")`).
//! * `AVCodecParameters *par` is `&AVCodecParameters` for the read-only
//!   functions and `&mut AVCodecParameters` for [`ff_rtp_get_codec_info`].
//! * `AVCodecParameters.ch_layout` uses the local mask view:
//!   `av_channel_layout_uninit()` + `order = AV_CHANNEL_ORDER_UNSPEC` +
//!   `nb_channels = N` is the local `ChannelLayout { mask: 0, nb_channels: N }`.
//!
//! # Documented skips
//!
//! * `av_log` is not represented in this crate (no log callback is passed).
//! * `av_opt_get_int(fmt->priv_data, "payload_type", 0, &payload_type)` and
//!   `av_opt_flag_is_set(fmt->priv_data, "rtpflags", "rfc2190")` are replaced
//!   by the explicit [`RtpMuxerOptions`] fields described above; the local
//!   `AVFormatContext` has no `oformat`/option table.
//! * Network/protocol servers (the UDP/TCP RTP protocols, `rtpdec`/`rtpenc`
//!   I/O) are out of scope; only the pure-CPU payload-type helpers of
//!   `rtp.c` are ported.
//!
//! # Traps
//!
//! * The payload table contains duplicate payload types. The lookup always
//!   returns the FIRST matching entry: PT 14 maps to `MP2` (not `MP3`) and PT
//!   32 maps to `MPEG1VIDEO` (not `MPEG2VIDEO`). [`ff_rtp_enc_name`] returns
//!   `"MPA"` / `"MPV"` for those.
//! * [`ff_rtp_enc_name`] only compares the payload type, so the entries whose
//!   `codec_id` is `AV_CODEC_ID_NONE` still return a name (e.g. PT 3 ->
//!   `"GSM"`).
//! * A `payload_type` muxer option overrides everything only when it is
//!   `>= 0`; a negative value falls through to the static/dynamic logic.
//! * `AV_CODEC_ID_H263` is skipped unless the `rtpflags` flag `rfc2190` is
//!   set (and with no format context it is always skipped).
//! * `AV_CODEC_ID_ADPCM_G722` at 16000 Hz mono returns PT 9 before the
//!   audio clock-rate/channel mismatch check.
//! * Dynamic payload types: a negative `idx` is replaced by
//!   `par->codec_type == AVMEDIA_TYPE_AUDIO`, so audio gets `97` and every
//!   other type gets `96`.
//! * [`ff_rtp_get_codec_info`] returns `-1` (not an `AVERROR`) when the
//!   payload type is unknown, dynamic, or has `AV_CODEC_ID_NONE`.
//! * [`ff_rtp_get_codec_info`] only copies `codec_type`/`codec_id` when
//!   `codec_id != AV_CODEC_ID_NONE`; an unknown payload type leaves `par`
//!   untouched.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::must_use_candidate
)]

use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_ADPCM_G722, AV_CODEC_ID_G723_1, AV_CODEC_ID_G728,
    AV_CODEC_ID_H261, AV_CODEC_ID_H263, AV_CODEC_ID_MJPEG, AV_CODEC_ID_MP2, AV_CODEC_ID_MP3,
    AV_CODEC_ID_MPEG1VIDEO, AV_CODEC_ID_MPEG2TS, AV_CODEC_ID_MPEG2VIDEO, AV_CODEC_ID_NONE,
    AV_CODEC_ID_PCM_ALAW, AV_CODEC_ID_PCM_MULAW, AV_CODEC_ID_PCM_S16BE, AV_CODEC_ID_QCELP,
    AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_DATA, AVMEDIA_TYPE_UNKNOWN, AVMEDIA_TYPE_VIDEO,
};
use rustmpeg_codec_core::codec_par::{AVCodecParameters, ChannelLayout};
use rustmpeg_util::av_strcasecmp;

/// `RTP_PT_PRIVATE` (`rtp.h`): first dynamic payload type.
pub const RTP_PT_PRIVATE: i32 = 96;
/// `RTP_VERSION` (`rtp.h`).
pub const RTP_VERSION: i32 = 2;
/// `RTP_MAX_SDES` (`rtp.h`): maximum text length for SDES.
pub const RTP_MAX_SDES: i32 = 256;
/// `RTCP_TX_RATIO_NUM` (`rtp.h`): RTCP packets use 0.5% of the bandwidth.
pub const RTCP_TX_RATIO_NUM: i32 = 5;
/// `RTCP_TX_RATIO_DEN` (`rtp.h`).
pub const RTCP_TX_RATIO_DEN: i32 = 1000;
/// `RTP_XIPH_IDENT` (`rtp.h`).
pub const RTP_XIPH_IDENT: i32 = 0x00fe_cdba;

/// `enum RTCPType` (`rtp.h`).
pub mod rtcp_type {
    pub const FIR: i32 = 192;
    pub const NACK: i32 = 193;
    pub const SMPTETC: i32 = 194;
    pub const IJ: i32 = 195;
    pub const SR: i32 = 200;
    pub const RR: i32 = 201;
    pub const SDES: i32 = 202;
    pub const BYE: i32 = 203;
    pub const APP: i32 = 204;
    pub const RTPFB: i32 = 205;
    pub const PSFB: i32 = 206;
    pub const XR: i32 = 207;
    pub const AVB: i32 = 208;
    pub const RSI: i32 = 209;
    pub const TOKEN: i32 = 210;
}

/// `RTP_PT_IS_RTCP(x)` macro (`rtp.h`):
/// `(((x) >= RTCP_FIR && (x) <= RTCP_IJ) || ((x) >= RTCP_SR && (x) <= RTCP_TOKEN))`.
#[must_use]
pub fn rtp_pt_is_rtcp(x: i32) -> bool {
    (rtcp_type::FIR..=rtcp_type::IJ).contains(&x)
        || (rtcp_type::SR..=rtcp_type::TOKEN).contains(&x)
}

/// One row of `rtp_payload_types` (`rtp.c`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RtpPayloadType {
    /// `int pt` (`-1` is the table terminator).
    pub pt: i32,
    /// `const char enc_name[6]`.
    pub enc_name: &'static str,
    /// `enum AVMediaType codec_type`.
    pub codec_type: i32,
    /// `enum AVCodecID codec_id`.
    pub codec_id: i32,
    /// `int clock_rate` (`-1` = unspecified).
    pub clock_rate: i32,
    /// `int audio_channels` (`-1` = unspecified).
    pub audio_channels: i32,
}

/// `rtp_payload_types` (`rtp.c`, static, in source order, including the
/// `{-1, "", AVMEDIA_TYPE_UNKNOWN, AV_CODEC_ID_NONE, -1, -1}` terminator).
pub const RTP_PAYLOAD_TYPES: &[RtpPayloadType] = &[
    RtpPayloadType {
        pt: 0,
        enc_name: "PCMU",
        codec_type: AVMEDIA_TYPE_AUDIO,
        codec_id: AV_CODEC_ID_PCM_MULAW,
        clock_rate: 8000,
        audio_channels: 1,
    },
    RtpPayloadType {
        pt: 3,
        enc_name: "GSM",
        codec_type: AVMEDIA_TYPE_AUDIO,
        codec_id: AV_CODEC_ID_NONE,
        clock_rate: 8000,
        audio_channels: 1,
    },
    RtpPayloadType {
        pt: 4,
        enc_name: "G723",
        codec_type: AVMEDIA_TYPE_AUDIO,
        codec_id: AV_CODEC_ID_G723_1,
        clock_rate: 8000,
        audio_channels: 1,
    },
    RtpPayloadType {
        pt: 5,
        enc_name: "DVI4",
        codec_type: AVMEDIA_TYPE_AUDIO,
        codec_id: AV_CODEC_ID_NONE,
        clock_rate: 8000,
        audio_channels: 1,
    },
    RtpPayloadType {
        pt: 6,
        enc_name: "DVI4",
        codec_type: AVMEDIA_TYPE_AUDIO,
        codec_id: AV_CODEC_ID_NONE,
        clock_rate: 16000,
        audio_channels: 1,
    },
    RtpPayloadType {
        pt: 7,
        enc_name: "LPC",
        codec_type: AVMEDIA_TYPE_AUDIO,
        codec_id: AV_CODEC_ID_NONE,
        clock_rate: 8000,
        audio_channels: 1,
    },
    RtpPayloadType {
        pt: 8,
        enc_name: "PCMA",
        codec_type: AVMEDIA_TYPE_AUDIO,
        codec_id: AV_CODEC_ID_PCM_ALAW,
        clock_rate: 8000,
        audio_channels: 1,
    },
    RtpPayloadType {
        pt: 9,
        enc_name: "G722",
        codec_type: AVMEDIA_TYPE_AUDIO,
        codec_id: AV_CODEC_ID_ADPCM_G722,
        clock_rate: 8000,
        audio_channels: 1,
    },
    RtpPayloadType {
        pt: 10,
        enc_name: "L16",
        codec_type: AVMEDIA_TYPE_AUDIO,
        codec_id: AV_CODEC_ID_PCM_S16BE,
        clock_rate: 44100,
        audio_channels: 2,
    },
    RtpPayloadType {
        pt: 11,
        enc_name: "L16",
        codec_type: AVMEDIA_TYPE_AUDIO,
        codec_id: AV_CODEC_ID_PCM_S16BE,
        clock_rate: 44100,
        audio_channels: 1,
    },
    RtpPayloadType {
        pt: 12,
        enc_name: "QCELP",
        codec_type: AVMEDIA_TYPE_AUDIO,
        codec_id: AV_CODEC_ID_QCELP,
        clock_rate: 8000,
        audio_channels: 1,
    },
    RtpPayloadType {
        pt: 13,
        enc_name: "CN",
        codec_type: AVMEDIA_TYPE_AUDIO,
        codec_id: AV_CODEC_ID_NONE,
        clock_rate: 8000,
        audio_channels: 1,
    },
    RtpPayloadType {
        pt: 14,
        enc_name: "MPA",
        codec_type: AVMEDIA_TYPE_AUDIO,
        codec_id: AV_CODEC_ID_MP2,
        clock_rate: -1,
        audio_channels: -1,
    },
    RtpPayloadType {
        pt: 14,
        enc_name: "MPA",
        codec_type: AVMEDIA_TYPE_AUDIO,
        codec_id: AV_CODEC_ID_MP3,
        clock_rate: -1,
        audio_channels: -1,
    },
    RtpPayloadType {
        pt: 15,
        enc_name: "G728",
        codec_type: AVMEDIA_TYPE_AUDIO,
        codec_id: AV_CODEC_ID_G728,
        clock_rate: 8000,
        audio_channels: 1,
    },
    RtpPayloadType {
        pt: 16,
        enc_name: "DVI4",
        codec_type: AVMEDIA_TYPE_AUDIO,
        codec_id: AV_CODEC_ID_NONE,
        clock_rate: 11025,
        audio_channels: 1,
    },
    RtpPayloadType {
        pt: 17,
        enc_name: "DVI4",
        codec_type: AVMEDIA_TYPE_AUDIO,
        codec_id: AV_CODEC_ID_NONE,
        clock_rate: 22050,
        audio_channels: 1,
    },
    RtpPayloadType {
        pt: 18,
        enc_name: "G729",
        codec_type: AVMEDIA_TYPE_AUDIO,
        codec_id: AV_CODEC_ID_NONE,
        clock_rate: 8000,
        audio_channels: 1,
    },
    RtpPayloadType {
        pt: 25,
        enc_name: "CelB",
        codec_type: AVMEDIA_TYPE_VIDEO,
        codec_id: AV_CODEC_ID_NONE,
        clock_rate: 90000,
        audio_channels: -1,
    },
    RtpPayloadType {
        pt: 26,
        enc_name: "JPEG",
        codec_type: AVMEDIA_TYPE_VIDEO,
        codec_id: AV_CODEC_ID_MJPEG,
        clock_rate: 90000,
        audio_channels: -1,
    },
    RtpPayloadType {
        pt: 28,
        enc_name: "nv",
        codec_type: AVMEDIA_TYPE_VIDEO,
        codec_id: AV_CODEC_ID_NONE,
        clock_rate: 90000,
        audio_channels: -1,
    },
    RtpPayloadType {
        pt: 31,
        enc_name: "H261",
        codec_type: AVMEDIA_TYPE_VIDEO,
        codec_id: AV_CODEC_ID_H261,
        clock_rate: 90000,
        audio_channels: -1,
    },
    RtpPayloadType {
        pt: 32,
        enc_name: "MPV",
        codec_type: AVMEDIA_TYPE_VIDEO,
        codec_id: AV_CODEC_ID_MPEG1VIDEO,
        clock_rate: 90000,
        audio_channels: -1,
    },
    RtpPayloadType {
        pt: 32,
        enc_name: "MPV",
        codec_type: AVMEDIA_TYPE_VIDEO,
        codec_id: AV_CODEC_ID_MPEG2VIDEO,
        clock_rate: 90000,
        audio_channels: -1,
    },
    RtpPayloadType {
        pt: 33,
        enc_name: "MP2T",
        codec_type: AVMEDIA_TYPE_DATA,
        codec_id: AV_CODEC_ID_MPEG2TS,
        clock_rate: 90000,
        audio_channels: -1,
    },
    RtpPayloadType {
        pt: 34,
        enc_name: "H263",
        codec_type: AVMEDIA_TYPE_VIDEO,
        codec_id: AV_CODEC_ID_H263,
        clock_rate: 90000,
        audio_channels: -1,
    },
    RtpPayloadType {
        pt: -1,
        enc_name: "",
        codec_type: AVMEDIA_TYPE_UNKNOWN,
        codec_id: AV_CODEC_ID_NONE,
        clock_rate: -1,
        audio_channels: -1,
    },
];

/// The muxer AVOptions read by `ff_rtp_get_payload_type` (`rtp.c`).
///
/// `None` for the whole struct models a missing `AVFormatContext` (or one
/// without `oformat->priv_class`/`priv_data`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RtpMuxerOptions {
    /// AVOption `payload_type`; `None` models `av_opt_get_int()` failing
    /// (option not present).
    pub payload_type: Option<i64>,
    /// `av_opt_flag_is_set(fmt->priv_data, "rtpflags", "rfc2190")`.
    pub rtpflags_rfc2190: bool,
}

/// `ff_rtp_get_codec_info(AVCodecParameters *par, int payload_type)`
/// (`rtp.c`).
///
/// Fills `codec_type`/`codec_id` (and for audio the channel layout and
/// sample rate) from the static payload table. Returns `0` on success and
/// `-1` when the payload type is unknown, dynamic, or maps to
/// `AV_CODEC_ID_NONE`.
pub fn ff_rtp_get_codec_info(par: &mut AVCodecParameters, payload_type: i32) -> i32 {
    for entry in RTP_PAYLOAD_TYPES {
        if entry.pt < 0 {
            break;
        }
        if entry.pt == payload_type {
            // Note: C only enters the body when codec_id != AV_CODEC_ID_NONE;
            // otherwise it keeps looping (and can find a later duplicate).
            if entry.codec_id != AV_CODEC_ID_NONE {
                par.codec_type = entry.codec_type;
                par.codec_id = entry.codec_id;
                if entry.audio_channels > 0 {
                    // av_channel_layout_uninit(); order = AV_CHANNEL_ORDER_UNSPEC;
                    // nb_channels = audio_channels.
                    par.ch_layout = ChannelLayout {
                        mask: 0,
                        nb_channels: entry.audio_channels,
                    };
                }
                if entry.clock_rate > 0 {
                    par.sample_rate = entry.clock_rate;
                }
                return 0;
            }
        }
    }
    -1
}

/// `ff_rtp_get_payload_type(const AVFormatContext *fmt,
/// const AVCodecParameters *par, int idx)` (`rtp.c`).
///
/// `fmt` is `None` when the C `fmt` is NULL or lacks `oformat->priv_class` /
/// `priv_data`; otherwise the `RtpMuxerOptions` carry the two AVOption reads
/// performed by the C function.
pub fn ff_rtp_get_payload_type(
    fmt: Option<&RtpMuxerOptions>,
    par: &AVCodecParameters,
    mut idx: i32,
) -> i32 {
    // Was the payload type already specified for the RTP muxer?
    if let Some(options) = fmt {
        if let Some(payload_type) = options.payload_type {
            if payload_type >= 0 {
                return payload_type as i32;
            }
        }
    }

    // static payload type
    for entry in RTP_PAYLOAD_TYPES {
        if entry.pt < 0 {
            break;
        }
        if entry.codec_id == par.codec_id {
            if par.codec_id == AV_CODEC_ID_H263
                && !fmt.is_some_and(|options| options.rtpflags_rfc2190)
            {
                continue;
            }
            // G722 has 8000 as nominal rate even if the sample rate is 16000,
            // see section 4.5.2 in RFC 3551.
            if par.codec_id == AV_CODEC_ID_ADPCM_G722
                && par.sample_rate == 16000
                && par.ch_layout.nb_channels == 1
            {
                return entry.pt;
            }
            if par.codec_type == AVMEDIA_TYPE_AUDIO
                && ((entry.clock_rate > 0 && par.sample_rate != entry.clock_rate)
                    || (entry.audio_channels > 0
                        && par.ch_layout.nb_channels != entry.audio_channels))
            {
                continue;
            }
            return entry.pt;
        }
    }

    if idx < 0 {
        idx = i32::from(par.codec_type == AVMEDIA_TYPE_AUDIO);
    }

    // dynamic payload type
    RTP_PT_PRIVATE + idx
}

/// `ff_rtp_enc_name(int payload_type)` (`rtp.c`).
///
/// Returns the encoding name of the first table entry with that payload type,
/// or `""` when there is none.
pub fn ff_rtp_enc_name(payload_type: i32) -> &'static str {
    for entry in RTP_PAYLOAD_TYPES {
        if entry.pt < 0 {
            break;
        }
        if entry.pt == payload_type {
            return entry.enc_name;
        }
    }
    ""
}

/// `ff_rtp_codec_id(const char *buf, enum AVMediaType codec_type)`
/// (`rtp.c`).
///
/// Case-insensitive encoding-name lookup restricted to `codec_type`. Returns
/// the codec id of the first match, or `AV_CODEC_ID_NONE`.
pub fn ff_rtp_codec_id(buf: &str, codec_type: i32) -> i32 {
    for entry in RTP_PAYLOAD_TYPES {
        if entry.pt < 0 {
            break;
        }
        if av_strcasecmp(buf, entry.enc_name) == 0 && codec_type == entry.codec_type {
            return entry.codec_id;
        }
    }
    AV_CODEC_ID_NONE
}
