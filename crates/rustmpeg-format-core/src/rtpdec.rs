//! `libavformat/rtpdec.c` + `libavformat/rtpdec.h` -- the RTP demuxer core:
//! packet parsing, sequence-number validation, the jitter/reordering queue,
//! timestamp finalization, RTCP parsing and the dynamic-payload handler
//! registry (FFmpeg release/9.1).
//!
//! Ported literally:
//! - [`RTPStatistics`], [`RTPPacket`], [`RTPDynamicProtocolHandler`],
//!   [`RTPDemuxContext`], the `RTP_FLAG_*` / `RTP_NOTS_VALUE` /
//!   `RTP_*_PACKET_LENGTH` / `RTP_REORDER_QUEUE_DEFAULT_SIZE` constants
//! - the five static handlers (`L24`, `GSM`, `X-MP3-draft-00`, `speex`,
//!   `t140`) and [`ff_rtp_handler_find_by_name`] / [`ff_rtp_handler_find_by_id`]
//! - [`rtcp_parse_packet`], [`rtp_init_statistics`], [`rtp_init_sequence`],
//!   [`rtp_valid_packet_in_sequence`], [`rtcp_update_jitter`]
//! - [`ff_rtp_parse_open`], [`ff_rtp_parse_set_dynamic_protocol`],
//!   [`ff_rtp_parse_set_crypto`], [`ff_rtp_parse_packet`],
//!   [`ff_rtp_parse_close`], [`ff_rtp_reset_packet_queue`],
//!   [`ff_rtp_queued_packet_time`]
//! - [`finalize_packet`] (`rtp_set_prft` / `rtp_add_sr_sidedata`),
//!   [`ff_rtp_finalize_packet`], [`ff_parse_fmtp`],
//!   [`ff_rtsp_next_attr_and_value`]
//! - the RTCP writer side: [`ff_rtp_check_and_send_back_rr`],
//!   [`ff_rtp_send_punch_packets`], [`ff_rtp_send_rtcp_feedback`]
//!
//! # Rust model
//!
//! * The C `AVFormatContext *ic` is reduced to `ic_nb_streams` (the only
//!   field the pure core reads) plus a cloned [`AVStream`] for `st`; the
//!   local `AVFormatContext` has no `priv_data` RTSPState. The dynamic
//!   payload context is an opaque `Option<Box<dyn Any + Send>>` (the C
//!   `PayloadContext *`); the `rtpdec_*.c` handlers that would populate it
//!   are not ported, so `parse_packet` is only exercised by user-registered
//!   handlers.
//! * `RTPPacket.next` (the C intrusive singly-linked list) is a sorted
//!   `Vec<RTPPacket>`; `enqueue_packet` inserts in sequence order and
//!   `rtp_parse_queued_packet` pops the front. `enqueue_packet` copies the
//!   input buffer (the C transfers ownership of the caller's pointer).
//! * `s->hostname` is a `[u8; 256]`; `gethostname()` is modelled by
//!   [`hostname_get`] (COMPUTERNAME/HOSTNAME env var, NUL-terminated).
//! * `AVRTCPSenderReport` / `AVProducerReferenceTime` / `NTP_OFFSET_US` /
//!   [`ff_parse_ntp_time`] are local definitions (the upstream headers are
//!   not vendored); layouts match the x86-64 oracle.
//! * `av_clip_intp2` / `av_zero_extend` are local definitions
//!   (libavutil/common.h).
//!
//! # Documented skips
//!
//! * The dynamic handlers from `rtpdec_*.c` (ac3, amr, av1, dv, g726, h261,
//!   h263, h264, hevc, ilbc, jpeg, latm, mpeg12, mpeg4, mpegts, asf, qcelp,
//!   qdm2, qt, rfc4175, svq3, theora, vc2hq, vorbis, vp8, vp9, opus, rdt,
//!   â€¦) are not registered: only the five static handlers of `rtpdec.c`
//!   itself are in the list.
//! * `av_log` calls are dropped.
//!
//! # Traps
//!
//! * [`rtp_valid_packet_in_sequence`] uses the RFC 3550 probation /
//!   MAX_DROPOUT=3000 / MAX_MISORDER=100 / MIN_SEQUENTIAL=2 state machine
//!   with 16-bit wrapping deltas.
//! * [`finalize_packet`] has three timestamp paths: RTCP-SR-based (when
//!   `last_sr.ntp_timestamp != AV_NOPTS_VALUE`), multi-stream RTCP-SR
//!   (`ic->nb_streams > 1`), and the plain unwrap path. The
//!   `unwrapped_timestamp += (int32_t)(timestamp - timestamp_prev)` cast is
//!   a *signed* 32-bit wrap.
//! * [`ff_rtp_parse_packet`] returns `rv ? rv : has_next_packet(s)` â€” a
//!   successful parse of a packet that has a queued successor returns 1.
//! * [`rtcp_parse_packet`] returns `-RTCP_BYE` (i.e. -203) for a BYE and
//!   -1 for "not RTCP / nothing parsed".
//! * [`ff_rtp_check_and_send_back_rr`] uses `av_zero_extend(av_clip_intp2(expected - received, 23), 24)`
//!   and the `fraction = (fraction << 24) | lost` packing.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::missing_errors_doc,
    clippy::must_use_candidate,
    clippy::similar_names,
    clippy::too_many_lines
)]

use std::any::Any;

use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_SUBTITLE, AVMEDIA_TYPE_VIDEO};
use rustmpeg_codec_core::packet::{
    av_new_packet, av_packet_from_data, av_packet_new_side_data, av_packet_unref,
};
use rustmpeg_util::intreadwrite::{av_rb16, av_rb32, av_rb64};
use rustmpeg_util::mathematics::{av_compare_ts, av_rescale, av_rescale_q};
use rustmpeg_util::time::av_gettime_relative;
use rustmpeg_util::{AV_NOPTS_VALUE, AVRational};

use crate::aviobuf::{AVIOContext, avio_close_dyn_buf, avio_open_dyn_buf};
use crate::context::{AV_TIME_BASE_Q, AVFormatContext, AVStream};
use crate::errno::{EAGAIN, EINVAL, ENOMEM};
use crate::rtp::{
    rtp_pt_is_rtcp, rtcp_type, RTP_VERSION, RTCP_TX_RATIO_DEN, RTCP_TX_RATIO_NUM,
};
use crate::srtp::{ff_srtp_decrypt, ff_srtp_free, ff_srtp_set_crypto, SRTPContext};
use crate::url::{ffurl_write2, URLContext};

/// `RTP_MIN_PACKET_LENGTH` (rtpdec.h).
pub const RTP_MIN_PACKET_LENGTH: i32 = 12;
/// `RTP_MAX_PACKET_LENGTH` (rtpdec.h).
pub const RTP_MAX_PACKET_LENGTH: i32 = 8192;
/// `RTP_REORDER_QUEUE_DEFAULT_SIZE` (rtpdec.h).
pub const RTP_REORDER_QUEUE_DEFAULT_SIZE: i32 = 500;
/// `RTP_NOTS_VALUE` (rtpdec.h): `((uint32_t)-1)`.
pub const RTP_NOTS_VALUE: u32 = u32::MAX;

/// `RTP_FLAG_KEY` (rtpdec.h).
pub const RTP_FLAG_KEY: i32 = 0x1;
/// `RTP_FLAG_MARKER` (rtpdec.h).
pub const RTP_FLAG_MARKER: i32 = 0x2;

/// `RTP_SEQ_MOD` (rtpdec.c).
pub const RTP_SEQ_MOD: i32 = 1 << 16;
/// `MIN_FEEDBACK_INTERVAL` (rtpdec.c): 200 ms in us.
pub const MIN_FEEDBACK_INTERVAL: i64 = 200_000;

/// `NTP_OFFSET` (libavformat/internal.h).
pub const NTP_OFFSET: u64 = 2_208_988_800;
/// `NTP_OFFSET_US` (libavformat/internal.h).
pub const NTP_OFFSET_US: u64 = NTP_OFFSET * 1_000_000;

/// `AVRTCPSenderReport` (libavutil/rtcp.h): last RTCP SR data.
#[derive(Debug, Clone, Copy, Default)]
pub struct AVRTCPSenderReport {
    pub ssrc: u32,
    pub ntp_timestamp: u64,
    pub rtp_timestamp: u32,
    pub sender_nb_packets: u32,
    pub sender_nb_bytes: u32,
}

/// `AVProducerReferenceTime` (libavcodec/packet.h): 16 bytes on x86-64.
#[derive(Debug, Clone, Copy, Default)]
pub struct AVProducerReferenceTime {
    pub wallclock: i64,
    pub flags: u32,
}

/// `ff_parse_ntp_time()` (libavformat/utils.c): NTP timestamp -> us.
#[must_use]
pub fn ff_parse_ntp_time(ntp_ts: u64) -> u64 {
    let sec = ntp_ts >> 32;
    let frac_part = ntp_ts & 0xFFFF_FFFF;
    let usec = (frac_part * 1_000_000) / 0xFFFF_FFFF;
    sec * 1_000_000 + usec
}

/// `av_clip_intp2_c()` (libavutil/common.h).
#[must_use]
pub fn av_clip_intp2(a: i32, p: u32) -> i32 {
    if ((a as u32).wrapping_add(1u32 << p)) & !((2u32 << p) - 1) != 0 {
        (a >> 31) ^ ((1i32 << p) - 1)
    } else {
        a
    }
}

/// `av_zero_extend_c()` (libavutil/common.h).
#[must_use]
pub fn av_zero_extend(a: u32, p: u32) -> u32 {
    a & ((1u32 << p) - 1)
}

/// `gethostname()` model: COMPUTERNAME (Windows) / HOSTNAME (Unix),
/// NUL-terminated into a 256-byte buffer.
pub fn hostname_get(buf: &mut [u8; 256]) {
    let name = if cfg!(windows) {
        std::env::var("COMPUTERNAME").unwrap_or_default()
    } else {
        std::env::var("HOSTNAME").unwrap_or_default()
    };
    let b = name.as_bytes();
    let n = b.len().min(255);
    buf[..n].copy_from_slice(&b[..n]);
    buf[n] = 0;
}

/// `RTPStatistics` (rtpdec.h).
#[derive(Debug, Clone, Copy, Default)]
pub struct RTPStatistics {
    pub max_seq: u16,
    pub cycles: u32,
    pub base_seq: u32,
    pub bad_seq: u32,
    pub probation: i32,
    pub received: u32,
    pub expected_prior: u32,
    pub received_prior: u32,
    pub transit: u32,
    pub jitter: u32,
}

/// `RTPPacket` (rtpdec.h): one queued (reordered) packet.
#[derive(Debug, Clone)]
pub struct RTPPacket {
    pub seq: u16,
    pub buf: Vec<u8>,
    pub len: i32,
    pub recvtime: i64,
}

/// `DynamicPayloadPacketHandlerProc` (rtpdec.h).
///
/// The C passes `AVFormatContext *ctx`; the local model passes
/// `ic_nb_streams` (the only field the pure core reads) and a cloned
/// `AVStream`. `buf` is `None` for the "drain" call (`buf == NULL`).
pub type DynamicPayloadPacketHandlerProc = fn(
    ic_nb_streams: i32,
    ctx: Option<&mut dyn Any>,
    st: Option<&AVStream>,
    pkt: &mut rustmpeg_util::frame::AVPacket,
    timestamp: &mut u32,
    buf: Option<&[u8]>,
    len: i32,
    seq: u16,
    flags: i32,
) -> i32;

/// `RTPDynamicProtocolHandler` (rtpdec.h).
#[derive(Debug, Clone, Copy)]
pub struct RTPDynamicProtocolHandler {
    pub enc_name: &'static str,
    pub codec_type: i32,
    pub codec_id: i32,
    pub need_parsing: i32,
    pub static_payload_id: i32,
    pub priv_data_size: i32,
    pub init: Option<fn(ic_nb_streams: i32, st_index: i32, ctx: &mut dyn Any) -> i32>,
    pub parse_sdp_a_line: Option<fn(ic_nb_streams: i32, st_index: i32, ctx: &mut dyn Any, line: &str) -> i32>,
    pub close: Option<fn(ctx: &mut dyn Any)>,
    pub parse_packet: Option<DynamicPayloadPacketHandlerProc>,
    pub need_keyframe: Option<fn(ctx: &mut dyn Any) -> i32>,
}

/// The five static handlers of `rtpdec.c` (`l24_dynamic_handler`,
/// `gsm_dynamic_handler`, `realmedia_mp3_dynamic_handler`,
/// `speex_dynamic_handler`, `t140_dynamic_handler`).
pub static L24_DYNAMIC_HANDLER: RTPDynamicProtocolHandler = RTPDynamicProtocolHandler {
    enc_name: "L24",
    codec_type: AVMEDIA_TYPE_AUDIO,
    codec_id: rustmpeg_codec_core::codec_id::AV_CODEC_ID_PCM_S24BE,
    need_parsing: 0,
    static_payload_id: 0,
    priv_data_size: 0,
    init: None,
    parse_sdp_a_line: None,
    close: None,
    parse_packet: None,
    need_keyframe: None,
};

/// `gsm_dynamic_handler`.
pub static GSM_DYNAMIC_HANDLER: RTPDynamicProtocolHandler = RTPDynamicProtocolHandler {
    enc_name: "GSM",
    codec_type: AVMEDIA_TYPE_AUDIO,
    codec_id: rustmpeg_codec_core::codec_id::AV_CODEC_ID_GSM,
    need_parsing: 0,
    static_payload_id: 0,
    priv_data_size: 0,
    init: None,
    parse_sdp_a_line: None,
    close: None,
    parse_packet: None,
    need_keyframe: None,
};

/// `realmedia_mp3_dynamic_handler`.
pub static REALMEDIA_MP3_DYNAMIC_HANDLER: RTPDynamicProtocolHandler = RTPDynamicProtocolHandler {
    enc_name: "X-MP3-draft-00",
    codec_type: AVMEDIA_TYPE_AUDIO,
    codec_id: rustmpeg_codec_core::codec_id::AV_CODEC_ID_MP3ADU,
    need_parsing: 0,
    static_payload_id: 0,
    priv_data_size: 0,
    init: None,
    parse_sdp_a_line: None,
    close: None,
    parse_packet: None,
    need_keyframe: None,
};

/// `speex_dynamic_handler`.
pub static SPEEX_DYNAMIC_HANDLER: RTPDynamicProtocolHandler = RTPDynamicProtocolHandler {
    enc_name: "speex",
    codec_type: AVMEDIA_TYPE_AUDIO,
    codec_id: rustmpeg_codec_core::codec_id::AV_CODEC_ID_SPEEX,
    need_parsing: 0,
    static_payload_id: 0,
    priv_data_size: 0,
    init: None,
    parse_sdp_a_line: None,
    close: None,
    parse_packet: None,
    need_keyframe: None,
};

/// `t140_dynamic_handler` (RFC 4103).
pub static T140_DYNAMIC_HANDLER: RTPDynamicProtocolHandler = RTPDynamicProtocolHandler {
    enc_name: "t140",
    codec_type: AVMEDIA_TYPE_SUBTITLE,
    codec_id: rustmpeg_codec_core::codec_id::AV_CODEC_ID_TEXT,
    need_parsing: 0,
    static_payload_id: 0,
    priv_data_size: 0,
    init: None,
    parse_sdp_a_line: None,
    close: None,
    parse_packet: None,
    need_keyframe: None,
};

/// `rtp_dynamic_protocol_handler_list[]` (rtpdec.c) â€” only the five static
/// handlers of `rtpdec.c` itself (the `rtpdec_*.c` handlers are not ported).
pub static RTP_DYNAMIC_PROTOCOL_HANDLER_LIST: &[&RTPDynamicProtocolHandler] = &[
    &L24_DYNAMIC_HANDLER,
    &GSM_DYNAMIC_HANDLER,
    &REALMEDIA_MP3_DYNAMIC_HANDLER,
    &SPEEX_DYNAMIC_HANDLER,
    &T140_DYNAMIC_HANDLER,
];

/// `ff_rtp_handler_find_by_name()`.
pub fn ff_rtp_handler_find_by_name(name: &str, codec_type: i32) -> Option<&'static RTPDynamicProtocolHandler> {
    for &handler in RTP_DYNAMIC_PROTOCOL_HANDLER_LIST {
        if handler.enc_name.eq_ignore_ascii_case(name) && codec_type == handler.codec_type {
            return Some(handler);
        }
    }
    None
}

/// `ff_rtp_handler_find_by_id()`.
pub fn ff_rtp_handler_find_by_id(id: i32, codec_type: i32) -> Option<&'static RTPDynamicProtocolHandler> {
    for &handler in RTP_DYNAMIC_PROTOCOL_HANDLER_LIST {
        if handler.static_payload_id != 0 && handler.static_payload_id == id && codec_type == handler.codec_type {
            return Some(handler);
        }
    }
    None
}

/// `RTPDemuxContext` (rtpdec.h).
///
/// Not `Clone`/`Debug`: the opaque `dynamic_protocol_context`
/// (`Box<dyn Any + Send>`) is neither.
pub struct RTPDemuxContext {
    /// Local: `ic->nb_streams` (see struct docs).
    pub ic_nb_streams: i32,
    /// Local: owned copy of `s->st` (see struct docs).
    pub st: Option<AVStream>,
    pub payload_type: i32,
    pub ssrc: u32,
    pub seq: u16,
    pub timestamp: u32,
    pub base_timestamp: u32,
    pub unwrapped_timestamp: i64,
    pub range_start_offset: i64,
    pub max_payload_size: i32,
    pub hostname: [u8; 256],
    pub srtp_enabled: i32,
    pub srtp: SRTPContext,
    pub statistics: RTPStatistics,
    pub prev_ret: i32,
    pub queue: Vec<RTPPacket>,
    pub queue_len: i32,
    pub queue_size: i32,
    pub last_rtcp_reception_time: i64,
    pub first_rtcp_ntp_time: u64,
    pub rtcp_ts_offset: i64,
    pub last_sr: AVRTCPSenderReport,
    pub pending_sr: i32,
    pub packet_count: u32,
    pub octet_count: u32,
    pub last_octet_count: u32,
    pub last_feedback_time: i64,
    pub handler: Option<&'static RTPDynamicProtocolHandler>,
    pub dynamic_protocol_context: Option<Box<dyn Any + Send>>,
}

impl Default for RTPDemuxContext {
    fn default() -> Self {
        Self {
            ic_nb_streams: 0,
            st: None,
            payload_type: 0,
            ssrc: 0,
            seq: 0,
            timestamp: 0,
            base_timestamp: 0,
            unwrapped_timestamp: 0,
            range_start_offset: 0,
            max_payload_size: 0,
            hostname: [0; 256],
            srtp_enabled: 0,
            srtp: SRTPContext::default(),
            statistics: RTPStatistics::default(),
            prev_ret: 0,
            queue: Vec::new(),
            queue_len: 0,
            queue_size: 0,
            last_rtcp_reception_time: 0,
            first_rtcp_ntp_time: AV_NOPTS_VALUE as u64,
            rtcp_ts_offset: 0,
            last_sr: AVRTCPSenderReport {
                ntp_timestamp: AV_NOPTS_VALUE as u64,
                ..Default::default()
            },
            pending_sr: 0,
            packet_count: 0,
            octet_count: 0,
            last_octet_count: 0,
            last_feedback_time: 0,
            handler: None,
            dynamic_protocol_context: None,
        }
    }
}

/// `rtcp_parse_packet()` (rtpdec.c).
pub fn rtcp_parse_packet(s: &mut RTPDemuxContext, buf: &[u8], len: i32) -> i32 {
    let mut len = len;
    let mut off = 0usize;
    while len >= 4 {
        let payload_len = len.min((av_rb16(&buf[off + 2..]) as i32 + 1) * 4);

        match buf[off + 1] {
            x if x == rtcp_type::SR as u8 => {
                if payload_len < 28 {
                    return rustmpeg_util::error::AVERROR_INVALIDDATA;
                }

                s.last_sr.ssrc = av_rb32(&buf[off + 4..]);
                s.last_sr.ntp_timestamp = av_rb64(&buf[off + 8..]);
                s.last_sr.rtp_timestamp = av_rb32(&buf[off + 16..]);
                s.last_sr.sender_nb_packets = av_rb32(&buf[off + 20..]);
                s.last_sr.sender_nb_bytes = av_rb32(&buf[off + 24..]);

                s.pending_sr = 1;
                s.last_rtcp_reception_time = av_gettime_relative();

                if s.first_rtcp_ntp_time == AV_NOPTS_VALUE as u64 {
                    s.first_rtcp_ntp_time = s.last_sr.ntp_timestamp;
                    if s.base_timestamp == 0 {
                        s.base_timestamp = s.last_sr.rtp_timestamp;
                    }
                    s.rtcp_ts_offset =
                        (s.last_sr.rtp_timestamp.wrapping_sub(s.base_timestamp)) as i32 as i64;
                }
            }
            x if x == rtcp_type::BYE as u8 => {
                return -rtcp_type::BYE;
            }
            _ => {}
        }

        off += payload_len as usize;
        len -= payload_len;
    }
    -1
}

/// `rtp_init_statistics()` (rtpdec.c).
pub fn rtp_init_statistics(s: &mut RTPStatistics, base_sequence: u16) {
    *s = RTPStatistics::default();
    s.max_seq = base_sequence;
    s.probation = 1;
}

/// `rtp_init_sequence()` (rtpdec.c).
pub fn rtp_init_sequence(s: &mut RTPStatistics, seq: u16) {
    s.max_seq = seq;
    s.cycles = 0;
    s.base_seq = u32::from(seq) - 1;
    s.bad_seq = RTP_SEQ_MOD as u32 + 1;
    s.received = 0;
    s.expected_prior = 0;
    s.received_prior = 0;
    s.jitter = 0;
    s.transit = 0;
}

/// `rtp_valid_packet_in_sequence()` (rtpdec.c): returns 1 if the packet
/// should be handled.
pub fn rtp_valid_packet_in_sequence(s: &mut RTPStatistics, seq: u16) -> i32 {
    let udelta = seq.wrapping_sub(s.max_seq);
    const MAX_DROPOUT: i32 = 3000;
    const MAX_MISORDER: i32 = 100;
    const MIN_SEQUENTIAL: i32 = 2;

    // source not valid until MIN_SEQUENTIAL packets with sequence
    // seq. numbers have been received
    if s.probation != 0 {
        if seq == s.max_seq.wrapping_add(1) {
            s.probation -= 1;
            s.max_seq = seq;
            if s.probation == 0 {
                rtp_init_sequence(s, seq);
                s.received += 1;
                return 1;
            }
        } else {
            s.probation = MIN_SEQUENTIAL - 1;
            s.max_seq = seq;
        }
    } else if i32::from(udelta) < MAX_DROPOUT {
        // in order, with permissible gap
        if seq < s.max_seq {
            // sequence number wrapped; count another 64k cycles
            s.cycles += RTP_SEQ_MOD as u32;
        }
        s.max_seq = seq;
    } else if i32::from(udelta) <= RTP_SEQ_MOD - MAX_MISORDER {
        // sequence made a large jump...
        if seq == s.bad_seq as u16 {
            // two sequential packets -- assume that the other side
            // restarted without telling us; just resync.
            rtp_init_sequence(s, seq);
        } else {
            s.bad_seq = u32::from(seq.wrapping_add(1)) & (RTP_SEQ_MOD as u32 - 1);
            return 0;
        }
    } else {
        // duplicate or reordered packet...
    }
    s.received += 1;
    1
}

/// `rtcp_update_jitter()` (rtpdec.c).
pub fn rtcp_update_jitter(s: &mut RTPStatistics, sent_timestamp: u32, arrival_timestamp: u32) {
    // Most of this is pretty straight from RFC 3550 appendix A.8
    let transit = arrival_timestamp.wrapping_sub(sent_timestamp);
    let prev_transit = s.transit;
    let mut d = transit.wrapping_sub(prev_transit) as i32;
    // Doing the FFABS() call directly on the "transit - prev_transit"
    // expression doesn't work, since it's an unsigned expression. Doing the
    // transit calculation in unsigned is desired though, since it most
    // probably will need to wrap around.
    d = d.abs();
    s.transit = transit;
    if prev_transit == 0 {
        return;
    }
    s.jitter = s
        .jitter
        .wrapping_add((d as u32).wrapping_sub((s.jitter.wrapping_add(8)) >> 4));
}

/// `find_missing_packets()` (rtpdec.c).
pub fn find_missing_packets(s: &RTPDemuxContext, first_missing: &mut u16, missing_mask: &mut u16) -> i32 {
    let next_seq = s.seq.wrapping_add(1);
    let mut pkt_idx = 0usize;

    if s.queue.is_empty() || s.queue[0].seq == next_seq {
        return 0;
    }

    *missing_mask = 0;
    for i in 1..=16 {
        let missing_seq = next_seq.wrapping_add(i as u16);
        while pkt_idx < s.queue.len() {
            let diff = s.queue[pkt_idx].seq.wrapping_sub(missing_seq) as i16;
            if diff >= 0 {
                break;
            }
            pkt_idx += 1;
        }
        if pkt_idx >= s.queue.len() {
            break;
        }
        if s.queue[pkt_idx].seq == missing_seq {
            continue;
        }
        *missing_mask |= 1 << (i - 1);
    }

    *first_missing = next_seq;
    1
}

/// `ff_rtp_parse_open()` (rtpdec.c).
pub fn ff_rtp_parse_open(
    s1: &AVFormatContext,
    st: Option<&AVStream>,
    payload_type: i32,
    queue_size: i32,
) -> RTPDemuxContext {
    let mut s = RTPDemuxContext::default();
    s.payload_type = payload_type;
    s.last_sr.ntp_timestamp = AV_NOPTS_VALUE as u64;
    s.first_rtcp_ntp_time = AV_NOPTS_VALUE as u64;
    s.ic_nb_streams = s1.streams.len() as i32;
    s.st = st.cloned();
    s.queue_size = queue_size;

    rtp_init_statistics(&mut s.statistics, 0);
    if let Some(codec_id) = s.st.as_ref().map(|st| st.codecpar.codec_id) {
        match codec_id {
            rustmpeg_codec_core::codec_id::AV_CODEC_ID_ADPCM_G722 => {
                // According to RFC 3551, the stream clock rate is 8000
                // even if the sample rate is 16000.
                let par = &mut s.st.as_mut().unwrap().codecpar;
                if par.sample_rate == 8000 {
                    par.sample_rate = 16000;
                }
            }
            rustmpeg_codec_core::codec_id::AV_CODEC_ID_PCM_MULAW => {
                let par = &mut s.st.as_mut().unwrap().codecpar;
                par.bits_per_coded_sample =
                    rustmpeg_codec_core::avcodec::av_get_bits_per_sample(par.codec_id);
                par.block_align = par.ch_layout.nb_channels * par.bits_per_coded_sample / 8;
                par.bit_rate = i64::from(par.block_align) * 8 * i64::from(par.sample_rate);
            }
            _ => {}
        }
    }
    // needed to send back RTCP RR in RTSP sessions
    hostname_get(&mut s.hostname);
    s
}

/// `ff_rtp_parse_set_dynamic_protocol()` (rtpdec.c).
pub fn ff_rtp_parse_set_dynamic_protocol(
    s: &mut RTPDemuxContext,
    ctx: Option<Box<dyn Any + Send>>,
    handler: Option<&'static RTPDynamicProtocolHandler>,
) {
    s.dynamic_protocol_context = ctx;
    s.handler = handler;
}

/// `ff_rtp_parse_set_crypto()` (rtpdec.c).
pub fn ff_rtp_parse_set_crypto(s: &mut RTPDemuxContext, suite: &str, params: &str) -> i32 {
    let ret = ff_srtp_set_crypto(&mut s.srtp, suite, params);
    if ret < 0 {
        return ret;
    }
    s.srtp_enabled = 1;
    0
}

/// `rtp_set_prft()` (rtpdec.c).
fn rtp_set_prft(s: &RTPDemuxContext, pkt: &mut rustmpeg_util::frame::AVPacket, timestamp: u32) -> i32 {
    let prft = av_packet_new_side_data(
        pkt,
        rustmpeg_util::codec_par::AV_PKT_DATA_PRFT,
        std::mem::size_of::<AVProducerReferenceTime>(),
    );
    let Some(prft) = prft else {
        return -ENOMEM;
    };

    let rtcp_time = ff_parse_ntp_time(s.last_sr.ntp_timestamp) as i64 - NTP_OFFSET_US as i64;
    // Cast to int32_t to handle timestamp wraparound correctly
    let delta_timestamp = timestamp.wrapping_sub(s.last_sr.rtp_timestamp) as i32;
    let delta_time = av_rescale_q(
        i64::from(delta_timestamp),
        s.st.as_ref().unwrap().time_base,
        AV_TIME_BASE_Q,
    );

    let wallclock = rtcp_time + delta_time;
    prft[..8].copy_from_slice(&wallclock.to_le_bytes());
    prft[8..12].copy_from_slice(&24u32.to_le_bytes());
    0
}

/// `rtp_add_sr_sidedata()` (rtpdec.c).
fn rtp_add_sr_sidedata(s: &mut RTPDemuxContext, pkt: &mut rustmpeg_util::frame::AVPacket) -> i32 {
    let sr = av_packet_new_side_data(
        pkt,
        rustmpeg_util::codec_par::AV_PKT_DATA_RTCP_SR,
        std::mem::size_of::<AVRTCPSenderReport>(),
    );
    let Some(sr) = sr else {
        return -ENOMEM;
    };

    sr[..4].copy_from_slice(&s.last_sr.ssrc.to_le_bytes());
    sr[4..12].copy_from_slice(&s.last_sr.ntp_timestamp.to_le_bytes());
    sr[12..16].copy_from_slice(&s.last_sr.rtp_timestamp.to_le_bytes());
    sr[16..20].copy_from_slice(&s.last_sr.sender_nb_packets.to_le_bytes());
    sr[20..24].copy_from_slice(&s.last_sr.sender_nb_bytes.to_le_bytes());
    s.pending_sr = 0;
    0
}

/// `finalize_packet()` (rtpdec.c).
fn finalize_packet(s: &mut RTPDemuxContext, pkt: &mut rustmpeg_util::frame::AVPacket, timestamp: u32) {
    if s.pending_sr != 0 && pkt.size() != 0 {
        let ret = rtp_add_sr_sidedata(s, pkt);
        if ret < 0 {
            // av_log(... "rtpdec: failed to add SR sidedata")
        }
    }

    if pkt.pts != AV_NOPTS_VALUE || pkt.dts != AV_NOPTS_VALUE {
        return; // Timestamp already set by depacketizer
    }
    if timestamp == RTP_NOTS_VALUE {
        return;
    }

    if s.last_sr.ntp_timestamp != AV_NOPTS_VALUE as u64 {
        if rtp_set_prft(s, pkt, timestamp) < 0 {
            // av_log(... "rtpdec: failed to set prft")
        }
    }

    if s.last_sr.ntp_timestamp != AV_NOPTS_VALUE as u64 && s.ic_nb_streams > 1 {
        let addend;
        // compute pts from timestamp with received ntp_time
        // Cast to int32_t to handle timestamp wraparound correctly
        let delta_timestamp = timestamp.wrapping_sub(s.last_sr.rtp_timestamp) as i32;
        // convert to the PTS timebase
        let st = s.st.as_ref().unwrap();
        addend = av_rescale(
            (s.last_sr.ntp_timestamp.wrapping_sub(s.first_rtcp_ntp_time)) as i64,
            i64::from(st.time_base.den),
            (u64::from(st.time_base.num as u32) << 32) as i64,
        );
        pkt.pts = s.range_start_offset + s.rtcp_ts_offset + addend + i64::from(delta_timestamp);
        return;
    }

    if s.base_timestamp == 0 {
        s.base_timestamp = timestamp;
    }
    // assume that the difference is INT32_MIN < x < INT32_MAX,
    // but allow the first timestamp to exceed INT32_MAX
    if s.timestamp == 0 {
        s.unwrapped_timestamp += i64::from(timestamp);
    } else {
        s.unwrapped_timestamp += i64::from(timestamp.wrapping_sub(s.timestamp) as i32);
    }
    s.timestamp = timestamp;
    pkt.pts = s.unwrapped_timestamp + s.range_start_offset - i64::from(s.base_timestamp);
}

/// `rtp_parse_packet_internal()` (rtpdec.c).
fn rtp_parse_packet_internal(
    s: &mut RTPDemuxContext,
    pkt: &mut rustmpeg_util::frame::AVPacket,
    buf: &[u8],
    len: i32,
) -> i32 {
    let mut len = len;
    let mut off = 0usize;
    let csrc = buf[0] & 0x0f;
    let ext = buf[0] & 0x10;
    let payload_type = buf[1] & 0x7f;
    let mut flags = 0;
    if buf[1] & 0x80 != 0 {
        flags |= RTP_FLAG_MARKER;
    }
    let seq = av_rb16(&buf[2..]);
    let mut timestamp = av_rb32(&buf[4..]);
    let ssrc = av_rb32(&buf[8..]);
    // store the ssrc in the RTPDemuxContext
    s.ssrc = ssrc;

    // NOTE: we can handle only one payload type
    if s.payload_type != payload_type as i32 {
        return -1;
    }

    // only do something with this if all the rtp checks pass...
    if rtp_valid_packet_in_sequence(&mut s.statistics, seq as u16) == 0 {
        // av_log(... "RTP: PT=%02x: bad cseq %04x expected=%04x")
        return -1;
    }

    if buf[0] & 0x20 != 0 {
        let padding = buf[len as usize - 1];
        if len >= 12 + padding as i32 {
            len -= padding as i32;
        }
    }

    s.seq = seq as u16;
    len -= 12;
    off += 12;

    len -= 4 * csrc as i32;
    off += 4 * csrc as usize;
    if len < 0 {
        return rustmpeg_util::error::AVERROR_INVALIDDATA;
    }

    // RFC 3550 Section 5.3.1 RTP Header Extension handling
    if ext != 0 {
        if len < 4 {
            return -1;
        }
        // calculate the header extension length (stored as number
        // of 32-bit words)
        let ext_len = (av_rb16(&buf[off + 2..]) as i32 + 1) << 2;

        if len < ext_len {
            return -1;
        }
        // skip past RTP header extension
        len -= ext_len;
        off += ext_len as usize;
    }

    let rv;
    if let Some(handler) = s.handler {
        if let Some(parse_packet) = handler.parse_packet {
            let st = s.st.clone();
            let ctx = s.dynamic_protocol_context.as_mut().map(|b| b.as_mut() as &mut dyn Any);
            rv = parse_packet(
                s.ic_nb_streams,
                ctx,
                st.as_ref(),
                pkt,
                &mut timestamp,
                Some(&buf[off..off + len as usize]),
                len,
                seq as u16,
                flags,
            );
        } else {
            rv = -1;
        }
    } else if let Some(st) = &s.st {
        let ret = av_new_packet(pkt, len);
        if ret < 0 {
            return ret;
        }
        pkt.make_writable()[..len as usize].copy_from_slice(&buf[off..off + len as usize]);
        pkt.stream_index = st.index;
        rv = 0;
    } else {
        return EINVAL;
    }

    // now perform timestamp things....
    finalize_packet(s, pkt, timestamp);

    rv
}

/// `ff_rtp_reset_packet_queue()` (rtpdec.c).
pub fn ff_rtp_reset_packet_queue(s: &mut RTPDemuxContext) {
    s.queue.clear();
    s.seq = 0;
    s.queue_len = 0;
    s.prev_ret = 0;
}

/// `enqueue_packet()` (rtpdec.c).
fn enqueue_packet(s: &mut RTPDemuxContext, buf: &[u8], len: i32) -> i32 {
    let seq = av_rb16(&buf[2..]) as u16;

    // Find the correct place in the queue to insert the packet
    let mut pos = 0usize;
    while pos < s.queue.len() {
        let diff = seq.wrapping_sub(s.queue[pos].seq) as i16;
        if diff < 0 {
            break;
        }
        pos += 1;
    }

    s.queue.insert(
        pos,
        RTPPacket {
            recvtime: av_gettime_relative(),
            seq,
            len,
            buf: buf.to_vec(),
        },
    );
    s.queue_len += 1;

    0
}

/// `has_next_packet()` (rtpdec.c).
fn has_next_packet(s: &RTPDemuxContext) -> bool {
    !s.queue.is_empty() && s.queue[0].seq == s.seq.wrapping_add(1)
}

/// `ff_rtp_queued_packet_time()` (rtpdec.c).
pub fn ff_rtp_queued_packet_time(s: &RTPDemuxContext) -> i64 {
    if s.queue.is_empty() { 0 } else { s.queue[0].recvtime }
}

/// `rtp_parse_queued_packet()` (rtpdec.c).
fn rtp_parse_queued_packet(
    s: &mut RTPDemuxContext,
    pkt: &mut rustmpeg_util::frame::AVPacket,
) -> i32 {
    if s.queue_len <= 0 {
        return -1;
    }

    if !has_next_packet(s) {
        let mut pkt_missed = i32::from(s.queue[0].seq) - i32::from(s.seq) - 1;

        if pkt_missed < 0 {
            pkt_missed += u16::MAX as i32;
        }
        // av_log(... "RTP: missed %d packets")
        let _ = pkt_missed;
    }

    // Parse the first packet in the queue, and dequeue it
    let (qbuf, qlen) = {
        let q = &s.queue[0];
        (q.buf.clone(), q.len)
    };
    let rv = rtp_parse_packet_internal(s, pkt, &qbuf, qlen);
    s.queue.remove(0);
    s.queue_len -= 1;
    rv
}

/// `rtp_parse_one_packet()` (rtpdec.c).
fn rtp_parse_one_packet(
    s: &mut RTPDemuxContext,
    pkt: &mut rustmpeg_util::frame::AVPacket,
    bufptr: Option<&mut Option<Vec<u8>>>,
    len: i32,
) -> i32 {
    let buf = bufptr.as_ref().and_then(|b| b.as_ref()).cloned();
    let flags = 0;
    let rv;

    if buf.is_none() {
        // If parsing of the previous packet actually returned 0 or an error,
        // there's nothing more to be parsed from that packet, but we may have
        // indicated that we can return the next enqueued packet.
        if s.prev_ret <= 0 {
            return rtp_parse_queued_packet(s, pkt);
        }
        // return the next packets, if any
        if let Some(handler) = s.handler {
            if let Some(parse_packet) = handler.parse_packet {
                // timestamp should be overwritten by parse_packet, if not,
                // the packet is left with pts == AV_NOPTS_VALUE
                let mut timestamp = RTP_NOTS_VALUE;
                let st = s.st.clone();
                let ctx = s.dynamic_protocol_context.as_mut().map(|b| b.as_mut() as &mut dyn Any);
                rv = parse_packet(
                    s.ic_nb_streams,
                    ctx,
                    st.as_ref(),
                    pkt,
                    &mut timestamp,
                    None,
                    0,
                    0,
                    flags,
                );
                finalize_packet(s, pkt, timestamp);
                return rv;
            }
        }
    }

    let buf = match buf {
        Some(b) => b,
        None => return -1,
    };

    if len < 12 {
        return -1;
    }

    if i32::from(buf[0] & 0xc0) != (RTP_VERSION << 6) {
        return -1;
    }
    if rtp_pt_is_rtcp(buf[1] as i32) {
        return rtcp_parse_packet(s, &buf, len);
    }

    if s.st.is_some() {
        let received = av_gettime_relative();
        let arrival_ts = av_rescale_q(received, AV_TIME_BASE_Q, s.st.as_ref().unwrap().time_base) as u32;
        let timestamp = av_rb32(&buf[4..]);
        // Calculate the jitter immediately, before queueing the packet
        // into the reordering queue.
        rtcp_update_jitter(&mut s.statistics, timestamp, arrival_ts);
    }

    if (s.seq == 0 && s.queue.is_empty()) || s.queue_size <= 1 {
        // First packet, or no reordering
        return rtp_parse_packet_internal(s, pkt, &buf, len);
    } else {
        let seq = av_rb16(&buf[2..]) as u16;
        let diff = seq.wrapping_sub(s.seq) as i16;
        if diff < 0 {
            // Packet older than the previously emitted one, drop
            // av_log(... "RTP: dropping old packet received too late")
            return -1;
        } else if diff <= 1 {
            // Correct packet
            rv = rtp_parse_packet_internal(s, pkt, &buf, len);
            return rv;
        } else {
            // Still missing some packet, enqueue this one.
            rv = enqueue_packet(s, &buf, len);
            if rv < 0 {
                return rv;
            }
            if let Some(b) = bufptr {
                *b = None;
            }
            // Return the first enqueued packet if the queue is full,
            // even if we're missing something
            if s.queue_len >= s.queue_size {
                // av_log(... "jitter buffer full")
                return rtp_parse_queued_packet(s, pkt);
            }
            return -1;
        }
    }
}

/// `ff_rtp_parse_packet()` (rtpdec.c).
///
/// `bufptr` is the C `uint8_t **bufptr`: `Some(&mut Option<Vec<u8>>)` where
/// the inner `Some` is the input buffer (consumed set to `None` when
/// enqueued) and `None` is the C NULL (drain the queue).
pub fn ff_rtp_parse_packet(
    s: &mut RTPDemuxContext,
    pkt: &mut rustmpeg_util::frame::AVPacket,
    mut bufptr: Option<&mut Option<Vec<u8>>>,
    len: i32,
) -> i32 {
    let mut len = len;
    if s.srtp_enabled != 0 {
        if let Some(b) = bufptr.as_mut() {
            if let Some(inner) = b.as_mut() {
                if ff_srtp_decrypt(&mut s.srtp, inner, &mut len) < 0 {
                    return -1;
                }
            }
        }
    }
    let mut rv = rtp_parse_one_packet(s, pkt, bufptr, len);
    s.prev_ret = rv;
    while rv < 0 && has_next_packet(s) {
        rv = rtp_parse_queued_packet(s, pkt);
        s.prev_ret = rv;
    }
    if rv != 0 { rv } else { i32::from(has_next_packet(s)) }
}

/// `ff_rtp_parse_close()` (rtpdec.c).
pub fn ff_rtp_parse_close(s: &mut RTPDemuxContext) {
    ff_rtp_reset_packet_queue(s);
    ff_srtp_free(&mut s.srtp);
}

/// `ff_parse_fmtp()` (rtpdec.c). `parse_fmtp` is the C callback
/// (attr, value); the C `AVFormatContext`/`AVStream`/`PayloadContext` are
/// not threaded through (see module docs).
pub fn ff_parse_fmtp(p: &str, mut parse_fmtp: impl FnMut(&str, &str) -> i32) -> i32 {
    let mut attr = vec![0u8; 256];
    let mut value = vec![0u8; p.len() + 1];
    let mut p = p;

    // remove protocol identifier
    while !p.is_empty() && p.as_bytes()[0] == b' ' {
        p = &p[1..];
    } // strip spaces
    while !p.is_empty() && p.as_bytes()[0] != b' ' {
        p = &p[1..];
    } // eat protocol identifier
    while !p.is_empty() && p.as_bytes()[0] == b' ' {
        p = &p[1..];
    } // strip trailing spaces

    while ff_rtsp_next_attr_and_value(&mut p, &mut attr, &mut value) {
        let attr_s = cstr(&attr);
        let val_s = cstr(&value);
        let res = parse_fmtp(&attr_s, &val_s);
        if res < 0 && res != rustmpeg_util::error::AVERROR_PATCHWELCOME {
            return res;
        }
    }
    0
}

/// NUL-terminated byte buffer -> String (up to the first NUL).
fn cstr(buf: &[u8]) -> String {
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..end]).into_owned()
}

/// `ff_rtp_finalize_packet()` (rtpdec.c).
pub fn ff_rtp_finalize_packet(
    pkt: &mut rustmpeg_util::frame::AVPacket,
    dyn_buf: &mut Option<AVIOContext<crate::aviobuf::DynBuffer>>,
    stream_idx: i32,
) -> i32 {
    av_packet_unref(pkt);

    let Some(dyn_buf) = dyn_buf.take() else {
        return -EINVAL;
    };
    let (size, data) = avio_close_dyn_buf(dyn_buf);
    pkt.stream_index = stream_idx;
    let ret = av_packet_from_data(pkt, data);
    if ret < 0 {
        return ret;
    }
    size
}

/// `SPACE_CHARS` (rtsp.c).
const SPACE_CHARS: &[u8] = b" \t\r\n";

/// `get_word_until_chars()` (rtsp.c). `buf` is the output word buffer
/// (NUL-terminated); returns the consumed input.
fn get_word_until_chars<'a>(buf: &mut [u8], sep: &[u8], p: &mut &'a str) {
    let mut s = *p;
    while !s.is_empty() && SPACE_CHARS.contains(&s.as_bytes()[0]) {
        s = &s[1..];
    }
    let mut q = 0usize;
    let bytes = s.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() && !sep.contains(&bytes[i]) {
        if q < buf.len().saturating_sub(1) {
            buf[q] = bytes[i];
            q += 1;
        }
        i += 1;
    }
    if !buf.is_empty() {
        buf[q] = 0;
    }
    *p = &s[i..];
}

/// `get_word_sep()` (rtsp.c).
fn get_word_sep<'a>(buf: &mut [u8], sep: &[u8], p: &mut &'a str) {
    if p.as_bytes().first() == Some(&b'/') {
        *p = &p[1..];
    }
    get_word_until_chars(buf, sep, p);
}

/// `ff_rtsp_next_attr_and_value()` (rtsp.c).
///
/// Returns true when an attribute/value pair was extracted into the
/// NUL-terminated `attr` / `value` buffers (the C signature).
pub fn ff_rtsp_next_attr_and_value<'a>(p: &mut &'a str, attr: &mut [u8], value: &mut [u8]) -> bool {
    while !p.is_empty() && SPACE_CHARS.contains(&p.as_bytes()[0]) {
        *p = &p[1..];
    }
    if !p.is_empty() {
        get_word_sep(attr, b"=", p);
        if p.as_bytes().first() == Some(&b'=') {
            *p = &p[1..];
        }
        get_word_sep(value, b";", p);
        if p.as_bytes().first() == Some(&b';') {
            *p = &p[1..];
        }
        return true;
    }
    false
}

/// `ff_rtp_check_and_send_back_rr()` (rtpdec.c).
///
/// `fd` is the C `URLContext *fd` (None = no socket); `avio` is the C
/// `AVIOContext *avio` (None = no dyn buffer). At least one must be Some.
pub fn ff_rtp_check_and_send_back_rr<O>(
    s: &mut RTPDemuxContext,
    fd: Option<&mut URLContext>,
    avio: Option<&mut AVIOContext<O>>,
    count: i32,
) -> i32 {
    if (fd.is_none() && avio.is_none()) || count < 1 {
        return -1;
    }

    // TODO: I think this is way too often; RFC 1889 has algorithm for this
    // XXX: MPEG pts hardcoded. RTCP send every 0.5 seconds
    s.octet_count += count as u32;
    let mut rtcp_bytes =
        (s.octet_count.wrapping_sub(s.last_octet_count) * RTCP_TX_RATIO_NUM as u32)
            / RTCP_TX_RATIO_DEN as u32;
    rtcp_bytes /= 50; // mmu_man: that's enough for me... VLC sends much less btw !?
    if rtcp_bytes < 28 {
        return -1;
    }
    s.last_octet_count = s.octet_count;

    if fd.is_none() {
        rtcp_write_rr(s, avio.unwrap());
        return 0;
    }

    let mut pb = avio_open_dyn_buf();
    rtcp_write_rr(s, &mut pb);
    let (len, buf) = avio_close_dyn_buf(pb);
    if len > 0 {
        // av_log(... "sending %d bytes of RR")
        let _ = ffurl_write2(fd.unwrap(), &buf);
    }
    0
}

/// The Receiver Report writer body of `ff_rtp_check_and_send_back_rr`.
fn rtcp_write_rr<O>(s: &mut RTPDemuxContext, pb: &mut AVIOContext<O>) {
    // Receiver Report
    pb.avio_w8((RTP_VERSION << 6) + 1); // 1 report block
    pb.avio_w8(rtcp_type::RR as i32);
    pb.avio_wb16(7); // length in words - 1
    // our own SSRC: we use the server's SSRC + 1 to avoid conflicts
    pb.avio_wb32(s.ssrc.wrapping_add(1));
    pb.avio_wb32(s.ssrc); // server SSRC
    // some placeholders we should really fill...
    // RFC 1889/p64
    let stats = &mut s.statistics;
    let extended_max = stats.cycles.wrapping_add(stats.max_seq as u32);
    let expected = extended_max.wrapping_sub(stats.base_seq);
    let lost = av_zero_extend(
        av_clip_intp2(expected.wrapping_sub(stats.received) as i32, 23) as u32,
        24,
    );
    let expected_interval = expected.wrapping_sub(stats.expected_prior);
    stats.expected_prior = expected;
    let received_interval = stats.received.wrapping_sub(stats.received_prior);
    stats.received_prior = stats.received;
    let lost_interval = expected_interval.wrapping_sub(received_interval) as i32;
    let fraction;
    if expected_interval == 0 || lost_interval <= 0 {
        fraction = 0;
    } else {
        fraction = (lost_interval << 8) / expected_interval as i32;
    }

    let fraction = (fraction << 24) | lost as i32;

    pb.avio_wb32(fraction as u32); // 8 bits of fraction, 24 bits of total packets lost
    pb.avio_wb32(extended_max); // max sequence received
    pb.avio_wb32(stats.jitter >> 4); // jitter

    if s.last_sr.ntp_timestamp == AV_NOPTS_VALUE as u64 {
        pb.avio_wb32(0); // last SR timestamp
        pb.avio_wb32(0); // delay since last SR
    } else {
        let middle_32_bits = (s.last_sr.ntp_timestamp >> 16) as u32;
        let delay_since_last = av_rescale(
            av_gettime_relative() - s.last_rtcp_reception_time,
            65536,
            i64::from(rustmpeg_util::AV_TIME_BASE),
        ) as u32;

        pb.avio_wb32(middle_32_bits); // last SR timestamp
        pb.avio_wb32(delay_since_last); // delay since last SR
    }

    // CNAME
    pb.avio_w8((RTP_VERSION << 6) + 1); // 1 report block
    pb.avio_w8(rtcp_type::SDES as i32);
    let hostname_len = s.hostname.iter().position(|&b| b == 0).unwrap_or(256);
    pb.avio_wb16(((7 + hostname_len as i32 + 3) / 4) as u32); // length in words - 1
    pb.avio_wb32(s.ssrc.wrapping_add(1));
    pb.avio_w8(0x01);
    pb.avio_w8(hostname_len as i32);
    pb.avio_write(&s.hostname[..hostname_len]);
    pb.avio_w8(0); // END
    // padding
    let mut len = (7 + hostname_len as i32) % 4;
    while len % 4 != 0 {
        pb.avio_w8(0);
        len += 1;
    }

    pb.avio_flush();
}

/// `ff_rtp_send_punch_packets()` (rtpdec.c).
pub fn ff_rtp_send_punch_packets(rtp_handle: &mut URLContext) {
    let mut buf = [0u8; RTP_MIN_PACKET_LENGTH as usize];
    let mut ptr = 0usize;

    // Send a small RTP packet
    buf[ptr] = (RTP_VERSION << 6) as u8;
    ptr += 1;
    buf[ptr] = 0; // Payload type
    ptr += 1;
    buf[ptr..ptr + 2].copy_from_slice(&0u16.to_be_bytes()); // Seq
    ptr += 2;
    buf[ptr..ptr + 4].copy_from_slice(&0u32.to_be_bytes()); // Timestamp
    ptr += 4;
    buf[ptr..ptr + 4].copy_from_slice(&0u32.to_be_bytes()); // SSRC
    ptr += 4;

    let _ = ffurl_write2(rtp_handle, &buf[..ptr]);

    // Send a minimal RTCP RR
    ptr = 0;
    buf[ptr] = (RTP_VERSION << 6) as u8;
    ptr += 1;
    buf[ptr] = rtcp_type::RR as u8; // receiver report
    ptr += 1;
    buf[ptr..ptr + 2].copy_from_slice(&1u16.to_be_bytes()); // length in words - 1
    ptr += 2;
    buf[ptr..ptr + 4].copy_from_slice(&0u32.to_be_bytes()); // our own SSRC
    ptr += 4;

    let _ = ffurl_write2(rtp_handle, &buf[..ptr]);
}

/// `ff_rtp_send_rtcp_feedback()` (rtpdec.c).
pub fn ff_rtp_send_rtcp_feedback<O>(
    s: &mut RTPDemuxContext,
    fd: Option<&mut URLContext>,
    avio: Option<&mut AVIOContext<O>>,
) -> i32 {
    if fd.is_none() && avio.is_none() {
        return -1;
    }

    let need_keyframe = match s.handler.and_then(|h| h.need_keyframe) {
        Some(f) => {
            let ctx = s
                .dynamic_protocol_context
                .as_mut()
                .map(|b| b.as_mut() as &mut dyn Any);
            match ctx {
                Some(c) => f(c),
                None => 0,
            }
        }
        None => 0,
    };
    let mut first_missing = 0u16;
    let mut missing_mask = 0u16;
    let missing_packets = find_missing_packets(s, &mut first_missing, &mut missing_mask);

    if need_keyframe == 0 && missing_packets == 0 {
        return 0;
    }

    // Send new feedback if enough time has elapsed since the last
    // feedback packet.
    let now = av_gettime_relative();
    if s.last_feedback_time != 0 && now - s.last_feedback_time < MIN_FEEDBACK_INTERVAL {
        return 0;
    }
    s.last_feedback_time = now;

    if fd.is_none() {
        rtcp_write_feedback(
            s,
            avio.unwrap(),
            need_keyframe,
            missing_packets,
            first_missing,
            missing_mask,
        );
        return 0;
    }

    let mut pb = avio_open_dyn_buf();
    rtcp_write_feedback(
        s,
        &mut pb,
        need_keyframe,
        missing_packets,
        first_missing,
        missing_mask,
    );
    let (len, buf) = avio_close_dyn_buf(pb);
    if len > 0 {
        let _ = ffurl_write2(fd.unwrap(), &buf);
    }
    0
}

/// The PLI/NACK writer body of `ff_rtp_send_rtcp_feedback`.
pub fn rtcp_write_feedback<O>(
    s: &RTPDemuxContext,
    pb: &mut AVIOContext<O>,
    need_keyframe: i32,
    missing_packets: i32,
    first_missing: u16,
    missing_mask: u16,
) {
    if need_keyframe != 0 {
        pb.avio_w8((RTP_VERSION << 6) | 1); // PLI
        pb.avio_w8(rtcp_type::PSFB as i32);
        pb.avio_wb16(2); // length in words - 1
        // our own SSRC: we use the server's SSRC + 1 to avoid conflicts
        pb.avio_wb32(s.ssrc.wrapping_add(1));
        pb.avio_wb32(s.ssrc); // server SSRC
    }

    if missing_packets != 0 {
        pb.avio_w8((RTP_VERSION << 6) | 1); // NACK
        pb.avio_w8(rtcp_type::RTPFB as i32);
        pb.avio_wb16(3); // length in words - 1
        pb.avio_wb32(s.ssrc.wrapping_add(1));
        pb.avio_wb32(s.ssrc); // server SSRC

        pb.avio_wb16(first_missing as u32);
        pb.avio_wb16(missing_mask as u32);
    }

    pb.avio_flush();
}

// Silence unused-import warnings for items only used by the oracle/tests.
#[allow(dead_code)]
fn _unused() {
    let _ = av_compare_ts(0, AVRational::new(1, 1), 0, AVRational::new(1, 1));
    let _ = EAGAIN;
    let _ = AVMEDIA_TYPE_VIDEO;
}
