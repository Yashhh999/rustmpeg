//! SAP (Session Announcement Protocol, RFC 2974) demuxer — port of
//! `libavformat/sapdec.c` (`ff_sap_demuxer`, FFmpeg release/9.1).
//!
//! # What is ported
//!
//! * `sap_probe` — filename-based (`sap:` prefix → `AVPROBE_SCORE_MAX`);
//!   byte probing always returns 0 (upstream never probes SAP from bytes).
//! * `sap_read_header` — the literal announcement state machine:
//!   `av_url_split` (port default 9875, host default 224.2.127.254), UDP
//!   announcement socket open, the read loop with all the RFC 2974 checks
//!   (version bits `0x20`, stream-deletion bit `0x04`, IPv4/IPv6 address
//!   type, authentication length, hash, `application/sdp` MIME vs direct
//!   `v=0\r\n` SDP), then the SDP handoff.
//! * `sap_fetch_packet` — the non-blocking announcement drain (a stream
//!   deletion with the matching hash → `AVERROR_EOF`) followed by the
//!   SDP-context frame read.
//! * `sap_read_close`.
//!
//! # Inlined sub-demuxers (documented deviations)
//!
//! Upstream `sapdec.c` hands the SDP text to the `sdp` demuxer
//! (`libavformat/rtsp.c`) which opens one RTP socket per `m=` line and reads
//! packets through `rtpdec.c`. This crate has no `rtsp`/`sdp` demuxer and no
//! UDP protocol, so the following are inlined here, literally:
//!
//! * the `sdp` demuxer subset of `rtsp.c`: `ff_sdp_parse`, `sdp_parse_line`
//!   (`c=`, `s=`, `i=`, `m=`, `a=` lines), `sdp_parse_rtpmap`,
//!   `sdp_read_header` (RTP URL construction + socket open) and
//!   `ff_rtsp_open_transport_ctx` (RTP context creation);
//! * the `ff_rtsp_fetch_packet` / `udp_read_packet` subset of `rtsp.c`
//!   (per-stream UDP socket poll/read, RTCP BYE counting, the
//!   `cur_transport_priv` drain);
//! * the RTP packet parser itself is NOT reimplemented: it uses the crate's
//!   existing literal `rtpdec.c` port (`rustmpeg_format_core::rtpdec`:
//!   `ff_rtp_parse_open` / `ff_rtp_parse_packet` / `RTPDemuxContext`).
//!
//! # Rust model / limits
//!
//! * UDP transport is `std::net::UdpSocket` (no external crates). Only
//!   **unicast** SAP URLs receive announcements: joining a multicast group
//!   needs `IP_ADD_MEMBERSHIP`, which `std` does not expose. The default
//!   host 224.2.127.254 is parsed for URL parity but the socket falls back
//!   to the wildcard bind (no multicast traffic is received).
//! * The announcement socket is non-blocking (the C `poll(...,0)` drain in
//!   `sap_fetch_packet`); `sap_read_header`'s blocking read loop is modelled
//!   with a 1 ms sleep on `EAGAIN`.
//! * RTP/RTCP sockets are blocking with a `POLLING_TIME` (100 ms) read
//!   timeout, mirroring `udp_read_packet`'s poll loop. The RTCP socket
//!   (port+1) is opened read-only; if its bind fails the demuxer continues
//!   with the RTP socket only (upstream retries 3x then fails).
//! * `AVFMTCTX_NOHEADER` is not modelable (the local `AVFormatContext` has
//!   no `ctx_flags`); the inlined SDP subset always creates streams with
//!   headers, so the late-stream path of `sap_fetch_packet` is unreachable.
//! * Dynamic RTP payload handlers (`rtpdec_*.c`) are not registered: only
//!   static payload types whose RTP payload is the raw codec data
//!   (PCMU/PCMA/L16/…) depayload correctly. `fmtp:` lines are parsed but
//!   not applied.
//! * RTSP transports (TCP interleaved, RDT, MPEG-TS over UDP), SRTP,
//!   source filters, `write_to_source`, RTCP RR/feedback *sending* and the
//!   interrupt callback are not ported.
//! * The demux core's packet post-processing (`compute_pkt_fields` in
//!   `demux.c`: duration via `compute_frame_duration` /
//!   `av_get_audio_frame_duration2`, `dts = pts`, `AV_PKT_FLAG_KEY` for
//!   intra-only codecs) is applied in `read_packet` because the crate's
//!   test harness drives demuxers directly without the core; this is what
//!   ffprobe observes.
//! * Likewise `pcm_decode_init` (libavcodec/pcm.c) + the
//!   `avformat_find_stream_info` bit_rate copy-back are applied to codecpar
//!   in `open_transport_ctx`: ffprobe opens the PCM decoder, which sets
//!   `bits_per_coded_sample`/`block_align`/`bit_rate` for every PCM codec
//!   (the C demuxer itself only fixes up PCM_MULAW).
//! * `ff_network_init`/`ff_network_close` are no-ops (std sockets).
//! * `max_delay` is not an `AVFormatContext` field here; the
//!   `DEFAULT_REORDERING_DELAY` (100000) default is used.
//!
//! # Traps
//!
//! * The announcement MIME check is `strcmp` against a NUL-terminated
//!   `application/sdp` — the 16th byte must be NUL; a bare prefix match is
//!   wrong. `pos + 4 >= ret` (not `>`) is the short-packet guard.
//! * `auth_len` is in 32-bit words; IPv6 announcements skip 16 address
//!   bytes. The hash is big-endian at offset 2.
//! * `sdp_parse_rtpmap` resets the audio sample rate to 44100 and the
//!   layout to mono *before* applying the rtpmap clock rate/channels.
//! * `ff_rtp_parse_open` fixes up `bits_per_coded_sample`/`block_align`/
//!   `bit_rate` (PCM_MULAW) and the G.722 sample rate on the stream — the
//!   crate's port mutates a clone, so the fixups are copied back here.
//! * RTP timestamp unwrapping (`finalize_packet`) is a signed 32-bit wrap;
//!   the first packet's pts is `timestamp - base_timestamp` (0 for the
//!   first packet since base == timestamp).
//! * `ff_rtp_parse_packet` returns 1 (not 0) when a queued successor
//!   exists; `sap_fetch_packet`'s caller treats both as "packet returned".

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::must_use_candidate,
    clippy::similar_names,
    clippy::too_many_lines
)]

use std::io::ErrorKind;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, UdpSocket};
use std::time::Duration;

use rustmpeg_codec_core::avcodec::av_get_bits_per_sample;
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::{AVCodecParameters, ChannelLayout};
use rustmpeg_format_core::avformat::{avpriv_set_pts_info, ff_is_intra_only};
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, AVStream, InputFormat};
use rustmpeg_format_core::demux::{compute_frame_duration, DemuxStream};
use rustmpeg_format_core::rtp::{
    ff_rtp_codec_id, ff_rtp_enc_name, ff_rtp_get_codec_info, RTP_PT_PRIVATE,
};
use rustmpeg_format_core::rtpdec::{
    ff_rtp_parse_open, ff_rtp_parse_packet, RTPDemuxContext, RTP_MAX_PACKET_LENGTH,
    RTP_REORDER_QUEUE_DEFAULT_SIZE,
};
use rustmpeg_format_core::utils::av_url_split;
use rustmpeg_util::frame::pkt_flag;
use rustmpeg_util::opt::av_dict_set;
use rustmpeg_util::{
    av_d2q, av_rescale_q, av_rescale_rnd, AvRounding, AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket,
    AVRational, AV_NOPTS_VALUE,
};

/// `AVERROR(EAGAIN)` (the local `errno` module is private).
const EAGAIN: i32 = -11;
/// `AVERROR(EIO)` fallback for socket setup failures.
const EIO: i32 = -5;

/// `RTP_MAX_PACKET_LENGTH` (rtpdec.h) — announcement receive buffer size.
const SAP_RECVBUF_SIZE: usize = RTP_MAX_PACKET_LENGTH as usize;
/// `RECVBUF_SIZE` (rtsp.c): `10 * RTP_MAX_PACKET_LENGTH`.
const RECVBUF_SIZE: usize = 10 * RTP_MAX_PACKET_LENGTH as usize;
/// `DEFAULT_REORDERING_DELAY` (rtsp.c): 100 ms.
const DEFAULT_REORDERING_DELAY: i64 = 100_000;
/// `POLLING_TIME` (network.h): 100 ms between interrupt checks.
const POLLING_TIME: u64 = 100;
/// `SDP_MAX_SIZE` (rtsp.h).
const SDP_MAX_SIZE: usize = 16384;
/// `RTSP_DEFAULT_AUDIO_SAMPLERATE` (rtsp.h).
const RTSP_DEFAULT_AUDIO_SAMPLERATE: i32 = 44100;
/// `AVFormatContext.max_streams` default (avformat.c).
const MAX_STREAMS: i32 = 1000;
/// `RTSP_TRANSPORT_RTP` (rtsp.h).
const RTSP_TRANSPORT_RTP: i32 = 0;
/// `RTSP_LOWER_TRANSPORT_UDP` (rtsp.h).
const RTSP_LOWER_TRANSPORT_UDP: i32 = 0;
/// `media_type_mask` AVOption default: `(1 << (AVMEDIA_TYPE_SUBTITLE+1)) - 1`.
const MEDIA_TYPE_MASK: i32 = (1 << (AVMEDIA_TYPE_SUBTITLE + 1)) - 1;
/// `RTCP_BYE` (rtp.h).
const RTCP_BYE: i32 = 203;
/// `SPACE_CHARS` (rtsp.c).
const SPACE_CHARS: &[u8] = b" \t\r\n";
/// `MIME` (sapdec.c).
const MIME: &[u8] = b"application/sdp";

/// `AVPROBE_SCORE_MAX` (avformat.h).
const AVPROBE_SCORE_MAX: i32 = 100;

// ---------------------------------------------------------------------------
// Small C helpers
// ---------------------------------------------------------------------------

/// C `atoi`: optional whitespace/sign, decimal digits, 0 when none.
fn c_atoi(s: &[u8]) -> i32 {
    let mut i = 0;
    while i < s.len() && s[i].is_ascii_whitespace() {
        i += 1;
    }
    let mut sign = 1i32;
    if i < s.len() && (s[i] == b'+' || s[i] == b'-') {
        if s[i] == b'-' {
            sign = -1;
        }
        i += 1;
    }
    let mut v: i32 = 0;
    while i < s.len() && s[i].is_ascii_digit() {
        v = v.wrapping_mul(10).wrapping_add(i32::from(s[i] - b'0'));
        i += 1;
    }
    sign.wrapping_mul(v)
}

/// Length of the NUL-terminated string at the start of `s` (C `strlen`).
fn cstr_len(s: &[u8]) -> usize {
    s.iter().position(|&b| b == 0).unwrap_or(s.len())
}

/// Map a `std::io::Error` to the AVERROR the C socket layer would return.
fn io_err(e: &std::io::Error) -> i32 {
    match e.kind() {
        ErrorKind::WouldBlock | ErrorKind::TimedOut => EAGAIN,
        _ => EIO,
    }
}

/// `get_word_until_chars` / `get_word_sep` / `get_word` (rtsp.c) over a byte
/// line. Skips leading `SPACE_CHARS`, then reads until a separator byte.
struct LineReader<'a> {
    s: &'a [u8],
    pos: usize,
}

impl<'a> LineReader<'a> {
    fn new(s: &'a [u8]) -> Self {
        Self { s, pos: 0 }
    }

    fn rest(&self) -> &'a [u8] {
        &self.s[self.pos..]
    }

    fn get_word_until_chars(&mut self, sep: &[u8]) -> &'a [u8] {
        let mut p = self.pos;
        while p < self.s.len() && SPACE_CHARS.contains(&self.s[p]) {
            p += 1;
        }
        let start = p;
        while p < self.s.len() && !sep.contains(&self.s[p]) {
            p += 1;
        }
        self.pos = p;
        &self.s[start..p]
    }

    fn get_word_sep(&mut self, sep: &[u8]) -> &'a [u8] {
        if self.rest().first() == Some(&b'/') {
            self.pos += 1;
        }
        self.get_word_until_chars(sep)
    }

    fn get_word(&mut self) -> &'a [u8] {
        self.get_word_until_chars(SPACE_CHARS)
    }
}

// ---------------------------------------------------------------------------
// SAP announcement parsing (sapdec.c)
// ---------------------------------------------------------------------------

/// One iteration of the `sap_read_header` announcement loop (sapdec.c).
///
/// `recvbuf` is the exact datagram (the C null-terminates at `ret`; the
/// parsing below finds NULs within the slice, matching the C `strcmp` /
/// `strdup` semantics). Returns `Some((hash, sdp))` when a valid
/// announcement carries an SDP, or `None` when the packet must be skipped
/// (the C `av_log` warnings).
fn sap_parse_announcement(recvbuf: &[u8]) -> Option<(u16, String)> {
    let ret = recvbuf.len();
    if ret < 8 {
        // "Received too short packet"
        return None;
    }
    if (recvbuf[0] & 0xe0) != 0x20 {
        // "Unsupported SAP version packet received"
        return None;
    }
    if recvbuf[0] & 0x04 != 0 {
        // "Received stream deletion announcement"
        return None;
    }
    let addr_type = recvbuf[0] & 0x10;
    let auth_len = recvbuf[1];
    let hash = u16::from_be_bytes([recvbuf[2], recvbuf[3]]);
    let mut pos = 4usize;
    if addr_type != 0 {
        pos += 16; // IPv6
    } else {
        pos += 4; // IPv4
    }
    pos += usize::from(auth_len) * 4;
    if pos + 4 >= ret {
        // "Received too short packet"
        return None;
    }
    // strcmp(&recvbuf[pos], MIME) == 0 — the NUL must land right after MIME.
    let end = pos + cstr_len(&recvbuf[pos..ret]);
    if &recvbuf[pos..end] == MIME {
        pos += MIME.len() + 1;
    } else if recvbuf[pos..].starts_with(b"v=0\r\n") {
        // Direct SDP without a mime type
    } else {
        // "Unsupported mime type"
        return None;
    }
    // sap->sdp = av_strdup(&recvbuf[pos]); — the C reads past `ret` into the
    // (zero-initialized) receive buffer when the datagram ends exactly with
    // the MIME string; clamp to an empty SDP instead.
    let rest = if pos < ret { &recvbuf[pos..ret] } else { &[] };
    let end = cstr_len(rest);
    let sdp = String::from_utf8_lossy(&rest[..end]).into_owned();
    Some((hash, sdp))
}

// ---------------------------------------------------------------------------
// RTSPState / RTSPStream / SDPParseState (rtsp.h / rtsp.c subsets)
// ---------------------------------------------------------------------------

/// `RTSPStream` (rtsp.h) subset — the fields the SDP demuxer + RTP fetch
/// path read.
#[derive(Default)]
struct RtspStream {
    /// `rtp_handle` (the RTP protocol's two UDP sockets).
    rtp_handle: Option<UdpRtp>,
    /// `transport_priv` (the RTP demux context).
    transport_priv: Option<RTPDemuxContext>,
    /// `stream_index` (-1 until the AVStream is created).
    stream_index: i32,
    /// `control_url`.
    control_url: String,
    /// `sdp_port`.
    sdp_port: i32,
    /// `sdp_ip` (None = 0.0.0.0).
    sdp_ip: Option<IpAddr>,
    /// `sdp_ttl`.
    sdp_ttl: i32,
    /// `sdp_payload_type`.
    sdp_payload_type: i32,
    /// `feedback`.
    feedback: i32,
    /// `ssrc`.
    ssrc: u32,
}

impl std::fmt::Debug for RtspStream {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RtspStream")
            .field("rtp_handle", &self.rtp_handle.is_some())
            .field("transport_priv", &self.transport_priv.is_some())
            .field("stream_index", &self.stream_index)
            .field("control_url", &self.control_url)
            .field("sdp_port", &self.sdp_port)
            .field("sdp_ip", &self.sdp_ip)
            .field("sdp_ttl", &self.sdp_ttl)
            .field("sdp_payload_type", &self.sdp_payload_type)
            .field("feedback", &self.feedback)
            .field("ssrc", &self.ssrc)
            .finish()
    }
}

/// `RTSPState` (rtsp.h) subset.
#[derive(Debug, Default)]
struct RtspState {
    rtsp_streams: Vec<RtspStream>,
    transport: i32,
    lower_transport: i32,
    media_type_mask: i32,
    reordering_queue_size: i32,
    control_uri: String,
    default_lang: String,
    nb_byes: i32,
    /// `cur_transport_priv` (index into `rtsp_streams`).
    cur_transport_priv: Option<usize>,
}

impl RtspState {
    fn new() -> Self {
        Self {
            transport: RTSP_TRANSPORT_RTP,
            lower_transport: RTSP_LOWER_TRANSPORT_UDP,
            media_type_mask: MEDIA_TYPE_MASK,
            reordering_queue_size: -1,
            ..Default::default()
        }
    }
}

/// `SDPParseState` (rtsp.c) subset.
#[derive(Debug, Default)]
struct SdpParseState {
    default_ip: Option<IpAddr>,
    default_ttl: i32,
    skip_media: bool,
    seen_rtpmap: bool,
    seen_fmtp: bool,
    delayed_fmtp: String,
}

// ---------------------------------------------------------------------------
// UDP transport (udp.c / rtpproto.c subsets)
// ---------------------------------------------------------------------------

/// The announcement socket (`sap->ann_fd`): a non-blocking UDP socket bound
/// to `host:port` (the C `udp://host:port?localport=port&fifo_size=0`).
struct UdpAnn {
    socket: UdpSocket,
}

impl UdpAnn {
    fn open(host: &str, port: i32) -> Result<Self, i32> {
        let ip = resolve_host(host)?;
        let addr = SocketAddr::new(ip, port as u16);
        let socket = UdpSocket::bind(addr).map_err(|e| io_err(&e))?;
        socket.set_nonblocking(true).map_err(|e| io_err(&e))?;
        Ok(Self { socket })
    }

    /// `ffurl_read` on the non-blocking socket: `Ok(Some(n))` = datagram of
    /// `n` bytes, `Ok(None)` = `EAGAIN` (the C `poll` timeout 0), `Err` =
    /// fatal.
    fn recv(&self, buf: &mut [u8]) -> Result<Option<usize>, i32> {
        match self.socket.recv(buf) {
            Ok(n) => Ok(Some(n)),
            Err(e) if e.kind() == ErrorKind::WouldBlock => Ok(None),
            Err(e) => Err(io_err(&e)),
        }
    }
}

/// The RTP protocol (`rtpproto.c`) subset: the RTP socket (bound to the SDP
/// address at `localrtpport`, read-only) plus the RTCP socket (bound to the
/// wildcard at `localrtpport+1`, read+write upstream; read-only here).
struct UdpRtp {
    rtp: UdpSocket,
    rtcp: Option<UdpSocket>,
}

impl std::fmt::Debug for UdpRtp {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("UdpRtp")
            .field("rtp", &self.rtp.local_addr().ok())
            .field("rtcp", &self.rtcp.as_ref().and_then(|s| s.local_addr().ok()))
            .finish()
    }
}

impl UdpRtp {
    fn open(sdp_ip: Option<IpAddr>, port: i32) -> Result<Self, i32> {
        if port < 0 || port > u16::MAX as i32 {
            return Err(AVERROR_INVALIDDATA);
        }
        let ip = sdp_ip.unwrap_or(IpAddr::V4(Ipv4Addr::UNSPECIFIED));
        // Multicast / unbindable SDP addresses fall back to the wildcard
        // (upstream binds the multicast address first, then the wildcard).
        let rtp = match UdpSocket::bind(SocketAddr::new(ip, port as u16)) {
            Ok(s) => s,
            Err(_) => UdpSocket::bind(SocketAddr::new(wildcard_for(ip), port as u16))
                .map_err(|e| io_err(&e))?,
        };
        let rtcp = if port + 1 <= u16::MAX as i32 {
            UdpSocket::bind(SocketAddr::new(wildcard_for(ip), (port + 1) as u16)).ok()
        } else {
            None
        };
        Ok(Self { rtp, rtcp })
    }

    /// Blocking receive with a timeout: `Ok(Some(n))` = datagram,
    /// `Ok(None)` = timeout (the C `poll` timeout), `Err` = fatal.
    fn recv_timeout(&self, buf: &mut [u8], ms: u64) -> Result<Option<usize>, i32> {
        self.rtp
            .set_read_timeout(Some(Duration::from_millis(ms)))
            .map_err(|e| io_err(&e))?;
        match self.rtp.recv(buf) {
            Ok(n) => Ok(Some(n)),
            Err(e) if e.kind() == ErrorKind::WouldBlock || e.kind() == ErrorKind::TimedOut => {
                Ok(None)
            }
            Err(e) => Err(io_err(&e)),
        }
    }

    /// RTCP socket receive (same contract as [`Self::recv_timeout`]).
    fn recv_rtcp_timeout(&self, buf: &mut [u8], ms: u64) -> Result<Option<usize>, i32> {
        let Some(rtcp) = &self.rtcp else {
            return Ok(None);
        };
        rtcp.set_read_timeout(Some(Duration::from_millis(ms)))
            .map_err(|e| io_err(&e))?;
        match rtcp.recv(buf) {
            Ok(n) => Ok(Some(n)),
            Err(e) if e.kind() == ErrorKind::WouldBlock || e.kind() == ErrorKind::TimedOut => {
                Ok(None)
            }
            Err(e) => Err(io_err(&e)),
        }
    }
}

/// The wildcard address of the same family as `ip`.
fn wildcard_for(ip: IpAddr) -> IpAddr {
    match ip {
        IpAddr::V4(_) => IpAddr::V4(Ipv4Addr::UNSPECIFIED),
        IpAddr::V6(_) => IpAddr::V6(Ipv6Addr::UNSPECIFIED),
    }
}

/// Resolve a host name or numeric address (the C `ff_ip_resolve_host`).
fn resolve_host(host: &str) -> Result<IpAddr, i32> {
    if let Ok(ip) = host.parse::<IpAddr>() {
        return Ok(ip);
    }
    use std::net::ToSocketAddrs;
    let addrs = (host, 0u16)
        .to_socket_addrs()
        .map_err(|_| EIO)?
        .collect::<Vec<_>>();
    addrs
        .into_iter()
        .next()
        .map(|sa| sa.ip())
        .ok_or(EIO)
}

// ---------------------------------------------------------------------------
// SapDemuxer
// ---------------------------------------------------------------------------

/// SAP demuxer (`ff_sap_demuxer`). Models `struct SAPState` plus the inlined
/// `sdp` demuxer state (see the module docs).
pub struct SapDemuxer {
    /// `sap->ann_fd`.
    ann_fd: Option<UdpAnn>,
    /// `sap->sdp`.
    sdp: Option<String>,
    /// `sap->hash`.
    hash: u16,
    /// `sap->eof`.
    eof: bool,
    /// The inlined `sdp_ctx` (RTSPState subset).
    rt: RtspState,
}

impl std::fmt::Debug for SapDemuxer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SapDemuxer")
            .field("ann_fd", &self.ann_fd.is_some())
            .field("sdp", &self.sdp)
            .field("hash", &self.hash)
            .field("eof", &self.eof)
            .field("rt", &self.rt)
            .finish()
    }
}

impl Default for SapDemuxer {
    fn default() -> Self {
        Self::new()
    }
}

impl SapDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self {
            ann_fd: None,
            sdp: None,
            hash: 0,
            eof: false,
            rt: RtspState::new(),
        }
    }

    /// `sap_probe` (sapdec.c): `AVPROBE_SCORE_MAX` when the filename starts
    /// with `sap:`, 0 otherwise.
    #[must_use]
    pub fn probe_filename(filename: &str) -> i32 {
        if filename.starts_with("sap:") {
            AVPROBE_SCORE_MAX
        } else {
            0
        }
    }

    /// `sap_read_header` (sapdec.c).
    fn sap_read_header(
        &mut self,
        ctx: &mut AVFormatContext,
    ) -> Result<(), i32> {
        // av_url_split(NULL, 0, NULL, 0, host, sizeof(host), &port,
        //              path, sizeof(path), s->url);
        let split = av_url_split(&ctx.url, 0, 0, 1024, 1024);
        let mut port = split.port;
        if port < 0 {
            port = 9875;
        }
        let mut host = split.hostname;
        if host.is_empty() {
            // Listen for announcements on sap.mcast.net if no host was specified
            host = "224.2.127.254".to_string();
        }

        // ff_url_join(url, sizeof(url), "udp", NULL, host, port,
        //             "?localport=%d&fifo_size=0", port);
        // ffurl_open_whitelist(&sap->ann_fd, url, AVIO_FLAG_READ, ...);
        let ann = UdpAnn::open(&host, port)?;
        self.ann_fd = Some(ann);

        // while (1) { ret = ffurl_read(sap->ann_fd, recvbuf, sizeof(recvbuf)-1); ... }
        let mut recvbuf = vec![0u8; SAP_RECVBUF_SIZE];
        loop {
            let ann = self.ann_fd.as_ref().unwrap();
            match ann.recv(&mut recvbuf) {
                Ok(Some(n)) => {
                    // recvbuf[ret] = '\0' — the parser works on the exact slice.
                    if let Some((hash, sdp)) = sap_parse_announcement(&recvbuf[..n]) {
                        self.hash = hash;
                        self.sdp = Some(sdp);
                        break;
                    }
                }
                Ok(None) => {
                    // AVERROR(EAGAIN) — the C loops on a blocking socket.
                    std::thread::sleep(Duration::from_millis(1));
                }
                Err(e) => return Err(e),
            }
        }

        // av_log(s, AV_LOG_VERBOSE, "SDP:\n%s\n", sap->sdp);
        // ffio_init_read_context(&sap->sdp_pb, sap->sdp, strlen(sap->sdp));
        // infmt = av_find_input_format("sdp"); sap->sdp_ctx = alloc; ...
        // avformat_open_input(&sap->sdp_ctx, "temp.sdp", infmt, NULL)
        //   -> sdp_read_header (inlined below).
        let sdp = self.sdp.clone().unwrap_or_default();
        self.sdp_read_header(ctx, &sdp)?;

        // if (sap->sdp_ctx->ctx_flags & AVFMTCTX_NOHEADER) s->ctx_flags |= ...;
        // (not modelable — the local AVFormatContext has no ctx_flags)
        // for (i = 0; i < sap->sdp_ctx->nb_streams; i++) { ... }
        // (streams were created directly in ctx by sdp_read_header)

        ctx.format_name = "sap".to_string();
        ctx.format_long_name = "SAP input".to_string();
        Ok(())
    }

    /// `sdp_read_header` (rtsp.c) — the inlined `sdp` demuxer.
    fn sdp_read_header(&mut self, ctx: &mut AVFormatContext, sdp: &str) -> Result<(), i32> {
        // ff_network_init() — no-op for std sockets.
        // if (s->max_delay < 0) s->max_delay = DEFAULT_REORDERING_DELAY;
        // (max_delay is not an AVFormatContext field here; the default is used)
        // read the whole sdp file — we have it as a string.
        // ff_sdp_parse(s, bp.str);
        let mut s1 = SdpParseState::default();
        self.ff_sdp_parse(ctx, &mut s1, sdp);

        // open each RTP stream
        let n = self.rt.rtsp_streams.len();
        for i in 0..n {
            let sdp_ip = self.rt.rtsp_streams[i].sdp_ip;
            let sdp_port = self.rt.rtsp_streams[i].sdp_port;
            // getnameinfo(sdp_ip) -> namebuf; ff_url_join(url, "rtp", NULL,
            //   namebuf, sdp_port, "?localrtpport=%d&ttl=%d&connect=%d&write_to_source=%d",
            //   sdp_port, sdp_ttl, FILTER_SRC?1:0, RTCP_TO_SOURCE?1:0);
            // ffurl_open_whitelist(&rtsp_st->rtp_handle, url, AVIO_FLAG_READ, ...)
            let rtp = UdpRtp::open(sdp_ip, sdp_port)?;
            self.rt.rtsp_streams[i].rtp_handle = Some(rtp);
            // ff_rtsp_open_transport_ctx(s, rtsp_st)
            self.open_transport_ctx(ctx, i)?;
        }
        Ok(())
    }

    /// `ff_rtsp_open_transport_ctx` (rtsp.c) — RTP transport only.
    fn open_transport_ctx(&mut self, ctx: &mut AVFormatContext, i: usize) -> Result<(), i32> {
        // int reordering_queue_size = rt->reordering_queue_size;
        let reordering_queue_size = if self.rt.reordering_queue_size < 0 {
            if self.rt.lower_transport == 1 || DEFAULT_REORDERING_DELAY == 0 {
                0
            } else {
                RTP_REORDER_QUEUE_DEFAULT_SIZE
            }
        } else {
            self.rt.reordering_queue_size
        };
        let stream_index = self.rt.rtsp_streams[i].stream_index;
        if stream_index < 0 {
            // s->ctx_flags |= AVFMTCTX_NOHEADER — not modelable (no ctx_flags).
            return Ok(());
        }
        let st = ctx.streams[stream_index as usize].clone();
        let payload_type = self.rt.rtsp_streams[i].sdp_payload_type;
        // rtsp_st->transport_priv = ff_rtp_parse_open(s, st, payload_type,
        //                                             reordering_queue_size);
        let mut rtpctx = ff_rtp_parse_open(ctx, Some(&st), payload_type, reordering_queue_size);
        rtpctx.ssrc = self.rt.rtsp_streams[i].ssrc;
        // rtsp_st->dynamic_handler: none registered (see module docs).
        // rtsp_st->crypto_suite: not ported (SRTP).
        // The crate's ff_rtp_parse_open mutates a *clone* of the stream;
        // copy the codecpar fixups back to the real stream (C mutates it).
        if let Some(rst) = &rtpctx.st {
            let par = &mut ctx.streams[stream_index as usize].codecpar;
            par.bits_per_coded_sample = rst.codecpar.bits_per_coded_sample;
            par.block_align = rst.codecpar.block_align;
            par.bit_rate = rst.codecpar.bit_rate;
            par.sample_rate = rst.codecpar.sample_rate;
        }
        // pcm_decode_init (libavcodec/pcm.c) + the avformat_find_stream_info
        // bit_rate copy-back: the PCM decoder sets bits_per_coded_sample /
        // block_align / bit_rate on the codec context and find_stream_info
        // copies bit_rate to codecpar. ffprobe observes those fields; the
        // test harness drives the demuxer without a decoder, so apply the
        // same fixup here (the C demuxer itself only fixes up PCM_MULAW).
        apply_pcm_decoder_fixup(&mut ctx.streams[stream_index as usize].codecpar);
        self.rt.rtsp_streams[i].transport_priv = Some(rtpctx);
        Ok(())
    }

    /// `ff_sdp_parse` (rtsp.c).
    fn ff_sdp_parse(
        &mut self,
        ctx: &mut AVFormatContext,
        s1: &mut SdpParseState,
        content: &str,
    ) {
        // s->duration = AV_NOPTS_VALUE;
        ctx.duration = AV_NOPTS_VALUE;
        let bytes = content.as_bytes();
        let mut p = 0usize;
        loop {
            // p += strspn(p, SPACE_CHARS);
            while p < bytes.len() && SPACE_CHARS.contains(&bytes[p]) {
                p += 1;
            }
            if p >= bytes.len() {
                break;
            }
            let letter = bytes[p];
            p += 1;
            if p >= bytes.len() || bytes[p] != b'=' {
                // goto next_line;
                while p < bytes.len() && bytes[p] != b'\n' {
                    p += 1;
                }
                if p < bytes.len() && bytes[p] == b'\n' {
                    p += 1;
                }
                continue;
            }
            p += 1;
            // get the content (truncated to SDP_MAX_SIZE - 1)
            let mut buf = Vec::new();
            while p < bytes.len() && bytes[p] != b'\n' && bytes[p] != b'\r' {
                if buf.len() < SDP_MAX_SIZE - 1 {
                    buf.push(bytes[p]);
                }
                p += 1;
            }
            self.sdp_parse_line(ctx, s1, letter, &buf);
            // next_line:
            while p < bytes.len() && bytes[p] != b'\n' {
                p += 1;
            }
            if p < bytes.len() && bytes[p] == b'\n' {
                p += 1;
            }
        }
        // if (s->duration == AV_NOPTS_VALUE) s->ctx_flags |= AVFMTCTX_UNSEEKABLE;
        // (not modelable — no ctx_flags)
    }

    /// `sdp_parse_line` (rtsp.c) — the `c=`, `s=`, `i=`, `m=`, `a=` cases.
    fn sdp_parse_line(
        &mut self,
        ctx: &mut AVFormatContext,
        s1: &mut SdpParseState,
        letter: u8,
        buf: &[u8],
    ) {
        if s1.skip_media && letter != b'm' {
            return;
        }
        match letter {
            b'c' => {
                let mut r = LineReader::new(buf);
                let word = r.get_word();
                if word != b"IN" {
                    return;
                }
                let word = r.get_word();
                if word != b"IP4" && word != b"IP6" {
                    return;
                }
                let addr = r.get_word_sep(b"/");
                let sdp_ip = std::str::from_utf8(addr)
                    .ok()
                    .and_then(|s| s.parse::<IpAddr>().ok());
                let Some(sdp_ip) = sdp_ip else {
                    return;
                };
                let mut ttl = 16;
                if r.rest().first() == Some(&b'/') {
                    r.pos += 1;
                    let word = r.get_word_sep(b"/");
                    ttl = c_atoi(word);
                }
                if ctx.streams.is_empty() {
                    s1.default_ip = Some(sdp_ip);
                    s1.default_ttl = ttl;
                } else if let Some(last) = self.rt.rtsp_streams.last_mut() {
                    last.sdp_ip = Some(sdp_ip);
                    last.sdp_ttl = ttl;
                }
            }
            b's' => {
                // av_dict_set(&s->metadata, "title", p, 0);
                let title = String::from_utf8_lossy(buf).into_owned();
                av_dict_set(&mut ctx.metadata, Some("title"), Some(&title), 0);
            }
            b'i' => {
                if ctx.streams.is_empty() {
                    let comment = String::from_utf8_lossy(buf).into_owned();
                    av_dict_set(&mut ctx.metadata, Some("comment"), Some(&comment), 0);
                }
            }
            b'm' => {
                self.sdp_parse_media(ctx, s1, buf);
            }
            b'a' => {
                self.sdp_parse_attr(ctx, s1, buf);
            }
            _ => {}
        }
    }

    /// The `m=` case of `sdp_parse_line` (rtsp.c).
    fn sdp_parse_media(&mut self, ctx: &mut AVFormatContext, s1: &mut SdpParseState, buf: &[u8]) {
        s1.skip_media = false;
        s1.seen_fmtp = false;
        s1.seen_rtpmap = false;
        let mut codec_type = AVMEDIA_TYPE_UNKNOWN;
        let mut r = LineReader::new(buf);
        let st_type = r.get_word();
        if st_type == b"audio" {
            codec_type = AVMEDIA_TYPE_AUDIO;
        } else if st_type == b"video" {
            codec_type = AVMEDIA_TYPE_VIDEO;
        } else if st_type == b"application" {
            codec_type = AVMEDIA_TYPE_DATA;
        } else if st_type == b"text" {
            codec_type = AVMEDIA_TYPE_SUBTITLE;
        }
        if codec_type == AVMEDIA_TYPE_UNKNOWN
            || (self.rt.media_type_mask & (1 << codec_type)) == 0
            || self.rt.rtsp_streams.len() as i32 >= MAX_STREAMS
        {
            s1.skip_media = true;
            return;
        }
        // rtsp_st = av_mallocz(sizeof(RTSPStream)); dynarray_add(...);
        let mut rtsp_st = RtspStream::default();
        rtsp_st.stream_index = -1;
        rtsp_st.sdp_ip = s1.default_ip;
        rtsp_st.sdp_ttl = s1.default_ttl;
        self.rt.rtsp_streams.push(rtsp_st);
        let idx = self.rt.rtsp_streams.len() - 1;
        // port
        let word = r.get_word();
        self.rt.rtsp_streams[idx].sdp_port = c_atoi(word);
        // protocol
        let word = r.get_word();
        if word == b"udp" {
            self.rt.transport = 2; // RTSP_TRANSPORT_RAW
        } else if contains(word, b"/AVPF") || contains(word, b"/SAVPF") {
            self.rt.rtsp_streams[idx].feedback = 1;
        }
        // format list (XXX: handle list of formats)
        let word = r.get_word();
        self.rt.rtsp_streams[idx].sdp_payload_type = c_atoi(word);

        let payload_type = self.rt.rtsp_streams[idx].sdp_payload_type;
        if ff_rtp_enc_name(payload_type) == "MP2T" {
            // no corresponding stream (MPEG-TS over UDP) — not ported.
            return;
        }
        // RTSP_SERVER_WMS + DATA (RTX stream) — not ported.
        // st = avformat_new_stream(s, NULL);
        let st = ctx.new_stream();
        st.id = idx as i32;
        self.rt.rtsp_streams[idx].stream_index = st.index;
        st.codecpar.codec_type = codec_type;
        if payload_type < RTP_PT_PRIVATE {
            // if standard payload type, we can find the codec right now
            ff_rtp_get_codec_info(&mut st.codecpar, payload_type);
            if st.codecpar.codec_type == AVMEDIA_TYPE_AUDIO && st.codecpar.sample_rate > 0 {
                avpriv_set_pts_info(st, 32, 1, st.codecpar.sample_rate as u32);
            }
            // handler = ff_rtp_handler_find_by_id(payload_type, codec_type);
            // init_rtp_handler / finalize_rtp_handler_init — no handlers
            // registered (see module docs).
        }
        if !self.rt.default_lang.is_empty() {
            st.metadata
                .push(("language".to_string(), self.rt.default_lang.clone()));
        }
        // put a default control url
        self.rt.rtsp_streams[idx].control_url = self.rt.control_uri.clone();
    }

    /// The `a=` case of `sdp_parse_line` (rtsp.c).
    fn sdp_parse_attr(&mut self, ctx: &mut AVFormatContext, s1: &mut SdpParseState, buf: &[u8]) {
        let mut r = LineReader::new(buf);
        let rest = r.rest();
        if rest.starts_with(b"control:") {
            r.pos += b"control:".len();
            if self.rt.rtsp_streams.is_empty() {
                if r.rest().starts_with(b"rtsp://") {
                    self.rt.control_uri = String::from_utf8_lossy(r.rest()).into_owned();
                }
            } else {
                let idx = self.rt.rtsp_streams.len() - 1;
                let url = String::from_utf8_lossy(r.rest()).into_owned();
                // av_url_split(proto, ..., p); if (proto[0] == '\0') relative
                let split = av_url_split(&url, 32, 0, 0, 0);
                if split.proto.is_empty() {
                    // relative control URL
                    let mut control = self.rt.rtsp_streams[idx].control_url.clone();
                    if control.is_empty() || !control.ends_with('/') {
                        control.push('/');
                    }
                    control.push_str(&url);
                    self.rt.rtsp_streams[idx].control_url = control;
                } else {
                    self.rt.rtsp_streams[idx].control_url = url;
                }
            }
        } else if rest.starts_with(b"rtpmap:") {
            if !ctx.streams.is_empty() {
                r.pos += b"rtpmap:".len();
                let word = r.get_word();
                let payload_type = c_atoi(word);
                let idx = self.rt.rtsp_streams.len() - 1;
                if self.rt.rtsp_streams[idx].stream_index >= 0 {
                    self.sdp_parse_rtpmap(ctx, idx, payload_type, r.rest());
                }
                s1.seen_rtpmap = true;
                if s1.seen_fmtp {
                    // parse_fmtp(s, rt, payload_type, s1.delayed_fmtp) — no
                    // dynamic handlers registered.
                }
            }
        } else if rest.starts_with(b"fmtp:") || rest.starts_with(b"framesize:") {
            // let dynamic protocol handlers have a stab at the line.
            let pfx = if rest.starts_with(b"fmtp:") { 5 } else { 10 };
            r.pos += pfx;
            let word = r.get_word();
            let payload_type = c_atoi(word);
            let _ = payload_type;
            if s1.seen_rtpmap {
                // parse_fmtp(s, rt, payload_type, buf) — no handlers.
            } else {
                s1.seen_fmtp = true;
                s1.delayed_fmtp = String::from_utf8_lossy(buf).into_owned();
            }
        } else if rest.starts_with(b"framerate:") {
            if !ctx.streams.is_empty() {
                r.pos += b"framerate:".len();
                // av_sscanf(p, "%lf%c", &framerate, ...) == 1
                let s = String::from_utf8_lossy(r.rest()).into_owned();
                if let Ok(framerate) = s.trim().parse::<f64>() {
                    let st = ctx.streams.last_mut().unwrap();
                    st.avg_frame_rate = av_d2q(framerate, i32::MAX);
                }
            }
        } else if rest.starts_with(b"ssrc:") {
            if !ctx.streams.is_empty() {
                r.pos += b"ssrc:".len();
                let word = r.get_word();
                let ssrc = String::from_utf8_lossy(word)
                    .trim()
                    .parse::<i64>()
                    .unwrap_or(0);
                let idx = self.rt.rtsp_streams.len() - 1;
                self.rt.rtsp_streams[idx].ssrc = ssrc as u32;
            }
        } else if rest.starts_with(b"range:") {
            r.pos += b"range:".len();
            let (start, end) = rtsp_parse_range_npt(r.rest());
            ctx.start_time = start;
            // AV_NOPTS_VALUE means live broadcast (and can't seek)
            if end != AV_NOPTS_VALUE {
                ctx.duration = end - start;
            }
        } else if rest.starts_with(b"lang:") {
            if !ctx.streams.is_empty() {
                r.pos += b"lang:".len();
                let word = r.get_word();
                let lang = String::from_utf8_lossy(word).into_owned();
                let idx = self.rt.rtsp_streams.len() - 1;
                if self.rt.rtsp_streams[idx].stream_index >= 0 {
                    let st = &mut ctx.streams[self.rt.rtsp_streams[idx].stream_index as usize];
                    st.metadata.push(("language".to_string(), lang));
                }
            } else {
                r.pos += b"lang:".len();
                let word = r.get_word();
                self.rt.default_lang = String::from_utf8_lossy(word).into_owned();
            }
        } else if rest.starts_with(b"SampleRate:integer;") {
            if !ctx.streams.is_empty() {
                r.pos += b"SampleRate:integer;".len();
                let sample_rate = c_atoi(r.rest());
                if sample_rate > 0 {
                    let st = ctx.streams.last_mut().unwrap();
                    st.codecpar.sample_rate = sample_rate;
                }
            }
        }
        // "IsRealDataType:integer;", "crypto:", "source-filter:" and the
        // WMS/Real/dynamic-handler fallthrough are not ported (see docs).
    }

    /// `sdp_parse_rtpmap` (rtsp.c).
    fn sdp_parse_rtpmap(
        &mut self,
        ctx: &mut AVFormatContext,
        idx: usize,
        payload_type: i32,
        p: &[u8],
    ) {
        let stream_index = self.rt.rtsp_streams[idx].stream_index;
        if stream_index < 0 {
            return;
        }
        let mut r = LineReader::new(p);
        let word = r.get_word_sep(b"/ ");
        let enc_name = String::from_utf8_lossy(word).into_owned();
        let st = &mut ctx.streams[stream_index as usize];
        if payload_type < RTP_PT_PRIVATE {
            // We are in a standard case (from http://www.iana.org/assignments/rtp-parameters).
            st.codecpar.codec_id = ff_rtp_codec_id(&enc_name, st.codecpar.codec_type);
        }
        if st.codecpar.codec_id == AV_CODEC_ID_NONE {
            // No dynamic handler registered; the C falls back to
            // ff_rtp_codec_id when no handler was found.
            st.codecpar.codec_id = ff_rtp_codec_id(&enc_name, st.codecpar.codec_type);
        }
        let word = r.get_word_sep(b"/");
        let i = c_atoi(word);
        match st.codecpar.codec_type {
            AVMEDIA_TYPE_AUDIO => {
                st.codecpar.sample_rate = RTSP_DEFAULT_AUDIO_SAMPLERATE;
                st.codecpar.ch_layout = channel_layout_default(1);
                if i > 0 {
                    st.codecpar.sample_rate = i;
                    avpriv_set_pts_info(st, 32, 1, st.codecpar.sample_rate as u32);
                    let word = r.get_word_sep(b"/");
                    let i = c_atoi(word);
                    if i > 0 {
                        st.codecpar.ch_layout = channel_layout_default(i);
                    }
                }
            }
            AVMEDIA_TYPE_VIDEO => {
                if i > 0 {
                    avpriv_set_pts_info(st, 32, 1, i as u32);
                }
            }
            _ => {}
        }
    }

    /// `sap_fetch_packet` (sapdec.c) + the inlined `av_read_frame` on the
    /// SDP context (`ff_rtsp_fetch_packet`).
    fn sap_fetch_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        pkt: &mut AVPacket,
    ) -> Result<(), i32> {
        // int fd = ffurl_get_file_handle(sap->ann_fd);
        let Some(ann) = self.ann_fd.as_ref() else {
            return Err(EIO);
        };
        if self.eof {
            return Err(AVERROR_EOF);
        }
        // while (1) { n = poll(&p, 1, 0); ... }
        let mut recvbuf = vec![0u8; SAP_RECVBUF_SIZE];
        loop {
            match ann.recv(&mut recvbuf) {
                Ok(Some(n)) => {
                    if n >= 8 {
                        let hash = u16::from_be_bytes([recvbuf[2], recvbuf[3]]);
                        // Should ideally check the source IP address, too
                        if recvbuf[0] & 0x04 != 0 && hash == self.hash {
                            // Stream deletion
                            self.eof = true;
                            return Err(AVERROR_EOF);
                        }
                    }
                }
                Ok(None) => break,
                Err(e) => return Err(e),
            }
        }
        // ret = av_read_frame(sap->sdp_ctx, pkt);
        self.rtsp_fetch_packet(ctx, pkt)?;
        // if (s->ctx_flags & AVFMTCTX_NOHEADER) { ... } — not modelable.
        Ok(())
    }

    /// `ff_rtsp_fetch_packet` (rtsp.c) — RTP transport, UDP lower layer.
    /// `ctx` is unused: the C reads `s->streams` for the RTCP-SR timestamp
    /// propagation, which uses the cloned stream time bases here.
    fn rtsp_fetch_packet(&mut self, _ctx: &mut AVFormatContext, pkt: &mut AVPacket) -> Result<(), i32> {
        if self.rt.nb_byes == self.rt.rtsp_streams.len() as i32 {
            return Err(AVERROR_EOF);
        }
        // get next frames from the same RTP packet
        if let Some(cur) = self.rt.cur_transport_priv {
            let ret = {
                let st = &mut self.rt.rtsp_streams[cur];
                match &mut st.transport_priv {
                    Some(tp) => {
                        let mut bufopt: Option<Vec<u8>> = None;
                        ff_rtp_parse_packet(tp, pkt, Some(&mut bufopt), 0)
                    }
                    None => -1,
                }
            };
            if ret == 0 {
                self.rt.cur_transport_priv = None;
                return Ok(());
            } else if ret == 1 {
                return Ok(());
            } else {
                self.rt.cur_transport_priv = None;
            }
        }

        // redo:
        loop {
            // read next RTP packet (udp_read_packet: poll all sockets)
            let Some((stream_idx, buf, len)) = self.read_rtp_packet()? else {
                return Err(AVERROR_EOF);
            };
            // ff_rtp_parse_packet(rtsp_st->transport_priv, pkt, &rt->recvbuf, len)
            let ret = {
                let st = &mut self.rt.rtsp_streams[stream_idx];
                match &mut st.transport_priv {
                    Some(tp) => {
                        let mut bufopt = Some(buf);
                        ff_rtp_parse_packet(tp, pkt, Some(&mut bufopt), len)
                    }
                    None => -1,
                }
            };
            if ret < 0 {
                // Either bad packet, or a RTCP packet. Check if the
                // first_rtcp_ntp_time field was initialized.
                let rtpctx = &self.rt.rtsp_streams[stream_idx].transport_priv;
                if let Some(rtpctx) = rtpctx {
                    if rtpctx.first_rtcp_ntp_time != AV_NOPTS_VALUE as u64 {
                        // copy the same value to all other uninitialized streams
                        let ntp = rtpctx.first_rtcp_ntp_time;
                        let ts_off = rtpctx.rtcp_ts_offset;
                        let tb = rtpctx
                            .st
                            .as_ref()
                            .map(|s| s.time_base)
                            .unwrap_or(AVRational::new(0, 1));
                        for other in self.rt.rtsp_streams.iter_mut() {
                            if let Some(tp2) = &mut other.transport_priv {
                                if tp2.first_rtcp_ntp_time == AV_NOPTS_VALUE as u64 {
                                    tp2.first_rtcp_ntp_time = ntp;
                                    let tb2 = tp2
                                        .st
                                        .as_ref()
                                        .map(|s| s.time_base)
                                        .unwrap_or(AVRational::new(0, 1));
                                    tp2.rtcp_ts_offset = av_rescale_q(ts_off, tb, tb2);
                                }
                            }
                        }
                        // s->start_time_realtime — not an AVFormatContext field here.
                    }
                }
                if ret == -RTCP_BYE {
                    self.rt.nb_byes += 1;
                    if self.rt.nb_byes == self.rt.rtsp_streams.len() as i32 {
                        return Err(AVERROR_EOF);
                    }
                }
                continue; // goto redo
            }
            if ret == 1 {
                // more packets may follow, so we save the RTP context
                self.rt.cur_transport_priv = Some(stream_idx);
            }
            return Ok(());
        }
    }

    /// `udp_read_packet` (rtsp.c): poll every stream's RTP/RTCP sockets and
    /// return the first datagram. `Ok(None)` = no sockets at all.
    fn read_rtp_packet(&mut self) -> Result<Option<(usize, Vec<u8>, i32)>, i32> {
        let nstreams = self.rt.rtsp_streams.len();
        if nstreams == 0 {
            return Ok(None);
        }
        let mut buf = vec![0u8; RECVBUF_SIZE];
        loop {
            for i in 0..nstreams {
                let has_rtp = self.rt.rtsp_streams[i].rtp_handle.is_some();
                if !has_rtp {
                    continue;
                }
                // poll both fds (RTP then RTCP), POLLING_TIME each
                let r = {
                    let rtp = self.rt.rtsp_streams[i].rtp_handle.as_ref().unwrap();
                    rtp.recv_timeout(&mut buf, POLLING_TIME)
                };
                match r {
                    Ok(Some(n)) => {
                        return Ok(Some((i, buf[..n].to_vec(), n as i32)));
                    }
                    Ok(None) => {}
                    Err(e) => return Err(e),
                }
                let r = {
                    let rtp = self.rt.rtsp_streams[i].rtp_handle.as_ref().unwrap();
                    rtp.recv_rtcp_timeout(&mut buf, POLLING_TIME)
                };
                match r {
                    Ok(Some(n)) => {
                        return Ok(Some((i, buf[..n].to_vec(), n as i32)));
                    }
                    Ok(None) => {}
                    Err(e) => return Err(e),
                }
            }
        }
    }
}

/// `strstr` over byte slices.
fn contains(haystack: &[u8], needle: &[u8]) -> bool {
    haystack.windows(needle.len()).any(|w| w == needle)
}

/// `av_channel_layout_default(&par->ch_layout, nb_channels)` — the codec-core
/// `ChannelLayout` mask view of the native default layout.
fn channel_layout_default(nb_channels: i32) -> ChannelLayout {
    let lay = rustmpeg_util::AVChannelLayout::default_for(nb_channels);
    ChannelLayout {
        mask: lay.mask,
        nb_channels: lay.nb_channels,
    }
}

/// `pcm_decode_init` (libavcodec/pcm.c) + the `avformat_find_stream_info`
/// bit_rate copy-back, applied to codecpar. The PCM decoder sets
/// `bits_per_coded_sample`/`block_align`/`bit_rate` on the codec context and
/// find_stream_info copies `bit_rate` to codecpar; ffprobe observes those
/// fields. The test harness drives the demuxer without a decoder, so the
/// fixup is applied here for parity (guarded by `av_get_bits_per_sample > 0`,
/// which covers the PCM codecs and a few ADPCM ones).
fn apply_pcm_decoder_fixup(par: &mut AVCodecParameters) {
    let bps = av_get_bits_per_sample(par.codec_id);
    if bps > 0 {
        par.bits_per_coded_sample = bps;
        par.block_align = par.ch_layout.nb_channels * bps / 8;
        par.bit_rate = i64::from(par.block_align) * 8 * i64::from(par.sample_rate);
    }
}

/// `rtsp_parse_range_npt` (rtsp.c).
fn rtsp_parse_range_npt(p: &[u8]) -> (i64, i64) {
    use rustmpeg_util::parseutils::av_parse_time;
    let mut r = LineReader::new(p);
    // p += strspn(p, SPACE_CHARS); if (!av_stristart(p, "npt=", &p)) return;
    while r.pos < r.s.len() && SPACE_CHARS.contains(&r.s[r.pos]) {
        r.pos += 1;
    }
    let rest = r.rest();
    let lower = String::from_utf8_lossy(rest).to_ascii_lowercase();
    if !lower.starts_with("npt=") {
        return (AV_NOPTS_VALUE, AV_NOPTS_VALUE);
    }
    r.pos += 4;
    let mut start = AV_NOPTS_VALUE;
    let mut end = AV_NOPTS_VALUE;
    let word = r.get_word_sep(b"-");
    let word = std::str::from_utf8(word).unwrap_or("");
    if av_parse_time(&mut start, word, true) < 0 {
        return (AV_NOPTS_VALUE, AV_NOPTS_VALUE);
    }
    if r.rest().first() == Some(&b'-') {
        r.pos += 1;
        let word = r.get_word_sep(b"-");
        let word = std::str::from_utf8(word).unwrap_or("");
        if av_parse_time(&mut end, word, true) < 0 {
            end = AV_NOPTS_VALUE;
        }
    }
    (start, end)
}

/// `compute_pkt_fields` (demux.c) subset applied to a demuxer-produced
/// packet: duration, `dts = pts`, the intra-only KEY flag and the packet
/// time base. The crate's test harness drives demuxers directly, so the
/// demux core's post-processing is reproduced here (this is what ffprobe
/// observes through `av_read_frame`).
fn post_process_packet(st: &AVStream, pkt: &mut AVPacket) {
    // duration = av_mul_q((AVRational){pkt->duration, 1}, st->time_base);
    // if (pkt->duration <= 0) { compute_frame_duration(...); ... }
    if pkt.duration <= 0 {
        let mut ds = DemuxStream::new(st.index);
        ds.id = st.id;
        ds.codecpar = st.codecpar.clone();
        ds.time_base = st.time_base;
        ds.start_time = st.start_time;
        ds.r_frame_rate = st.r_frame_rate;
        ds.avg_frame_rate = st.avg_frame_rate;
        ds.pts_wrap_bits = st.pts_wrap_bits;
        let (num, den) = compute_frame_duration(&ds, None, pkt, false);
        if den != 0 && num != 0 {
            pkt.duration = av_rescale_rnd(
                1,
                i64::from(num) * i64::from(st.time_base.den),
                i64::from(den) * i64::from(st.time_base.num),
                AvRounding::Down,
            );
        }
    }
    // presentation is not delayed: PTS and DTS are the same
    if pkt.pts != AV_NOPTS_VALUE && pkt.dts == AV_NOPTS_VALUE {
        pkt.dts = pkt.pts;
    }
    // update flags
    if st.codecpar.codec_type == AVMEDIA_TYPE_DATA || ff_is_intra_only(st.codecpar.codec_id) != 0 {
        pkt.flags |= pkt_flag::KEY;
    }
    pkt.time_base = st.time_base;
}

// ---------------------------------------------------------------------------
// InputFormat
// ---------------------------------------------------------------------------

impl InputFormat for SapDemuxer {
    fn probe(&self, _data: &[u8]) -> i32 {
        // sap_probe only inspects the filename; byte probing never matches.
        0
    }

    fn name(&self) -> &'static str {
        "sap"
    }

    fn long_name(&self) -> &'static str {
        "SAP input"
    }

    fn read_header(
        &mut self,
        ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
    ) -> Result<(), i32> {
        self.sap_read_header(ctx)
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let mut pkt = AVPacket::new(&[]);
        self.sap_fetch_packet(ctx, &mut pkt)?;
        let stream_index = pkt.stream_index as usize;
        if let Some(st) = ctx.streams.get(stream_index) {
            post_process_packet(st, &mut pkt);
        }
        Ok(pkt)
    }

    fn read_trailer(
        &mut self,
        _ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
    ) -> Result<(), i32> {
        // sap_read_close: avformat_close_input(&sdp_ctx), ffurl_closep(&ann_fd),
        // av_freep(&sdp), ff_network_close().
        self.rt.rtsp_streams.clear();
        self.ann_fd = None;
        self.sdp = None;
        self.eof = false;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_filename_scores() {
        assert_eq!(SapDemuxer::probe_filename("sap://224.2.127.254:9875"), 100);
        assert_eq!(SapDemuxer::probe_filename("sap:"), 100);
        assert_eq!(SapDemuxer::probe_filename("sap"), 0);
        assert_eq!(SapDemuxer::probe_filename("file.sap"), 0);
        assert_eq!(SapDemuxer::probe_filename(""), 0);
        assert_eq!(SapDemuxer::probe_filename("SAP://x"), 0);
    }

    #[test]
    fn probe_bytes_is_zero() {
        let d = SapDemuxer::new();
        assert_eq!(d.probe(b"application/sdp"), 0);
        assert_eq!(d.probe(b"v=0\r\n"), 0);
        assert_eq!(d.name(), "sap");
        assert_eq!(d.long_name(), "SAP input");
    }

    #[test]
    fn announcement_parse_ipv4_mime() {
        let mut ann = vec![0x20u8, 0x00, 0x12, 0x34];
        ann.extend_from_slice(&[127, 0, 0, 1]);
        ann.extend_from_slice(b"application/sdp\x00");
        ann.extend_from_slice(b"v=0\r\nm=audio 5004 RTP/AVP 0\r\n");
        let (hash, sdp) = sap_parse_announcement(&ann).unwrap();
        assert_eq!(hash, 0x1234);
        assert_eq!(sdp, "v=0\r\nm=audio 5004 RTP/AVP 0\r\n");
    }

    #[test]
    fn announcement_parse_direct_sdp() {
        let mut ann = vec![0x20u8, 0x00, 0x00, 0x01];
        ann.extend_from_slice(&[127, 0, 0, 1]);
        ann.extend_from_slice(b"v=0\r\nm=video 5004 RTP/AVP 96\r\n");
        let (hash, sdp) = sap_parse_announcement(&ann).unwrap();
        assert_eq!(hash, 1);
        assert_eq!(sdp, "v=0\r\nm=video 5004 RTP/AVP 96\r\n");
    }

    #[test]
    fn announcement_parse_ipv6_auth() {
        // version 2 + IPv6 addr type (0x10), auth_len 1 (4 bytes)
        let mut ann = vec![0x30u8, 0x01, 0xab, 0xcd];
        ann.extend_from_slice(&[0u8; 16]);
        ann.extend_from_slice(&[0u8; 4]);
        ann.extend_from_slice(b"application/sdp\x00v=0\r\n");
        let (hash, sdp) = sap_parse_announcement(&ann).unwrap();
        assert_eq!(hash, 0xabcd);
        assert_eq!(sdp, "v=0\r\n");
    }

    #[test]
    fn announcement_parse_skips() {
        // too short
        assert_eq!(sap_parse_announcement(&[0x20, 0, 0, 0]), None);
        // bad version
        let mut ann = vec![0x40u8, 0, 0, 0];
        ann.extend_from_slice(&[0u8; 4]);
        ann.extend_from_slice(b"application/sdp\x00v=0\r\n");
        assert_eq!(sap_parse_announcement(&ann), None);
        // deletion announcement
        let mut ann = vec![0x24u8, 0, 0, 0];
        ann.extend_from_slice(&[0u8; 4]);
        ann.extend_from_slice(b"application/sdp\x00v=0\r\n");
        assert_eq!(sap_parse_announcement(&ann), None);
        // pos + 4 >= ret (IPv4 header only, no room for the mime check)
        let mut ann = vec![0x20u8, 0, 0, 0];
        ann.extend_from_slice(&[0u8; 4]);
        assert_eq!(sap_parse_announcement(&ann), None);
        // unsupported mime type
        let mut ann = vec![0x20u8, 0, 0, 0];
        ann.extend_from_slice(&[0u8; 4]);
        ann.extend_from_slice(b"text/plain\x00v=0\r\n");
        assert_eq!(sap_parse_announcement(&ann), None);
        // MIME prefix without the NUL terminator is not a strcmp match
        let mut ann = vec![0x20u8, 0, 0, 0];
        ann.extend_from_slice(&[0u8; 4]);
        ann.extend_from_slice(b"application/sdpXv=0\r\n");
        assert_eq!(sap_parse_announcement(&ann), None);
        // auth_len pushes pos past the packet
        let mut ann = vec![0x20u8, 0x40, 0, 0];
        ann.extend_from_slice(&[0u8; 4]);
        ann.extend_from_slice(b"application/sdp\x00v=0\r\n");
        assert_eq!(sap_parse_announcement(&ann), None);
    }

    #[test]
    fn announcement_parse_embedded_nul() {
        // av_strdup stops at the first NUL: trailing bytes are dropped.
        let mut ann = vec![0x20u8, 0, 0, 0];
        ann.extend_from_slice(&[0u8; 4]);
        ann.extend_from_slice(b"application/sdp\x00v=0\r\n\x00garbage");
        let (_, sdp) = sap_parse_announcement(&ann).unwrap();
        assert_eq!(sdp, "v=0\r\n");
    }

    #[test]
    fn announcement_parse_mime_without_nul() {
        // Datagram ending exactly with the MIME string (no NUL): the C
        // strdup reads past `ret` into the zeroed buffer; the port clamps
        // to an empty SDP instead of panicking.
        let mut ann = vec![0x20u8, 0, 0, 0];
        ann.extend_from_slice(&[0u8; 4]);
        ann.extend_from_slice(MIME);
        let (hash, sdp) = sap_parse_announcement(&ann).unwrap();
        assert_eq!(hash, 0);
        assert_eq!(sdp, "");
    }

    #[test]
    fn sdp_parse_basic() {
        let sdp = "v=0\r\no=- 1 1 IN IP4 127.0.0.1\r\ns=Test\r\nc=IN IP4 127.0.0.1\r\nt=0 0\r\nm=audio 5004 RTP/AVP 0\r\na=rtpmap:0 PCMU/8000\r\n";
        let mut ctx = AVFormatContext::new("temp.sdp");
        let mut demux = SapDemuxer::new();
        let mut s1 = SdpParseState::default();
        demux.ff_sdp_parse(&mut ctx, &mut s1, sdp);
        assert_eq!(ctx.streams.len(), 1);
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_AUDIO);
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_PCM_MULAW);
        assert_eq!(st.codecpar.sample_rate, 8000);
        assert_eq!(st.codecpar.ch_layout.nb_channels, 1);
        assert_eq!(st.time_base, AVRational::new(1, 8000));
        assert_eq!(st.id, 0);
        assert_eq!(demux.rt.rtsp_streams.len(), 1);
        assert_eq!(demux.rt.rtsp_streams[0].sdp_port, 5004);
        assert_eq!(demux.rt.rtsp_streams[0].sdp_payload_type, 0);
        assert_eq!(demux.rt.rtsp_streams[0].sdp_ip, Some(IpAddr::V4(Ipv4Addr::new(127, 0, 0, 1))));
        assert_eq!(ctx.duration, AV_NOPTS_VALUE);
        let meta = ctx.metadata.as_ref().unwrap();
        assert_eq!(meta.entries()[0].key, "title");
        assert_eq!(meta.entries()[0].value.as_deref(), Some("Test"));
    }

    #[test]
    fn sdp_parse_rtpmap_defaults() {
        // rtpmap without a clock rate: 44100 Hz mono, no time_base change.
        let sdp = "v=0\r\nm=audio 5004 RTP/AVP 96\r\na=rtpmap:96 opus/48000/2\r\n";
        let mut ctx = AVFormatContext::new("temp.sdp");
        let mut demux = SapDemuxer::new();
        let mut s1 = SdpParseState::default();
        demux.ff_sdp_parse(&mut ctx, &mut s1, sdp);
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.sample_rate, 48000);
        assert_eq!(st.codecpar.ch_layout.nb_channels, 2);
        assert_eq!(st.time_base, AVRational::new(1, 48000));
    }

    #[test]
    fn sdp_parse_rtpmap_no_rate() {
        // "a=rtpmap:0 PCMU" (no slash): the C get_word_sep returns the whole
        // rest, atoi("PCMU") == 0 -> 44100 Hz mono default.
        let sdp = "v=0\r\nm=audio 5004 RTP/AVP 0\r\na=rtpmap:0 PCMU\r\n";
        let mut ctx = AVFormatContext::new("temp.sdp");
        let mut demux = SapDemuxer::new();
        let mut s1 = SdpParseState::default();
        demux.ff_sdp_parse(&mut ctx, &mut s1, sdp);
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.sample_rate, RTSP_DEFAULT_AUDIO_SAMPLERATE);
        assert_eq!(st.codecpar.ch_layout.nb_channels, 1);
    }

    #[test]
    fn sdp_parse_video_and_text() {
        let sdp = "v=0\r\nm=video 5004 RTP/AVP 96\r\na=rtpmap:96 H264/90000\r\nm=text 5006 RTP/AVP 98\r\na=rtpmap:98 t140/1000\r\n";
        let mut ctx = AVFormatContext::new("temp.sdp");
        let mut demux = SapDemuxer::new();
        let mut s1 = SdpParseState::default();
        demux.ff_sdp_parse(&mut ctx, &mut s1, sdp);
        assert_eq!(ctx.streams.len(), 2);
        assert_eq!(ctx.streams[0].codecpar.codec_type, AVMEDIA_TYPE_VIDEO);
        assert_eq!(ctx.streams[0].time_base, AVRational::new(1, 90000));
        assert_eq!(ctx.streams[1].codecpar.codec_type, AVMEDIA_TYPE_SUBTITLE);
        assert_eq!(ctx.streams[1].id, 1);
    }

    #[test]
    fn sdp_parse_unknown_media_skips() {
        let sdp = "v=0\r\nm=foo 5004 RTP/AVP 0\r\nm=audio 5004 RTP/AVP 0\r\na=rtpmap:0 PCMU/8000\r\n";
        let mut ctx = AVFormatContext::new("temp.sdp");
        let mut demux = SapDemuxer::new();
        let mut s1 = SdpParseState::default();
        demux.ff_sdp_parse(&mut ctx, &mut s1, sdp);
        // the unknown m= line is skipped; the following a= line is ignored
        // (skip_media), the second m= line creates the stream.
        assert_eq!(ctx.streams.len(), 1);
        assert_eq!(ctx.streams[0].codecpar.codec_id, AV_CODEC_ID_PCM_MULAW);
    }

    #[test]
    fn sdp_parse_long_line_truncates() {
        // SDP_MAX_SIZE - 1 truncation of the line content.
        let mut sdp = String::from("v=0\r\ns=");
        sdp.push_str(&"x".repeat(SDP_MAX_SIZE));
        sdp.push_str("\r\nm=audio 5004 RTP/AVP 0\r\n");
        let mut ctx = AVFormatContext::new("temp.sdp");
        let mut demux = SapDemuxer::new();
        let mut s1 = SdpParseState::default();
        demux.ff_sdp_parse(&mut ctx, &mut s1, &sdp);
        let meta = ctx.metadata.as_ref().unwrap();
        assert_eq!(meta.entries()[0].value.as_ref().unwrap().len(), SDP_MAX_SIZE - 1);
    }

    #[test]
    fn sdp_parse_lf_only_and_missing_eq() {
        // LF-only line endings and a line without '=' are both handled.
        let sdp = "v=0\no=- 1 1 IN IP4 127.0.0.1\ns=Test\nc=IN IP4 127.0.0.1\nm=audio 5004 RTP/AVP 0\na=rtpmap:0 PCMU/8000\n";
        let mut ctx = AVFormatContext::new("temp.sdp");
        let mut demux = SapDemuxer::new();
        let mut s1 = SdpParseState::default();
        demux.ff_sdp_parse(&mut ctx, &mut s1, sdp);
        assert_eq!(ctx.streams.len(), 1);
        assert_eq!(ctx.streams[0].codecpar.codec_id, AV_CODEC_ID_PCM_MULAW);
    }

    #[test]
    fn post_process_duration_and_flags() {
        let mut ctx = AVFormatContext::new("temp.sdp");
        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.codec_id = AV_CODEC_ID_PCM_MULAW;
        st.codecpar.sample_rate = 8000;
        st.codecpar.ch_layout = channel_layout_default(1);
        st.time_base = AVRational::new(1, 8000);
        let st = ctx.streams[0].clone();

        let mut pkt = AVPacket::new(&[0x55u8; 160]);
        pkt.pts = 160;
        post_process_packet(&st, &mut pkt);
        assert_eq!(pkt.duration, 160);
        assert_eq!(pkt.dts, 160);
        assert!(pkt.is_key());
        assert_eq!(pkt.time_base, AVRational::new(1, 8000));

        // 80-byte payload -> 80 samples
        let mut pkt = AVPacket::new(&[0x55u8; 80]);
        pkt.pts = 0;
        post_process_packet(&st, &mut pkt);
        assert_eq!(pkt.duration, 80);
    }

    #[test]
    fn url_split_defaults() {
        // sap_read_header: port < 0 -> 9875, empty host -> 224.2.127.254.
        let split = av_url_split("sap:", 0, 0, 1024, 1024);
        assert!(split.port < 0);
        assert!(split.hostname.is_empty());
        let split = av_url_split("sap://127.0.0.1:9875", 0, 0, 1024, 1024);
        assert_eq!(split.port, 9875);
        assert_eq!(split.hostname, "127.0.0.1");
        let split = av_url_split("sap://224.2.127.254", 0, 0, 1024, 1024);
        assert!(split.port < 0);
        assert_eq!(split.hostname, "224.2.127.254");
    }
}
