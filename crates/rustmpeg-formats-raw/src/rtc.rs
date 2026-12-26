//! `rtc.rs` — port of `libavformat/rtc.c` (Shared WebRTC helpers).
//!
//! # Upstream status (read this first)
//!
//! `libavformat/rtc.c` is **not a demuxer**. It was extracted from
//! `libavformat/whip.c` in November 2026 (commit "avformat/whip: extract
//! common RTC code for WHEP") and holds the WebRTC plumbing shared by the
//! WHIP muxer and the (future) WHEP demuxer: SDP offer/answer exchange,
//! ICE/STUN, DTLS and SRTP key export. The `release/9.1` branch predates the
//! file — the task URL 404s there — so the content below is ported from
//! `master`, the only branch where `rtc.c` exists (its full history is the
//! five WHIP/WHEP commits of Nov–Dec 2026).
//!
//! Consequently there is no `probe`/`read_header`/`read_packet` demuxer to
//! port and no ffprobe demux-parity oracle is possible. What is ported is the
//! deterministic, self-contained subset:
//!
//! * constants, `RTCState`, `RTCFlags`, `STUNAttr`, `RTCContext` (the fields
//!   the ported helpers touch) and the `RTC_OPTIONS` defaults;
//! * the STUN/RTP/RTCP packet classifiers (`ice_is_binding_request`,
//!   `ice_is_binding_response`, `ff_rtc_media_is_rtp_rtcp`,
//!   `ff_rtc_media_is_rtcp`);
//! * `ff_rtc_parse_answer` (SDP answer parsing);
//! * `ice_create_request` / `ice_create_response` / `ice_handle_binding_request`
//!   (STUN binding request/response builders, with HMAC-SHA1 and CRC32);
//! * the consent-freshness timers (`ff_rtc_ice_check_and_send_consent`,
//!   `ff_rtc_ice_check_and_update_consent`, `ff_rtc_ice_check_consent`);
//! * `ff_rtc_srtp_export_keys` (SRTP master key layout + base64);
//! * `ff_rtc_deinit`;
//! * `av_lfg_init` / `av_lfg_get` (the Lagged Fibonacci PRNG used for STUN
//!   transaction IDs) and HMAC-SHA1, both needed by the builders.
//!
//! # Documented limits / skips
//!
//! * `ff_rtc_exchange_sdp`, `ff_rtc_udp_connect`, `ff_rtc_ice_dtls_handshake`,
//!   `ff_rtc_dispose_session`, `certificate_key_init`, `dtls_initialize` and
//!   `ff_dtls_export_materials` are **not ported**: they need URLContext /
//!   HTTP / UDP / DTLS / TLS I/O that has no representation in this crate.
//! * `ff_rtc_initialize` is ported without the certificate/key generation
//!   step; the random seed, ICE tie-breaker and timestamps are injected.
//! * `ff_rtc_ice_check_and_send_consent` takes a `send` callback instead of
//!   writing to `rtc->udp`; `ff_rtc_ice_check_and_update_consent` takes the
//!   `now` timestamp instead of calling `av_gettime_relative()`.
//! * The C builders write into the fixed `rtc->buf[RTC_MAX_UDP_BUFFER_SIZE]`;
//!   the Rust builders grow a `Vec` and return `AVERROR(EIO)` if the caller's
//!   buffer is too small (C would overflow, i.e. UB).
//! * `RTCContext.cert_buf` / `key_buf` / `dtls_uc` / `udp` / `ctx` are not
//!   modelled.
//! * `ice_create_request` returns the packet size; the C returns the
//!   `snprintf` username length (positive) on success — callers only test
//!   `< 0`.
//! * The C dereferences `ice_ufrag_remote` / `ice_pwd_remote` /
//!   `ice_pwd_local` unconditionally; the Rust port substitutes empty
//!   strings for absent fields.

use rustmpeg_util::{av_base64_encode, av_crc_with, av_md5_digest, av_sha1_digest, AvCrcId};

/// `AVERROR(EIO)`.
const AVERROR_EIO: i32 = -5;
/// `AVERROR(EINVAL)`.
const AVERROR_EINVAL: i32 = -22;
/// `AVERROR(ETIMEDOUT)`.
const AVERROR_ETIMEDOUT: i32 = -110;

/// `RTC_MAX_SDP_SIZE` (rtc.h).
pub const RTC_MAX_SDP_SIZE: usize = 8192;
/// `RTC_DTLS_SRTP_KEY_LEN` (rtc.h).
pub const RTC_DTLS_SRTP_KEY_LEN: usize = 16;
/// `RTC_DTLS_SRTP_SALT_LEN` (rtc.h).
pub const RTC_DTLS_SRTP_SALT_LEN: usize = 14;
/// `RTC_SRTP_KEY_SIZE` = `AV_BASE64_SIZE(RTC_DTLS_SRTP_KEY_LEN + RTC_DTLS_SRTP_SALT_LEN)`.
pub const RTC_SRTP_KEY_SIZE: usize =
    (RTC_DTLS_SRTP_KEY_LEN + RTC_DTLS_SRTP_SALT_LEN).div_ceil(3) * 4 + 1;
/// `RTC_SRTP_SUITE` (rtc.h).
pub const RTC_SRTP_SUITE: &str = "SRTP_AES128_CM_HMAC_SHA1_80";
/// `RTC_DTLS_SRTP_CHECKSUM_LEN` (rtc.h).
pub const RTC_DTLS_SRTP_CHECKSUM_LEN: usize = 16;
/// `RTC_US_PER_MS` (rtc.h).
pub const RTC_US_PER_MS: i64 = 1000;
/// `RTC_MAX_UDP_BUFFER_SIZE` (rtc.h).
pub const RTC_MAX_UDP_BUFFER_SIZE: usize = 4096;
/// `RTC_RTP_HEADER_SIZE` (rtc.h).
pub const RTC_RTP_HEADER_SIZE: usize = 12;
/// `RTC_ICE_DTLS_READ_MAX_RETRY` (rtc.c).
pub const RTC_ICE_DTLS_READ_MAX_RETRY: i32 = 10;
/// `RTC_ICE_DTLS_READ_SLEEP_DURATION` (rtc.c).
pub const RTC_ICE_DTLS_READ_SLEEP_DURATION: i32 = 5;
/// `STUN_MAGIC_COOKIE` (rtc.c).
pub const STUN_MAGIC_COOKIE: u32 = 0x2112_A442;
/// `STUN_HOST_CANDIDATE_PRIORITY` (rtc.c).
pub const STUN_HOST_CANDIDATE_PRIORITY: u32 = (126 << 24) | (65535 << 8) | 255;
/// `RTC_ICE_STUN_HEADER_SIZE` (rtc.c).
pub const RTC_ICE_STUN_HEADER_SIZE: usize = 20;
/// `RTC_RTCP_PT_START` (rtc.c).
pub const RTC_RTCP_PT_START: u8 = 192;
/// `RTC_RTCP_PT_END` (rtc.c).
pub const RTC_RTCP_PT_END: u8 = 223;
/// `RTC_ICE_CONSENT_CHECK_INTERVAL` (rtc.c).
pub const RTC_ICE_CONSENT_CHECK_INTERVAL: i64 = 5000;
/// `RTC_ICE_CONSENT_EXPIRED_TIMER` (rtc.c).
pub const RTC_ICE_CONSENT_EXPIRED_TIMER: i64 = 30000;
/// `RTC_DTLS_ACTIVE` (rtc.h).
pub const RTC_DTLS_ACTIVE: u32 = 1 << 0;
/// `MAX_URL_SIZE` (url.h), the `line` buffer size in `ff_rtc_parse_answer`.
const MAX_URL_SIZE: usize = 4096;

/// `enum RTCState` (rtc.h).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default)]
#[repr(i32)]
pub enum RtcState {
    #[default]
    None = 0,
    /// The initial state.
    Init = 1,
    /// The local peer has sent the offer.
    Offer = 2,
    /// The local peer has received the answer.
    Answer = 3,
    /// After parsing the answer the local peer negotiates the offer.
    Negotiated = 4,
    /// The local peer has connected via UDP.
    UdpConnected = 5,
    /// The local peer has sent the ICE request to the peer.
    IceConnecting = 6,
    /// The local peer has received the ICE response from the peer.
    IceConnected = 7,
    /// The local peer has finished the DTLS handshake with the peer.
    DtlsFinished = 8,
    /// The local peer has finished the SRTP setup.
    SrtpFinished = 9,
    /// The local peer is ready to send/receive media frames.
    Ready = 10,
    /// The local peer has failed.
    Failed = 11,
}

/// `enum STUNAttr` (rtc.c).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u16)]
pub enum StunAttr {
    Username = 0x0006,
    Priority = 0x0024,
    UseCandidate = 0x0025,
    MessageIntegrity = 0x0008,
    Fingerprint = 0x8028,
    IceControlling = 0x802A,
}

/// `AVLFG` — the Lagged Fibonacci PRNG (libavutil/lfg.h, lfg.c).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AvLfg {
    state: [u32; 64],
    index: u32,
}

impl Default for AvLfg {
    fn default() -> Self {
        Self {
            state: [0; 64],
            index: 0,
        }
    }
}

impl AvLfg {
    /// `av_lfg_init` (libavutil/lfg.c).
    ///
    /// Trap: the C loop starts at `i = 8`, so `state[0..8]` are never written
    /// by the init; they are only ever *written* by `av_lfg_get` (indices
    /// 0..=7) before being read, so zero-initialising them is correct and
    /// matches the zero-initialised `AVLFG` fields used upstream.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `av_lfg_init`.
    pub fn init(&mut self, seed: u32) {
        let mut i = 8;
        while i < 64 {
            let mut tmp = [0u8; 16];
            tmp[..4].copy_from_slice(&seed.to_le_bytes());
            tmp[4] = i as u8;
            let digest = av_md5_digest(&tmp);
            self.state[i] = u32::from_le_bytes([digest[0], digest[1], digest[2], digest[3]]);
            self.state[i + 1] =
                u32::from_le_bytes([digest[4], digest[5], digest[6], digest[7]]);
            self.state[i + 2] =
                u32::from_le_bytes([digest[8], digest[9], digest[10], digest[11]]);
            self.state[i + 3] =
                u32::from_le_bytes([digest[12], digest[13], digest[14], digest[15]]);
            i += 4;
        }
        self.index = 0;
    }

    /// `av_lfg_get` (libavutil/lfg.h).
    pub fn get(&mut self) -> u32 {
        let a = self.state[((self.index.wrapping_sub(24)) & 63) as usize]
            .wrapping_add(self.state[((self.index.wrapping_sub(55)) & 63) as usize]);
        self.state[(self.index & 63) as usize] = a;
        self.index = self.index.wrapping_add(1);
        a
    }
}

/// `av_hmac_init` / `av_hmac_update` / `av_hmac_final` for `AV_HMAC_SHA1`
/// (libavutil/hmac.c), fused into one call.
fn hmac_sha1(key: &[u8], data: &[u8]) -> [u8; 20] {
    const BLOCKLEN: usize = 64;
    const HASHLEN: usize = 20;

    let mut k = [0u8; BLOCKLEN];
    let keylen = if key.len() > BLOCKLEN {
        k[..HASHLEN].copy_from_slice(&av_sha1_digest(key));
        HASHLEN
    } else {
        k[..key.len()].copy_from_slice(key);
        key.len()
    };

    // inner: H((K ^ ipad) || data)
    let mut inner = Vec::with_capacity(BLOCKLEN + data.len());
    inner.extend(k[..keylen].iter().map(|b| b ^ 0x36));
    inner.extend(std::iter::repeat_n(0x36, BLOCKLEN - keylen));
    inner.extend_from_slice(data);
    let inner_digest = av_sha1_digest(&inner);

    // outer: H((K ^ opad) || inner)
    let mut outer = Vec::with_capacity(BLOCKLEN + HASHLEN);
    outer.extend(k[..keylen].iter().map(|b| b ^ 0x5C));
    outer.extend(std::iter::repeat_n(0x5C, BLOCKLEN - keylen));
    outer.extend_from_slice(&inner_digest);
    av_sha1_digest(&outer)
}

/// `avio_alloc_context(buf, buf_size, 1, NULL, NULL, NULL, NULL)` — a
/// write-only AVIOContext over a growable buffer.
struct MemWriter {
    buf: Vec<u8>,
    pos: usize,
}

impl MemWriter {
    fn new() -> Self {
        Self {
            buf: Vec::new(),
            pos: 0,
        }
    }

    fn ensure(&mut self, n: usize) {
        if self.buf.len() < n {
            self.buf.resize(n, 0);
        }
    }

    /// `avio_wb16`.
    fn wb16(&mut self, v: u16) {
        self.ensure(self.pos + 2);
        self.buf[self.pos..self.pos + 2].copy_from_slice(&v.to_be_bytes());
        self.pos += 2;
    }

    /// `avio_wb32`.
    fn wb32(&mut self, v: u32) {
        self.ensure(self.pos + 4);
        self.buf[self.pos..self.pos + 4].copy_from_slice(&v.to_be_bytes());
        self.pos += 4;
    }

    /// `avio_wb64`.
    fn wb64(&mut self, v: u64) {
        self.wb32((v >> 32) as u32);
        self.wb32(v as u32);
    }

    /// `avio_write`.
    fn write(&mut self, data: &[u8]) {
        self.ensure(self.pos + data.len());
        self.buf[self.pos..self.pos + data.len()].copy_from_slice(data);
        self.pos += data.len();
    }

    /// `ffio_fill`.
    fn fill(&mut self, val: u8, n: usize) {
        self.ensure(self.pos + n);
        for b in &mut self.buf[self.pos..self.pos + n] {
            *b = val;
        }
        self.pos += n;
    }

    /// `avio_skip` — a negative skip seeks back without truncating.
    fn skip(&mut self, n: i64) {
        self.pos = (self.pos as i64 + n) as usize;
    }

    /// `avio_tell`.
    fn tell(&self) -> usize {
        self.pos
    }
}

/// `ice_is_binding_request` (libavformat/rtc.c).
#[must_use]
pub fn ice_is_binding_request(b: &[u8]) -> bool {
    b.len() >= RTC_ICE_STUN_HEADER_SIZE && u16::from_be_bytes([b[0], b[1]]) == 0x0001
}

/// `ice_is_binding_response` (libavformat/rtc.c).
#[must_use]
pub fn ice_is_binding_response(b: &[u8]) -> bool {
    b.len() >= RTC_ICE_STUN_HEADER_SIZE && u16::from_be_bytes([b[0], b[1]]) == 0x0101
}

/// `ff_rtc_media_is_rtp_rtcp` (libavformat/rtc.c).
#[must_use]
pub fn ff_rtc_media_is_rtp_rtcp(b: &[u8]) -> bool {
    b.len() >= RTC_RTP_HEADER_SIZE && (b[0] & 0xC0) == 0x80
}

/// `ff_rtc_media_is_rtcp` (libavformat/rtc.c).
#[must_use]
pub fn ff_rtc_media_is_rtcp(b: &[u8]) -> bool {
    b.len() >= RTC_RTP_HEADER_SIZE && b[1] >= RTC_RTCP_PT_START && b[1] <= RTC_RTCP_PT_END
}

/// `RTCContext` (rtc.h) — the fields the ported helpers touch.
#[derive(Debug, Clone)]
pub struct RtcContext {
    pub flags: u32,
    /// The state of the RTC connection.
    pub state: RtcState,
    /// The random number generator.
    pub rnd: AvLfg,
    /// The ICE username fragment generated by the local peer (`char[9]`).
    pub ice_ufrag_local: [u8; 9],
    /// The ICE password generated by the local peer (`char[33]`).
    pub ice_pwd_local: [u8; 33],
    /// The SDP offer generated by the local peer.
    pub sdp_offer: Option<String>,
    pub is_peer_ice_lite: i32,
    /// Random 64 bit, for ICE-CONTROLLING.
    pub ice_tie_breaker: u64,
    /// The ICE username from the remote server.
    pub ice_ufrag_remote: Option<String>,
    /// The ICE password from the remote server.
    pub ice_pwd_remote: Option<String>,
    /// The ICE candidate protocol (currently only one UDP candidate).
    pub ice_protocol: Option<String>,
    /// The ICE candidate host.
    pub ice_host: Option<String>,
    /// The ICE candidate port.
    pub ice_port: i32,
    /// The SDP answer received from the WebRTC server.
    pub sdp_answer: Option<String>,
    /// The resource URL returned in the Location header of the HTTP response.
    pub resource_url: Option<String>,
    pub starttime: i64,
    pub init_time: i64,
    pub offer_time: i64,
    pub answer_time: i64,
    pub udp_time: i64,
    pub ice_time: i64,
    pub dtls_time: i64,
    pub srtp_time: i64,
    pub last_consent_tx_time: i64,
    pub last_consent_rx_time: i64,
    /// DTLS-exported SRTP material: `client_key | server_key | client_salt |
    /// server_salt` (16 + 16 + 14 + 14 bytes).
    pub dtls_srtp_materials: [u8; (RTC_DTLS_SRTP_KEY_LEN + RTC_DTLS_SRTP_SALT_LEN) * 2],
    pub srtp_send_key: [u8; RTC_SRTP_KEY_SIZE],
    pub srtp_recv_key: [u8; RTC_SRTP_KEY_SIZE],
    /// The buffer for UDP transmission.
    pub buf: [u8; RTC_MAX_UDP_BUFFER_SIZE],
    /// Timeout in milliseconds for ICE and DTLS handshake.
    pub handshake_timeout: i32,
    /// Timeout in microseconds for HTTP operations.
    pub timeout: i64,
    /// The size of RTP packet, should generally be set to MTU.
    pub pkt_size: i32,
    /// Underlying protocol send/receive buffer size.
    pub ts_buffer_size: i32,
    /// The optional Bearer token for HTTP Authorization.
    pub authorization: Option<String>,
    /// The optional certificate file path for DTLS.
    pub cert_file: Option<String>,
    /// The optional private key file path for DTLS.
    pub key_file: Option<String>,
    /// The fingerprint of the certificate, used in the SDP offer.
    pub dtls_fingerprint: Option<String>,
    /// Remote DTLS cert fingerprint from the SDP answer (sha-256).
    pub remote_fingerprint: Option<String>,
    pub remote_fingerprint_algo: Option<String>,
}

impl Default for RtcContext {
    fn default() -> Self {
        Self {
            flags: 0,
            state: RtcState::None,
            rnd: AvLfg::default(),
            ice_ufrag_local: [0; 9],
            ice_pwd_local: [0; 33],
            sdp_offer: None,
            is_peer_ice_lite: 0,
            ice_tie_breaker: 0,
            ice_ufrag_remote: None,
            ice_pwd_remote: None,
            ice_protocol: None,
            ice_host: None,
            ice_port: 0,
            sdp_answer: None,
            resource_url: None,
            starttime: 0,
            init_time: 0,
            offer_time: 0,
            answer_time: 0,
            udp_time: 0,
            ice_time: 0,
            dtls_time: 0,
            srtp_time: 0,
            last_consent_tx_time: 0,
            last_consent_rx_time: 0,
            dtls_srtp_materials: [0; (RTC_DTLS_SRTP_KEY_LEN + RTC_DTLS_SRTP_SALT_LEN) * 2],
            srtp_send_key: [0; RTC_SRTP_KEY_SIZE],
            srtp_recv_key: [0; RTC_SRTP_KEY_SIZE],
            buf: [0; RTC_MAX_UDP_BUFFER_SIZE],
            // RTC_OPTIONS defaults (rtc.h).
            handshake_timeout: 5000,
            timeout: -1,
            pkt_size: 1200,
            ts_buffer_size: -1,
            authorization: None,
            cert_file: None,
            key_file: None,
            dtls_fingerprint: None,
            remote_fingerprint: None,
            remote_fingerprint_algo: None,
        }
    }
}

impl RtcContext {
    /// `ff_rtc_initialize` (libavformat/rtc.c), partial port.
    ///
    /// The certificate/key generation (`certificate_key_init`) is not ported
    /// (it needs a TLS stack); the random seed, ICE tie-breaker and
    /// timestamps are injected so the LFG/state bookkeeping is testable.
    pub fn initialize(&mut self, seed: u32, tie_breaker: u64, now: i64) -> Result<(), i32> {
        self.starttime = now;
        self.rnd.init(seed);
        self.ice_tie_breaker = tie_breaker;
        if self.state < RtcState::Init {
            self.state = RtcState::Init;
        }
        self.init_time = now;
        Ok(())
    }

    /// `ff_rtc_parse_answer` (libavformat/rtc.c).
    ///
    /// `now` stands in for the `av_gettime_relative()` call at the end.
    pub fn parse_answer(&mut self, now: i64) -> Result<(), i32> {
        let sdp = match self.sdp_answer.as_deref() {
            Some(s) if !s.is_empty() => s.to_string(),
            _ => return Err(AVERROR_EINVAL),
        };
        let bytes = sdp.as_bytes();

        let mut pos = 0usize;
        let mut eof = false;
        while !eof {
            let (line, hit_eof) = get_line(bytes, &mut pos, MAX_URL_SIZE);
            eof = hit_eof;

            // if (av_strstart(line, "a=ice-lite", &ptr))
            if str_start(&line, "a=ice-lite").is_some() {
                self.is_peer_ice_lite = 1;
            }

            // The C short-circuits each `av_strstart(...) && !field` before
            // falling through to the next `else if`, so compute all four
            // prefixes first and then run the guarded chain.
            let ufrag = str_start(&line, "a=ice-ufrag:");
            let pwd = str_start(&line, "a=ice-pwd:");
            let fp = str_start(&line, "a=fingerprint:");
            let cand = str_start(&line, "a=candidate:");

            if ufrag.is_some() && self.ice_ufrag_remote.is_none() {
                self.ice_ufrag_remote = ufrag.map(str::to_string);
            } else if pwd.is_some() && self.ice_pwd_remote.is_none() {
                self.ice_pwd_remote = pwd.map(str::to_string);
            } else if fp.is_some() && self.remote_fingerprint.is_none() {
                // a=fingerprint format is "<algo> <hex:hex:...>".
                if let Some(ptr) = fp {
                    if let Some(space) = ptr.find(' ') {
                        let algo = &ptr[..space];
                        let fingerprint = &ptr[space + 1..];
                        self.remote_fingerprint_algo = Some(algo.to_string());
                        self.remote_fingerprint = Some(fingerprint.to_string());
                        if !algo.eq_ignore_ascii_case("sha-256") {
                            self.remote_fingerprint_algo = None;
                            self.remote_fingerprint = None;
                        }
                    }
                }
            } else if cand.is_some() && self.ice_protocol.is_none() {
                if let Some(ptr) = cand {
                    if str_istr(ptr, "host") {
                        // sscanf(ptr, "%32s %d %16s %d %128s %d typ host", ...)
                        let Some((foundation, component_id, protocol, priority, host, port)) =
                            parse_candidate(ptr)
                        else {
                            return Err(AVERROR_EIO);
                        };
                        let _ = (foundation, component_id, priority);
                        if !protocol.eq_ignore_ascii_case("udp") {
                            return Err(AVERROR_EIO);
                        }
                        self.ice_protocol = Some(protocol);
                        self.ice_host = Some(host);
                        self.ice_port = port;
                    }
                }
            }
        }

        if self.ice_pwd_remote.as_deref().is_none_or(str::is_empty) {
            return Err(AVERROR_EINVAL);
        }
        if self.ice_ufrag_remote.as_deref().is_none_or(str::is_empty) {
            return Err(AVERROR_EINVAL);
        }
        if self.ice_protocol.is_none() || self.ice_host.is_none() || self.ice_port == 0 {
            return Err(AVERROR_EINVAL);
        }
        if self.remote_fingerprint.as_deref().is_none_or(str::is_empty) {
            return Err(AVERROR_EINVAL);
        }

        if self.state < RtcState::Negotiated {
            self.state = RtcState::Negotiated;
        }
        self.answer_time = now;
        Ok(())
    }

    /// `ice_create_request` (libavformat/rtc.c).
    ///
    /// Builds a STUN binding request into `buf` and returns its size. `buf`
    /// must be at least the resulting size (C writes into the fixed
    /// `rtc->buf[RTC_MAX_UDP_BUFFER_SIZE]` without a bounds check; here a
    /// short buffer yields `AVERROR(EIO)` instead of C's UB).
    pub fn ice_create_request(&mut self, buf: &mut [u8]) -> Result<usize, i32> {
        let mut w = MemWriter::new();

        // 20-byte header.
        w.wb16(0x0001); // STUN binding request
        w.wb16(0); // length (patched below)
        w.wb32(STUN_MAGIC_COOKIE); // magic cookie
        w.wb32(self.rnd.get()); // transaction ID
        w.wb32(self.rnd.get());
        w.wb32(self.rnd.get());

        // The username is the concatenation of the two ICE ufrags.
        let ufrag_remote = self.ice_ufrag_remote.as_deref().unwrap_or("");
        let ufrag_local = cstr(&self.ice_ufrag_local);
        let username = format!("{ufrag_remote}:{ufrag_local}");
        if username.len() >= 128 {
            return Err(AVERROR_EIO);
        }

        // USERNAME attribute.
        w.wb16(StunAttr::Username as u16);
        w.wb16(username.len() as u16);
        w.write(username.as_bytes());
        w.fill(0, (4 - (username.len() % 4)) % 4);

        // USE-CANDIDATE attribute.
        w.wb16(StunAttr::UseCandidate as u16);
        w.wb16(0);

        // PRIORITY attribute.
        w.wb16(StunAttr::Priority as u16);
        w.wb16(4);
        w.wb32(STUN_HOST_CANDIDATE_PRIORITY);

        // ICE-CONTROLLING attribute.
        w.wb16(StunAttr::IceControlling as u16);
        w.wb16(8);
        w.wb64(self.ice_tie_breaker);

        // MESSAGE-INTEGRITY attribute.
        w.wb16(StunAttr::MessageIntegrity as u16);
        w.wb16(20);
        w.fill(0, 20);
        let size = w.tell();
        w.buf[2] = ((size - 20) >> 8) as u8;
        w.buf[3] = (size - 20) as u8;
        let pwd_remote = self.ice_pwd_remote.as_deref().unwrap_or("");
        let hmac = hmac_sha1(pwd_remote.as_bytes(), &w.buf[..size - 24]);
        w.buf[size - 20..size].copy_from_slice(&hmac);

        // FINGERPRINT attribute.
        w.wb16(StunAttr::Fingerprint as u16);
        w.wb16(4);
        w.fill(0, 4);
        let size = w.tell();
        w.buf[2] = ((size - 20) >> 8) as u8;
        w.buf[3] = (size - 20) as u8;
        let crc32 =
            av_crc_with(AvCrcId::Crc32IeeeLe, 0xFFFF_FFFF, &w.buf[..size - 8]) ^ 0xFFFF_FFFF;
        w.skip(-4);
        w.wb32(crc32 ^ 0x5354_554E); // xor with "STUN"

        let size = w.tell();
        if size > buf.len() {
            return Err(AVERROR_EIO);
        }
        buf[..size].copy_from_slice(&w.buf[..size]);
        Ok(size)
    }

    /// `ice_create_response` (libavformat/rtc.c).
    ///
    /// Builds a STUN binding response for the 12-byte transaction ID `tid`
    /// into `buf` and returns its size.
    pub fn ice_create_response(&mut self, tid: &[u8], buf: &mut [u8]) -> Result<usize, i32> {
        if tid.len() != 12 {
            return Err(AVERROR_EINVAL);
        }
        let mut w = MemWriter::new();

        // 20-byte header.
        w.wb16(0x0101); // STUN binding response
        w.wb16(0); // length (patched below)
        w.wb32(STUN_MAGIC_COOKIE); // magic cookie
        w.write(tid); // transaction ID

        // MESSAGE-INTEGRITY attribute.
        w.wb16(StunAttr::MessageIntegrity as u16);
        w.wb16(20);
        w.fill(0, 20);
        let size = w.tell();
        w.buf[2] = ((size - 20) >> 8) as u8;
        w.buf[3] = (size - 20) as u8;
        let pwd_local = cstr(&self.ice_pwd_local);
        let hmac = hmac_sha1(pwd_local.as_bytes(), &w.buf[..size - 24]);
        w.buf[size - 20..size].copy_from_slice(&hmac);

        // FINGERPRINT attribute.
        w.wb16(StunAttr::Fingerprint as u16);
        w.wb16(4);
        w.fill(0, 4);
        let size = w.tell();
        w.buf[2] = ((size - 20) >> 8) as u8;
        w.buf[3] = (size - 20) as u8;
        let crc32 =
            av_crc_with(AvCrcId::Crc32IeeeLe, 0xFFFF_FFFF, &w.buf[..size - 8]) ^ 0xFFFF_FFFF;
        w.skip(-4);
        w.wb32(crc32 ^ 0x5354_554E); // xor with "STUN"

        let size = w.tell();
        if size > buf.len() {
            return Err(AVERROR_EIO);
        }
        buf[..size].copy_from_slice(&w.buf[..size]);
        Ok(size)
    }

    /// `ice_handle_binding_request` (libavformat/rtc.c).
    ///
    /// Writes the STUN binding response into `self.buf` (the C
    /// `rtc->buf[RTC_MAX_UDP_BUFFER_SIZE]`) and returns its size; 0 when
    /// `buf` is not a binding request. The C then `ffurl_write`s it to
    /// `rtc->udp` — the UDP write is not performed here.
    pub fn ice_handle_binding_request(&mut self, buf: &[u8]) -> Result<usize, i32> {
        if !ice_is_binding_request(buf) {
            return Ok(0);
        }
        if buf.len() < RTC_ICE_STUN_HEADER_SIZE {
            return Err(AVERROR_EINVAL);
        }
        let tid = [
            buf[8], buf[9], buf[10], buf[11], buf[12], buf[13], buf[14], buf[15], buf[16],
            buf[17], buf[18], buf[19],
        ];
        let mut out = [0u8; RTC_MAX_UDP_BUFFER_SIZE];
        let size = self.ice_create_response(&tid, &mut out)?;
        self.buf[..size].copy_from_slice(&out[..size]);
        Ok(size)
    }

    /// `ff_rtc_ice_check_and_send_consent` (libavformat/rtc.c).
    ///
    /// Sends a consent-freshness STUN binding request when
    /// `now - last_consent_tx_time` exceeds the check interval. `send`
    /// stands in for `ffurl_write(rtc->udp, ...)`.
    pub fn ice_check_and_send_consent<F>(
        &mut self,
        now: i64,
        mut send: F,
    ) -> Result<(), i32>
    where
        F: FnMut(&[u8]) -> Result<(), i32>,
    {
        if now - self.last_consent_tx_time
            > RTC_ICE_CONSENT_CHECK_INTERVAL * RTC_US_PER_MS
        {
            let mut out = [0u8; RTC_MAX_UDP_BUFFER_SIZE];
            let size = self.ice_create_request(&mut out)?;
            self.buf[..size].copy_from_slice(&out[..size]);
            send(&self.buf[..size])?;
            self.last_consent_tx_time = now;
        }
        Ok(())
    }

    /// `ff_rtc_ice_check_and_update_consent` (libavformat/rtc.c).
    ///
    /// `now` stands in for the `av_gettime_relative()` call.
    pub fn ice_check_and_update_consent(&mut self, buf: &[u8], now: i64) {
        if ice_is_binding_response(buf) {
            self.last_consent_rx_time = now;
        }
    }

    /// `ff_rtc_ice_check_consent` (libavformat/rtc.c).
    pub fn ice_check_consent(&mut self, now: i64) -> Result<(), i32> {
        if now - self.last_consent_rx_time > RTC_ICE_CONSENT_EXPIRED_TIMER * RTC_US_PER_MS {
            return Err(AVERROR_ETIMEDOUT);
        }
        Ok(())
    }

    /// `ff_rtc_srtp_export_keys` (libavformat/rtc.c).
    ///
    /// `ff_dtls_export_materials` is not ported (DTLS); the master key
    /// material is assumed to already be in `self.dtls_srtp_materials`.
    pub fn srtp_export_keys(&mut self) -> Result<(), i32> {
        let is_dtls_active = self.flags & RTC_DTLS_ACTIVE != 0;
        let client_key = &self.dtls_srtp_materials[..RTC_DTLS_SRTP_KEY_LEN];
        let server_key =
            &self.dtls_srtp_materials[RTC_DTLS_SRTP_KEY_LEN..2 * RTC_DTLS_SRTP_KEY_LEN];
        let client_salt = &self.dtls_srtp_materials
            [2 * RTC_DTLS_SRTP_KEY_LEN..2 * RTC_DTLS_SRTP_KEY_LEN + RTC_DTLS_SRTP_SALT_LEN];
        let server_salt = &self.dtls_srtp_materials
            [2 * RTC_DTLS_SRTP_KEY_LEN + RTC_DTLS_SRTP_SALT_LEN..];

        let mut recv_key = [0u8; RTC_DTLS_SRTP_KEY_LEN + RTC_DTLS_SRTP_SALT_LEN];
        let mut send_key = [0u8; RTC_DTLS_SRTP_KEY_LEN + RTC_DTLS_SRTP_SALT_LEN];
        let (cp, sp) = if is_dtls_active {
            (&mut send_key, &mut recv_key)
        } else {
            (&mut recv_key, &mut send_key)
        };
        cp[..RTC_DTLS_SRTP_KEY_LEN].copy_from_slice(client_key);
        cp[RTC_DTLS_SRTP_KEY_LEN..].copy_from_slice(client_salt);
        sp[..RTC_DTLS_SRTP_KEY_LEN].copy_from_slice(server_key);
        sp[RTC_DTLS_SRTP_KEY_LEN..].copy_from_slice(server_salt);

        // av_base64_encode writes the NUL terminator; the crate returns the
        // encoded length excluding it.
        av_base64_encode(&mut self.srtp_send_key, &send_key).ok_or(AVERROR_EIO)?;
        av_base64_encode(&mut self.srtp_recv_key, &recv_key).ok_or(AVERROR_EIO)?;
        Ok(())
    }

    /// `ff_rtc_deinit` (libavformat/rtc.c).
    ///
    /// The `ffurl_closep(&rtc->dtls_uc)` / `ffurl_closep(&rtc->udp)` calls
    /// are not modelled (no URLContext fields).
    pub fn deinit(&mut self) {
        self.sdp_offer = None;
        self.sdp_answer = None;
        self.resource_url = None;
        self.ice_ufrag_remote = None;
        self.ice_pwd_remote = None;
        self.ice_protocol = None;
        self.ice_host = None;
        self.authorization = None;
        self.cert_file = None;
        self.key_file = None;
        self.dtls_fingerprint = None;
        self.remote_fingerprint = None;
        self.remote_fingerprint_algo = None;
    }
}

/// `av_strstart` (libavutil/avstring.c): `Some(remainder)` on prefix match.
fn str_start<'a>(s: &'a str, pfx: &str) -> Option<&'a str> {
    s.strip_prefix(pfx)
}

/// `av_stristr` (libavutil/avstring.c): case-insensitive substring search.
fn str_istr(haystack: &str, needle: &str) -> bool {
    if needle.is_empty() {
        return true;
    }
    haystack
        .to_ascii_lowercase()
        .contains(&needle.to_ascii_lowercase())
}

/// `av_isspace` (libavutil/avstring.h).
fn is_space(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c)
}

/// C string view of a fixed-size NUL-terminated byte array.
fn cstr(buf: &[u8]) -> &str {
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    std::str::from_utf8(&buf[..end]).unwrap_or("")
}

/// `ff_get_line` + `ff_get_chomp_line` (libavformat/aviobuf.c) over a byte
/// slice. Returns the line and whether the read hit EOF (the C
/// `avio_feof` / `eof_reached` state).
fn get_line(bytes: &[u8], pos: &mut usize, maxlen: usize) -> (String, bool) {
    let mut line: Vec<u8> = Vec::new();
    let mut hit_eof = false;
    let mut c: u8;
    loop {
        if *pos < bytes.len() {
            c = bytes[*pos];
            *pos += 1;
        } else {
            c = 0;
            hit_eof = true;
        }
        if c != 0 && line.len() < maxlen - 1 {
            line.push(c);
        }
        if c == b'\n' || c == b'\r' || c == 0 {
            break;
        }
    }
    // if (c == '\r' && avio_r8(s) != '\n' && !avio_feof(s)) avio_skip(s, -1);
    if c == b'\r' {
        if *pos < bytes.len() {
            if bytes[*pos] == b'\n' {
                *pos += 1;
            }
        } else {
            hit_eof = true;
        }
    }
    // while (len > 0 && av_isspace(buf[len - 1])) buf[--len] = '\0';
    while let Some(&b) = line.last() {
        if is_space(b) {
            line.pop();
        } else {
            break;
        }
    }
    (String::from_utf8_lossy(&line).into_owned(), hit_eof)
}

/// `sscanf(ptr, "%32s %d %16s %d %128s %d typ host", ...)` (libavformat/rtc.c).
fn parse_candidate(ptr: &str) -> Option<(String, i32, String, i32, String, i32)> {
    let mut it = ptr.split_whitespace();
    let foundation = it.next()?;
    let component_id: i32 = it.next()?.parse().ok()?;
    let protocol = it.next()?;
    let priority: i32 = it.next()?.parse().ok()?;
    let host = it.next()?;
    let port: i32 = it.next()?.parse().ok()?;
    let typ = it.next()?;
    let host_type = it.next()?;
    if typ != "typ" || host_type != "host" {
        return None;
    }
    // %32s / %16s / %128s field-width limits: a longer token would make the
    // C sscanf misparse and return < 6.
    if foundation.len() > 32 || protocol.len() > 16 || host.len() > 128 {
        return None;
    }
    Some((
        foundation.to_string(),
        component_id,
        protocol.to_string(),
        priority,
        host.to_string(),
        port,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lfg_values(seed: u32, n: usize) -> Vec<u32> {
        let mut lfg = AvLfg::new();
        lfg.init(seed);
        (0..n).map(|_| lfg.get()).collect()
    }

    #[test]
    fn lfg_known_answers() {
        // Generated by the Python reference (AVLFG + hashlib.md5).
        assert_eq!(
            lfg_values(0, 10),
            vec![
                0xca9a_6909, 0xa48c_7f68, 0x3bcb_76e6, 0xe964_c9eb, 0x718e_2995, 0xba03_c5c6,
                0xee5c_5fa9, 0x3cca_58b0, 0xbe0d_e269, 0xe0b6_6c94,
            ]
        );
        assert_eq!(
            lfg_values(0x1234_5678, 10),
            vec![
                0x857f_b5af, 0x3afb_ef40, 0xe095_0d52, 0x2c2a_5ecb, 0xe413_96ea, 0x5ced_4fc3,
                0x7df5_80f9, 0xa067_b029, 0x5b7f_76cc, 0x5e12_9c71,
            ]
        );
        assert_eq!(
            lfg_values(0xDEAD_BEEF, 10),
            vec![
                0x7959_dc8c, 0x690b_6b98, 0x4f2b_65aa, 0x1631_7de9, 0x1f7f_9d70, 0xc08d_73ea,
                0xa84a_e5ba, 0x34b3_ccf1, 0x49a4_e804, 0xd158_6712,
            ]
        );
    }

    #[test]
    fn hmac_sha1_known_answers() {
        // RFC 2202 test cases 1 and 2.
        assert_eq!(
            hmac_sha1(&[0x0b; 20], b"Hi There"),
            [
                0xb6, 0x17, 0x31, 0x86, 0x55, 0x05, 0x72, 0x64, 0xe2, 0x8b, 0xc0, 0xb6, 0xfb,
                0x37, 0x8c, 0x8e, 0xf1, 0x46, 0xbe, 0x00,
            ]
        );
        assert_eq!(
            hmac_sha1(b"Jefe", b"what do ya want for nothing?"),
            [
                0xef, 0xfc, 0xdf, 0x6a, 0xe5, 0xeb, 0x2f, 0xa2, 0xd2, 0x74, 0x16, 0xd5, 0xf1,
                0x84, 0xdf, 0x9c, 0x25, 0x9a, 0x7c, 0x79,
            ]
        );
    }

    #[test]
    fn get_line_chomp_and_eof() {
        let bytes = b"a=ice-lite\r\nsecond\rthird\nlast";
        let mut pos = 0;
        let (l, eof) = get_line(bytes, &mut pos, MAX_URL_SIZE);
        assert_eq!(l, "a=ice-lite");
        assert!(!eof);
        let (l, eof) = get_line(bytes, &mut pos, MAX_URL_SIZE);
        assert_eq!(l, "second");
        assert!(!eof);
        let (l, eof) = get_line(bytes, &mut pos, MAX_URL_SIZE);
        assert_eq!(l, "third");
        assert!(!eof);
        let (l, eof) = get_line(bytes, &mut pos, MAX_URL_SIZE);
        assert_eq!(l, "last");
        assert!(eof);
    }

    #[test]
    fn get_line_trailing_newline_yields_empty_eof_line() {
        // The C loop reads one extra empty line after a trailing '\n'
        // (eof_reached is only set by the following avio_r8 at EOF).
        let mut pos = 0;
        let (l, eof) = get_line(b"a\n", &mut pos, MAX_URL_SIZE);
        assert_eq!(l, "a");
        assert!(!eof);
        let (l, eof) = get_line(b"a\n", &mut pos, MAX_URL_SIZE);
        assert_eq!(l, "");
        assert!(eof);
    }

    #[test]
    fn parse_candidate_well_formed() {
        let (f, c, p, pr, h, port) =
            parse_candidate("1 1 udp 2130706431 192.168.1.1 5000 typ host").unwrap();
        assert_eq!(f, "1");
        assert_eq!(c, 1);
        assert_eq!(p, "udp");
        assert_eq!(pr, 2130706431);
        assert_eq!(h, "192.168.1.1");
        assert_eq!(port, 5000);
    }

    #[test]
    fn parse_candidate_rejects() {
        assert!(parse_candidate("1 1 tcp 1 h 1 typ host").is_some());
        assert!(parse_candidate("1 1 udp 1 h 1 typ srflx").is_none());
        assert!(parse_candidate("1 x udp 1 h 1 typ host").is_none());
        assert!(parse_candidate("1 1 udp 1 h 1").is_none());
    }

    #[test]
    fn cstr_stops_at_nul() {
        let mut a = [0u8; 9];
        a[..4].copy_from_slice(b"abcd");
        assert_eq!(cstr(&a), "abcd");
        let mut b = [b'x'; 9];
        assert_eq!(cstr(&b), "xxxxxxxxx");
    }
}
