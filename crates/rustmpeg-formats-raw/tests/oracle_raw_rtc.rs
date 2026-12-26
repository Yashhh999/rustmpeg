//! Oracle / known-answer tests for `rustmpeg_formats_raw::rtc` — the port of
//! `libavformat/rtc.c` (Shared WebRTC helpers).
//!
//! # Why there is no ffprobe demux-parity oracle
//!
//! `libavformat/rtc.c` is **not a demuxer**: it is the WebRTC plumbing
//! (SDP/ICE/STUN/DTLS/SRTP) extracted from `whip.c` in Nov 2026. The
//! `release/9.1` branch predates the file (the task URL 404s there); the
//! content is ported from `master`. There is therefore no `probe` /
//! `read_header` / `read_packet` demuxer and no ffprobe stream/packet
//! parity to check. Instead this file embeds known-answer vectors generated
//! by an independent Python reference (`AVLFG` + `hashlib.md5`,
//! `hashlib.sha1` HMAC, `zlib.crc32`, `base64`) that reproduces the C
//! builders byte-for-byte. The tests never invoke ffmpeg.
//!
//! The network/DTLS/HTTP functions (`ff_rtc_exchange_sdp`,
//! `ff_rtc_udp_connect`, `ff_rtc_ice_dtls_handshake`,
//! `ff_rtc_dispose_session`, `certificate_key_init`, `dtls_initialize`,
//! `ff_dtls_export_materials`) are not ported — see the module docs.

use rustmpeg_formats_raw::rtc::{
    ff_rtc_media_is_rtcp, ff_rtc_media_is_rtp_rtcp, ice_is_binding_request,
    ice_is_binding_response, RtcContext, RtcState, RTC_DTLS_ACTIVE,
    RTC_ICE_CONSENT_CHECK_INTERVAL, RTC_ICE_CONSENT_EXPIRED_TIMER, RTC_MAX_UDP_BUFFER_SIZE,
    RTC_RTP_HEADER_SIZE, RTC_SRTP_KEY_SIZE, RTC_US_PER_MS, STUN_MAGIC_COOKIE,
};

fn hex(s: &str) -> Vec<u8> {
    let mut out = Vec::new();
    for tok in s.split_whitespace() {
        out.push(u8::from_str_radix(tok, 16).unwrap_or_else(|e| panic!("{tok}: {e}")));
    }
    out
}

fn cstr(bytes: &[u8]) -> &str {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    std::str::from_utf8(&bytes[..end]).unwrap()
}

/// A context with the ICE credentials used by the STUN known-answer vectors.
fn stun_context() -> RtcContext {
    let mut ctx = RtcContext::default();
    ctx.ice_ufrag_remote = Some("remoteufrag".to_string());
    ctx.ice_pwd_remote = Some("remotepassword".to_string());
    let mut local = [0u8; 9];
    local[..7].copy_from_slice(b"localuf");
    ctx.ice_ufrag_local = local;
    let mut pwd = [0u8; 33];
    pwd[..13].copy_from_slice(b"localpassword");
    ctx.ice_pwd_local = pwd;
    ctx
}

// ---------------------------------------------------------------------------
// Classifiers
// ---------------------------------------------------------------------------

#[test]
fn classifiers() {
    // ice_is_binding_request: first two bytes 0x0001, >= 20 bytes.
    let mut req = vec![0u8; RTC_MAX_UDP_BUFFER_SIZE];
    req[0] = 0x00;
    req[1] = 0x01;
    assert!(ice_is_binding_request(&req[..20]));
    assert!(!ice_is_binding_request(&req[..19]));
    req[1] = 0x02;
    assert!(!ice_is_binding_request(&req[..20]));

    // ice_is_binding_response: first two bytes 0x0101, >= 20 bytes.
    let mut resp = vec![0u8; RTC_MAX_UDP_BUFFER_SIZE];
    resp[0] = 0x01;
    resp[1] = 0x01;
    assert!(ice_is_binding_response(&resp[..20]));
    assert!(!ice_is_binding_response(&resp[..19]));
    resp[1] = 0x02;
    assert!(!ice_is_binding_response(&resp[..20]));

    // ff_rtc_media_is_rtp_rtcp: >= 12 bytes and version bits 0b10.
    let mut rtp = vec![0u8; RTC_RTP_HEADER_SIZE];
    rtp[0] = 0x80;
    assert!(ff_rtc_media_is_rtp_rtcp(&rtp));
    rtp[0] = 0x40;
    assert!(!ff_rtc_media_is_rtp_rtcp(&rtp));
    assert!(!ff_rtc_media_is_rtp_rtcp(&rtp[..RTC_RTP_HEADER_SIZE - 1]));

    // ff_rtc_media_is_rtcp: >= 12 bytes and PT in [192, 223].
    let mut rtcp = vec![0u8; RTC_RTP_HEADER_SIZE];
    rtcp[1] = 192;
    assert!(ff_rtc_media_is_rtcp(&rtcp));
    rtcp[1] = 223;
    assert!(ff_rtc_media_is_rtcp(&rtcp));
    rtcp[1] = 191;
    assert!(!ff_rtc_media_is_rtcp(&rtcp));
    rtcp[1] = 224;
    assert!(!ff_rtc_media_is_rtcp(&rtcp));
    assert!(!ff_rtc_media_is_rtcp(&rtcp[..RTC_RTP_HEADER_SIZE - 1]));
}

// ---------------------------------------------------------------------------
// ff_rtc_parse_answer
// ---------------------------------------------------------------------------

const VALID_SDP: &str = "v=0\r\n\
o=- 0 0 IN IP4 127.0.0.1\r\n\
s=-\r\n\
t=0 0\r\n\
a=ice-lite\r\n\
a=ice-ufrag:remoteufrag\r\n\
a=ice-pwd:remotepassword\r\n\
a=fingerprint:sha-256 AA:BB:CC:DD\r\n\
a=candidate:1 1 udp 2130706431 192.168.1.1 5000 typ host\r\n";

#[test]
fn parse_answer_full() {
    let mut ctx = RtcContext::default();
    ctx.sdp_answer = Some(VALID_SDP.to_string());
    ctx.parse_answer(1234).unwrap();
    assert_eq!(ctx.is_peer_ice_lite, 1);
    assert_eq!(ctx.ice_ufrag_remote.as_deref(), Some("remoteufrag"));
    assert_eq!(ctx.ice_pwd_remote.as_deref(), Some("remotepassword"));
    assert_eq!(ctx.remote_fingerprint_algo.as_deref(), Some("sha-256"));
    assert_eq!(ctx.remote_fingerprint.as_deref(), Some("AA:BB:CC:DD"));
    assert_eq!(ctx.ice_protocol.as_deref(), Some("udp"));
    assert_eq!(ctx.ice_host.as_deref(), Some("192.168.1.1"));
    assert_eq!(ctx.ice_port, 5000);
    assert_eq!(ctx.state, RtcState::Negotiated);
    assert_eq!(ctx.answer_time, 1234);
}

#[test]
fn parse_answer_empty() {
    let mut ctx = RtcContext::default();
    assert_eq!(ctx.parse_answer(0), Err(-22)); // AVERROR(EINVAL)
    ctx.sdp_answer = Some(String::new());
    assert_eq!(ctx.parse_answer(0), Err(-22));
}

#[test]
fn parse_answer_missing_fields() {
    // Each missing mandatory field is AVERROR(EINVAL).
    let base = "a=ice-ufrag:u\r\na=ice-pwd:p\r\na=fingerprint:sha-256 AA\r\na=candidate:1 1 udp 1 h 1 typ host\r\n";
    for drop in ["a=ice-ufrag:u\r\n", "a=ice-pwd:p\r\n", "a=fingerprint:sha-256 AA\r\n", "a=candidate:1 1 udp 1 h 1 typ host\r\n"] {
        let sdp: String = base.replace(drop, "");
        let mut ctx = RtcContext::default();
        ctx.sdp_answer = Some(sdp);
        assert_eq!(ctx.parse_answer(0), Err(-22), "dropped {drop:?}");
    }
}

#[test]
fn parse_answer_non_udp_candidate() {
    let mut ctx = RtcContext::default();
    ctx.sdp_answer = Some(
        "a=ice-ufrag:u\r\na=ice-pwd:p\r\na=fingerprint:sha-256 AA\r\na=candidate:1 1 tcp 1 h 1 typ host\r\n".to_string(),
    );
    assert_eq!(ctx.parse_answer(0), Err(-5)); // AVERROR(EIO)
}

#[test]
fn parse_answer_malformed_candidate() {
    let mut ctx = RtcContext::default();
    ctx.sdp_answer = Some(
        "a=ice-ufrag:u\r\na=ice-pwd:p\r\na=fingerprint:sha-256 AA\r\na=candidate:1 x udp 1 h 1 typ host\r\n".to_string(),
    );
    assert_eq!(ctx.parse_answer(0), Err(-5)); // AVERROR(EIO)
}

#[test]
fn parse_answer_candidate_without_host_is_skipped() {
    // av_stristr(ptr, "host") gates the sscanf; no "host" -> skipped, then
    // the mandatory-field check fails with AVERROR(EINVAL).
    let mut ctx = RtcContext::default();
    ctx.sdp_answer = Some(
        "a=ice-ufrag:u\r\na=ice-pwd:p\r\na=fingerprint:sha-256 AA\r\na=candidate:1 1 udp 1 h 1 typ srflx\r\n".to_string(),
    );
    assert_eq!(ctx.parse_answer(0), Err(-22));
}

#[test]
fn parse_answer_fingerprint_algo_filter() {
    // Only sha-256 fingerprints survive; anything else clears both fields
    // and the final check fails with AVERROR(EINVAL).
    let mut ctx = RtcContext::default();
    ctx.sdp_answer = Some(
        "a=ice-ufrag:u\r\na=ice-pwd:p\r\na=fingerprint:sha-1 AA\r\na=candidate:1 1 udp 1 h 1 typ host\r\n".to_string(),
    );
    assert_eq!(ctx.parse_answer(0), Err(-22));
    assert!(ctx.remote_fingerprint.is_none());
    assert!(ctx.remote_fingerprint_algo.is_none());
}

#[test]
fn parse_answer_duplicate_fields_first_wins() {
    let mut ctx = RtcContext::default();
    // The C guards each field with `!rtc->field`, so the first wins.
    ctx.sdp_answer = Some(
        "a=ice-ufrag:first\r\na=ice-ufrag:second\r\n\
         a=ice-pwd:p1\r\na=ice-pwd:p2\r\n\
         a=fingerprint:sha-256 AA\r\na=fingerprint:sha-256 BB\r\n\
         a=candidate:1 1 udp 1 h 1 typ host\r\na=candidate:2 2 udp 2 j 2 typ host\r\n"
            .to_string(),
    );
    ctx.parse_answer(0).unwrap();
    assert_eq!(ctx.ice_ufrag_remote.as_deref(), Some("first"));
    assert_eq!(ctx.ice_pwd_remote.as_deref(), Some("p1"));
    assert_eq!(ctx.remote_fingerprint.as_deref(), Some("AA"));
    assert_eq!(ctx.ice_host.as_deref(), Some("h"));
    assert_eq!(ctx.ice_port, 1);
}

#[test]
fn parse_answer_fingerprint_without_space() {
    // strchr(ptr, ' ') == NULL: the fingerprint fields are left unset and
    // the final check fails with AVERROR(EINVAL).
    let mut ctx = RtcContext::default();
    ctx.sdp_answer = Some(
        "a=ice-ufrag:u\r\na=ice-pwd:p\r\na=fingerprint:sha-256\r\na=candidate:1 1 udp 1 h 1 typ host\r\n".to_string(),
    );
    assert_eq!(ctx.parse_answer(0), Err(-22));
    assert!(ctx.remote_fingerprint.is_none());
}

#[test]
fn parse_answer_state_monotonic() {
    // state < RTC_STATE_NEGOTIATED is bumped; a later state is kept.
    let mut ctx = RtcContext::default();
    ctx.sdp_answer = Some(VALID_SDP.to_string());
    ctx.state = RtcState::Ready;
    ctx.parse_answer(0).unwrap();
    assert_eq!(ctx.state, RtcState::Ready);
}

// ---------------------------------------------------------------------------
// STUN builders (known-answer vectors from the Python reference)
// ---------------------------------------------------------------------------

const STUN_REQUEST: &str = "
00 01 00 50 21 12 a4 42 79 59 dc 8c 69 0b 6b 98 4f 2b 65 aa
00 06 00 13 72 65 6d 6f 74 65 75 66 72 61 67 3a 6c 6f 63 61 6c 75 66
00 00 25 00 00 00 24 00 04 7e ff ff ff 80 2a 00 08 01 23 45 67 89 ab cd ef
00 08 00 14 51 2a e1 88 11 4c ca 34 14 60 75 31 a1 9e 33 9f 9a 7c 18 89
80 28 00 04 7b 33 e1 ca";

const STUN_RESPONSE: &str = "
01 01 00 20 21 12 a4 42 79 59 dc 8c 69 0b 6b 98 4f 2b 65 aa
00 08 00 14 90 53 5c c6 a1 4b b7 18 bf 6d 78 c9 70 8e fb 30 28 de 84 1b
80 28 00 04 20 7e 3b d1";

const STUN_REQUEST_EMPTY: &str = "
00 01 00 40 21 12 a4 42 ca 9a 69 09 a4 8c 7f 68 3b cb 76 e6
00 06 00 01 3a 00 00 00 00 25 00 00 00 24 00 04 7e ff ff ff
80 2a 00 08 00 00 00 00 00 00 00 00 00 08 00 14 9c d4 d7 ba bc 80 89 82 cc e0 b1 39 5f b7 aa 63 f0 b1 38 b5
80 28 00 04 de 58 cb 51";

#[test]
fn stun_request_known_answer() {
    let mut ctx = stun_context();
    ctx.initialize(0xDEAD_BEEF, 0x0123_4567_89AB_CDEF, 0).unwrap();
    let mut out = [0u8; RTC_MAX_UDP_BUFFER_SIZE];
    let size = ctx.ice_create_request(&mut out).unwrap();
    let want = hex(STUN_REQUEST);
    assert_eq!(size, want.len());
    assert_eq!(&out[..size], &want[..]);
    // The transaction ID is the first three AVLFG outputs, big-endian.
    assert_eq!(&out[8..20], &hex("79 59 dc 8c 69 0b 6b 98 4f 2b 65 aa")[..]);
}

#[test]
fn stun_response_known_answer() {
    let mut ctx = stun_context();
    let tid = hex("79 59 dc 8c 69 0b 6b 98 4f 2b 65 aa");
    let mut out = [0u8; RTC_MAX_UDP_BUFFER_SIZE];
    let size = ctx.ice_create_response(&tid, &mut out).unwrap();
    let want = hex(STUN_RESPONSE);
    assert_eq!(size, want.len());
    assert_eq!(&out[..size], &want[..]);
}

#[test]
fn stun_request_empty_credentials() {
    let mut ctx = RtcContext::default();
    ctx.initialize(0, 0, 0).unwrap();
    let mut out = [0u8; RTC_MAX_UDP_BUFFER_SIZE];
    let size = ctx.ice_create_request(&mut out).unwrap();
    let want = hex(STUN_REQUEST_EMPTY);
    assert_eq!(size, want.len());
    assert_eq!(&out[..size], &want[..]);
}

#[test]
fn stun_request_short_buffer() {
    let mut ctx = stun_context();
    ctx.initialize(0xDEAD_BEEF, 0, 0).unwrap();
    let mut out = [0u8; 16];
    assert_eq!(ctx.ice_create_request(&mut out), Err(-5)); // AVERROR(EIO)
}

#[test]
fn stun_request_long_username() {
    // snprintf would return >= sizeof(username) (128): AVERROR(EIO).
    let mut ctx = RtcContext::default();
    ctx.ice_ufrag_remote = Some("a".repeat(127));
    ctx.initialize(0, 0, 0).unwrap();
    let mut out = [0u8; RTC_MAX_UDP_BUFFER_SIZE];
    assert_eq!(ctx.ice_create_request(&mut out), Err(-5));
}

#[test]
fn stun_response_bad_tid() {
    let mut ctx = stun_context();
    let mut out = [0u8; RTC_MAX_UDP_BUFFER_SIZE];
    assert_eq!(ctx.ice_create_response(&[0u8; 11], &mut out), Err(-22));
    assert_eq!(ctx.ice_create_response(&[0u8; 13], &mut out), Err(-22));
}

#[test]
fn ice_handle_binding_request() {
    let mut ctx = stun_context();
    // Not a binding request -> 0, no write.
    let mut not_req = vec![0u8; RTC_MAX_UDP_BUFFER_SIZE];
    not_req[0] = 0x01;
    not_req[1] = 0x01;
    assert_eq!(ctx.ice_handle_binding_request(&not_req[..20]).unwrap(), 0);

    // A binding request -> the response (same transaction ID) is written
    // into self.buf.
    let req = hex(STUN_REQUEST);
    let size = ctx.ice_handle_binding_request(&req[..20]).unwrap();
    let want = hex(STUN_RESPONSE);
    assert_eq!(size, want.len());
    assert_eq!(&ctx.buf[..size], &want[..]);
}

// ---------------------------------------------------------------------------
// Consent freshness timers
// ---------------------------------------------------------------------------

#[test]
fn consent_send_interval() {
    let mut ctx = RtcContext::default();
    ctx.initialize(0, 0, 0).unwrap();
    let mut sends = 0usize;
    let interval = RTC_ICE_CONSENT_CHECK_INTERVAL * RTC_US_PER_MS;

    // At the exact boundary the strict `>` keeps it silent.
    ctx.ice_check_and_send_consent(interval, |_| {
        sends += 1;
        Ok(())
    })
    .unwrap();
    assert_eq!(sends, 0);
    assert_eq!(ctx.last_consent_tx_time, 0);

    // One microsecond past the boundary sends and updates the timestamp.
    ctx.ice_check_and_send_consent(interval + 1, |buf| {
        sends += 1;
        assert!(ice_is_binding_request(buf));
        Ok(())
    })
    .unwrap();
    assert_eq!(sends, 1);
    assert_eq!(ctx.last_consent_tx_time, interval + 1);

    // A second call inside the interval is silent.
    ctx.ice_check_and_send_consent(interval + 2, |_| {
        sends += 1;
        Ok(())
    })
    .unwrap();
    assert_eq!(sends, 1);
}

#[test]
fn consent_send_propagates_error() {
    let mut ctx = RtcContext::default();
    ctx.initialize(0, 0, 0).unwrap();
    let interval = RTC_ICE_CONSENT_CHECK_INTERVAL * RTC_US_PER_MS;
    // Past the interval the send runs and its error propagates.
    let r = ctx.ice_check_and_send_consent(interval + 1, |_| Err(-5));
    assert_eq!(r, Err(-5));
    // The timestamp is only updated after a successful send.
    assert_eq!(ctx.last_consent_tx_time, 0);
}

#[test]
fn consent_update_and_expiry() {
    let mut ctx = RtcContext::default();
    let mut resp = vec![0u8; RTC_MAX_UDP_BUFFER_SIZE];
    resp[0] = 0x01;
    resp[1] = 0x01;
    ctx.ice_check_and_update_consent(&resp[..20], 777);
    assert_eq!(ctx.last_consent_rx_time, 777);

    // A non-response packet leaves the timestamp alone.
    let mut other = vec![0u8; RTC_MAX_UDP_BUFFER_SIZE];
    other[0] = 0x00;
    other[1] = 0x01;
    ctx.ice_check_and_update_consent(&other[..20], 999);
    assert_eq!(ctx.last_consent_rx_time, 777);

    let expired = RTC_ICE_CONSENT_EXPIRED_TIMER * RTC_US_PER_MS;
    assert_eq!(ctx.ice_check_consent(777 + expired), Ok(()));
    assert_eq!(ctx.ice_check_consent(777 + expired + 1), Err(-110)); // ETIMEDOUT
}

// ---------------------------------------------------------------------------
// SRTP key export
// ---------------------------------------------------------------------------

#[test]
fn srtp_export_keys_passive_and_active() {
    let mut ctx = RtcContext::default();
    for (i, b) in ctx.dtls_srtp_materials.iter_mut().enumerate() {
        *b = i as u8;
    }
    ctx.srtp_export_keys().unwrap();
    let send = cstr(&ctx.srtp_send_key);
    let recv = cstr(&ctx.srtp_recv_key);
    assert_eq!(
        send,
        "EBESExQVFhcYGRobHB0eHy4vMDEyMzQ1Njc4OTo7"
    );
    assert_eq!(
        recv,
        "AAECAwQFBgcICQoLDA0ODyAhIiMkJSYnKCkqKywt"
    );
    assert_eq!(RTC_SRTP_KEY_SIZE, 41);

    let mut ctx = RtcContext::default();
    for (i, b) in ctx.dtls_srtp_materials.iter_mut().enumerate() {
        *b = i as u8;
    }
    ctx.flags = RTC_DTLS_ACTIVE;
    ctx.srtp_export_keys().unwrap();
    assert_eq!(
        cstr(&ctx.srtp_send_key),
        "AAECAwQFBgcICQoLDA0ODyAhIiMkJSYnKCkqKywt"
    );
    assert_eq!(
        cstr(&ctx.srtp_recv_key),
        "EBESExQVFhcYGRobHB0eHy4vMDEyMzQ1Njc4OTo7"
    );
}

// ---------------------------------------------------------------------------
// initialize / deinit / options
// ---------------------------------------------------------------------------

#[test]
fn initialize_and_options() {
    let mut ctx = RtcContext::default();
    // RTC_OPTIONS defaults (rtc.h).
    assert_eq!(ctx.handshake_timeout, 5000);
    assert_eq!(ctx.timeout, -1);
    assert_eq!(ctx.pkt_size, 1200);
    assert_eq!(ctx.ts_buffer_size, -1);
    assert_eq!(ctx.state, RtcState::None);

    ctx.initialize(0xDEAD_BEEF, 0x0123_4567_89AB_CDEF, 42).unwrap();
    assert_eq!(ctx.state, RtcState::Init);
    assert_eq!(ctx.starttime, 42);
    assert_eq!(ctx.init_time, 42);
    assert_eq!(ctx.ice_tie_breaker, 0x0123_4567_89AB_CDEF);
    // The LFG was seeded: the first output for seed 0xDEADBEEF.
    assert_eq!(ctx.rnd.get(), 0x7959_dc8c);
}

#[test]
fn deinit_clears_heap_fields() {
    let mut ctx = RtcContext::default();
    ctx.sdp_offer = Some("offer".to_string());
    ctx.sdp_answer = Some("answer".to_string());
    ctx.resource_url = Some("url".to_string());
    ctx.ice_ufrag_remote = Some("u".to_string());
    ctx.ice_pwd_remote = Some("p".to_string());
    ctx.ice_protocol = Some("udp".to_string());
    ctx.ice_host = Some("h".to_string());
    ctx.authorization = Some("a".to_string());
    ctx.cert_file = Some("c".to_string());
    ctx.key_file = Some("k".to_string());
    ctx.dtls_fingerprint = Some("f".to_string());
    ctx.remote_fingerprint = Some("rf".to_string());
    ctx.remote_fingerprint_algo = Some("sha-256".to_string());
    ctx.deinit();
    assert!(ctx.sdp_offer.is_none());
    assert!(ctx.sdp_answer.is_none());
    assert!(ctx.resource_url.is_none());
    assert!(ctx.ice_ufrag_remote.is_none());
    assert!(ctx.ice_pwd_remote.is_none());
    assert!(ctx.ice_protocol.is_none());
    assert!(ctx.ice_host.is_none());
    assert!(ctx.authorization.is_none());
    assert!(ctx.cert_file.is_none());
    assert!(ctx.key_file.is_none());
    assert!(ctx.dtls_fingerprint.is_none());
    assert!(ctx.remote_fingerprint.is_none());
    assert!(ctx.remote_fingerprint_algo.is_none());
}

#[test]
fn constants_match_upstream() {
    assert_eq!(STUN_MAGIC_COOKIE, 0x2112_A442);
    assert_eq!(RTC_SRTP_KEY_SIZE, 41);
    assert_eq!(RTC_US_PER_MS, 1000);
}
