//! Oracle tests for the twelfth wave of `libavformat` core ports in
//! `rustmpeg-format-core`: `ip.c`, `rtmpdh.c` and `rtmpdigest.c`
//! (FFmpeg release/9.1).
//!
//! Expected values come from:
//! * a GCC-compiled C harness copying `ip.c`'s `compare_addr()` /
//!   `ff_ip_check_source_lists()` and calling the system `getaddrinfo()` with
//!   the same hints (`SOCK_DGRAM`, `AF_UNSPEC`, `0`), giving the reference
//!   filter verdicts and resolved addresses;
//! * Python big-integer arithmetic (`pow`) reproducing the GMP `bn_random()`
//!   loop and `bn_modexp()` for the deterministic DH key pairs, plus the
//!   literal `dh_is_valid_public_key()` boundary checks;
//! * Python `hmac.new(..., hashlib.sha256)` for the HMAC-SHA256 digest and
//!   hand-computed byte-sum/modulo values for `ff_rtmp_calc_digest_pos()`.
//!
//! System ffmpeg/ffprobe CLI: these three files are pure-CPU handshake/filter
//! helpers only reachable through network protocols (RTMP/RTMPE/RTMPT, UDP/RTP
//! source filters) or inside the protocol handshake; there is no offline CLI
//! input that exercises them, and network/protocol servers are out of scope.
//! The tests therefore compare the Rust ports directly against the C
//! semantics and the numeric oracle above.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::len_zero,
    clippy::similar_names,
    clippy::too_many_lines
)]

use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};

use rustmpeg_format_core::ip::{
    IPSourceFilters, ff_ip_check_source_lists, ff_ip_parse_blocks, ff_ip_parse_sources,
    ff_ip_reset_filters, ff_ip_resolve_host,
};
use rustmpeg_format_core::rtmpdh::{
    BigNum, MAX_BYTES, P1024, Q1024, ff_dh_compute_shared_secret_key, ff_dh_free,
    ff_dh_generate_public_key, ff_dh_generate_public_key_with_random, ff_dh_init,
    ff_dh_write_public_key,
};
use rustmpeg_format_core::rtmpdigest::{ff_rtmp_calc_digest, ff_rtmp_calc_digest_pos};
use rustmpeg_util::error::averror;

// ===========================================================================
// helpers
// ===========================================================================

fn hex_bytes(s: &str) -> Vec<u8> {
    let clean: String = s.chars().filter(|c| !c.is_whitespace()).collect();
    assert_eq!(clean.len() % 2, 0);
    (0..clean.len() / 2)
        .map(|i| u8::from_str_radix(&clean[i * 2..i * 2 + 2], 16).unwrap())
        .collect()
}

fn hex_str(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        use std::fmt::Write;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

fn v4(a: u8, b: u8, c: u8, d: u8, port: u16) -> SocketAddr {
    SocketAddr::new(IpAddr::V4(Ipv4Addr::new(a, b, c, d)), port)
}

fn v6(addr: Ipv6Addr, port: u16) -> SocketAddr {
    SocketAddr::new(IpAddr::V6(addr), port)
}

fn is_loopback(addr: &SocketAddr) -> bool {
    addr.ip().is_loopback()
}

/// LCG used as the deterministic `av_get_random_seed()` replay callback.
fn lcg(seed: u32) -> impl FnMut() -> u32 {
    let mut state = seed;
    move || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        state
    }
}

// ===========================================================================
// ip.c
// ===========================================================================

#[test]
fn ip_check_source_lists_matrix_matches_c() {
    let a = v4(192, 0, 2, 1, 1234);
    let a_other_port = v4(192, 0, 2, 1, 9999);
    let c = v4(198, 51, 100, 7, 0);
    let v6a = v6("2001:db8::1".parse().unwrap(), 0);
    let v6b = v6("2001:db8::2".parse().unwrap(), 0);

    // Empty filter: 0 = process.
    let empty = IPSourceFilters::default();
    assert_eq!(ff_ip_check_source_lists(&a, &empty), 0);
    assert_eq!(ff_ip_check_source_lists(&v6a, &empty), 0);

    // Include list only: match -> 0, non-match (including other family) -> 1.
    let include_only = IPSourceFilters {
        nb_include_addrs: 2,
        nb_exclude_addrs: 0,
        include_addrs: vec![c, a],
        exclude_addrs: vec![],
    };
    assert_eq!(ff_ip_check_source_lists(&a, &include_only), 0);
    assert_eq!(ff_ip_check_source_lists(&a_other_port, &include_only), 0);
    assert_eq!(ff_ip_check_source_lists(&c, &include_only), 0);
    assert_eq!(ff_ip_check_source_lists(&v6a, &include_only), 1);
    assert_eq!(ff_ip_check_source_lists(&v6b, &include_only), 1);

    // Exclude list only: match -> 1, non-match -> 0.
    let exclude_only = IPSourceFilters {
        nb_include_addrs: 0,
        nb_exclude_addrs: 2,
        include_addrs: vec![],
        exclude_addrs: vec![v6b, a],
    };
    assert_eq!(ff_ip_check_source_lists(&a, &exclude_only), 1);
    assert_eq!(ff_ip_check_source_lists(&a_other_port, &exclude_only), 1);
    assert_eq!(ff_ip_check_source_lists(&c, &exclude_only), 0);
    assert_eq!(ff_ip_check_source_lists(&v6a, &exclude_only), 0);
    assert_eq!(ff_ip_check_source_lists(&v6b, &exclude_only), 1);

    // Both lists: exclude is checked first; a non-excluded include match is
    // accepted; anything else is dropped.
    let both = IPSourceFilters {
        nb_include_addrs: 2,
        nb_exclude_addrs: 1,
        include_addrs: vec![a, c],
        exclude_addrs: vec![a],
    };
    assert_eq!(ff_ip_check_source_lists(&a, &both), 1);
    assert_eq!(ff_ip_check_source_lists(&a_other_port, &both), 1);
    assert_eq!(ff_ip_check_source_lists(&c, &both), 0);
    assert_eq!(ff_ip_check_source_lists(&v6a, &both), 1);

    // Only the C counter limits the loop: entries past nb_* are ignored.
    let count_limited = IPSourceFilters {
        nb_include_addrs: 1,
        nb_exclude_addrs: 0,
        include_addrs: vec![a, c],
        exclude_addrs: vec![],
    };
    assert_eq!(ff_ip_check_source_lists(&a, &count_limited), 0);
    assert_eq!(ff_ip_check_source_lists(&c, &count_limited), 1);

    // Negative counts are non-zero (true) in C: the loops iterate zero times
    // but a non-zero include count still makes the function return 1.
    let negative = IPSourceFilters {
        nb_include_addrs: -1,
        nb_exclude_addrs: -1,
        include_addrs: vec![a],
        exclude_addrs: vec![a],
    };
    assert_eq!(ff_ip_check_source_lists(&a, &negative), 1);
    let negative_exclude_only = IPSourceFilters {
        nb_include_addrs: 0,
        nb_exclude_addrs: -1,
        include_addrs: vec![],
        exclude_addrs: vec![a],
    };
    assert_eq!(ff_ip_check_source_lists(&a, &negative_exclude_only), 0);
}

#[test]
fn ip_resolve_host_numeric_and_null_node() {
    // Numeric IPv4/IPv6 addresses resolve deterministically.
    assert_eq!(
        ff_ip_resolve_host(Some("192.0.2.1"), 0, 2, 0, 0),
        Some(vec![v4(192, 0, 2, 1, 0)])
    );
    assert_eq!(
        ff_ip_resolve_host(Some("2001:db8::1"), 0, 2, 0, 0),
        Some(vec![v6("2001:db8::1".parse().unwrap(), 0)])
    );

    // port > 0 -> decimal service; port <= 0 -> service "0".
    assert_eq!(
        ff_ip_resolve_host(Some("192.0.2.1"), 8080, 2, 0, 0),
        Some(vec![v4(192, 0, 2, 1, 8080)])
    );
    assert_eq!(
        ff_ip_resolve_host(Some("192.0.2.1"), -1, 2, 0, 0),
        Some(vec![v4(192, 0, 2, 1, 0)])
    );

    // NULL, empty and '?'-prefixed hostnames all set node = NULL in C and
    // resolve to the loopback addresses (C harness on this host: ::1 then
    // 127.0.0.1). The exact ordering is OS-resolver dependent, so check the
    // family-independent property and that all three forms agree.
    let null_node = ff_ip_resolve_host(None, 0, 2, 0, 0).unwrap();
    let empty_node = ff_ip_resolve_host(Some(""), 0, 2, 0, 0).unwrap();
    let question_node = ff_ip_resolve_host(Some("?ignored"), 0, 2, 0, 0).unwrap();
    assert!(is_loopback(&null_node[0]));
    assert!(null_node.iter().all(is_loopback));
    assert_eq!(null_node, empty_node);
    assert_eq!(null_node, question_node);

    // Unresolvable hostname -> NULL (None).
    assert_eq!(ff_ip_resolve_host(Some(":::"), 0, 2, 0, 0), None);
}

#[test]
fn ip_parse_sources_blocks_append_and_reset() {
    let mut f = IPSourceFilters::default();

    // Two comma-separated IPv4 addresses.
    assert_eq!(ff_ip_parse_sources("192.0.2.1,198.51.100.7", &mut f), 0);
    assert_eq!(f.nb_include_addrs, 2);
    assert_eq!(f.nb_exclude_addrs, 0);
    assert_eq!(
        f.include_addrs,
        vec![v4(192, 0, 2, 1, 0), v4(198, 51, 100, 7, 0)]
    );

    // Appends to the existing list; whitespace is skipped by av_get_token.
    assert_eq!(ff_ip_parse_sources("  2001:db8::1  ", &mut f), 0);
    assert_eq!(f.nb_include_addrs, 3);
    assert_eq!(
        f.include_addrs[2],
        v6("2001:db8::1".parse().unwrap(), 0)
    );

    // Single quotes are stripped by av_get_token.
    assert_eq!(ff_ip_parse_sources("'192.0.2.9'", &mut f), 0);
    assert_eq!(f.nb_include_addrs, 4);
    assert_eq!(f.include_addrs[3], v4(192, 0, 2, 9, 0));

    // Trailing comma does not add an extra (empty) token.
    let mut g = IPSourceFilters::default();
    assert_eq!(ff_ip_parse_sources("192.0.2.1,", &mut g), 0);
    assert_eq!(g.nb_include_addrs, 1);
    assert_eq!(g.include_addrs, vec![v4(192, 0, 2, 1, 0)]);

    // An empty token between commas resolves through node = NULL.
    let mut h = IPSourceFilters::default();
    assert_eq!(ff_ip_parse_sources("192.0.2.1,,198.51.100.7", &mut h), 0);
    assert_eq!(h.nb_include_addrs, 3);
    assert_eq!(h.include_addrs[0], v4(192, 0, 2, 1, 0));
    assert!(is_loopback(&h.include_addrs[1]));
    assert_eq!(h.include_addrs[2], v4(198, 51, 100, 7, 0));

    // Reset clears both lists and counters.
    ff_ip_reset_filters(&mut f);
    assert_eq!(f.nb_include_addrs, 0);
    assert_eq!(f.nb_exclude_addrs, 0);
    assert_eq!(f.include_addrs.len(), 0);
    assert_eq!(f.exclude_addrs.len(), 0);
    assert_eq!(f, IPSourceFilters::default());

    // Parsing blocks into a fresh filter fills the exclude list.
    let mut b = IPSourceFilters::default();
    assert_eq!(ff_ip_parse_blocks("198.51.100.7,2001:db8::2", &mut b), 0);
    assert_eq!(b.nb_include_addrs, 0);
    assert_eq!(b.nb_exclude_addrs, 2);
    assert_eq!(
        b.exclude_addrs,
        vec![
            v4(198, 51, 100, 7, 0),
            v6("2001:db8::2".parse().unwrap(), 0)
        ]
    );
    assert_eq!(ff_ip_check_source_lists(&v4(198, 51, 100, 7, 123), &b), 1);
    assert_eq!(ff_ip_check_source_lists(&v4(192, 0, 2, 1, 0), &b), 0);

    // Reset also clears blocks.
    ff_ip_reset_filters(&mut b);
    assert_eq!(b.nb_exclude_addrs, 0);
    assert_eq!(b.exclude_addrs.len(), 0);
}

#[test]
fn ip_parse_error_paths_keep_partial_results() {
    // Unresolvable token -> AVERROR(EINVAL) and nothing appended.
    let mut f = IPSourceFilters::default();
    assert_eq!(ff_ip_parse_sources(":::", &mut f), averror(22));
    assert_eq!(f.nb_include_addrs, 0);
    assert_eq!(f.include_addrs.len(), 0);

    // A failing later token returns EINVAL but keeps the earlier address
    // (C appends each token as it goes).
    let mut g = IPSourceFilters::default();
    assert_eq!(ff_ip_parse_sources("192.0.2.5,:::", &mut g), averror(22));
    assert_eq!(g.nb_include_addrs, 1);
    assert_eq!(g.include_addrs, vec![v4(192, 0, 2, 5, 0)]);

    // Parsing a block list when an include list already exists returns EINVAL
    // and still appends the block address.
    let mut h = IPSourceFilters::default();
    assert_eq!(ff_ip_parse_sources("192.0.2.1", &mut h), 0);
    assert_eq!(ff_ip_parse_blocks("198.51.100.7", &mut h), averror(22));
    assert_eq!(h.nb_include_addrs, 1);
    assert_eq!(h.nb_exclude_addrs, 1);
    assert_eq!(h.include_addrs, vec![v4(192, 0, 2, 1, 0)]);
    assert_eq!(h.exclude_addrs, vec![v4(198, 51, 100, 7, 0)]);
    // Both lists present: excludes are checked first, includes still apply.
    assert_eq!(ff_ip_check_source_lists(&v4(192, 0, 2, 1, 0), &h), 0);
    assert_eq!(ff_ip_check_source_lists(&v4(198, 51, 100, 7, 0), &h), 1);
    assert_eq!(ff_ip_check_source_lists(&v4(203, 0, 113, 9, 0), &h), 1);

    // Conversely, parsing sources when a block list exists also fails with
    // EINVAL and still appends the source address.
    let mut k = IPSourceFilters::default();
    assert_eq!(ff_ip_parse_blocks("198.51.100.7", &mut k), 0);
    assert_eq!(ff_ip_parse_sources("192.0.2.1", &mut k), averror(22));
    assert_eq!(k.nb_include_addrs, 1);
    assert_eq!(k.nb_exclude_addrs, 1);
}

// ===========================================================================
// rtmpdigest.c
// ===========================================================================

#[test]
fn rtmp_calc_digest_hmac_sha256_vectors() {
    let handshake: Vec<u8> = (0..1536).map(|i| ((i * 7 + 3) & 0xff) as u8).collect();
    let key16: Vec<u8> = (0..16).map(|i| i as u8).collect();
    let key32: Vec<u8> = (0..32).map(|i| i as u8).collect();

    let mut dst = [0u8; 32];

    // gap <= 0 hashes src[..len].
    assert_eq!(
        ff_rtmp_calc_digest(&handshake, 1536, 0, &key16, 16, &mut dst),
        0
    );
    assert_eq!(
        hex_str(&dst),
        "1728822509fd562c01ec7fd795e10c5174890a03fecb36c57c1f2fbdbfd9f625"
    );

    // gap = -1 follows the same `gap <= 0` branch.
    let mut dst_neg = [0u8; 32];
    assert_eq!(
        ff_rtmp_calc_digest(&handshake, 1536, -1, &key16, 16, &mut dst_neg),
        0
    );
    assert_eq!(dst_neg, dst);

    // gap = 768 skips the 32-byte digest field:
    // HMAC(key, src[..768] || src[800..1536]).
    let mut dst_gap = [0u8; 32];
    assert_eq!(
        ff_rtmp_calc_digest(&handshake, 1536, 768, &key16, 16, &mut dst_gap),
        0
    );
    assert_eq!(
        hex_str(&dst_gap),
        "985846ea0c2d936447e0c4b021a5535dbe27f5c5acff399f4bdef73e3692878d"
    );
    // Verify the skipped range is exactly 32 bytes by running HMAC on the
    // concatenation through a gap=0 call.
    let mut joined = handshake[..768].to_vec();
    joined.extend_from_slice(&handshake[800..1536]);
    let mut dst_join = [0u8; 32];
    assert_eq!(
        ff_rtmp_calc_digest(&joined, joined.len() as i32, 0, &key16, 16, &mut dst_join),
        0
    );
    assert_eq!(dst_join, dst_gap);

    // 32-byte key.
    let mut dst32 = [0u8; 32];
    assert_eq!(
        ff_rtmp_calc_digest(&handshake, 1536, 0, &key32, 32, &mut dst32),
        0
    );
    assert_eq!(
        hex_str(&dst32),
        "158ef21fa579deba9db7f907911f448e5f28d25180ed70732de4288bfaf87f41"
    );

    // Short input, len < src.len().
    let short = hex_bytes("00112233445566778899aabbccddeeff");
    let mut dst_short = [0u8; 32];
    assert_eq!(
        ff_rtmp_calc_digest(&short, 10, 0, b"key", 3, &mut dst_short),
        0
    );
    assert_eq!(
        hex_str(&dst_short),
        "8387f6ff020d34dd0ee5190cdc9d0ede8c5c7dda4bdfba24961efce011c29307"
    );

    // gap > 0 with a non-zero offset.
    let src80: Vec<u8> = (0..80).collect();
    let mut dst_gap2 = [0u8; 32];
    assert_eq!(
        ff_rtmp_calc_digest(&src80, 80, 8, b"secret", 6, &mut dst_gap2),
        0
    );
    assert_eq!(
        hex_str(&dst_gap2),
        "a523f55ccbd0c14f498ac10732d8d133fe6e34fb72b8f38a570d4ecd3ffd2eb5"
    );

    // A too-short destination is ignored by C (av_hmac_final returns EINVAL,
    // the return value is not checked) and is left untouched.
    let mut small = [0xaau8; 16];
    assert_eq!(
        ff_rtmp_calc_digest(&short, 10, 0, b"key", 3, &mut small),
        0
    );
    assert_eq!(small, [0xaau8; 16]);
}

#[test]
fn rtmp_calc_digest_pos_matches_c() {
    let buf: Vec<u8> = vec![0, 1, 2, 3, 4, 5, 6, 7, 250, 251, 252, 253, 254, 255];

    // Exact results of `sum(buf[off..off+4]) % mod_val + add_val`.
    assert_eq!(ff_rtmp_calc_digest_pos(&buf, 0, 632, 8), 14);
    assert_eq!(ff_rtmp_calc_digest_pos(&buf, 4, 632, 8), 30);
    assert_eq!(ff_rtmp_calc_digest_pos(&buf, 8, 632, 8), 382);
    assert_eq!(ff_rtmp_calc_digest_pos(&buf, 0, 7, 0), 6);
    assert_eq!(ff_rtmp_calc_digest_pos(&buf, 8, 7, 10), 15);

    // The RTMP handshake offsets: for a zeroed 1536-byte buffer every byte
    // sum is 0, so the position is just add_val.
    let zeros = vec![0u8; 1536];
    assert_eq!(ff_rtmp_calc_digest_pos(&zeros, 768, 632, 8), 8);
    assert_eq!(ff_rtmp_calc_digest_pos(&zeros, 1532, 632, 772), 772);

    // Out-of-range bytes read as 0 (C would read past the caller buffer).
    // off 12: buf[12] = 254, buf[13] = 255, then two out-of-range zeros:
    // sum 509 -> 509 + 8 = 517.
    assert_eq!(ff_rtmp_calc_digest_pos(&buf, 12, 632, 8), 517);
    // off 14: all four bytes are past the end -> sum 0 -> 8.
    assert_eq!(ff_rtmp_calc_digest_pos(&buf, 14, 632, 8), 8);
    assert_eq!(ff_rtmp_calc_digest_pos(&[1, 2], 0, 632, 8), 11);

    // mod_val == 0 is UB (SIGFPE) in C; the port returns 0.
    assert_eq!(ff_rtmp_calc_digest_pos(&buf, 0, 0, 8), 0);
}

// ===========================================================================
// rtmpdh.c
// ===========================================================================

const ALICE_PRIV: &str = "00432777cd305e6a25dbfac14b5c952c84de0e9be2aa733eea0f8185f2d08520a63075ff81cf8b52207db28967549a54436c41a334003aa6b20611cd6eda88c84b8f9587e27c553a995e635154b5447c7308d5ab76b6ef0e7f56ab15f10d0170cc9aa60f75ea5c22995d2d198d9333a41e7feab3abec3076ce426d5ddb768f18";
const ALICE_PUB: &str = "40e438874899a2eef7e1d3c5ce90e4d0d52c158f7a7fd23d20b8d72155571dc3f8e9dc81fe5c77f2796fcf898c297b9ebf9bcf0c4f0da5d72c313ceada0319376075bbdac880dbee2d3c1357ca2277404d33a4ec7e939740cc9c98e495fe9a195d194dd1d8fd74e7f81310e13f0533397dc5e5620aaad68abe9a4ba9f531eaf5";
const BOB_PRIV: &str = "0049e58fa29d95a2e4e018998c8e2924088f623363d241f6856a50dd44a21c981ae6f717c1dba98a289d8b61ae70ad4ce9a0083baa99e05e1ed2cc25ba170f405cee399f80043a7221115729560bb674170d6f439ffd4bc6aed2b06d4a1256e8caa5cd279f66e85a06069bf1676fe49c656fb74bcc76242e39571db5c25e9390";
const BOB_PUB: &str = "d663f85767f0608e8097e0189acbcc39a7caf72808066d0342102738f2cc0cef171bbab3f741b9d3a987b86d2b49784c6aa007fec3b3972e0bce5ee10567f5b6324f17272870afb2c602d96b7f6f78256a497a825efc32f708df6e3514a94001e799ecf46dc1f53c80b9c5b9a240010fd0912cda66e1cf904308b98531e53d89";
const SHARED: &str = "624bf2cdf0f3a1ce0732a59ec0986c8aa5693d7724934da7788d91b77ff8241212bf29390bf287263858d82ac4c13c93c7b78d1da97de5c33d2622d19c1e982b83986b116ce462d8129eca7b2b38755fcb567973a0a42f6a26f7179a1a771274b093d72c56df4639730cb9d8b854a399ccf61b32e3063727cef9d320aff8432d";

#[test]
fn rtmpdh_constants_init_free_and_write() {
    assert_eq!(MAX_BYTES, 18000);
    assert_eq!(P1024.len(), 256);
    assert_eq!(Q1024.len(), 256);

    let p = BigNum::from_hex(P1024).unwrap();
    let q = BigNum::from_hex(Q1024).unwrap();
    assert_eq!(p.bit_len(), 1024);
    assert_eq!(q.bit_len(), 1023);
    assert_eq!(p.to_hex(), P1024);
    assert_eq!(q.to_hex(), Q1024);
    assert_eq!(p.num_bytes(), 128);
    assert_eq!(q.num_bytes(), 128);
    assert_eq!(p.to_bytes_be().len(), 128);
    assert_eq!(BigNum::from_bytes_be(&p.to_bytes_be()), p);

    // Init sets p = P1024, g = 2, leaves pub/priv NULL and stores length.
    let mut dh = ff_dh_init(1024).unwrap();
    assert_eq!(dh.length, 1024);
    assert_eq!(dh.p.as_ref(), Some(&p));
    assert_eq!(dh.g, Some(BigNum::from_u64(2)));
    assert_eq!(dh.pub_key, None);
    assert_eq!(dh.priv_key, None);

    // Other key_len values are only stored, never validated.
    for key_len in [0, -5, 4096] {
        let d = ff_dh_init(key_len).unwrap();
        assert_eq!(d.length, key_len);
    }

    // Writing before generation fails with EINVAL and leaves the buffer
    // untouched (C returns before memset).
    let mut buf = [0x55u8; 128];
    assert_eq!(ff_dh_write_public_key(&dh, &mut buf), averror(22));
    assert_eq!(buf, [0x55u8; 128]);

    // Writing with an exact-size buffer after setting a public key.
    dh.pub_key = Some(BigNum::from_hex(ALICE_PUB).unwrap());
    let mut out = [0xaau8; 128];
    assert_eq!(ff_dh_write_public_key(&dh, &mut out), 0);
    assert_eq!(hex_str(&out), ALICE_PUB);

    // Larger buffer is zero-padded on the left.
    let mut out130 = [0xaau8; 130];
    assert_eq!(ff_dh_write_public_key(&dh, &mut out130), 0);
    assert_eq!(&out130[..2], &[0u8, 0u8]);
    assert_eq!(hex_str(&out130[2..]), ALICE_PUB);

    // Too-small buffer fails with EINVAL and leaves the buffer untouched.
    let mut small = [0xaau8; 127];
    assert_eq!(ff_dh_write_public_key(&dh, &mut small), averror(22));
    assert_eq!(small, [0xaau8; 127]);

    // Free sets the Option to None.
    let mut dh_opt = Some(dh);
    ff_dh_free(&mut dh_opt);
    assert!(dh_opt.is_none());
    ff_dh_free(&mut dh_opt); // freeing NULL is a no-op
    assert!(dh_opt.is_none());
}

#[test]
fn rtmpdh_deterministic_generation_and_exchange() {
    let mut alice = ff_dh_init(1024).unwrap();
    let mut alice_rng = lcg(0x1234_5678);
    assert_eq!(
        ff_dh_generate_public_key_with_random(&mut alice, &mut alice_rng),
        0
    );
    assert_eq!(
        alice.priv_key.as_ref().unwrap(),
        &BigNum::from_hex(ALICE_PRIV).unwrap()
    );
    assert_eq!(
        alice.pub_key.as_ref().unwrap(),
        &BigNum::from_hex(ALICE_PUB).unwrap()
    );

    let mut bob = ff_dh_init(1024).unwrap();
    let mut bob_rng = lcg(0x9abc_def0);
    assert_eq!(
        ff_dh_generate_public_key_with_random(&mut bob, &mut bob_rng),
        0
    );
    assert_eq!(
        bob.priv_key.as_ref().unwrap(),
        &BigNum::from_hex(BOB_PRIV).unwrap()
    );
    assert_eq!(
        bob.pub_key.as_ref().unwrap(),
        &BigNum::from_hex(BOB_PUB).unwrap()
    );

    // Both sides derive the same 128-byte shared secret.
    let bob_pub = hex_bytes(BOB_PUB);
    let alice_pub = hex_bytes(ALICE_PUB);
    let mut secret_a = [0u8; 128];
    assert_eq!(
        ff_dh_compute_shared_secret_key(&alice, &bob_pub, &mut secret_a),
        128
    );
    assert_eq!(hex_str(&secret_a), SHARED);

    let mut secret_b = [0u8; 128];
    assert_eq!(
        ff_dh_compute_shared_secret_key(&bob, &alice_pub, &mut secret_b),
        128
    );
    assert_eq!(secret_b, secret_a);
}

#[test]
fn rtmpdh_public_key_validation_traps() {
    let mut dh = ff_dh_init(1024).unwrap();
    let mut rng = lcg(0x1234_5678);
    assert_eq!(
        ff_dh_generate_public_key_with_random(&mut dh, &mut rng),
        0
    );

    let bob_pub = hex_bytes(BOB_PUB);
    let mut secret = [0u8; 128];

    // y == 1 is rejected.
    let mut one = [0u8; 128];
    one[127] = 1;
    assert_eq!(
        ff_dh_compute_shared_secret_key(&dh, &one, &mut secret),
        averror(22)
    );

    // y == p - 1 is rejected (the code actually computes p - 1 despite the
    // "bn = p - 2" comment).
    let mut p_minus_1_hex = P1024.to_string();
    p_minus_1_hex.pop();
    p_minus_1_hex.push('E');
    let p_minus_1 = BigNum::from_hex(&p_minus_1_hex).unwrap().to_bytes_be();
    assert_eq!(p_minus_1.len(), 128);
    assert_eq!(
        ff_dh_compute_shared_secret_key(&dh, &p_minus_1, &mut secret),
        averror(22)
    );

    // y == 0 (empty input and 128 zero bytes) is rejected: 0^Q mod P = 0.
    assert_eq!(
        ff_dh_compute_shared_secret_key(&dh, &[], &mut secret),
        averror(22)
    );
    assert_eq!(
        ff_dh_compute_shared_secret_key(&dh, &[0u8; 128], &mut secret),
        averror(22)
    );

    // y == p is rejected: p^Q mod P = 0.
    let p_bytes = BigNum::from_hex(P1024).unwrap().to_bytes_be();
    assert_eq!(
        ff_dh_compute_shared_secret_key(&dh, &p_bytes, &mut secret),
        averror(22)
    );

    // A valid subgroup member works.
    assert_eq!(
        ff_dh_compute_shared_secret_key(&dh, &bob_pub, &mut secret),
        128
    );
    assert_eq!(hex_str(&secret), SHARED);

    // The secret length is the requested buffer length; a zero-length buffer
    // still returns 0 (success) like the C `secret_key_len` argument.
    assert_eq!(
        ff_dh_compute_shared_secret_key(&dh, &bob_pub, &mut []),
        0
    );
}

#[test]
fn rtmpdh_system_random_generation() {
    let mut dh = ff_dh_init(1024).unwrap();
    assert_eq!(ff_dh_generate_public_key(&mut dh), 0);
    assert!(dh.priv_key.is_some());
    assert!(dh.pub_key.is_some());

    let mut pub_key = [0u8; 128];
    assert_eq!(ff_dh_write_public_key(&dh, &mut pub_key), 0);
    // P1024 is 1024 bits; a valid public key has at most 128 bytes.
    assert_ne!(pub_key, [0u8; 128]);

    let mut secret = [0u8; 128];
    assert_eq!(
        ff_dh_compute_shared_secret_key(&dh, &pub_key, &mut secret),
        128
    );
}
