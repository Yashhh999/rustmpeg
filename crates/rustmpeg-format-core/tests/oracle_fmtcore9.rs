//! Oracle tests for the ninth wave of `libavformat` core ports in
//! `rustmpeg-format-core`: `httpcookie.c`, `evc.c` and `hlsplaylist.c`
//! (FFmpeg release/9.1).
//!
//! Expected values come from:
//! * the unmodified release/9.1 C source outputs and upstream test data:
//!   - `httpcookie.c`: the exact output of upstream `libavformat/tests/httpcookie.c`
//!     (as recorded in `tests/ref/fate/httpcookie`) plus the C edge cases;
//!     and the `Cookie:` request header sent by the installed FFmpeg 9.1 CLI
//!     with `-cookies` to a loopback HTTP server;
//!   - `evc.c`: the output of the unmodified `libavformat/evc.c` (release/9.1)
//!     compiled with gcc against minimal libavutil/libavcodec stubs, for the
//!     exact `evcC` records listed below;
//!   - `hlsplaylist.c`: the C format strings, and the `#EXTM3U` playlists
//!     written by the installed FFmpeg 9.1 `hls` muxer for the same segments.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::format_collect,
    clippy::format_push_string,
    clippy::inconsistent_digit_grouping,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::unreadable_literal
)]

use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::PathBuf;
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_RAWVIDEO;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::aviobuf::{avio_close_dyn_buf, avio_open_dyn_buf};
use rustmpeg_format_core::context::AVStream;
use rustmpeg_format_core::evc::{
    EVC_APS_NUT, EVC_IDR_NUT, EVC_MAX_SPS_COUNT, EVC_NALU_HEADER_SIZE, EVC_NALU_LENGTH_PREFIX_SIZE,
    EVC_NOIDR_NUT, EVC_PPS_NUT, EVC_SEI_NUT, EVC_SPS_NUT, EVC_UNSPEC_NUT62,
    EVCDecoderConfigurationRecord, evc_get_nalu_type, evc_read_nal_unit_length,
    evcc_array_add_nal_unit, evcc_close, evcc_init, evcc_write, ff_isom_write_evcc,
};
use rustmpeg_format_core::hlsplaylist::{
    PLAYLIST_TYPE_EVENT, PLAYLIST_TYPE_NONE, PLAYLIST_TYPE_VOD, ff_hls_write_audio_rendition,
    ff_hls_write_end_list, ff_hls_write_file_entry, ff_hls_write_init_file,
    ff_hls_write_playlist_header, ff_hls_write_playlist_version, ff_hls_write_stream_info,
    ff_hls_write_subtitle_rendition,
};
use rustmpeg_format_core::httpcookie::{
    ff_http_bind_cookies_to_host, ff_http_cookie_domain, ff_http_cookie_expiry,
    ff_http_cookie_expiry_at, ff_http_host_is_ip_literal, ff_http_parse_date,
    ff_http_parse_set_cookie,
};
use rustmpeg_util::error::{AVERROR_INVALIDDATA, averror};
use rustmpeg_util::opt::{
    AVDictionary, AVDictionaryEntry, av_dict_get, av_dict_iterate, av_dict_set,
};
use rustmpeg_util::parseutils::{Tm, av_timegm};

// ===========================================================================
// helpers
// ===========================================================================

/// Locate a system tool, skipping this workspace's own CLI shims.
fn system_tool(name: &str) -> Option<PathBuf> {
    let exe = if cfg!(windows) {
        format!("{name}.exe")
    } else {
        name.to_string()
    };
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        let cand = dir.join(&exe);
        if !cand.is_file() {
            continue;
        }
        let Ok(out) = Command::new(&cand).arg("-version").output() else {
            continue;
        };
        let text = String::from_utf8_lossy(&out.stdout);
        if text.contains(&format!("{name} version")) && !text.contains("rustmpeg") {
            return Some(cand);
        }
    }
    None
}

fn temp_dir(name: &str) -> PathBuf {
    let dir =
        std::env::temp_dir().join(format!("rustmpeg_fmtcore9_{}_{}", name, std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn hex_bytes(s: &str) -> Vec<u8> {
    let compact: String = s.chars().filter(|c| !c.is_whitespace()).collect();
    (0..compact.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&compact[i..i + 2], 16).unwrap())
        .collect()
}

fn hex_of(data: &[u8]) -> String {
    data.iter().map(|b| format!("{b:02x}")).collect()
}

/// `Exp-Golomb` code for the unsigned value `v` (test bit writer).
fn ue(v: u32) -> String {
    let code = v + 1;
    let b = format!("{code:b}");
    format!("{}{}", "0".repeat(b.len() - 1), b)
}

fn bits_to_bytes(bits: &str) -> Vec<u8> {
    let mut bits = bits.to_string();
    while bits.len() % 8 != 0 {
        bits.push('0');
    }
    (0..bits.len())
        .step_by(8)
        .map(|i| u8::from_str_radix(&bits[i..i + 8], 2).unwrap())
        .collect()
}

fn sps_nal(
    sps_id: u32,
    profile: u8,
    level: u8,
    toolset_h: u32,
    toolset_l: u32,
    chroma: u32,
    width: u32,
    height: u32,
    bd_luma: u32,
    bd_chroma: u32,
) -> Vec<u8> {
    let bits = format!(
        "{}{:08b}{:08b}{:032b}{:032b}{}{}{}{}{}",
        ue(sps_id),
        profile,
        level,
        toolset_h,
        toolset_l,
        ue(chroma),
        ue(width),
        ue(height),
        ue(bd_luma),
        ue(bd_chroma)
    );
    let mut nal = vec![(EVC_SPS_NUT as u8 + 1) << 1, 0];
    nal.extend_from_slice(&bits_to_bytes(&bits));
    nal
}

fn nal_unit(nal_type: i32, payload: &[u8]) -> Vec<u8> {
    let mut nal = vec![(nal_type as u8 + 1) << 1, 0];
    nal.extend_from_slice(payload);
    nal
}

fn length_prefix(nals: &[Vec<u8>]) -> Vec<u8> {
    let mut out = Vec::new();
    for n in nals {
        out.extend_from_slice(&(n.len() as u32).to_be_bytes());
        out.extend_from_slice(n);
    }
    out
}

/// The SPS used by the C harness vectors:
/// id=0, profile=1, level=2, toolset=0x11223344/0x55667788, chroma=1,
/// 1280x720, bit depths 2/2.
fn test_sps() -> Vec<u8> {
    sps_nal(0, 1, 2, 0x1122_3344, 0x5566_7788, 1, 1280, 720, 2, 2)
}

// ===========================================================================
// httpcookie.c
// ===========================================================================

#[test]
fn httpcookie_matches_fate_ref() {
    // Upstream libavformat/tests/httpcookie.c + tests/ref/fate/httpcookie.
    let cookies: [&str; 22] = [
        "sid=secret",
        "sid= secret ; Path= /a ; Domain= .example.com",
        "domain=localhost",
        "path=secret; Domain=example.com; Path=/",
        "sid=secret; =domain=example.com",
        "sid=secret; Path=abc",
        "sid=secret; Path=/a; Path=\"/\"",
        "sid=secret; Secure; HttpOnly",
        "sid=secret; Max-Age=0; Expires=Wed, 09 Jun 2100 10:18:14 GMT",
        "sid=secret; Max-Age=-1",
        "sid=secret; Max-Age=0; Max-Age=bad",
        "sid=secret; Expires=Sunday, 06-Nov-1994 08:49:37 GMT; Expires=bad",
        "sid=secret; Domain=example.com; Domain=",
        "sid=secret; Max-Age=-; Expires=Wed, 09 Jun 2100 10:18:14 GMT",
        "sid=secret; Max-Age=1x; Expires=Sunday, 06-Nov-1994 08:49:37 GMT",
        "sid=sec\tret",
        "sid=sec\rret",
        "si\u{7f}d=secret",
        "sid",
        "=secret",
        "; sid=secret",
        "",
    ];
    let expected_cookies: [&str; 22] = [
        "0: [sid]=[secret] domain=- expiry=0",
        "1: [sid]=[secret] [Path]=[/a] [Domain]=[.example.com] domain=example.com expiry=0",
        "2: [domain]=[localhost] domain=- expiry=0",
        "3: [path]=[secret] [Domain]=[example.com] [Path]=[/] domain=example.com expiry=0",
        "4: [sid]=[secret] domain=- expiry=0",
        "5: [sid]=[secret] [Path]=[abc] domain=- expiry=0",
        "6: [sid]=[secret] [Path]=[\"/\"] domain=- expiry=0",
        "7: [sid]=[secret] [Secure]=[] [HttpOnly]=[] domain=- expiry=0",
        "8: [sid]=[secret] [Max-Age]=[0] [Expires]=[Wed, 09 Jun 2100 10:18:14 GMT] domain=- expiry=1",
        "9: [sid]=[secret] [Max-Age]=[-1] domain=- expiry=1",
        "10: [sid]=[secret] [Max-Age]=[0] domain=- expiry=1",
        "11: [sid]=[secret] [Expires]=[Sunday, 06-Nov-1994 08:49:37 GMT] domain=- expiry=784111777",
        "12: [sid]=[secret] [Domain]=[example.com] domain=example.com expiry=0",
        "13: [sid]=[secret] [Expires]=[Wed, 09 Jun 2100 10:18:14 GMT] domain=- expiry=2147483647",
        "14: [sid]=[secret] [Expires]=[Sunday, 06-Nov-1994 08:49:37 GMT] domain=- expiry=784111777",
        "15: [sid]=[sec\tret] domain=- expiry=0",
        "16: no cookie",
        "17: no cookie",
        "18: no cookie",
        "19: no cookie",
        "20: no cookie",
        "21: no cookie",
    ];

    for (i, cookie) in cookies.iter().enumerate() {
        let mut pair: Option<AVDictionary> = None;
        let mut attributes: Option<AVDictionary> = None;
        let ret = ff_http_parse_set_cookie(cookie, &mut pair, &mut attributes);
        let mut line = format!("{i}:");
        if ret < 0 {
            line.push_str(if ret == AVERROR_INVALIDDATA {
                " no cookie"
            } else {
                " error"
            });
        } else {
            let e = av_dict_iterate(pair.as_ref(), None).expect("cookie pair");
            line.push_str(&format!(
                " [{}]=[{}]",
                e.key,
                e.value.as_deref().unwrap_or("")
            ));
            let mut prev: Option<&AVDictionaryEntry> = None;
            while let Some(e) = av_dict_iterate(attributes.as_ref(), prev) {
                prev = Some(e);
                line.push_str(&format!(
                    " [{}]=[{}]",
                    e.key,
                    e.value.as_deref().unwrap_or("")
                ));
            }
            let domain = ff_http_cookie_domain(attributes.as_ref()).unwrap_or("-");
            let expiry = ff_http_cookie_expiry(attributes.as_ref()).min(i64::from(i32::MAX));
            line.push_str(&format!(" domain={domain} expiry={expiry}"));
        }
        assert_eq!(line, expected_cookies[i], "cookie {i}");
    }

    let dates: [&str; 9] = [
        "Wed, 21 Oct 2015 07:28:00 GMT",
        "Wednesday, 21-Oct-15 07:28:00 GMT",
        "Wed Oct 21 07:28:00 2015",
        "Thu, 01 Jan 1970 00:00:00 GMT",
        "Thu, 29 Feb 2024 12:00:00 GMT",
        "Thu, 29 Feb 2023 12:00:00 GMT",
        "Wed, 21 Oct 1600 07:28:00 GMT",
        "Wed, 21 Oct 2015 24:00:00 GMT",
        "120",
    ];
    let expected_dates: [&str; 9] = [
        "Wed, 21 Oct 2015 07:28:00 GMT: 1445412480",
        "Wednesday, 21-Oct-15 07:28:00 GMT: 1445412480",
        "Wed Oct 21 07:28:00 2015: 1445412480",
        "Thu, 01 Jan 1970 00:00:00 GMT: 0",
        "Thu, 29 Feb 2024 12:00:00 GMT: 1709208000",
        "Thu, 29 Feb 2023 12:00:00 GMT: invalid",
        "Wed, 21 Oct 1600 07:28:00 GMT: invalid",
        "Wed, 21 Oct 2015 24:00:00 GMT: invalid",
        "120: invalid",
    ];
    for (i, date) in dates.iter().enumerate() {
        let mut tm = Tm::default();
        let line = if ff_http_parse_date(date, &mut tm) < 0 {
            format!("{date}: invalid")
        } else {
            format!("{date}: {}", av_timegm(&tm))
        };
        assert_eq!(line, expected_dates[i], "date {i}");
    }

    // An invalid Set-Cookie leaves both output dictionaries untouched.
    let mut pair: Option<AVDictionary> = None;
    let mut attributes: Option<AVDictionary> = None;
    assert_eq!(av_dict_set(&mut pair, Some("keep"), Some("1"), 0), 0);
    assert_eq!(
        ff_http_parse_set_cookie("=bad", &mut pair, &mut attributes),
        AVERROR_INVALIDDATA
    );
    assert_eq!(
        av_dict_get(pair.as_ref(), "keep", None, 0).and_then(|e| e.value.as_deref()),
        Some("1")
    );
    assert!(attributes.is_none());

    let mut bound = String::from(
        "sid=secret\ndomain=localhost\nsid=secret; Domain=example.com\nsid=secret; @hostonly=other\r\n",
    );
    assert_eq!(ff_http_bind_cookies_to_host(&mut bound, "example.com"), 0);
    assert_eq!(
        bound,
        "sid=secret; @hostonly=example.com\n\
         domain=localhost; @hostonly=example.com\n\
         sid=secret; Domain=example.com\n\
         sid=secret; @hostonly=other\n"
    );
}

#[test]
fn httpcookie_parse_date_c_semantics() {
    // tm fields are exactly those filled by ff_http_parse_date.
    let mut tm = Tm::default();
    assert_eq!(
        ff_http_parse_date("Wed, 21 Oct 2015 07:28:00 GMT", &mut tm),
        0
    );
    assert_eq!(
        tm,
        Tm {
            tm_sec: 0,
            tm_min: 28,
            tm_hour: 7,
            tm_mday: 21,
            tm_mon: 9,
            tm_year: 115,
            tm_wday: 0,
            tm_yday: 0,
            tm_isdst: 0,
        }
    );

    // Two-digit year pivot: < 70 -> 2000 + year, < 100 -> 1900 + year.
    let cases: [(&str, Option<(i32, i64)>); 14] = [
        ("01 Jan 69 00:00:00", Some((169, 3124224000))),
        ("01 Jan 70 00:00:00", Some((70, 0))),
        ("01 Jan 99 00:00:00", Some((99, 915148800))),
        ("01 Jan 00 00:00:00", Some((100, 946684800))),
        ("01 Jan 100 00:00:00", None),
        ("29 Feb 2000 00:00:00", Some((100, 951782400))),
        ("29 Feb 1900 00:00:00", None),
        ("29 Feb 2100 00:00:00", None),
        ("31 Apr 2024 00:00:00", None),
        ("00 Jan 2024 00:00:00", None),
        ("01 Jan 2024 23:60:00", None),
        ("01 Jan 2024 23:59:60", None),
        ("01 Jan 2024 12:00", None),
        ("01 Jan 2024 1:2:3", Some((124, 1704070923))),
    ];
    for (date, expected) in cases {
        let mut tm = Tm::default();
        let ret = ff_http_parse_date(date, &mut tm);
        match expected {
            None => assert_eq!(ret, averror(22), "{date}"),
            Some((year, epoch)) => {
                assert_eq!(ret, 0, "{date}");
                assert_eq!(tm.tm_year, year, "{date}");
                assert_eq!(av_timegm(&tm), epoch, "{date}");
            }
        }
    }

    // "1 Jan 2024 1:2:3" fields
    let mut tm = Tm::default();
    assert_eq!(ff_http_parse_date("1 Jan 2024 1:2:3", &mut tm), 0);
    assert_eq!(
        (
            tm.tm_year, tm.tm_mon, tm.tm_mday, tm.tm_hour, tm.tm_min, tm.tm_sec
        ),
        (124, 0, 1, 1, 2, 3)
    );

    // parse_time failure must not set found_time; valid time later still binds.
    let mut tm = Tm::default();
    assert_eq!(
        ff_http_parse_date("01 Jan 2024 12:xx yyy 23:59:58", &mut tm),
        0
    );
    assert_eq!((tm.tm_hour, tm.tm_min, tm.tm_sec), (23, 59, 58));
    // out-of-range time field -> invalid
    let mut tm = Tm::default();
    assert_eq!(
        ff_http_parse_date("01 Jan 2024 1:2:345", &mut tm),
        averror(22)
    );

    // A failed parse_time falls through to the day parser for the same token:
    // "12:xx" sets tm_mday = 12, so "12:xx Oct 2015 07:28:00" is valid.
    let mut tm = Tm::default();
    assert_eq!(ff_http_parse_date("12:xx Oct 2015 07:28:00", &mut tm), 0);
    assert_eq!(
        (tm.tm_year, tm.tm_mon, tm.tm_mday, tm.tm_hour, tm.tm_min, tm.tm_sec),
        (115, 9, 12, 7, 28, 0)
    );
    assert_eq!(av_timegm(&tm), 1444634880);
}

#[test]
fn httpcookie_host_ip_literal_and_domain() {
    // C: !host[strspn(host, "0123456789.")] || strchr(host, ':')
    assert!(ff_http_host_is_ip_literal(""));
    assert!(ff_http_host_is_ip_literal("127.0.0.1"));
    assert!(ff_http_host_is_ip_literal("999.999.999.999"));
    assert!(ff_http_host_is_ip_literal("::1"));
    assert!(ff_http_host_is_ip_literal("[::1]"));
    assert!(ff_http_host_is_ip_literal("example.com:8080"));
    assert!(!ff_http_host_is_ip_literal("example.com"));
    assert!(!ff_http_host_is_ip_literal("localhost"));
    assert!(!ff_http_host_is_ip_literal("123abc"));
    assert!(!ff_http_host_is_ip_literal("123.456.789.0.extra"));

    assert_eq!(ff_http_cookie_domain(None), None);
    let mut d = None;
    assert_eq!(ff_http_cookie_domain(d.as_ref()), None);
    av_dict_set(&mut d, Some("domain"), Some(""), 0);
    assert_eq!(ff_http_cookie_domain(d.as_ref()), None);
    av_dict_set(&mut d, Some("domain"), Some("."), 0);
    assert_eq!(ff_http_cookie_domain(d.as_ref()), None);
    av_dict_set(&mut d, Some("domain"), Some(".example.com"), 0);
    assert_eq!(ff_http_cookie_domain(d.as_ref()), Some("example.com"));
    av_dict_set(&mut d, Some("domain"), Some("example.com"), 0);
    assert_eq!(ff_http_cookie_domain(d.as_ref()), Some("example.com"));
    av_dict_set(&mut d, Some("domain"), Some("..example.com"), 0);
    assert_eq!(ff_http_cookie_domain(d.as_ref()), Some(".example.com"));
    // av_dict_get is case-insensitive without MATCH_CASE
    av_dict_set(&mut d, Some("DOMAIN"), Some("Example.COM"), 0);
    assert_eq!(ff_http_cookie_domain(d.as_ref()), Some("Example.COM"));
}

#[test]
fn httpcookie_expiry_at_c_semantics() {
    let mut d = None;
    assert_eq!(ff_http_cookie_expiry_at(d.as_ref(), 1_000_000), 0);

    av_dict_set(&mut d, Some("max-age"), Some("10"), 0);
    assert_eq!(ff_http_cookie_expiry_at(d.as_ref(), 1_000_000), 1_000_010);

    // av_sat_add64 saturation
    av_dict_set(&mut d, Some("max-age"), Some("9223372036854775807"), 0);
    assert_eq!(ff_http_cookie_expiry_at(d.as_ref(), 10), i64::MAX);

    // strtoll overflow clamping -> positive -> saturates to i64::MAX
    av_dict_set(
        &mut d,
        Some("max-age"),
        Some("999999999999999999999999999999"),
        0,
    );
    assert_eq!(ff_http_cookie_expiry_at(d.as_ref(), 10), i64::MAX);

    // + sign accepted by strtoll
    av_dict_set(&mut d, Some("max-age"), Some("+5"), 0);
    assert_eq!(ff_http_cookie_expiry_at(d.as_ref(), 100), 105);

    // zero and negative Max-Age -> 1, even when Expires is valid
    for v in ["0", "-1", "-999999999999999999999999999999"] {
        av_dict_set(&mut d, Some("max-age"), Some(v), 0);
        av_dict_set(
            &mut d,
            Some("expires"),
            Some("Wed, 09 Jun 2100 10:18:14 GMT"),
            0,
        );
        assert_eq!(ff_http_cookie_expiry_at(d.as_ref(), 1_000_000), 1, "{v}");
    }

    // Expires only
    d = None;
    av_dict_set(
        &mut d,
        Some("expires"),
        Some("Wed, 09 Jun 2100 10:18:14 GMT"),
        0,
    );
    assert_eq!(ff_http_cookie_expiry_at(d.as_ref(), 0), 4116219494);
    av_dict_set(
        &mut d,
        Some("expires"),
        Some("Thu, 01 Jan 1970 00:00:00 GMT"),
        0,
    );
    // FFMAX(av_timegm(&tm), 1) clamps epoch 0 to 1
    assert_eq!(ff_http_cookie_expiry_at(d.as_ref(), 0), 1);
    av_dict_set(&mut d, Some("expires"), Some("not a date"), 0);
    assert_eq!(ff_http_cookie_expiry_at(d.as_ref(), 0), 0);

    // Max-Age takes precedence and an unparseable one yields 1 (strtoll -> 0)
    av_dict_set(&mut d, Some("max-age"), Some("abc"), 0);
    av_dict_set(
        &mut d,
        Some("expires"),
        Some("Wed, 09 Jun 2100 10:18:14 GMT"),
        0,
    );
    assert_eq!(ff_http_cookie_expiry_at(d.as_ref(), 100), 1);

    // The wall-clock entry point returns the same value within a few seconds.
    let now = ff_http_cookie_expiry(d.as_ref());
    assert_eq!(now, 1);

    // Positive Max-Age uses time(NULL): compare against the Rust clock.
    av_dict_set(&mut d, Some("max-age"), Some("100"), 0);
    let before = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs() as i64;
    let got = ff_http_cookie_expiry(d.as_ref());
    let after = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs() as i64;
    assert!(
        got >= before + 100 && got <= after + 100,
        "{before} {got} {after}"
    );
}

#[test]
fn httpcookie_bind_cookies_c_semantics() {
    // Empty input stays empty.
    let mut s = String::new();
    assert_eq!(ff_http_bind_cookies_to_host(&mut s, "h"), 0);
    assert_eq!(s, "");

    // Empty lines are skipped by av_strtok; leading whitespace is preserved
    // in the output; trailing whitespace is trimmed for the emitted cookie.
    let mut s = String::from("\n\n  sid=secret   \r\n\nother=1\t\n\n");
    assert_eq!(ff_http_bind_cookies_to_host(&mut s, "example.com"), 0);
    assert_eq!(
        s,
        "  sid=secret; @hostonly=example.com\nother=1; @hostonly=example.com\n"
    );

    // Domain/@hostonly suppress the suffix; Domain= is ignored by the parser.
    let mut s = String::from(
        "a=1; Domain=.example.com\nb=2; @hostonly=1\nc=3; Domain=\nd=4; Domain=other.org\n",
    );
    assert_eq!(ff_http_bind_cookies_to_host(&mut s, "example.com"), 0);
    assert_eq!(
        s,
        "a=1; Domain=.example.com\n\
         b=2; @hostonly=1\n\
         c=3; Domain=; @hostonly=example.com\n\
         d=4; Domain=other.org\n"
    );

    // A control character invalidates parsing, but the line is still emitted
    // with the hostonly suffix (the parser ignores the error, as in C).
    let mut s = String::from("x=1; Path=a\u{1}b\n");
    assert_eq!(ff_http_bind_cookies_to_host(&mut s, "example.com"), 0);
    assert_eq!(s, "x=1; Path=a\u{1}b; @hostonly=example.com\n");
}

fn tiny_wav() -> Vec<u8> {
    let samples = vec![0u8; 160];
    let data_len = samples.len() as u32;
    let mut w = Vec::new();
    w.extend_from_slice(b"RIFF");
    w.extend_from_slice(&(36 + data_len).to_le_bytes());
    w.extend_from_slice(b"WAVEfmt ");
    w.extend_from_slice(&16u32.to_le_bytes());
    w.extend_from_slice(&1u16.to_le_bytes());
    w.extend_from_slice(&1u16.to_le_bytes());
    w.extend_from_slice(&8000u32.to_le_bytes());
    w.extend_from_slice(&16000u32.to_le_bytes());
    w.extend_from_slice(&2u16.to_le_bytes());
    w.extend_from_slice(&16u16.to_le_bytes());
    w.extend_from_slice(b"data");
    w.extend_from_slice(&data_len.to_le_bytes());
    w.extend_from_slice(&samples);
    w
}

#[test]
fn httpcookie_cli_ffmpeg_cookie_header() {
    let Some(ffmpeg) = system_tool("ffmpeg") else {
        eprintln!("system ffmpeg not found; skipping");
        return;
    };

    // Serve one minimal WAV over a loopback HTTP server and record the
    // Cookie request header sent by the installed FFmpeg 9.1 CLI.
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let seen: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
    let seen_srv = Arc::clone(&seen);
    let server = thread::spawn(move || {
        listener.set_nonblocking(true).unwrap();
        let deadline = Instant::now() + Duration::from_secs(15);
        while Instant::now() < deadline {
            match listener.accept() {
                Ok((mut stream, _)) => {
                    // The accepted socket must be blocking so the request has
                    // arrived before the read loop inspects it.
                    let _ = stream.set_nonblocking(false);
                    stream
                        .set_read_timeout(Some(Duration::from_secs(3)))
                        .unwrap();
                    let mut buf = Vec::new();
                    let mut tmp = [0u8; 1024];
                    loop {
                        match stream.read(&mut tmp) {
                            Ok(0) | Err(_) => break,
                            Ok(n) => {
                                buf.extend_from_slice(&tmp[..n]);
                                if buf.windows(4).any(|w| w == b"\r\n\r\n") {
                                    break;
                                }
                            }
                        }
                    }
                    let req = String::from_utf8_lossy(&buf);
                    for line in req.lines() {
                        if let Some(v) = line.strip_prefix("Cookie:") {
                            *seen_srv.lock().unwrap() = Some(v.trim().to_string());
                        }
                    }
                    let body = tiny_wav();
                    let head = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: audio/wav\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        body.len()
                    );
                    let _ = stream.write_all(head.as_bytes());
                    let _ = stream.write_all(&body);
                    let _ = stream.flush();
                    // Let the client consume the response before the socket is
                    // closed; on Windows closing with unread data can turn into
                    // a WSAECONNABORTED (-10053) on the client side.
                    thread::sleep(Duration::from_millis(50));
                    let _ = stream.shutdown(std::net::Shutdown::Both);
                    break;
                }
                Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(10));
                }
                Err(_) => break,
            }
        }
    });

    let url = format!("http://127.0.0.1:{port}/tone.wav");
    // The first line has no Domain -> hostonly binding; the second has
    // Domain=127.0.0.1 -> explicit domain. Both are sent as "name=value".
    let out = Command::new(&ffmpeg)
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-cookies",
            "sid=secret\nother=value; Domain=127.0.0.1",
            "-i",
            &url,
            "-f",
            "null",
            "-",
        ])
        .output()
        .unwrap();
    server.join().unwrap();
    assert!(
        out.status.success(),
        "ffmpeg failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(
        seen.lock().unwrap().as_deref(),
        Some("sid=secret; other=value")
    );
}

// ===========================================================================
// evc.c
// ===========================================================================

#[test]
fn evc_nal_helpers_match_c() {
    assert_eq!(EVC_NALU_HEADER_SIZE, 2);
    assert_eq!(EVC_NALU_LENGTH_PREFIX_SIZE, 4);
    assert_eq!(EVC_MAX_SPS_COUNT, 16);
    assert_eq!(EVC_NOIDR_NUT, 0);
    assert_eq!(EVC_IDR_NUT, 1);
    assert_eq!(EVC_SPS_NUT, 24);
    assert_eq!(EVC_PPS_NUT, 25);
    assert_eq!(EVC_APS_NUT, 26);
    assert_eq!(EVC_SEI_NUT, 28);
    assert_eq!(EVC_UNSPEC_NUT62, 62);

    // unit type: (p[0] >> 1) & 0x3F - 1
    assert_eq!(evc_get_nalu_type(&[0x32, 0x00], 2), 24);
    assert_eq!(evc_get_nalu_type(&[0x02, 0x00], 2), 0);
    assert_eq!(evc_get_nalu_type(&[0x7e, 0x00], 2), 62);
    assert_eq!(evc_get_nalu_type(&[0x00, 0x00], 2), -1);
    assert_eq!(evc_get_nalu_type(&[0x82, 0x00], 2), -1);
    assert_eq!(evc_get_nalu_type(&[0x32, 0x00], 1), -1);
    assert_eq!(evc_get_nalu_type(&[0x82, 0x00], 1), -1);
    assert_eq!(evc_get_nalu_type(&[0x32, 0x00], 0), -1);
    // bits_size larger than the actual NAL still only reads p[0]
    assert_eq!(evc_get_nalu_type(&[0x32], 100), 24);

    // 4-byte big-endian length prefix
    assert_eq!(evc_read_nal_unit_length(&[0x00, 0x00, 0x00, 0x13], 4), 19);
    assert_eq!(
        evc_read_nal_unit_length(&[0x00, 0x00, 0x01, 0x13], 4),
        0x113
    );
    assert_eq!(
        evc_read_nal_unit_length(&[0x12, 0x34, 0x56, 0x78], 4),
        0x1234_5678
    );
    assert_eq!(evc_read_nal_unit_length(&[0x12, 0x34, 0x56, 0x78], 3), 0);
    assert_eq!(evc_read_nal_unit_length(&[], 4), 0);
}

#[test]
fn evc_isom_write_evcc_matches_c_harness() {
    let sps = test_sps();
    let in1 = length_prefix(std::slice::from_ref(&sps));
    assert_eq!(
        hex_of(&in1),
        "0000001332008081089119a22ab33bc4200280802d16c0"
    );

    // gcc-compiled libavformat/evc.c (release/9.1) with stubs:
    //   ret=0
    //   010102112233445566778852050002d00301980001001332008081089119a22ab33bc4200280802d16c0
    //   ret=0
    //   010102112233445566778852050002d00301180001001332008081089119a22ab33bc4200280802d16c0
    for (completeness, expected) in [
        (
            1,
            "010102112233445566778852050002d00301980001001332008081089119a22ab33bc4200280802d16c0",
        ),
        (
            0,
            "010102112233445566778852050002d00301180001001332008081089119a22ab33bc4200280802d16c0",
        ),
    ] {
        let mut pb = avio_open_dyn_buf();
        assert_eq!(ff_isom_write_evcc(&mut pb, &in1, completeness), 0);
        let (size, buf) = avio_close_dyn_buf(pb);
        assert_eq!(hex_of(&buf[..size as usize]), expected);
    }

    // Multi-array input: pps, sei, idr, aps, sps, sps2, sps3.
    let sps2 = sps_nal(3, 0, 5, 0xAABB_CCDD, 0x0102_0304, 3, 1920, 1080, 0, 0);
    let sps3 = sps_nal(1, 2, 6, 0x0000_0000, 0xFFFF_FFFF, 0, 640, 360, 6, 6);
    let pps = nal_unit(EVC_PPS_NUT, &[0xaa, 0xbb]);
    let sei = nal_unit(EVC_SEI_NUT, &[0x80]);
    let aps = nal_unit(EVC_APS_NUT, &[0xff]);
    let idr = nal_unit(EVC_IDR_NUT, &[0x11, 0x22]);
    let in2 = length_prefix(&[pps, sei, idr, aps, sps, sps2, sps3]);
    assert_eq!(
        hex_of(&in2),
        "000000043400aabb000000033a00800000000404001122000000033600ff0000001332008081089119a22ab33bc4200280802d16c000000013320020002d55de66e808101821000f0200439c0000001332004040c00000001ffffffff00502016939c0"
    );

    // gcc-compiled evc.c output (ps_array_completeness=1 then 0):
    // ret=0
    // 01020600000000ffffffff36028001680304980003001332008081089119a22ab33bc4200280802d16c00013320020002d55de66e808101821000f0200439c001332004040c00000001ffffffff00502016939c099000100043400aabb9a000100033600ff1c000100033a0080
    // ret=0
    // 01020600000000ffffffff36028001680304180003001332008081089119a22ab33bc4200280802d16c00013320020002d55de66e808101821000f0200439c001332004040c00000001ffffffff00502016939c019000100043400aabb1a000100033600ff1c000100033a0080
    for (completeness, expected) in [
        (
            1,
            "01020600000000ffffffff36028001680304980003001332008081089119a22ab33bc4200280802d16c00013320020002d55de66e808101821000f0200439c001332004040c00000001ffffffff00502016939c099000100043400aabb9a000100033600ff1c000100033a0080",
        ),
        (
            0,
            "01020600000000ffffffff36028001680304180003001332008081089119a22ab33bc4200280802d16c00013320020002d55de66e808101821000f0200439c001332004040c00000001ffffffff00502016939c019000100043400aabb1a000100033600ff1c000100033a0080",
        ),
    ] {
        let mut pb = avio_open_dyn_buf();
        assert_eq!(ff_isom_write_evcc(&mut pb, &in2, completeness), 0);
        let (size, buf) = avio_close_dyn_buf(pb);
        assert_eq!(hex_of(&buf[..size as usize]), expected);
    }

    // Already evcC-formatted (first byte == 1): passed through verbatim.
    let passthrough = hex_bytes("0102030405060708");
    let mut pb = avio_open_dyn_buf();
    assert_eq!(ff_isom_write_evcc(&mut pb, &passthrough, 1), 0);
    let (size, buf) = avio_close_dyn_buf(pb);
    assert_eq!(&buf[..size as usize], passthrough.as_slice());

    // Shorter than 8 bytes: AVERROR_INVALIDDATA, nothing written.
    let mut pb = avio_open_dyn_buf();
    assert_eq!(
        ff_isom_write_evcc(&mut pb, &hex_bytes("010203"), 1),
        AVERROR_INVALIDDATA
    );
    let (size, _) = avio_close_dyn_buf(pb);
    assert_eq!(size, 0);

    // No SPS (only PPS): AVERROR_INVALIDDATA, nothing written.
    let only_pps = length_prefix(&[nal_unit(EVC_PPS_NUT, &[0xaa, 0xbb])]);
    let mut pb = avio_open_dyn_buf();
    assert_eq!(
        ff_isom_write_evcc(&mut pb, &only_pps, 1),
        AVERROR_INVALIDDATA
    );
    let (size, _) = avio_close_dyn_buf(pb);
    assert_eq!(size, 0);

    // Forbidden zero bit in the NAL header -> nalu type -1 -> INVALIDDATA.
    let bad = length_prefix(&[vec![0x82, 0x00, 0x00, 0x00]]);
    let mut pb = avio_open_dyn_buf();
    assert_eq!(ff_isom_write_evcc(&mut pb, &bad, 1), AVERROR_INVALIDDATA);
    let (size, _) = avio_close_dyn_buf(pb);
    assert_eq!(size, 0);

    // A trailing truncated NAL is ignored once a valid SPS was seen.
    let mut trailing = in1.clone();
    trailing.extend_from_slice(&[0, 0, 0, 0xff]);
    let mut pb = avio_open_dyn_buf();
    assert_eq!(ff_isom_write_evcc(&mut pb, &trailing, 1), 0);
    let (size, buf) = avio_close_dyn_buf(pb);
    assert_eq!(
        hex_of(&buf[..size as usize]),
        "010102112233445566778852050002d00301980001001332008081089119a22ab33bc4200280802d16c0"
    );

    // More than EVC_MAX_SPS_COUNT (16) SPS NAL units -> INVALIDDATA.
    let mut many = Vec::new();
    for _ in 0..17 {
        many.extend_from_slice(&in1);
    }
    let mut pb = avio_open_dyn_buf();
    assert_eq!(ff_isom_write_evcc(&mut pb, &many, 1), AVERROR_INVALIDDATA);
    let (size, _) = avio_close_dyn_buf(pb);
    assert_eq!(size, 0);
}

#[test]
fn evc_parse_sps_traps_match_c_harness() {
    // gcc-compiled evc.c: 8-byte input with one-byte SPS NAL reaches
    // init_get_bits8 with bs_size -1 and returns AVERROR(EINVAL) = -22.
    let short_sps = hex_bytes("0000000132000000");
    let mut pb = avio_open_dyn_buf();
    assert_eq!(ff_isom_write_evcc(&mut pb, &short_sps, 1), averror(22));
    let (size, _) = avio_close_dyn_buf(pb);
    assert_eq!(size, 0);

    // chroma_format_idc = 256 truncates to uint8_t 0 before the > 3 check.
    // gcc-compiled evc.c:
    // ret=0
    // 010102000000000000000012050002d0030198000100143200808100000000000000000040400a0200b45b
    let trunc_chroma = hex_bytes("000000143200808100000000000000000040400a0200b45b");
    let mut pb = avio_open_dyn_buf();
    assert_eq!(ff_isom_write_evcc(&mut pb, &trunc_chroma, 1), 0);
    let (size, buf) = avio_close_dyn_buf(pb);
    assert_eq!(
        hex_of(&buf[..size as usize]),
        "010102000000000000000012050002d0030198000100143200808100000000000000000040400a0200b45b"
    );

    // width = 66816 -> uint16 1280, height = 66256 -> uint16 720,
    // luma bit depth = 258 -> uint8 2, chroma bit depth = 514 -> uint8 2.
    // gcc-compiled evc.c:
    // ret=0
    // 010102000000000000000052050002d00301980001001a320080810000000000000000200008280800040b4402060080c0
    let trunc_fields = hex_bytes("0000001a320080810000000000000000200008280800040b4402060080c0");
    let mut pb = avio_open_dyn_buf();
    assert_eq!(ff_isom_write_evcc(&mut pb, &trunc_fields, 1), 0);
    let (size, buf) = avio_close_dyn_buf(pb);
    assert_eq!(
        hex_of(&buf[..size as usize]),
        "010102000000000000000052050002d00301980001001a320080810000000000000000200008280800040b4402060080c0"
    );

    // Invalid SPS parameter values are rejected by evcc_parse_sps.
    // gcc-compiled evc.c returns AVERROR_INVALIDDATA (-1094995529) for all.
    let invalid_sps: [Vec<u8>; 3] = [
        // chroma_format_idc = 4
        length_prefix(&[sps_nal(0, 1, 2, 0, 0, 4, 1280, 720, 2, 2)]),
        // sps_seq_parameter_set_id = 16
        length_prefix(&[sps_nal(16, 1, 2, 0, 0, 1, 1280, 720, 2, 2)]),
        // bit_depth_luma_minus8 = 7
        length_prefix(&[sps_nal(0, 1, 2, 0, 0, 1, 1280, 720, 7, 2)]),
    ];
    for input in invalid_sps {
        let mut pb = avio_open_dyn_buf();
        assert_eq!(ff_isom_write_evcc(&mut pb, &input, 1), AVERROR_INVALIDDATA);
        let (size, _) = avio_close_dyn_buf(pb);
        assert_eq!(size, 0);
    }

    // bit_depth_chroma_minus8 = 7
    let bad_bd_c = length_prefix(&[sps_nal(0, 1, 2, 0, 0, 1, 1280, 720, 2, 7)]);
    let mut pb = avio_open_dyn_buf();
    assert_eq!(
        ff_isom_write_evcc(&mut pb, &bad_bd_c, 1),
        AVERROR_INVALIDDATA
    );
    let (size, _) = avio_close_dyn_buf(pb);
    assert_eq!(size, 0);

    // Direct evcc_parse_sps checks: truncation and field layout.
    let mut rec = EVCDecoderConfigurationRecord::default();
    evcc_init(&mut rec);
    assert_eq!(rec.configuration_version, 1);
    assert_eq!(rec.length_size_minus_one, 3);
    assert_eq!(rec.num_of_arrays, 0);

    // evcc_parse_sps returns AVERROR(EINVAL) when the bit size is negative
    // after removing the two-byte NAL header.
    assert_eq!(
        rustmpeg_format_core::evc::evcc_parse_sps(&[0x32, 0x00], 1, &mut rec),
        averror(22)
    );

    let sps = test_sps();
    assert_eq!(
        rustmpeg_format_core::evc::evcc_parse_sps(&sps, sps.len() as i32, &mut rec),
        0
    );
    assert_eq!(rec.profile_idc, 1);
    assert_eq!(rec.level_idc, 2);
    assert_eq!(rec.toolset_idc_h, 0x1122_3344);
    assert_eq!(rec.toolset_idc_l, 0x5566_7788);
    assert_eq!(rec.chroma_format_idc, 1);
    assert_eq!(rec.pic_width_in_luma_samples, 1280);
    assert_eq!(rec.pic_height_in_luma_samples, 720);
    assert_eq!(rec.bit_depth_luma_minus8, 2);
    assert_eq!(rec.bit_depth_chroma_minus8, 2);

    // NAL sizes are stored in uint16_t; 65537 -> 1.
    let mut array = rustmpeg_format_core::evc::EVCNALUnitArray::default();
    let big = vec![0xAAu8; 65_537];
    assert_eq!(
        evcc_array_add_nal_unit(&big, 65_537, EVC_SPS_NUT as u8, 1, &mut array),
        0
    );
    assert_eq!(array.num_nalus, 1);
    assert_eq!(array.nal_unit_length, vec![1]);
    assert_eq!(array.array_completeness, 1);

    // evcc_write rejects an array with no SPS and writes nothing.
    let mut pb = avio_open_dyn_buf();
    assert_eq!(evcc_write(&mut pb, &rec), AVERROR_INVALIDDATA);
    let (size, _) = avio_close_dyn_buf(pb);
    assert_eq!(size, 0);

    // evcc_write emits the record: 1280x720, profile 1, level 2, 1 SPS.
    rec.arrays[0].array_completeness = 1;
    rec.arrays[0].nal_unit_type = EVC_SPS_NUT as u8;
    rec.arrays[0].num_nalus = 1;
    rec.arrays[0].nal_unit_length = vec![3];
    rec.arrays[0].nal_unit = vec![vec![1, 2, 3]];
    rec.num_of_arrays = 1;
    let mut pb = avio_open_dyn_buf();
    assert_eq!(evcc_write(&mut pb, &rec), 0);
    let (size, buf) = avio_close_dyn_buf(pb);
    assert_eq!(
        hex_of(&buf[..size as usize]),
        "010102112233445566778852050002d003019800010003010203"
    );

    evcc_close(&mut rec);
    assert_eq!(rec.arrays[0].num_nalus, 0);
    assert_eq!(rec.arrays[0].nal_unit.len(), 0);
    assert_eq!(rec.arrays[0].nal_unit_length.len(), 0);
    assert_eq!(rec.arrays[0].nal_unit_type, EVC_SPS_NUT as u8);
}

// ===========================================================================
// hlsplaylist.c
// ===========================================================================

fn memio_bytes(io: &MemoryIo) -> String {
    String::from_utf8_lossy(io.as_bytes()).into_owned()
}

#[test]
fn hlsplaylist_writers_match_c() {
    let mut io = MemoryIo::new_writable();
    ff_hls_write_playlist_version(&mut io, 3);
    assert_eq!(memio_bytes(&io), "#EXTM3U\n#EXT-X-VERSION:3\n");

    // audio rendition
    let mut io = MemoryIo::new_writable();
    ff_hls_write_audio_rendition(&mut io, Some("ag"), Some("audio.m3u8"), Some("en"), 0, 1, 2);
    assert_eq!(
        memio_bytes(&io),
        "#EXT-X-MEDIA:TYPE=AUDIO,GROUP-ID=\"group_ag\",NAME=\"audio_0\",DEFAULT=YES,LANGUAGE=\"en\",CHANNELS=\"2\",URI=\"audio.m3u8\"\n"
    );

    let mut io = MemoryIo::new_writable();
    ff_hls_write_audio_rendition(&mut io, Some("ag"), Some("audio.m3u8"), None, 7, 0, 0);
    assert_eq!(
        memio_bytes(&io),
        "#EXT-X-MEDIA:TYPE=AUDIO,GROUP-ID=\"group_ag\",NAME=\"audio_7\",DEFAULT=NO,URI=\"audio.m3u8\"\n"
    );

    // empty (non-NULL) language is printed, just like C
    let mut io = MemoryIo::new_writable();
    ff_hls_write_audio_rendition(&mut io, Some("ag"), Some("a"), Some(""), 0, 0, 0);
    assert_eq!(
        memio_bytes(&io),
        "#EXT-X-MEDIA:TYPE=AUDIO,GROUP-ID=\"group_ag\",NAME=\"audio_0\",DEFAULT=NO,LANGUAGE=\"\",URI=\"a\"\n"
    );

    // NULL agroup or filename -> nothing
    let mut io = MemoryIo::new_writable();
    ff_hls_write_audio_rendition(&mut io, None, Some("a"), None, 0, 1, 0);
    ff_hls_write_audio_rendition(&mut io, Some("ag"), None, None, 0, 1, 0);
    assert_eq!(memio_bytes(&io), "");

    // subtitle rendition
    let mut io = MemoryIo::new_writable();
    ff_hls_write_subtitle_rendition(
        &mut io,
        "sg",
        Some("sub.m3u8"),
        Some("fr"),
        Some("SubName"),
        0,
        0,
    );
    assert_eq!(
        memio_bytes(&io),
        "#EXT-X-MEDIA:TYPE=SUBTITLES,GROUP-ID=\"sg\",NAME=\"SubName\",DEFAULT=NO,LANGUAGE=\"fr\",URI=\"sub.m3u8\"\n"
    );

    let mut io = MemoryIo::new_writable();
    ff_hls_write_subtitle_rendition(&mut io, "sg", Some("sub.m3u8"), None, None, 5, 1);
    assert_eq!(
        memio_bytes(&io),
        "#EXT-X-MEDIA:TYPE=SUBTITLES,GROUP-ID=\"sg\",NAME=\"subtitle_5\",DEFAULT=YES,URI=\"sub.m3u8\"\n"
    );

    let mut io = MemoryIo::new_writable();
    ff_hls_write_subtitle_rendition(&mut io, "sg", None, None, None, 0, 0);
    assert_eq!(memio_bytes(&io), "");

    // stream info
    let mut st = AVStream::new(0);
    st.codecpar = AVCodecParameters::new(0, AV_CODEC_ID_RAWVIDEO);
    st.codecpar.width = 1920;
    st.codecpar.height = 1080;
    let mut io = MemoryIo::new_writable();
    ff_hls_write_stream_info(
        Some(&st),
        &mut io,
        1_000_000,
        900_000,
        Some("v.m3u8"),
        Some("aud"),
        Some("avc1.640028,mp4a.40.2"),
        Some("cc"),
        Some("sub"),
    );
    assert_eq!(
        memio_bytes(&io),
        "#EXT-X-STREAM-INF:BANDWIDTH=1000000,AVERAGE-BANDWIDTH=900000,RESOLUTION=1920x1080,CODECS=\"avc1.640028,mp4a.40.2\",AUDIO=\"group_aud\",CLOSED-CAPTIONS=\"cc\",SUBTITLES=\"sub\"\nv.m3u8\n\n"
    );

    // Empty strings are skipped; zero width/height or NULL stream omits RESOLUTION.
    let mut st0 = AVStream::new(0);
    st0.codecpar = AVCodecParameters::new(0, AV_CODEC_ID_RAWVIDEO);
    let mut io = MemoryIo::new_writable();
    ff_hls_write_stream_info(
        Some(&st0),
        &mut io,
        500_000,
        0,
        Some("v.m3u8"),
        Some(""),
        Some(""),
        Some(""),
        Some(""),
    );
    assert_eq!(
        memio_bytes(&io),
        "#EXT-X-STREAM-INF:BANDWIDTH=500000\nv.m3u8\n\n"
    );

    let mut io = MemoryIo::new_writable();
    ff_hls_write_stream_info(None, &mut io, 1, 0, Some("x.m3u8"), None, None, None, None);
    assert_eq!(
        memio_bytes(&io),
        "#EXT-X-STREAM-INF:BANDWIDTH=1\nx.m3u8\n\n"
    );

    // bandwidth 0 or NULL filename -> nothing
    let mut io = MemoryIo::new_writable();
    ff_hls_write_stream_info(
        Some(&st),
        &mut io,
        0,
        0,
        Some("x.m3u8"),
        None,
        None,
        None,
        None,
    );
    ff_hls_write_stream_info(
        Some(&st),
        &mut io,
        1_000_000,
        0,
        None,
        None,
        None,
        None,
        None,
    );
    assert_eq!(memio_bytes(&io), "");

    // playlist header variants
    let mut io = MemoryIo::new_writable();
    ff_hls_write_playlist_header(&mut io, 3, -1, 4, 7, PLAYLIST_TYPE_NONE, 0);
    assert_eq!(
        memio_bytes(&io),
        "#EXTM3U\n#EXT-X-VERSION:3\n#EXT-X-TARGETDURATION:4\n#EXT-X-MEDIA-SEQUENCE:7\n"
    );

    let mut io = MemoryIo::new_writable();
    ff_hls_write_playlist_header(&mut io, 3, 0, 4, 7, PLAYLIST_TYPE_EVENT, 1);
    assert_eq!(
        memio_bytes(&io),
        "#EXTM3U\n#EXT-X-VERSION:3\n#EXT-X-ALLOW-CACHE:NO\n#EXT-X-TARGETDURATION:4\n#EXT-X-MEDIA-SEQUENCE:7\n#EXT-X-PLAYLIST-TYPE:EVENT\n#EXT-X-I-FRAMES-ONLY\n"
    );

    let mut io = MemoryIo::new_writable();
    ff_hls_write_playlist_header(&mut io, 3, 1, 4, 7, PLAYLIST_TYPE_VOD, 0);
    assert_eq!(
        memio_bytes(&io),
        "#EXTM3U\n#EXT-X-VERSION:3\n#EXT-X-ALLOW-CACHE:YES\n#EXT-X-TARGETDURATION:4\n#EXT-X-MEDIA-SEQUENCE:7\n#EXT-X-PLAYLIST-TYPE:VOD\n"
    );

    // allowcache 2 and playlist type NONE -> neither line
    let mut io = MemoryIo::new_writable();
    ff_hls_write_playlist_header(
        &mut io,
        3,
        2,
        4,
        7,
        rustmpeg_format_core::hlsplaylist::PLAYLIST_TYPE_NB,
        0,
    );
    assert_eq!(
        memio_bytes(&io),
        "#EXTM3U\n#EXT-X-VERSION:3\n#EXT-X-TARGETDURATION:4\n#EXT-X-MEDIA-SEQUENCE:7\n"
    );

    // init file
    let mut io = MemoryIo::new_writable();
    ff_hls_write_init_file(&mut io, "init.mp4", 0, 100, 0);
    assert_eq!(memio_bytes(&io), "#EXT-X-MAP:URI=\"init.mp4\"\n");
    let mut io = MemoryIo::new_writable();
    ff_hls_write_init_file(&mut io, "init.mp4", 1, 1234, 56);
    assert_eq!(
        memio_bytes(&io),
        "#EXT-X-MAP:URI=\"init.mp4\",BYTERANGE=\"1234@56\"\n"
    );

    // file entry: NULL filename -> AVERROR(EINVAL), nothing written
    let mut io = MemoryIo::new_writable();
    assert_eq!(
        ff_hls_write_file_entry(&mut io, 0, 0, 1.0, 0, 0, 0, None, None, None, 0),
        averror(22)
    );
    assert_eq!(memio_bytes(&io), "");

    // file entry: discontinuity + baseurl + filename
    let mut io = MemoryIo::new_writable();
    assert_eq!(
        ff_hls_write_file_entry(
            &mut io,
            1,
            0,
            2.5,
            0,
            0,
            0,
            Some("http://base/"),
            Some("seg0.ts"),
            None,
            0
        ),
        0
    );
    assert_eq!(
        memio_bytes(&io),
        "#EXT-X-DISCONTINUITY\n#EXTINF:2.500000,\nhttp://base/seg0.ts\n"
    );

    // round_duration uses lrint (ties to even): 2.5 -> 2, 3.5 -> 4, 2.6 -> 3
    for (duration, expected) in [
        (2.5, "#EXTINF:2,\ns.ts\n"),
        (3.5, "#EXTINF:4,\ns.ts\n"),
        (2.6, "#EXTINF:3,\ns.ts\n"),
    ] {
        let mut io = MemoryIo::new_writable();
        assert_eq!(
            ff_hls_write_file_entry(
                &mut io,
                0,
                0,
                duration,
                1,
                0,
                0,
                None,
                Some("s.ts"),
                None,
                0
            ),
            0
        );
        assert_eq!(memio_bytes(&io), expected, "{duration}");
    }

    // byterange mode
    let mut io = MemoryIo::new_writable();
    assert_eq!(
        ff_hls_write_file_entry(&mut io, 0, 1, 1.0, 0, 188, 376, None, Some("s.ts"), None, 0),
        0
    );
    assert_eq!(
        memio_bytes(&io),
        "#EXTINF:1.000000,\n#EXT-X-BYTERANGE:188@376\ns.ts\n"
    );

    // prog_date_time: UTC formatting (documented limit), milli rounding and
    // clamp to 0..=999, and advancement of the pointer by duration.
    let mut io = MemoryIo::new_writable();
    let mut pdt = 1_445_412_480.0f64;
    assert_eq!(
        ff_hls_write_file_entry(
            &mut io,
            0,
            0,
            2.5,
            0,
            0,
            0,
            None,
            Some("a.ts"),
            Some(&mut pdt),
            0
        ),
        0
    );
    assert_eq!(
        memio_bytes(&io),
        "#EXTINF:2.500000,\n#EXT-X-PROGRAM-DATE-TIME:2015-10-21T07:28:00.000+0000\na.ts\n"
    );
    assert_eq!(pdt, 1_445_412_482.5);
    let mut io = MemoryIo::new_writable();
    assert_eq!(
        ff_hls_write_file_entry(
            &mut io,
            0,
            0,
            0.25,
            0,
            0,
            0,
            None,
            Some("b.ts"),
            Some(&mut pdt),
            0
        ),
        0
    );
    assert_eq!(
        memio_bytes(&io),
        "#EXTINF:0.250000,\n#EXT-X-PROGRAM-DATE-TIME:2015-10-21T07:28:02.500+0000\nb.ts\n"
    );

    // 1000 * 0.9996 = 999.6 -> lrint 1000 -> clamped to 999
    let mut io = MemoryIo::new_writable();
    let mut pdt = 1_445_412_480.999_6f64;
    assert_eq!(
        ff_hls_write_file_entry(
            &mut io,
            0,
            0,
            1.0,
            0,
            0,
            0,
            None,
            Some("c.ts"),
            Some(&mut pdt),
            0
        ),
        0
    );
    assert_eq!(
        memio_bytes(&io),
        "#EXTINF:1.000000,\n#EXT-X-PROGRAM-DATE-TIME:2015-10-21T07:28:00.999+0000\nc.ts\n"
    );

    // iframe_mode is unused in the C body.
    let mut io = MemoryIo::new_writable();
    assert_eq!(
        ff_hls_write_file_entry(&mut io, 0, 0, 1.0, 0, 0, 0, None, Some("i.ts"), None, 1),
        0
    );
    assert_eq!(memio_bytes(&io), "#EXTINF:1.000000,\ni.ts\n");

    // end list
    let mut io = MemoryIo::new_writable();
    ff_hls_write_end_list(&mut io);
    assert_eq!(memio_bytes(&io), "#EXT-X-ENDLIST\n");
}

#[test]
fn hlsplaylist_cli_playlist_matches_ffmpeg() {
    let Some(ffmpeg) = system_tool("ffmpeg") else {
        eprintln!("system ffmpeg not found; skipping");
        return;
    };
    let dir = temp_dir("hls_cli");
    let raw_path = dir.join("raw.rgb");
    // 2 frames of 8x8 rgb24 at 5 fps -> segment duration 0.400000.
    std::fs::write(&raw_path, vec![0u8; 2 * 8 * 8 * 3]).unwrap();

    for (name, extra_args, playlist_type) in [
        ("out.m3u8", Vec::<&str>::new(), PLAYLIST_TYPE_NONE),
        (
            "vod.m3u8",
            vec!["-hls_playlist_type", "vod"],
            PLAYLIST_TYPE_VOD,
        ),
    ] {
        let out_path = dir.join(name);
        let mut cmd = Command::new(&ffmpeg);
        cmd.args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "8x8",
            "-r",
            "5",
            "-i",
        ])
        .arg(&raw_path)
        .args([
            "-c:v",
            "mpeg2video",
            "-f",
            "hls",
            "-hls_time",
            "0.3",
            "-hls_list_size",
            "0",
        ]);
        cmd.args(&extra_args);
        cmd.arg(&out_path);
        let output = cmd.output().unwrap();
        assert!(
            output.status.success(),
            "ffmpeg hls failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let playlist = std::fs::read_to_string(&out_path).unwrap();

        let mut io = MemoryIo::new_writable();
        ff_hls_write_playlist_header(&mut io, 3, -1, 0, 0, playlist_type, 0);
        let segment_name = format!("{}0.ts", name.trim_end_matches(".m3u8"));
        assert_eq!(
            ff_hls_write_file_entry(
                &mut io,
                0,
                0,
                0.4,
                0,
                0,
                0,
                None,
                Some(&segment_name),
                None,
                0
            ),
            0
        );
        ff_hls_write_end_list(&mut io);
        assert_eq!(memio_bytes(&io), playlist, "{name}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}
