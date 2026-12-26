//! Oracle tests for `dolby_e_parser.c` and `ttaencdsp.c` ports.

use rustmpeg_codec_core::traits::Parser;
use rustmpeg_codecs_audio::dolby_e_parser::DolbyEParser;
use rustmpeg_codecs_audio::ttaencdsp::{ff_ttaencdsp_init, ttaenc_filter_process_c};

fn load(dir: &str, name: &str) -> Vec<u8> {
    let path = format!("{}/tests/{dir}/{name}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read(&path).unwrap_or_else(|e| panic!("missing fixture {path}: {e}"))
}

/// Split the length-prefixed packet fixture (`u32le len` + payload).
fn packets(data: &[u8]) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    let mut pos = 0;
    while pos + 4 <= data.len() {
        let len =
            u32::from_le_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]) as usize;
        pos += 4;
        out.push(data[pos..pos + len].to_vec());
        pos += len;
    }
    out
}

#[test]
fn dolby_e_parser_parses_fixture_headers() {
    let pkts = packets(&load("dolby_e", "pkts.bin"));
    assert!(!pkts.is_empty());

    let mut parser = DolbyEParser::new();
    let mut parsed = 0usize;
    for p in &pkts {
        let (consumed, pkt) = parser.parse(p).expect("parse");
        // C parser always returns the full packet.
        assert_eq!(consumed, p.len());
        let pkt = pkt.expect("packet");
        assert_eq!(pkt.data(), p.as_slice());
        if parser.sample_rate != 0 {
            parsed += 1;
            assert_eq!(parser.sample_rate, 44800, "dolby_e sample_rate");
            assert!(parser.nb_channels == 6 || parser.nb_channels == 8 || parser.nb_channels == 4,
                "unexpected nb_channels {}", parser.nb_channels);
            assert_eq!(parser.duration, 1792);
        }
    }
    // The 16-11 fixture should parse successfully.
    assert!(parsed > 0, "parser did not extract any header");
    assert_eq!(parser.nb_channels, 6, "dolby_e/16-11 is 5.1 (6 channels)");
    assert_eq!(parser.sample_rate, 44800);
}

#[test]
fn dolby_e_parser_empty_returns_none() {
    let mut parser = DolbyEParser::new();
    let (c, pkt) = parser.parse(&[]).unwrap();
    assert_eq!(c, 0);
    assert!(pkt.is_none());
}

#[test]
fn ttaencdsp_filter_process_zero_state() {
    let mut qmi = [0i32; 8];
    let mut dx = [0i32; 8];
    let mut dl = [0i32; 8];
    let mut err = 0i32;
    let out = ttaenc_filter_process_c(&mut qmi, &mut dx, &mut dl, &mut err, 12345, 0, 0);
    assert_eq!(out, 12345);
    assert_eq!(err, 12345);
    assert_eq!(dl[7], 12345);
}

#[test]
fn ttaencdsp_filter_process_wrapping_matches_c() {
    let mut qmi = [1, -2, 3, -4, 5, -6, 7, -8];
    let mut dx = [10, -20, 30, -40, 50, -60, 70, -80];
    let mut dl = [100, -200, 300, -400, 500, -600, 700, -800];
    let mut err = -1;
    let out = ttaenc_filter_process_c(&mut qmi, &mut dx, &mut dl, &mut err, 999, 3, 7);

    let mut qm = [1u32, (-2i32) as u32, 3u32, (-4i32) as u32, 5u32, (-6i32) as u32, 7u32, (-8i32) as u32];
    qm[0] = qm[0].wrapping_sub(10u32);
    qm[1] = qm[1].wrapping_sub((-20i32) as u32);
    qm[2] = qm[2].wrapping_sub(30u32);
    qm[3] = qm[3].wrapping_sub((-40i32) as u32);
    qm[4] = qm[4].wrapping_sub(50u32);
    qm[5] = qm[5].wrapping_sub((-60i32) as u32);
    qm[6] = qm[6].wrapping_sub(70u32);
    qm[7] = qm[7].wrapping_sub((-80i32) as u32);
    let mut round: i64 = 7;
    let dl0 = [100i32, -200, 300, -400, 500, -600, 700, -800];
    round += i64::from(dl0[0]) * i64::from(qm[0] as i32)
        + i64::from(dl0[1]) * i64::from(qm[1] as i32)
        + i64::from(dl0[2]) * i64::from(qm[2] as i32)
        + i64::from(dl0[3]) * i64::from(qm[3] as i32)
        + i64::from(dl0[4]) * i64::from(qm[4] as i32)
        + i64::from(dl0[5]) * i64::from(qm[5] as i32)
        + i64::from(dl0[6]) * i64::from(qm[6] as i32)
        + i64::from(dl0[7]) * i64::from(qm[7] as i32);
    let round = round as i32;
    let expected = 999i32.wrapping_sub(round >> 3);
    assert_eq!(out, expected);
    assert_eq!(err, expected);
}

#[test]
fn ttaencdsp_init_returns_context() {
    let _ctx = ff_ttaencdsp_init();
}
