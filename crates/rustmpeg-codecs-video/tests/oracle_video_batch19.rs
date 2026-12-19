//! Oracle batch 19: self-contained `libavcodec` video modules ported
//! literally from FFmpeg release/9.1.
//!
//! No FATE samples are available in this environment and none of these
//! modules has an encoder, so golden data comes from compiling the
//! unmodified upstream C file with gcc 15.2.0 and replaying the same
//! deterministic inputs through both implementations. The committed tests
//! never invoke C or ffmpeg.
//!
//! Golden file formats are described next to each test.

use std::path::Path;

fn asset(dir: &str, name: &str) -> Vec<u8> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join(dir)
        .join(name);
    std::fs::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

fn hex(text: &str) -> Vec<u8> {
    assert!(text.len() % 2 == 0, "odd hex length");
    text.as_bytes()
        .chunks_exact(2)
        .map(|p| {
            let s = std::str::from_utf8(p).unwrap();
            u8::from_str_radix(s, 16).unwrap()
        })
        .collect()
}

fn hex_u16(text: &str) -> Vec<u16> {
    assert!(text.len() % 4 == 0, "odd hex length");
    text.as_bytes()
        .chunks_exact(4)
        .map(|p| {
            let s = std::str::from_utf8(p).unwrap();
            u16::from_str_radix(s, 16).unwrap()
        })
        .collect()
}

// ------------------------------------------------------------------ eaidct
//
// `eaidct_golden.txt`, one case per line:
// `case <name> stride=<n> block=<64 x u16 hex> block_after=<64 x u16 hex>
//  out=<8 rows x 8 bytes hex>`

#[test]
fn eaidct_matches_c() {
    use rustmpeg_codecs_video::eaidct::ff_ea_idct_put;

    let txt = String::from_utf8(asset("eaidct", "eaidct_golden.txt")).unwrap();
    let mut cases = 0;
    for line in txt.lines() {
        let mut parts = line.split(' ');
        assert_eq!(parts.next(), Some("case"));
        let name = parts.next().unwrap();
        let stride: usize = parts
            .next()
            .unwrap()
            .strip_prefix("stride=")
            .unwrap()
            .parse()
            .unwrap();
        let block_hex = parts.next().unwrap().strip_prefix("block=").unwrap();
        let after_hex = parts.next().unwrap().strip_prefix("block_after=").unwrap();
        let out_hex = parts.next().unwrap().strip_prefix("out=").unwrap();

        let mut block = [0i16; 64];
        for (i, v) in hex_u16(block_hex).into_iter().enumerate() {
            block[i] = v as i16;
        }
        let after = hex_u16(after_hex);
        let expected = hex(out_hex);
        assert_eq!(expected.len(), 64);

        let mut dst = vec![0u8; stride * 8];
        ff_ea_idct_put(&mut dst, stride, &mut block);

        let got_after: Vec<u16> = block.iter().map(|&v| v as u16).collect();
        assert_eq!(got_after, after, "{name}: block after IDCT");
        for y in 0..8 {
            assert_eq!(
                &dst[y * stride..y * stride + 8],
                &expected[y * 8..y * 8 + 8],
                "{name}: output row {y}"
            );
        }
        cases += 1;
    }
    assert_eq!(cases, 403);
}

#[test]
fn eaidct_short_buffer_never_panics() {
    use rustmpeg_codecs_video::eaidct::ff_ea_idct_put;

    let mut block = [0i16; 64];
    for (i, b) in block.iter_mut().enumerate() {
        *b = (i as i16).wrapping_mul(-977);
    }
    for len in 0..64 {
        let mut dst = vec![0u8; len];
        ff_ea_idct_put(&mut dst, 1, &mut block);
    }
}

// ---------------------------------------------------------------- xvididct
//
// `xvididct_golden.txt`, one case per line:
// `case <n> stride=<n> in=<64 x u16 hex> idct=<64 x u16 hex>
//  put_block=<64 x u16 hex> put=<8 rows x 8 bytes hex> add=<8 x 8 hex>`

fn block_from_hex(text: &str) -> [i16; 64] {
    let mut block = [0i16; 64];
    for (i, v) in hex_u16(text).into_iter().enumerate() {
        block[i] = v as i16;
    }
    block
}

fn block_to_hex(block: &[i16; 64]) -> String {
    block.iter().map(|&v| format!("{:04x}", v as u16)).collect()
}

#[test]
fn xvididct_matches_c() {
    use rustmpeg_codecs_video::xvididct::{ff_xvid_idct, xvid_idct_add, xvid_idct_put};

    let txt = String::from_utf8(asset("xvididct", "xvididct_golden.txt")).unwrap();
    let mut cases = 0;
    for line in txt.lines() {
        let mut parts = line.split(' ');
        assert_eq!(parts.next(), Some("case"));
        let name = parts.next().unwrap();
        let stride: usize = parts
            .next()
            .unwrap()
            .strip_prefix("stride=")
            .unwrap()
            .parse()
            .unwrap();
        let input = block_from_hex(parts.next().unwrap().strip_prefix("in=").unwrap());
        let idct = block_from_hex(parts.next().unwrap().strip_prefix("idct=").unwrap());
        let put_block = block_from_hex(parts.next().unwrap().strip_prefix("put_block=").unwrap());
        let put = hex(parts.next().unwrap().strip_prefix("put=").unwrap());
        let add = hex(parts.next().unwrap().strip_prefix("add=").unwrap());

        let mut b = input;
        ff_xvid_idct(&mut b);
        assert_eq!(block_to_hex(&b), block_to_hex(&idct), "case {name}: idct");

        let mut b = input;
        let mut dst = vec![0x33u8; stride * 8];
        xvid_idct_put(&mut dst, stride, &mut b);
        assert_eq!(
            block_to_hex(&b),
            block_to_hex(&put_block),
            "case {name}: put block"
        );
        for y in 0..8 {
            assert_eq!(
                &dst[y * stride..y * stride + 8],
                &put[y * 8..y * 8 + 8],
                "case {name}: put row {y}"
            );
        }

        let mut b = input;
        let mut dst = vec![0x77u8; stride * 8];
        xvid_idct_add(&mut dst, stride, &mut b);
        for y in 0..8 {
            assert_eq!(
                &dst[y * stride..y * stride + 8],
                &add[y * 8..y * 8 + 8],
                "case {name}: add row {y}"
            );
        }
        cases += 1;
    }
    assert_eq!(cases, 600);
}

#[test]
fn xvididct_short_buffer_never_panics() {
    use rustmpeg_codecs_video::xvididct::{ff_xvid_idct, xvid_idct_add, xvid_idct_put};

    let mut block = [0i16; 64];
    for (i, b) in block.iter_mut().enumerate() {
        *b = (i as i16).wrapping_mul(1237).wrapping_sub(9999);
    }
    for len in 0..80 {
        let mut dst = vec![0u8; len];
        let mut b = block;
        xvid_idct_put(&mut dst, 9, &mut b);
        let mut b = block;
        xvid_idct_add(&mut dst, 9, &mut b);
    }
    ff_xvid_idct(&mut block);
}

// -------------------------------------------------------------- smpte436m
//
// `smpte_golden.txt` lines (one record per line):
// `P <coding> <count> <ret>`
// `V <n> <ret> <anc>`
// `E <n> <need> <got> <bytes hex> <small> <init> [<ret>(<anc>)]...`
// `A <n> <coding> <291m> <sample_count> [<enc ret> <anc> <dec ret> [<291m>]]`
// `X <n> <291m> <ret> [<cc byte>...]`
// `G <n> <anc> <ret> <pkt size> <pkt hex>`
// where <anc> = `line:wt:coding:count:len:payload` (all hex, `:`-separated) and
// <291m> = `did:sdid:data_count:payload`.

fn anc_from_summary(s: &str) -> rustmpeg_codecs_video::smpte_436m::AVSmpte436mCodedAnc {
    use rustmpeg_codecs_video::smpte_436m::{AVSmpte436mCodedAnc, AV_SMPTE_436M_CODED_ANC_PAYLOAD_CAPACITY};
    let mut a = AVSmpte436mCodedAnc::default();
    let parts: Vec<&str> = s.split(':').collect();
    a.line_number = u16::from_str_radix(parts[0], 16).unwrap();
    a.wrapping_type = u32::from_str_radix(parts[1], 16).unwrap() as i32;
    a.payload_sample_coding = u32::from_str_radix(parts[2], 16).unwrap() as i32;
    a.payload_sample_count = u16::from_str_radix(parts[3], 16).unwrap();
    a.payload_array_length = u32::from_str_radix(parts[4], 16).unwrap();
    let bytes = hex(parts[5]);
    let n = bytes.len().min(AV_SMPTE_436M_CODED_ANC_PAYLOAD_CAPACITY);
    a.payload[..n].copy_from_slice(&bytes[..n]);
    a
}

fn anc_summary(a: &rustmpeg_codecs_video::smpte_436m::AVSmpte436mCodedAnc) -> String {
    let mut s = format!(
        "{:04x}:{:02x}:{:02x}:{:04x}:{:08x}:",
        a.line_number, a.wrapping_type as u32 & 0xff, a.payload_sample_coding as u32 & 0xff,
        a.payload_sample_count, a.payload_array_length
    );
    for i in 0..(a.payload_array_length as usize).min(a.payload.len()) {
        s.push_str(&format!("{:02x}", a.payload[i]));
    }
    s
}

fn anc291_from_summary(s: &str) -> rustmpeg_codecs_video::smpte_436m::AVSmpte291mAnc8bit {
    use rustmpeg_codecs_video::smpte_436m::AVSmpte291mAnc8bit;
    let mut a = AVSmpte291mAnc8bit::default();
    let parts: Vec<&str> = s.split(':').collect();
    a.did = u8::from_str_radix(parts[0], 16).unwrap();
    a.sdid_or_dbn = u8::from_str_radix(parts[1], 16).unwrap();
    a.data_count = u8::from_str_radix(parts[2], 16).unwrap();
    let bytes = hex(parts[3]);
    a.payload[..bytes.len()].copy_from_slice(&bytes);
    a
}

fn anc291_summary(a: &rustmpeg_codecs_video::smpte_436m::AVSmpte291mAnc8bit) -> String {
    let mut s = format!("{:02x}:{:02x}:{:02x}:{:02x}:", a.did, a.sdid_or_dbn, a.data_count, a.checksum);
    for i in 0..a.data_count as usize {
        s.push_str(&format!("{:02x}", a.payload[i]));
    }
    s
}

#[test]
fn smpte436m_matches_c() {
    use rustmpeg_codecs_video::smpte_436m::*;
    use rustmpeg_util::AVPacket;

    let txt = String::from_utf8(asset("smpte436m", "smpte_golden.txt")).unwrap();
    let mut lines = txt.lines().peekable();
    let mut p_cases = 0;
    let mut v_cases = 0;
    let mut e_cases = 0;
    let mut a_cases = 0;
    let mut x_cases = 0;
    let mut g_cases = 0;
    let mut last_anc = AVSmpte436mCodedAnc::default();
    let mut pkt = AVPacket::new(&[]);

    while let Some(line) = lines.next() {
        if line.is_empty() {
            continue;
        }
        let mut it = line.split(' ');
        match it.next().unwrap() {
            "P" => {
                let coding: i32 = it.next().unwrap().parse().unwrap();
                let count: u16 = it.next().unwrap().parse().unwrap();
                let ret: i32 = it.next().unwrap().parse().unwrap();
                assert_eq!(
                    av_smpte_436m_coded_anc_payload_size(coding, count),
                    ret,
                    "P {coding} {count}"
                );
                p_cases += 1;
            }
            "V" => {
                it.next().unwrap(); // n
                let ret: i32 = it.next().unwrap().parse().unwrap();
                let anc = anc_from_summary(it.next().unwrap());
                assert_eq!(av_smpte_436m_coded_anc_validate(&anc), ret, "V {}", anc_summary(&anc));
                last_anc = anc;
                v_cases += 1;
            }
            "E" => {
                it.next().unwrap(); // n
                let need: i32 = it.next().unwrap().parse().unwrap();
                assert_eq!(
                    av_smpte_436m_anc_encode(None, 0, 1, std::slice::from_ref(&last_anc)),
                    need
                );
                let got_tok = it.next().unwrap();
                if got_tok == "-" {
                    e_cases += 1;
                    continue;
                }
                let got: i32 = got_tok.parse().unwrap();
                let bytes_hex = it.next().unwrap();
                let small: i32 = it.next().unwrap().parse().unwrap();
                let init: i32 = it.next().unwrap().parse().unwrap();

                let mut buf = vec![0u8; need as usize];
                assert_eq!(
                    av_smpte_436m_anc_encode(Some(&mut buf), need, 1, std::slice::from_ref(&last_anc)),
                    got
                );
                let mut expect = String::new();
                for b in &buf {
                    expect.push_str(&format!("{b:02x}"));
                }
                assert_eq!(expect, bytes_hex, "E bytes for {}", anc_summary(&last_anc));

                let mut small_buf = vec![0u8; need as usize];
                assert_eq!(
                    av_smpte_436m_anc_encode(Some(&mut small_buf), need - 1, 1, std::slice::from_ref(&last_anc)),
                    small
                );

                let mut iter = AVSmpte436mAncIterator {
                    anc_packets_left: 0,
                    size_left: 0,
                    data_left: &[],
                };
                assert_eq!(av_smpte_436m_anc_iter_init(&mut iter, &buf, got), init);
                if init == 0 {
                    loop {
                        let tok = it.next().unwrap();
                        let (ret_s, summary) = match tok.split_once('(') {
                            Some((r, rest)) => (r, Some(rest.trim_end_matches(')'))),
                            None => (tok, None),
                        };
                        let ret: i32 = ret_s.parse().unwrap();
                        let mut anc = AVSmpte436mCodedAnc::default();
                        assert_eq!(av_smpte_436m_anc_iter_next(&mut iter, &mut anc), ret);
                        match summary {
                            Some(s) => assert_eq!(anc_summary(&anc), s),
                            None => assert!(ret < 0),
                        }
                        if ret < 0 {
                            break;
                        }
                    }
                }
                e_cases += 1;
            }
            "A" => {
                it.next().unwrap(); // n
                let coding: i32 = it.next().unwrap().parse().unwrap();
                let anc = anc291_from_summary(it.next().unwrap());
                let sc: i32 = it.next().unwrap().parse().unwrap();
                assert_eq!(av_smpte_291m_anc_8bit_get_sample_count(&anc, coding), sc);
                if sc >= 0 {
                    let er: i32 = it.next().unwrap().parse().unwrap();
                    let out_summary = it.next().unwrap();
                    let dr: i32 = it.next().unwrap().parse().unwrap();
                    let out_expected = anc_from_summary(out_summary);
                    let mut out = AVSmpte436mCodedAnc::default();
                    assert_eq!(
                        av_smpte_291m_anc_8bit_encode(
                            &mut out,
                            out_expected.line_number,
                            1,
                            coding,
                            &anc
                        ),
                        er
                    );
                    assert_eq!(anc_summary(&out), out_summary, "A encode");
                    let mut dec = AVSmpte291mAnc8bit::default();
                    assert_eq!(
                        av_smpte_291m_anc_8bit_decode(
                            &mut dec,
                            coding,
                            out.payload_sample_count,
                            &out.payload
                        ),
                        dr
                    );
                    if dr >= 0 {
                        assert_eq!(anc291_summary(&dec), it.next().unwrap(), "A decode");
                    }
                }
                a_cases += 1;
            }
            "X" => {
                it.next().unwrap(); // n
                let anc = anc291_from_summary(it.next().unwrap());
                let ret: i32 = it.next().unwrap().parse().unwrap();
                let mut cc = [0xEEu8; 255];
                assert_eq!(av_smpte_291m_anc_8bit_extract_cta_708(&anc, Some(&mut cc)), ret);
                if ret > 0 {
                    for i in 0..ret as usize * 3 {
                        let tok = it.next().unwrap();
                        assert_eq!(cc[i], u8::from_str_radix(tok, 16).unwrap(), "X cc[{i}]");
                    }
                }
                x_cases += 1;
            }
            "G" => {
                it.next().unwrap(); // n
                let anc = anc_from_summary(it.next().unwrap());
                let ret: i32 = it.next().unwrap().parse().unwrap();
                let size: i32 = it.next().unwrap().parse().unwrap();
                let data_hex = it.next().unwrap();
                assert_eq!(av_smpte_436m_anc_append(&mut pkt, 1, std::slice::from_ref(&anc)), ret);
                assert_eq!(pkt.size() as i32, size);
                let mut expect = String::new();
                for b in pkt.data() {
                    expect.push_str(&format!("{b:02x}"));
                }
                assert_eq!(expect, data_hex, "G pkt");
                g_cases += 1;
            }
            other => panic!("bad golden record {other}"),
        }
    }
    assert_eq!(p_cases, 14 * 12);
    assert_eq!(v_cases, 160);
    assert_eq!(e_cases, 160);
    assert_eq!(a_cases, 160);
    assert_eq!(x_cases, 12);
    assert_eq!(g_cases, 24);
}

// ------------------------------------------------------------ dvdsub_common
//
// `dvdsub_golden.txt`, one case per line:
// `case <n> <16 x u32 hex>`

#[test]
fn dvdsub_common_matches_c() {
    use rustmpeg_codecs_video::dvdsub_common::ff_dvdsub_parse_palette;

    let txt = String::from_utf8(asset("dvdsub_common", "dvdsub_golden.txt")).unwrap();
    let cases = [
        "0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15",
        "000000,ffffff,112233,445566,778899,aabbcc,ddeeff,010203,040506,070809,0a0b0c,0d0e0f,101112,131415,161718,191a1b",
        "",
        " ",
        "1",
        "1,2",
        "1 2 3 4 5 6 7 8 9 a b c d e f 10",
        "  1 , 2\t,3\n,4,5,6,7,8,9,a,b,c,d,e,f,g",
        "0x10,0X20,0x,0xg,1,2,3,4,5,6,7,8,9,a,b,c",
        "+1,-1,+0x10,-0x10,ffffffff,100000000,fffffffff,1,2,3,4,5,6,7,8",
        "zzz,1,2,3,4,5,6,7,8,9,a,b,c,d,e,f",
        ",,,,,,,,,,,,,,,,1,2,3",
        "123456789abcdef0123456789abcdef0,1,2,3,4,5,6,7,8,9,a,b,c,d,e",
        "-0,0,-0x1,ffffffff,80000000,7fffffff,1,2,3,4,5,6,7,8,9",
        "\t\r\n\u{b}\u{c}1,2,3,4,5,6,7,8,9,a,b,c,d,e,f",
    ];
    let mut n = 0;
    for line in txt.lines() {
        let mut it = line.split(' ');
        assert_eq!(it.next(), Some("case"));
        let idx: usize = it.next().unwrap().parse().unwrap();
        let expect: Vec<u32> = it.map(|t| u32::from_str_radix(t, 16).unwrap()).collect();
        let mut palette = [0xAAu32; 16];
        ff_dvdsub_parse_palette(&mut palette, cases[idx]);
        assert_eq!(palette.to_vec(), expect, "case {idx}");
        n += 1;
    }
    assert_eq!(n, cases.len());
}

#[test]
fn dvdsub_common_odd_inputs_never_panic() {
    use rustmpeg_codecs_video::dvdsub_common::ff_dvdsub_parse_palette;

    for s in ["\u{1F600}", "é,1,2", "0x", "----", "  ,  ,", "ffffffffffffffffff"] {
        let mut palette = [0u32; 16];
        ff_dvdsub_parse_palette(&mut palette, s);
    }
}

#[test]
fn smpte436m_truncated_never_panics() {
    use rustmpeg_codecs_video::smpte_436m::*;

    let mut seed = 0x9e3779b9u32;
    let mut next = move || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed
    };
    for len in 0..80 {
        let data: Vec<u8> = (0..len).map(|_| next() as u8).collect();
        let mut iter = AVSmpte436mAncIterator {
            anc_packets_left: 0,
            size_left: 0,
            data_left: &[],
        };
        if av_smpte_436m_anc_iter_init(&mut iter, &data, len as i32) == 0 {
            loop {
                let mut anc = AVSmpte436mCodedAnc::default();
                if av_smpte_436m_anc_iter_next(&mut iter, &mut anc) < 0 {
                    break;
                }
            }
        }
        let mut anc = AVSmpte291mAnc8bit::default();
        anc.data_count = (len * 3) as u8;
        let _ = av_smpte_291m_anc_8bit_extract_cta_708(&anc, None);
        let mut out = AVSmpte436mCodedAnc::default();
        let _ = av_smpte_436m_anc_encode(Some(&mut []), 0, 0, std::slice::from_ref(&out));
        for coding in 0..=13 {
            let _ = av_smpte_436m_coded_anc_payload_size(coding, len as u16 * 97);
            let _ = av_smpte_291m_anc_8bit_decode(&mut anc, coding, len as u16, &data);
            let _ = av_smpte_291m_anc_8bit_get_sample_count(&anc, coding);
            let _ = av_smpte_291m_anc_8bit_encode(&mut out, 0, 0, coding, &anc);
        }
    }
}
