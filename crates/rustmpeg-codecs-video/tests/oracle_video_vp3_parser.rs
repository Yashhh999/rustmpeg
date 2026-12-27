//! Oracle tests for the VP3 / Theora / VP6 parser
//! (`crates/rustmpeg-codecs-video/src/vp3_parser.rs`, a literal port of
//! `libavcodec/vp3_parser.c`, FFmpeg release/9.1).
//!
//! The C parser is a stateless pass-through that only derives
//! `AVCodecParserContext.pict_type` from the first byte:
//!
//! * THEORA: `(buf[0] & 0x40) ? P : I`
//! * VP3 / VP6 / VP6F / VP6A (and any other id): `(buf[0] & 0x80) ? P : I`
//!
//! Oracles used here:
//!
//! 1. **C source (authoritative)** - exhaustive first-byte sweeps encode the
//!    C body exactly, for every handled codec id and for the empty EOF buffer.
//! 2. **Real FFmpeg-generated data** - the committed libtheora packets of
//!    `tests/theora_basic_packets.hex` (produced by system FFmpeg 9.1) are fed
//!    through the parser; bytes pass through unchanged and pict_type follows
//!    the C formula.
//! 3. **The real framework** - `av_parser_parse2()` (the `parser.c` port) is
//!    driven with the `ff_vp3_parser` descriptor.
//! 4. **Live system FFmpeg 9.1** (best effort, skipped when unavailable) - a
//!    Theora clip is encoded with `libtheora`, demuxed with `ffprobe`, and the
//!    parser's pict_type is compared with ffprobe's decoded frame pict_type.
//!    For Theora the keyframe flag (bit 0x40) coincides with the decoder's
//!    I/P, so this is a valid external oracle. PATH is walked for the real
//!    binaries, skipping `target/` dirs and any binary whose `-version`
//!    mentions "rustmpeg".
//!
//! Note: the parser's pict_type is a header-bit heuristic, NOT the decoder's
//! real picture type. The live comparison is only valid for Theora (no B
//! frames, keyframe flag == bit 0x40); it is deliberately not done for VP6.

use rustmpeg_codec_core::avcodec::avcodec_alloc_context3;
use rustmpeg_codec_core::codec_id::{
    AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_H264, AV_CODEC_ID_NONE, AV_CODEC_ID_THEORA, AV_CODEC_ID_VP3,
    AV_CODEC_ID_VP6, AV_CODEC_ID_VP6A, AV_CODEC_ID_VP6F,
};
use rustmpeg_codec_core::parser::{
    ParserRegistry, av_parser_init, av_parser_parse2,
};
use rustmpeg_codecs_video::vp3_parser::{
    AV_PICTURE_TYPE_I, AV_PICTURE_TYPE_P, FF_VP3_PARSER, VP3_PARSER_CODEC_IDS, VP3_PARSER_NAME,
    Vp3Parser,
};
use std::path::{Path, PathBuf};
use std::process::Command;

/// Decode a hex string (whitespace / newlines ignored).
fn hex_bytes(s: &str) -> Vec<u8> {
    let mut out = Vec::new();
    let mut hi: Option<u8> = None;
    for c in s.bytes() {
        let v = match c {
            b'0'..=b'9' => c - b'0',
            b'a'..=b'f' => c - b'a' + 10,
            b'A'..=b'F' => c - b'A' + 10,
            _ => continue,
        };
        match hi {
            None => hi = Some(v),
            Some(h) => {
                out.push((h << 4) | v);
                hi = None;
            }
        }
    }
    out
}

/// The C body's pict_type decision, as an independent reference.
fn c_pict_type(codec_id: i32, buf: &[u8]) -> i32 {
    let b0 = buf.first().copied().unwrap_or(0);
    if codec_id == AV_CODEC_ID_THEORA {
        if b0 & 0x40 != 0 { AV_PICTURE_TYPE_P } else { AV_PICTURE_TYPE_I }
    } else if b0 & 0x80 != 0 {
        AV_PICTURE_TYPE_P
    } else {
        AV_PICTURE_TYPE_I
    }
}

const HANDLED: [i32; 5] = [
    AV_CODEC_ID_THEORA,
    AV_CODEC_ID_VP3,
    AV_CODEC_ID_VP6,
    AV_CODEC_ID_VP6F,
    AV_CODEC_ID_VP6A,
];

/// A small crafted fixture (hex): a Theora-style keyframe prefix followed by
/// an inter-frame prefix, plus trailing bytes that must be ignored.
const CRAFTED_FIXTURE_HEX: &str = concat!(
    "25b5b861d4af0716", // keyframe-ish first byte 0x25 (bit 0x40 clear)
    "65b5b848b3e87838", // inter-ish first byte 0x65 (bit 0x40 set)
    "a500",             // 0xa5: bit 0x80 set, bit 0x40 clear
    "45ff",             // 0x45: bit 0x40 set, bit 0x80 clear
    "00",               // 0x00
    "80",               // 0x80
    "c0",               // 0xc0
);

// ---------------------------------------------------------------------------
// 1. C-source known-answer oracles (exhaustive).
// ---------------------------------------------------------------------------

#[test]
fn c_semantics_exhaustive_first_byte() {
    for &codec in &HANDLED {
        for b0 in 0u16..=0xff {
            let buf = [b0 as u8];
            let mut pt = -12345i32;
            let ret = Vp3Parser::parse_fields(codec, &buf, &mut pt);
            assert_eq!(ret, 1, "codec {codec} byte {b0:#04x}: return");
            assert_eq!(
                pt,
                c_pict_type(codec, &buf),
                "codec {codec} byte {b0:#04x}: pict_type"
            );
            // Also exercise the multi-byte path: only buf[0] matters.
            let mut buf2 = vec![b0 as u8, 0xff, 0x00, 0x7f];
            let mut pt2 = -12345i32;
            let ret2 = Vp3Parser::parse_fields(codec, &buf2, &mut pt2);
            assert_eq!(ret2, 4);
            assert_eq!(pt2, c_pict_type(codec, &buf2));
        }
    }
}

#[test]
fn c_semantics_empty_is_dummy_zero() {
    for &codec in &HANDLED {
        let mut pt = -12345i32;
        let ret = Vp3Parser::parse_fields(codec, &[], &mut pt);
        assert_eq!(ret, 0, "codec {codec}: empty return");
        assert_eq!(pt, AV_PICTURE_TYPE_I, "codec {codec}: empty -> I");
    }
    // A codec the parser is not registered for still takes the else branch.
    let mut pt = -12345i32;
    assert_eq!(Vp3Parser::parse_fields(AV_CODEC_ID_H264, &[0x80], &mut pt), 1);
    assert_eq!(pt, AV_PICTURE_TYPE_P);
    let mut pt = -12345i32;
    assert_eq!(Vp3Parser::parse_fields(AV_CODEC_ID_NONE, &[0x40], &mut pt), 1);
    assert_eq!(pt, AV_PICTURE_TYPE_I); // 0x40 only matters for THEORA
}

#[test]
fn crafted_fixture_hex() {
    let data = hex_bytes(CRAFTED_FIXTURE_HEX);
    // 8 + 8 + 2 + 2 + 1 + 1 + 1 bytes.
    assert_eq!(data.len(), 23);
    for &codec in &HANDLED {
        let mut pt = -12345i32;
        let ret = Vp3Parser::parse_fields(codec, &data, &mut pt);
        assert_eq!(ret, data.len() as i32);
        assert_eq!(pt, c_pict_type(codec, &data));
    }
    // Spot-check the exact bytes (first group and start of the second).
    assert_eq!(&data[0..2], &[0x25, 0xb5]);
    assert_eq!(&data[8..10], &[0x65, 0xb5]);
    assert_eq!(&data[16..18], &[0xa5, 0x00]);
}

// ---------------------------------------------------------------------------
// 2. Descriptor (ff_vp3_parser).
// ---------------------------------------------------------------------------

#[test]
fn descriptor_codec_list_and_name() {
    assert_eq!(
        FF_VP3_PARSER.codec_ids,
        [
            AV_CODEC_ID_THEORA,
            AV_CODEC_ID_VP3,
            AV_CODEC_ID_VP6,
            AV_CODEC_ID_VP6F,
            AV_CODEC_ID_VP6A,
            AV_CODEC_ID_NONE,
            AV_CODEC_ID_NONE,
        ]
    );
    assert_eq!(FF_VP3_PARSER.name, VP3_PARSER_NAME);
    assert_eq!(VP3_PARSER_NAME, "vp3");
    assert_eq!(VP3_PARSER_CODEC_IDS, HANDLED);
    for &id in &HANDLED {
        assert!(FF_VP3_PARSER.handles(id), "descriptor handles {id}");
    }
    // PARSER_CODEC_LIST pads codec_ids[7] with AV_CODEC_ID_NONE, so the raw
    // `contains` membership also reports NONE (the framework guards NONE in
    // av_parser_init). Any unrelated id is not handled.
    assert!(FF_VP3_PARSER.handles(AV_CODEC_ID_NONE));
    assert!(!FF_VP3_PARSER.handles(AV_CODEC_ID_H264));
}

// ---------------------------------------------------------------------------
// 3. Real framework (av_parser_parse2) pass-through.
// ---------------------------------------------------------------------------

fn drive_framework(codec: i32, chunks: &[&[u8]]) -> (Vec<Vec<u8>>, Vec<i32>, Vec<i32>) {
    let mut reg = ParserRegistry::new();
    reg.register(FF_VP3_PARSER);
    let mut s = av_parser_init(&reg, codec).expect("av_parser_init");
    let mut avctx = avcodec_alloc_context3(None);
    avctx.codec_type = AVMEDIA_TYPE_VIDEO;
    avctx.codec_id = codec;

    let mut packets = Vec::new();
    let mut picts = Vec::new();
    let mut consumed_all = Vec::new();
    for chunk in chunks {
        // The pass-through parser consumes the whole chunk in one call.
        let (consumed, pkt) =
            av_parser_parse2(&mut s, &mut avctx, chunk, 0, 0, 0).expect("parse2");
        picts.push(s.pict_type);
        consumed_all.push(consumed);
        if let Some(p) = pkt {
            packets.push(p.data().to_vec());
        }
        assert_eq!(
            consumed as usize,
            chunk.len(),
            "pass-through consumes the whole chunk"
        );
    }
    // EOF flush.
    let (consumed, pkt) = av_parser_parse2(&mut s, &mut avctx, &[], 0, 0, 0).expect("flush");
    assert_eq!(consumed, 0);
    assert!(pkt.is_none());
    (packets, picts, consumed_all)
}

#[test]
fn framework_passthrough_all_codecs() {
    let buf: Vec<u8> = hex_bytes("25b5b861d4af07162be98c600cc20a2222f2073efa05af89");
    for &codec in &HANDLED {
        // Whole buffer in one call.
        let (packets, picts, consumed) = drive_framework(codec, &[&buf]);
        assert_eq!(consumed, vec![buf.len() as i32]);
        assert_eq!(packets.len(), 1);
        assert_eq!(packets[0], buf);
        assert_eq!(picts[0], c_pict_type(codec, &buf));

        // Byte-at-a-time: each byte is its own packet (pass-through parser).
        let mut reg = ParserRegistry::new();
        reg.register(FF_VP3_PARSER);
        let mut s = av_parser_init(&reg, codec).expect("init");
        let mut avctx = avcodec_alloc_context3(None);
        avctx.codec_type = AVMEDIA_TYPE_VIDEO;
        avctx.codec_id = codec;
        let mut out = Vec::new();
        for b in &buf {
            let (consumed, pkt) =
                av_parser_parse2(&mut s, &mut avctx, &[*b], 0, 0, 0).expect("parse2");
            assert_eq!(consumed, 1);
            if let Some(p) = pkt {
                out.push(p.data().to_vec());
            }
        }
        let joined: Vec<u8> = out.into_iter().flatten().collect();
        assert_eq!(joined, buf, "codec {codec}: byte-at-a-time pass-through");
    }
}

// ---------------------------------------------------------------------------
// 4. Real libtheora packets (committed hex, generated by system FFmpeg 9.1).
// ---------------------------------------------------------------------------

#[test]
fn real_theora_packets_passthrough_and_pict_type() {
    let raw = include_str!("theora_basic_packets.hex");
    let packets: Vec<Vec<u8>> = raw
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| hex_bytes(l.trim()))
        .collect();
    assert!(!packets.is_empty(), "fixture has packets");
    for (i, pkt) in packets.iter().enumerate() {
        let mut pt = -12345i32;
        let ret = Vp3Parser::parse_fields(AV_CODEC_ID_THEORA, pkt, &mut pt);
        assert_eq!(ret, pkt.len() as i32, "packet {i}: consumed");
        assert_eq!(pt, c_pict_type(AV_CODEC_ID_THEORA, pkt), "packet {i}: pict_type");
        // Real Theora: first byte bit 0x40 == keyframe flag == decoder I/P.
        let expect = if pkt[0] & 0x40 != 0 {
            AV_PICTURE_TYPE_P
        } else {
            AV_PICTURE_TYPE_I
        };
        assert_eq!(pt, expect, "packet {i}: Theora keyframe heuristic");
    }
    // The committed clip alternates keyframe / inter frames.
    let types: Vec<i32> = packets
        .iter()
        .map(|p| c_pict_type(AV_CODEC_ID_THEORA, p))
        .collect();
    assert_eq!(types[0], AV_PICTURE_TYPE_I);
    assert_eq!(types[1], AV_PICTURE_TYPE_P);
}

// ---------------------------------------------------------------------------
// 5. Live system FFmpeg 9.1 oracle (best effort).
// ---------------------------------------------------------------------------

/// Walk `PATH` for `name`, skipping `target/` dirs and any binary whose
/// `-version` mentions "rustmpeg". `FFMPEG` / `FFPROBE` env vars override.
fn system_oracle(name: &str) -> Option<PathBuf> {
    let envvar = name.to_ascii_uppercase();
    if let Some(p) = std::env::var_os(&envvar) {
        return Some(PathBuf::from(p));
    }
    let exe = if cfg!(windows) {
        format!("{name}.exe")
    } else {
        name.to_string()
    };
    for dir in std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default()) {
        let cand = dir.join(exe.as_str());
        if cand.components().any(|c| c.as_os_str() == "target") || !cand.is_file() {
            continue;
        }
        if let Ok(out) = Command::new(&cand).arg("-version").output() {
            let v = String::from_utf8_lossy(&out.stdout).to_ascii_lowercase();
            if v.contains("rustmpeg") {
                continue;
            }
        }
        return Some(cand);
    }
    None
}

fn is_hexdump_line(line: &str) -> bool {
    let b = line.as_bytes();
    b.len() >= 10 && b[8] == b':' && b[9] == b' ' && b[..8].iter().all(|c| c.is_ascii_hexdigit())
}

fn hex_val(c: u8) -> Option<u8> {
    match c {
        b'0'..=b'9' => Some(c - b'0'),
        b'a'..=b'f' => Some(c - b'a' + 10),
        b'A'..=b'F' => Some(c - b'A' + 10),
        _ => None,
    }
}

/// Parse one `00000000: 1fa9 a40f ...  ascii` hexdump line.
fn parse_hexdump_line(line: &str) -> Vec<u8> {
    let rest = &line[10..];
    // The hex region ends at the first double space (the ascii separator);
    // within it, groups are single-space separated.
    let hexregion = match rest.find("  ") {
        Some(i) => &rest[..i],
        None => rest,
    };
    let compact: Vec<u8> = hexregion
        .bytes()
        .filter(|c| *c != b' ')
        .collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i + 1 < compact.len() {
        if let (Some(hi), Some(lo)) = (hex_val(compact[i]), hex_val(compact[i + 1])) {
            out.push((hi << 4) | lo);
        }
        i += 2;
    }
    out
}

/// Demux the video packets of `file` as raw bytes via `ffprobe -show_data`.
fn ffprobe_packets(ffprobe: &Path, file: &Path) -> Option<Vec<Vec<u8>>> {
    let out = Command::new(ffprobe)
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_packets",
            "-show_data",
            "-of",
            "default=nw=1",
        ])
        .arg(file)
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let mut packets: Vec<Vec<u8>> = Vec::new();
    let mut cur: Option<Vec<u8>> = None;
    for line in text.lines() {
        let line = line.trim_end_matches('\r');
        if line.starts_with("size=") {
            if let Some(p) = cur.take() {
                packets.push(p);
            }
            cur = Some(Vec::new());
        } else if is_hexdump_line(line) {
            if let Some(c) = cur.as_mut() {
                c.extend_from_slice(&parse_hexdump_line(line));
            }
        }
    }
    if let Some(p) = cur.take() {
        packets.push(p);
    }
    Some(packets)
}

/// Decoded frame pict_type sequence via `ffprobe -show_frames`.
fn ffprobe_frame_pict_types(ffprobe: &Path, file: &Path) -> Option<Vec<String>> {
    let out = Command::new(ffprobe)
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "frame=pict_type",
            "-of",
            "csv=p=0",
        ])
        .arg(file)
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    Some(
        String::from_utf8_lossy(&out.stdout)
            .lines()
            .map(|l| l.trim().to_string())
            .filter(|l| !l.is_empty())
            .collect(),
    )
}

#[test]
fn live_ffmpeg_theora_pict_type_and_passthrough() {
    let Some(ffmpeg) = system_oracle("ffmpeg") else {
        eprintln!("skip: no system ffmpeg on PATH");
        return;
    };
    let Some(ffprobe) = system_oracle("ffprobe") else {
        eprintln!("skip: no system ffprobe on PATH");
        return;
    };
    // Require the libtheora encoder.
    let has_theora = Command::new(&ffmpeg)
        .args(["-hide_banner", "-encoders"])
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).contains("libtheora"))
        .unwrap_or(false);
    if !has_theora {
        eprintln!("skip: libtheora encoder unavailable");
        return;
    }

    let tmp = std::env::temp_dir().join(format!(
        "rustmpeg_vp3_parser_live_{}.ogv",
        std::process::id()
    ));
    let enc = Command::new(&ffmpeg)
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=64x48:rate=5",
            "-frames:v",
            "6",
            "-c:v",
            "libtheora",
            "-qscale:v",
            "5",
            "-y",
        ])
        .arg(&tmp)
        .status();
    match enc {
        Ok(st) if st.success() => {}
        _ => {
            eprintln!("skip: Theora encode failed");
            let _ = std::fs::remove_file(&tmp);
            return;
        }
    }

    let packets = ffprobe_packets(&ffprobe, &tmp);
    let frames = ffprobe_frame_pict_types(&ffprobe, &tmp);
    let _ = std::fs::remove_file(&tmp);
    let (Some(packets), Some(frames)) = (packets, frames) else {
        eprintln!("skip: ffprobe could not demux/decode the generated clip");
        return;
    };

    assert!(!packets.is_empty(), "no packets demuxed");
    assert_eq!(
        packets.len(),
        frames.len(),
        "Theora: one packet per frame ({:?} vs {:?})",
        packets.len(),
        frames.len()
    );

    for (i, pkt) in packets.iter().enumerate() {
        assert!(!pkt.is_empty(), "packet {i} empty");
        // Pass-through: our parser consumes and returns the whole packet.
        let mut pt = -12345i32;
        let ret = Vp3Parser::parse_fields(AV_CODEC_ID_THEORA, pkt, &mut pt);
        assert_eq!(ret, pkt.len() as i32, "packet {i}: consumed");
        // External oracle: ffprobe's decoded frame pict_type. For Theora the
        // keyframe flag (bit 0x40) is exactly the decoder I/P distinction.
        let want = match frames[i].as_str() {
            "I" => AV_PICTURE_TYPE_I,
            "P" => AV_PICTURE_TYPE_P,
            other => panic!("packet {i}: unexpected ffprobe pict_type {other}"),
        };
        assert_eq!(
            pt, want,
            "packet {i}: parser pict_type {:?} != ffprobe frame {:?}",
            pt, frames[i]
        );
    }
    eprintln!(
        "live FFmpeg 9.1 Theora oracle: {} packets, pict_type matches ffprobe",
        packets.len()
    );
}
