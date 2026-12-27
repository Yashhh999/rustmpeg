//! Differential oracle test for the AV1 Annex B / low overhead OBU demuxers
//! ported from FFmpeg release/9.1 (`libavformat/av1dec.c`, `ff_av1_demuxer`
//! "av1" and `ff_obu_demuxer` "obu").
//!
//! Fixtures are real AV1 streams generated with the system ffmpeg 9.1
//! (Gyan full build, libaom-av1):
//!
//! * `one.obu` / `two.obu` - low overhead OBU streams (1 / 2 temporal
//!   units) written by `ffmpeg -f obu`.
//! * `one.av1` / `two.av1` - the same streams framed as AV1 Annex B
//!   (temporal_unit_size / frame_unit_size / obu_unit_size leb128, one
//!   frame unit per temporal unit).
//!
//! The demuxer-owned observables are compared against live `ffprobe -f obu`
//! / `-f av1` output when a system ffprobe 9.1 is on PATH (candidates whose
//! `-version` mentions "rustmpeg" are skipped; `ORACLE_FFPROBE` overrides).
//! Timestamps, durations and the KEY flag are added by libavformat's
//! demux.c / parser layer, not by the demuxer, so they are not compared.
//!
//! The packet payloads are the merged temporal units: for these streams the
//! `av1_frame_merge` bitstream filter re-emits the OBUs byte-identically
//! (they already carry size fields), so the demuxed packet data equals the
//! concatenation of the input OBUs of the temporal unit.

use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_AV1};
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_formats_raw::av1dec::{annexb_probe, obu_probe, Av1Demuxer, ObuDemuxer};
use rustmpeg_util::{AVERROR_EOF, AV_NOPTS_VALUE, AVRational};

use std::process::Command;

// ---------------------------------------------------------------------------
// fixtures (hex)
// ---------------------------------------------------------------------------

/// One temporal unit: TD + sequence header + one FRAME OBU (16x16,
/// libaom-av1, ffmpeg 9.1 Gyan build).
const ONE_OBU: &str = "12000a0c200000019ff9b5f24043400832f8021000c00020861828bae8c4329e23cceb1561c5f3f290802b370af1f7f036648aa8d9ac5bb33906d294949899177d1122286b3d88bee607a2cd425b5dea8c5d705d19984bbcfb6ac76415e430f4fe8fffccdc7308e28c693eee1f987873eed420cc015d0a92c519c507265396b18fcdbe935e2ac6e6e85c87a5a27a382c9188adad2b4b43eeacb49699abb5c1bfff1072c7584b400e1fcb757d94299e099e9a9c6b9a8111fbf88d61abdf57e4e6506817a5b389ef163fb24c52a9fab04839c0c7bd8d8cb4f54447a35be02a6a277f618f10dfaac2d42d607a55f355d1ed7dfac76d332e7fd40ef6e1440729a33636881cdefd91912686539a31ed4f0db3bad7aed5d49201841f259c4f7c8b46633e78db8e03054603695c8160a12fabfbde2da421e1b8314075b2353646afc7d7b18ec29222aebec1e1027b54af62f26f97b991b8810c4ebcae1a56a6e44d1dd6f38eb18cb9d09fe589a1cf6e92a163aeda10b390afcb88b78602830e59450a85834ad336f98db64af5b420";
/// The same stream framed as AV1 Annex B.
const ONE_AV1: &str = "91038f030212000e0a0c200000019ff9b5f240434008fb0232f8021000c00020861828bae8c4329e23cceb1561c5f3f290802b370af1f7f036648aa8d9ac5bb33906d294949899177d1122286b3d88bee607a2cd425b5dea8c5d705d19984bbcfb6ac76415e430f4fe8fffccdc7308e28c693eee1f987873eed420cc015d0a92c519c507265396b18fcdbe935e2ac6e6e85c87a5a27a382c9188adad2b4b43eeacb49699abb5c1bfff1072c7584b400e1fcb757d94299e099e9a9c6b9a8111fbf88d61abdf57e4e6506817a5b389ef163fb24c52a9fab04839c0c7bd8d8cb4f54447a35be02a6a277f618f10dfaac2d42d607a55f355d1ed7dfac76d332e7fd40ef6e1440729a33636881cdefd91912686539a31ed4f0db3bad7aed5d49201841f259c4f7c8b46633e78db8e03054603695c8160a12fabfbde2da421e1b8314075b2353646afc7d7b18ec29222aebec1e1027b54af62f26f97b991b8810c4ebcae1a56a6e44d1dd6f38eb18cb9d09fe589a1cf6e92a163aeda10b390afcb88b78602830e59450a85834ad336f98db64af5b420";
/// Two temporal units: TD + SEQ + FRAME, then TD + FRAME.
const TWO_OBU: &str = "12000a0c200000019ff9b5f240434008329f031000bc8082031824bae8c45032cd9366141ab61266ad4f959cdd29c6eef800178c3e8dee36827352608d3ab51141be76f9357f289fad9c96fe1ccac874eb59db0980881eee6000ab169f9d5bf30d7b9108e7dae2f6be6350f8a307c8a456bfff95ff0dae7f3a07dd3918d5228ba626ddaa1349e6eb36974ce6f307fdfb5857509953d1859923554438fcdb3184d021f6721fee765f18d47cdf42be214c4c389a96fadcd625234d0bdc3496dfc745480401e3a4b44155b933b7dd51d38d4917bb8dcc50b5ebef5e438b038c0f23ba3d68290007113c4c2e8ad4b2b3c2950bc8fb678b91319c514692a6b6611aa95a0677282297abd389ee33a9a2029019c756a17a47faf133360e7b9a35c865120a8743738bfb3018e23c887b9f0d388be8885cd33220b0b11ba196d5813f06651237c4fe231df3fe16657bac2cb05464eeaabeb6ac841b2de52ea64a99cb93ffb276a4cd1c45fdd2973808a7c06df331819017acc58b9dc2509cb6f242b20074b0d0e88ef49315d5b4fa529a3a9c0f9194432d1b073c10b3bf9872572bd9d12e35d555c429de65a0e1380cdee3ccccbb6f60120032643003c080000006c00061831828bae200c979a67b7611a0736010e7b8d6dc46b1d3a047206f652e897235fa64d52a53bef614fbe6c20a4739a9e77c6a6a01da95e097766368928e335ef94a17b1393a045479678e7d62f7d6435c86265fe8d00c222cb22b";
const TWO_AV1: &str = "b803b6030212000e0a0c200000019ff9b5f240434008a203329f031000bc8082031824bae8c45032cd9366141ab61266ad4f959cdd29c6eef800178c3e8dee36827352608d3ab51141be76f9357f289fad9c96fe1ccac874eb59db0980881eee6000ab169f9d5bf30d7b9108e7dae2f6be6350f8a307c8a456bfff95ff0dae7f3a07dd3918d5228ba626ddaa1349e6eb36974ce6f307fdfb5857509953d1859923554438fcdb3184d021f6721fee765f18d47cdf42be214c4c389a96fadcd625234d0bdc3496dfc745480401e3a4b44155b933b7dd51d38d4917bb8dcc50b5ebef5e438b038c0f23ba3d68290007113c4c2e8ad4b2b3c2950bc8fb678b91319c514692a6b6611aa95a0677282297abd389ee33a9a2029019c756a17a47faf133360e7b9a35c865120a8743738bfb3018e23c887b9f0d388be8885cd33220b0b11ba196d5813f06651237c4fe231df3fe16657bac2cb05464eeaabeb6ac841b2de52ea64a99cb93ffb276a4cd1c45fdd2973808a7c06df331819017acc58b9dc2509cb6f242b20074b0d0e88ef49315d5b4fa529a3a9c0f9194432d1b073c10b3bf9872572bd9d12e35d555c429de65a0e1380cdee3ccccbb6f606b6a0212006632643003c080000006c00061831828bae200c979a67b7611a0736010e7b8d6dc46b1d3a047206f652e897235fa64d52a53bef614fbe6c20a4739a9e77c6a6a01da95e097766368928e335ef94a17b1393a045479678e7d62f7d6435c86265fe8d00c222cb22b";

fn hex(s: &str) -> Vec<u8> {
    let s = s.trim();
    assert_eq!(s.len() % 2, 0, "odd hex length");
    (0..s.len() / 2)
        .map(|i| u8::from_str_radix(&s[i * 2..i * 2 + 2], 16).unwrap())
        .collect()
}

// ---------------------------------------------------------------------------
// demuxer driver
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
struct OutPacket {
    data: Vec<u8>,
    pos: i64,
    stream_index: i32,
}

#[derive(Debug)]
struct OutStream {
    codec_type: i32,
    codec_id: i32,
    time_base: AVRational,
    avg_frame_rate: AVRational,
    pts_wrap_bits: i32,
}

fn demux<D: InputFormat>(mut demux: D, data: &[u8]) -> (i32, OutStream, Vec<OutPacket>) {
    let probe = demux.probe(data);
    let mut ctx = AVFormatContext::new("test");
    let mut io = MemoryIo::from_slice(data);
    demux
        .read_header(&mut ctx, &mut io)
        .expect("read_header");
    let st = &ctx.streams[0];
    let stream = OutStream {
        codec_type: st.codecpar.codec_type,
        codec_id: st.codecpar.codec_id,
        time_base: st.time_base,
        avg_frame_rate: st.avg_frame_rate,
        pts_wrap_bits: st.pts_wrap_bits,
    };
    let mut packets = Vec::new();
    loop {
        match demux.read_packet(&mut ctx, &mut io) {
            Ok(pkt) => packets.push(OutPacket {
                data: pkt.data().to_vec(),
                pos: pkt.pos,
                stream_index: pkt.stream_index,
            }),
            Err(e) => {
                assert_eq!(e, AVERROR_EOF, "terminal error");
                break;
            }
        }
    }
    (probe, stream, packets)
}

// ---------------------------------------------------------------------------
// live ffprobe oracle
// ---------------------------------------------------------------------------

/// Locate the system ffprobe 9.1.  Cargo prepends the workspace
/// `target/debug` directory (which contains this project's own ffprobe
/// shim) to PATH, so candidates are probed and the first one whose
/// `-version` does not mention "rustmpeg" wins.  `ORACLE_FFPROBE`
/// overrides.
fn system_ffprobe() -> Option<std::path::PathBuf> {
    if let Some(p) = std::env::var_os("ORACLE_FFPROBE") {
        return Some(p.into());
    }
    let exe = if cfg!(windows) { "ffprobe.exe" } else { "ffprobe" };
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        let cand = dir.join(exe);
        if !cand.is_file() {
            continue;
        }
        let Ok(out) = Command::new(&cand).arg("-version").output() else {
            continue;
        };
        let text = String::from_utf8_lossy(&out.stdout);
        if text.contains("ffprobe version") && !text.contains("rustmpeg") {
            return Some(cand);
        }
    }
    None
}

/// One `[PACKET]` section of the ffprobe reference.
#[derive(Debug, Default, Clone)]
struct RefPacket {
    stream_index: i32,
    size: usize,
    pos: Option<i64>,
}

/// Parsed `ffprobe -show_packets -show_streams -show_format` output.
#[derive(Debug, Default)]
struct Reference {
    packets: Vec<RefPacket>,
    streams: Vec<Vec<(String, String)>>,
}

fn parse_num(v: &str) -> Option<i64> {
    if v == "N/A" {
        None
    } else {
        Some(v.parse().unwrap_or_else(|e| panic!("{v}: {e}")))
    }
}

fn parse_reference(text: &str) -> Reference {
    let mut r = Reference::default();
    #[derive(PartialEq)]
    enum Mode {
        None,
        Packet,
        Stream,
    }
    let mut mode = Mode::None;
    let mut pkt = RefPacket::default();
    let mut stream: Vec<(String, String)> = Vec::new();
    for line in text.lines() {
        match line {
            "[PACKET]" => {
                pkt = RefPacket::default();
                mode = Mode::Packet;
            }
            "[/PACKET]" => {
                r.packets.push(std::mem::take(&mut pkt));
                mode = Mode::None;
            }
            "[STREAM]" => {
                stream.clear();
                mode = Mode::Stream;
            }
            "[/STREAM]" => {
                r.streams.push(std::mem::take(&mut stream));
                mode = Mode::None;
            }
            "[FORMAT]" | "[/FORMAT]" | "[SIDE_DATA]" | "[/SIDE_DATA]" => mode = Mode::None,
            _ => {
                if let Some((k, v)) = line.split_once('=') {
                    match mode {
                        Mode::Packet => match k {
                            "stream_index" => pkt.stream_index = v.parse().unwrap(),
                            "size" => pkt.size = v.parse().unwrap(),
                            "pos" => pkt.pos = parse_num(v),
                            _ => {}
                        },
                        Mode::Stream => stream.push((k.to_string(), v.to_string())),
                        Mode::None => {}
                    }
                }
            }
        }
    }
    r
}

impl Reference {
    fn stream_field(&self, idx: usize, key: &str) -> Option<&str> {
        self.streams
            .get(idx)?
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    }
}

/// Run the system ffprobe on `path` with the given demuxer name and return
/// the parsed reference, or None when no oracle is available.
fn ffprobe_reference(ffprobe: &std::path::Path, fmt: &str, path: &str) -> Option<Reference> {
    let out = Command::new(ffprobe)
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            fmt,
            "-show_packets",
            "-show_streams",
            "-show_format",
            path,
        ])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    Some(parse_reference(&String::from_utf8_lossy(&out.stdout)))
}

/// Write `data` to a temp file and return its path.
fn write_temp(name: &str, data: &[u8]) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join("rustmpeg_av1dec_oracle");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(name);
    std::fs::write(&path, data).unwrap();
    path
}

// ---------------------------------------------------------------------------
// tests
// ---------------------------------------------------------------------------

#[test]
fn probe_scores() {
    assert_eq!(annexb_probe(&hex(ONE_AV1)), 51);
    assert_eq!(annexb_probe(&hex(TWO_AV1)), 51);
    assert_eq!(obu_probe(&hex(ONE_OBU)), 51);
    assert_eq!(obu_probe(&hex(TWO_OBU)), 51);
    // Empty / non-AV1 input.
    assert_eq!(annexb_probe(&[]), 0);
    assert_eq!(obu_probe(&[]), 0);
    assert_eq!(annexb_probe(&[0u8; 64]), 0);
    assert_eq!(obu_probe(&[0u8; 64]), 0);
}

#[test]
fn header_fields() {
    for (name, data) in [
        ("one.obu", hex(ONE_OBU)),
        ("one.av1", hex(ONE_AV1)),
        ("two.obu", hex(TWO_OBU)),
        ("two.av1", hex(TWO_AV1)),
    ] {
        let (_probe, stream, _) = if name.ends_with(".obu") {
            demux(ObuDemuxer::new(), &data)
        } else {
            demux(Av1Demuxer::new(), &data)
        };
        assert_eq!(stream.codec_type, AVMEDIA_TYPE_VIDEO, "{name}");
        assert_eq!(stream.codec_id, AV_CODEC_ID_AV1, "{name}");
        assert_eq!(stream.time_base, AVRational::new(1, 1_200_000), "{name}");
        assert_eq!(stream.pts_wrap_bits, 64, "{name}");
        assert_eq!(stream.avg_frame_rate, AVRational::new(25, 1), "{name}");
    }
}

#[test]
fn demux_one_and_two_units() {
    // One temporal unit: the merged packet is the whole OBU stream.
    let one_obu = hex(ONE_OBU);
    let (_, _, pkts) = demux(ObuDemuxer::new(), &one_obu);
    assert_eq!(pkts.len(), 1);
    assert_eq!(pkts[0].data, one_obu);
    assert_eq!(pkts[0].pos, 0);
    assert_eq!(pkts[0].stream_index, 0);

    let one_av1 = hex(ONE_AV1);
    let (_, _, pkts) = demux(Av1Demuxer::new(), &one_av1);
    assert_eq!(pkts.len(), 1);
    assert_eq!(pkts[0].data, one_obu);
    assert_eq!(pkts[0].pos, 0);

    // Two temporal units: 434 + 104 bytes.
    let two_obu = hex(TWO_OBU);
    let (_, _, pkts) = demux(ObuDemuxer::new(), &two_obu);
    assert_eq!(pkts.len(), 2);
    assert_eq!(pkts[0].data.len(), 434);
    assert_eq!(pkts[0].pos, 0);
    assert_eq!(pkts[1].data.len(), 104);
    assert_eq!(pkts[1].pos, 434);
    assert_eq!(pkts[1].data, two_obu[434..]);

    let two_av1 = hex(TWO_AV1);
    let (_, _, pkts) = demux(Av1Demuxer::new(), &two_av1);
    assert_eq!(pkts.len(), 2);
    assert_eq!(pkts[0].data.len(), 434);
    assert_eq!(pkts[0].pos, 0);
    assert_eq!(pkts[1].data.len(), 104);
    assert_eq!(pkts[1].pos, 442);
    assert_eq!(pkts[1].data, two_obu[434..]);
}

#[test]
fn truncated_inputs() {
    // A truncated Annex B stream (cut in the middle of the FRAME OBU) is
    // invalid data, not EOF: the temporal unit declares more bytes than
    // are present.
    let mut data = hex(ONE_AV1);
    data.truncate(data.len() - 10);
    let mut ctx = AVFormatContext::new("trunc");
    let mut io = MemoryIo::from_slice(&data);
    let mut demux = Av1Demuxer::new();
    demux.read_header(&mut ctx, &mut io).unwrap();
    let err = demux.read_packet(&mut ctx, &mut io).unwrap_err();
    assert_eq!(err, rustmpeg_util::AVERROR_INVALIDDATA);

    // A truncated OBU stream (cut in the middle of the FRAME OBU): the OBU
    // header declares more bytes than are present.
    let mut data = hex(ONE_OBU);
    data.truncate(data.len() - 10);
    let mut ctx = AVFormatContext::new("trunc");
    let mut io = MemoryIo::from_slice(&data);
    let mut demux = ObuDemuxer::new();
    demux.read_header(&mut ctx, &mut io).unwrap();
    let err = demux.read_packet(&mut ctx, &mut io).unwrap_err();
    assert_eq!(err, rustmpeg_util::AVERROR_INVALIDDATA);
}

#[test]
fn empty_input_eof() {
    // An empty Annex B stream is a clean EOF (no temporal unit started).
    let mut ctx = AVFormatContext::new("empty");
    let mut io = MemoryIo::from_slice(&[]);
    let mut demux = Av1Demuxer::new();
    demux.read_header(&mut ctx, &mut io).unwrap();
    assert!(matches!(
        demux.read_packet(&mut ctx, &mut io),
        Err(AVERROR_EOF)
    ));

    let mut ctx = AVFormatContext::new("empty");
    let mut io = MemoryIo::from_slice(&[]);
    let mut demux = ObuDemuxer::new();
    demux.read_header(&mut ctx, &mut io).unwrap();
    assert!(matches!(
        demux.read_packet(&mut ctx, &mut io),
        Err(AVERROR_EOF)
    ));
}

#[test]
fn oracle_ffprobe_packets() {
    let Some(ffprobe) = system_ffprobe() else {
        eprintln!("no system ffprobe 9.1 on PATH; skipping CLI oracle");
        return;
    };
    eprintln!("oracle ffprobe: {}", ffprobe.display());

    let cases: &[(&str, &str, &str)] = &[
        ("one.obu", "obu", ONE_OBU),
        ("one.av1", "av1", ONE_AV1),
        ("two.obu", "obu", TWO_OBU),
        ("two.av1", "av1", TWO_AV1),
    ];
    for (name, fmt, hexdata) in cases {
        let data = hex(hexdata);
        let path = write_temp(name, &data);
        let Some(reference) = ffprobe_reference(&ffprobe, fmt, path.to_str().unwrap()) else {
            eprintln!("{name}: ffprobe failed; skipping");
            continue;
        };
        let (_probe, _stream, packets) = if *fmt == "obu" {
            demux(ObuDemuxer::new(), &data)
        } else {
            demux(Av1Demuxer::new(), &data)
        };
        assert_eq!(
            packets.len(),
            reference.packets.len(),
            "{name}: packet count"
        );
        for (i, (pkt, r)) in packets.iter().zip(reference.packets.iter()).enumerate() {
            assert_eq!(pkt.data.len(), r.size, "{name}: packet {i} size");
            assert_eq!(pkt.stream_index, r.stream_index, "{name}: packet {i} stream");
            assert_eq!(pkt.pos, r.pos.unwrap_or(-1), "{name}: packet {i} pos");
        }
        // Stream fields the demuxer owns.
        assert_eq!(
            reference.stream_field(0, "codec_name"),
            Some("av1"),
            "{name}: codec_name"
        );
        assert_eq!(
            reference.stream_field(0, "time_base"),
            Some("1/1200000"),
            "{name}: time_base"
        );
        assert_eq!(
            reference.stream_field(0, "avg_frame_rate"),
            Some("25/1"),
            "{name}: avg_frame_rate"
        );
    }
}

#[test]
fn oracle_ffprobe_payload_hash() {
    // The demuxed packet payload must be byte-identical to the OBU bytes
    // ffprobe reports (ffprobe -show_data_hash md5).  This cross-checks the
    // av1_frame_merge re-serialization against the real bitstream filter.
    let Some(ffprobe) = system_ffprobe() else {
        eprintln!("no system ffprobe 9.1 on PATH; skipping CLI oracle");
        return;
    };
    let cases: &[(&str, &str, &str)] = &[
        ("one.obu", "obu", ONE_OBU),
        ("two.obu", "obu", TWO_OBU),
        ("one.av1", "av1", ONE_AV1),
        ("two.av1", "av1", TWO_AV1),
    ];
    for (name, fmt, hexdata) in cases {
        let data = hex(hexdata);
        let path = write_temp(name, &data);
        let out = Command::new(&ffprobe)
            .args([
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                fmt,
                "-show_packets",
                "-show_data_hash",
                "md5",
                path.to_str().unwrap(),
            ])
            .output()
            .ok()
            .unwrap_or_else(|| panic!("{name}: spawn ffprobe"));
        assert!(out.status.success(), "{name}: ffprobe failed");
        let text = String::from_utf8_lossy(&out.stdout);
        let mut hashes = Vec::new();
        for line in text.lines() {
            if let Some(v) = line.strip_prefix("data_hash=") {
                hashes.push(v.trim_start_matches("MD5:").to_string());
            }
        }
        let (_probe, _stream, packets) = if *fmt == "obu" {
            demux(ObuDemuxer::new(), &data)
        } else {
            demux(Av1Demuxer::new(), &data)
        };
        assert_eq!(packets.len(), hashes.len(), "{name}: packet count");
        for (i, (pkt, hash)) in packets.iter().zip(hashes.iter()).enumerate() {
            let md5 = md5_hex(&pkt.data);
            assert_eq!(&md5, hash, "{name}: packet {i} payload md5");
        }
    }
}

/// Minimal MD5 (RFC 1321) over the packet payload, for the ffprobe
/// `-show_data_hash md5` comparison.
fn md5_hex(data: &[u8]) -> String {
    const S: [u32; 64] = [
        7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 5, 9, 14, 20, 5, 9, 14, 20,
        5, 9, 14, 20, 5, 9, 14, 20, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23,
        6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21,
    ];
    const K: [u32; 64] = [
        0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee, 0xf57c0faf, 0x4787c62a, 0xa8304613,
        0xfd469501, 0x698098d8, 0x8b44f7af, 0xffff5bb1, 0x895cd7be, 0x6b901122, 0xfd987193,
        0xa679438e, 0x49b40821, 0xf61e2562, 0xc040b340, 0x265e5a51, 0xe9b6c7aa, 0xd62f105d,
        0x02441453, 0xd8a1e681, 0xe7d3fbc8, 0x21e1cde6, 0xc33707d6, 0xf4d50d87, 0x455a14ed,
        0xa9e3e905, 0xfcefa3f8, 0x676f02d9, 0x8d2a4c8a, 0xfffa3942, 0x8771f681, 0x6d9d6122,
        0xfde5380c, 0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70, 0x289b7ec6, 0xeaa127fa,
        0xd4ef3085, 0x04881d05, 0xd9d4d039, 0xe6db99e5, 0x1fa27cf8, 0xc4ac5665, 0xf4292244,
        0x432aff97, 0xab9423a7, 0xfc93a039, 0x655b59c3, 0x8f0ccc92, 0xffeff47d, 0x85845dd1,
        0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1, 0xf7537e82, 0xbd3af235, 0x2ad7d2bb,
        0xeb86d391,
    ];
    let mut a0: u32 = 0x67452301;
    let mut b0: u32 = 0xefcdab89;
    let mut c0: u32 = 0x98badcfe;
    let mut d0: u32 = 0x10325476;

    let mut msg = data.to_vec();
    let bit_len = (data.len() as u64).wrapping_mul(8);
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_le_bytes());

    for chunk in msg.chunks(64) {
        let mut m = [0u32; 16];
        for (i, w) in m.iter_mut().enumerate() {
            *w = u32::from_le_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        let (mut a, mut b, mut c, mut d) = (a0, b0, c0, d0);
        for i in 0..64 {
            let (f, g) = match i / 16 {
                0 => ((b & c) | (!b & d), i),
                1 => ((d & b) | (!d & c), (5 * i + 1) % 16),
                2 => (b ^ c ^ d, (3 * i + 5) % 16),
                _ => (c ^ (b | !d), (7 * i) % 16),
            };
            let tmp = d;
            d = c;
            c = b;
            b = b.wrapping_add(
                a.wrapping_add(f)
                    .wrapping_add(K[i])
                    .wrapping_add(m[g])
                    .rotate_left(S[i]),
            );
            a = tmp;
        }
        a0 = a0.wrapping_add(a);
        b0 = b0.wrapping_add(b);
        c0 = c0.wrapping_add(c);
        d0 = d0.wrapping_add(d);
    }
    let mut out = String::new();
    for v in [a0, b0, c0, d0] {
        for b in v.to_le_bytes() {
            out.push_str(&format!("{b:02x}"));
        }
    }
    out
}

// Keep the AV_NOPTS_VALUE import used (the demuxer leaves pts/dts at NOPTS).
#[test]
fn packets_have_no_timestamps() {
    let data = hex(ONE_OBU);
    let mut ctx = AVFormatContext::new("test");
    let mut io = MemoryIo::from_slice(&data);
    let mut demux = ObuDemuxer::new();
    demux.read_header(&mut ctx, &mut io).unwrap();
    let pkt = demux.read_packet(&mut ctx, &mut io).unwrap();
    assert_eq!(pkt.pts, AV_NOPTS_VALUE);
    assert_eq!(pkt.dts, AV_NOPTS_VALUE);
}


