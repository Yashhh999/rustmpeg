//! Oracle test for the RV20 encoder picture header — the
//! `rustmpeg_codecs_video::rv20enc` port of FFmpeg release/9.1
//! `libavcodec/rv20enc.c`.
//!
//! # Fixtures (embedded as hex, no ffmpeg needed at test time)
//!
//! The golden headers are the first 23 bits of the slice data of the five
//! packets in `tests/rv20/rv20_packets.bin` — real RV20 elementary streams
//! produced by ffmpeg 9.1's `rv20` encoder (64x48 yuv420p, 1 I + 4 P frames,
//! qscale 3/2) and demuxed from RealMedia with the slice-count container
//! stripped.  The fixture container is `u32 count`, `count` x `u32 size`,
//! then the payload blob; each payload is
//! `[0, 01 00 00 00, 00 00 00 00, ES...]` — the `rmdec.c` whole-frame
//! packet (`slice_count - 1`, seq = 1, slice offset = 0, then the ES).
//!
//! The RV20 picture header is 23 bits for `mb_num <= 48` (64x48 = 4x3 = 12
//! macroblocks):
//!
//! ```text
//! pict_type(2) reserved(1) qscale(5) picture_number(8) mba(6) no_rounding(1)
//! ```
//!
//! where `mba` is the release/9.1 *fixed-length* MBA field (6 bits for
//! `mb_num <= 48`), not the H.263 MBA VLC.
//!
//! # Live oracle
//!
//! `live_ffmpeg_oracle` re-runs a system ffmpeg/ffprobe when one is on `PATH`
//! (skipping any binary whose `-version` mentions `rustmpeg`, honouring
//! `ORACLE_FFMPEG` / `ORACLE_FFPROBE`).  It muxes 64x48 yuv420p to
//! RealMedia with the `rv20` encoder (`-q:v 3 -g 5`), demuxes the packets
//! with ffprobe, strips the 9-byte container and compares the picture-header
//! bits.  Skipped when no rv20-capable ffmpeg is present.

use rustmpeg_codecs_video::h263_tables::{AIC_DC_SCALE_TABLE, MPEG1_DC_SCALE_TABLE};
use rustmpeg_codecs_video::mpegvideo_enc::{MPVMainEncContext, Pb};
use rustmpeg_codecs_video::rv20enc::ff_rv20_encode_picture_header;
use std::path::PathBuf;
use std::process::Command;

/// Unhex a string (whitespace and non-hex characters are ignored).
fn unhex(s: &str) -> Vec<u8> {
    let b: Vec<u8> = s.bytes().filter(|c| c.is_ascii_hexdigit()).collect();
    b.chunks(2)
        .map(|c| {
            let hi = (c[0] as char).to_digit(16).unwrap() as u8;
            let lo = (c[1] as char).to_digit(16).unwrap() as u8;
            (hi << 4) | lo
        })
        .collect()
}

/// Compare `nbits` bits (MSB-first) of `ours` against `ff`.
fn assert_bits_eq(ours: &[u8], ff: &[u8], nbits: usize, what: &str) {
    assert!(
        ours.len() * 8 >= nbits && ff.len() * 8 >= nbits,
        "{what}: buffer too short for {nbits} bits"
    );
    for i in 0..nbits {
        let ob = (ours[i / 8] >> (7 - i % 8)) & 1;
        let fb = (ff[i / 8] >> (7 - i % 8)) & 1;
        assert_eq!(ob, fb, "{what}: bit {i} differs");
    }
}

/// One golden packet: the field values the ffmpeg 9.1 encoder used, plus the
/// first 8 bytes of its slice data (the first 23 bits are the header).
struct Packet {
    name: &'static str,
    pict_type: i32,
    qscale: i32,
    picture_number: i32,
    no_rounding: i32,
    es_prefix: &'static str,
}

const HEADER_BITS: usize = 23;

fn packets() -> Vec<Packet> {
    vec![
        // ffmpeg 9.1 -c:v rv20 -q:v 3 -g 5, 64x48 yuv420p, frame 0 (I).
        Packet {
            name: "i_q3",
            pict_type: 1,
            qscale: 3,
            picture_number: 0,
            no_rounding: 0,
            es_prefix: "430000d830143c80",
        },
        Packet {
            name: "p_q2_1",
            pict_type: 2,
            qscale: 2,
            picture_number: 1,
            no_rounding: 0,
            es_prefix: "82010014ff0212a8",
        },
        Packet {
            name: "p_q2_2",
            pict_type: 2,
            qscale: 2,
            picture_number: 2,
            no_rounding: 0,
            es_prefix: "82020014ff2aefbd",
        },
        Packet {
            name: "p_q2_3",
            pict_type: 2,
            qscale: 2,
            picture_number: 3,
            no_rounding: 0,
            es_prefix: "820300149c3b4981",
        },
        Packet {
            name: "p_q2_4",
            pict_type: 2,
            qscale: 2,
            picture_number: 4,
            no_rounding: 0,
            es_prefix: "8204001633df050f",
        },
    ]
}

/// A context shaped exactly like `ff_mpv_encode_init`'s `AV_CODEC_ID_RV20`
/// arm leaves it (64x48, 4x3 MBs, `modified_quant = h263_aic = loop_filter
/// = 1`, `me.unrestricted_mv = 0`).
fn rv20_ctx(pict_type: i32, qscale: i32, picture_number: i32, no_rounding: i32) -> MPVMainEncContext {
    let mut m = MPVMainEncContext::default();
    let s = &mut m.s;
    s.c.width = 64;
    s.c.height = 48;
    s.c.mb_width = 4;
    s.c.mb_height = 3;
    s.c.mb_num = 12;
    s.c.low_delay = 1;
    s.c.pict_type = pict_type;
    s.c.qscale = qscale;
    s.c.no_rounding = no_rounding;
    s.picture_number = picture_number;
    s.f_code = 1;
    s.modified_quant = 1;
    s.loop_filter = 1;
    s.me.unrestricted_mv = 0;
    s.alt_inter_vlc = 0;
    s.umvplus = 0;
    s.pb = Pb::with_size(64);
    m
}

/// Encode the header and return `(bytes, bit_count)`.
fn encode_header(m: &mut MPVMainEncContext) -> (Vec<u8>, usize) {
    let ret = ff_rv20_encode_picture_header(m);
    assert_eq!(ret, 0, "ff_rv20_encode_picture_header");
    let nbits = m.s.pb.put_bits_count() as usize;
    m.s.pb.flush_put_bits();
    (m.s.pb.output().to_vec(), nbits)
}

// ---------------------------------------------------------------------------
// Embedded ffmpeg 9.1 fixture
// ---------------------------------------------------------------------------

#[test]
fn rv20_picture_header_matches_ffmpeg91() {
    for pkt in packets() {
        let mut m = rv20_ctx(
            pkt.pict_type,
            pkt.qscale,
            pkt.picture_number,
            pkt.no_rounding,
        );
        let (got, nbits) = encode_header(&mut m);
        assert_eq!(nbits, HEADER_BITS, "{}: header bit count", pkt.name);
        let want = unhex(pkt.es_prefix);
        assert_bits_eq(
            &got,
            &want,
            HEADER_BITS,
            &format!("{}: picture header", pkt.name),
        );
        // Side effects: h263_aic + DC scale table selection.  Compare
        // contents, not pointer identity (`&CONST` is const-promoted).
        let want_aic = i32::from(pkt.pict_type == 1);
        assert_eq!(m.s.c.h263_aic, want_aic, "{}: h263_aic", pkt.name);
        if want_aic != 0 {
            assert_eq!(
                *m.s.c.y_dc_scale_table,
                AIC_DC_SCALE_TABLE,
                "{}: y_dc_scale_table",
                pkt.name
            );
            assert_eq!(
                *m.s.c.c_dc_scale_table,
                AIC_DC_SCALE_TABLE,
                "{}: c_dc_scale_table",
                pkt.name
            );
        } else {
            assert_eq!(
                *m.s.c.y_dc_scale_table,
                MPEG1_DC_SCALE_TABLE,
                "{}: y_dc_scale_table",
                pkt.name
            );
            assert_eq!(
                *m.s.c.c_dc_scale_table,
                MPEG1_DC_SCALE_TABLE,
                "{}: c_dc_scale_table",
                pkt.name
            );
        }
        // mb_x/mb_y are reset before the MBA write.
        assert_eq!((m.s.c.mb_x, m.s.c.mb_y), (0, 0), "{}: mb_x/mb_y", pkt.name);
    }
}

/// The embedded hex must agree with the real ffmpeg 9.1 fixture blob
/// `tests/rv20/rv20_packets.bin` (provenance / drift guard).
#[test]
fn rv20_fixture_provenance() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("rv20")
        .join("rv20_packets.bin");
    let blob = std::fs::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    assert!(blob.len() >= 4);
    let count = u32::from_le_bytes(blob[0..4].try_into().unwrap()) as usize;
    let mut sizes = Vec::with_capacity(count);
    for i in 0..count {
        let o = 4 + 4 * i;
        sizes.push(u32::from_le_bytes(blob[o..o + 4].try_into().unwrap()) as usize);
    }
    let mut off = 4 + 4 * count;
    let pkts: Vec<Vec<u8>> = sizes
        .iter()
        .map(|&sz| {
            let p = blob[off..off + sz].to_vec();
            off += sz;
            p
        })
        .collect();
    assert_eq!(off, blob.len(), "fixture blob size");

    let want = packets();
    assert_eq!(pkts.len(), want.len(), "packet count");
    for (pkt, w) in pkts.iter().zip(want.iter()) {
        // rmdec.c whole-frame container: [0, 01 00 00 00, 00 00 00 00, ES].
        assert!(pkt.len() >= 9, "{}: packet too short", w.name);
        assert_eq!(pkt[0], 0, "{}: slice_count-1", w.name);
        assert_eq!(&pkt[1..5], &[1, 0, 0, 0], "{}: seq", w.name);
        assert_eq!(&pkt[5..9], &[0, 0, 0, 0], "{}: slice offset", w.name);
        let es = &pkt[9..];
        let embedded = unhex(w.es_prefix);
        assert_bits_eq(
            es,
            &embedded,
            HEADER_BITS,
            &format!("{}: fixture vs embedded", w.name),
        );
    }
}

// ---------------------------------------------------------------------------
// release/9.1 ff_h263_encode_mba fixed-length table (known-answer vectors)
// ---------------------------------------------------------------------------

/// `ff_mba_max = [47, 98, 395, 1583, 6335, 9215]`
/// `ff_mba_length = [6, 7, 9, 11, 13, 14, 14]`.
#[test]
fn rv20_mba_length_boundaries() {
    let cases: &[(i32, i32)] = &[
        (1, 6),
        (48, 6),
        (49, 7),
        (99, 7),
        (100, 9),
        (396, 9),
        (397, 11),
        (1584, 11),
        (1585, 13),
        (6336, 13),
        (6337, 14),
        (9216, 14),
        (9217, 14),
    ];
    for &(mb_num, len) in cases {
        let mut m = rv20_ctx(1, 3, 0, 0);
        m.s.c.mb_num = mb_num;
        m.s.c.mb_width = 1;
        m.s.c.mb_height = mb_num;
        let (_, nbits) = encode_header(&mut m);
        assert_eq!(
            nbits,
            17 + len as usize,
            "mb_num {mb_num}: mba length (17 = 2+1+5+8+1)"
        );
    }
}

/// The picture header resets `mb_x`/`mb_y` to 0 before the MBA write, so the
/// MBA field is always value 0 (its width still comes from `mb_num`).
#[test]
fn rv20_mba_pos_value() {
    // mb_num=12 -> 6 bits; mb_pos is always 0 in the picture header.
    let mut m = rv20_ctx(1, 3, 0, 0);
    m.s.c.mb_x = 3;
    m.s.c.mb_y = 2;
    let (got, nbits) = encode_header(&mut m);
    assert_eq!(nbits, HEADER_BITS);
    assert_bits_eq(&got, &unhex("430000"), HEADER_BITS, "mba pos 0");
    assert_eq!((m.s.c.mb_x, m.s.c.mb_y), (0, 0));
}

// ---------------------------------------------------------------------------
// Live oracle (system ffmpeg/ffprobe 9.1, when available)
// ---------------------------------------------------------------------------

fn version_string(path: &std::path::Path) -> Option<String> {
    let out = Command::new(path).arg("-version").output().ok()?;
    let mut s = String::from_utf8_lossy(&out.stdout).into_owned();
    s.push_str(&String::from_utf8_lossy(&out.stderr));
    Some(s)
}

/// Walk `PATH` for the first binary that looks like the requested tool and
/// whose `-version` does not mention `rustmpeg`.  `ORACLE_<TOOL>` overrides.
fn find_tool(tool: &str, names: &[&str]) -> Option<PathBuf> {
    if let Ok(p) = std::env::var(format!("ORACLE_{tool}")) {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Some(pb);
        }
    }
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        for name in names {
            let cand = dir.join(name);
            if cand.is_file() {
                if let Some(ver) = version_string(&cand) {
                    if ver.to_lowercase().contains("rustmpeg") {
                        continue;
                    }
                    if ver.contains("ffmpeg version") || ver.contains("ffprobe version") {
                        return Some(cand);
                    }
                }
            }
        }
    }
    None
}

fn has_rv20_encoder(ff: &std::path::Path) -> bool {
    Command::new(ff)
        .args(["-hide_banner", "-encoders"])
        .output()
        .map(|o| {
            String::from_utf8_lossy(&o.stdout)
                .lines()
                .any(|l| l.split_whitespace().any(|w| w == "rv20"))
        })
        .unwrap_or(false)
}

/// Minimal bit reader over the ES.
struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }
    fn bits(&mut self, n: usize) -> u32 {
        let mut v = 0u32;
        for _ in 0..n {
            let byte = self.data.get(self.pos / 8).copied().unwrap_or(0);
            v = (v << 1) | u32::from((byte >> (7 - self.pos % 8)) & 1);
            self.pos += 1;
        }
        v
    }
}

/// Parse the 23-bit RV20 header fields (64x48 -> 6-bit MBA).
fn parse_rv20_header(es: &[u8]) -> Option<(i32, i32, i32, i32)> {
    let mut br = BitReader::new(es);
    let pict = br.bits(2);
    let reserved = br.bits(1);
    let q = br.bits(5);
    let pn = br.bits(8);
    let _mba = br.bits(6);
    let nr = br.bits(1);
    if pict == 0 || pict > 3 || reserved != 0 || q == 0 || q > 31 {
        return None;
    }
    Some((pict as i32, q as i32, pn as i32, nr as i32))
}

/// Extract the `"data": "hex"` fields from ffprobe's JSON packet dump.
fn parse_json_packet_data(json: &str) -> Vec<Vec<u8>> {
    let bytes = json.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while let Some(pos) = json[i..].find("\"data\"") {
        let mut j = i + pos + 6;
        while j < bytes.len() && (bytes[j] as char).is_whitespace() {
            j += 1;
        }
        if j >= bytes.len() || bytes[j] != b':' {
            i = j;
            continue;
        }
        j += 1;
        while j < bytes.len() && (bytes[j] as char).is_whitespace() {
            j += 1;
        }
        if j >= bytes.len() || bytes[j] != b'"' {
            i = j;
            continue;
        }
        j += 1;
        let start = j;
        while j < bytes.len() && bytes[j] != b'"' {
            j += 1;
        }
        let hex: String = json[start..j].chars().filter(|c| c.is_ascii_hexdigit()).collect();
        if hex.len() % 2 == 0 {
            out.push(unhex(&hex));
        }
        i = j + 1;
    }
    out
}

#[test]
fn live_ffmpeg_oracle() {
    let Some(ff) = find_tool("FFMPEG", &["ffmpeg.exe", "ffmpeg"]) else {
        eprintln!("rv20 live oracle: no ffmpeg on PATH (skipped)");
        return;
    };
    let Some(ver) = version_string(&ff) else {
        eprintln!("rv20 live oracle: ffmpeg -version failed (skipped)");
        return;
    };
    if ver.to_lowercase().contains("rustmpeg") {
        eprintln!("rv20 live oracle: ffmpeg is a rustmpeg build (skipped)");
        return;
    }
    if !has_rv20_encoder(&ff) {
        eprintln!(
            "rv20 live oracle: {} has no rv20 encoder (skipped)\n{}",
            ff.display(),
            ver.lines().next().unwrap_or("")
        );
        return;
    }

    // 64x48 yuv420p, 5 frames (1 I + 4 P), deterministic gradient.
    let (w, h, nframes) = (64usize, 48usize, 5usize);
    let mut yuv = Vec::with_capacity(w * h * 3 / 2 * nframes);
    for f in 0..nframes {
        for y in 0..h {
            for x in 0..w {
                yuv.push(((x * 4 + y * 2 + f * 32) & 0xff) as u8);
            }
        }
        for _ in 0..(w / 2) * (h / 2) * 2 {
            yuv.push(128);
        }
    }

    let dir = std::env::temp_dir().join(format!("rustmpeg_rv20_oracle_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let inp = dir.join("in.yuv");
    let rm = dir.join("out.rm");
    std::fs::write(&inp, &yuv).unwrap();

    let status = Command::new(&ff)
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "yuv420p",
            "-s",
            "64x48",
            "-r",
            "25",
            "-i",
            inp.to_str().unwrap(),
            "-c:v",
            "rv20",
            "-q:v",
            "3",
            "-g",
            "5",
            "-threads",
            "1",
            "-f",
            "rm",
            rm.to_str().unwrap(),
        ])
        .status();
    if !matches!(status, Ok(s) if s.success()) {
        eprintln!("rv20 live oracle: ffmpeg encode failed (skipped)");
        let _ = std::fs::remove_dir_all(&dir);
        return;
    }

    let Some(ffp) = find_tool("FFPROBE", &["ffprobe.exe", "ffprobe"]) else {
        eprintln!("rv20 live oracle: no ffprobe on PATH (skipped)");
        let _ = std::fs::remove_dir_all(&dir);
        return;
    };
    let out = Command::new(&ffp)
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_packets",
            "-show_data",
            "-of",
            "json",
            rm.to_str().unwrap(),
        ])
        .output();
    let Ok(out) = out else {
        eprintln!("rv20 live oracle: ffprobe failed (skipped)");
        let _ = std::fs::remove_dir_all(&dir);
        return;
    };
    if !out.status.success() {
        eprintln!("rv20 live oracle: ffprobe status (skipped)");
        let _ = std::fs::remove_dir_all(&dir);
        return;
    }
    let json = String::from_utf8_lossy(&out.stdout);
    let raw_pkts = parse_json_packet_data(&json);
    if raw_pkts.is_empty() {
        eprintln!("rv20 live oracle: no packets parsed (skipped)");
        let _ = std::fs::remove_dir_all(&dir);
        return;
    }

    let mut compared = 0;
    for pkt in &raw_pkts {
        // Strip the rmdec.c whole-frame container.
        let es: &[u8] = if pkt.len() >= 9
            && pkt[0] == 0
            && pkt[1] == 1
            && pkt[2] == 0
            && pkt[3] == 0
            && pkt[4] == 0
            && pkt[5] == 0
            && pkt[6] == 0
            && pkt[7] == 0
            && pkt[8] == 0
        {
            &pkt[9..]
        } else {
            pkt
        };
        let Some((pict, q, pn, nr)) = parse_rv20_header(es) else {
            continue;
        };
        let mut m = rv20_ctx(pict, q, pn, nr);
        let (got, nbits) = encode_header(&mut m);
        assert_eq!(nbits, HEADER_BITS, "live: header bit count");
        assert_bits_eq(&got, es, HEADER_BITS, "live: ffmpeg picture header");
        compared += 1;
    }
    let _ = std::fs::remove_dir_all(&dir);
    if compared == 0 {
        // Container layout differed from the expected rmdec.c whole-frame
        // form (e.g. a different ffmpeg version); treat as a skip rather
        // than a failure — the embedded fixture already covers the bits.
        eprintln!("rv20 live oracle: no packet matched the RV20 header layout (skipped)");
        return;
    }
    eprintln!("rv20 live oracle: {} packets matched", compared);
}
