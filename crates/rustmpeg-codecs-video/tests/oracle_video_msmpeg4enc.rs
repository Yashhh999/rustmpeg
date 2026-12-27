//! Oracle tests for the MSMPEG4 encoder backend (`msmpeg4enc.rs`).
//!
//! The reference is the system **FFmpeg 9.1** encoders `msmpeg4v2`,
//! `msmpeg4` (v3) and `wmv1`.  What is compared bit-for-bit is the
//! *picture header* / *extension header* that those encoders emit for the
//! first I-frame of a stream.  That header is a pure function of the codec
//! configuration (MSMPEG4 version, quantiser, geometry, framerate,
//! bitrate) and not of the pixel data, so we rebuild the identical
//! `MPVMainEncContext` and compare the exact header bits our writers
//! produce against the reference.  The macroblock payload that follows the
//! header depends on the generic DCT/quantiser core (`mpegvideo_enc.rs`)
//! and is deliberately out of scope here.
//!
//! Reference layout (verified by decoding the system ffmpeg output):
//!
//! * MSMPEG4v2 I-frame: `[pict_type-1:2][qscale:5][0x16+mb_height/slice_height:5]`
//!   = 12 bits.
//! * MSMPEG4v3 I-frame: the 12 bits above, then
//!   `[code012(rl_chroma)][code012(rl_table)][dc_table_index:1]`.  For the
//!   first frame `last_non_b_pict_type != I` forces `rl_table=2`,
//!   `rl_chroma=1`, i.e. `"11" "10" 1` -> 17 bits.
//! * WMV1 I-frame: the 12 bits, then the extension header
//!   `[fps:5][bitrate/1024:11][flipflop_rounding:1]`, then a
//!   `per_mb_rl_table` bit when `bit_rate > MBAC_BITRATE`, then the v3
//!   suffix -> 35 bits.
//!
//! Reproduce a reference (example, WMV1 64x48 q2):
//! ```text
//! ffmpeg -f rawvideo -pix_fmt yuv420p -s 64x48 -r 25 -i in.yuv \
//!        -c:v wmv1 -q:v 2 -map 0:v -f avi w1.avi
//! ffprobe -v error -select_streams v:0 -show_packets -show_data -of json w1.avi
//! ```
//! The first 35 bits of packet 0 are the WMV1 I-frame header.  The
//! embedded `ref_prefix` fixtures below are the first bytes of those
//! packet-0 bitstreams (generated with the commands above).
//!
//! A secondary oracle re-encodes live with the system ffmpeg/ffprobe
//! (located by walking `PATH`, skipping any binary whose `-version`
//! mentions "rustmpeg") and compares against the same writers.

use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_MSMPEG4V2, AV_CODEC_ID_MSMPEG4V3, AV_CODEC_ID_WMV1,
};
use rustmpeg_codecs_video::mpegvideo_enc::{MPVMainEncContext, Pb};
use rustmpeg_codecs_video::msmpeg4enc::{
    ff_msmpeg4_coded_block_pred, ff_msmpeg4_encode_ext_header, ff_msmpeg4_pred_dc,
    msmpeg4_encode_picture_header, msmpeg4v2_encode_motion,
};
use rustmpeg_util::AVRational;

// The crate keeps these private; mirror the upstream values here.
const AV_PICTURE_TYPE_I: i32 = 1;
const AV_PICTURE_TYPE_NONE: i32 = 0;
const MSMP4_V2: i32 = 2;
const MSMP4_V3: i32 = 3;
const MSMP4_WMV1: i32 = 4;
const MBAC_BITRATE: i64 = 50 * 1024;

/// One reference configuration.  `ref_prefix` is the hex of the first bytes
/// of the system ffmpeg 9.1 packet 0; `want_bits` is the exact header length.
struct Case {
    name: &'static str,
    /// Name of the system ffmpeg encoder (secondary oracle only).
    ffmpeg_codec: &'static str,
    codec_id: i32,
    version: i32,
    qscale: i32,
    w: i32,
    h: i32,
    bit_rate: i64,
    /// Extra system-ffmpeg arguments (e.g. `-b:v 100k`).
    extra: &'static [&'static str],
    ref_prefix: &'static str,
    want_bits: usize,
}

const CASES: &[Case] = &[
    Case {
        name: "m2_64x48_q2",
        ffmpeg_codec: "msmpeg4v2",
        codec_id: AV_CODEC_ID_MSMPEG4V2,
        version: MSMP4_V2,
        qscale: 2,
        w: 64,
        h: 48,
        bit_rate: 200_000,
        extra: &[],
        ref_prefix: "0575f9808225a33b",
        want_bits: 12,
    },
    Case {
        name: "m2_64x48_q31",
        ffmpeg_codec: "msmpeg4v2",
        codec_id: AV_CODEC_ID_MSMPEG4V2,
        version: MSMP4_V2,
        qscale: 31,
        w: 64,
        h: 48,
        bit_rate: 200_000,
        extra: &[],
        ref_prefix: "3f7bf30ff40fec3f",
        want_bits: 12,
    },
    // Odd geometry: the I-frame header does not carry mb_width/mb_height
    // (0x16 + mb_height/slice_height is always 0x17), so it matches the
    // 64x48 reference.
    Case {
        name: "m2_66x50_q2",
        ffmpeg_codec: "msmpeg4v2",
        codec_id: AV_CODEC_ID_MSMPEG4V2,
        version: MSMP4_V2,
        qscale: 2,
        w: 66,
        h: 50,
        bit_rate: 200_000,
        extra: &[],
        ref_prefix: "0575f9808225a33b",
        want_bits: 12,
    },
    Case {
        name: "m3_64x48_q2",
        ffmpeg_codec: "msmpeg4",
        codec_id: AV_CODEC_ID_MSMPEG4V3,
        version: MSMP4_V3,
        qscale: 2,
        w: 64,
        h: 48,
        bit_rate: 200_000,
        extra: &[],
        ref_prefix: "057bb833984112d1",
        want_bits: 17,
    },
    Case {
        name: "m3_64x48_q31",
        ffmpeg_codec: "msmpeg4",
        codec_id: AV_CODEC_ID_MSMPEG4V3,
        version: MSMP4_V3,
        qscale: 31,
        w: 64,
        h: 48,
        bit_rate: 200_000,
        extra: &[],
        ref_prefix: "3f7bb1178cf09ea7",
        want_bits: 17,
    },
    Case {
        name: "w1_64x48_q2",
        ffmpeg_codec: "wmv1",
        codec_id: AV_CODEC_ID_WMV1,
        version: MSMP4_WMV1,
        qscale: 2,
        w: 64,
        h: 48,
        bit_rate: 200_000,
        extra: &[],
        ref_prefix: "057c8c3aee0ce625",
        want_bits: 35,
    },
    Case {
        name: "w1_64x48_q31",
        ffmpeg_codec: "wmv1",
        codec_id: AV_CODEC_ID_WMV1,
        version: MSMP4_WMV1,
        qscale: 31,
        w: 64,
        h: 48,
        bit_rate: 200_000,
        extra: &[],
        ref_prefix: "3f7c8c3aec393e98",
        want_bits: 35,
    },
    // inter_intra_pred / per_mb_rl_table path: bit_rate > MBAC_BITRATE.
    Case {
        name: "w1_64x48_100k",
        ffmpeg_codec: "wmv1",
        codec_id: AV_CODEC_ID_WMV1,
        version: MSMP4_WMV1,
        qscale: 2,
        w: 64,
        h: 48,
        bit_rate: 100_000,
        extra: &["-b:v", "100k"],
        ref_prefix: "057c861aee0ce625",
        want_bits: 35,
    },
    Case {
        name: "w1_96x80_q2",
        ffmpeg_codec: "wmv1",
        codec_id: AV_CODEC_ID_WMV1,
        version: MSMP4_WMV1,
        qscale: 2,
        w: 96,
        h: 80,
        bit_rate: 200_000,
        extra: &[],
        ref_prefix: "057c8c3aee0ce625",
        want_bits: 35,
    },
];

fn hex_bytes(s: &str) -> Vec<u8> {
    let s = s.trim();
    (0..s.len())
        .step_by(2)
        .filter_map(|i| u8::from_str_radix(s.get(i..i + 2)?, 16).ok())
        .collect()
}

/// Build the `MPVMainEncContext` the generic core would present to
/// `msmpeg4_encode_picture_header` for the first I-frame of a stream.
///
/// `last_non_b_pict_type` is `AV_PICTURE_TYPE_NONE` (0) on the first frame
/// (it is only updated after a frame is encoded), which is what makes
/// `find_best_tables` force `rl_table=2` / `rl_chroma=1`.
fn build_header_ctx(c: &Case) -> MPVMainEncContext {
    let mut m = MPVMainEncContext::default();
    m.s.c.msmpeg4_version = c.version;
    m.s.c.pict_type = AV_PICTURE_TYPE_I;
    m.s.c.qscale = c.qscale;
    m.s.c.width = c.w;
    m.s.c.height = c.h;
    m.s.c.mb_width = (c.w + 15) / 16;
    m.s.c.mb_height = (c.h + 15) / 16;
    m.last_non_b_pict_type = AV_PICTURE_TYPE_NONE;
    m.bit_rate = c.bit_rate;
    m.s.c.avctx.bit_rate = c.bit_rate;
    m.s.c.avctx.framerate = AVRational::new(25, 1);
    m.s.c.avctx.time_base = AVRational::new(1, 25);
    m.s.flipflop_rounding = 1;
    m.s.pb = Pb::with_size(256);
    m
}

/// Run the picture-header writer and return `(bytes, bit_count)`.
fn write_picture_header(c: &Case) -> (Vec<u8>, usize) {
    let mut m = build_header_ctx(c);
    let ret = msmpeg4_encode_picture_header(&mut m);
    assert_eq!(ret, 0, "{}: picture header return value", c.name);
    let nbits = m.s.pb.put_bits_count() as usize;
    m.s.pb.flush_put_bits();
    let bytes = m.s.pb.output().to_vec();
    (bytes, nbits)
}

/// Compare the first `n` bits (MSB first) of two byte strings.
fn assert_bits_eq(got: &[u8], want: &[u8], n: usize, what: &str) {
    let need = n.div_ceil(8);
    assert!(got.len() >= need, "{what}: got only {} bytes", got.len());
    assert!(want.len() >= need, "{what}: want only {} bytes", want.len());
    for i in 0..n {
        let g = (got[i / 8] >> (7 - i % 8)) & 1;
        let w = (want[i / 8] >> (7 - i % 8)) & 1;
        assert_eq!(g, w, "{what}: first differing bit is {i} (byte {})", i / 8);
    }
}

// ============================================================================
// Primary oracle: embedded system-ffmpeg 9.1 reference headers
// ============================================================================

#[test]
fn picture_header_matches_ffmpeg() {
    for c in CASES {
        let (got, nbits) = write_picture_header(c);
        assert_eq!(
            nbits, c.want_bits,
            "{}: header bit count (writer produced {} bits)",
            c.name, nbits
        );
        let want = hex_bytes(c.ref_prefix);
        assert_bits_eq(&got, &want, nbits, c.name);
    }
}

/// The header must not depend on the pixel data: rebuilding the same context
/// twice (and after an unrelated v2/v3/WMV1 case) yields identical bits.
/// The MSMPEG4 state is a thread-local that `find_best_tables` zeroes on
/// every call, so repeated calls are idempotent.
#[test]
fn picture_header_is_idempotent() {
    for c in CASES {
        let (a, na) = write_picture_header(c);
        let (b, nb) = write_picture_header(c);
        assert_eq!(na, nb, "{}: bit count changed between calls", c.name);
        assert_eq!(a, b, "{}: header bytes changed between calls", c.name);
    }
}

// ============================================================================
// Extension header edge cases (ff_msmpeg4_encode_ext_header)
// ============================================================================

fn write_ext_header(version: i32, framerate: (i32, i32), time_base: (i32, i32), bit_rate: i64, flipflop: i32) -> (Vec<u8>, usize) {
    use rustmpeg_codecs_video::mpegvideo_enc::MPVEncContext;
    let mut s = MPVEncContext::default();
    s.c.avctx.framerate = AVRational::new(framerate.0, framerate.1);
    s.c.avctx.time_base = AVRational::new(time_base.0, time_base.1);
    s.c.avctx.bit_rate = bit_rate;
    s.c.msmpeg4_version = version;
    s.flipflop_rounding = flipflop;
    s.pb = Pb::with_size(64);
    ff_msmpeg4_encode_ext_header(&mut s);
    let nbits = s.pb.put_bits_count() as usize;
    s.pb.flush_put_bits();
    (s.pb.output().to_vec(), nbits)
}

#[test]
fn ext_header_framerate_and_bitrate() {
    // 25 fps, 200000 bit/s -> 5 bits 25, 11 bits 195, 1 bit flipflop.
    let (b, n) = write_ext_header(MSMP4_WMV1, (25, 1), (1, 25), 200_000, 1);
    assert_eq!(n, 17);
    let mut want = Pb::with_size(64);
    want.put_bits(5, 25);
    want.put_bits(11, 195);
    want.put_bits(1, 1);
    want.flush_put_bits();
    assert_bits_eq(&b, want.output(), n, "ext 25fps");

    // 29.97 fps truncates to 29 (framerate.num/den integer division).
    let (b, n) = write_ext_header(MSMP4_WMV1, (30000, 1001), (1, 25), 200_000, 0);
    assert_eq!(n, 17);
    let mut want = Pb::with_size(64);
    want.put_bits(5, 29);
    want.put_bits(11, 195);
    want.put_bits(1, 0);
    want.flush_put_bits();
    assert_bits_eq(&b, want.output(), n, "ext 29.97fps");

    // fps clamps to 31; bitrate clamps to 2047.
    let (b, n) = write_ext_header(MSMP4_WMV1, (1000, 1), (1, 25), 10_000_000, 1);
    assert_eq!(n, 17);
    let mut want = Pb::with_size(64);
    want.put_bits(5, 31);
    want.put_bits(11, 2047);
    want.put_bits(1, 1);
    want.flush_put_bits();
    assert_bits_eq(&b, want.output(), n, "ext clamp");

    // Invalid framerate falls back to time_base.den/time_base.num.
    let (b, n) = write_ext_header(MSMP4_WMV1, (0, 0), (1, 30), 200_000, 0);
    assert_eq!(n, 17);
    let mut want = Pb::with_size(64);
    want.put_bits(5, 30);
    want.put_bits(11, 195);
    want.put_bits(1, 0);
    want.flush_put_bits();
    assert_bits_eq(&b, want.output(), n, "ext time_base fallback");
}

#[test]
fn ext_header_version_gate() {
    // MSMPEG4v2 (< V3) writes no flipflop bit: 5 + 11 = 16 bits.
    let (b, n) = write_ext_header(MSMP4_V2, (25, 1), (1, 25), 200_000, 0);
    assert_eq!(n, 16);
    let mut want = Pb::with_size(64);
    want.put_bits(5, 25);
    want.put_bits(11, 195);
    want.flush_put_bits();
    assert_bits_eq(&b, want.output(), n, "ext v2 no flipflop");

    // V3 and WMV1 (>= V3) write the flipflop bit.
    for v in [MSMP4_V3, MSMP4_WMV1] {
        let (_, n) = write_ext_header(v, (25, 1), (1, 25), 200_000, 1);
        assert_eq!(n, 17, "ext version {v} flipflop bit");
    }
}

// ============================================================================
// Helper oracles (bit writers / predictors)
// ============================================================================

#[test]
fn code012_prefix_code() {
    use rustmpeg_codecs_video::msmpeg4enc::ff_msmpeg4_code012;
    // n=0 -> "0", n=1 -> "10", n>=2 -> "11".
    let expected: [(i32, &str); 4] = [(0, "0"), (1, "10"), (2, "11"), (3, "11")];
    for (n, bits) in expected {
        let mut pb = Pb::with_size(8);
        ff_msmpeg4_code012(&mut pb, n);
        let nbits = pb.put_bits_count() as usize;
        assert_eq!(nbits, bits.len(), "code012({n}) length");
        pb.flush_put_bits();
        let out = pb.output().to_vec();
        for (i, ch) in bits.bytes().enumerate() {
            let b = (out[i / 8] >> (7 - i % 8)) & 1;
            assert_eq!(b, (ch - b'0') as u8, "code012({n}) bit {i}");
        }
    }
}

#[test]
fn msmpeg4v2_motion_known() {
    use rustmpeg_codecs_video::mpegvideo_enc::MPVEncContext;
    // val == 0 -> ff_mvtab[0] = "1" (1 bit).
    let mut s = MPVEncContext::default();
    s.pb = Pb::with_size(64);
    msmpeg4v2_encode_motion(&mut s, 0);
    assert_eq!(s.pb.put_bits_count(), 1);
    s.pb.flush_put_bits();
    assert_eq!(s.pb.output()[0] >> 7, 1);

    // +/-64 wrap to 0 through the modulo-64 encoding.
    for val in [64i32, -64] {
        let mut a = MPVEncContext::default();
        a.pb = Pb::with_size(64);
        msmpeg4v2_encode_motion(&mut a, val);
        let mut b = MPVEncContext::default();
        b.pb = Pb::with_size(64);
        msmpeg4v2_encode_motion(&mut b, 0);
        a.pb.flush_put_bits();
        b.pb.flush_put_bits();
        assert_eq!(a.pb.output(), b.pb.output(), "msmpeg4v2 motion {val} == 0");
    }
}

#[test]
fn pred_dc_known() {
    use rustmpeg_codecs_video::mpegvideo_enc::MpegEncContext;
    use rustmpeg_codecs_video::mpegvideo_enc::OffTable;
    // scale 8 divides the DC values: A=80->10, B=160->20, C=240->30.
    // |A-B| = 10 <= |B-C| = 10 -> top (c), dir 1.
    let mut s = MpegEncContext::default();
    s.block_index = [8, 0, 0, 0, 0, 0];
    s.block_wrap = [4, 0, 0, 0, 0, 0];
    s.dc_val_base = OffTable::new(64, 0);
    s.y_dc_scale = 8;
    s.c_dc_scale = 8;
    s.first_slice_line = 0;
    s.msmpeg4_version = MSMP4_V2;
    *s.dc_val_base.get_mut(7) = 80; // a = dc[8-1]
    *s.dc_val_base.get_mut(3) = 160; // b = dc[8-1-4]
    *s.dc_val_base.get_mut(4) = 240; // c = dc[8-4]
    let mut dir = 99;
    let (pred, idx) = ff_msmpeg4_pred_dc(&s, 0, &mut dir);
    assert_eq!(pred, 30, "pred_dc value");
    assert_eq!(dir, 1, "pred_dc direction");
    assert_eq!(idx, 8, "pred_dc index");
}

#[test]
fn coded_block_pred_known() {
    use rustmpeg_codecs_video::mpegvideo_enc::MpegEncContext;
    let mut s = MpegEncContext::default();
    s.block_index = [8, 0, 0, 0, 0, 0];
    s.b8_stride = 4;
    s.coded_block = vec![0u8; 64];
    s.coded_block[7] = 1; // a
    s.coded_block[3] = 0; // b
    s.coded_block[4] = 0; // c
    let mut idx = 0usize;
    // b == c -> pred = a.
    let pred = ff_msmpeg4_coded_block_pred(&s, 0, &mut idx);
    assert_eq!(pred, 1);
    assert_eq!(idx, 8);
    s.coded_block[3] = 1; // b != c -> pred = c = 0
    let pred = ff_msmpeg4_coded_block_pred(&s, 0, &mut idx);
    assert_eq!(pred, 0);
    s.coded_block[4] = 1; // b == c -> pred = a = 1
    let pred = ff_msmpeg4_coded_block_pred(&s, 0, &mut idx);
    assert_eq!(pred, 1);
}

// ============================================================================
// Secondary oracle: live system FFmpeg 9.1 (skipped when absent)
// ============================================================================

fn version_text(bin: &std::path::Path) -> Option<String> {
    let out = std::process::Command::new(bin)
        .arg("-version")
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    text.contains("version").then_some(text)
}

/// Locate a system FFmpeg tool.  Cargo prepends the workspace `target/debug`
/// to `PATH`, so candidates whose `-version` mentions "rustmpeg" are skipped.
fn system_bin(name: &str) -> Option<std::path::PathBuf> {
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        for filename in [format!("{name}.exe"), name.to_string()] {
            let candidate = dir.join(&filename);
            if !candidate.is_file() {
                continue;
            }
            if let Some(text) = version_text(&candidate)
                && !text.contains("rustmpeg")
            {
                return Some(candidate);
            }
        }
    }
    None
}

/// Encode one I-frame with the system ffmpeg into AVI and return packet 0.
fn ffmpeg_i_frame(
    ffmpeg: &std::path::Path,
    ffprobe: &std::path::Path,
    c: &Case,
    dir: &std::path::Path,
) -> Vec<u8> {
    let w = c.w as usize;
    let h = c.h as usize;
    let mut yuv = Vec::with_capacity(w * h * 3 / 2 * 3);
    for f in 0..3 {
        for y in 0..h {
            for x in 0..w {
                yuv.push(((x * 4 + y * 3 + f * 11) & 0xff) as u8);
            }
        }
        for _ in 0..(w / 2) * (h / 2) * 2 {
            yuv.push(128);
        }
    }
    let inp = dir.join("in.yuv");
    let avi = dir.join("out.avi");
    std::fs::write(&inp, &yuv).unwrap();
    let mut args = vec![
        "-hide_banner".to_string(),
        "-loglevel".to_string(),
        "error".to_string(),
        "-y".to_string(),
        "-f".to_string(),
        "rawvideo".to_string(),
        "-pix_fmt".to_string(),
        "yuv420p".to_string(),
        "-s".to_string(),
        format!("{}x{}", c.w, c.h),
        "-r".to_string(),
        "25".to_string(),
        "-i".to_string(),
        inp.to_string_lossy().into_owned(),
        "-c:v".to_string(),
        c.ffmpeg_codec.to_string(),
        "-q:v".to_string(),
        c.qscale.to_string(),
    ];
    for e in c.extra {
        args.push((*e).to_string());
    }
    args.push("-map".to_string());
    args.push("0:v".to_string());
    args.push("-f".to_string());
    args.push("avi".to_string());
    args.push(avi.to_string_lossy().into_owned());
    let out = std::process::Command::new(ffmpeg).args(&args).output().unwrap();
    assert!(out.status.success(), "{}: ffmpeg failed: {}", c.name, String::from_utf8_lossy(&out.stderr));

    // Extract packet 0 with ffprobe (-show_data emits a hexdump).
    let out = std::process::Command::new(ffprobe)
        .args([
            "-v", "error", "-select_streams", "v:0", "-show_packets",
            "-show_data", "-of", "json",
        ])
        .arg(&avi)
        .output()
        .unwrap();
    assert!(out.status.success(), "{}: ffprobe failed", c.name);
    let text = String::from_utf8_lossy(&out.stdout);
    let pkt0 = first_packet_data(&text);
    assert!(!pkt0.is_empty(), "{}: no packet data", c.name);
    pkt0
}

/// Extract the first packet's bytes from `ffprobe -show_packets -show_data
/// -of json` output.  The `data` field is a JSON string holding a hexdump
/// whose newlines are escaped (`\n`), so it must be unescaped before the
/// `OFFSET: XX XX ...  ASCII` lines can be walked.
fn first_packet_data(json: &str) -> Vec<u8> {
    let key = "\"data\":";
    let Some(pos) = json.find(key) else {
        return Vec::new();
    };
    let rest = json[pos + key.len()..].trim_start();
    let Some(rest) = rest.strip_prefix('"') else {
        return Vec::new();
    };
    // Unescape the JSON string up to its closing quote.
    let mut dump = String::new();
    let mut chars = rest.chars();
    while let Some(c) = chars.next() {
        match c {
            '"' => break,
            '\\' => match chars.next() {
                Some('n') => dump.push('\n'),
                Some('t') => dump.push('\t'),
                Some('"') => dump.push('"'),
                Some('\\') => dump.push('\\'),
                Some(other) => {
                    dump.push('\\');
                    dump.push(other);
                }
                None => break,
            },
            other => dump.push(other),
        }
    }
    // Walk the hexdump lines, collecting the hex groups (the ASCII column
    // is separated from the hex column by a double space).
    let mut hexstr = String::new();
    for line in dump.lines() {
        let Some((off, body)) = line.split_once(": ") else {
            continue;
        };
        let off = off.trim();
        if off.len() != 8 || !off.chars().all(|c| c.is_ascii_hexdigit()) {
            continue;
        }
        for tok in body.split(' ') {
            if tok.is_empty() {
                break;
            }
            if tok.len() <= 4 && tok.chars().all(|c| c.is_ascii_hexdigit()) {
                hexstr.push_str(tok);
            } else {
                break;
            }
        }
    }
    hex_bytes(&hexstr)
}

#[test]
fn system_ffmpeg_picture_header() {
    let Some(ffmpeg) = system_bin("ffmpeg") else {
        eprintln!("skipping: no system ffmpeg on PATH");
        return;
    };
    let Some(ffprobe) = system_bin("ffprobe") else {
        eprintln!("skipping: no system ffprobe on PATH");
        return;
    };
    let dir = std::env::temp_dir().join(format!("rustmpeg_msmpeg4enc_oracle_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    for c in CASES {
        let live = ffmpeg_i_frame(&ffmpeg, &ffprobe, c, &dir);
        let (got, nbits) = write_picture_header(c);
        assert_eq!(nbits, c.want_bits, "{}: live header bit count", c.name);
        assert_bits_eq(&got, &live, nbits, &format!("{} (live ffmpeg)", c.name));
    }
    let _ = std::fs::remove_dir_all(&dir);
}
