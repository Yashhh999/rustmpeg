//! Oracle test for the ITU H.263 bitstream encoder — the
//! `rustmpeg_codecs_video::ituh263enc` port of FFmpeg release/9.1
//! `libavcodec/ituh263enc.c` (plus the `h263enc.h` inlines, the `h263.c`
//! helpers and the `h263data.c` tables it calls).
//!
//! # Fixtures (embedded as hex, no ffmpeg needed at test time)
//!
//! The fixtures were produced by a **standalone C program** (`oracle.c`)
//! that copies the `ituh263enc.c` functions, the `h263enc.h` inlines, the
//! `h263.c` helpers (`ff_h263_pred_motion`, `ff_h263_update_motion_val`),
//! the `h263data.c` tables, `rl.c`'s `ff_rl_init` and `put_bits.h`'s
//! `PutBitContext` **verbatim** from FFmpeg release/9.1, wraps them in
//! minimal struct stubs (exactly the members the verbatim code accesses),
//! compiles with `gcc -O2` and runs a battery of test vectors.  This is the
//! strongest possible oracle for the bitstream writers: it is upstream C,
//! not a reimplementation.  The only local code is the libavutil helper
//! subset (`av_clip`, `av_log2`, `av_rescale_rnd`, `av_cmp_q`,
//! `sign_extend`), the struct stubs and the test driver.
//!
//! * `tables.hex` — `mv_penalty`, `umv_fcode_tab`, `uni_h263_*_rl_len` and
//!   the `ff_rl_init`-initialised `index_run`/`max_level`/`max_run` tables.
//! * `motion.hex` — `ff_h263_encode_motion` (f_code 1..7, exhaustive
//!   -200..200 + edges), `h263p_encode_umotion`, `flv2_encode_ac_esc`
//!   (level 1..64 exhaustive + 11-bit edges), `ff_h263_aspect_to_info`.
//! * `header.hex` — `ff_h263_encode_mba`, `ff_h263_encode_gob_header`,
//!   `h263_encode_picture_header` (H.263v1 I/P, H.263P umv/aic/aiv/mq/lf/
//!   obmc/nr/slice-structured, time bases 10..120 + 29.97, custom format 8
//!   with all standard SARs + extended), `ff_h263_mpeg4_reset_dc`,
//!   `ff_clean_h263_qscales`, `ff_h263_update_mb`, `ff_h263_encode_init`.
//! * `block.hex` — `h263_encode_block` (intra/inter, AIC, alt_inter_vlc,
//!   DC clamp/128, escape levels, long runs, FLV1 path) and
//!   `h263_encode_mb` (skip, 16x16, 8x8, dquant, umv, aiv, intra I/P, AIC,
//!   modified_quant, AV_CODEC_FLAG_PASS1).
//!
//! Bit dumps are `name=<nbits>:<hex>` (MSB-first; the final byte is
//! zero-padded).  Byte dumps are `name=<hex>` (raw little-endian bytes, as
//! x86-64 C lays them out).  Integer dumps are `name=<decimal>`.  Hash
//! dumps (FNV-1a 32 of a big table) are `name=H<8 hex>`.
//!
//! # Live oracle
//!
//! `live_ffmpeg_oracle` re-runs the system ffmpeg 9.1 when one is on `PATH`
//! (skipping any binary whose `-version` mentions `rustmpeg`, honouring
//! `ORACLE_FFMPEG` / `ORACLE_FFPROBE`).  It encodes one 176x144 I-frame with
//! the CLI (`-c:v h263` / `-c:v h263p`, `-flags +bitexact -threads 1 -q:v 2
//! -g 1`) and compares this module's `h263_encode_picture_header` output
//! against the *header prefix* of the real stream, bit for bit.  h263p is
//! muxed into nut (the raw `h263` muxer rejects h263p) and its first packet
//! is extracted with ffprobe.
//!
//! The full `ff_mpv_encode_picture` path is deliberately not used: the
//! generic core's `load_input_picture` plane-copy does `b.f.buf[i].unwrap()`
//! per plane, but `av_frame_get_buffer` allocates a single `buf[0]` for all
//! planes — a pre-existing `mpegvideo_enc` core limitation (not this
//! module's).  The picture header is written before any macroblock data, so
//! the prefix comparison is a complete, bit-exact verification of the header
//! writer against real ffmpeg.  The macroblock / block writers are verified
//! against the gcc-compiled upstream C fixtures above.

#![allow(clippy::cast_possible_truncation)]
#![allow(clippy::cast_sign_loss)]
#![allow(clippy::cast_possible_wrap)]
#![allow(clippy::similar_names)]
#![allow(clippy::doc_markdown)]
#![allow(clippy::too_many_lines)]
#![allow(clippy::needless_range_loop)]
#![allow(clippy::float_cmp)]
#![allow(clippy::excessive_precision)]
#![allow(clippy::field_reassign_with_default)]
#![allow(clippy::too_many_arguments)]

use std::cell::RefCell;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::rc::Rc;

use rustmpeg_codecs_video::ituh263enc::{
    ff_clean_h263_qscales, ff_h263_aspect_to_info, ff_h263_encode_gob_header, ff_h263_encode_init,
    ff_h263_encode_mba, ff_h263_encode_motion, ff_h263_get_mv_penalty, ff_h263_mpeg4_reset_dc,
    ff_h263_update_mb, flv2_encode_ac_esc, h263_encode_block, h263_encode_mb,
    h263_encode_picture_header, h263_statics, h263p_encode_umotion,
};
use rustmpeg_codecs_video::mpegvideo_enc::{
    Avctx, MPVEncContext, MPVMainEncContext, MPVPicture, MPVWorkPicture, OffTable, Pb,
};
use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_H263, AV_CODEC_ID_H263P};
use rustmpeg_util::AVRational;

// ---------------------------------------------------------------------------
// Fixture parsing
// ---------------------------------------------------------------------------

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

/// `name=value` lines → map.  Values are kept raw; each test parses its own
/// format (bits / bytes / int / hash).
fn parse_fixture(s: &str) -> HashMap<String, String> {
    s.lines()
        .filter(|l| l.contains('='))
        .map(|l| {
            let (name, val) = l.split_once('=').unwrap();
            (name.trim().to_string(), val.trim().to_string())
        })
        .collect()
}

fn fx_bytes(fx: &HashMap<String, String>, name: &str) -> Vec<u8> {
    unhex(&fx[name])
}

/// Bit dump: `name=<nbits>:<hex>`.
fn fx_bits(fx: &HashMap<String, String>, name: &str) -> (usize, Vec<u8>) {
    let val = &fx[name];
    let (nbits, hex) = val.split_once(':').unwrap_or((val.as_str(), val.as_str()));
    (nbits.parse().unwrap(), unhex(hex))
}

fn fx_int(fx: &HashMap<String, String>, name: &str) -> i32 {
    fx[name].parse().unwrap()
}

fn fx_hash(fx: &HashMap<String, String>, name: &str) -> u32 {
    let val = fx[name].strip_prefix('H').unwrap();
    u32::from_str_radix(val, 16).unwrap()
}

/// Compare the first `nbits` bits of `ours` against `ff` (MSB-first).
fn assert_bits_eq(ours: &[u8], ff: &[u8], nbits: usize, what: &str) {
    assert!(
        ours.len() * 8 >= nbits && ff.len() * 8 >= nbits,
        "{what}: buffer too short for {nbits} bits (ours {} bytes, ff {} bytes)",
        ours.len(),
        ff.len()
    );
    for i in 0..nbits {
        let ob = (ours[i / 8] >> (7 - i % 8)) & 1;
        let fb = (ff[i / 8] >> (7 - i % 8)) & 1;
        assert_eq!(ob, fb, "{what}: bit {i} differs");
    }
}

/// Run a closure against a fresh `Pb`, returning `(nbits, flushed bytes)`.
fn run_pb<F: FnOnce(&mut Pb)>(f: F) -> (usize, Vec<u8>) {
    let mut pb = Pb::with_size(4096);
    f(&mut pb);
    let nbits = pb.put_bits_count() as usize;
    pb.flush_put_bits();
    let bytes = pb.buf[..pb.buf_ptr].to_vec();
    (nbits, bytes)
}

/// Compare a `run_pb` result against a bit-dump fixture.
fn assert_pb_fixture(fx: &HashMap<String, String>, name: &str, ours: (usize, Vec<u8>)) {
    let (nbits, want) = fx_bits(fx, name);
    assert_eq!(ours.0, nbits, "{name}: bit count");
    assert_bits_eq(&ours.1, &want, nbits, name);
}

// ---------------------------------------------------------------------------
// Byte-serialisation helpers (match the C oracle's raw LE dumps)
// ---------------------------------------------------------------------------

fn i16_bytes(v: &[i16]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn i8_bytes(v: &[i8]) -> Vec<u8> {
    v.iter().map(|x| *x as u8).collect()
}
fn u16_bytes(v: &[u16]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn u32_bytes(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn i32_bytes(v: &[i32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn fnv1a(bytes: &[u8]) -> u32 {
    let mut h = 2166136261u32;
    for &b in bytes {
        h ^= b as u32;
        h = h.wrapping_mul(16777619);
    }
    h
}

/// The zig-zag scan the C oracle installs as `intra_scantable.permutated`.
const ZIGZAG: [u8; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

const AV_PICTURE_TYPE_I: i32 = 1;
const AV_PICTURE_TYPE_P: i32 = 2;
const MV_TYPE_16X16: i32 = 0;
const MV_TYPE_8X8: i32 = 1;
const AV_CODEC_FLAG_PASS1: i32 = 1 << 9;

// ---------------------------------------------------------------------------
// tables.hex
// ---------------------------------------------------------------------------

#[test]
fn tables_match_ffmpeg_c() {
    let fx = parse_fixture(include_str!("oracle_video_ituh263enc/tables.hex"));
    let st = h263_statics();

    // mv_penalty (8 * 16385 bytes)
    let mvp = fx_bytes(&fx, "mv_penalty");
    assert_eq!(mvp.len(), 8 * 16385);
    let mut flat = Vec::with_capacity(8 * 16385);
    for row in ff_h263_get_mv_penalty().iter() {
        flat.extend_from_slice(row);
    }
    assert_eq!(flat, mvp, "mv_penalty");

    // umv_fcode_tab
    assert_eq!(st.umv_fcode_tab.as_slice(), &fx_bytes(&fx, "umv_fcode_tab")[..]);

    // uni_h263_*_rl_len
    assert_eq!(
        st.uni_h263_intra_aic_rl_len.as_slice(),
        &fx_bytes(&fx, "uni_h263_intra_aic_rl_len")[..]
    );
    assert_eq!(
        st.uni_h263_inter_rl_len.as_slice(),
        &fx_bytes(&fx, "uni_h263_inter_rl_len")[..]
    );

    // ff_rl_init tables
    for (name, got) in [
        ("rl_intra_aic_index_run0", st.rl_intra_aic.index_run[0].as_slice()),
        ("rl_intra_aic_index_run1", st.rl_intra_aic.index_run[1].as_slice()),
        ("rl_inter_index_run0", st.rl_inter.index_run[0].as_slice()),
        ("rl_inter_index_run1", st.rl_inter.index_run[1].as_slice()),
    ] {
        assert_eq!(got, &fx_bytes(&fx, name)[..], "{name}");
    }
    for (name, got) in [
        ("rl_intra_aic_max_level0", &st.rl_intra_aic.max_level[0]),
        ("rl_intra_aic_max_level1", &st.rl_intra_aic.max_level[1]),
        ("rl_inter_max_level0", &st.rl_inter.max_level[0]),
        ("rl_inter_max_level1", &st.rl_inter.max_level[1]),
    ] {
        let want = fx_bytes(&fx, name);
        let got_bytes: Vec<u8> = got.iter().map(|&v| v as u8).collect();
        assert_eq!(got_bytes, want, "{name}");
    }
    for (name, got) in [
        ("rl_intra_aic_max_run0", &st.rl_intra_aic.max_run[0]),
        ("rl_intra_aic_max_run1", &st.rl_intra_aic.max_run[1]),
        ("rl_inter_max_run0", &st.rl_inter.max_run[0]),
        ("rl_inter_max_run1", &st.rl_inter.max_run[1]),
    ] {
        let want = fx_bytes(&fx, name);
        let got_bytes: Vec<u8> = got.iter().map(|&v| v as u8).collect();
        assert_eq!(got_bytes, want, "{name}");
    }
}

// ---------------------------------------------------------------------------
// motion.hex — ff_h263_encode_motion / h263p_encode_umotion /
//              flv2_encode_ac_esc / ff_h263_aspect_to_info
// ---------------------------------------------------------------------------

#[test]
fn encode_motion_matches_ffmpeg_c() {
    let fx = parse_fixture(include_str!("oracle_video_ituh263enc/motion.hex"));
    let vals: [i32; 33] = [
        -8192, -4096, -2048, -1024, -512, -256, -255, -128, -64, -32, -16, -8, -4, -3, -2, -1, 0, 1,
        2, 3, 4, 8, 16, 32, 64, 128, 255, 256, 512, 1024, 2048, 4096, 8192,
    ];
    for fc in 1..=7 {
        for &v in vals.iter() {
            let ours = run_pb(|pb| ff_h263_encode_motion(pb, v, fc));
            assert_pb_fixture(&fx, &format!("motion_f{fc}_v{v}"), ours);
        }
        for v in -200..=200 {
            let ours = run_pb(|pb| ff_h263_encode_motion(pb, v, fc));
            assert_pb_fixture(&fx, &format!("motionx_f{fc}_v{v}"), ours);
        }
    }
}

#[test]
fn umotion_matches_ffmpeg_c() {
    let fx = parse_fixture(include_str!("oracle_video_ituh263enc/motion.hex"));
    for v in -200..=200 {
        let ours = run_pb(|pb| h263p_encode_umotion(pb, v));
        assert_pb_fixture(&fx, &format!("umotion_v{v}"), ours);
    }
    for v in [-8192, -4096, -1024, -255, 255, 1024, 4096, 8192] {
        let ours = run_pb(|pb| h263p_encode_umotion(pb, v));
        assert_pb_fixture(&fx, &format!("umotione_v{v}"), ours);
    }
}

#[test]
fn ac_esc_matches_ffmpeg_c() {
    let fx = parse_fixture(include_str!("oracle_video_ituh263enc/motion.hex"));
    let mut levels: Vec<i32> = (1..=64).collect();
    levels.extend_from_slice(&[65, 127, 128, 129, 200]);
    for &level in &levels {
        for run in 0..64 {
            for last in 0..2 {
                let ours = run_pb(|pb| flv2_encode_ac_esc(pb, level, level, run, last));
                assert_pb_fixture(&fx, &format!("acesc_l{level}_r{run}_{last}"), ours);
                let ours = run_pb(|pb| flv2_encode_ac_esc(pb, -level, level, run, last));
                assert_pb_fixture(&fx, &format!("acescn_l{level}_r{run}_{last}"), ours);
            }
        }
    }
}

#[test]
fn aspect_matches_ffmpeg_c() {
    let fx = parse_fixture(include_str!("oracle_video_ituh263enc/motion.hex"));
    let aspects: [AVRational; 16] = std::array::from_fn(|i| {
        let t = [
            (0, 1), (1, 1), (12, 11), (10, 11), (16, 11), (40, 33), (0, 1), (0, 1), (0, 1), (0, 1),
            (0, 1), (0, 1), (0, 1), (0, 1), (0, 1), (0, 1),
        ][i];
        AVRational::new(t.0, t.1)
    });
    for (i, &a) in aspects.iter().enumerate() {
        assert_eq!(ff_h263_aspect_to_info(a), fx_int(&fx, &format!("aspect_p{i}")));
    }
    let specials: [AVRational; 11] = [
        AVRational::new(0, 1), AVRational::new(1, 0), AVRational::new(9, 11), AVRational::new(1, 1),
        AVRational::new(12, 11), AVRational::new(10, 11), AVRational::new(16, 11),
        AVRational::new(40, 33), AVRational::new(0, 0), AVRational::new(2, 2),
        AVRational::new(24, 22),
    ];
    for (i, &a) in specials.iter().enumerate() {
        assert_eq!(ff_h263_aspect_to_info(a), fx_int(&fx, &format!("aspect_s{i}")));
    }
}

// ---------------------------------------------------------------------------
// header.hex — mba / gob / picture_header / reset_dc / clean_qscales /
//              update_mb / encode_init
// ---------------------------------------------------------------------------

#[test]
fn mba_matches_ffmpeg_c() {
    let fx = parse_fixture(include_str!("oracle_video_ituh263enc/header.hex"));
    let mb_nums = [1, 2, 48, 99, 396, 1584, 6336, 9216, 9217, 10000];
    for &n in &mb_nums {
        for mb_y in 0..3 {
            for mb_x in 0..3 {
                let mut s = MPVEncContext::default();
                s.c.mb_num = n;
                s.c.mb_width = 11;
                s.c.mb_x = mb_x;
                s.c.mb_y = mb_y;
                s.pb = Pb::with_size(64);
                ff_h263_encode_mba(&mut s);
                let nbits = s.pb.put_bits_count() as usize;
                s.pb.flush_put_bits();
                let bytes = s.pb.buf[..s.pb.buf_ptr].to_vec();
                assert_pb_fixture(&fx, &format!("mba_n{n}_x{mb_x}_y{mb_y}"), (nbits, bytes));
            }
        }
    }
}

#[test]
fn gob_matches_ffmpeg_c() {
    let fx = parse_fixture(include_str!("oracle_video_ituh263enc/header.hex"));
    for &ss in &[0, 1] {
        for pt in 1..=2 {
            for &qs in &[1, 16, 31] {
                for &gi in &[1, 2, 4] {
                    for mb_line in [0, 9, 18, 27] {
                        let mut s = MPVEncContext::default();
                        s.h263_slice_structured = ss;
                        s.c.pict_type = pt;
                        s.c.qscale = qs;
                        s.gob_index = gi;
                        s.c.mb_num = if ss != 0 { 2000 } else { 100 };
                        s.c.mb_width = 11;
                        s.pb = Pb::with_size(64);
                        ff_h263_encode_gob_header(&mut s, mb_line);
                        let nbits = s.pb.put_bits_count() as usize;
                        s.pb.flush_put_bits();
                        let bytes = s.pb.buf[..s.pb.buf_ptr].to_vec();
                        assert_pb_fixture(
                            &fx,
                            &format!("gob_ss{ss}_pt{pt}_qs{qs}_gi{gi}_l{mb_line}"),
                            (nbits, bytes),
                        );
                    }
                }
            }
        }
    }
}

struct PhConfig {
    name: &'static str,
    codec_id: i32,
    pict_type: i32,
    width: i32,
    height: i32,
    time_base: AVRational,
    sar: AVRational,
    obmc: i32,
    qscale: i32,
    umvplus: i32,
    aic: i32,
    loop_filter: i32,
    slice_structured: i32,
    alt_inter_vlc: i32,
    modified_quant: i32,
    no_rounding: i32,
    picture_number: i32,
    mb_width: i32,
    mb_height: i32,
}

fn ph_configs() -> Vec<PhConfig> {
    fn c(
        name: &'static str, codec_id: i32, pict_type: i32, width: i32, height: i32,
        tb: (i32, i32), sar: (i32, i32), obmc: i32, qscale: i32, umvplus: i32, aic: i32,
        loop_filter: i32, slice_structured: i32, alt_inter_vlc: i32, modified_quant: i32,
        no_rounding: i32, picture_number: i32, mb_width: i32, mb_height: i32,
    ) -> PhConfig {
        PhConfig {
            name, codec_id, pict_type, width, height,
            time_base: AVRational::new(tb.0, tb.1),
            sar: AVRational::new(sar.0, sar.1),
            obmc, qscale, umvplus, aic, loop_filter, slice_structured, alt_inter_vlc,
            modified_quant, no_rounding, picture_number, mb_width, mb_height,
        }
    }
    vec![
        c("v1_i_qcif", AV_CODEC_ID_H263, AV_PICTURE_TYPE_I, 176, 144, (1, 25), (1, 1), 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 11, 9),
        c("v1_p_qcif", AV_CODEC_ID_H263, AV_PICTURE_TYPE_P, 176, 144, (1, 25), (1, 1), 0, 5, 0, 0, 0, 0, 0, 0, 0, 7, 11, 9),
        c("v1_i_cif", AV_CODEC_ID_H263, AV_PICTURE_TYPE_I, 352, 288, (1, 30), (1, 1), 1, 10, 0, 0, 0, 0, 0, 0, 0, 3, 22, 18),
        c("v1_i_4cif", AV_CODEC_ID_H263, AV_PICTURE_TYPE_I, 704, 576, (1, 25), (1, 1), 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 44, 36),
        c("p_i_qcif", AV_CODEC_ID_H263P, AV_PICTURE_TYPE_I, 176, 144, (1, 25), (1, 1), 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 11, 9),
        c("p_p_qcif", AV_CODEC_ID_H263P, AV_PICTURE_TYPE_P, 176, 144, (1, 25), (1, 1), 0, 5, 0, 0, 0, 0, 0, 0, 0, 7, 11, 9),
        c("p_umv", AV_CODEC_ID_H263P, AV_PICTURE_TYPE_P, 176, 144, (1, 25), (1, 1), 0, 5, 1, 0, 0, 0, 0, 0, 0, 7, 11, 9),
        c("p_aic", AV_CODEC_ID_H263P, AV_PICTURE_TYPE_I, 176, 144, (1, 25), (1, 1), 0, 2, 0, 1, 0, 0, 0, 0, 0, 0, 11, 9),
        c("p_aiv", AV_CODEC_ID_H263P, AV_PICTURE_TYPE_P, 176, 144, (1, 25), (1, 1), 0, 5, 0, 0, 0, 0, 1, 0, 0, 7, 11, 9),
        c("p_mq", AV_CODEC_ID_H263P, AV_PICTURE_TYPE_P, 176, 144, (1, 25), (1, 1), 0, 5, 0, 0, 0, 0, 0, 1, 0, 7, 11, 9),
        c("p_lf", AV_CODEC_ID_H263P, AV_PICTURE_TYPE_P, 176, 144, (1, 25), (1, 1), 0, 5, 0, 0, 1, 0, 0, 0, 0, 7, 11, 9),
        c("p_obmc", AV_CODEC_ID_H263P, AV_PICTURE_TYPE_P, 176, 144, (1, 25), (1, 1), 1, 5, 0, 0, 0, 0, 0, 0, 0, 7, 11, 9),
        c("p_nr", AV_CODEC_ID_H263P, AV_PICTURE_TYPE_P, 176, 144, (1, 25), (1, 1), 0, 5, 0, 0, 0, 0, 0, 0, 1, 7, 11, 9),
        c("p_ss", AV_CODEC_ID_H263P, AV_PICTURE_TYPE_P, 176, 144, (1, 25), (1, 1), 0, 5, 0, 0, 0, 1, 0, 0, 0, 7, 11, 9),
        c("p_tb30", AV_CODEC_ID_H263P, AV_PICTURE_TYPE_P, 176, 144, (1, 30), (1, 1), 0, 5, 0, 0, 0, 0, 0, 0, 0, 7, 11, 9),
        c("p_tb24", AV_CODEC_ID_H263P, AV_PICTURE_TYPE_P, 176, 144, (1, 24), (1, 1), 0, 5, 0, 0, 0, 0, 0, 0, 0, 7, 11, 9),
        c("p_tb2997", AV_CODEC_ID_H263P, AV_PICTURE_TYPE_P, 176, 144, (30000, 1001), (1, 1), 0, 5, 0, 0, 0, 0, 0, 0, 0, 7, 11, 9),
        c("p_tb50", AV_CODEC_ID_H263P, AV_PICTURE_TYPE_P, 176, 144, (1, 50), (1, 1), 0, 5, 0, 0, 0, 0, 0, 0, 0, 7, 11, 9),
        c("p_tb60", AV_CODEC_ID_H263P, AV_PICTURE_TYPE_P, 176, 144, (1, 60), (1, 1), 0, 5, 0, 0, 0, 0, 0, 0, 0, 7, 11, 9),
        c("p_tb15", AV_CODEC_ID_H263P, AV_PICTURE_TYPE_P, 176, 144, (1, 15), (1, 1), 0, 5, 0, 0, 0, 0, 0, 0, 0, 7, 11, 9),
        c("p_tb10", AV_CODEC_ID_H263P, AV_PICTURE_TYPE_P, 176, 144, (1, 10), (1, 1), 0, 5, 0, 0, 0, 0, 0, 0, 0, 7, 11, 9),
        c("p_tb120", AV_CODEC_ID_H263P, AV_PICTURE_TYPE_P, 176, 144, (1, 120), (1, 1), 0, 5, 0, 0, 0, 0, 0, 0, 0, 7, 11, 9),
        c("p_pn5", AV_CODEC_ID_H263P, AV_PICTURE_TYPE_P, 176, 144, (1, 25), (1, 1), 0, 5, 0, 0, 0, 0, 0, 0, 0, 5, 11, 9),
        c("p_pn255", AV_CODEC_ID_H263P, AV_PICTURE_TYPE_P, 176, 144, (1, 25), (1, 1), 0, 5, 0, 0, 0, 0, 0, 0, 0, 255, 11, 9),
        c("p_cust_1_1", AV_CODEC_ID_H263P, AV_PICTURE_TYPE_I, 128, 96, (1, 25), (1, 1), 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 8, 6),
        c("p_cust_12_11", AV_CODEC_ID_H263P, AV_PICTURE_TYPE_I, 128, 96, (1, 25), (12, 11), 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 8, 6),
        c("p_cust_10_11", AV_CODEC_ID_H263P, AV_PICTURE_TYPE_I, 128, 96, (1, 25), (10, 11), 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 8, 6),
        c("p_cust_16_11", AV_CODEC_ID_H263P, AV_PICTURE_TYPE_I, 128, 96, (1, 25), (16, 11), 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 8, 6),
        c("p_cust_40_33", AV_CODEC_ID_H263P, AV_PICTURE_TYPE_I, 128, 96, (1, 25), (40, 33), 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 8, 6),
        c("p_cust_9_11", AV_CODEC_ID_H263P, AV_PICTURE_TYPE_I, 128, 96, (1, 25), (9, 11), 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 8, 6),
        c("p_cust_0_1", AV_CODEC_ID_H263P, AV_PICTURE_TYPE_I, 128, 96, (1, 25), (0, 1), 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 8, 6),
        c("p_cust_odd", AV_CODEC_ID_H263P, AV_PICTURE_TYPE_I, 132, 100, (1, 25), (1, 1), 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 8, 6),
        c("p_ss2", AV_CODEC_ID_H263P, AV_PICTURE_TYPE_P, 176, 144, (1, 25), (1, 1), 0, 5, 0, 0, 0, 1, 0, 0, 0, 7, 11, 9),
    ]
}

#[test]
fn picture_header_matches_ffmpeg_c() {
    let fx = parse_fixture(include_str!("oracle_video_ituh263enc/header.hex"));
    for cfg in ph_configs() {
        let mut m = MPVMainEncContext::default();
        m.s.c.avctx = Avctx::default();
        m.s.c.codec_id = cfg.codec_id;
        m.s.c.pict_type = cfg.pict_type;
        m.s.c.width = cfg.width;
        m.s.c.height = cfg.height;
        m.s.c.avctx.time_base = cfg.time_base;
        m.s.c.avctx.sample_aspect_ratio = cfg.sar;
        m.s.c.obmc = cfg.obmc;
        m.s.c.qscale = cfg.qscale;
        m.s.umvplus = cfg.umvplus;
        m.s.c.h263_aic = cfg.aic;
        m.s.loop_filter = cfg.loop_filter;
        m.s.h263_slice_structured = cfg.slice_structured;
        m.s.alt_inter_vlc = cfg.alt_inter_vlc;
        m.s.modified_quant = cfg.modified_quant;
        m.s.c.no_rounding = cfg.no_rounding;
        m.s.picture_number = cfg.picture_number;
        m.s.c.mb_width = cfg.mb_width;
        m.s.c.mb_height = cfg.mb_height;
        m.s.c.mb_num = cfg.mb_width * cfg.mb_height;
        m.s.c.mb_x = 0;
        m.s.c.mb_y = 0;
        m.s.pb = Pb::with_size(256);
        let ret = h263_encode_picture_header(&mut m);
        assert_eq!(ret, 0, "{}: h263_encode_picture_header", cfg.name);
        let nbits = m.s.pb.put_bits_count() as usize;
        m.s.pb.flush_put_bits();
        let bytes = m.s.pb.buf[..m.s.pb.buf_ptr].to_vec();
        assert_pb_fixture(&fx, cfg.name, (nbits, bytes));
    }
}

#[test]
fn reset_dc_matches_ffmpeg_c() {
    let fx = parse_fixture(include_str!("oracle_video_ituh263enc/header.hex"));
    let mb_width = 11;
    let mb_height = 9;
    let b8_stride = 2 * mb_width + 1;
    let mb_stride = mb_width + 1;
    let b8_array = b8_stride * mb_height * 2;
    let mb_x = 3;
    let mb_y = 4;
    let mut block_index = [0i32; 6];
    block_index[0] = b8_stride * (mb_y * 2) - 2 + mb_x * 2;
    block_index[1] = b8_stride * (mb_y * 2) - 1 + mb_x * 2;
    block_index[2] = b8_stride * (mb_y * 2 + 1) - 2 + mb_x * 2;
    block_index[3] = b8_stride * (mb_y * 2 + 1) - 1 + mb_x * 2;
    block_index[4] = mb_stride * (mb_y + 1) + b8_array + mb_x - 1;
    block_index[5] = mb_stride * (mb_y + mb_height + 2) + b8_array + mb_x - 1;
    let dc_size = b8_array + 2 * mb_stride * (mb_height + 2) + 32;
    for variant in 0..2 {
        let mut s = MPVEncContext::default();
        let dc: Vec<i16> = (0..dc_size).map(|i| (0x1000 + i) as i16).collect();
        s.c.dc_val_base = OffTable { base: dc, off: 0 };
        s.c.b8_stride = b8_stride;
        s.c.mb_stride = mb_stride;
        s.c.block_index = block_index;
        ff_h263_mpeg4_reset_dc(&mut s);
        let name = if variant == 0 { "reset_dc" } else { "reset_dc" };
        let want = fx_bytes(&fx, name);
        let got = i16_bytes(&s.c.dc_val_base.base);
        assert_eq!(got, want, "ff_h263_mpeg4_reset_dc");
    }
}

#[test]
fn clean_qscales_matches_ffmpeg_c() {
    let fx = parse_fixture(include_str!("oracle_video_ituh263enc/header.hex"));
    let mb_width = 11;
    let mb_height = 9;
    let mb_stride = mb_width + 1;
    let mb_num = mb_width * mb_height;
    let table_size = mb_stride * mb_height + 16;
    for codec in 0..2 {
        for variant in 0..4 {
            let mut s = MPVEncContext::default();
            let mut qst = vec![0i8; table_size as usize];
            let mut mbt = vec![0u16; table_size as usize];
            let mut mb_index2xy = vec![0i32; mb_num as usize];
            for i in 0..mb_num {
                mb_index2xy[i as usize] = (i % mb_width) + (i / mb_width) * mb_stride;
            }
            for i in 0..mb_num {
                let xy = mb_index2xy[i as usize] as usize;
                qst[xy] = match variant {
                    0 => (1 + (i * 7) % 30) as i8,
                    1 => {
                        if i % 5 == 0 { 30 } else { 2 }
                    }
                    2 => {
                        if i < mb_num / 2 { 1 } else { 30 }
                    }
                    _ => (31 - (i % 31)) as i8,
                };
            }
            for i in 0..table_size {
                mbt[i as usize] = if i % 3 == 0 { 1 << 2 } else { 0 }; // CANDIDATE_MB_TYPE_INTER4V
            }
            let pic = Rc::new(RefCell::new(MPVPicture {
                qscale_table_base: qst,
                ..Default::default()
            }));
            s.c.cur_pic = MPVWorkPicture {
                ptr: Some(pic.clone()),
                ..Default::default()
            };
            s.c.mb_num = mb_num;
            s.c.mb_index2xy = mb_index2xy;
            s.c.codec_id = if codec != 0 { AV_CODEC_ID_H263P } else { AV_CODEC_ID_H263 };
            s.mb_type = mbt;
            ff_clean_h263_qscales(&mut s);
            let q = pic.borrow().qscale_table_base.clone();
            let m = s.mb_type.clone();
            let want_q = fx_bytes(&fx, &format!("clean_q_c{codec}_v{variant}_qst"));
            assert_eq!(i8_bytes(&q), want_q, "clean_q c{codec} v{variant} qst");
            let want_m = fx_bytes(&fx, &format!("clean_q_c{codec}_v{variant}_mbt"));
            assert_eq!(u16_bytes(&m), want_m, "clean_q c{codec} v{variant} mbt");
        }
    }
}

#[test]
fn update_mb_matches_ffmpeg_c() {
    let fx = parse_fixture(include_str!("oracle_video_ituh263enc/header.hex"));
    let mb_width = 11;
    let mb_height = 9;
    let mb_stride = mb_width + 1;
    let b8_stride = 2 * mb_width + 1;
    let b8_array = b8_stride * mb_height * 2;
    let mb_num = mb_width * mb_height;
    let mv_size = b8_array + 2 * (mb_height + 2) * mb_stride + 32;
    let table_size = mb_stride * mb_height + 16;
    for mv_type in 0..2 {
        for mb_intra in 0..2 {
            for skipped in 0..2 {
                let mb_x = 4;
                let mb_y = 3;
                let mut block_index = [0i32; 6];
                block_index[0] = b8_stride * (mb_y * 2) - 2 + mb_x * 2;
                block_index[1] = b8_stride * (mb_y * 2) - 1 + mb_x * 2;
                block_index[2] = b8_stride * (mb_y * 2 + 1) - 2 + mb_x * 2;
                block_index[3] = b8_stride * (mb_y * 2 + 1) - 1 + mb_x * 2;
                block_index[4] = mb_stride * (mb_y + 1) + b8_array + mb_x - 1;
                block_index[5] = mb_stride * (mb_y + mb_height + 2) + b8_array + mb_x - 1;
                // mv buffer: 2 * mv_size [i16; 2] entries; motion_val[0] = mv + mv_size/2.
                // C initialises per-int16 ((int16_t*)mv)[i] = 0x2000+i, so build
                // flat then chunk into pairs (NOT equal-valued pairs).
                let mv_flat: Vec<i16> = (0..2 * mv_size).map(|i| (0x2000 + i) as i16).collect();
                let mv: Vec<[i16; 2]> = mv_flat.chunks(2).map(|c| [c[0], c[1]]).collect();
                let mbt = vec![0u32; table_size as usize];
                let msk = vec![0u8; table_size as usize];
                let refidx = vec![0i8; 4 * table_size as usize];
                let pic = Rc::new(RefCell::new(MPVPicture {
                    motion_val_base: [
                        OffTable { base: mv.clone(), off: (mv_size / 2) as usize },
                        OffTable { base: mv.clone(), off: 0 },
                    ],
                    mb_type_base: mbt,
                    mbskip_table: msk,
                    ref_index: [
                        OffTable { base: refidx.clone(), off: 0 },
                        OffTable { base: refidx, off: 0 },
                    ],
                    ..Default::default()
                }));
                let mut s = MPVEncContext::default();
                s.c.mb_y = mb_y;
                s.c.mb_x = mb_x;
                s.c.mb_stride = mb_stride;
                s.c.b8_stride = b8_stride;
                s.c.mv_type = mv_type;
                s.c.mb_intra = mb_intra;
                s.c.mb_skipped = skipped;
                s.c.mv[0][0][0] = 5;
                s.c.mv[0][0][1] = -3;
                s.c.mv[0][1][0] = 7;
                s.c.mv[0][1][1] = 9;
                s.c.field_select[0][0] = 1;
                s.c.field_select[0][1] = 0;
                s.c.block_index = block_index;
                s.c.cur_pic = MPVWorkPicture {
                    ptr: Some(pic.clone()),
                    ..Default::default()
                };
                ff_h263_update_mb(&mut s);
                let p = pic.borrow();
                let want_mbt = fx_bytes(&fx, &format!("upd_mb_mv{mv_type}_in{mb_intra}_sk{skipped}_mbt"));
                assert_eq!(u32_bytes(&p.mb_type_base), want_mbt, "upd mbt");
                let want_msk = fx_bytes(&fx, &format!("upd_mb_mv{mv_type}_in{mb_intra}_sk{skipped}_msk"));
                assert_eq!(p.mbskip_table, want_msk, "upd msk");
                let want_mv = fx_bytes(&fx, &format!("upd_mb_mv{mv_type}_in{mb_intra}_sk{skipped}_mv"));
                let got_mv: Vec<u8> = p.motion_val_base[0]
                    .base
                    .iter()
                    .flat_map(|v| v.iter().flat_map(|x| x.to_le_bytes()))
                    .collect();
                assert_eq!(got_mv, want_mv, "upd mv");
                let want_ref = fx_bytes(&fx, &format!("upd_mb_mv{mv_type}_in{mb_intra}_sk{skipped}_ref"));
                let got_ref: Vec<u8> = p.ref_index[0]
                    .base
                    .iter()
                    .chain(p.ref_index[1].base.iter())
                    .map(|&x| x as u8)
                    .collect();
                assert_eq!(got_ref, want_ref, "upd ref");
                let _ = mb_num;
            }
        }
    }
}

#[test]
fn encode_init_matches_ffmpeg_c() {
    let fx = parse_fixture(include_str!("oracle_video_ituh263enc/header.hex"));
    let codec_ids = [AV_CODEC_ID_H263, AV_CODEC_ID_H263P, AV_CODEC_ID_H263P, AV_CODEC_ID_H263P, 21, 12]; // FLV1=21, MPEG4=12
    let umv = [0, 0, 1, 0, 0, 0];
    let mq = [0, 0, 0, 1, 0, 0];
    let aic = [0, 1, 0, 0, 0, 0];
    for k in 0..6 {
        let mut m = MPVMainEncContext::default();
        m.s.c.codec_id = codec_ids[k];
        m.s.umvplus = umv[k];
        m.s.modified_quant = mq[k];
        m.s.c.h263_aic = aic[k];
        m.s.c.height = 144;
        for i in 0..64 {
            m.s.c.idsp.idct_permutation[i] = i as u8;
        }
        ff_h263_encode_init(&mut m);
        assert_eq!(m.s.min_qcoeff, fx_int(&fx, &format!("init_k{k}_minq")), "minq k{k}");
        assert_eq!(m.s.max_qcoeff, fx_int(&fx, &format!("init_k{k}_maxq")), "maxq k{k}");
        assert_eq!(m.s.ac_esc_length, fx_int(&fx, &format!("init_k{k}_esc")), "esc k{k}");
        assert_eq!(m.s.gob_index, fx_int(&fx, &format!("init_k{k}_gob")), "gob k{k}");
        assert_eq!(
            i32::from(m.encode_picture_header.is_some()),
            fx_int(&fx, &format!("init_k{k}_ph")),
            "ph k{k}"
        );
        assert_eq!(
            i32::from(m.s.encode_mb.is_some()),
            fx_int(&fx, &format!("init_k{k}_emb")),
            "emb k{k}"
        );
        // fcode_tab
        let want_fcode = fx_bytes(&fx, &format!("init_k{k}_fcode"));
        if want_fcode.is_empty() {
            assert!(m.fcode_tab.is_empty(), "fcode k{k}");
        } else {
            assert_eq!(m.fcode_tab, want_fcode, "fcode k{k}");
        }
        // mv_penalty
        let want_mvp = fx_bytes(&fx, &format!("init_k{k}_mvp"));
        if let Some(rows) = m.s.me.mv_penalty.first() {
            let flat: Vec<u8> = m.s.me.mv_penalty.iter().flat_map(|r| r.iter().map(|&v| v as u8)).collect();
            let _ = rows;
            if k == 0 {
                assert_eq!(flat, want_mvp, "mvp k{k}");
            } else {
                assert_eq!(fnv1a(&flat), fx_hash(&fx, &format!("init_k{k}_mvp")), "mvp hash k{k}");
            }
        } else {
            assert!(want_mvp.is_empty(), "mvp empty k{k}");
        }
        // intra / intralast / inter
        for (suffix, field) in [
            ("intra", &m.s.intra_ac_vlc_length),
            ("intralast", &m.s.intra_ac_vlc_last_length),
            ("inter", &m.s.inter_ac_vlc_length),
        ] {
            let name = format!("init_k{k}_{suffix}");
            let want = fx_bytes(&fx, &name);
            if field.is_empty() {
                assert!(want.is_empty(), "{name} empty");
            } else if k <= 1 {
                assert_eq!(field.as_slice(), &want[..], "{name}");
            } else {
                assert_eq!(fnv1a(field), fx_hash(&fx, &name), "{name} hash");
            }
        }
        // y_dc_scale_table / chroma_qscale_table (the C oracle initialises
        // them to the Rust struct defaults, so the fixtures are always full)
        for (suffix, field) in [
            ("yesct", &m.s.c.y_dc_scale_table),
            ("chroma", &m.s.c.chroma_qscale_table),
        ] {
            let name = format!("init_k{k}_{suffix}");
            let want = fx_bytes(&fx, &name);
            assert_eq!(want.len(), 32, "{name} len");
            assert_eq!(&field[..], &want[..], "{name}");
        }
        assert_eq!(
            m.s.permutated_intra_h_scantable,
            <[u8; 64]>::try_from(fx_bytes(&fx, &format!("init_k{k}_phs")).as_slice()).unwrap(),
            "phs k{k}"
        );
        assert_eq!(
            m.s.permutated_intra_v_scantable,
            <[u8; 64]>::try_from(fx_bytes(&fx, &format!("init_k{k}_pvs")).as_slice()).unwrap(),
            "pvs k{k}"
        );
    }
}

// ---------------------------------------------------------------------------
// block.hex — h263_encode_block / h263_encode_mb
// ---------------------------------------------------------------------------

/// Mirrors the C oracle's `test_encode_mb` block setup exactly (per-block
/// DC = 100 + block index; pattern 4 adds the AC coefficients).
fn block_pattern(pattern: i32, block: &mut [[i16; 64]; 12]) {
    for (i, b) in block.iter_mut().enumerate() {
        match pattern {
            0 => {}
            4 => {
                b[0] = 100 + i as i16;
                b[1] = 2;
                b[2] = -3;
                b[8] = 4;
                b[9] = -5;
                b[63] = 7;
            }
            _ => {
                b[0] = 100 + i as i16;
            }
        }
    }
}

#[test]
fn encode_block_matches_ffmpeg_c() {
    let fx = parse_fixture(include_str!("oracle_video_ituh263enc/block.hex"));
    for intra in 0..2 {
        for aic in 0..2 {
            for alt in 0..2 {
                if aic != 0 && intra == 0 {
                    continue;
                }
                for pattern in 0..8 {
                    let mut s = MPVEncContext::default();
                    let mut block = [0i16; 64];
                    s.c.mb_intra = intra;
                    s.c.h263_aic = aic;
                    s.alt_inter_vlc = alt;
                    s.c.codec_id = AV_CODEC_ID_H263;
                    s.c.intra_scantable.permutated = ZIGZAG;
                    match pattern {
                        0 => block[0] = 100,
                        1 => block[0] = 128,
                        2 => block[0] = 300,
                        3 => block[0] = 0,
                        4 => {
                            block[0] = 50;
                            block[1] = 1;
                            block[2] = -2;
                            block[8] = 3;
                            block[9] = -1;
                        }
                        5 => {
                            block[0] = 50;
                            block[1] = 130;
                            block[2] = -130;
                            block[8] = 200;
                            block[9] = -200;
                        }
                        6 => {
                            block[0] = 50;
                            block[40] = 5;
                            block[63] = -7;
                        }
                        _ => {
                            block[0] = 77;
                            block[1] = 2;
                            block[3] = -3;
                            block[10] = 4;
                            block[25] = -5;
                            block[63] = 6;
                        }
                    }
                    s.c.block_last_index[0] = 63;
                    s.pb = Pb::with_size(512);
                    h263_encode_block(&mut s, &mut block, 0);
                    let nbits = s.pb.put_bits_count() as usize;
                    s.pb.flush_put_bits();
                    let bytes = s.pb.buf[..s.pb.buf_ptr].to_vec();
                    let name = format!("blk_i{intra}_a{aic}_alt{alt}_p{pattern}");
                    assert_pb_fixture(&fx, &name, (nbits, bytes));
                    let want_blk = fx_bytes(&fx, &format!("{name}_blk"));
                    assert_eq!(i16_bytes(&block), want_blk, "{name} block");
                }
            }
        }
    }
    // FLV1 escape path
    for pattern in 4..6 {
        let mut s = MPVEncContext::default();
        let mut block = [0i16; 64];
        s.c.mb_intra = 0;
        s.c.codec_id = 21; // AV_CODEC_ID_FLV1
        s.c.intra_scantable.permutated = ZIGZAG;
        block[0] = 50;
        if pattern == 4 {
            block[1] = 130;
            block[2] = -130;
        } else {
            block[1] = 200;
            block[2] = -200;
            block[8] = 64;
        }
        s.c.block_last_index[0] = 63;
        s.pb = Pb::with_size(512);
        h263_encode_block(&mut s, &mut block, 0);
        let nbits = s.pb.put_bits_count() as usize;
        s.pb.flush_put_bits();
        let bytes = s.pb.buf[..s.pb.buf_ptr].to_vec();
        assert_pb_fixture(&fx, &format!("blk_flv_p{pattern}"), (nbits, bytes));
    }
}

struct MbConfig {
    name: &'static str,
    mb_intra: i32,
    pict_type: i32,
    mv_type: i32,
    dquant: i32,
    alt_inter_vlc: i32,
    aic: i32,
    modified_quant: i32,
    umvplus: i32,
    flags: i32,
    pattern: i32,
}

fn mb_configs() -> Vec<MbConfig> {
    vec![
        MbConfig { name: "mb_skip", mb_intra: 0, pict_type: AV_PICTURE_TYPE_P, mv_type: MV_TYPE_16X16, dquant: 0, alt_inter_vlc: 0, aic: 0, modified_quant: 0, umvplus: 0, flags: 0, pattern: 0 },
        MbConfig { name: "mb_inter16", mb_intra: 0, pict_type: AV_PICTURE_TYPE_P, mv_type: MV_TYPE_16X16, dquant: 0, alt_inter_vlc: 0, aic: 0, modified_quant: 0, umvplus: 0, flags: 0, pattern: 4 },
        MbConfig { name: "mb_inter16_dq", mb_intra: 0, pict_type: AV_PICTURE_TYPE_P, mv_type: MV_TYPE_16X16, dquant: 1, alt_inter_vlc: 0, aic: 0, modified_quant: 0, umvplus: 0, flags: 0, pattern: 4 },
        MbConfig { name: "mb_inter16_umv", mb_intra: 0, pict_type: AV_PICTURE_TYPE_P, mv_type: MV_TYPE_16X16, dquant: 0, alt_inter_vlc: 0, aic: 0, modified_quant: 0, umvplus: 1, flags: 0, pattern: 4 },
        MbConfig { name: "mb_inter8", mb_intra: 0, pict_type: AV_PICTURE_TYPE_P, mv_type: MV_TYPE_8X8, dquant: 0, alt_inter_vlc: 0, aic: 0, modified_quant: 0, umvplus: 0, flags: 0, pattern: 4 },
        MbConfig { name: "mb_inter8_umv", mb_intra: 0, pict_type: AV_PICTURE_TYPE_P, mv_type: MV_TYPE_8X8, dquant: 0, alt_inter_vlc: 0, aic: 0, modified_quant: 0, umvplus: 1, flags: 0, pattern: 4 },
        MbConfig { name: "mb_inter_aiv", mb_intra: 0, pict_type: AV_PICTURE_TYPE_P, mv_type: MV_TYPE_16X16, dquant: 0, alt_inter_vlc: 1, aic: 0, modified_quant: 0, umvplus: 0, flags: 0, pattern: 4 },
        MbConfig { name: "mb_inter_aiv8", mb_intra: 0, pict_type: AV_PICTURE_TYPE_P, mv_type: MV_TYPE_8X8, dquant: 0, alt_inter_vlc: 1, aic: 0, modified_quant: 0, umvplus: 0, flags: 0, pattern: 4 },
        MbConfig { name: "mb_intra_i", mb_intra: 1, pict_type: AV_PICTURE_TYPE_I, mv_type: MV_TYPE_16X16, dquant: 0, alt_inter_vlc: 0, aic: 0, modified_quant: 0, umvplus: 0, flags: 0, pattern: 4 },
        MbConfig { name: "mb_intra_i_dq", mb_intra: 1, pict_type: AV_PICTURE_TYPE_I, mv_type: MV_TYPE_16X16, dquant: 1, alt_inter_vlc: 0, aic: 0, modified_quant: 0, umvplus: 0, flags: 0, pattern: 4 },
        MbConfig { name: "mb_intra_p", mb_intra: 1, pict_type: AV_PICTURE_TYPE_P, mv_type: MV_TYPE_16X16, dquant: 0, alt_inter_vlc: 0, aic: 0, modified_quant: 0, umvplus: 0, flags: 0, pattern: 4 },
        MbConfig { name: "mb_intra_aic", mb_intra: 1, pict_type: AV_PICTURE_TYPE_I, mv_type: MV_TYPE_16X16, dquant: 0, alt_inter_vlc: 0, aic: 1, modified_quant: 0, umvplus: 0, flags: 0, pattern: 4 },
        MbConfig { name: "mb_intra_aic_mq", mb_intra: 1, pict_type: AV_PICTURE_TYPE_I, mv_type: MV_TYPE_16X16, dquant: 0, alt_inter_vlc: 0, aic: 1, modified_quant: 1, umvplus: 0, flags: 0, pattern: 4 },
        MbConfig { name: "mb_pass1", mb_intra: 0, pict_type: AV_PICTURE_TYPE_P, mv_type: MV_TYPE_16X16, dquant: 0, alt_inter_vlc: 0, aic: 0, modified_quant: 0, umvplus: 0, flags: AV_CODEC_FLAG_PASS1, pattern: 4 },
        MbConfig { name: "mb_pass1_intra", mb_intra: 1, pict_type: AV_PICTURE_TYPE_I, mv_type: MV_TYPE_16X16, dquant: 0, alt_inter_vlc: 0, aic: 0, modified_quant: 0, umvplus: 0, flags: AV_CODEC_FLAG_PASS1, pattern: 4 },
    ]
}

#[test]
fn encode_mb_matches_ffmpeg_c() {
    let fx = parse_fixture(include_str!("oracle_video_ituh263enc/block.hex"));
    let mb_width = 11;
    let mb_height = 9;
    let mb_stride = mb_width + 1;
    let b8_stride = 2 * mb_width + 1;
    let b8_array = b8_stride * mb_height * 2;
    let mv_size = b8_array + 2 * (mb_height + 2) * mb_stride + 32;
    let dc_size = b8_array + 2 * mb_stride * (mb_height + 2) + 32;
    let mb_x = 3;
    let mb_y = 2;
    let mut block_index = [0i32; 6];
    block_index[0] = b8_stride * (mb_y * 2) - 2 + mb_x * 2;
    block_index[1] = b8_stride * (mb_y * 2) - 1 + mb_x * 2;
    block_index[2] = b8_stride * (mb_y * 2 + 1) - 2 + mb_x * 2;
    block_index[3] = b8_stride * (mb_y * 2 + 1) - 1 + mb_x * 2;
    block_index[4] = mb_stride * (mb_y + 1) + b8_array + mb_x - 1;
    block_index[5] = mb_stride * (mb_y + mb_height + 2) + b8_array + mb_x - 1;
    for cfg in mb_configs() {
        let mut s = MPVEncContext::default();
        let mut block = [[0i16; 64]; 12];
        // C initialises per-int16 ((int16_t*)mv)[i] = (i%17)-8; build flat then
        // chunk into pairs (NOT equal-valued pairs).
        let mv_flat: Vec<i16> = (0..2 * mv_size).map(|i| ((i % 17) as i16) - 8).collect();
        let mv: Vec<[i16; 2]> = mv_flat.chunks(2).map(|c| [c[0], c[1]]).collect();
        let dc: Vec<i16> = vec![1024; dc_size as usize];
        s.c.mb_x = mb_x;
        s.c.mb_y = mb_y;
        s.c.mb_width = mb_width;
        s.c.mb_height = mb_height;
        s.c.mb_stride = mb_stride;
        s.c.b8_stride = b8_stride;
        s.c.mb_num = mb_width * mb_height;
        s.c.mb_intra = cfg.mb_intra;
        s.c.pict_type = cfg.pict_type;
        s.c.mv_type = cfg.mv_type;
        s.dquant = cfg.dquant;
        s.alt_inter_vlc = cfg.alt_inter_vlc;
        s.c.h263_aic = cfg.aic;
        s.modified_quant = cfg.modified_quant;
        s.umvplus = cfg.umvplus;
        s.c.avctx = Avctx::default();
        s.c.avctx.flags = cfg.flags;
        s.c.y_dc_scale = 8;
        s.c.c_dc_scale = 8;
        s.c.block_wrap = [b8_stride, b8_stride, b8_stride, b8_stride, mb_stride, mb_stride];
        s.c.block_index = block_index;
        s.c.dc_val_base = OffTable { base: dc.clone(), off: 0 };
        let pic = Rc::new(RefCell::new(MPVPicture {
            motion_val_base: [
                OffTable { base: mv.clone(), off: (mv_size / 2) as usize },
                OffTable { base: mv, off: 0 },
            ],
            ..Default::default()
        }));
        s.c.cur_pic = MPVWorkPicture {
            ptr: Some(pic),
            ..Default::default()
        };
        s.c.intra_scantable.permutated = ZIGZAG;
        s.block = [[0i16; 64]; 12];
        s.lambda2 = 118 * 118;
        for b in 0..6 {
            s.c.block_last_index[b] = if cfg.pattern == 0 { -1 } else { 63 };
        }
        block_pattern(cfg.pattern, &mut block);
        for b in 0..4 {
            if let Some(p) = &s.c.cur_pic.ptr {
                let mut bp = p.borrow_mut();
                let off = bp.motion_val_base[0].off;
                let idx = (off as i32 + block_index[b]) as usize;
                let b = b as i32;
                bp.motion_val_base[0].base[idx] = [(b * 3 - 2) as i16, (b - 1) as i16];
            }
        }
        s.c.mv[0][0][0] = 5;
        s.c.mv[0][0][1] = -3;
        s.last_bits = 0;
        s.pb = Pb::with_size(1024);
        h263_encode_mb(&mut s, &mut block, 5, -3);
        let nbits = s.pb.put_bits_count() as usize;
        s.pb.flush_put_bits();
        let bytes = s.pb.buf[..s.pb.buf_ptr].to_vec();
        assert_pb_fixture(&fx, cfg.name, (nbits, bytes));
        let want_blk = fx_bytes(&fx, &format!("{}_blk", cfg.name));
        let mut flat = Vec::new();
        for b in block[..6].iter() {
            flat.extend_from_slice(&i16_bytes(b));
        }
        assert_eq!(flat, want_blk, "{} block", cfg.name);
        let want_dc = fx_bytes(&fx, &format!("{}_dc", cfg.name));
        assert_eq!(i16_bytes(&s.c.dc_val_base.base), want_dc, "{} dc", cfg.name);
        let want_stats = fx_bytes(&fx, &format!("{}_stats", cfg.name));
        let stats = [s.mv_bits, s.i_tex_bits, s.p_tex_bits, s.i_count, s.misc_bits, s.last_bits];
        assert_eq!(i32_bytes(&stats), want_stats, "{} stats", cfg.name);
    }
}

// ---------------------------------------------------------------------------
// Live ffmpeg 9.1 oracle (full I-frame encode vs the CLI)
// ---------------------------------------------------------------------------

fn oracle_ffmpeg() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("ORACLE_FFMPEG") {
        return Some(p.into());
    }
    let exe = if cfg!(windows) { "ffmpeg.exe" } else { "ffmpeg" };
    let path = std::env::var_os("PATH").unwrap_or_default();
    for dir in std::env::split_paths(&path) {
        let candidate = dir.join(exe);
        if !candidate.is_file() {
            continue;
        }
        if let Ok(out) = Command::new(&candidate).arg("-version").output() {
            let text = String::from_utf8_lossy(&out.stdout);
            if text.contains("ffmpeg version") && !text.contains("rustmpeg") {
                return Some(candidate);
            }
        }
    }
    None
}

/// Build the picture header for the live config (H.263 / H.263P, I-frame,
/// 176x144 QCIF, 1/25, SAR 1/1, qscale 2, picture_number 0) — the same
/// parameters the CLI oracle is invoked with.  Returns `(nbits, bytes)`.
fn live_header(codec_id: i32) -> (usize, Vec<u8>) {
    let mut m = MPVMainEncContext::default();
    m.s.c.avctx = Avctx::default();
    m.s.c.codec_id = codec_id;
    m.s.c.pict_type = AV_PICTURE_TYPE_I;
    m.s.c.width = 176;
    m.s.c.height = 144;
    m.s.c.avctx.time_base = AVRational::new(1, 25);
    m.s.c.avctx.sample_aspect_ratio = AVRational::new(1, 1);
    m.s.c.qscale = 2;
    m.s.c.mb_width = 11;
    m.s.c.mb_height = 9;
    m.s.c.mb_num = 99;
    m.s.c.mb_x = 0;
    m.s.c.mb_y = 0;
    m.s.pb = Pb::with_size(256);
    let ret = h263_encode_picture_header(&mut m);
    assert_eq!(ret, 0, "h263_encode_picture_header");
    let nbits = m.s.pb.put_bits_count() as usize;
    m.s.pb.flush_put_bits();
    (nbits, m.s.pb.buf[..m.s.pb.buf_ptr].to_vec())
}

/// Locate ffprobe (same PATH walk as [`oracle_ffmpeg`]).
fn oracle_ffprobe() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("ORACLE_FFPROBE") {
        return Some(p.into());
    }
    let exe = if cfg!(windows) { "ffprobe.exe" } else { "ffprobe" };
    let path = std::env::var_os("PATH").unwrap_or_default();
    for dir in std::env::split_paths(&path) {
        let candidate = dir.join(exe);
        if !candidate.is_file() {
            continue;
        }
        if let Ok(out) = Command::new(&candidate).arg("-version").output() {
            let text = String::from_utf8_lossy(&out.stdout);
            if text.contains("ffprobe version") && !text.contains("rustmpeg") {
                return Some(candidate);
            }
        }
    }
    None
}

/// Parse `ffprobe -show_packets -show_data -of default=nw=1` output into the
/// concatenated packet bytes.  Each data line is
/// `00000000: 0000 8002 ...  ASCII`; the hex groups precede the 2-space +
/// ASCII column.
fn ffprobe_packet_bytes(ffprobe: &Path, file: &Path) -> Option<Vec<u8>> {
    let out = Command::new(ffprobe)
        .args([
            "-v", "error", "-select_streams", "v:0",
            "-show_packets", "-show_data", "-of", "default=nw=1",
            file.to_str()?,
        ])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let mut bytes = Vec::new();
    let mut in_data = false;
    for line in text.lines() {
        if line == "data=" {
            in_data = true;
            continue;
        }
        if !in_data {
            continue;
        }
        let Some((_off, rest)) = line.split_once(": ") else {
            continue;
        };
        let hexpart = rest.split("  ").next().unwrap_or("");
        let cleaned: String = hexpart.chars().filter(|c| c.is_ascii_hexdigit()).collect();
        if cleaned.len() % 2 != 0 || cleaned.is_empty() {
            continue;
        }
        let b: Vec<u8> = cleaned
            .as_bytes()
            .chunks(2)
            .map(|c| {
                let hi = (c[0] as char).to_digit(16).unwrap() as u8;
                let lo = (c[1] as char).to_digit(16).unwrap() as u8;
                (hi << 4) | lo
            })
            .collect();
        bytes.extend_from_slice(&b);
    }
    if bytes.is_empty() {
        None
    } else {
        Some(bytes)
    }
}

/// Live ffmpeg 9.1 oracle: compares this module's picture header against the
/// header prefix of a real ffmpeg-encoded I-frame.
///
/// The full `ff_mpv_encode_picture` path is *not* used: the generic core's
/// `load_input_picture` plane-copy does `b.f.buf[i].unwrap()` per plane, but
/// `av_frame_get_buffer` allocates a single `buf[0]` for all planes (a
/// pre-existing core limitation, not this module's).  The picture header is
/// written by `h263_encode_picture_header` before any macroblock data, so
/// comparing its `nbits` against the stream prefix is a complete, bit-exact
/// verification of the header writer against real ffmpeg.  h263p is muxed
/// into nut (the raw `h263` muxer rejects h263p) and its first packet is
/// extracted with ffprobe.
#[test]
fn live_ffmpeg_oracle() {
    let Some(ff) = oracle_ffmpeg() else {
        eprintln!("skipping live_ffmpeg_oracle: no system ffmpeg 9.1 on PATH");
        return;
    };
    let dir = std::env::temp_dir().join(format!("rustmpeg_ituh263enc_oracle_{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("create temp dir");

    // h263 (v1): raw elementary stream.
    let out = dir.join("out.h263");
    let res = Command::new(&ff)
        .args([
            "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "testsrc=size=176x144:rate=25",
            "-frames:v", "1", "-c:v", "h263",
            "-flags", "+bitexact", "-threads", "1",
            "-q:v", "2", "-g", "1",
            "-f", "h263", out.to_str().unwrap(),
        ])
        .output();
    match res {
        Ok(o) if o.status.success() => {
            let ff_bytes = std::fs::read(&out).expect("read oracle output");
            let (nbits, ours) = live_header(AV_CODEC_ID_H263);
            assert_bits_eq(
                &ours,
                &ff_bytes,
                nbits,
                "live ffmpeg 9.1 h263 I-frame picture header",
            );
        }
        other => eprintln!(
            "skipping live h263 header: ffmpeg failed: {:?}",
            other.map(|o| String::from_utf8_lossy(&o.stderr).to_string())
        ),
    }

    // h263p: nut container + ffprobe first-packet extraction.
    if let Some(fp) = oracle_ffprobe() {
        let nut = dir.join("outp.nut");
        let res = Command::new(&ff)
            .args([
                "-hide_banner", "-loglevel", "error", "-y",
                "-f", "lavfi", "-i", "testsrc=size=176x144:rate=25",
                "-frames:v", "1", "-c:v", "h263p",
                "-flags", "+bitexact", "-threads", "1",
                "-q:v", "2", "-g", "1",
                "-f", "nut", nut.to_str().unwrap(),
            ])
            .output();
        match res {
            Ok(o) if o.status.success() => {
                if let Some(pkt) = ffprobe_packet_bytes(&fp, &nut) {
                    let (nbits, ours) = live_header(AV_CODEC_ID_H263P);
                    assert_bits_eq(
                        &ours,
                        &pkt,
                        nbits,
                        "live ffmpeg 9.1 h263p I-frame picture header",
                    );
                } else {
                    eprintln!("skipping live h263p header: ffprobe packet extraction failed");
                }
            }
            other => eprintln!(
                "skipping live h263p header: ffmpeg failed: {:?}",
                other.map(|o| String::from_utf8_lossy(&o.stderr).to_string())
            ),
        }
    } else {
        eprintln!("skipping live h263p header: no ffprobe on PATH");
    }

    let _ = std::fs::remove_dir_all(&dir);
}
