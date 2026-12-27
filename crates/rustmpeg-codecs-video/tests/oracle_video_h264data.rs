//! Oracle tests for `rustmpeg_codecs_video::h264data` - the constant tables
//! of `FFmpeg` release/9.1 `libavcodec/h264data.c`.
//!
//! The C file contains no functions, only data, so the checks are:
//!
//! * data equality against hex fixtures dumped from the pinned release/9.1
//!   `h264data.c` compiled verbatim with gcc (stub headers reproduce only the
//!   types/macros the translation unit needs),
//! * an FNV-1a 64 checksum of the concatenated tables in C declaration order,
//!   as printed by that C dumper,
//! * structural properties (permutations, scan orders, QP arithmetic, struct
//!   layout),
//! * a runtime oracle: walk `PATH` for a real ffmpeg/ffprobe (skipping the
//!   workspace's own `target` CLI binaries and any build whose `-version`
//!   mentions "rustmpeg"), then locate every table byte for byte inside that
//!   binary.

use std::io::Read;
use std::path::Path;
use std::process::Command;

/// FNV-1a 64 of the concatenation of all tables in C declaration order
/// (`ff_h264_golomb_to_pict_type`, `ff_h264_golomb_to_intra4x4_cbp`,
/// `ff_h264_golomb_to_inter_cbp`, `ff_h264_chroma_dc_scan`,
/// `ff_h264_chroma422_dc_scan`, `ff_h264_i_mb_type_info`,
/// `ff_h264_p_mb_type_info`, `ff_h264_p_sub_mb_type_info`,
/// `ff_h264_b_mb_type_info`, `ff_h264_b_sub_mb_type_info`,
/// `ff_h264_dequant4_coeff_init`, `ff_h264_dequant8_coeff_init_scan`,
/// `ff_h264_dequant8_coeff_init`, `ff_h264_quant_rem6`,
/// `ff_h264_quant_div6`, `ff_h264_chroma_qp`), printed by the
/// gcc-compiled C dumper.
const C_DUMP_FNV1A64: u64 = 0x0ce7_f8ed_7bfa_c948;
const C_DUMP_LEN: usize = 1259;

const FF_H264_GOLOMB_TO_PICT_TYPE_HEX: &str = "0203010605";
const FF_H264_GOLOMB_TO_INTRA4X4_CBP_HEX: &str = "2f1f0f00171b1d1e070b0d0e272b2d2e1003050a0c13151a1c23252a2c01020408111214180609161920212224282629";
const FF_H264_GOLOMB_TO_INTER_CBP_HEX: &str = "0010010204082003050a0c0f2f070b0d0e06091f23252a2c21222428272b2d2e1112141813151a1c171b1d1e16192629";
const FF_H264_CHROMA_DC_SCAN_HEX: &str = "00102030";
const FF_H264_CHROMA422_DC_SCAN_HEX: &str = "0020104060305070";
const FF_H264_I_MB_TYPE_INFO_HEX: &str = "0100ffff0200020002000100020000000200030002000210020001100200001002000310020002200200012002000020020003200200020f0200010f0200000f0200030f0200021f0200011f0200001f0200031f0200022f0200012f0200002f0200032f0400ffff";
const FF_H264_P_MB_TYPE_INFO_HEX: &str = "0810010010300200203002004030040040320400";
const FF_H264_P_SUB_MB_TYPE_INFO_HEX: &str = "08100100101002002010020040100400";
const FF_H264_B_MB_TYPE_INFO_HEX: &str = "00f10100081001000840010008500100103002002030020010c0020020c002001090020020900200106002002060020010b0020020b0020010e0020020e00200107002002070020010d0020020d0020010f0020020f0020040f00400";
const FF_H264_B_SUB_MB_TYPE_INFO_HEX: &str = "00010100081001000840010008500100103002002030020010c0020020c0020010f0020020f002004030040040c0040040f00400";
const FF_H264_DEQUANT4_COEFF_INIT_HEX: &str = "0a0d100b0e120d10140e121710141912171d";
const FF_H264_DEQUANT8_COEFF_INIT_SCAN_HEX: &str = "00030403030105010405020503010501";
const FF_H264_DEQUANT8_COEFF_INIT_HEX: &str =
    "141220131918161323151c1a1a172a18211f1c192d1a2321201c331e282624203a222e2b";
const FF_H264_QUANT_REM6_HEX: &str = "00010203040500010203040500010203040500010203040500010203040500010203040500010203040500010203040500010203040500010203040500010203040500010203040500010203040500010203040500010203";
const FF_H264_QUANT_DIV6_HEX: &str = "0000000000000101010101010202020202020303030303030404040404040505050505050606060606060707070707070808080808080909090909090a0a0a0a0a0a0b0b0b0b0b0b0c0c0c0c0c0c0d0d0d0d0d0d0e0e0e0e";
const FF_H264_CHROMA_QP_HEX: &str = "000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1d1e1f20202122222323242425252526262627272727000000000000000000000000000000000000000000000000000000000000000000000000000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f20212223232425262627282829292a2a2b2b2b2c2c2c2d2d2d2d000000000000000000000000000000000000000000000000000000000000000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f20212223242526272829292a2b2c2c2d2e2e2f2f303031313132323233333333000000000000000000000000000000000000000000000000000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f202122232425262728292a2b2c2d2e2f2f303132323334343535363637373738383839393939000000000000000000000000000000000000000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f202122232425262728292a2b2c2d2e2f3031323334353536373838393a3a3b3b3c3c3d3d3d3e3e3e3f3f3f3f000000000000000000000000000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f202122232425262728292a2b2c2d2e2f303132333435363738393a3b3b3c3d3e3e3f40404141424243434344444445454545000000000000000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f202122232425262728292a2b2c2d2e2f303132333435363738393a3b3c3d3e3f40414142434444454646474748484949494a4a4a4b4b4b4b";

fn hex_bytes(s: &str) -> Vec<u8> {
    let s = s.trim();
    assert_eq!(s.len() % 2, 0, "odd hex string length");
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).expect("valid hex digit"))
        .collect()
}

fn fnv1a64(data: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in data {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// `IMbInfo` records as the C compiler lays them out: little-endian
/// `uint16_t type`, `uint8_t pred_mode`, `uint8_t cbp` (4 bytes).
fn imb_bytes(t: &[rustmpeg_codecs_video::h264data::IMbInfo]) -> Vec<u8> {
    let mut v = Vec::with_capacity(t.len() * 4);
    for e in t {
        v.extend_from_slice(&e.typ.to_le_bytes());
        v.push(e.pred_mode);
        v.push(e.cbp);
    }
    v
}

/// `PMbInfo` records as the C compiler lays them out: little-endian
/// `uint16_t type`, `uint8_t partition_count`, zero padding byte (4 bytes).
fn pmb_bytes(t: &[rustmpeg_codecs_video::h264data::PMbInfo]) -> Vec<u8> {
    let mut v = Vec::with_capacity(t.len() * 4);
    for e in t {
        v.extend_from_slice(&e.typ.to_le_bytes());
        v.push(e.partition_count);
        v.push(0);
    }
    v
}

fn flatten_rows<const N: usize>(rows: &[[u8; N]]) -> Vec<u8> {
    let mut v = Vec::with_capacity(rows.len() * N);
    for row in rows {
        v.extend_from_slice(row);
    }
    v
}

#[test]
fn tables_match_c_source_hex() {
    assert_eq!(
        &rustmpeg_codecs_video::h264data::ff_h264_golomb_to_pict_type[..],
        &hex_bytes(FF_H264_GOLOMB_TO_PICT_TYPE_HEX)[..]
    );
    assert_eq!(
        &rustmpeg_codecs_video::h264data::ff_h264_golomb_to_intra4x4_cbp[..],
        &hex_bytes(FF_H264_GOLOMB_TO_INTRA4X4_CBP_HEX)[..]
    );
    assert_eq!(
        &rustmpeg_codecs_video::h264data::ff_h264_golomb_to_inter_cbp[..],
        &hex_bytes(FF_H264_GOLOMB_TO_INTER_CBP_HEX)[..]
    );
    assert_eq!(
        &rustmpeg_codecs_video::h264data::ff_h264_chroma_dc_scan[..],
        &hex_bytes(FF_H264_CHROMA_DC_SCAN_HEX)[..]
    );
    assert_eq!(
        &rustmpeg_codecs_video::h264data::ff_h264_chroma422_dc_scan[..],
        &hex_bytes(FF_H264_CHROMA422_DC_SCAN_HEX)[..]
    );
    assert_eq!(
        imb_bytes(&rustmpeg_codecs_video::h264data::ff_h264_i_mb_type_info),
        hex_bytes(FF_H264_I_MB_TYPE_INFO_HEX)
    );
    assert_eq!(
        pmb_bytes(&rustmpeg_codecs_video::h264data::ff_h264_p_mb_type_info),
        hex_bytes(FF_H264_P_MB_TYPE_INFO_HEX)
    );
    assert_eq!(
        pmb_bytes(&rustmpeg_codecs_video::h264data::ff_h264_p_sub_mb_type_info),
        hex_bytes(FF_H264_P_SUB_MB_TYPE_INFO_HEX)
    );
    assert_eq!(
        pmb_bytes(&rustmpeg_codecs_video::h264data::ff_h264_b_mb_type_info),
        hex_bytes(FF_H264_B_MB_TYPE_INFO_HEX)
    );
    assert_eq!(
        pmb_bytes(&rustmpeg_codecs_video::h264data::ff_h264_b_sub_mb_type_info),
        hex_bytes(FF_H264_B_SUB_MB_TYPE_INFO_HEX)
    );
    assert_eq!(
        flatten_rows(&rustmpeg_codecs_video::h264data::ff_h264_dequant4_coeff_init),
        hex_bytes(FF_H264_DEQUANT4_COEFF_INIT_HEX)
    );
    assert_eq!(
        &rustmpeg_codecs_video::h264data::ff_h264_dequant8_coeff_init_scan[..],
        &hex_bytes(FF_H264_DEQUANT8_COEFF_INIT_SCAN_HEX)[..]
    );
    assert_eq!(
        flatten_rows(&rustmpeg_codecs_video::h264data::ff_h264_dequant8_coeff_init),
        hex_bytes(FF_H264_DEQUANT8_COEFF_INIT_HEX)
    );
    assert_eq!(
        &rustmpeg_codecs_video::h264data::ff_h264_quant_rem6[..],
        &hex_bytes(FF_H264_QUANT_REM6_HEX)[..]
    );
    assert_eq!(
        &rustmpeg_codecs_video::h264data::ff_h264_quant_div6[..],
        &hex_bytes(FF_H264_QUANT_DIV6_HEX)[..]
    );
    assert_eq!(
        flatten_rows(&rustmpeg_codecs_video::h264data::ff_h264_chroma_qp),
        hex_bytes(FF_H264_CHROMA_QP_HEX)
    );
}

#[test]
fn fnv1a64_checksum_matches_c_dump() {
    let mut all = Vec::new();
    all.extend_from_slice(&rustmpeg_codecs_video::h264data::ff_h264_golomb_to_pict_type);
    all.extend_from_slice(&rustmpeg_codecs_video::h264data::ff_h264_golomb_to_intra4x4_cbp);
    all.extend_from_slice(&rustmpeg_codecs_video::h264data::ff_h264_golomb_to_inter_cbp);
    all.extend_from_slice(&rustmpeg_codecs_video::h264data::ff_h264_chroma_dc_scan);
    all.extend_from_slice(&rustmpeg_codecs_video::h264data::ff_h264_chroma422_dc_scan);
    all.extend_from_slice(&imb_bytes(
        &rustmpeg_codecs_video::h264data::ff_h264_i_mb_type_info,
    ));
    all.extend_from_slice(&pmb_bytes(
        &rustmpeg_codecs_video::h264data::ff_h264_p_mb_type_info,
    ));
    all.extend_from_slice(&pmb_bytes(
        &rustmpeg_codecs_video::h264data::ff_h264_p_sub_mb_type_info,
    ));
    all.extend_from_slice(&pmb_bytes(
        &rustmpeg_codecs_video::h264data::ff_h264_b_mb_type_info,
    ));
    all.extend_from_slice(&pmb_bytes(
        &rustmpeg_codecs_video::h264data::ff_h264_b_sub_mb_type_info,
    ));
    all.extend_from_slice(&flatten_rows(
        &rustmpeg_codecs_video::h264data::ff_h264_dequant4_coeff_init,
    ));
    all.extend_from_slice(&rustmpeg_codecs_video::h264data::ff_h264_dequant8_coeff_init_scan);
    all.extend_from_slice(&flatten_rows(
        &rustmpeg_codecs_video::h264data::ff_h264_dequant8_coeff_init,
    ));
    all.extend_from_slice(&rustmpeg_codecs_video::h264data::ff_h264_quant_rem6);
    all.extend_from_slice(&rustmpeg_codecs_video::h264data::ff_h264_quant_div6);
    all.extend_from_slice(&flatten_rows(
        &rustmpeg_codecs_video::h264data::ff_h264_chroma_qp,
    ));
    assert_eq!(all.len(), C_DUMP_LEN);
    assert_eq!(fnv1a64(&all), C_DUMP_FNV1A64);
}

#[test]
fn table_properties() {
    // QP_MAX_NUM (h264.h) is 51 + 6*6; every QP-indexed table has 88 entries.
    assert_eq!(rustmpeg_codecs_video::h264data::QP_MAX_NUM, 87);
    assert_eq!(
        rustmpeg_codecs_video::h264data::ff_h264_quant_rem6.len(),
        rustmpeg_codecs_video::h264data::QP_MAX_NUM + 1
    );
    assert_eq!(rustmpeg_codecs_video::h264data::ff_h264_chroma_qp.len(), 7);
    assert_eq!(
        rustmpeg_codecs_video::h264data::ff_h264_chroma_qp[0].len(),
        rustmpeg_codecs_video::h264data::QP_MAX_NUM + 1
    );

    // ff_h264_golomb_to_pict_type is P, B, I, SP, SI.
    assert_eq!(
        rustmpeg_codecs_video::h264data::ff_h264_golomb_to_pict_type,
        [2, 3, 1, 6, 5]
    );

    // Both CBP tables are permutations of 0..=47.
    for (name, table) in [
        (
            "intra4x4",
            &rustmpeg_codecs_video::h264data::ff_h264_golomb_to_intra4x4_cbp[..],
        ),
        (
            "inter",
            &rustmpeg_codecs_video::h264data::ff_h264_golomb_to_inter_cbp[..],
        ),
    ] {
        let mut seen = [false; 48];
        for &v in table {
            assert!((v as usize) < 48, "{name} cbp value {v} out of range");
            seen[v as usize] = true;
        }
        assert!(
            seen.iter().all(|&s| s),
            "{name} cbp table is a permutation of 0..=47"
        );
    }

    // Chroma DC scan orders.
    assert_eq!(
        rustmpeg_codecs_video::h264data::ff_h264_chroma_dc_scan,
        [0, 16, 32, 48]
    );
    assert_eq!(
        rustmpeg_codecs_video::h264data::ff_h264_chroma422_dc_scan,
        [0, 32, 16, 64, 96, 48, 80, 112]
    );

    // Struct layout matches the C headers (uint16_t + uint8_t + uint8_t).
    assert_eq!(
        core::mem::size_of::<rustmpeg_codecs_video::h264data::IMbInfo>(),
        4
    );
    assert_eq!(
        core::mem::align_of::<rustmpeg_codecs_video::h264data::IMbInfo>(),
        2
    );
    assert_eq!(
        core::mem::offset_of!(rustmpeg_codecs_video::h264data::IMbInfo, typ),
        0
    );
    assert_eq!(
        core::mem::offset_of!(rustmpeg_codecs_video::h264data::IMbInfo, pred_mode),
        2
    );
    assert_eq!(
        core::mem::offset_of!(rustmpeg_codecs_video::h264data::IMbInfo, cbp),
        3
    );
    assert_eq!(
        core::mem::size_of::<rustmpeg_codecs_video::h264data::PMbInfo>(),
        4
    );
    assert_eq!(
        core::mem::align_of::<rustmpeg_codecs_video::h264data::PMbInfo>(),
        2
    );
    assert_eq!(
        core::mem::offset_of!(rustmpeg_codecs_video::h264data::PMbInfo, typ),
        0
    );
    assert_eq!(
        core::mem::offset_of!(rustmpeg_codecs_video::h264data::PMbInfo, partition_count),
        2
    );

    // The first and last intra descriptors are the -1 sentinels.
    let i_mb = &rustmpeg_codecs_video::h264data::ff_h264_i_mb_type_info;
    assert_eq!(i_mb[0].typ, 1 << 0);
    assert_eq!(i_mb[0].pred_mode, u8::MAX);
    assert_eq!(i_mb[0].cbp, u8::MAX);
    assert_eq!(i_mb[25].typ, 1 << 2);
    assert_eq!(i_mb[25].pred_mode, u8::MAX);
    assert_eq!(i_mb[25].cbp, u8::MAX);
    for entry in &i_mb[1..25] {
        assert_eq!(entry.typ, 1 << 1);
    }

    // Partition counts: P macroblocks 1/2/2/4/4, P sub 1/2/2/4,
    // B macroblocks 1*4 then 2*18 then 4, B sub 1*4 then 2*6 then 4*3.
    let p_mb = &rustmpeg_codecs_video::h264data::ff_h264_p_mb_type_info;
    assert_eq!(
        p_mb.iter().map(|e| e.partition_count).collect::<Vec<_>>(),
        [1, 2, 2, 4, 4]
    );
    let p_sub = &rustmpeg_codecs_video::h264data::ff_h264_p_sub_mb_type_info;
    assert_eq!(
        p_sub.iter().map(|e| e.partition_count).collect::<Vec<_>>(),
        [1, 2, 2, 4]
    );
    let b_mb = &rustmpeg_codecs_video::h264data::ff_h264_b_mb_type_info;
    assert_eq!(
        b_mb.iter().map(|e| e.partition_count).collect::<Vec<_>>(),
        [
            1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 4,
        ]
    );
    let b_sub = &rustmpeg_codecs_video::h264data::ff_h264_b_sub_mb_type_info;
    assert_eq!(
        b_sub.iter().map(|e| e.partition_count).collect::<Vec<_>>(),
        [1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 4, 4, 4]
    );

    // ff_h264_quant_rem6 / ff_h264_quant_div6 are qp % 6 / qp / 6.
    let rem = &rustmpeg_codecs_video::h264data::ff_h264_quant_rem6;
    let div = &rustmpeg_codecs_video::h264data::ff_h264_quant_div6;
    for (i, (&r, &d)) in rem.iter().zip(div).enumerate() {
        assert_eq!(r, (i % 6) as u8, "quant_rem6[{i}]");
        assert_eq!(d, (i / 6) as u8, "quant_div6[{i}]");
    }

    // Every chroma QP row is the identity lead + the 52-entry tail of row 0
    // (depth 8, where QP(q, 8) == q), zero-padded.
    let chroma = &rustmpeg_codecs_video::h264data::ff_h264_chroma_qp;
    let tail = &chroma[0][..52];
    for (depth, row) in (8..=14).zip(chroma) {
        let lead = 6 * (depth - 8);
        for (i, &v) in row.iter().enumerate() {
            let want = if i < lead {
                i as u8
            } else if i < lead + 52 {
                tail[i - lead].wrapping_add((6 * (depth - 8)) as u8)
            } else {
                0
            };
            assert_eq!(v, want, "chroma_qp[{depth}][{i}]");
        }
    }

    // Dequantisation initialisers: spot-check the C values.
    let deq4 = &rustmpeg_codecs_video::h264data::ff_h264_dequant4_coeff_init;
    assert_eq!(deq4[0], [10, 13, 16]);
    assert_eq!(deq4[5], [18, 23, 29]);
    let deq8 = &rustmpeg_codecs_video::h264data::ff_h264_dequant8_coeff_init;
    assert_eq!(deq8[0], [20, 18, 32, 19, 25, 24]);
    assert_eq!(deq8[5], [36, 32, 58, 34, 46, 43]);
    assert_eq!(
        rustmpeg_codecs_video::h264data::ff_h264_dequant8_coeff_init_scan,
        [0, 3, 4, 3, 3, 1, 5, 1, 4, 5, 2, 5, 3, 1, 5, 1]
    );
}

/// Walk `PATH` for a real ffmpeg/ffprobe, skipping the workspace's own
/// `ffmpeg`/`ffprobe` CLI binaries (under any `target` directory) and any
/// build whose `-version` output mentions "rustmpeg". Returns the path and
/// the first line of `-version`, preferring a 9.1 build.
fn find_real_ffmpeg() -> Option<(std::path::PathBuf, String)> {
    let path = std::env::var_os("PATH")?;
    let mut candidates = Vec::new();
    for dir in std::env::split_paths(&path) {
        for stem in ["ffmpeg", "ffprobe"] {
            let exe = if cfg!(windows) {
                format!("{stem}.exe")
            } else {
                stem.to_string()
            };
            let candidate = dir.join(exe);
            if candidate.components().any(|c| c.as_os_str() == "target") {
                continue;
            }
            if candidate.is_file() {
                candidates.push(candidate);
            }
        }
    }

    let mut best: Option<(std::path::PathBuf, String)> = None;
    for candidate in candidates {
        let Ok(out) = Command::new(&candidate).arg("-version").output() else {
            continue;
        };
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        let combined = format!("{stdout}{stderr}");
        let lowered = combined.to_lowercase();
        if lowered.contains("rustmpeg") || !lowered.contains("version") {
            continue;
        }
        let first = stdout.lines().next().unwrap_or("").to_string();
        if first.contains("version 9.1") {
            return Some((candidate, first));
        }
        if best.is_none() {
            best = Some((candidate, first));
        }
    }
    best
}

fn find_sub(hay: &[u8], needle: &[u8]) -> Option<usize> {
    let first = *needle.first()?;
    if needle.len() > hay.len() {
        return None;
    }
    let mut start = 0;
    while start + needle.len() <= hay.len() {
        let rel = hay[start..].iter().position(|&b| b == first)?;
        let at = start + rel;
        if at + needle.len() > hay.len() {
            return None;
        }
        if &hay[at..at + needle.len()] == needle {
            return Some(at);
        }
        start = at + 1;
    }
    None
}

fn binary_contains_all(path: &Path, needles: &[&[u8]]) -> std::io::Result<Vec<bool>> {
    let mut found = vec![false; needles.len()];
    let mut file = std::fs::File::open(path)?;
    let mut overlap: Vec<u8> = Vec::new();
    let mut buf = vec![0u8; 1 << 20];
    let keep = needles.iter().map(|n| n.len()).max().unwrap_or(1) - 1;
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        let mut data = Vec::with_capacity(overlap.len() + n);
        data.extend_from_slice(&overlap);
        data.extend_from_slice(&buf[..n]);
        for (i, needle) in needles.iter().enumerate() {
            if !found[i] && find_sub(&data, needle).is_some() {
                found[i] = true;
            }
        }
        if found.iter().all(|&f| f) {
            return Ok(found);
        }
        overlap = if data.len() >= keep {
            data[data.len() - keep..].to_vec()
        } else {
            data
        };
    }
    Ok(found)
}

#[test]
fn real_ffmpeg_91_binary_contains_tables() {
    let Some((bin, version)) = find_real_ffmpeg() else {
        eprintln!("no real ffmpeg/ffprobe on PATH; skipping binary oracle");
        return;
    };
    eprintln!("binary oracle: {} ({})", bin.display(), version);

    let i_mb = imb_bytes(&rustmpeg_codecs_video::h264data::ff_h264_i_mb_type_info);
    let p_mb = pmb_bytes(&rustmpeg_codecs_video::h264data::ff_h264_p_mb_type_info);
    let p_sub = pmb_bytes(&rustmpeg_codecs_video::h264data::ff_h264_p_sub_mb_type_info);
    let b_mb = pmb_bytes(&rustmpeg_codecs_video::h264data::ff_h264_b_mb_type_info);
    let b_sub = pmb_bytes(&rustmpeg_codecs_video::h264data::ff_h264_b_sub_mb_type_info);
    let deq4 = flatten_rows(&rustmpeg_codecs_video::h264data::ff_h264_dequant4_coeff_init);
    let deq8 = flatten_rows(&rustmpeg_codecs_video::h264data::ff_h264_dequant8_coeff_init);
    let chroma_qp = flatten_rows(&rustmpeg_codecs_video::h264data::ff_h264_chroma_qp);

    let needles: [&[u8]; 16] = [
        &rustmpeg_codecs_video::h264data::ff_h264_golomb_to_pict_type[..],
        &rustmpeg_codecs_video::h264data::ff_h264_golomb_to_intra4x4_cbp[..],
        &rustmpeg_codecs_video::h264data::ff_h264_golomb_to_inter_cbp[..],
        &rustmpeg_codecs_video::h264data::ff_h264_chroma_dc_scan[..],
        &rustmpeg_codecs_video::h264data::ff_h264_chroma422_dc_scan[..],
        &i_mb,
        &p_mb,
        &p_sub,
        &b_mb,
        &b_sub,
        &deq4,
        &rustmpeg_codecs_video::h264data::ff_h264_dequant8_coeff_init_scan[..],
        &deq8,
        &rustmpeg_codecs_video::h264data::ff_h264_quant_rem6[..],
        &rustmpeg_codecs_video::h264data::ff_h264_quant_div6[..],
        &chroma_qp,
    ];
    let names = [
        "ff_h264_golomb_to_pict_type",
        "ff_h264_golomb_to_intra4x4_cbp",
        "ff_h264_golomb_to_inter_cbp",
        "ff_h264_chroma_dc_scan",
        "ff_h264_chroma422_dc_scan",
        "ff_h264_i_mb_type_info",
        "ff_h264_p_mb_type_info",
        "ff_h264_p_sub_mb_type_info",
        "ff_h264_b_mb_type_info",
        "ff_h264_b_sub_mb_type_info",
        "ff_h264_dequant4_coeff_init",
        "ff_h264_dequant8_coeff_init_scan",
        "ff_h264_dequant8_coeff_init",
        "ff_h264_quant_rem6",
        "ff_h264_quant_div6",
        "ff_h264_chroma_qp",
    ];

    let found = binary_contains_all(&bin, &needles).expect("read oracle binary");
    for (name, &ok) in names.iter().zip(&found) {
        assert!(ok, "{name} not found in {}", bin.display());
    }
}
