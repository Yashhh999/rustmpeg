//! Oracle tests for the libavcodec core/framework ports of wave 213
//! (`PROGRESS.json` entries):
//!
//! * `libavcodec/raw.c` + `raw.h` + `raw_pix_fmt_tags.h`
//!   ([`rustmpeg_codec_core::raw`])
//! * `libavcodec/rl.c` + `rl.h` ([`rustmpeg_codec_core::rl`])
//! * `libavcodec/canopus.c` + `canopus.h`
//!   ([`rustmpeg_codec_core::canopus`])
//!
//! # Oracles
//!
//! * `raw`: every tag of the three C tables must name a real pixel format in
//!   the C-derived `PixDesc` table of `rustmpeg-util` (with the exact
//!   descriptor name for the aliased entries), and the known `MKTAG` fourcc
//!   values plus the first-match behaviour are asserted directly.
//! * `rl`: a C reference harness compiled with gcc from the verbatim
//!   `ff_rl_init_level_run()` / `ff_rl_init()` bodies of `rl.c`, the H.263
//!   inter table of `h263data.c`, and the q-loop of `ff_rl_init_vlc()` run
//!   over a hand-built `VLCElem` table. The expected `static_store` bytes and
//!   per-q FNV-1a digests are embedded below.
//! * `canopus`: a C harness with the verbatim `canopus.c` body, the
//!   `bytestream.h` getters and `av_reduce()` of `libavutil/rational.c`; the
//!   expected result of every vector is embedded next to it.

use rustmpeg_codec_core::avcodec::avcodec_alloc_context3;
use rustmpeg_codec_core::canopus::ff_canopus_parse_info_tag;
use rustmpeg_codec_core::codec_par::field_order;
use rustmpeg_codec_core::raw::{
    PIX_FMT_BPS_AVI, PIX_FMT_BPS_MOV, PIX_FMT_LIST_AVI, PIX_FMT_LIST_MOV, PIX_FMT_LIST_RAW,
    RAW_PIX_FMT_TAGS, avcodec_pix_fmt_to_codec_tag, avpriv_pix_fmt_find, mktag, pix,
};
use rustmpeg_codec_core::rl::{
    MAX_LEVEL, MAX_RUN, RL_STATIC_STORE_SIZE, RLTable, RLVlcElem, ff_rl_init, ff_rl_init_level_run,
    ff_rl_init_vlc,
};
use rustmpeg_util::{AV_PIX_FMT_NONE, AVRational, av_pix_fmt_desc_get};

fn unhex(s: &str) -> Vec<u8> {
    s.as_bytes()
        .chunks_exact(2)
        .map(|p| u8::from_str_radix(std::str::from_utf8(p).unwrap(), 16).unwrap())
        .collect()
}

// ===========================================================================
// libavcodec/raw.c
// ===========================================================================

#[test]
fn raw_tables_reference_real_pixel_formats() {
    for table in [RAW_PIX_FMT_TAGS, PIX_FMT_BPS_AVI, PIX_FMT_BPS_MOV] {
        for tag in table {
            if tag.pix_fmt == AV_PIX_FMT_NONE {
                assert_eq!(tag.fourcc, 0, "sentinel must carry fourcc 0");
                continue;
            }
            let desc = av_pix_fmt_desc_get(tag.pix_fmt)
                .unwrap_or_else(|| panic!("unknown pixel format {}", tag.pix_fmt));
            assert!(!desc.name.is_empty());
        }
    }
    // The alias cases where the C identifier is not the descriptor name.
    assert_eq!(
        av_pix_fmt_desc_get(pix::AV_PIX_FMT_GRAY8).unwrap().name,
        "gray"
    );
    assert_eq!(
        av_pix_fmt_desc_get(pix::AV_PIX_FMT_MONOWHITE).unwrap().name,
        "monow"
    );
    assert_eq!(
        av_pix_fmt_desc_get(pix::AV_PIX_FMT_MONOBLACK).unwrap().name,
        "monob"
    );
    assert_eq!(
        av_pix_fmt_desc_get(pix::AV_PIX_FMT_V30XLE).unwrap().name,
        "v30xle"
    );
    assert_eq!(
        av_pix_fmt_desc_get(pix::AV_PIX_FMT_GBRAPF16LE)
            .unwrap()
            .name,
        "gbrapf16le"
    );
}

#[test]
fn raw_table_sizes_match_upstream() {
    // raw_pix_fmt_tags.h has 267 entries + the { AV_PIX_FMT_NONE, 0 } sentinel.
    assert_eq!(RAW_PIX_FMT_TAGS.len(), 268);
    assert_eq!(PIX_FMT_BPS_AVI.len(), 10);
    assert_eq!(PIX_FMT_BPS_MOV.len(), 9);
    assert_eq!(RAW_PIX_FMT_TAGS.last().unwrap().pix_fmt, AV_PIX_FMT_NONE);
}

#[test]
fn raw_mktag_and_known_fourccs() {
    assert_eq!(mktag(b'I', b'4', b'2', b'0'), 0x3032_3449);
    assert_eq!(mktag(b'I', b'4', b'2', b'0'), u32::from_le_bytes(*b"I420"));
    assert_eq!(
        mktag(0, b'B', b'G', b'R'),
        u32::from_le_bytes([0, b'B', b'G', b'R'])
    );

    assert_eq!(
        avcodec_pix_fmt_to_codec_tag(pix::AV_PIX_FMT_YUV420P),
        mktag(b'I', b'4', b'2', b'0')
    );
    // First match wins: yuvj420p shares the first I420 tag with yuv420p.
    assert_eq!(
        avcodec_pix_fmt_to_codec_tag(pix::AV_PIX_FMT_YUVJ420P),
        mktag(b'I', b'4', b'2', b'0')
    );
    assert_eq!(
        avcodec_pix_fmt_to_codec_tag(pix::AV_PIX_FMT_YUV422P),
        mktag(b'Y', b'4', b'2', b'B')
    );
    assert_eq!(
        avcodec_pix_fmt_to_codec_tag(pix::AV_PIX_FMT_PAL8),
        mktag(b'P', b'A', b'L', 8)
    );
    assert_eq!(
        avcodec_pix_fmt_to_codec_tag(pix::AV_PIX_FMT_YUV420P10LE),
        mktag(b'Y', b'3', 11, 10)
    );
    assert_eq!(avcodec_pix_fmt_to_codec_tag(AV_PIX_FMT_NONE), 0);
    assert_eq!(avcodec_pix_fmt_to_codec_tag(12345), 0);
}

#[test]
fn raw_find_pix_fmt_first_match() {
    assert_eq!(
        avpriv_pix_fmt_find(PIX_FMT_LIST_RAW, mktag(b'I', b'4', b'2', b'0')),
        pix::AV_PIX_FMT_YUV420P
    );
    assert_eq!(
        avpriv_pix_fmt_find(PIX_FMT_LIST_RAW, mktag(b'I', b'Y', b'U', b'V')),
        pix::AV_PIX_FMT_YUV420P
    );
    assert_eq!(
        avpriv_pix_fmt_find(PIX_FMT_LIST_RAW, mktag(b'J', b'4', b'2', b'0')),
        pix::AV_PIX_FMT_YUVJ420P
    );
    assert_eq!(
        avpriv_pix_fmt_find(PIX_FMT_LIST_RAW, mktag(b'N', b'V', b'1', b'2')),
        pix::AV_PIX_FMT_NV12
    );
    assert_eq!(avpriv_pix_fmt_find(PIX_FMT_LIST_RAW, 0), AV_PIX_FMT_NONE);
    assert_eq!(
        avpriv_pix_fmt_find(PIX_FMT_LIST_RAW, mktag(b'?', b'?', b'?', b'?')),
        AV_PIX_FMT_NONE
    );
}

#[test]
fn raw_avi_and_mov_lists() {
    assert_eq!(
        avpriv_pix_fmt_find(PIX_FMT_LIST_AVI, 8),
        pix::AV_PIX_FMT_PAL8
    );
    assert_eq!(
        avpriv_pix_fmt_find(PIX_FMT_LIST_AVI, 12),
        pix::AV_PIX_FMT_RGB444LE
    );
    assert_eq!(
        avpriv_pix_fmt_find(PIX_FMT_LIST_AVI, 15),
        pix::AV_PIX_FMT_RGB555LE
    );
    assert_eq!(
        avpriv_pix_fmt_find(PIX_FMT_LIST_AVI, 16),
        pix::AV_PIX_FMT_RGB555LE
    );
    assert_eq!(
        avpriv_pix_fmt_find(PIX_FMT_LIST_AVI, 32),
        pix::AV_PIX_FMT_BGRA
    );
    assert_eq!(
        avpriv_pix_fmt_find(PIX_FMT_LIST_MOV, 16),
        pix::AV_PIX_FMT_RGB555BE
    );
    assert_eq!(
        avpriv_pix_fmt_find(PIX_FMT_LIST_MOV, 24),
        pix::AV_PIX_FMT_RGB24
    );
    assert_eq!(
        avpriv_pix_fmt_find(PIX_FMT_LIST_MOV, 32),
        pix::AV_PIX_FMT_ARGB
    );
    assert_eq!(
        avpriv_pix_fmt_find(PIX_FMT_LIST_MOV, 33),
        pix::AV_PIX_FMT_PAL8
    );
    assert_eq!(avpriv_pix_fmt_find(PIX_FMT_LIST_AVI, 999), AV_PIX_FMT_NONE);
    // Out-of-range list: C has no default branch (UB), the port returns NONE.
    assert_eq!(avpriv_pix_fmt_find(7, 16), AV_PIX_FMT_NONE);
}

// ===========================================================================
// libavcodec/rl.c
// ===========================================================================

/// `ff_inter_vlc[103][2]`, `ff_inter_level[102]`, `ff_inter_run[102]`
/// (`libavcodec/h263data.c`): the H.263 inter run-length table.
const H263_INTER_VLC: &[(u16, u16)] = &[
    (0x2, 2),
    (0xf, 4),
    (0x15, 6),
    (0x17, 7),
    (0x1f, 8),
    (0x25, 9),
    (0x24, 9),
    (0x21, 10),
    (0x20, 10),
    (0x7, 11),
    (0x6, 11),
    (0x20, 11),
    (0x6, 3),
    (0x14, 6),
    (0x1e, 8),
    (0xf, 10),
    (0x21, 11),
    (0x50, 12),
    (0xe, 4),
    (0x1d, 8),
    (0xe, 10),
    (0x51, 12),
    (0xd, 5),
    (0x23, 9),
    (0xd, 10),
    (0xc, 5),
    (0x22, 9),
    (0x52, 12),
    (0xb, 5),
    (0xc, 10),
    (0x53, 12),
    (0x13, 6),
    (0xb, 10),
    (0x54, 12),
    (0x12, 6),
    (0xa, 10),
    (0x11, 6),
    (0x9, 10),
    (0x10, 6),
    (0x8, 10),
    (0x16, 7),
    (0x55, 12),
    (0x15, 7),
    (0x14, 7),
    (0x1c, 8),
    (0x1b, 8),
    (0x21, 9),
    (0x20, 9),
    (0x1f, 9),
    (0x1e, 9),
    (0x1d, 9),
    (0x1c, 9),
    (0x1b, 9),
    (0x1a, 9),
    (0x22, 11),
    (0x23, 11),
    (0x56, 12),
    (0x57, 12),
    (0x7, 4),
    (0x19, 9),
    (0x5, 11),
    (0xf, 6),
    (0x4, 11),
    (0xe, 6),
    (0xd, 6),
    (0xc, 6),
    (0x13, 7),
    (0x12, 7),
    (0x11, 7),
    (0x10, 7),
    (0x1a, 8),
    (0x19, 8),
    (0x18, 8),
    (0x17, 8),
    (0x16, 8),
    (0x15, 8),
    (0x14, 8),
    (0x13, 8),
    (0x18, 9),
    (0x17, 9),
    (0x16, 9),
    (0x15, 9),
    (0x14, 9),
    (0x13, 9),
    (0x12, 9),
    (0x11, 9),
    (0x7, 10),
    (0x6, 10),
    (0x5, 10),
    (0x4, 10),
    (0x24, 11),
    (0x25, 11),
    (0x26, 11),
    (0x27, 11),
    (0x58, 12),
    (0x59, 12),
    (0x5a, 12),
    (0x5b, 12),
    (0x5c, 12),
    (0x5d, 12),
    (0x5e, 12),
    (0x5f, 12),
    (0x3, 7),
];
const H263_INTER_LEVEL: &[i8; 102] = &[
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 1, 2, 3, 1, 2, 3, 1, 2, 3,
    1, 2, 3, 1, 2, 1, 2, 1, 2, 1, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 3, 1, 2,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1,
];
const H263_INTER_RUN: &[i8; 102] = &[
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5, 6,
    6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26,
    0, 0, 0, 1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23,
    24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40,
];

/// `static_store[2][2*MAX_RUN + MAX_LEVEL + 3]` after
/// `ff_rl_init(&ff_h263_rl_inter, static_store)` - hex dump of the C harness.
const H263_STORE_HEX: &str = concat!(
    "0c0604030303030202020201010101010101010101010101010101000000000000000000000000000000000000000000",
    "0000000000000000000000000000000000001a0a06020101000000000000000000000000000000000000000000000000",
    "00000000000000000000000000000000000000000000000000000000000000000000000c1216191c1f222426282a2b2c",
    "2d2e2f303132333435363738396666666666666666666666666666666666666666666666666666666666666666666666",
    "666666030201010101010101010101010101010101010101010101010101010101010101010101010101010100000000",
    "000000000000000000000000000000000000000000280100000000000000000000000000000000000000000000000000",
    "000000000000000000000000000000000000000000000000000000000000000000000000003a3d3f4041424344454647",
    "48494a4b4c4d4e4f505152535455565758595a5b5c5d5e5f606162636465666666666666666666666666666666666666",
    "666666666666",
);

#[test]
fn rl_init_matches_c_static_store() {
    let flat: Vec<u16> = H263_INTER_VLC.iter().flat_map(|&(c, l)| [c, l]).collect();
    let mut rl = RLTable::new(102, 58, &flat, H263_INTER_RUN, H263_INTER_LEVEL);
    ff_rl_init(&mut rl);

    // Rebuild the C static_store byte layout from the owned fields.
    let mut store = vec![0u8; 2 * RL_STATIC_STORE_SIZE];
    for last in 0..2 {
        let base = last * RL_STATIC_STORE_SIZE;
        for run in 0..=MAX_RUN {
            store[base + run] = rl.max_level[last][run] as u8;
        }
        for level in 0..=MAX_LEVEL {
            store[base + MAX_RUN + 1 + level] = rl.max_run[last][level] as u8;
        }
        for run in 0..=MAX_RUN {
            store[base + MAX_RUN + 1 + MAX_LEVEL + 1 + run] = rl.index_run[last][run];
        }
    }
    assert_eq!(store, unhex(H263_STORE_HEX));

    // get_rl_index() follows the C inline helper.
    assert_eq!(rl.get_rl_index(0, 0, 1), i32::from(rl.index_run[0][0]));
    assert_eq!(
        rl.get_rl_index(0, 0, i32::from(rl.max_level[0][0]) + 1),
        rl.n
    );
    assert_eq!(rl.get_rl_index(1, 0, 1), i32::from(rl.index_run[1][0]));
    assert_eq!(rl.get_rl_index(2, 0, 1), rl.n); // invalid last: C UB
    assert_eq!(rl.get_rl_index(0, MAX_RUN as i32 + 1, 1), rl.n); // invalid run: C UB
}

#[test]
fn rl_init_level_run_matches_c() {
    let mut max_level = [0u8; MAX_LEVEL + 1];
    let mut index_run = [0u8; MAX_RUN + 1];
    ff_rl_init_level_run(
        &mut max_level,
        &mut index_run,
        &[0, 1, 0, 2, 1],
        &[3, 1, 2, 4, 2],
        5,
    );
    assert_eq!(&max_level[..3], &[3, 2, 4]);
    assert_eq!(max_level[3], 0);
    assert_eq!(&index_run[..3], &[0, 1, 3]);
    assert_eq!(index_run[3], 5);
    assert_eq!(index_run[MAX_RUN], 5);

    // memset(index_run, n, ...) truncates n to uint8_t: 300 -> 44.
    ff_rl_init_level_run(&mut max_level, &mut index_run, &[], &[], 300);
    assert_eq!(index_run[0], (300 & 0xff) as u8);
}

const RL_VLC_TABLE_VLC: &[(u16, u16)] = &[
    (0, 1),
    (2, 2),
    (6, 3),
    (14, 4),
    (30, 5),
    (62, 6),
    (126, 7),
    (254, 8),
    (510, 9),
    (1022, 10),
    (1023, 10),
];
const RL_VLC_TABLE_RUN: &[i8; 11] = &[0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 6];
const RL_VLC_TABLE_LEVEL: &[i8; 11] = &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];

/// FNV-1a over `(int16_t level LE, int8_t len8, uint8_t run)` of every entry,
/// per q, from the C q-loop harness (n = 10, last = 6, static_size = 600).
const RL_VLC_Q: [u64; 32] = [
    0x38980a4d1ea5d865,
    0x3e78f596e77ace04,
    0xd3f9a43e303f7b0a,
    0xc389dd1a6817b9b0,
    0x556724cfd0b47d22,
    0xfb9ba88850dae2cc,
    0xfc6ef731c0c8932a,
    0xc5c7c053e67aaf10,
    0xe39db69f6cad75d2,
    0x4be79b6603166a54,
    0xd10b3789a7091e8a,
    0xde4300a54ced6310,
    0x8875de3424307c52,
    0x02c66ef943aad49f,
    0x5f2806ffa0ad8152,
    0xa7da9ec53fd0d41c,
    0x1f9479582484f3b6,
    0x29cca7881a1842c0,
    0xa272677b3bb4b3fe,
    0x1db4fbe74479cd64,
    0xcc8f6ed45bb4979e,
    0x3e40c3f6805efe38,
    0x6cc2a8b8f0ee2956,
    0x0dfeb29955461be4,
    0x3177aa6b141949a6,
    0xd6c1a3809e6da7c9,
    0x269c6e36c65fa04b,
    0x4de110b081d008ec,
    0x9946170b1c1e575e,
    0xbcba4327ceb4af34,
    0x2bce014b3aeef2e2,
    0x534526f4485b56e8,
];

fn fnv1a(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

#[test]
fn rl_init_vlc_matches_c_q_loop() {
    let flat: Vec<u16> = RL_VLC_TABLE_VLC.iter().flat_map(|&(c, l)| [c, l]).collect();
    let mut rl = RLTable::new(10, 6, &flat, RL_VLC_TABLE_RUN, RL_VLC_TABLE_LEVEL);
    rl.init_rl_vlc_buffers(600);
    ff_rl_init_vlc(&mut rl, 600).unwrap();

    for q in 0..32 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for e in rl.rl_vlc[q].as_ref().unwrap() {
            h = fnv1a(h, &e.level.to_le_bytes());
            h = fnv1a(h, &[e.len8 as u8]);
            h = fnv1a(h, &[e.run]);
        }
        assert_eq!(h, RL_VLC_Q[q], "q={q}");
    }

    // The C formulas for q == 0: level = table_level[idx],
    // run = table_run[idx] + 1 (+ 192 when idx >= last).
    let t0 = rl.rl_vlc[0].as_ref().unwrap();
    let e = &t0[0]; // code 0, len 1 -> sym 0
    assert_eq!((e.len8, e.level, e.run), (1, 1, 1));
    // code 6 (sym 2, len 3) starts at index 6 << 6.
    let e = &t0[6 << 6];
    assert_eq!((e.len8, e.level, e.run), (3, 3, 3));
    // sym 8 >= last: run = table_run[8] + 1 + 192.
    let e = &t0[510];
    assert_eq!((e.len8, e.level, e.run), (9, 9, 4 + 1 + 192));
    // q == 1: qmul = 2, qadd = 1.
    let e = &rl.rl_vlc[1].as_ref().unwrap()[6 << 6];
    assert_eq!((e.len8, e.level, e.run), (3, 3 * 2 + 1, 3));

    // An rl_vlc buffer shorter than static_size is rejected (C overflows).
    let mut short = RLTable::new(10, 6, &flat, RL_VLC_TABLE_RUN, RL_VLC_TABLE_LEVEL);
    short.rl_vlc[0] = Some(vec![RLVlcElem::default(); 10]);
    assert_eq!(ff_rl_init_vlc(&mut short, 600), Err(-22));
}

// ===========================================================================
// libavcodec/canopus.c
// ===========================================================================

/// Build a Canopus INFO tag: 8 bytes, x/y aspect (LE32), then for long tags
/// 16 bytes RDRT, 8 bytes ('FIEL' + 4 zero bytes) and the field order (LE32).
fn info_tag(len: usize, x: u32, y: u32, field: Option<u32>) -> Vec<u8> {
    let mut b = vec![0xAAu8; len];
    let head = len.min(16);
    b[..head].fill(0);
    b[8..12].copy_from_slice(&x.to_le_bytes());
    b[12..16].copy_from_slice(&y.to_le_bytes());
    if let Some(field) = field {
        if len >= 44 {
            b[32..36].copy_from_slice(b"FIEL");
            b[36..40].fill(0);
            b[40..44].copy_from_slice(&field.to_le_bytes());
        }
    }
    b
}

#[test]
fn canopus_info_tag_matches_c() {
    let mut ctx = avcodec_alloc_context3(None);

    // Short (0x18) tag: aspect ratio only, field order untouched.
    let tag = info_tag(0x18, 4, 3, None);
    assert_eq!(ff_canopus_parse_info_tag(&mut ctx, &tag, 0x18), 0);
    assert_eq!(ctx.sample_aspect_ratio(), AVRational::new(4, 3));
    assert_eq!(
        ctx.option_int("field_order"),
        i64::from(field_order::UNKNOWN)
    );

    // av_reduce() to max 255: 1000/1001 -> 1/1.
    let tag = info_tag(0x18, 1000, 1001, None);
    assert_eq!(ff_canopus_parse_info_tag(&mut ctx, &tag, 0x18), 0);
    assert_eq!(ctx.sample_aspect_ratio(), AVRational::new(1, 1));

    // Zero numerator: SAR untouched.
    let mut ctx = avcodec_alloc_context3(None);
    let tag = info_tag(0x18, 0, 3, None);
    assert_eq!(ff_canopus_parse_info_tag(&mut ctx, &tag, 0x18), 0);
    assert_eq!(ctx.sample_aspect_ratio(), AVRational::new(0, 1));

    // Zero denominator: SAR untouched, field order untouched.
    let mut ctx = avcodec_alloc_context3(None);
    ctx.set_option_int("field_order", 5);
    let tag = info_tag(0x18, 4, 0, None);
    assert_eq!(ff_canopus_parse_info_tag(&mut ctx, &tag, 0x18), 0);
    assert_eq!(ctx.sample_aspect_ratio(), AVRational::new(0, 1));
    assert_eq!(ctx.option_int("field_order"), 5);

    // u32 -> int conversion before av_reduce: 0xFFFFFFFF is -1. C stores
    // -1/3 by direct assignment; the option-backed field rejects a negative
    // ratio (documented limit), so the SAR stays at its default.
    let mut ctx = avcodec_alloc_context3(None);
    let tag = info_tag(0x18, 0xFFFF_FFFF, 3, None);
    assert_eq!(ff_canopus_parse_info_tag(&mut ctx, &tag, 0x18), 0);
    assert_eq!(ctx.sample_aspect_ratio(), AVRational::new(0, 1));

    // Long tag: FIEL 0/1/2 -> TT/BB/PROGRESSIVE, anything else untouched.
    for (field, expected) in [
        (0u32, field_order::TT),
        (1, field_order::BB),
        (2, field_order::PROGRESSIVE),
        (3, 5),
    ] {
        let mut ctx = avcodec_alloc_context3(None);
        ctx.set_option_int("field_order", 5);
        let tag = info_tag(44, 2, 3, Some(field));
        assert_eq!(ff_canopus_parse_info_tag(&mut ctx, &tag, 44), 0);
        assert_eq!(ctx.sample_aspect_ratio(), AVRational::new(2, 3));
        assert_eq!(
            ctx.option_int("field_order"),
            i64::from(expected),
            "field={field}"
        );
    }

    // Truncated tag: the clamped reads return 0 -> field order TT.
    let mut ctx = avcodec_alloc_context3(None);
    ctx.set_option_int("field_order", 5);
    let tag = info_tag(20, 2, 3, None);
    assert_eq!(ff_canopus_parse_info_tag(&mut ctx, &tag, 20), 0);
    assert_eq!(ctx.sample_aspect_ratio(), AVRational::new(2, 3));
    assert_eq!(ctx.option_int("field_order"), i64::from(field_order::TT));

    // Empty input: both reads return 0.
    let mut ctx = avcodec_alloc_context3(None);
    ctx.set_option_int("field_order", 5);
    assert_eq!(ff_canopus_parse_info_tag(&mut ctx, &[], 0), 0);
    assert_eq!(ctx.option_int("field_order"), i64::from(field_order::TT));

    // size > slice length: C reads out of bounds, the port clamps (limit).
    let mut ctx = avcodec_alloc_context3(None);
    ctx.set_option_int("field_order", 5);
    assert_eq!(ff_canopus_parse_info_tag(&mut ctx, &[0u8; 16], 0x18), 0);
    assert_eq!(ctx.option_int("field_order"), 5);
}
