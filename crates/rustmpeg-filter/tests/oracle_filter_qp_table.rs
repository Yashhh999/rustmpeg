//! Oracle differential for [`rustmpeg_filter::qp_table`] — the
//! `libavfilter/qp_table.c` + `qp_table.h` helpers (FFmpeg `release/9.1`).
//!
//! # Provenance
//!
//! The fixture `fixtures/oracle_filter_qp_table.txt` is the verbatim
//! transcript of the C harness `tests/oracle_filter_qp_table/harness.c`,
//! which compiles the **verbatim** upstream `libavfilter/qp_table.c` +
//! `qp_table.h` (copied byte-identically from the release/9.1 tree at
//! `/home/vscode/ffmpeg9`, git `08fe207`; `sha256` of `qp_table.c` is
//! `456efe1d90dd8931f4599b01382ecafc549f9567059828c945fe13a12e9d8d2b`)
//! and links the release/9.1 static `libavutil.a` from
//! `/home/vscode/ffmpeg9-inst` (`--disable-asm --enable-static`):
//!
//! ```text
//! gcc -O2 -fwrapv -w \
//!     -I/home/vscode/ffmpeg9 -I/home/vscode/ffmpeg9/libavfilter \
//!     -o harness harness.c qp_table.c \
//!     -L/home/vscode/ffmpeg9-inst/lib -lavutil -pthread -lm -latomic -lz
//! ./harness > ../fixtures/oracle_filter_qp_table.txt
//! ```
//!
//! The transcript was additionally verified byte-identical when built with
//! `-fsanitize=address,undefined -fno-sanitize-recover=all` (no reports),
//! so no exercised path relies on upstream UB.  Regenerate with the
//! commands above; the harness is deterministic (splitmix64 finalizer, no
//! wall-clock or address input).
//!
//! `ff_qp_table_extract()` is internal to libavfilter and only reachable
//! from the CLI through the `codecview` filter (whose drawing output also
//! depends on the whole codecview port), so — like
//! `oracle_filter_motion_estimation.rs` — the gcc-compiled verbatim-C
//! harness is the primary oracle and there is no live-ffmpeg
//! differential.
//!
//! # Coverage
//!
//! 3352 `CASE` records + 77 `NORM` records:
//!
//! * Every out-param NULL combination (`table_w` / `table_h` /
//!   `qscale_type`), proving NULL out-params are untouched (sentinel
//!   `INT_MAX`).
//! * No-side-data frames (return 0, `*table == NULL`) over 28 dimension
//!   pairs including 0x0, 1x1, 15x15, 16x16, 17x17, 31x33, 320x240,
//!   1920x1080, `INT_MAX`, `INT_MIN`, -1, -16, -17, -32, -33, and mixed
//!   zero/`INT_MAX`.
//! * All `AVVideoEncParamsType` values (`NONE` -1, `VP9` 0, `H264` 1,
//!   `MPEG2` 2, invalid 3/100, `INT_MIN`, `INT_MAX`) x 13 `qp` values
//!   (0, ±1, 127, 128, 255, 256, ±128/129, `INT_MIN`, `INT_MAX`, ±1000)
//!   with `nb_blocks == 0` (the `memset` uniform-fill path).
//! * Valid types with `nb_blocks == nb_mb`, all 10 `delta_qp` recipes
//!   (0, small wrapping, `INT_MIN`, `INT_MAX`, per-case hash, `-qp`,
//!   `INT_MAX - qp`, `INT_MIN - qp`, -128..127, Knuth) over shapes
//!   0x0, 1x1, 15x15, 16x16, 17x17, 31x33 — exercising the
//!   `qp + delta_qp` wrapping-add/truncate-to-`i8` path.
//! * `nb_blocks` mismatch (`nb_mb + 1`, 1, 2) -> `AVERROR(ENOSYS)`.
//! * Hand-crafted side data with `block_size` 20/24/32/64 and
//!   `blocks_offset` 64/128 (the C struct is read through the header's
//!   offsets, not `sizeof`).
//! * Extra `AV_FRAME_DATA_MOTION_VECTORS` side data and duplicate
//!   `VIDEO_ENC_PARAMS` side data (first entry wins; the `qp = 7777`
//!   duplicate must never leak).
//! * Extreme dimensions with side data: the `AVERROR(ENOMEM)` path
//!   (`nb_mb > INT_MAX` from `INT_MAX`/`INT_MIN`/negative dimensions)
//!   and the `nb_mb` wrap-to-1 path (`-32 x -32` -> `0xFFFF_FFFF *
//!   0xFFFF_FFFF = 1`), plus zero-size `av_malloc(0)` success.
//! * A 600-case deterministic sweep over random width/height/type/
//!   nb_blocks/qp/delta_kind/custom/out-param combinations.
//! * `ff_norm_qscale()` over 11 qscale values (incl. `INT_MIN`, `INT_MAX`,
//!   negatives) x 7 type values: only `MPEG2` is halved (arithmetic
//!   shift), everything else is returned unchanged.
//!
//! # Wire format
//!
//! Line-oriented, one record per line:
//!
//! ```text
//! VER 9.1
//! CASE <idx> <width> <height> <type> <nb_blocks> <qp> <delta_kind>
//!      <custom> <cbs> <cbo> <extra_sd> <dup_sd> <null_mask>
//! RET <ret>                 ff_qp_table_extract() return value
//! TNULL <0|1>               *table == NULL after the call
//! TW <val>                  *table_w (INT_MAX sentinel when NULL out-param)
//! TH <val>                  *table_h
//! QT <val>                  *qscale_type
//! TB <hex>                  the table bytes (only when non-NULL, nb_mb <= 65536)
//! SKIP                      nb_mb in (65536, INT_MAX] (transcript-size guard)
//! NORM <qscale> <type> <result>   ff_norm_qscale()
//! DONE
//! ```
//!
//! The Rust side rebuilds the exact same `AVFrame` (same side-data
//! layout, same per-block `delta_qp` values — the harness's `delta_value`
//! is a pure function of `(case_idx, block_idx, qp)`) and compares every
//! observable field-for-field.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::unnecessary_wraps
)]

use rustmpeg_filter::qp_table::{
    AV_VIDEO_ENC_PARAMS_H264, AV_VIDEO_ENC_PARAMS_MPEG2, AV_VIDEO_ENC_PARAMS_NONE,
    AV_VIDEO_ENC_PARAMS_VP9, ff_norm_qscale, ff_qp_table_extract, qp_table_extract,
};
use rustmpeg_util::frame::{AVFrame, av_frame_new_side_data, frame_side_data};
use rustmpeg_util::video_enc_params::{
    AVVideoBlockParams, AVVideoEncParams, av_set_video_enc_params_block,
    av_set_video_enc_params_header, av_video_enc_params_create_side_data,
    av_video_enc_params_header,
};

const FIXTURE: &str = include_str!("fixtures/oracle_filter_qp_table.txt");

/// Sentinel the C harness seeds the optional out-params with; a NULL
/// out-param must leave it untouched.
const SENTINEL: i32 = i32::MAX;
/// The C harness's "no side data" marker.
const NO_SD: i32 = -1000;

// ------------------------------------------------------------------ hex IO

fn hex_val(b: u8) -> u8 {
    match b {
        b'0'..=b'9' => b - b'0',
        b'a'..=b'f' => b - b'a' + 10,
        _ => panic!("bad hex byte {b}"),
    }
}

fn unhex(s: &str) -> Vec<u8> {
    assert_eq!(s.len() % 2, 0, "odd hex length");
    (0..s.len())
        .step_by(2)
        .map(|i| (hex_val(s.as_bytes()[i]) << 4) | hex_val(s.as_bytes()[i + 1]))
        .collect()
}

// ------------------------------------------------- 1:1 with the C harness

fn mix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// The C harness's `delta_value()`: a pure function of
/// `(kind, block_idx, qp, case_idx)` so the Rust side can rebuild the
/// exact same block array.
fn delta_value(kind: i32, i: u32, qp: i32, case_idx: u32) -> i32 {
    match kind {
        0 => 0,
        1 => i.wrapping_mul(3).wrapping_sub(7) as i32,
        2 => i32::MIN,
        3 => i32::MAX,
        4 => mix64(
            (u64::from(case_idx) << 32)
                ^ u64::from(i)
                ^ (u64::from(qp as u32) << 16)
                ^ 0x9e37_79b9_7f4a_7c15,
        ) as i32,
        5 => 0u32.wrapping_sub(qp as u32) as i32,
        6 => (i32::MAX as u32).wrapping_sub(qp as u32) as i32,
        7 => (i32::MIN as u32).wrapping_sub(qp as u32) as i32,
        8 => (i & 0xff) as i32 - 128,
        _ => i.wrapping_mul(2_654_435_761) as i32,
    }
}

/// Rebuild the C harness's `make_frame()` exactly: same dimensions, same
/// side-data type/layout, same per-block fields.
fn make_frame(
    width: i32,
    height: i32,
    type_: i32,
    nb_blocks: u32,
    qp: i32,
    delta_kind: i32,
    case_idx: u32,
    custom: bool,
    custom_block_size: u32,
    custom_blocks_offset: u32,
    extra_sd: bool,
    dup_sd: bool,
) -> AVFrame {
    let mut frame = AVFrame::new();
    frame.width = width;
    frame.height = height;
    frame.format = 0; // AV_PIX_FMT_YUV420P
    if type_ == NO_SD {
        return frame;
    }

    if custom {
        let size = custom_blocks_offset as usize + nb_blocks as usize * custom_block_size as usize;
        let sd = av_frame_new_side_data(&mut frame, frame_side_data::VIDEO_ENC_PARAMS, size)
            .expect("side data");
        let slice = sd.buf.as_mut_slice();
        let params = AVVideoEncParams {
            nb_blocks,
            blocks_offset: custom_blocks_offset as usize,
            block_size: custom_block_size as usize,
            type_,
            qp,
            delta_qp: [[0; 2]; 4],
        };
        assert!(av_set_video_enc_params_header(slice, &params));
        for i in 0..nb_blocks {
            let block = AVVideoBlockParams {
                src_x: 0,
                src_y: 0,
                w: 16,
                h: 16,
                delta_qp: delta_value(delta_kind, i, qp, case_idx),
            };
            assert!(av_set_video_enc_params_block(slice, i, &block));
        }
    } else {
        let sd =
            av_video_enc_params_create_side_data(&mut frame, type_, nb_blocks).expect("side data");
        let slice = sd.buf.as_mut_slice();
        let mut params = av_video_enc_params_header(slice).expect("header");
        params.qp = qp;
        assert!(av_set_video_enc_params_header(slice, &params));
        for i in 0..nb_blocks {
            let block = AVVideoBlockParams {
                src_x: 0,
                src_y: 0,
                w: 16,
                h: 16,
                delta_qp: delta_value(delta_kind, i, qp, case_idx),
            };
            assert!(av_set_video_enc_params_block(slice, i, &block));
        }
    }

    if extra_sd {
        let sd = av_frame_new_side_data(&mut frame, frame_side_data::MOTION_VECTORS, 8)
            .expect("side data");
        for b in sd.buf.as_mut_slice().iter_mut() {
            *b = 0x5a;
        }
    }
    if dup_sd {
        let sd = av_video_enc_params_create_side_data(&mut frame, AV_VIDEO_ENC_PARAMS_MPEG2, 0)
            .expect("side data");
        let slice = sd.buf.as_mut_slice();
        let mut params = av_video_enc_params_header(slice).expect("header");
        params.qp = 7777;
        assert!(av_set_video_enc_params_header(slice, &params));
    }

    frame
}

// ------------------------------------------------------------------ tests

#[test]
fn oracle_replay() {
    let mut lines = FIXTURE.lines().peekable();
    assert_eq!(lines.next(), Some("VER 9.1"), "fixture header");
    let mut cases = 0usize;
    let mut norms = 0usize;

    while let Some(line) = lines.next() {
        if line == "DONE" {
            break;
        }
        if let Some(rest) = line.strip_prefix("CASE ") {
            let f: Vec<&str> = rest.split(' ').collect();
            assert_eq!(f.len(), 13, "CASE field count: {line}");
            let idx: u32 = f[0].parse().unwrap();
            let width: i32 = f[1].parse().unwrap();
            let height: i32 = f[2].parse().unwrap();
            let type_: i32 = f[3].parse().unwrap();
            let nb_blocks: u32 = f[4].parse().unwrap();
            let qp: i32 = f[5].parse().unwrap();
            let delta_kind: i32 = f[6].parse().unwrap();
            let custom: i32 = f[7].parse().unwrap();
            let cbs: u32 = f[8].parse().unwrap();
            let cbo: u32 = f[9].parse().unwrap();
            let extra_sd: i32 = f[10].parse().unwrap();
            let dup_sd: i32 = f[11].parse().unwrap();
            let null_mask: i32 = f[12].parse().unwrap();

            let ret_line = lines.next().expect("RET line");
            if ret_line == "SKIP" {
                continue;
            }
            let ret: i32 = ret_line.strip_prefix("RET ").unwrap().parse().unwrap();
            let tnull: i32 = lines
                .next()
                .unwrap()
                .strip_prefix("TNULL ")
                .unwrap()
                .parse()
                .unwrap();
            let tw: i32 = lines
                .next()
                .unwrap()
                .strip_prefix("TW ")
                .unwrap()
                .parse()
                .unwrap();
            let th: i32 = lines
                .next()
                .unwrap()
                .strip_prefix("TH ")
                .unwrap()
                .parse()
                .unwrap();
            let qt: i32 = lines
                .next()
                .unwrap()
                .strip_prefix("QT ")
                .unwrap()
                .parse()
                .unwrap();
            let mut tb: Option<Vec<u8>> = None;
            if let Some(tb_line) = lines.peek() {
                if let Some(hex) = tb_line.strip_prefix("TB ") {
                    lines.next();
                    tb = Some(unhex(hex));
                }
            }

            let frame = make_frame(
                width,
                height,
                type_,
                nb_blocks,
                qp,
                delta_kind,
                idx,
                custom != 0,
                cbs,
                cbo,
                extra_sd != 0,
                dup_sd != 0,
            );
            let mut table: Option<Vec<i8>> = None;
            let mut got_tw = SENTINEL;
            let mut got_th = SENTINEL;
            let mut got_qt = SENTINEL;
            let got_ret = ff_qp_table_extract(
                &frame,
                &mut table,
                ((null_mask & 1) == 0).then_some(&mut got_tw),
                ((null_mask & 2) == 0).then_some(&mut got_th),
                ((null_mask & 4) == 0).then_some(&mut got_qt),
            );
            assert_eq!(got_ret, ret, "case {idx} ret");
            assert_eq!(table.is_none(), tnull != 0, "case {idx} tnull");
            assert_eq!(got_tw, tw, "case {idx} table_w");
            assert_eq!(got_th, th, "case {idx} table_h");
            assert_eq!(got_qt, qt, "case {idx} qscale_type");
            match (tb, table) {
                (Some(want), Some(got)) => {
                    assert_eq!(got.len(), want.len(), "case {idx} table len");
                    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
                        assert_eq!(*g as u8, *w, "case {idx} table[{i}]");
                    }
                }
                (None, None) => {}
                _ => panic!("case {idx} table presence mismatch"),
            }
            cases += 1;
        } else if let Some(rest) = line.strip_prefix("NORM ") {
            let f: Vec<&str> = rest.split(' ').collect();
            assert_eq!(f.len(), 3, "NORM field count: {line}");
            let qscale: i32 = f[0].parse().unwrap();
            let type_: i32 = f[1].parse().unwrap();
            let want: i32 = f[2].parse().unwrap();
            assert_eq!(
                ff_norm_qscale(qscale, type_),
                want,
                "norm qscale={qscale} type={type_}"
            );
            norms += 1;
        } else {
            panic!("unexpected fixture line: {line}");
        }
    }

    assert!(cases > 3000, "cases: {cases}");
    assert!(norms > 50, "norms: {norms}");
}

/// The Rust-side convenience wrapper must agree with the literal
/// out-param port on representative frames.
#[test]
fn convenience_wrapper() {
    // No side data -> Ok(None).
    let frame = AVFrame::new();
    assert_eq!(qp_table_extract(&frame), Ok(None));

    // MPEG2, nb_blocks == 0: uniform fill, 32x32 -> 2x2 macroblocks.
    let mut frame = AVFrame::new();
    frame.width = 32;
    frame.height = 32;
    let sd =
        av_video_enc_params_create_side_data(&mut frame, AV_VIDEO_ENC_PARAMS_MPEG2, 0).unwrap();
    {
        let slice = sd.buf.as_mut_slice();
        let mut params = av_video_enc_params_header(slice).unwrap();
        params.qp = 100;
        av_set_video_enc_params_header(slice, &params);
    }
    let table = qp_table_extract(&frame).unwrap().unwrap();
    assert_eq!(table.w, 2);
    assert_eq!(table.h, 2);
    assert_eq!(table.qscale_type, AV_VIDEO_ENC_PARAMS_MPEG2);
    assert_eq!(table.table, vec![100i8; 4]);

    // H264, per-block deltas: qp = 10, deltas 0, -20, +255, -11.
    let mut frame = AVFrame::new();
    frame.width = 32;
    frame.height = 32;
    let sd = av_video_enc_params_create_side_data(&mut frame, AV_VIDEO_ENC_PARAMS_H264, 4).unwrap();
    {
        let slice = sd.buf.as_mut_slice();
        let mut params = av_video_enc_params_header(slice).unwrap();
        params.qp = 10;
        av_set_video_enc_params_header(slice, &params);
        let deltas = [0i32, -20, 255, -11];
        for (i, d) in deltas.into_iter().enumerate() {
            let block = AVVideoBlockParams {
                src_x: 0,
                src_y: 0,
                w: 16,
                h: 16,
                delta_qp: d,
            };
            av_set_video_enc_params_block(slice, i as u32, &block);
        }
    }
    let table = qp_table_extract(&frame).unwrap().unwrap();
    assert_eq!(table.table, vec![10i8, -10i8, 9, -1]);

    // Invalid type -> AVERROR(ENOSYS).
    let mut frame = AVFrame::new();
    frame.width = 16;
    frame.height = 16;
    av_video_enc_params_create_side_data(&mut frame, AV_VIDEO_ENC_PARAMS_VP9, 0);
    assert_eq!(
        qp_table_extract(&frame),
        Err(rustmpeg_filter::qp_table::AVERROR_ENOSYS)
    );

    // nb_blocks mismatch -> AVERROR(ENOSYS).
    let mut frame = AVFrame::new();
    frame.width = 16;
    frame.height = 16;
    av_video_enc_params_create_side_data(&mut frame, AV_VIDEO_ENC_PARAMS_MPEG2, 2);
    assert_eq!(
        qp_table_extract(&frame),
        Err(rustmpeg_filter::qp_table::AVERROR_ENOSYS)
    );

    // ENOMEM: nb_mb > INT_MAX.
    let mut frame = AVFrame::new();
    frame.width = i32::MAX;
    frame.height = i32::MAX;
    av_video_enc_params_create_side_data(&mut frame, AV_VIDEO_ENC_PARAMS_MPEG2, 0);
    assert_eq!(
        qp_table_extract(&frame),
        Err(rustmpeg_filter::qp_table::AVERROR_ENOMEM)
    );

    // Zero-size success: width = height = 0 -> empty non-NULL table.
    let mut frame = AVFrame::new();
    av_video_enc_params_create_side_data(&mut frame, AV_VIDEO_ENC_PARAMS_MPEG2, 0);
    let table = qp_table_extract(&frame).unwrap().unwrap();
    assert_eq!(table.table, []);
    assert_eq!(table.w, 0);
    assert_eq!(table.h, 0);
}

/// The enum constants must match `enum AVVideoEncParamsType`.
#[test]
fn enum_values() {
    assert_eq!(AV_VIDEO_ENC_PARAMS_NONE, -1);
    assert_eq!(AV_VIDEO_ENC_PARAMS_VP9, 0);
    assert_eq!(AV_VIDEO_ENC_PARAMS_H264, 1);
    assert_eq!(AV_VIDEO_ENC_PARAMS_MPEG2, 2);
}
