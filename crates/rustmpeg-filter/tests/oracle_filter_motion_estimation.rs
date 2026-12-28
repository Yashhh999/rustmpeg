//! Oracle differential for `rustmpeg_filter::motion_estimation`
//! (`libavfilter/motion_estimation.c`, FFmpeg release/9.1).
//!
//! # Provenance
//!
//! The fixture `tests/fixtures/motion_estimation_oracle.txt` is the
//! verbatim transcript of a C harness that `#include`s the **verbatim**
//! upstream `motion_estimation.c` (so the file-scope static search-pattern
//! tables are visible).  Only `libavutil/common.h` is needed
//! (`FFABS`/`FFMAX`/`FFMIN`/`ROUNDED_DIV` are macros), so no libavutil
//! library link is required:
//!
//! ```text
//! gcc -O2 -fwrapv -Wall -Wextra \
//!     -I/home/vscode/ffmpeg9 -I/home/vscode/ffmpeg9/libavfilter \
//!     -o /tmp/opencode/me_oracle/harness harness.c
//! /tmp/opencode/me_oracle/harness gen > motion_estimation_oracle.txt
//! ```
//!
//! (`/home/vscode/ffmpeg9` is the release/9.1 tree at git `08fe207`; the
//! committed `tests/oracle_filter_motion_estimation/motion_estimation.c`
//! is byte-identical to the GitHub release/9.1 fetch.)  The harness was
//! also built with `-fsanitize=address,undefined` and produced a
//! byte-identical transcript, so no exercised path relies on upstream UB
//! (every plane access is in-bounds by construction).  The committed
//! `harness.c` is a replay-verifier: it re-executes every fixture record
//! through the real C code and echoes it, so
//!
//! ```text
//! /tmp/opencode/me_oracle/harness verify ../fixtures/motion_estimation_oracle.txt \
//!     > /tmp/opencode/me_oracle/replayed.txt
//! diff ../fixtures/motion_estimation_oracle.txt /tmp/opencode/me_oracle/replayed.txt
//! ```
//!
//! exits 0 with an empty diff (1147 records).
//!
//! The C code under test is reachable from the CLI only through the
//! `mestimate`/`minterpolate` filters (whose motion-compensation output
//! depends on many other not-yet-ported modules), so the gcc-compiled
//! verbatim-C harness is the primary oracle here; a live-ffmpeg
//! differential would not isolate this file.
//!
//! # Coverage
//!
//! 1147 records in three kinds:
//!
//! * `cmp` (33): direct `ff_me_cmp_sad` calls — mb_size 1/2/4/8/16, all
//!   six plane patterns (splitmix64-random, ramp, gradient, checker,
//!   constant, hash2d-with-offset), linesize > width padding, identical
//!   planes (SAD 0), shifted hash2d pairs, corner blocks.
//! * `sad` (601): all nine search kernels over the SAD comparator —
//!   search_param 0..63 (odd/even/small/large), x_mb/y_mb at 0 / max /
//!   centre, tight / empty / single-point search windows, mb_size 4/8/16,
//!   mv seeds far from x_mb (proves ESA/EPZS/UMH keep the caller's seed
//!   on a miss), identical/constant planes (early return), and
//!   EPZS/UMH predictor matrices (nb 0..5, in-range and out-of-range
//!   mvs, pred_x/pred_y in/out of range, all-predictors-filtered so
//!   `cost_min` stays `UINT64_MAX`).
//! * `syn` (513): all nine kernels against a deterministic synthetic
//!   `get_cost` (installed through the public fn-pointer field, exactly
//!   as `vf_minterpolate` installs `get_sad_ob`/`get_sbad_ob`) — zero
//!   targets at the seed position (early return), one step away (NTSS
//!   unit-refinement paths), several steps away, and out of range; tie
//!   lattices (mod 1/2/3); search_param 0..1000, negative (-1/-2) and
//!   `INT_MAX` (the `ROUNDED_DIV` wrap path; UMH excluded because C
//!   itself never terminates there); tight/empty/single-point windows;
//!   EPZS/UMH predictor matrices.
//!
//! # Fixture format
//!
//! Line-oriented `key value` records (see `harness.c` for the exact
//! grammar):
//!
//! ```text
//! VER 9.1
//! CASE <idx>
//! kind sad|syn|cmp
//! method <0..8>             0=esa 1=tss 2=tdls 3=ntss 4=fss 5=ds
//!                           6=hexbs 7=epzs 8=umh
//! mb_size <int>  search_param <int>  width <int>  height <int>
//! x_min <int>  x_max <int>  y_min <int>  y_max <int>
//! x_mb <int>  y_mb <int>
//! mv_init <int> <int>       caller's initial mv[2]
//! pred <int> <int>          me_ctx->pred_x / pred_y
//! p0_nb <int>  p0_mvs <20 ints>   preds[0].nb + full mvs[10][2]
//! p1_nb <int>  p1_mvs <20 ints>   preds[1].nb + full mvs[10][2]
//! linesize_cur <int>  linesize_ref <int>
//! cur_seed <u64 dec>  cur_pattern <int>  cur_off <int> <int>  cur_hash <hex>
//! ref_seed <u64 dec>  ref_pattern <int>  ref_off <int> <int>  ref_hash <hex>
//! synth <int> <int> <int> <u64 dec>   zero_x zero_y mod seed (kind syn)
//! cmp_mv <int> <int>                direct x_mv/y_mv (kind cmp)
//! cost <hex u64>                    search return value
//! mv <int> <int>                    final mv[0]/mv[1]
//! END
//! ```
//!
//! Planes are **not** shipped: both sides regenerate them from
//! `(seed, pattern, off_x, off_y)` with the pure integer recipe below and
//! check the FNV-1a 64 hash of the full `linesize*height` buffer, so a
//! divergent generator fails immediately.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::too_many_arguments
)]

use std::sync::atomic::{AtomicI32, AtomicU64, Ordering};

use rustmpeg_filter::motion_estimation::{
    ff_me_cmp_sad, ff_me_init_context, ff_me_search_ds, ff_me_search_esa,
    ff_me_search_epzs, ff_me_search_fss, ff_me_search_hexbs, ff_me_search_ntss,
    ff_me_search_tdls, ff_me_search_tss, ff_me_search_umh, AVMotionEstContext,
    AV_ME_METHOD_DS, AV_ME_METHOD_EPZS, AV_ME_METHOD_ESA, AV_ME_METHOD_FSS,
    AV_ME_METHOD_HEXBS, AV_ME_METHOD_NTSS, AV_ME_METHOD_TDLS, AV_ME_METHOD_TSS,
    AV_ME_METHOD_UMH,
};

const ORACLE: &str = include_str!("fixtures/motion_estimation_oracle.txt");

// ---------------------------------------------------------------------------
// deterministic integer recipe (1:1 with the C harness)
// ---------------------------------------------------------------------------

fn sm64_next(s: &mut u64) -> u64 {
    *s = s.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = *s;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

fn hash2d(x: i32, y: i32, seed: u64) -> u64 {
    let mut h = (x as u32 as u64).wrapping_mul(0x9E3779B97F4A7C15);
    h ^= (y as u32 as u64).wrapping_mul(0xC2B2AE3D27D4EB4F);
    h ^= seed;
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51afd7ed558ccd);
    h ^= h >> 29;
    h = h.wrapping_mul(0xc4ceb9fe1a85ec53);
    h ^= h >> 32;
    h
}

fn fnv1a(buf: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in buf {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// pattern: 0 random(splitmix64), 1 ramp, 2 gradient, 3 checker,
///          4 constant, 5 hash2d(x+off_x, y+off_y, seed)
fn gen_plane(
    linesize: i32,
    height: i32,
    seed: u64,
    pattern: i32,
    off_x: i32,
    off_y: i32,
) -> Vec<u8> {
    let mut s = seed;
    let mut buf = vec![0u8; (linesize * height) as usize];
    for y in 0..height {
        for x in 0..linesize {
            let v: u8 = match pattern {
                0 => sm64_next(&mut s) as u8,
                1 => ((x * 7 + y * 13 + (seed & 0xFF) as i32) & 0xFF) as u8,
                2 => ((x * 3 + y * 5) & 0xFF) as u8,
                3 => {
                    if (x ^ y) & 1 != 0 {
                        0xFF
                    } else {
                        0x00
                    }
                }
                4 => seed as u8,
                _ => hash2d(x + off_x, y + off_y, seed) as u8,
            };
            buf[(y * linesize + x) as usize] = v;
        }
    }
    buf
}

// ---------------------------------------------------------------------------
// synthetic get_cost (kind syn) — per-case parameters live in atomics,
// mirroring the C harness's file-scope globals.
// ---------------------------------------------------------------------------

static SYNTH_ZERO_X: AtomicI32 = AtomicI32::new(0);
static SYNTH_ZERO_Y: AtomicI32 = AtomicI32::new(0);
static SYNTH_MOD: AtomicI32 = AtomicI32::new(1);
static SYNTH_SEED: AtomicU64 = AtomicU64::new(0);

fn synth_cost(
    _me_ctx: &AVMotionEstContext,
    x_mb: i32,
    y_mb: i32,
    x_mv: i32,
    y_mv: i32,
) -> u64 {
    if x_mv == SYNTH_ZERO_X.load(Ordering::Relaxed)
        && y_mv == SYNTH_ZERO_Y.load(Ordering::Relaxed)
    {
        return 0;
    }
    let mut h = (x_mv as u32 as u64).wrapping_mul(0x9E3779B97F4A7C15);
    h ^= (y_mv as u32 as u64).wrapping_mul(0xC2B2AE3D27D4EB4F);
    h ^= (x_mb as u32 as u64).wrapping_mul(0x165667B19E3779F9);
    h ^= (y_mb as u32 as u64).wrapping_mul(0x27D4EB2F165667C5);
    h ^= SYNTH_SEED.load(Ordering::Relaxed);
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51afd7ed558ccd);
    h ^= h >> 29;
    h = h.wrapping_mul(0xc4ceb9fe1a85ec53);
    h ^= h >> 32;
    1 + h % (SYNTH_MOD.load(Ordering::Relaxed) as u64)
}

// ---------------------------------------------------------------------------
// fixture parsing
// ---------------------------------------------------------------------------

#[derive(Default)]
struct Case {
    idx: usize,
    kind: u8, // 0 sad, 1 syn, 2 cmp
    method: i32,
    mb_size: i32,
    search_param: i32,
    width: i32,
    height: i32,
    x_min: i32,
    x_max: i32,
    y_min: i32,
    y_max: i32,
    x_mb: i32,
    y_mb: i32,
    mv_init: [i32; 2],
    pred: [i32; 2],
    p0_nb: i32,
    p0_mvs: [[i32; 2]; 10],
    p1_nb: i32,
    p1_mvs: [[i32; 2]; 10],
    ls_cur: i32,
    ls_ref: i32,
    cur_seed: u64,
    cur_pattern: i32,
    cur_off: [i32; 2],
    cur_hash: u64,
    ref_seed: u64,
    ref_pattern: i32,
    ref_off: [i32; 2],
    ref_hash: u64,
    zero_x: i32,
    zero_y: i32,
    synth_mod: i32,
    synth_seed: u64,
    cmp_mv: [i32; 2],
    cost: u64,
    mv: [i32; 2],
}

fn pi(v: &[&str], i: usize) -> i32 {
    v[i].parse().unwrap_or_else(|_| panic!("bad int {}", v[i]))
}

fn pu(v: &[&str], i: usize) -> u64 {
    let s = v[i].trim_start_matches("0x");
    u64::from_str_radix(s, 16).unwrap_or_else(|_| panic!("bad hex {}", v[i]))
}

/// Decimal u64 (the C harness prints seeds / synth_seed with `%llu`).
fn pd(v: &[&str], i: usize) -> u64 {
    v[i].parse().unwrap_or_else(|_| panic!("bad u64 {}", v[i]))
}

fn parse_fixture(text: &str) -> Vec<Case> {
    let mut cases: Vec<Case> = Vec::new();
    let mut cur: Option<Case> = None;
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let mut it = line.split_whitespace();
        let key = it.next().expect("non-empty line");
        let v: Vec<&str> = it.collect();
        match key {
            "VER" => assert_eq!(v, ["9.1"]),
            "CASE" => {
                cur = Some(Case {
                    idx: v[0].parse().expect("case idx"),
                    ..Case::default()
                });
            }
            "END" => cases.push(cur.take().expect("END without CASE")),
            "kind" => {
                let c = cur.as_mut().unwrap();
                c.kind = match v[0] {
                    "sad" => 0,
                    "syn" => 1,
                    "cmp" => 2,
                    _ => panic!("bad kind {}", v[0]),
                };
            }
            "method" => cur.as_mut().unwrap().method = pi(&v, 0),
            "mb_size" => cur.as_mut().unwrap().mb_size = pi(&v, 0),
            "search_param" => cur.as_mut().unwrap().search_param = pi(&v, 0),
            "width" => cur.as_mut().unwrap().width = pi(&v, 0),
            "height" => cur.as_mut().unwrap().height = pi(&v, 0),
            "x_min" => cur.as_mut().unwrap().x_min = pi(&v, 0),
            "x_max" => cur.as_mut().unwrap().x_max = pi(&v, 0),
            "y_min" => cur.as_mut().unwrap().y_min = pi(&v, 0),
            "y_max" => cur.as_mut().unwrap().y_max = pi(&v, 0),
            "x_mb" => cur.as_mut().unwrap().x_mb = pi(&v, 0),
            "y_mb" => cur.as_mut().unwrap().y_mb = pi(&v, 0),
            "mv_init" => {
                let c = cur.as_mut().unwrap();
                c.mv_init = [pi(&v, 0), pi(&v, 1)];
            }
            "pred" => {
                let c = cur.as_mut().unwrap();
                c.pred = [pi(&v, 0), pi(&v, 1)];
            }
            "p0_nb" => cur.as_mut().unwrap().p0_nb = pi(&v, 0),
            "p0_mvs" => {
                let c = cur.as_mut().unwrap();
                for (i, slot) in c.p0_mvs.iter_mut().enumerate() {
                    *slot = [pi(&v, 2 * i), pi(&v, 2 * i + 1)];
                }
            }
            "p1_nb" => cur.as_mut().unwrap().p1_nb = pi(&v, 0),
            "p1_mvs" => {
                let c = cur.as_mut().unwrap();
                for (i, slot) in c.p1_mvs.iter_mut().enumerate() {
                    *slot = [pi(&v, 2 * i), pi(&v, 2 * i + 1)];
                }
            }
            "linesize_cur" => cur.as_mut().unwrap().ls_cur = pi(&v, 0),
            "linesize_ref" => cur.as_mut().unwrap().ls_ref = pi(&v, 0),
            "cur_seed" => cur.as_mut().unwrap().cur_seed = pd(&v, 0),
            "cur_pattern" => cur.as_mut().unwrap().cur_pattern = pi(&v, 0),
            "cur_off" => {
                let c = cur.as_mut().unwrap();
                c.cur_off = [pi(&v, 0), pi(&v, 1)];
            }
            "cur_hash" => cur.as_mut().unwrap().cur_hash = pu(&v, 0),
            "ref_seed" => cur.as_mut().unwrap().ref_seed = pd(&v, 0),
            "ref_pattern" => cur.as_mut().unwrap().ref_pattern = pi(&v, 0),
            "ref_off" => {
                let c = cur.as_mut().unwrap();
                c.ref_off = [pi(&v, 0), pi(&v, 1)];
            }
            "ref_hash" => cur.as_mut().unwrap().ref_hash = pu(&v, 0),
            "synth" => {
                let c = cur.as_mut().unwrap();
                c.zero_x = pi(&v, 0);
                c.zero_y = pi(&v, 1);
                c.synth_mod = pi(&v, 2);
                c.synth_seed = pd(&v, 3);
            }
            "cmp_mv" => {
                let c = cur.as_mut().unwrap();
                c.cmp_mv = [pi(&v, 0), pi(&v, 1)];
            }
            "cost" => cur.as_mut().unwrap().cost = pu(&v, 0),
            "mv" => {
                let c = cur.as_mut().unwrap();
                c.mv = [pi(&v, 0), pi(&v, 1)];
            }
            _ => panic!("unknown key {key}"),
        }
    }
    cases
}

// ---------------------------------------------------------------------------
// replay
// ---------------------------------------------------------------------------

fn run_search(
    me_ctx: &AVMotionEstContext,
    method: i32,
    x_mb: i32,
    y_mb: i32,
    mv: &mut [i32; 2],
) -> u64 {
    match method {
        0 => ff_me_search_esa(me_ctx, x_mb, y_mb, mv),
        1 => ff_me_search_tss(me_ctx, x_mb, y_mb, mv),
        2 => ff_me_search_tdls(me_ctx, x_mb, y_mb, mv),
        3 => ff_me_search_ntss(me_ctx, x_mb, y_mb, mv),
        4 => ff_me_search_fss(me_ctx, x_mb, y_mb, mv),
        5 => ff_me_search_ds(me_ctx, x_mb, y_mb, mv),
        6 => ff_me_search_hexbs(me_ctx, x_mb, y_mb, mv),
        7 => ff_me_search_epzs(me_ctx, x_mb, y_mb, mv),
        8 => ff_me_search_umh(me_ctx, x_mb, y_mb, mv),
        _ => panic!("bad method {method}"),
    }
}

fn replay_case(c: &Case) {
    let idx = c.idx;
    let mut me_ctx = AVMotionEstContext::default();
    ff_me_init_context(
        &mut me_ctx,
        c.mb_size,
        c.search_param,
        c.width,
        c.height,
        c.x_min,
        c.x_max,
        c.y_min,
        c.y_max,
    );
    me_ctx.pred_x = c.pred[0];
    me_ctx.pred_y = c.pred[1];
    me_ctx.preds[0].nb = c.p0_nb;
    me_ctx.preds[0].mvs = c.p0_mvs;
    me_ctx.preds[1].nb = c.p1_nb;
    me_ctx.preds[1].mvs = c.p1_mvs;

    let mut mv = c.mv_init;
    let cost = match c.kind {
        0 | 2 => {
            let cur = gen_plane(
                c.ls_cur,
                c.height,
                c.cur_seed,
                c.cur_pattern,
                c.cur_off[0],
                c.cur_off[1],
            );
            let reff = gen_plane(
                c.ls_ref,
                c.height,
                c.ref_seed,
                c.ref_pattern,
                c.ref_off[0],
                c.ref_off[1],
            );
            assert_eq!(
                fnv1a(&cur),
                c.cur_hash,
                "CASE {idx}: cur plane hash mismatch (generator diverged)"
            );
            assert_eq!(
                fnv1a(&reff),
                c.ref_hash,
                "CASE {idx}: ref plane hash mismatch (generator diverged)"
            );
            me_ctx.data_cur = cur;
            me_ctx.data_ref = reff;
            me_ctx.linesize_cur = c.ls_cur;
            me_ctx.linesize_ref = c.ls_ref;
            if c.kind == 2 {
                ff_me_cmp_sad(&me_ctx, c.x_mb, c.y_mb, c.cmp_mv[0], c.cmp_mv[1])
            } else {
                run_search(&me_ctx, c.method, c.x_mb, c.y_mb, &mut mv)
            }
        }
        _ => {
            SYNTH_ZERO_X.store(c.zero_x, Ordering::Relaxed);
            SYNTH_ZERO_Y.store(c.zero_y, Ordering::Relaxed);
            SYNTH_MOD.store(c.synth_mod, Ordering::Relaxed);
            SYNTH_SEED.store(c.synth_seed, Ordering::Relaxed);
            me_ctx.get_cost = synth_cost;
            run_search(&me_ctx, c.method, c.x_mb, c.y_mb, &mut mv)
        }
    };

    assert_eq!(
        cost, c.cost,
        "CASE {idx}: cost mismatch (method {} kind {})",
        c.method, c.kind
    );
    assert_eq!(
        mv, c.mv,
        "CASE {idx}: mv mismatch (method {} kind {})",
        c.method, c.kind
    );
}

// ---------------------------------------------------------------------------
// tests
// ---------------------------------------------------------------------------

#[test]
fn me_method_constants() {
    assert_eq!(AV_ME_METHOD_ESA, 1);
    assert_eq!(AV_ME_METHOD_TSS, 2);
    assert_eq!(AV_ME_METHOD_TDLS, 3);
    assert_eq!(AV_ME_METHOD_NTSS, 4);
    assert_eq!(AV_ME_METHOD_FSS, 5);
    assert_eq!(AV_ME_METHOD_DS, 6);
    assert_eq!(AV_ME_METHOD_HEXBS, 7);
    assert_eq!(AV_ME_METHOD_EPZS, 8);
    assert_eq!(AV_ME_METHOD_UMH, 9);
}

#[test]
fn oracle_motion_estimation_cmp() {
    let cases = parse_fixture(ORACLE);
    let n = cases.iter().filter(|c| c.kind == 2).count();
    assert_eq!(n, 33, "cmp record count");
    for c in cases.iter().filter(|c| c.kind == 2) {
        replay_case(c);
    }
}

#[test]
fn oracle_motion_estimation_sad() {
    let cases = parse_fixture(ORACLE);
    let n = cases.iter().filter(|c| c.kind == 0).count();
    assert_eq!(n, 601, "sad record count");
    for c in cases.iter().filter(|c| c.kind == 0) {
        replay_case(c);
    }
}

#[test]
fn oracle_motion_estimation_syn() {
    let cases = parse_fixture(ORACLE);
    let n = cases.iter().filter(|c| c.kind == 1).count();
    assert_eq!(n, 513, "syn record count");
    for c in cases.iter().filter(|c| c.kind == 1) {
        replay_case(c);
    }
}

#[test]
fn oracle_motion_estimation_fixture_shape() {
    let cases = parse_fixture(ORACLE);
    assert_eq!(cases.len(), 1147, "total record count");
    for c in &cases {
        assert!(c.method <= 8, "CASE {}: method out of range", c.idx);
        assert!(c.synth_mod >= 1, "CASE {}: synth mod", c.idx);
    }
}
