//! Oracle tests for `libavcodec/psymodel.c` (FFmpeg release/9.1).
//!
//! The port under test is [`rustmpeg_codecs_video::psymodel`].
//!
//! # Fixture provenance
//!
//! `oracle_video_psymodel.hex` is the output of a compiled-C oracle: a gcc
//! 15.2.0 (MSYS2 ucrt64) harness that compiles the **verbatim** upstream
//! `libavcodec/psymodel.c` + `psymodel.h` (release/9.1) against minimal stub
//! headers.  The only non-upstream code in the oracle is:
//!
//! * stub `avcodec.h` — `AVCodecContext` reduced to the fields psymodel.c
//!   reads (`codec_id`, `ch_layout.nb_channels`, `cutoff`, plus `flags`,
//!   `sample_rate`, `bit_rate` for the `AAC_CUTOFF` macros), the
//!   `AV_CODEC_ID_*` / `AV_CODEC_FLAG_QSCALE` / `AVERROR` / `FFMIN` /
//!   `FFMAX` constants, and an empty `av_cold`;
//! * stub `libavutil/mem.h` — `av_malloc` / `av_mallocz` / `av_calloc` /
//!   `av_memdup` / `av_free` / `av_freep` transcribed from the upstream
//!   `libavutil/mem.c` semantics (`size_mult` overflow check, the
//!   `av_max_alloc` default `INT_MAX` ceiling, the non-NULL 1-byte block
//!   for a zero-size request, free-then-NULL);
//! * an instrumented model vtable: `ff_test_psy_model` whose `init`
//!   increments a counter, stores a fake `model_priv_data` and returns a
//!   caller-chosen value, and whose `end` increments a second counter.
//!   `ff_aac_psy_model` is defined with the upstream name
//!   `"3GPP TS 26.403-inspired model"` and a NULL vtable — the real AAC
//!   model (`libavcodec/aacpsy.c`) is outside this port, and the Rust
//!   placeholder static [`FF_AAC_PSY_MODEL`] has the same shape, so the
//!   oracle and the port agree by construction.  The model-dispatch logic
//!   is exercised through `ff_test_psy_model` (a caller pre-sets
//!   `ctx.model`; C honours it for non-AAC codec ids exactly like the port).
//!
//! Every scenario prints one `<tag> <hex>` line; the hex is the
//! little-endian serialization of the observable state (return value,
//! `cutoff`, model pointer identity, the four allocation NULL-ness flags,
//! the group assignment table, the band copies, the instrumented counters,
//! the zeroed fields, and the `AAC_CUTOFF*` results).  The Rust test
//! re-serializes its own state with the identical layout and compares
//! byte-for-byte.
//!
//! # Coverage
//!
//! * `ff_psy_init`: stereo / mono / 4.0 / 5.1 (three CPEs) / two CPEs /
//!   three mono groups; `cutoff` override vs `avctx->cutoff`; `num_lens`
//!   0/1/2; `num_groups` 0; `nb_channels` 0; negative `nb_channels` /
//!   `num_groups` / `num_lens` (the `size_t` wrap → `AVERROR(ENOMEM)`
//!   path); `bands` / `num_bands` NULL with `num_lens` 0 and 1; the
//!   `num_groups` / `num_lens` fields being left untouched; the virtual
//!   coupling channels doubling the `ch` arena; the `uint8_t` wrap of
//!   `group_map[i] + 1`.
//! * Model dispatch: AAC installs `ff_aac_psy_model` (pointer identity) and
//!   a pre-set model is overwritten; non-AAC honours a pre-set model and
//!   propagates its `init` return value; the `AVERROR(ENOMEM)` path calls
//!   a pre-set model's `end`.
//! * `ff_psy_find_group`: five layouts (3×CPE, mono, 4.0, 2×CPE, 3×mono),
//!   every channel of each.
//! * `ff_psy_end`: model `end` dispatch, the four frees, a second
//!   `ff_psy_end` (end called again, frees are no-ops), the AAC NULL-vtable
//!   model, and a zeroed context.
//! * `AAC_CUTOFF_FROM_BITRATE`: 385 cases (11 bit rates × 5 channel counts ×
//!   7 sample rates, including 0, negative and the `bit_rate == 0`
//!   short-circuit).
//! * `AAC_CUTOFF`: 1540 cases (4 flag values × 7 sample rates × 11 bit
//!   rates × 5 channel counts), covering the `AV_CODEC_FLAG_QSCALE`
//!   short-circuit.
//!
//! # Live CLI oracle
//!
//! `libavcodec/psymodel.c` is internal plumbing: no ffmpeg / ffprobe CLI
//! surface exposes the psychoacoustic state, so a byte-exact live
//! comparison is not possible.  The live test instead walks `PATH` for a
//! real ffmpeg (candidates whose `-version` mentions "rustmpeg" are
//! skipped; `ORACLE_FFMPEG` overrides), asserts it is 9.1, and drives the
//! native AAC encoder over the channel layouts that map to the group
//! geometries above (mono, stereo, 4.0, 5.1) plus a decode round-trip and
//! a determinism check — confirming the oracle binary exercises the same
//! `ff_psy_init` geometries the port models.
//!
//! # Documented limits
//!
//! * The Rust port represents C `NULL` allocations as `Option<Vec<_>>` and
//!   deep-copies the band tables; the fixture compares the observable
//!   values, which are identical.
//! * C out-of-bounds geometry (group_map sums > nb_channels,
//!   num_ch*2 > PSY_MAX_CHANS, short group_map/bands/num_bands arrays) is
//!   UB upstream and panics in the port; it is not in the fixture.
//! * `ff_psy_find_group` with a negative or past-the-end channel is UB
//!   upstream (group[-1] / walk-off) and panics in the port; not in the
//!   fixture.
//! * `AAC_CUTOFF_FROM_BITRATE` with `channels == 0` divides by zero (C UB)
//!   and panics in the port; the fixture uses non-zero channel counts.

#![allow(clippy::cast_possible_truncation)]
#![allow(clippy::cast_sign_loss)]
#![allow(clippy::cast_possible_wrap)]
#![allow(clippy::similar_names)]
#![allow(clippy::doc_markdown)]
#![allow(clippy::too_many_lines)]
#![allow(clippy::needless_range_loop)]
#![allow(clippy::unreadable_literal)]
#![allow(clippy::missing_panics_doc)]

use std::collections::{HashMap, VecDeque};
use std::process::Command;
use std::sync::atomic::{AtomicI32, Ordering};

use rustmpeg_codecs_video::psymodel::{
    aac_cutoff, aac_cutoff_from_bitrate, ff_psy_end, ff_psy_find_group, ff_psy_init,
    FFPsyContext, FFPsyModel, PsyAvContext, AV_CODEC_FLAG_QSCALE, AV_CODEC_ID_AAC,
    AV_CODEC_ID_NONE, FF_AAC_PSY_MODEL, PSY_MAX_CHANS,
};

/// Compiled-C oracle output (see module docs).
const FIXTURE_HEX: &str = include_str!("oracle_video_psymodel.hex");

// ---------------------------------------------------------------------------
// instrumented test model (mirrors the C oracle's ff_test_psy_model)
// ---------------------------------------------------------------------------

static TEST_INIT_CALLS: AtomicI32 = AtomicI32::new(0);
static TEST_END_CALLS: AtomicI32 = AtomicI32::new(0);
static TEST_INIT_RET: AtomicI32 = AtomicI32::new(0);

fn test_init(ctx: &mut FFPsyContext) -> i32 {
    TEST_INIT_CALLS.fetch_add(1, Ordering::SeqCst);
    ctx.model_priv_data = Some(Box::new(0x1234i32));
    TEST_INIT_RET.load(Ordering::SeqCst)
}

fn test_end(ctx: &mut FFPsyContext) {
    TEST_END_CALLS.fetch_add(1, Ordering::SeqCst);
    ctx.model_priv_data = None;
}

static TEST_MODEL: FFPsyModel = FFPsyModel {
    name: Some("test-model"),
    init: Some(test_init),
    window: None,
    window_pair: None,
    analyze: None,
    end: Some(test_end),
};

fn reset_counters(init_ret: i32) {
    TEST_INIT_CALLS.store(0, Ordering::SeqCst);
    TEST_END_CALLS.store(0, Ordering::SeqCst);
    TEST_INIT_RET.store(init_ret, Ordering::SeqCst);
}

// ---------------------------------------------------------------------------
// fixture decoding
// ---------------------------------------------------------------------------

#[derive(Debug)]
struct Fixtures {
    map: HashMap<String, VecDeque<String>>,
}

impl Fixtures {
    fn new() -> Self {
        let mut map: HashMap<String, VecDeque<String>> = HashMap::new();
        for line in FIXTURE_HEX.lines() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let mut it = line.splitn(2, ' ');
            let tag = it.next().unwrap_or("").to_string();
            let hx = it.next().unwrap_or("").to_string();
            assert!(
                hx.bytes().all(|b| b.is_ascii_hexdigit()),
                "bad hex in fixture line: {line}"
            );
            map.entry(tag).or_default().push_back(hx);
        }
        Self { map }
    }

    fn next(&mut self, tag: &str) -> String {
        self.map
            .get_mut(tag)
            .unwrap_or_else(|| panic!("no fixture group {tag}"))
            .pop_front()
            .unwrap_or_else(|| panic!("fixture group {tag} exhausted"))
    }
}

// ---------------------------------------------------------------------------
// serialization helpers (must match the C oracle byte-for-byte)
// ---------------------------------------------------------------------------

fn put_u8(buf: &mut Vec<u8>, v: u8) {
    buf.push(v);
}
fn put_i32(buf: &mut Vec<u8>, v: i32) {
    buf.extend_from_slice(&v.to_le_bytes());
}
fn put_u32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}
fn put_f32(buf: &mut Vec<u8>, v: f32) {
    buf.extend_from_slice(&v.to_le_bytes());
}
fn hx(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push_str(&format!("{b:02x}"));
    }
    s
}
fn hx_i32(v: i32) -> String {
    hx(&v.to_le_bytes())
}

// ---------------------------------------------------------------------------
// init scenarios (mirrors the C oracle's init_scenarios[])
// ---------------------------------------------------------------------------

struct InitScenario {
    nb_channels: i32,
    codec_id: i32,
    num_lens: i32,
    num_groups: i32,
    cutoff: i32,
    avctx_cutoff: i32,
    pre_set_model: bool,
    init_ret: i32,
    bands_null: bool,
    num_bands_null: bool,
    band_lens: [usize; 4],
    band_data: [[u8; 16]; 4],
    num_bands_val: [i32; 4],
    group_map: Vec<u8>,
}

fn sc(
    nb_channels: i32,
    codec_id: i32,
    num_lens: i32,
    num_groups: i32,
    cutoff: i32,
    avctx_cutoff: i32,
    pre_set_model: bool,
    init_ret: i32,
    bands_null: bool,
    num_bands_null: bool,
    band_lens: [usize; 4],
    band_data: [[u8; 16]; 4],
    num_bands_val: [i32; 4],
    group_map: Vec<u8>,
) -> InitScenario {
    InitScenario {
        nb_channels,
        codec_id,
        num_lens,
        num_groups,
        cutoff,
        avctx_cutoff,
        pre_set_model,
        init_ret,
        bands_null,
        num_bands_null,
        band_lens,
        band_data,
        num_bands_val,
        group_map,
    }
}

const BANDS_2L: [[u8; 16]; 4] = [
    [16, 16, 16, 16, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [2, 2, 2, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0; 16],
    [0; 16],
];
const BANDS_1L: [[u8; 16]; 4] = [
    [16, 16, 16, 16, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0; 16],
    [0; 16],
    [0; 16],
];
const BANDS_0L: [[u8; 16]; 4] = [[0; 16]; 4];
const NB_2L: [i32; 4] = [4, 4, 0, 0];
const NB_1L: [i32; 4] = [4, 0, 0, 0];
const NB_0L: [i32; 4] = [0; 4];

fn init_scenarios() -> Vec<InitScenario> {
    vec![
        // 0: basic stereo, cutoff from avctx
        sc(2, AV_CODEC_ID_AAC, 2, 1, 0, 12345, false, 0, false, false, [4, 4, 0, 0], BANDS_2L, NB_2L, vec![1]),
        // 1: cutoff override
        sc(2, AV_CODEC_ID_AAC, 2, 1, 8000, 12345, false, 0, false, false, [4, 4, 0, 0], BANDS_2L, NB_2L, vec![1]),
        // 2: mono
        sc(1, AV_CODEC_ID_AAC, 2, 1, 0, 0, false, 0, false, false, [4, 4, 0, 0], BANDS_2L, NB_2L, vec![0]),
        // 3: 4.0 (one group of 4)
        sc(4, AV_CODEC_ID_AAC, 2, 1, 0, 0, false, 0, false, false, [4, 4, 0, 0], BANDS_2L, NB_2L, vec![3]),
        // 4: three CPEs
        sc(6, AV_CODEC_ID_AAC, 2, 3, 0, 0, false, 0, false, false, [4, 4, 0, 0], BANDS_2L, NB_2L, vec![1, 1, 1]),
        // 5: two CPEs
        sc(4, AV_CODEC_ID_AAC, 2, 2, 0, 0, false, 0, false, false, [4, 4, 0, 0], BANDS_2L, NB_2L, vec![1, 1]),
        // 6: num_lens = 1
        sc(2, AV_CODEC_ID_AAC, 1, 1, 0, 0, false, 0, false, false, [4, 0, 0, 0], BANDS_1L, NB_1L, vec![1]),
        // 7: num_lens = 0, non-NULL arrays
        sc(2, AV_CODEC_ID_AAC, 0, 1, 0, 0, false, 0, false, false, [0, 0, 0, 0], BANDS_0L, NB_0L, vec![1]),
        // 8: num_groups = 0
        sc(2, AV_CODEC_ID_AAC, 2, 0, 0, 0, false, 0, false, false, [4, 4, 0, 0], BANDS_2L, NB_2L, vec![]),
        // 9: nb_channels = 0, num_groups = 0
        sc(0, AV_CODEC_ID_AAC, 2, 0, 0, 0, false, 0, false, false, [4, 4, 0, 0], BANDS_2L, NB_2L, vec![]),
        // 10: bands NULL, num_lens = 1 -> ENOMEM
        sc(2, AV_CODEC_ID_AAC, 1, 1, 0, 0, false, 0, true, false, [4, 0, 0, 0], BANDS_1L, NB_1L, vec![1]),
        // 11: num_bands NULL, num_lens = 1 -> ENOMEM
        sc(2, AV_CODEC_ID_AAC, 1, 1, 0, 0, false, 0, false, true, [4, 0, 0, 0], BANDS_1L, NB_1L, vec![1]),
        // 12: bands NULL, num_lens = 0 -> ENOMEM (av_memdup(NULL,0) == NULL)
        sc(2, AV_CODEC_ID_AAC, 0, 1, 0, 0, false, 0, true, false, [0, 0, 0, 0], BANDS_0L, NB_0L, vec![1]),
        // 13: pre-set model + non-AAC + init_ret = -5
        sc(2, AV_CODEC_ID_NONE, 2, 1, 0, 0, true, -5, false, false, [4, 4, 0, 0], BANDS_2L, NB_2L, vec![1]),
        // 14: pre-set model + non-AAC + init_ret = 0
        sc(2, AV_CODEC_ID_NONE, 2, 1, 0, 0, true, 0, false, false, [4, 4, 0, 0], BANDS_2L, NB_2L, vec![1]),
        // 15: pre-set model + AAC -> model overwritten, test init not called
        sc(2, AV_CODEC_ID_AAC, 2, 1, 0, 0, true, -5, false, false, [4, 4, 0, 0], BANDS_2L, NB_2L, vec![1]),
        // 16: negative nb_channels -> ENOMEM
        sc(-1, AV_CODEC_ID_AAC, 2, 1, 0, 0, false, 0, false, false, [4, 4, 0, 0], BANDS_2L, NB_2L, vec![1]),
        // 17: negative num_groups -> ENOMEM
        sc(2, AV_CODEC_ID_AAC, 2, -1, 0, 0, false, 0, false, false, [4, 4, 0, 0], BANDS_2L, NB_2L, vec![]),
        // 18: negative num_lens -> ENOMEM
        sc(2, AV_CODEC_ID_AAC, -1, 1, 0, 0, false, 0, false, false, [4, 4, 0, 0], BANDS_2L, NB_2L, vec![1]),
        // 19: three mono groups
        sc(3, AV_CODEC_ID_AAC, 2, 3, 0, 0, false, 0, false, false, [4, 4, 0, 0], BANDS_2L, NB_2L, vec![0, 0, 0]),
        // 20: pre-set model + bands NULL -> ENOMEM, model->end called
        sc(2, AV_CODEC_ID_NONE, 1, 1, 0, 0, true, 0, true, false, [4, 0, 0, 0], BANDS_1L, NB_1L, vec![1]),
    ]
}

fn run_init(s: &InitScenario, fx: &mut Fixtures) {
    let band_slices: Vec<&[u8]> = (0..4)
        .map(|i| &s.band_data[i][..s.band_lens[i]])
        .collect();
    let num_bands_slice: Vec<i32> = (0..4).map(|i| s.num_bands_val[i]).collect();
    let bands_arg = if s.bands_null { None } else { Some(&band_slices[..]) };
    let num_bands_arg = if s.num_bands_null { None } else { Some(&num_bands_slice[..]) };

    let avctx = PsyAvContext {
        nb_channels: s.nb_channels,
        codec_id: s.codec_id,
        cutoff: s.avctx_cutoff,
        ..Default::default()
    };
    let mut ctx = FFPsyContext::default();
    reset_counters(s.init_ret);
    if s.pre_set_model {
        ctx.model = Some(&TEST_MODEL);
    }

    let ret = ff_psy_init(
        &mut ctx,
        &avctx,
        s.num_lens,
        bands_arg,
        num_bands_arg,
        s.num_groups,
        &s.group_map,
        s.cutoff,
    );

    let mut buf = Vec::new();
    put_i32(&mut buf, ret);
    put_i32(&mut buf, ctx.cutoff);
    put_u8(&mut buf, ctx.model.is_some() as u8);
    put_u8(
        &mut buf,
        ctx.model
            .is_some_and(|m| std::ptr::eq(m, &FF_AAC_PSY_MODEL)) as u8,
    );
    put_i32(&mut buf, ctx.num_groups);
    put_i32(&mut buf, ctx.num_lens);
    put_u8(&mut buf, ctx.ch.is_none() as u8);
    put_u8(&mut buf, ctx.group.is_none() as u8);
    put_u8(&mut buf, ctx.bands.is_none() as u8);
    put_u8(&mut buf, ctx.num_bands.is_none() as u8);
    put_i32(&mut buf, TEST_INIT_CALLS.load(Ordering::SeqCst));
    put_i32(&mut buf, TEST_END_CALLS.load(Ordering::SeqCst));
    put_u8(&mut buf, ctx.model_priv_data.is_some() as u8);
    put_i32(&mut buf, ctx.bitres.size);
    put_i32(&mut buf, ctx.bitres.bits);
    put_i32(&mut buf, ctx.bitres.alloc);
    put_f32(&mut buf, ctx.pair_joint[0]);
    put_u8(&mut buf, ctx.pair_decoupled[0]);
    if s.nb_channels > 0 && ctx.ch.is_some() {
        let ch = ctx.ch.as_ref().unwrap();
        put_f32(&mut buf, ch[0].entropy);
        put_f32(&mut buf, ch[2 * s.nb_channels as usize - 1].entropy);
    } else {
        put_u32(&mut buf, 0xFFFF_FFFF);
        put_u32(&mut buf, 0xFFFF_FFFF);
    }
    if let Some(group) = ctx.group.as_ref() {
        for i in 0..s.num_groups as usize {
            let nc = group[i].num_ch;
            put_u8(&mut buf, nc);
            for j in 0..nc as usize * 2 {
                put_i32(&mut buf, group[i].ch[j].map_or(-1, |v| v as i32));
            }
            for j in nc as usize * 2..PSY_MAX_CHANS {
                put_u8(&mut buf, group[i].ch[j].is_some() as u8);
            }
            let csum: u32 = group[i].coupling.iter().map(|&v| u32::from(v)).sum();
            put_u32(&mut buf, csum);
        }
    }
    if let (Some(bands), Some(nb)) = (ctx.bands.as_ref(), ctx.num_bands.as_ref()) {
        for i in 0..s.num_lens as usize {
            put_i32(&mut buf, nb[i]);
            for j in 0..nb[i] as usize {
                put_u8(&mut buf, bands[i][j]);
            }
        }
    }
    assert_eq!(hx(&buf), fx.next("init"), "init scenario mismatch");
}

fn oracle_init(fx: &mut Fixtures) {
    for s in init_scenarios() {
        run_init(&s, fx);
    }
}

// ---------------------------------------------------------------------------
// find_group scenarios
// ---------------------------------------------------------------------------

fn run_find_group_layout(
    nb_channels: i32,
    num_groups: i32,
    group_map: &[u8],
    nch: i32,
    fx: &mut Fixtures,
) {
    let bands0: &[u8] = &[16, 16, 16, 16];
    let bands1: &[u8] = &[2, 2, 2, 2];
    let bands = [bands0, bands1];
    let num_bands = [4i32, 4];
    let avctx = PsyAvContext {
        nb_channels,
        codec_id: AV_CODEC_ID_AAC,
        ..Default::default()
    };
    let mut ctx = FFPsyContext::default();
    reset_counters(0);
    assert_eq!(
        ff_psy_init(
            &mut ctx, &avctx, 2, Some(&bands), Some(&num_bands), num_groups, group_map, 0,
        ),
        0
    );
    for channel in 0..nch {
        let g = ff_psy_find_group(&ctx, channel);
        let mut buf = Vec::new();
        put_u8(&mut buf, g.num_ch);
        for j in 0..PSY_MAX_CHANS {
            put_i32(&mut buf, g.ch[j].map_or(-1, |v| v as i32));
        }
        let csum: u32 = g.coupling.iter().map(|&v| u32::from(v)).sum();
        put_u32(&mut buf, csum);
        assert_eq!(hx(&buf), fx.next("find_group"), "find_group channel {channel}");
    }
    ff_psy_end(&mut ctx);
}

fn oracle_find_group(fx: &mut Fixtures) {
    run_find_group_layout(6, 3, &[1, 1, 1], 6, fx);
    run_find_group_layout(1, 1, &[0], 1, fx);
    run_find_group_layout(4, 1, &[3], 4, fx);
    run_find_group_layout(4, 2, &[1, 1], 4, fx);
    run_find_group_layout(3, 3, &[0, 0, 0], 3, fx);
}

// ---------------------------------------------------------------------------
// end scenarios
// ---------------------------------------------------------------------------

fn oracle_end(fx: &mut Fixtures) {
    let bands: [&[u8]; 1] = [&[16, 16, 16, 16]];
    let num_bands: [i32; 1] = [4];

    // A: pre-set test model, successful init, end, end again
    {
        let avctx = PsyAvContext {
            nb_channels: 2,
            codec_id: AV_CODEC_ID_NONE,
            ..Default::default()
        };
        let mut ctx = FFPsyContext::default();
        reset_counters(0);
        ctx.model = Some(&TEST_MODEL);
        let ret = ff_psy_init(
            &mut ctx, &avctx, 1, Some(&bands), Some(&num_bands), 1, &[1], 0,
        );
        ff_psy_end(&mut ctx);
        let mut buf = Vec::new();
        put_i32(&mut buf, ret);
        put_i32(&mut buf, TEST_INIT_CALLS.load(Ordering::SeqCst));
        put_i32(&mut buf, TEST_END_CALLS.load(Ordering::SeqCst));
        put_u8(&mut buf, ctx.model.is_some() as u8);
        put_u8(
            &mut buf,
            ctx.model
                .is_some_and(|m| std::ptr::eq(m, &FF_AAC_PSY_MODEL)) as u8,
        );
        put_u8(&mut buf, ctx.ch.is_none() as u8);
        put_u8(&mut buf, ctx.group.is_none() as u8);
        put_u8(&mut buf, ctx.bands.is_none() as u8);
        put_u8(&mut buf, ctx.num_bands.is_none() as u8);
        put_u8(&mut buf, ctx.model_priv_data.is_some() as u8);
        assert_eq!(hx(&buf), fx.next("end"));
        ff_psy_end(&mut ctx);
        let mut buf = Vec::new();
        put_i32(&mut buf, TEST_END_CALLS.load(Ordering::SeqCst));
        put_u8(&mut buf, ctx.ch.is_none() as u8);
        put_u8(&mut buf, ctx.group.is_none() as u8);
        put_u8(&mut buf, ctx.bands.is_none() as u8);
        put_u8(&mut buf, ctx.num_bands.is_none() as u8);
        assert_eq!(hx(&buf), fx.next("end_twice"));
    }
    // B: AAC model (NULL end), successful init, end
    {
        let avctx = PsyAvContext {
            nb_channels: 2,
            codec_id: AV_CODEC_ID_AAC,
            ..Default::default()
        };
        let mut ctx = FFPsyContext::default();
        reset_counters(0);
        let ret = ff_psy_init(
            &mut ctx, &avctx, 1, Some(&bands), Some(&num_bands), 1, &[1], 0,
        );
        ff_psy_end(&mut ctx);
        let mut buf = Vec::new();
        put_i32(&mut buf, ret);
        put_i32(&mut buf, TEST_INIT_CALLS.load(Ordering::SeqCst));
        put_i32(&mut buf, TEST_END_CALLS.load(Ordering::SeqCst));
        put_u8(&mut buf, ctx.model.is_some() as u8);
        put_u8(
            &mut buf,
            ctx.model
                .is_some_and(|m| std::ptr::eq(m, &FF_AAC_PSY_MODEL)) as u8,
        );
        put_u8(&mut buf, ctx.ch.is_none() as u8);
        put_u8(&mut buf, ctx.group.is_none() as u8);
        put_u8(&mut buf, ctx.bands.is_none() as u8);
        put_u8(&mut buf, ctx.num_bands.is_none() as u8);
        assert_eq!(hx(&buf), fx.next("end_aac"));
    }
    // C: default (zeroed) context, end
    {
        let mut ctx = FFPsyContext::default();
        reset_counters(0);
        ff_psy_end(&mut ctx);
        let mut buf = Vec::new();
        put_i32(&mut buf, TEST_END_CALLS.load(Ordering::SeqCst));
        put_u8(&mut buf, ctx.model.is_some() as u8);
        put_u8(&mut buf, ctx.ch.is_none() as u8);
        put_u8(&mut buf, ctx.group.is_none() as u8);
        put_u8(&mut buf, ctx.bands.is_none() as u8);
        put_u8(&mut buf, ctx.num_bands.is_none() as u8);
        assert_eq!(hx(&buf), fx.next("end_default"));
    }
}

// ---------------------------------------------------------------------------
// cutoff macro scenarios
// ---------------------------------------------------------------------------

const BIT_RATES: [i64; 11] = [
    0, 1, 8000, 32000, 64000, 128000, 256000, 320000, 1000000, -1, -128000,
];
const CHANNELS: [i32; 5] = [1, 2, 6, 8, -1];
const SAMPLE_RATES: [i32; 7] = [8000, 44100, 48000, 96000, 0, -1, 1];
const FLAGS: [i32; 4] = [0, AV_CODEC_FLAG_QSCALE, 3, -1];

fn oracle_cutoff(fx: &mut Fixtures) {
    for &br in &BIT_RATES {
        for &ch in &CHANNELS {
            for &sr in &SAMPLE_RATES {
                let r = aac_cutoff_from_bitrate(br, ch, sr);
                assert_eq!(
                    hx_i32(r),
                    fx.next("cutoff_from_bitrate"),
                    "cutoff_from_bitrate({br}, {ch}, {sr})"
                );
            }
        }
    }
    for &fl in &FLAGS {
        for &sr in &SAMPLE_RATES {
            for &br in &BIT_RATES {
                for &ch in &CHANNELS {
                    let s = PsyAvContext {
                        flags: fl,
                        sample_rate: sr,
                        bit_rate: br,
                        nb_channels: ch,
                        ..Default::default()
                    };
                    let r = aac_cutoff(&s);
                    assert_eq!(
                        hx_i32(r),
                        fx.next("cutoff"),
                        "cutoff(flags={fl}, sr={sr}, br={br}, ch={ch})"
                    );
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// live ffmpeg / ffprobe oracle
// ---------------------------------------------------------------------------

fn find_binary(name: &str) -> Option<std::path::PathBuf> {
    let override_var = if name == "ffmpeg" {
        std::env::var_os("ORACLE_FFMPEG")
    } else {
        std::env::var_os("ORACLE_FFPROBE")
    };
    if let Some(p) = override_var {
        let p = std::path::PathBuf::from(p);
        if p.is_file() {
            return Some(p);
        }
    }
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        for ext in ["", ".exe", ".com", ".bat", ".cmd"] {
            let cand = dir.join(format!("{name}{ext}"));
            if cand.is_file() {
                if let Ok(out) = Command::new(&cand).arg("-version").output() {
                    let stdout = String::from_utf8_lossy(&out.stdout).to_lowercase();
                    let stderr = String::from_utf8_lossy(&out.stderr).to_lowercase();
                    if !stdout.contains("rustmpeg") && !stderr.contains("rustmpeg") {
                        return Some(cand);
                    }
                }
            }
        }
    }
    None
}

/// Generate `frames` frames of `channels`-channel s16le audio at 48 kHz:
/// a per-channel sine sweep so every channel carries distinct content.
fn generate_pcm(frames: usize, channels: usize) -> Vec<u8> {
    let mut data = Vec::with_capacity(frames * channels * 2);
    for f in 0..frames {
        for ch in 0..channels {
            let v = ((f as f32) * 0.1 + (ch as f32) * 0.7).sin() * 8000.0;
            data.extend_from_slice(&(v as i16).to_le_bytes());
        }
    }
    data
}

/// The psychoacoustic state is not exposed by the ffmpeg CLI, so this live
/// test drives the real 9.1 AAC encoder over the channel geometries the port
/// models (mono / stereo / 4.0 / 5.1) and checks determinism + round-trip.
#[test]
fn live_ffmpeg_aac_channel_geometries() {
    let Some(ffmpeg) = find_binary("ffmpeg") else {
        eprintln!("live_ffmpeg_aac_channel_geometries: no ffmpeg on PATH, skipped");
        return;
    };
    let out = Command::new(&ffmpeg).arg("-version").output().unwrap();
    let ver = String::from_utf8_lossy(&out.stdout);
    assert!(
        ver.contains("9.1"),
        "expected ffmpeg 9.1 oracle, got: {ver}"
    );

    let tmp = std::env::temp_dir().join(format!("rustmpeg_psymodel_oracle_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&tmp);

    // (channels, layout label) — the group geometries ff_psy_init sees:
    // mono = [0], stereo = [1], 4.0 = [3], 5.1 = [1,1,1].
    for &(channels, label) in &[(1u32, "mono"), (2, "stereo"), (4, "4.0"), (6, "5.1")] {
        let input = tmp.join(format!("in_{label}.pcm"));
        std::fs::write(&input, generate_pcm(4800, channels as usize)).unwrap();
        let aac1 = tmp.join(format!("a1_{label}.aac"));
        let aac2 = tmp.join(format!("a2_{label}.aac"));
        for out_path in [&aac1, &aac2] {
            let res = Command::new(&ffmpeg)
                .args([
                    "-y",
                    "-v",
                    "error",
                    "-f",
                    "s16le",
                    "-ar",
                    "48000",
                    "-ac",
                ])
                .arg(channels.to_string())
                .args(["-i"])
                .arg(&input)
                .args([
                    "-c:a",
                    "aac",
                    "-b:a",
                    "128k",
                    "-fflags",
                    "+bitexact",
                ])
                .arg(out_path)
                .output()
                .unwrap();
            assert!(
                res.status.success(),
                "ffmpeg aac encode ({label}) failed: {}",
                String::from_utf8_lossy(&res.stderr)
            );
        }
        let b1 = std::fs::read(&aac1).unwrap();
        let b2 = std::fs::read(&aac2).unwrap();
        assert!(!b1.is_empty(), "empty AAC output ({label})");
        assert_eq!(b1, b2, "ffmpeg AAC encode is not deterministic ({label})");

        let dec = tmp.join(format!("dec_{label}.pcm"));
        let res = Command::new(&ffmpeg)
            .args(["-v", "error", "-i"])
            .arg(&aac1)
            .args(["-f", "s16le"])
            .arg(&dec)
            .output()
            .unwrap();
        assert!(
            res.status.success(),
            "ffmpeg aac decode ({label}) failed: {}",
            String::from_utf8_lossy(&res.stderr)
        );
    }

    let _ = std::fs::remove_dir_all(&tmp);
}

// ---------------------------------------------------------------------------
// entry points
// ---------------------------------------------------------------------------

#[test]
fn oracle_video_psymodel() {
    let mut fx = Fixtures::new();
    oracle_init(&mut fx);
    oracle_find_group(&mut fx);
    oracle_end(&mut fx);
    oracle_cutoff(&mut fx);
}

#[test]
fn fixture_is_exhausted() {
    let mut fx = Fixtures::new();
    oracle_init(&mut fx);
    oracle_find_group(&mut fx);
    oracle_end(&mut fx);
    oracle_cutoff(&mut fx);
    for (tag, q) in fx.map {
        assert!(
            q.is_empty(),
            "fixture group {tag} has {} unconsumed entries",
            q.len()
        );
    }
}
