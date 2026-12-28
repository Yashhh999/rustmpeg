//! `libavfilter/motion_estimation.c` + `libavfilter/motion_estimation.h`
//! (FFmpeg release/9.1) — literal port of the block-based motion-estimation
//! search kernels and the SAD comparator.
//!
//! # Coverage
//!
//! * [`AVMotionEstContext`] / [`AVMotionEstPredictor`] structs (field-for-field
//!   with the C header) and the `AV_ME_METHOD_*` method ids.
//! * [`ff_me_init_context`]: installs [`ff_me_cmp_sad`] as the default
//!   `get_cost` callback.
//! * [`ff_me_cmp_sad`]: sum of absolute differences between the
//!   `mb_size x mb_size` block at `(x_mb, y_mb)` in `data_cur` and the block
//!   at `(x_mv, y_mv)` in `data_ref`.
//! * All nine search kernels: [`ff_me_search_esa`] (exhaustive),
//!   [`ff_me_search_tss`] (three-step), [`ff_me_search_tdls`] (two-step
//!   diagonal), [`ff_me_search_ntss`] (new three-step),
//!   [`ff_me_search_fss`] (four-step), [`ff_me_search_ds`] (diamond),
//!   [`ff_me_search_hexbs`] (hexagon), [`ff_me_search_epzs`] (enhanced
//!   predictive zonal) and [`ff_me_search_umh`] (unsymmetrical
//!   multi-hexagon).
//!
//! # Mapping onto the local model
//!
//! * C's `uint8_t *data_cur, *data_ref` become owned `Vec<u8>` plane
//!   buffers: the caller assigns the plane contents (a copy — C aliases the
//!   caller's `AVFrame` memory). `linesize_cur`/`linesize_ref` stay `i32`.
//! * C's `int *mv` output parameter becomes `&mut [i32; 2]` (the repo's
//!   established mapping for `int[2]` out-params). It is in/out: the caller
//!   must seed it (`vf_mestimate`/`vf_minterpolate` pass `{x_mb, y_mb}`);
//!   EPZS/UMH *read* it before their first refinement pass and ESA leaves it
//!   untouched when no candidate improves.
//! * C's `uint64_t (*get_cost)(...)` becomes the plain fn-pointer field
//!   [`MeGetCostFunc`] (`fn(&AVMotionEstContext, i32, i32, i32, i32) ->
//!   u64`). It is public and overridable — `vf_minterpolate` replaces it
//!   with `get_sad_ob`/`get_sbad_ob`. [`ff_me_init_context`] (re)installs
//!   [`ff_me_cmp_sad`].
//! * All integer math is bit-exact with a `gcc -O2 -fwrapv` build:
//!   coordinate sums, the `ROUNDED_DIV` step and the SAD index products
//!   use `wrapping_*` (C wraps under `-fwrapv`); comparisons and the
//!   strict `<` improvement test are plain.
//!
//! # Traps
//!
//! * `COST_MV` updates `mv`/`cost_min` only on strict `cost < cost_min`
//!   (ties keep the first-found candidate). `COST_P_MV` first range-checks
//!   the candidate against the *clipped* search window
//!   `[FFMAX(x_min, x_mb-search_param), FFMIN(x_mb+search_param, x_max)]`.
//! * ESA never writes `mv` itself before scanning; EPZS/UMH start with
//!   `cost_min = UINT64_MAX` and read the caller's `mv` in their first
//!   refinement pass. TSS/TDLS/NTSS/FSS seed `mv = {x_mb, y_mb}` before the
//!   initial cost probe; DS/HEXBS do not.
//! * `step = ROUNDED_DIV(search_param, 2)` is `(search_param + 1) / 2`
//!   for `search_param >= 0` — with `search_param == INT_MAX` the `+1`
//!   wraps (C `-fwrapv`) to `INT_MIN`, so `step` comes out negative and
//!   the step-halving searches terminate after one (filtered) pass.
//!   `step >> 1` is an arithmetic shift; `step = -1` stays `-1`.
//! * NTSS's `first_step` block re-scans the 8 unit neighbours of the
//!   loop-start position, returns early when nothing improved, and refines
//!   around the new best when `|dx| <= 1 && |dy| <= 1`.
//! * DS/HEXBS/EPZS/UMH iterate `do { x = mv[0]; y = mv[1]; ... } while
//!   (x != mv[0] || y != mv[1])` — the loop-start copy is compared against
//!   the *updated* best. DS's `#if 1` branch (full `dia2` ring) is the
//!   compiled one; the `#else` dir_x/dir_y skip variant is dead code and
//!   not ported.
//! * UMH scans `hex4[i]` for `i = 1..15` (skips index 0) and its
//!   unsymmetrical cross walks `d = 1, 3, 5, ... <= search_param` with the
//!   vertical arm only while `d <= search_param / 2`.
//! * `ff_me_cmp_sad` advances `data_ref` by `y_mv * linesize_ref` and
//!   `data_cur` by `y_mb * linesize_cur` *before* the double loop, so the
//!   absolute index is `y_mv*linesize_ref + x_mv + i + j*linesize_ref`
//!   (resp. cur). `FFABS` is applied to the `int` difference of two `u8`s.
//!
//! # Documented limits
//!
//! * Out-of-range plane accesses panic (Rust bounds check); the C build
//!   reads whatever is there (UB). All legitimate uses keep
//!   `(x_mv, y_mv)` inside `[x_min, x_max] x [y_min, y_max]` with the
//!   block fully inside the plane.
//! * `preds[i].nb > 10` reads past `mvs[10][2]` in C; Rust panics.
//! * The architecture SIMD overrides do not exist for this file (scalar
//!   C only).
//! * `umh` with `search_param == INT_MAX` never terminates in C either
//!   (`d += 2` wraps past `INT_MAX`); not exercised.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::many_single_char_names,
    clippy::missing_panics_doc,
    clippy::doc_markdown,
    clippy::similar_names,
    clippy::needless_range_loop
)]

/// `AV_ME_METHOD_ESA` — exhaustive search.
pub const AV_ME_METHOD_ESA: i32 = 1;
/// `AV_ME_METHOD_TSS` — three-step search.
pub const AV_ME_METHOD_TSS: i32 = 2;
/// `AV_ME_METHOD_TDLS` — two-step diagonal search.
pub const AV_ME_METHOD_TDLS: i32 = 3;
/// `AV_ME_METHOD_NTSS` — new three-step search.
pub const AV_ME_METHOD_NTSS: i32 = 4;
/// `AV_ME_METHOD_FSS` — four-step search.
pub const AV_ME_METHOD_FSS: i32 = 5;
/// `AV_ME_METHOD_DS` — diamond search.
pub const AV_ME_METHOD_DS: i32 = 6;
/// `AV_ME_METHOD_HEXBS` — hexagon-based search.
pub const AV_ME_METHOD_HEXBS: i32 = 7;
/// `AV_ME_METHOD_EPZS` — enhanced predictive zonal search.
pub const AV_ME_METHOD_EPZS: i32 = 8;
/// `AV_ME_METHOD_UMH` — unsymmetrical multi-hexagon search.
pub const AV_ME_METHOD_UMH: i32 = 9;

/// `sqr1[8][2]` — 8-neighbour square ring (TSS/NTSS/FSS).
const SQR1: [[i8; 2]; 8] = [
    [0, -1],
    [0, 1],
    [-1, 0],
    [1, 0],
    [-1, -1],
    [-1, 1],
    [1, -1],
    [1, 1],
];
/// `dia1[4][2]` — 4-neighbour diamond (TDLS/DS/HEXBS/EPZS/UMH).
const DIA1: [[i8; 2]; 4] = [[-1, 0], [0, -1], [1, 0], [0, 1]];
/// `dia2[8][2]` — 8-point diamond ring (DS).
const DIA2: [[i8; 2]; 8] = [
    [-2, 0],
    [-1, -1],
    [0, -2],
    [1, -1],
    [2, 0],
    [1, 1],
    [0, 2],
    [-1, 1],
];
/// `hex2[6][2]` — 6-point hexagon ring (HEXBS/UMH).
const HEX2: [[i8; 2]; 6] = [
    [-2, 0],
    [-1, -2],
    [-1, 2],
    [1, -2],
    [1, 2],
    [2, 0],
];
/// `hex4[16][2]` — 16-point hexagon ring (UMH; index 0 is unused).
const HEX4: [[i8; 2]; 16] = [
    [-4, -2],
    [-4, -1],
    [-4, 0],
    [-4, 1],
    [-4, 2],
    [4, -2],
    [4, -1],
    [4, 0],
    [4, 1],
    [4, 2],
    [-2, 3],
    [0, 4],
    [2, 3],
    [-2, -3],
    [0, -4],
    [2, -3],
];

/// `uint64_t (*get_cost)(AVMotionEstContext *me_ctx, int x_mb, int y_mb,
/// int mv_x, int mv_y)` — the cost callback installed by
/// [`ff_me_init_context`] and overridable by the caller.
pub type MeGetCostFunc = fn(&AVMotionEstContext, i32, i32, i32, i32) -> u64;

/// `AVMotionEstPredictor` — `int mvs[10][2]; int nb;`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AVMotionEstPredictor {
    pub mvs: [[i32; 2]; 10],
    pub nb: i32,
}

impl Default for AVMotionEstPredictor {
    fn default() -> Self {
        Self {
            mvs: [[0; 2]; 10],
            nb: 0,
        }
    }
}

/// `AVMotionEstContext` — field-for-field with the C header.
///
/// [`Default`] mirrors C zero-initialisation except that `get_cost` is
/// installed as [`ff_me_cmp_sad`] (C leaves it `NULL`; a Rust fn pointer
/// cannot be null). [`ff_me_init_context`] (re)installs it regardless.
///
/// No `PartialEq`: the `get_cost` fn-pointer field makes derived equality
/// meaningless (fn addresses are not unique).
#[derive(Clone, Debug)]
pub struct AVMotionEstContext {
    pub data_cur: Vec<u8>,
    pub data_ref: Vec<u8>,
    pub linesize_cur: i32,
    pub linesize_ref: i32,
    pub mb_size: i32,
    pub search_param: i32,
    pub width: i32,
    pub height: i32,
    pub x_min: i32,
    pub x_max: i32,
    pub y_min: i32,
    pub y_max: i32,
    pub pred_x: i32,
    pub pred_y: i32,
    pub preds: [AVMotionEstPredictor; 2],
    pub get_cost: MeGetCostFunc,
}

impl Default for AVMotionEstContext {
    fn default() -> Self {
        Self {
            data_cur: Vec::new(),
            data_ref: Vec::new(),
            linesize_cur: 0,
            linesize_ref: 0,
            mb_size: 0,
            search_param: 0,
            width: 0,
            height: 0,
            x_min: 0,
            x_max: 0,
            y_min: 0,
            y_max: 0,
            pred_x: 0,
            pred_y: 0,
            preds: [AVMotionEstPredictor::default(); 2],
            get_cost: ff_me_cmp_sad,
        }
    }
}

/// `FFMAX(a, b)`
#[inline]
fn ffmax(a: i32, b: i32) -> i32 {
    if a > b {
        a
    } else {
        b
    }
}

/// `FFMIN(a, b)`
#[inline]
fn ffmin(a: i32, b: i32) -> i32 {
    if a < b {
        a
    } else {
        b
    }
}

/// `FFABS(a)` — `wrapping_neg` mirrors `-fwrapv` for `i32::MIN`.
#[inline]
fn ffabs(a: i32) -> i32 {
    if a >= 0 {
        a
    } else {
        a.wrapping_neg()
    }
}

/// `ROUNDED_DIV(a, b)` — `((a) >= 0 ? (a) + ((b) >> 1) : (a) - ((b) >> 1)) / (b)`.
/// The `wrapping_*` is required: `ROUNDED_DIV(INT_MAX, 2)` overflows the `+1`
/// in C (wraps under `-fwrapv`) and must wrap identically here.
#[inline]
fn rounded_div(a: i32, b: i32) -> i32 {
    if a >= 0 {
        a.wrapping_add(b >> 1) / b
    } else {
        a.wrapping_sub(b >> 1) / b
    }
}

/// `COST_MV(x, y)` — evaluate the cost at `(x, y)` and update `cost_min` /
/// `mv` on strict improvement. `$cost_min` / `$mv` are the caller's locals
/// (C macros are text substitution; the idents resolve at the call site).
macro_rules! cost_mv {
    ($me:expr, $x_mb:expr, $y_mb:expr, $x:expr, $y:expr, $cost_min:ident, $mv:ident) => {{
        let cost = (($me).get_cost)($me, $x_mb, $y_mb, $x, $y);
        if cost < $cost_min {
            $cost_min = cost;
            $mv[0] = $x;
            $mv[1] = $y;
        }
    }};
}

/// `COST_P_MV(x, y)` — `COST_MV` gated by the clipped search window.
macro_rules! cost_p_mv {
    ($me:expr, $x_mb:expr, $y_mb:expr, $x:expr, $y:expr, $cost_min:ident, $mv:ident,
     $x_min:expr, $x_max:expr, $y_min:expr, $y_max:expr) => {
        if $x >= $x_min && $x <= $x_max && $y >= $y_min && $y <= $y_max {
            cost_mv!($me, $x_mb, $y_mb, $x, $y, $cost_min, $mv);
        }
    };
}

/// `ff_me_init_context` — assign the search geometry and install
/// [`ff_me_cmp_sad`] as the `get_cost` callback.
pub fn ff_me_init_context(
    me_ctx: &mut AVMotionEstContext,
    mb_size: i32,
    search_param: i32,
    width: i32,
    height: i32,
    x_min: i32,
    x_max: i32,
    y_min: i32,
    y_max: i32,
) {
    me_ctx.width = width;
    me_ctx.height = height;
    me_ctx.mb_size = mb_size;
    me_ctx.search_param = search_param;
    me_ctx.get_cost = ff_me_cmp_sad;
    me_ctx.x_min = x_min;
    me_ctx.x_max = x_max;
    me_ctx.y_min = y_min;
    me_ctx.y_max = y_max;
}

/// `ff_me_cmp_sad` — SAD between the `mb_size x mb_size` block at
/// `(x_mb, y_mb)` in `data_cur` and the block at `(x_mv, y_mv)` in
/// `data_ref`.
pub fn ff_me_cmp_sad(
    me_ctx: &AVMotionEstContext,
    x_mb: i32,
    y_mb: i32,
    x_mv: i32,
    y_mv: i32,
) -> u64 {
    let linesize_ref = me_ctx.linesize_ref;
    let linesize_cur = me_ctx.linesize_cur;
    let mut sad: u64 = 0;

    // C advances the pointers first:
    //   data_ref += y_mv * linesize_ref;
    //   data_cur += y_mb * linesize_cur;
    // then indexes data_ref[x_mv + i + j * linesize_ref] (resp. cur), so the
    // absolute index from the plane base is the sum below.
    for j in 0..me_ctx.mb_size {
        for i in 0..me_ctx.mb_size {
            let ref_idx = y_mv
                .wrapping_mul(linesize_ref)
                .wrapping_add(x_mv)
                .wrapping_add(i)
                .wrapping_add(j.wrapping_mul(linesize_ref));
            let cur_idx = y_mb
                .wrapping_mul(linesize_cur)
                .wrapping_add(x_mb)
                .wrapping_add(i)
                .wrapping_add(j.wrapping_mul(linesize_cur));
            let a = me_ctx.data_ref[ref_idx as usize];
            let b = me_ctx.data_cur[cur_idx as usize];
            sad = sad.wrapping_add(ffabs(i32::from(a) - i32::from(b)) as u64);
        }
    }

    sad
}

/// `ff_me_search_esa` — exhaustive search over the clipped window.
/// `mv` is only written on strict improvement; it keeps the caller's seed
/// when nothing beats the initial cost.
pub fn ff_me_search_esa(
    me_ctx: &AVMotionEstContext,
    x_mb: i32,
    y_mb: i32,
    mv: &mut [i32; 2],
) -> u64 {
    let x_min = ffmax(me_ctx.x_min, x_mb.wrapping_sub(me_ctx.search_param));
    let y_min = ffmax(me_ctx.y_min, y_mb.wrapping_sub(me_ctx.search_param));
    let x_max = ffmin(x_mb.wrapping_add(me_ctx.search_param), me_ctx.x_max);
    let y_max = ffmin(y_mb.wrapping_add(me_ctx.search_param), me_ctx.y_max);

    let mut cost_min = (me_ctx.get_cost)(me_ctx, x_mb, y_mb, x_mb, y_mb);
    if cost_min == 0 {
        return cost_min;
    }

    for y in y_min..=y_max {
        for x in x_min..=x_max {
            cost_mv!(me_ctx, x_mb, y_mb, x, y, cost_min, mv);
        }
    }

    cost_min
}

/// `ff_me_search_tss` — three-step search (8-neighbour square ring,
/// step halved every pass).
pub fn ff_me_search_tss(
    me_ctx: &AVMotionEstContext,
    x_mb: i32,
    y_mb: i32,
    mv: &mut [i32; 2],
) -> u64 {
    let x_min = ffmax(me_ctx.x_min, x_mb.wrapping_sub(me_ctx.search_param));
    let y_min = ffmax(me_ctx.y_min, y_mb.wrapping_sub(me_ctx.search_param));
    let x_max = ffmin(x_mb.wrapping_add(me_ctx.search_param), me_ctx.x_max);
    let y_max = ffmin(y_mb.wrapping_add(me_ctx.search_param), me_ctx.y_max);
    let mut step = rounded_div(me_ctx.search_param, 2);

    mv[0] = x_mb;
    mv[1] = y_mb;

    let mut cost_min = (me_ctx.get_cost)(me_ctx, x_mb, y_mb, x_mb, y_mb);
    if cost_min == 0 {
        return cost_min;
    }

    loop {
        let x = mv[0];
        let y = mv[1];

        for i in 0..8 {
            let dx = i32::from(SQR1[i][0]).wrapping_mul(step);
            let dy = i32::from(SQR1[i][1]).wrapping_mul(step);
            cost_p_mv!(
                me_ctx, x_mb, y_mb,
                x.wrapping_add(dx), y.wrapping_add(dy),
                cost_min, mv, x_min, x_max, y_min, y_max
            );
        }

        step >>= 1;
        if step <= 0 {
            break;
        }
    }

    cost_min
}

/// `ff_me_search_tdls` — two-step diagonal search (4-neighbour diamond,
/// step halved only when a pass finds no improvement).
pub fn ff_me_search_tdls(
    me_ctx: &AVMotionEstContext,
    x_mb: i32,
    y_mb: i32,
    mv: &mut [i32; 2],
) -> u64 {
    let x_min = ffmax(me_ctx.x_min, x_mb.wrapping_sub(me_ctx.search_param));
    let y_min = ffmax(me_ctx.y_min, y_mb.wrapping_sub(me_ctx.search_param));
    let x_max = ffmin(x_mb.wrapping_add(me_ctx.search_param), me_ctx.x_max);
    let y_max = ffmin(y_mb.wrapping_add(me_ctx.search_param), me_ctx.y_max);
    let mut step = rounded_div(me_ctx.search_param, 2);

    mv[0] = x_mb;
    mv[1] = y_mb;

    let mut cost_min = (me_ctx.get_cost)(me_ctx, x_mb, y_mb, x_mb, y_mb);
    if cost_min == 0 {
        return cost_min;
    }

    loop {
        let x = mv[0];
        let y = mv[1];

        for i in 0..4 {
            let dx = i32::from(DIA1[i][0]).wrapping_mul(step);
            let dy = i32::from(DIA1[i][1]).wrapping_mul(step);
            cost_p_mv!(
                me_ctx, x_mb, y_mb,
                x.wrapping_add(dx), y.wrapping_add(dy),
                cost_min, mv, x_min, x_max, y_min, y_max
            );
        }

        if x == mv[0] && y == mv[1] {
            step >>= 1;
        }
        if step <= 0 {
            break;
        }
    }

    cost_min
}

/// `ff_me_search_ntss` — new three-step search: TSS plus a first-step
/// unit-neighbour refinement with two early-exit paths.
pub fn ff_me_search_ntss(
    me_ctx: &AVMotionEstContext,
    x_mb: i32,
    y_mb: i32,
    mv: &mut [i32; 2],
) -> u64 {
    let x_min = ffmax(me_ctx.x_min, x_mb.wrapping_sub(me_ctx.search_param));
    let y_min = ffmax(me_ctx.y_min, y_mb.wrapping_sub(me_ctx.search_param));
    let x_max = ffmin(x_mb.wrapping_add(me_ctx.search_param), me_ctx.x_max);
    let y_max = ffmin(y_mb.wrapping_add(me_ctx.search_param), me_ctx.y_max);
    let mut step = rounded_div(me_ctx.search_param, 2);
    let mut first_step = true;

    mv[0] = x_mb;
    mv[1] = y_mb;

    let mut cost_min = (me_ctx.get_cost)(me_ctx, x_mb, y_mb, x_mb, y_mb);
    if cost_min == 0 {
        return cost_min;
    }

    loop {
        let x = mv[0];
        let y = mv[1];

        for i in 0..8 {
            let dx = i32::from(SQR1[i][0]).wrapping_mul(step);
            let dy = i32::from(SQR1[i][1]).wrapping_mul(step);
            cost_p_mv!(
                me_ctx, x_mb, y_mb,
                x.wrapping_add(dx), y.wrapping_add(dy),
                cost_min, mv, x_min, x_max, y_min, y_max
            );
        }

        /* addition to TSS in NTSS */
        if first_step {
            for i in 0..8 {
                let dx = i32::from(SQR1[i][0]);
                let dy = i32::from(SQR1[i][1]);
                cost_p_mv!(
                    me_ctx, x_mb, y_mb,
                    x.wrapping_add(dx), y.wrapping_add(dy),
                    cost_min, mv, x_min, x_max, y_min, y_max
                );
            }

            if x == mv[0] && y == mv[1] {
                return cost_min;
            }

            if ffabs(x.wrapping_sub(mv[0])) <= 1 && ffabs(y.wrapping_sub(mv[1])) <= 1 {
                let x = mv[0];
                let y = mv[1];
                for i in 0..8 {
                    let dx = i32::from(SQR1[i][0]);
                    let dy = i32::from(SQR1[i][1]);
                    cost_p_mv!(
                        me_ctx, x_mb, y_mb,
                        x.wrapping_add(dx), y.wrapping_add(dy),
                        cost_min, mv, x_min, x_max, y_min, y_max
                    );
                }
                return cost_min;
            }

            first_step = false;
        }

        step >>= 1;
        if step <= 0 {
            break;
        }
    }

    cost_min
}

/// `ff_me_search_fss` — four-step search (fixed step 2, halved only on a
/// no-improvement pass).
pub fn ff_me_search_fss(
    me_ctx: &AVMotionEstContext,
    x_mb: i32,
    y_mb: i32,
    mv: &mut [i32; 2],
) -> u64 {
    let x_min = ffmax(me_ctx.x_min, x_mb.wrapping_sub(me_ctx.search_param));
    let y_min = ffmax(me_ctx.y_min, y_mb.wrapping_sub(me_ctx.search_param));
    let x_max = ffmin(x_mb.wrapping_add(me_ctx.search_param), me_ctx.x_max);
    let y_max = ffmin(y_mb.wrapping_add(me_ctx.search_param), me_ctx.y_max);
    let mut step = 2;

    mv[0] = x_mb;
    mv[1] = y_mb;

    let mut cost_min = (me_ctx.get_cost)(me_ctx, x_mb, y_mb, x_mb, y_mb);
    if cost_min == 0 {
        return cost_min;
    }

    loop {
        let x = mv[0];
        let y = mv[1];

        for i in 0..8 {
            let dx = i32::from(SQR1[i][0]).wrapping_mul(step);
            let dy = i32::from(SQR1[i][1]).wrapping_mul(step);
            cost_p_mv!(
                me_ctx, x_mb, y_mb,
                x.wrapping_add(dx), y.wrapping_add(dy),
                cost_min, mv, x_min, x_max, y_min, y_max
            );
        }

        if x == mv[0] && y == mv[1] {
            step >>= 1;
        }
        if step <= 0 {
            break;
        }
    }

    cost_min
}

/// `ff_me_search_ds` — diamond search (`dia2` ring until no improvement,
/// then a `dia1` refinement).
pub fn ff_me_search_ds(
    me_ctx: &AVMotionEstContext,
    x_mb: i32,
    y_mb: i32,
    mv: &mut [i32; 2],
) -> u64 {
    let x_min = ffmax(me_ctx.x_min, x_mb.wrapping_sub(me_ctx.search_param));
    let y_min = ffmax(me_ctx.y_min, y_mb.wrapping_sub(me_ctx.search_param));
    let x_max = ffmin(x_mb.wrapping_add(me_ctx.search_param), me_ctx.x_max);
    let y_max = ffmin(y_mb.wrapping_add(me_ctx.search_param), me_ctx.y_max);

    let mut cost_min = (me_ctx.get_cost)(me_ctx, x_mb, y_mb, x_mb, y_mb);
    if cost_min == 0 {
        return cost_min;
    }

    // C sets x = x_mb; y = y_mb; dir_x = dir_y = 0 here; all four are dead
    // stores (x/y are overwritten at the top of the do-while, dir_* are
    // unused in the compiled #if 1 branch).
    let mut x: i32;
    let mut y: i32;

    loop {
        x = mv[0];
        y = mv[1];

        for i in 0..8 {
            let dx = i32::from(DIA2[i][0]);
            let dy = i32::from(DIA2[i][1]);
            cost_p_mv!(
                me_ctx, x_mb, y_mb,
                x.wrapping_add(dx), y.wrapping_add(dy),
                cost_min, mv, x_min, x_max, y_min, y_max
            );
        }

        if x == mv[0] && y == mv[1] {
            break;
        }
    }

    for i in 0..4 {
        let dx = i32::from(DIA1[i][0]);
        let dy = i32::from(DIA1[i][1]);
        cost_p_mv!(
            me_ctx, x_mb, y_mb,
            x.wrapping_add(dx), y.wrapping_add(dy),
            cost_min, mv, x_min, x_max, y_min, y_max
        );
    }

    cost_min
}

/// `ff_me_search_hexbs` — hexagon-based search (`hex2` ring until no
/// improvement, then a `dia1` refinement).
pub fn ff_me_search_hexbs(
    me_ctx: &AVMotionEstContext,
    x_mb: i32,
    y_mb: i32,
    mv: &mut [i32; 2],
) -> u64 {
    let x_min = ffmax(me_ctx.x_min, x_mb.wrapping_sub(me_ctx.search_param));
    let y_min = ffmax(me_ctx.y_min, y_mb.wrapping_sub(me_ctx.search_param));
    let x_max = ffmin(x_mb.wrapping_add(me_ctx.search_param), me_ctx.x_max);
    let y_max = ffmin(y_mb.wrapping_add(me_ctx.search_param), me_ctx.y_max);

    let mut cost_min = (me_ctx.get_cost)(me_ctx, x_mb, y_mb, x_mb, y_mb);
    if cost_min == 0 {
        return cost_min;
    }

    let mut x: i32;
    let mut y: i32;

    loop {
        x = mv[0];
        y = mv[1];

        for i in 0..6 {
            let dx = i32::from(HEX2[i][0]);
            let dy = i32::from(HEX2[i][1]);
            cost_p_mv!(
                me_ctx, x_mb, y_mb,
                x.wrapping_add(dx), y.wrapping_add(dy),
                cost_min, mv, x_min, x_max, y_min, y_max
            );
        }

        if x == mv[0] && y == mv[1] {
            break;
        }
    }

    for i in 0..4 {
        let dx = i32::from(DIA1[i][0]);
        let dy = i32::from(DIA1[i][1]);
        cost_p_mv!(
            me_ctx, x_mb, y_mb,
            x.wrapping_add(dx), y.wrapping_add(dy),
            cost_min, mv, x_min, x_max, y_min, y_max
        );
    }

    cost_min
}

/// `ff_me_search_epzs` — enhanced predictive zonal search: median
/// predictor, both predictor sets, then a `dia1` zonal refinement.
/// `cost_min` starts at `u64::MAX`; the caller's `mv` seed is read by the
/// first refinement pass.
pub fn ff_me_search_epzs(
    me_ctx: &AVMotionEstContext,
    x_mb: i32,
    y_mb: i32,
    mv: &mut [i32; 2],
) -> u64 {
    let x_min = ffmax(me_ctx.x_min, x_mb.wrapping_sub(me_ctx.search_param));
    let y_min = ffmax(me_ctx.y_min, y_mb.wrapping_sub(me_ctx.search_param));
    let x_max = ffmin(x_mb.wrapping_add(me_ctx.search_param), me_ctx.x_max);
    let y_max = ffmin(y_mb.wrapping_add(me_ctx.search_param), me_ctx.y_max);

    let preds = &me_ctx.preds;
    let mut cost_min = u64::MAX;

    cost_p_mv!(
        me_ctx, x_mb, y_mb,
        x_mb.wrapping_add(me_ctx.pred_x), y_mb.wrapping_add(me_ctx.pred_y),
        cost_min, mv, x_min, x_max, y_min, y_max
    );

    for i in 0..preds[0].nb {
        let px = x_mb.wrapping_add(preds[0].mvs[i as usize][0]);
        let py = y_mb.wrapping_add(preds[0].mvs[i as usize][1]);
        cost_p_mv!(
            me_ctx, x_mb, y_mb, px, py,
            cost_min, mv, x_min, x_max, y_min, y_max
        );
    }

    for i in 0..preds[1].nb {
        let px = x_mb.wrapping_add(preds[1].mvs[i as usize][0]);
        let py = y_mb.wrapping_add(preds[1].mvs[i as usize][1]);
        cost_p_mv!(
            me_ctx, x_mb, y_mb, px, py,
            cost_min, mv, x_min, x_max, y_min, y_max
        );
    }

    let mut x: i32;
    let mut y: i32;

    loop {
        x = mv[0];
        y = mv[1];

        for i in 0..4 {
            let dx = i32::from(DIA1[i][0]);
            let dy = i32::from(DIA1[i][1]);
            cost_p_mv!(
                me_ctx, x_mb, y_mb,
                x.wrapping_add(dx), y.wrapping_add(dy),
                cost_min, mv, x_min, x_max, y_min, y_max
            );
        }

        if x == mv[0] && y == mv[1] {
            break;
        }
    }

    cost_min
}

/// `ff_me_search_umh` — unsymmetrical multi-hexagon search: predictor
/// scan, unsymmetrical cross, uneven multi-hexagon grid, `hex4` ring,
/// extended hexagon (`hex2`) and a final `dia1` refinement.
pub fn ff_me_search_umh(
    me_ctx: &AVMotionEstContext,
    x_mb: i32,
    y_mb: i32,
    mv: &mut [i32; 2],
) -> u64 {
    let x_min = ffmax(me_ctx.x_min, x_mb.wrapping_sub(me_ctx.search_param));
    let y_min = ffmax(me_ctx.y_min, y_mb.wrapping_sub(me_ctx.search_param));
    let x_max = ffmin(x_mb.wrapping_add(me_ctx.search_param), me_ctx.x_max);
    let y_max = ffmin(y_mb.wrapping_add(me_ctx.search_param), me_ctx.y_max);

    let pred = &me_ctx.preds[0];
    let mut cost_min = u64::MAX;

    cost_p_mv!(
        me_ctx, x_mb, y_mb,
        x_mb.wrapping_add(me_ctx.pred_x), y_mb.wrapping_add(me_ctx.pred_y),
        cost_min, mv, x_min, x_max, y_min, y_max
    );

    for i in 0..pred.nb {
        let px = x_mb.wrapping_add(pred.mvs[i as usize][0]);
        let py = y_mb.wrapping_add(pred.mvs[i as usize][1]);
        cost_p_mv!(
            me_ctx, x_mb, y_mb, px, py,
            cost_min, mv, x_min, x_max, y_min, y_max
        );
    }

    // Unsymmetrical-cross Search
    let mut x = mv[0];
    let mut y = mv[1];
    let mut d = 1;
    while d <= me_ctx.search_param {
        cost_p_mv!(
            me_ctx, x_mb, y_mb,
            x.wrapping_sub(d), y,
            cost_min, mv, x_min, x_max, y_min, y_max
        );
        cost_p_mv!(
            me_ctx, x_mb, y_mb,
            x.wrapping_add(d), y,
            cost_min, mv, x_min, x_max, y_min, y_max
        );
        if d <= me_ctx.search_param / 2 {
            cost_p_mv!(
                me_ctx, x_mb, y_mb,
                x, y.wrapping_sub(d),
                cost_min, mv, x_min, x_max, y_min, y_max
            );
            cost_p_mv!(
                me_ctx, x_mb, y_mb,
                x, y.wrapping_add(d),
                cost_min, mv, x_min, x_max, y_min, y_max
            );
        }
        d = d.wrapping_add(2);
    }

    // Uneven Multi-Hexagon-Grid Search
    let end_x = ffmin(mv[0].wrapping_add(2), x_max);
    let end_y = ffmin(mv[1].wrapping_add(2), y_max);
    let mut yy = ffmax(y_min, mv[1].wrapping_sub(2));
    while yy <= end_y {
        let mut xx = ffmax(x_min, mv[0].wrapping_sub(2));
        while xx <= end_x {
            cost_p_mv!(
                me_ctx, x_mb, y_mb, xx, yy,
                cost_min, mv, x_min, x_max, y_min, y_max
            );
            xx = xx.wrapping_add(1);
        }
        yy = yy.wrapping_add(1);
    }

    x = mv[0];
    y = mv[1];
    let mut d = 1;
    while d <= me_ctx.search_param / 4 {
        for i in 1..16 {
            let dx = i32::from(HEX4[i][0]).wrapping_mul(d);
            let dy = i32::from(HEX4[i][1]).wrapping_mul(d);
            cost_p_mv!(
                me_ctx, x_mb, y_mb,
                x.wrapping_add(dx), y.wrapping_add(dy),
                cost_min, mv, x_min, x_max, y_min, y_max
            );
        }
        d = d.wrapping_add(1);
    }

    // Extended Hexagon-based Search
    loop {
        x = mv[0];
        y = mv[1];

        for i in 0..6 {
            let dx = i32::from(HEX2[i][0]);
            let dy = i32::from(HEX2[i][1]);
            cost_p_mv!(
                me_ctx, x_mb, y_mb,
                x.wrapping_add(dx), y.wrapping_add(dy),
                cost_min, mv, x_min, x_max, y_min, y_max
            );
        }

        if x == mv[0] && y == mv[1] {
            break;
        }
    }

    for i in 0..4 {
        let dx = i32::from(DIA1[i][0]);
        let dy = i32::from(DIA1[i][1]);
        cost_p_mv!(
            me_ctx, x_mb, y_mb,
            x.wrapping_add(dx), y.wrapping_add(dy),
            cost_min, mv, x_min, x_max, y_min, y_max
        );
    }

    cost_min
}
