//! VP9 probability adaptation.
//!
//! Clean-room 1:1 Rust port of FFmpeg release/9.1 `libavcodec/vp9prob.c`:
//! the static `adapt_prob()` helper and the public `ff_vp9_adapt_probs()`
//! driver that adapts the VP9 frame-context probability model from the
//! symbol counts collected while decoding a frame.
//!
//! The data structures (`ProbContext`, the per-tile `counts`, and the
//! `VP9Context` subset) mirror `libavcodec/vp9dec.h` / `vp9shared.h` /
//! `vp9.h` field-for-field; only the members reached by `vp9prob.c` are
//! modelled. `vp9.rs` keeps an inline copy of this logic for its decoder;
//! this module is the standalone, literal port.
//!
//! ## Bit-exactness notes
//!
//! * `FASTDIV(a, b)` is *not* `a / b`: upstream `libavcodec/mathops.h`
//!   defines it as `((uint32_t)(((uint64_t)a * ff_inverse[b]) >> 32))`
//!   with the `ff_inverse[257]` table from `libavcodec/mathtables.c`.
//!   [`fastdiv`] reproduces the table and the formula verbatim.
//! * All arithmetic is C `unsigned` (wrapping) semantics: `ct = ct0 + ct1`,
//!   the count sums, `(p2 - p1) * update_factor + 128`, etc. Rust's
//!   `wrapping_*` operators are used wherever C wraps.
//! * `p2 = ((((int64_t)ct0) << 8) + (ct >> 1)) / ct` is computed in `i64`
//!   and then truncated to `u32` (C assignment to `unsigned`), and
//!   `av_clip` receives it through the implementation-defined `u32 -> i32`
//!   conversion (gcc wraps). Both steps are reproduced exactly, so
//!   adversarial counts that overflow `u32` behave identically.
//! * `framectxid` indexes `prob_ctx[4]`; the bitstream only encodes 2 bits
//!   (0..=3). Callers must uphold that precondition (C would be UB).
//! * `td` must contain at least one tile (`td[0]` is read); C would be UB
//!   otherwise.

// Numeric literals mirror the C source verbatim (literal port).
#![allow(clippy::unreadable_literal)]
// The C implementation intentionally mixes signed/unsigned conversions and
// wrapping arithmetic; every cast below reproduces those exact semantics.
#![allow(clippy::cast_possible_truncation)]
#![allow(clippy::cast_sign_loss)]
#![allow(clippy::cast_possible_wrap)]
#![allow(clippy::cast_lossless)]
#![allow(clippy::cast_precision_loss)]
#![allow(clippy::doc_markdown)]
#![allow(clippy::missing_panics_doc)]
#![allow(clippy::must_use_candidate)]
#![allow(clippy::missing_const_for_fn)]
#![allow(clippy::needless_range_loop)]
#![allow(clippy::similar_names)]
#![allow(clippy::many_single_char_names)]
// `ff_vp9_adapt_probs` is a literal port of the ~300-line C function.
#![allow(clippy::too_many_lines)]

// ============================================================================
// Constants (vp9.h, vp9shared.h)
// ============================================================================

/// `enum TxfmMode` (vp9.h).
pub const TX_4X4: usize = 0;
pub const TX_8X8: usize = 1;
pub const TX_16X16: usize = 2;
pub const TX_32X32: usize = 3;
pub const TX_SWITCHABLE: usize = 4;

/// `enum FilterMode` (vp9.h).
pub const FILTER_8TAP_SMOOTH: usize = 0;
pub const FILTER_8TAP_REGULAR: usize = 1;
pub const FILTER_8TAP_SHARP: usize = 2;
pub const FILTER_BILINEAR: usize = 3;
pub const FILTER_SWITCHABLE: usize = 4;

/// `enum CompPredMode` (vp9shared.h).
pub const PRED_SINGLEREF: usize = 0;
pub const PRED_COMPREF: usize = 1;
pub const PRED_SWITCHABLE: usize = 2;

/// `enum IntraPredMode` (vp9.h) — only the modes `vp9prob.c` indexes.
pub const VERT_PRED: usize = 0;
pub const HOR_PRED: usize = 1;
pub const DC_PRED: usize = 2;
pub const DIAG_DOWN_LEFT_PRED: usize = 3;
pub const DIAG_DOWN_RIGHT_PRED: usize = 4;
pub const VERT_RIGHT_PRED: usize = 5;
pub const HOR_DOWN_PRED: usize = 6;
pub const VERT_LEFT_PRED: usize = 7;
pub const HOR_UP_PRED: usize = 8;
pub const TM_VP8_PRED: usize = 9;

// ============================================================================
// FASTDIV (libavcodec/mathops.h + libavcodec/mathtables.c)
// ============================================================================

/// `ff_inverse[257]` from `libavcodec/mathtables.c` (release/9.1), verbatim.
///
/// `ff_inverse[b] = ceil(2^32 / b)` for `b >= 2` (and `0xFFFFFFFF` for
/// `b == 1`); used by the `FASTDIV` macro in `libavcodec/mathops.h`.
pub static FF_INVERSE: [u32; 257] = [
    0u32, 4294967295u32, 2147483648u32, 1431655766u32, 1073741824u32, 858993460u32, 715827883u32, 613566757u32,
    536870912u32, 477218589u32, 429496730u32, 390451573u32, 357913942u32, 330382100u32, 306783379u32, 286331154u32,
    268435456u32, 252645136u32, 238609295u32, 226050911u32, 214748365u32, 204522253u32, 195225787u32, 186737709u32,
    178956971u32, 171798692u32, 165191050u32, 159072863u32, 153391690u32, 148102321u32, 143165577u32, 138547333u32,
    134217728u32, 130150525u32, 126322568u32, 122713352u32, 119304648u32, 116080198u32, 113025456u32, 110127367u32,
    107374183u32, 104755300u32, 102261127u32, 99882961u32, 97612894u32, 95443718u32, 93368855u32, 91382283u32,
    89478486u32, 87652394u32, 85899346u32, 84215046u32, 82595525u32, 81037119u32, 79536432u32, 78090315u32,
    76695845u32, 75350304u32, 74051161u32, 72796056u32, 71582789u32, 70409300u32, 69273667u32, 68174085u32,
    67108864u32, 66076420u32, 65075263u32, 64103990u32, 63161284u32, 62245903u32, 61356676u32, 60492498u32,
    59652324u32, 58835169u32, 58040099u32, 57266231u32, 56512728u32, 55778797u32, 55063684u32, 54366675u32,
    53687092u32, 53024288u32, 52377650u32, 51746594u32, 51130564u32, 50529028u32, 49941481u32, 49367441u32,
    48806447u32, 48258060u32, 47721859u32, 47197443u32, 46684428u32, 46182445u32, 45691142u32, 45210183u32,
    44739243u32, 44278014u32, 43826197u32, 43383509u32, 42949673u32, 42524429u32, 42107523u32, 41698712u32,
    41297763u32, 40904451u32, 40518560u32, 40139882u32, 39768216u32, 39403370u32, 39045158u32, 38693400u32,
    38347923u32, 38008561u32, 37675152u32, 37347542u32, 37025581u32, 36709123u32, 36398028u32, 36092163u32,
    35791395u32, 35495598u32, 35204650u32, 34918434u32, 34636834u32, 34359739u32, 34087043u32, 33818641u32,
    33554432u32, 33294321u32, 33038210u32, 32786010u32, 32537632u32, 32292988u32, 32051995u32, 31814573u32,
    31580642u32, 31350127u32, 31122952u32, 30899046u32, 30678338u32, 30460761u32, 30246249u32, 30034737u32,
    29826162u32, 29620465u32, 29417585u32, 29217465u32, 29020050u32, 28825284u32, 28633116u32, 28443493u32,
    28256364u32, 28071682u32, 27889399u32, 27709467u32, 27531842u32, 27356480u32, 27183338u32, 27012373u32,
    26843546u32, 26676816u32, 26512144u32, 26349493u32, 26188825u32, 26030105u32, 25873297u32, 25718368u32,
    25565282u32, 25414008u32, 25264514u32, 25116768u32, 24970741u32, 24826401u32, 24683721u32, 24542671u32,
    24403224u32, 24265352u32, 24129030u32, 23994231u32, 23860930u32, 23729102u32, 23598722u32, 23469767u32,
    23342214u32, 23216040u32, 23091223u32, 22967740u32, 22845571u32, 22724695u32, 22605092u32, 22486740u32,
    22369622u32, 22253717u32, 22139007u32, 22025474u32, 21913099u32, 21801865u32, 21691755u32, 21582751u32,
    21474837u32, 21367997u32, 21262215u32, 21157475u32, 21053762u32, 20951060u32, 20849356u32, 20748635u32,
    20648882u32, 20550083u32, 20452226u32, 20355296u32, 20259280u32, 20164166u32, 20069941u32, 19976593u32,
    19884108u32, 19792477u32, 19701685u32, 19611723u32, 19522579u32, 19434242u32, 19346700u32, 19259944u32,
    19173962u32, 19088744u32, 19004281u32, 18920561u32, 18837576u32, 18755316u32, 18673771u32, 18592933u32,
    18512791u32, 18433337u32, 18354562u32, 18276457u32, 18199014u32, 18122225u32, 18046082u32, 17970575u32,
    17895698u32, 17821442u32, 17747799u32, 17674763u32, 17602325u32, 17530479u32, 17459217u32, 17388532u32,
    17318417u32, 17248865u32, 17179870u32, 17111424u32, 17043522u32, 16976156u32, 16909321u32, 16843010u32,
    16777216u32,
];

/// `FASTDIV(a, b)` from `libavcodec/mathops.h`:
/// `((uint32_t)(((uint64_t)a * ff_inverse[b]) >> 32))`.
///
/// Not equivalent to `a / b` for all inputs; this is the literal macro.
/// `b` must be `<= 256` (C would read out of bounds otherwise).
#[must_use]
pub fn fastdiv(a: u32, b: u32) -> u32 {
    (((a as u64) * (FF_INVERSE[b as usize] as u64)) >> 32) as u32
}

// ============================================================================
// adapt_prob (vp9prob.c)
// ============================================================================

/// `adapt_prob()` (vp9prob.c), the static `av_always_inline` helper.
///
/// Adapts one probability byte `p` from the counts `ct0`/`ct1`:
///
/// ```c
/// unsigned ct = ct0 + ct1, p2, p1;
/// if (!ct) return;
/// update_factor = FASTDIV(update_factor * FFMIN(ct, max_count), max_count);
/// p1 = *p;
/// p2 = ((((int64_t) ct0) << 8) + (ct >> 1)) / ct;
/// p2 = av_clip(p2, 1, 255);
/// *p = p1 + (((p2 - p1) * update_factor + 128) >> 8);
/// ```
///
/// All arithmetic is C `unsigned` (wrapping) semantics; see the module
/// docs for the `u32 -> i32` conversion details.
pub fn adapt_prob(p: &mut u8, ct0: u32, ct1: u32, max_count: u32, update_factor: u32) {
    let ct = ct0.wrapping_add(ct1);
    if ct == 0 {
        return;
    }

    // update_factor = FASTDIV(update_factor * FFMIN(ct, max_count), max_count);
    let update_factor = fastdiv(update_factor.wrapping_mul(ct.min(max_count)), max_count);

    let p1 = u32::from(*p);
    // p2 = ((((int64_t) ct0) << 8) + (ct >> 1)) / ct;  (int64 -> unsigned truncation)
    let p2 = ((((ct0 as i64) << 8) + i64::from(ct >> 1)) / i64::from(ct)) as u32;
    // p2 = av_clip(p2, 1, 255);  (u32 -> i32 conversion wraps, like gcc)
    let p2 = (p2 as i32).clamp(1, 255) as u32;

    // *p = p1 + (((p2 - p1) * update_factor + 128) >> 8);
    let d = p2.wrapping_sub(p1);
    let t = d.wrapping_mul(update_factor).wrapping_add(128);
    *p = p1.wrapping_add(t >> 8) as u8;
}

// ============================================================================
// Data structures (vp9dec.h, vp9shared.h)
// ============================================================================

/// Per-component motion vector probability model: the anonymous
/// `struct { ... } mv_comp[2]` member of `ProbContext` (vp9dec.h).
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub struct MvProb {
    pub sign: u8,
    pub classes: [u8; 10],
    pub class0: u8,
    pub bits: [u8; 10],
    pub class0_fp: [[u8; 3]; 2],
    pub fp: [u8; 3],
    pub class0_hp: u8,
    pub hp: u8,
}

/// `ProbContext` from vp9dec.h, field-for-field.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub struct ProbContext {
    pub y_mode: [[u8; 9]; 4],
    pub uv_mode: [[u8; 9]; 10],
    pub filter: [[u8; 2]; 4],
    pub mv_mode: [[u8; 3]; 7],
    pub intra: [u8; 4],
    pub comp: [u8; 5],
    pub single_ref: [[u8; 2]; 5],
    pub comp_ref: [u8; 5],
    pub tx32p: [[u8; 3]; 2],
    pub tx16p: [[u8; 2]; 2],
    pub tx8p: [u8; 2],
    pub skip: [u8; 3],
    pub mv_joint: [u8; 3],
    pub mv_comp: [MvProb; 2],
    pub partition: [[[u8; 3]; 4]; 4],
}

/// Per-component MV probability counts: the anonymous `struct { ... } mv_comp[2]`
/// member of `VP9TileData.counts` (vp9dec.h).
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub struct MvCompCounts {
    pub sign: [u32; 2],
    pub classes: [u32; 11],
    pub class0: [u32; 2],
    pub bits: [[u32; 2]; 10],
    pub class0_fp: [[u32; 4]; 2],
    pub fp: [u32; 4],
    pub class0_hp: [u32; 2],
    pub hp: [u32; 2],
}

/// `unsigned coef[4][2][2][6][6][3]` — coefficient symbol counts
/// (`VP9TileData.counts`, vp9dec.h).
pub type CoefCounts3 = [[[[[[u32; 3]; 6]; 6]; 2]; 2]; 4];

/// `unsigned eob[4][2][2][6][6][2]` — end-of-block symbol counts
/// (`VP9TileData.counts`, vp9dec.h).
pub type EobCounts2 = [[[[[[u32; 2]; 6]; 6]; 2]; 2]; 4];

/// `VP9TileData.counts` (vp9dec.h), field-for-field: the symbol counts
/// collected while decoding one tile, consumed by `ff_vp9_adapt_probs`.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub struct Counts {
    pub y_mode: [[u32; 10]; 4],
    pub uv_mode: [[u32; 10]; 10],
    pub filter: [[u32; 3]; 4],
    pub mv_mode: [[u32; 4]; 7],
    pub intra: [[u32; 2]; 4],
    pub comp: [[u32; 2]; 5],
    pub single_ref: [[[u32; 2]; 2]; 5],
    pub comp_ref: [[u32; 2]; 5],
    pub tx32p: [[u32; 4]; 2],
    pub tx16p: [[u32; 3]; 2],
    pub tx8p: [[u32; 2]; 2],
    pub skip: [[u32; 2]; 3],
    pub mv_joint: [u32; 4],
    pub mv_comp: [MvCompCounts; 2],
    pub partition: [[[u32; 4]; 4]; 4],
    pub coef: CoefCounts3,
    pub eob: EobCounts2,
}

/// `uint8_t coef[4][2][2][6][6][3]` — the coefficient probability array of
/// `VP9Context.prob_ctx[]` (vp9dec.h).
pub type CoefProbs3 = [[[[[[u8; 3]; 6]; 6]; 2]; 2]; 4];

/// `uint8_t coef[4][2][2][6][6][11]` — the coefficient probability array of
/// `VP9Context.prob` (vp9dec.h).
pub type CoefProbs11 = [[[[[[u8; 11]; 6]; 6]; 2]; 2]; 4];

/// `VP9Context.prob_ctx[]` element (vp9dec.h): the adapted probability
/// context for one `framectxid` plus its coefficient probabilities.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub struct ProbCtx {
    pub p: ProbContext,
    pub coef: CoefProbs3,
}

/// `VP9Context.prob` (vp9dec.h): the current frame's probability model.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub struct Prob {
    pub p: ProbContext,
    pub coef: CoefProbs11,
}

/// Subset of `VP9BitstreamHeader` (vp9shared.h): only the fields read by
/// `ff_vp9_adapt_probs`. Field types mirror the C declarations (`uint8_t`
/// for the byte flags, `enum` for the mode fields).
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub struct Vp9BitstreamHeader {
    pub keyframe: u8,
    pub intraonly: u8,
    pub highprecisionmvs: u8,
    pub filtermode: usize,
    pub txfmmode: usize,
    pub comppredmode: usize,
    pub framectxid: u8,
}

/// Subset of `VP9SharedContext` (vp9shared.h): only `h`, the frame header.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub struct Vp9SharedContext {
    pub h: Vp9BitstreamHeader,
}

/// Subset of `VP9TileData` (vp9dec.h): only `counts`, the symbol counts.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub struct Vp9TileData {
    pub counts: Counts,
}

/// Subset of `VP9Context` (vp9dec.h): only the members reached by
/// `ff_vp9_adapt_probs`. `td` mirrors the C `VP9TileData *td` (heap array;
/// must have at least one element).
#[derive(Clone, Default, PartialEq, Eq, Debug)]
pub struct Vp9Context {
    pub s: Vp9SharedContext,
    pub td: Vec<Vp9TileData>,
    pub last_keyframe: u8,
    pub prob_ctx: [ProbCtx; 4],
    pub prob: Prob,
}

// ============================================================================
// ff_vp9_adapt_probs (vp9prob.c)
// ============================================================================

/// `ff_vp9_adapt_probs()` (vp9prob.c): adapt the probability model of the
/// current frame context (`prob_ctx[framectxid]`) from the symbol counts
/// collected in tile 0.
///
/// Preconditions (C would be UB otherwise):
/// * `s.s.h.framectxid <= 3` (the bitstream encodes 2 bits).
/// * `s.td` has at least one element (`td[0]` is read).
pub fn ff_vp9_adapt_probs(s: &mut Vp9Context) {
    let cidx = s.s.h.framectxid as usize;
    let uf: u32 = if s.s.h.keyframe != 0 || s.s.h.intraonly != 0 || s.last_keyframe == 0 {
        112
    } else {
        128
    };

    // coefficients
    for i in 0..4 {
        for j in 0..2 {
            for k in 0..2 {
                for l in 0..6 {
                    for m in 0..6 {
                        if l == 0 && m >= 3 {
                            // dc only has 3 pt
                            break;
                        }
                        let pp = &mut s.prob_ctx[cidx].coef[i][j][k][l][m];
                        let e = &s.td[0].counts.eob[i][j][k][l][m];
                        let c = &s.td[0].counts.coef[i][j][k][l][m];

                        adapt_prob(&mut pp[0], e[0], e[1], 24, uf);
                        adapt_prob(&mut pp[1], c[0], c[1].wrapping_add(c[2]), 24, uf);
                        adapt_prob(&mut pp[2], c[1], c[2], 24, uf);
                    }
                }
            }
        }
    }

    let p = &mut s.prob_ctx[cidx].p;
    if s.s.h.keyframe != 0 || s.s.h.intraonly != 0 {
        p.skip = s.prob.p.skip;
        p.tx32p = s.prob.p.tx32p;
        p.tx16p = s.prob.p.tx16p;
        p.tx8p = s.prob.p.tx8p;
        return;
    }

    // skip flag
    for i in 0..3 {
        adapt_prob(
            &mut p.skip[i],
            s.td[0].counts.skip[i][0],
            s.td[0].counts.skip[i][1],
            20,
            128,
        );
    }

    // intra/inter flag
    for i in 0..4 {
        adapt_prob(
            &mut p.intra[i],
            s.td[0].counts.intra[i][0],
            s.td[0].counts.intra[i][1],
            20,
            128,
        );
    }

    // comppred flag
    if s.s.h.comppredmode == PRED_SWITCHABLE {
        for i in 0..5 {
            adapt_prob(
                &mut p.comp[i],
                s.td[0].counts.comp[i][0],
                s.td[0].counts.comp[i][1],
                20,
                128,
            );
        }
    }

    // reference frames
    if s.s.h.comppredmode != PRED_SINGLEREF {
        for i in 0..5 {
            adapt_prob(
                &mut p.comp_ref[i],
                s.td[0].counts.comp_ref[i][0],
                s.td[0].counts.comp_ref[i][1],
                20,
                128,
            );
        }
    }

    if s.s.h.comppredmode != PRED_COMPREF {
        for i in 0..5 {
            let pp = &mut p.single_ref[i];
            let c = &s.td[0].counts.single_ref[i];

            adapt_prob(&mut pp[0], c[0][0], c[0][1], 20, 128);
            adapt_prob(&mut pp[1], c[1][0], c[1][1], 20, 128);
        }
    }

    // block partitioning
    for i in 0..4 {
        for j in 0..4 {
            let pp = &mut p.partition[i][j];
            let c = &s.td[0].counts.partition[i][j];

            adapt_prob(
                &mut pp[0],
                c[0],
                c[1].wrapping_add(c[2]).wrapping_add(c[3]),
                20,
                128,
            );
            adapt_prob(&mut pp[1], c[1], c[2].wrapping_add(c[3]), 20, 128);
            adapt_prob(&mut pp[2], c[2], c[3], 20, 128);
        }
    }

    // tx size
    if s.s.h.txfmmode == TX_SWITCHABLE {
        for i in 0..2 {
            let c16 = &s.td[0].counts.tx16p[i];
            let c32 = &s.td[0].counts.tx32p[i];

            adapt_prob(
                &mut p.tx8p[i],
                s.td[0].counts.tx8p[i][0],
                s.td[0].counts.tx8p[i][1],
                20,
                128,
            );
            adapt_prob(&mut p.tx16p[i][0], c16[0], c16[1].wrapping_add(c16[2]), 20, 128);
            adapt_prob(&mut p.tx16p[i][1], c16[1], c16[2], 20, 128);
            adapt_prob(
                &mut p.tx32p[i][0],
                c32[0],
                c32[1].wrapping_add(c32[2]).wrapping_add(c32[3]),
                20,
                128,
            );
            adapt_prob(&mut p.tx32p[i][1], c32[1], c32[2].wrapping_add(c32[3]), 20, 128);
            adapt_prob(&mut p.tx32p[i][2], c32[2], c32[3], 20, 128);
        }
    }

    // interpolation filter
    if s.s.h.filtermode == FILTER_SWITCHABLE {
        for i in 0..4 {
            let pp = &mut p.filter[i];
            let c = &s.td[0].counts.filter[i];

            adapt_prob(&mut pp[0], c[0], c[1].wrapping_add(c[2]), 20, 128);
            adapt_prob(&mut pp[1], c[1], c[2], 20, 128);
        }
    }

    // inter modes
    for i in 0..7 {
        let pp = &mut p.mv_mode[i];
        let c = &s.td[0].counts.mv_mode[i];

        adapt_prob(
            &mut pp[0],
            c[2],
            c[1].wrapping_add(c[0]).wrapping_add(c[3]),
            20,
            128,
        );
        adapt_prob(&mut pp[1], c[0], c[1].wrapping_add(c[3]), 20, 128);
        adapt_prob(&mut pp[2], c[1], c[3], 20, 128);
    }

    // mv joints
    {
        let pp = &mut p.mv_joint;
        let c = &s.td[0].counts.mv_joint;

        adapt_prob(
            &mut pp[0],
            c[0],
            c[1].wrapping_add(c[2]).wrapping_add(c[3]),
            20,
            128,
        );
        adapt_prob(&mut pp[1], c[1], c[2].wrapping_add(c[3]), 20, 128);
        adapt_prob(&mut pp[2], c[2], c[3], 20, 128);
    }

    // mv components
    for i in 0..2 {
        adapt_prob(
            &mut p.mv_comp[i].sign,
            s.td[0].counts.mv_comp[i].sign[0],
            s.td[0].counts.mv_comp[i].sign[1],
            20,
            128,
        );

        let pp = &mut p.mv_comp[i].classes;
        let c = &s.td[0].counts.mv_comp[i].classes;
        let mut sum = c[1]
            .wrapping_add(c[2])
            .wrapping_add(c[3])
            .wrapping_add(c[4])
            .wrapping_add(c[5])
            .wrapping_add(c[6])
            .wrapping_add(c[7])
            .wrapping_add(c[8])
            .wrapping_add(c[9])
            .wrapping_add(c[10]);
        adapt_prob(&mut pp[0], c[0], sum, 20, 128);
        sum = sum.wrapping_sub(c[1]);
        adapt_prob(&mut pp[1], c[1], sum, 20, 128);
        sum = sum.wrapping_sub(c[2]).wrapping_sub(c[3]);
        adapt_prob(&mut pp[2], c[2].wrapping_add(c[3]), sum, 20, 128);
        adapt_prob(&mut pp[3], c[2], c[3], 20, 128);
        sum = sum.wrapping_sub(c[4]).wrapping_sub(c[5]);
        adapt_prob(&mut pp[4], c[4].wrapping_add(c[5]), sum, 20, 128);
        adapt_prob(&mut pp[5], c[4], c[5], 20, 128);
        sum = sum.wrapping_sub(c[6]);
        adapt_prob(&mut pp[6], c[6], sum, 20, 128);
        adapt_prob(
            &mut pp[7],
            c[7].wrapping_add(c[8]),
            c[9].wrapping_add(c[10]),
            20,
            128,
        );
        adapt_prob(&mut pp[8], c[7], c[8], 20, 128);
        adapt_prob(&mut pp[9], c[9], c[10], 20, 128);

        adapt_prob(
            &mut p.mv_comp[i].class0,
            s.td[0].counts.mv_comp[i].class0[0],
            s.td[0].counts.mv_comp[i].class0[1],
            20,
            128,
        );

        let pp = &mut p.mv_comp[i].bits;
        let c2 = &s.td[0].counts.mv_comp[i].bits;
        for j in 0..10 {
            adapt_prob(&mut pp[j], c2[j][0], c2[j][1], 20, 128);
        }

        for j in 0..2 {
            let pp = &mut p.mv_comp[i].class0_fp[j];
            let c = &s.td[0].counts.mv_comp[i].class0_fp[j];
            adapt_prob(
                &mut pp[0],
                c[0],
                c[1].wrapping_add(c[2]).wrapping_add(c[3]),
                20,
                128,
            );
            adapt_prob(&mut pp[1], c[1], c[2].wrapping_add(c[3]), 20, 128);
            adapt_prob(&mut pp[2], c[2], c[3], 20, 128);
        }

        let pp = &mut p.mv_comp[i].fp;
        let c = &s.td[0].counts.mv_comp[i].fp;
        adapt_prob(
            &mut pp[0],
            c[0],
            c[1].wrapping_add(c[2]).wrapping_add(c[3]),
            20,
            128,
        );
        adapt_prob(&mut pp[1], c[1], c[2].wrapping_add(c[3]), 20, 128);
        adapt_prob(&mut pp[2], c[2], c[3], 20, 128);

        if s.s.h.highprecisionmvs != 0 {
            adapt_prob(
                &mut p.mv_comp[i].class0_hp,
                s.td[0].counts.mv_comp[i].class0_hp[0],
                s.td[0].counts.mv_comp[i].class0_hp[1],
                20,
                128,
            );
            adapt_prob(
                &mut p.mv_comp[i].hp,
                s.td[0].counts.mv_comp[i].hp[0],
                s.td[0].counts.mv_comp[i].hp[1],
                20,
                128,
            );
        }
    }

    // y intra modes
    for i in 0..4 {
        let pp = &mut p.y_mode[i];
        let c = &s.td[0].counts.y_mode[i];
        let mut s2;

        let mut sum = c[0]
            .wrapping_add(c[1])
            .wrapping_add(c[3])
            .wrapping_add(c[4])
            .wrapping_add(c[5])
            .wrapping_add(c[6])
            .wrapping_add(c[7])
            .wrapping_add(c[8])
            .wrapping_add(c[9]);
        adapt_prob(&mut pp[0], c[DC_PRED], sum, 20, 128);
        sum = sum.wrapping_sub(c[TM_VP8_PRED]);
        adapt_prob(&mut pp[1], c[TM_VP8_PRED], sum, 20, 128);
        sum = sum.wrapping_sub(c[VERT_PRED]);
        adapt_prob(&mut pp[2], c[VERT_PRED], sum, 20, 128);
        s2 = c[HOR_PRED]
            .wrapping_add(c[DIAG_DOWN_RIGHT_PRED])
            .wrapping_add(c[VERT_RIGHT_PRED]);
        sum = sum.wrapping_sub(s2);
        adapt_prob(&mut pp[3], s2, sum, 20, 128);
        s2 = s2.wrapping_sub(c[HOR_PRED]);
        adapt_prob(&mut pp[4], c[HOR_PRED], s2, 20, 128);
        adapt_prob(
            &mut pp[5],
            c[DIAG_DOWN_RIGHT_PRED],
            c[VERT_RIGHT_PRED],
            20,
            128,
        );
        sum = sum.wrapping_sub(c[DIAG_DOWN_LEFT_PRED]);
        adapt_prob(&mut pp[6], c[DIAG_DOWN_LEFT_PRED], sum, 20, 128);
        sum = sum.wrapping_sub(c[VERT_LEFT_PRED]);
        adapt_prob(&mut pp[7], c[VERT_LEFT_PRED], sum, 20, 128);
        adapt_prob(&mut pp[8], c[HOR_DOWN_PRED], c[HOR_UP_PRED], 20, 128);
    }

    // uv intra modes
    for i in 0..10 {
        let pp = &mut p.uv_mode[i];
        let c = &s.td[0].counts.uv_mode[i];
        let mut s2;

        let mut sum = c[0]
            .wrapping_add(c[1])
            .wrapping_add(c[3])
            .wrapping_add(c[4])
            .wrapping_add(c[5])
            .wrapping_add(c[6])
            .wrapping_add(c[7])
            .wrapping_add(c[8])
            .wrapping_add(c[9]);
        adapt_prob(&mut pp[0], c[DC_PRED], sum, 20, 128);
        sum = sum.wrapping_sub(c[TM_VP8_PRED]);
        adapt_prob(&mut pp[1], c[TM_VP8_PRED], sum, 20, 128);
        sum = sum.wrapping_sub(c[VERT_PRED]);
        adapt_prob(&mut pp[2], c[VERT_PRED], sum, 20, 128);
        s2 = c[HOR_PRED]
            .wrapping_add(c[DIAG_DOWN_RIGHT_PRED])
            .wrapping_add(c[VERT_RIGHT_PRED]);
        sum = sum.wrapping_sub(s2);
        adapt_prob(&mut pp[3], s2, sum, 20, 128);
        s2 = s2.wrapping_sub(c[HOR_PRED]);
        adapt_prob(&mut pp[4], c[HOR_PRED], s2, 20, 128);
        adapt_prob(
            &mut pp[5],
            c[DIAG_DOWN_RIGHT_PRED],
            c[VERT_RIGHT_PRED],
            20,
            128,
        );
        sum = sum.wrapping_sub(c[DIAG_DOWN_LEFT_PRED]);
        adapt_prob(&mut pp[6], c[DIAG_DOWN_LEFT_PRED], sum, 20, 128);
        sum = sum.wrapping_sub(c[VERT_LEFT_PRED]);
        adapt_prob(&mut pp[7], c[VERT_LEFT_PRED], sum, 20, 128);
        adapt_prob(&mut pp[8], c[HOR_DOWN_PRED], c[HOR_UP_PRED], 20, 128);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Known-answer vectors for `adapt_prob`, cross-checked against the
    /// gcc-compiled release/9.1 C oracle (see tests/oracle_video_vp9prob.rs).
    #[test]
    fn adapt_prob_kat() {
        // ct == 0: no-op.
        let mut p = 128;
        adapt_prob(&mut p, 0, 0, 20, 128);
        assert_eq!(p, 128);
        // uf' = FASTDIV(128, 20) = 6, p2 = 256 -> 255: 128 + (127*6+128)>>8 = 131.
        let mut p = 128;
        adapt_prob(&mut p, 1, 0, 20, 128);
        assert_eq!(p, 131);
        // uf' = 6, p2 = 0 -> 1: 128 + (-127*6+128)>>8 = 128 - 3 = 125.
        let mut p = 128;
        adapt_prob(&mut p, 0, 1, 20, 128);
        assert_eq!(p, 125);
        // uf' = FASTDIV(256, 20) = 12, p2 = 128: delta 0.
        let mut p = 128;
        adapt_prob(&mut p, 1, 1, 20, 128);
        assert_eq!(p, 128);
        // mc = 24, uf = 112.
        let mut p = 0;
        adapt_prob(&mut p, 1, 1, 24, 112);
        assert_eq!(p, 5);
        let mut p = 128;
        adapt_prob(&mut p, 255, 255, 24, 112);
        assert_eq!(p, 128);
    }

    #[test]
    fn fastdiv_kat() {
        // In vp9prob.c's domain (b in {20, 24}, a <= 3072) FASTDIV == a / b.
        assert_eq!(fastdiv(0, 20), 0);
        assert_eq!(fastdiv(2560, 20), 128);
        assert_eq!(fastdiv(3072, 24), 128);
        // Outside that domain the multiply-shift macro is NOT plain division:
        // ff_inverse[1] = 0xFFFFFFFF, so FASTDIV(1, 1) = 0 and
        // FASTDIV(0xFFFFFFFF, 1) = 0xFFFFFFFE (gcc-compiled C oracle).
        assert_eq!(fastdiv(1, 1), 0);
        assert_eq!(fastdiv(0xffff_ffff, 1), 0xffff_fffe);
        assert_eq!(fastdiv(0xffff_ffff, 2), 0x7fff_ffff);
    }

    /// Keyframe/intraonly early return: the coefficient loop runs first,
    /// then only `skip`/`tx32p`/`tx16p`/`tx8p` are refreshed from
    /// `prob.p`; the rest of the context is untouched.
    #[test]
    fn adapt_probs_keyframe_early_return() {
        let mut s = Vp9Context::default();
        s.td = vec![Vp9TileData::default()];
        s.s.h.keyframe = 1;
        s.s.h.framectxid = 2;
        s.prob.p.skip = [1, 2, 3];
        s.prob.p.tx32p = [[4, 5, 6], [7, 8, 9]];
        s.prob.p.tx16p = [[10, 11], [12, 13]];
        s.prob.p.tx8p = [14, 15];
        // Non-zero counts so the coefficient loop actually adapts.
        s.td[0].counts.coef[0][0][0][0][0] = [1, 2, 3];
        s.td[0].counts.eob[0][0][0][0][0] = [4, 5];
        // Poison the target context; the early return must not touch p.
        s.prob_ctx[2].p.y_mode = [[0xAA; 9]; 4];
        let before = s.prob_ctx[2];
        ff_vp9_adapt_probs(&mut s);
        assert_eq!(s.prob_ctx[2].p.skip, [1, 2, 3]);
        assert_eq!(s.prob_ctx[2].p.tx32p, [[4, 5, 6], [7, 8, 9]]);
        assert_eq!(s.prob_ctx[2].p.tx16p, [[10, 11], [12, 13]]);
        assert_eq!(s.prob_ctx[2].p.tx8p, [14, 15]);
        assert_eq!(s.prob_ctx[2].p.y_mode, [[0xAA; 9]; 4]);
        assert_ne!(
            s.prob_ctx[2].coef[0][0][0][0][0],
            before.coef[0][0][0][0][0]
        );
        // The other framectxid contexts are never written.
        for c in [0, 1, 3] {
            assert_eq!(s.prob_ctx[c], ProbCtx::default());
        }
    }
}
