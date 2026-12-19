//! `libavutil/tx.c` + `tx.h` (release/9.1) port: the transform framework and
//! the `av_tx_init`/`av_tx_uninit` entry points.
//!
//! Registry entries covered: `libavutil/tx.c`, `tx_float.c`, `tx_double.c`
//! and `tx_int32.c` (the shared `tx_template.c` include is covered by the
//! three instantiations in [`crate::tx_template`]).
//!
//! The C template (`tx_template.c`) is instantiated three times upstream
//! (`tx_float.c`, `tx_double.c`, `tx_int32.c`). This port keeps one generic
//! template over [`TxSample`] (implemented for `f32`, `f64` and `i32` in
//! [`crate::tx_template`]) and mirrors the framework literally: codelet
//! tables, priority sorting, subtransform recursion, lookup map generation
//! and length decomposition.
//!
//! Rust mapping notes:
//! * `AVTXContext` becomes [`TxContext`]; the `void *exp/tmp` scratch is kept
//!   as `Vec<T>` like the C memory (complex arrays are accessed through
//!   [`cx`]/[`set_cx`], exactly the C pointer reinterpretation).
//! * Codelet function pointers take typed slices and a byte stride, like
//!   `av_tx_fn`; strides are divided by `sizeof` at the same points as C.
//! * C aliasing (`dst == src`) is expressed by copying the source where the C
//!   codelet relies on in-place operation; the arithmetic order is unchanged.

use std::cmp::Ordering;

use crate::error::averror;

/// `AVERROR(ENOSYS)` using the workspace's POSIX errno convention.
pub const ENOSYS: i32 = 38;
/// `AVERROR(EINVAL)`.
pub const EINVAL: i32 = 22;
/// `AVERROR(ENOMEM)`.
pub const ENOMEM: i32 = 12;

/// `enum AVTXType` values (tx.h).
pub const AV_TX_FLOAT_FFT: i32 = 0;
pub const AV_TX_FLOAT_MDCT: i32 = 1;
pub const AV_TX_DOUBLE_FFT: i32 = 2;
pub const AV_TX_DOUBLE_MDCT: i32 = 3;
pub const AV_TX_INT32_FFT: i32 = 4;
pub const AV_TX_INT32_MDCT: i32 = 5;
pub const AV_TX_FLOAT_RDFT: i32 = 6;
pub const AV_TX_DOUBLE_RDFT: i32 = 7;
pub const AV_TX_INT32_RDFT: i32 = 8;
pub const AV_TX_FLOAT_DCT: i32 = 9;
pub const AV_TX_DOUBLE_DCT: i32 = 10;
pub const AV_TX_INT32_DCT: i32 = 11;
pub const AV_TX_FLOAT_DCT_I: i32 = 12;
pub const AV_TX_DOUBLE_DCT_I: i32 = 13;
pub const AV_TX_INT32_DCT_I: i32 = 14;
pub const AV_TX_FLOAT_DST_I: i32 = 15;
pub const AV_TX_DOUBLE_DST_I: i32 = 16;
pub const AV_TX_INT32_DST_I: i32 = 17;
/// `AV_TX_NB`.
pub const AV_TX_NB: i32 = 18;

/// `AV_TX_INPLACE`.
pub const AV_TX_INPLACE: u64 = 1 << 0;
/// `AV_TX_UNALIGNED`.
pub const AV_TX_UNALIGNED: u64 = 1 << 1;
/// `AV_TX_FULL_IMDCT`.
pub const AV_TX_FULL_IMDCT: u64 = 1 << 2;
/// `AV_TX_REAL_TO_REAL`.
pub const AV_TX_REAL_TO_REAL: u64 = 1 << 3;
/// `AV_TX_REAL_TO_IMAGINARY`.
pub const AV_TX_REAL_TO_IMAGINARY: u64 = 1 << 4;

/// Transform kind, the shared part of the C `enum AVTXType` (the other part is
/// the sample type, encoded by the Rust type parameter).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TxKind {
    Fft,
    Mdct,
    Rdft,
    Dct,
    DctI,
    DstI,
}

/// `TX_FACTOR_ANY`.
pub const TX_FACTOR_ANY: i32 = -1;
/// `TX_LEN_UNLIMITED`.
pub const TX_LEN_UNLIMITED: i32 = -1;
/// `TX_MAX_FACTORS`.
pub const TX_MAX_FACTORS: usize = 16;
/// `TX_MAX_SUB`.
pub const TX_MAX_SUB: usize = 4;
/// `TX_MAX_DECOMPOSITIONS`.
pub const TX_MAX_DECOMPOSITIONS: usize = 512;

/// `FF_TX_OUT_OF_PLACE`.
pub const FF_TX_OUT_OF_PLACE: u64 = 1 << 63;
/// `FF_TX_ALIGNED`.
pub const FF_TX_ALIGNED: u64 = 1 << 62;
/// `FF_TX_PRESHUFFLE`.
pub const FF_TX_PRESHUFFLE: u64 = 1 << 61;
/// `FF_TX_INVERSE_ONLY`.
pub const FF_TX_INVERSE_ONLY: u64 = 1 << 60;
/// `FF_TX_FORWARD_ONLY`.
pub const FF_TX_FORWARD_ONLY: u64 = 1 << 59;
/// `FF_TX_ASM_CALL`.
pub const FF_TX_ASM_CALL: u64 = 1 << 58;

/// `FF_TX_PRIO_BASE`.
pub const FF_TX_PRIO_BASE: i32 = 0;
/// `FF_TX_PRIO_MIN`.
pub const FF_TX_PRIO_MIN: i32 = -131072;
/// `FF_TX_PRIO_MAX`.
pub const FF_TX_PRIO_MAX: i32 = 32768;
/// `FF_TX_CPU_FLAGS_ALL` (the C codelet has no ISA requirement).
pub const FF_TX_CPU_FLAGS_ALL: i32 = 0;

/// `FFTXMapDirection`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum MapDir {
    /// `FF_TX_MAP_NONE`.
    #[default]
    None,
    /// `FF_TX_MAP_GATHER`: `dst[i] = src[lut[i]]`.
    Gather,
    /// `FF_TX_MAP_SCATTER`: `dst[lut[i]] = src[i]`.
    Scatter,
}

/// `FFTXCodeletOptions`.
#[derive(Clone, Copy, Debug, Default)]
pub struct CodeletOptions {
    /// Requested lookup-table direction.
    pub map_dir: MapDir,
}

/// `AVComplexFloat`/`AVComplexDouble`/`AVComplexInt32`.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct Cpx<T> {
    pub re: T,
    pub im: T,
}

impl<T> Cpx<T> {
    /// Pair constructor.
    #[must_use]
    pub const fn new(re: T, im: T) -> Self {
        Cpx { re, im }
    }
}

/// Complex view of a sample array, `((TXComplex *)buf)[i]`.
#[inline]
#[must_use]
pub fn cx<T: TxSample>(a: &[T], i: usize) -> Cpx<T> {
    Cpx { re: a[2 * i], im: a[2 * i + 1] }
}

/// Write `((TXComplex *)buf)[i] = v`.
#[inline]
pub fn set_cx<T: TxSample>(a: &mut [T], i: usize, v: Cpx<T>) {
    a[2 * i] = v.re;
    a[2 * i + 1] = v.im;
}

/// Scale value handed to codelet init functions (`const void *scale`).
#[derive(Clone, Copy, Debug)]
pub enum ScaleVal {
    /// `float *` (float and int32 transforms).
    F(f32),
    /// `double *` (double transforms).
    D(f64),
}

impl ScaleVal {
    /// Read as the C `float` scale.
    #[must_use]
    pub fn as_f32(self) -> f32 {
        match self {
            ScaleVal::F(v) => v,
            ScaleVal::D(v) => v as f32,
        }
    }
    /// Read as the C `double` scale.
    #[must_use]
    pub fn as_f64(self) -> f64 {
        match self {
            ScaleVal::F(v) => f64::from(v),
            ScaleVal::D(v) => v,
        }
    }
}

/// The sample type of a transform (`TXSample` in the C template).
pub trait TxSample: Copy + Default + PartialEq + std::fmt::Debug + 'static {
    /// `TXUSample`.
    type USample: Copy + Default;
    /// Whether this is the `TX_INT32` instantiation.
    const IS_INT32: bool;
    /// Name suffix used by the C codelet names (`float`, `double`, `int32`).
    const SUFFIX: &'static str;

    /// `RESCALE(x)`.
    fn rescale(x: f64) -> Self;
    /// `UNSCALE(x)`.
    fn unscale(x: Self) -> f64;
    /// `MULT(x, m)`.
    fn mult(x: Self, m: Self) -> Self;
    /// `BF(x, y, a, b)`.
    fn bf(x: &mut Self, y: &mut Self, a: Self, b: Self);
    /// `CMUL(dre, dim, are, aim, bre, bim)`.
    fn cmul(dre: &mut Self, dim: &mut Self, are: Self, aim: Self, bre: Self, bim: Self);
    /// `SMUL(dre, dim, are, aim, bre, bim)`.
    fn smul(dre: &mut Self, dim: &mut Self, are: Self, aim: Self, bre: Self, bim: Self);
    /// `FOLD(a, b)`.
    fn fold(a: Self, b: Self) -> Self;
    /// `a + b` with the C conversion semantics of `a + (TXUSample)b`.
    fn add_wrap(a: Self, b: Self) -> Self;
    /// The `float`/`double`/`int32` C type matching `SCALE_TYPE`.
    fn make_scale(v: f64) -> ScaleVal;
    /// `*((SCALE_TYPE *)scale)`.
    fn get_scale(s: ScaleVal) -> f64;
    /// The `AV_TX_*` id for a transform kind of this sample type.
    fn av_type(kind: TxKind) -> i32;
    /// The per-type codelet list, terminated by the null codelet.
    fn codelet_list() -> &'static [Codelet<Self>];
    /// The shared twiddle tables.
    fn tabs() -> &'static Tabs<Self>;
}

/// One typed codelet function: `av_tx_fn`.
pub type TxFn<T> = fn(&mut TxContext<T>, &mut [T], &[T], isize);

/// One typed codelet init function.
pub type TxInit<T> = fn(
    &mut TxContext<T>,
    &'static Codelet<T>,
    u64,
    Option<&CodeletOptions>,
    i32,
    bool,
    Option<ScaleVal>,
) -> i32;

/// One typed codelet uninit function.
pub type TxUninit<T> = fn(&mut TxContext<T>) -> i32;

/// `FFTXCodelet`.
pub struct Codelet<T: TxSample> {
    pub name: &'static str,
    pub function: TxFn<T>,
    pub kind: Option<TxKind>,
    pub flags: u64,
    pub factors: [i32; TX_MAX_FACTORS],
    pub nb_factors: i32,
    pub min_len: i32,
    pub max_len: i32,
    pub init: Option<TxInit<T>>,
    pub uninit: Option<TxUninit<T>>,
    pub cpu_flags: i32,
    pub prio: i32,
}

impl<T: TxSample> Codelet<T> {
    /// The full C codelet name (`NULL_IF_CONFIG_SMALL(name "_<type>_c")`, or
    /// plain `"null"` for the null codelet).
    #[must_use]
    pub fn full_name(&self) -> String {
        if self.name == "null" {
            "null".to_string()
        } else {
            format!("{}_{}_c", self.name, T::SUFFIX)
        }
    }

    /// Codelet with only the mandatory fields set.
    #[must_use]
    pub fn new(name: &'static str, function: TxFn<T>, kind: Option<TxKind>, flags: u64) -> Self {
        Codelet {
            name,
            function,
            kind,
            flags,
            factors: [0; TX_MAX_FACTORS],
            nb_factors: 0,
            min_len: 0,
            max_len: 0,
            init: None,
            uninit: None,
            cpu_flags: 0,
            prio: 0,
        }
    }
}

/// `AVTXContext`.
pub struct TxContext<T: TxSample> {
    /* Fields the root transform and subtransforms use. */
    pub len: i32,
    pub inv: bool,
    pub map: Vec<i32>,
    pub exp: Vec<T>,
    pub tmp: Vec<T>,
    pub sub: Vec<TxContext<T>>,
    pub fn_: [Option<TxFn<T>>; TX_MAX_SUB],
    pub nb_sub: usize,
    /* Fields mainly useful for the root transform or initialization. */
    pub cd: [Option<&'static Codelet<T>>; TX_MAX_SUB],
    pub cd_self: Option<&'static Codelet<T>>,
    pub type_: i32,
    pub flags: u64,
    pub map_dir: MapDir,
    pub scale_f: f32,
    pub scale_d: f64,
    /// Internal: the C caller passed the same buffer as dst and src for the
    /// next codelet call (not part of the C struct).
    pub(crate) alias: bool,
}

impl<T: TxSample> Default for TxContext<T> {
    fn default() -> Self {
        TxContext {
            len: 0,
            inv: false,
            map: Vec::new(),
            exp: Vec::new(),
            tmp: Vec::new(),
            sub: Vec::new(),
            fn_: [None; TX_MAX_SUB],
            nb_sub: 0,
            cd: [None; TX_MAX_SUB],
            cd_self: None,
            type_: 0,
            flags: 0,
            map_dir: MapDir::None,
            scale_f: 0.0,
            scale_d: 0.0,
            alias: false,
        }
    }
}

/// Power-of-two split-radix cosine tables plus the 5/3, 7 and 9 tables.
pub struct Tabs<T> {
    /// `ff_tx_tab_{8,16,...,131072}[len/4 + 1]`, indexed by `log2(len) - 3`.
    pub sr: Vec<Vec<T>>,
    /// `ff_tx_tab_53` (12 entries: 5pt doubled + 3pt).
    pub t53: Vec<T>,
    /// `ff_tx_tab_7` (6 entries).
    pub t7: Vec<T>,
    /// `ff_tx_tab_9` (8 entries).
    pub t9: Vec<T>,
}

/// `ff_ctz` for the `i32` lengths used by the framework.
#[inline]
#[must_use]
pub fn ff_ctz(v: i32) -> i32 {
    (v as u32).trailing_zeros() as i32
}

/// `av_gcd`.
#[inline]
#[must_use]
pub fn av_gcd(mut a: i64, mut b: i64) -> i64 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a.abs()
}

/// `mulinv()`: modular multiplicative inverse.
#[must_use]
pub fn mulinv(n: i32, m: i32) -> i32 {
    let n = n % m;
    for x in 1..m {
        if (n.wrapping_mul(x)).rem_euclid(m) == 1 {
            return x;
        }
    }
    0
}

/// `ff_tx_gen_pfa_input_map()`.
pub fn ff_tx_gen_pfa_input_map<T: TxSample>(
    s: &mut TxContext<T>,
    opts: Option<&CodeletOptions>,
    d1: i32,
    d2: i32,
) -> i32 {
    let sl = d1 * d2;
    s.map = vec![0; s.len as usize];

    let scatter = s.inv || opts.is_some_and(|o| o.map_dir == MapDir::Scatter);
    for k in (0..s.len).step_by(sl as usize) {
        if scatter {
            for m in 0..d2 {
                for n in 0..d1 {
                    s.map[(k + ((m * d1 + n * d2) % sl)) as usize] = m * d1 + n;
                }
            }
        } else {
            for m in 0..d2 {
                for n in 0..d1 {
                    s.map[(k + m * d1 + n) as usize] = (m * d1 + n * d2) % sl;
                }
            }
        }
        if s.inv {
            for w in 1..=(sl >> 1) {
                s.map.swap((k + w) as usize, (k + sl - w) as usize);
            }
        }
    }

    s.map_dir = opts.map_or(MapDir::Gather, |o| o.map_dir);
    0
}

/// `ff_tx_gen_compound_mapping()`.
pub fn ff_tx_gen_compound_mapping<T: TxSample>(
    s: &mut TxContext<T>,
    opts: Option<&CodeletOptions>,
    inv: bool,
    n: i32,
    m: i32,
) -> i32 {
    let len = n * m;
    if av_gcd(i64::from(n), i64::from(m)) != 1 {
        return averror(EINVAL);
    }
    let m_inv = mulinv(m, n);
    let n_inv = mulinv(n, m);

    s.map = vec![0; 2 * len as usize];

    if opts.is_some_and(|o| o.map_dir == MapDir::Scatter) {
        for j in 0..m {
            for i in 0..n {
                s.map[((i * m + j * n) % len) as usize] = j * n + i;
                s.map[(len + (i * m * m_inv + j * n * n_inv) % len) as usize] = i * m + j;
            }
        }
    } else {
        for j in 0..m {
            for i in 0..n {
                s.map[(j * n + i) as usize] = (i * m + j * n) % len;
                s.map[(len + (i * m * m_inv + j * n * n_inv) % len) as usize] = i * m + j;
            }
        }
    }

    if inv {
        for i in 0..m {
            for j in 0..((n - 1) >> 1) {
                let a = (i * n + 1 + j) as usize;
                let b = (i * n + n - j - 1) as usize;
                s.map.swap(a, b);
            }
        }
    }

    s.map_dir = opts.map_or(MapDir::Gather, |o| o.map_dir);
    0
}

/// `split_radix_permutation()`.
#[must_use]
pub fn split_radix_permutation(i: i32, len: i32, inv: i32) -> i32 {
    let mut len = len >> 1;
    if len <= 1 {
        return i & 1;
    }
    if i & len == 0 {
        return split_radix_permutation(i, len, inv) * 2;
    }
    len >>= 1;
    split_radix_permutation(i, len, inv) * 4 + 1 - 2 * (i32::from(i & len == 0) ^ inv)
}

/// `ff_tx_gen_ptwo_revtab()`.
pub fn ff_tx_gen_ptwo_revtab<T: TxSample>(s: &mut TxContext<T>, opts: Option<&CodeletOptions>) -> i32 {
    let len = s.len;
    s.map = vec![0; len as usize];

    if opts.is_some_and(|o| o.map_dir == MapDir::Scatter) {
        for i in 0..s.len {
            let idx = (-split_radix_permutation(i, len, i32::from(s.inv))) & (len - 1);
            s.map[idx as usize] = i;
        }
    } else {
        for i in 0..s.len {
            s.map[i as usize] = -split_radix_permutation(i, len, i32::from(s.inv)) & (len - 1);
        }
    }

    s.map_dir = opts.map_or(MapDir::Gather, |o| o.map_dir);
    0
}

/// `ff_tx_gen_inplace_map()`.
pub fn ff_tx_gen_inplace_map<T: TxSample>(s: &mut TxContext<T>, len: i32) -> i32 {
    if s.sub.is_empty() || s.sub[0].map.is_empty() {
        return averror(EINVAL);
    }

    s.map = vec![0; len as usize];
    let src_map = s.sub[0].map.clone();
    let mut out_map_idx = 0usize;

    for src in 1..s.len as usize {
        let mut dst = src_map[src];
        let mut found = false;
        if dst <= src as i32 {
            continue;
        }
        loop {
            for j in 0..out_map_idx {
                if dst == s.map[j] {
                    found = true;
                    break;
                }
            }
            dst = src_map[dst as usize];
            if dst == src as i32 || found {
                break;
            }
        }
        if !found {
            s.map[out_map_idx] = src as i32;
            out_map_idx += 1;
        }
    }

    s.map[out_map_idx] = 0;
    0
}

#[allow(clippy::too_many_arguments)]
fn parity_revtab_generator(
    revtab: &mut [i32],
    n: i32,
    inv: i32,
    offset: i32,
    mut is_dual: i32,
    mut dual_high: i32,
    mut len: i32,
    basis: i32,
    dual_stride: i32,
    inv_lookup: bool,
) {
    len >>= 1;

    if len <= basis {
        is_dual = is_dual & i32::from(dual_stride != 0);
        dual_high &= is_dual;
        let stride = if is_dual != 0 { dual_stride.min(len) } else { 0 };

        let mut even_idx = offset + dual_high * (stride - 2 * len);
        let mut odd_idx =
            even_idx + len + i32::from(is_dual != 0 && dual_high == 0) * len + dual_high * len;

        for i in 0..len {
            let k1 = -split_radix_permutation(offset + i * 2, n, inv) & (n - 1);
            let k2 = -split_radix_permutation(offset + i * 2 + 1, n, inv) & (n - 1);
            if inv_lookup {
                revtab[even_idx as usize] = k1;
                revtab[odd_idx as usize] = k2;
                even_idx += 1;
                odd_idx += 1;
            } else {
                revtab[k1 as usize] = even_idx;
                revtab[k2 as usize] = odd_idx;
                even_idx += 1;
                odd_idx += 1;
            }
            if stride != 0 && (i + 1) % stride == 0 {
                even_idx += stride;
                odd_idx += stride;
            }
        }
        return;
    }

    parity_revtab_generator(revtab, n, inv, offset, 0, 0, len, basis, dual_stride, inv_lookup);
    parity_revtab_generator(revtab, n, inv, offset + len, 1, 0, len >> 1, basis, dual_stride, inv_lookup);
    parity_revtab_generator(
        revtab,
        n,
        inv,
        offset + len + (len >> 1),
        1,
        1,
        len >> 1,
        basis,
        dual_stride,
        inv_lookup,
    );
}

/// `ff_tx_gen_split_radix_parity_revtab()`.
pub fn ff_tx_gen_split_radix_parity_revtab<T: TxSample>(
    s: &mut TxContext<T>,
    len: i32,
    inv: i32,
    opts: Option<&CodeletOptions>,
    basis: i32,
    dual_stride: i32,
) -> i32 {
    let basis = basis >> 1;
    if len < basis {
        return averror(EINVAL);
    }
    s.map = vec![0; len as usize];
    debug_assert!(dual_stride == 0 || dual_stride & (dual_stride - 1) == 0);
    debug_assert!(dual_stride <= basis);
    let inv_lookup = opts.map_or(MapDir::Gather, |o| o.map_dir) == MapDir::Gather;
    parity_revtab_generator(
        s.map.as_mut_slice(),
        len,
        inv,
        0,
        0,
        0,
        len,
        basis,
        dual_stride,
        inv_lookup,
    );
    s.map_dir = opts.map_or(MapDir::Gather, |o| o.map_dir);
    0
}

/// `reset_ctx()`.
fn reset_ctx<T: TxSample>(s: &mut TxContext<T>, free_sub: i32) {
    for sub in &mut s.sub {
        reset_ctx(sub, free_sub + 1);
    }
    if let Some(cd) = s.cd_self {
        if let Some(uninit) = cd.uninit {
            uninit(s);
        }
    }
    if free_sub != 0 {
        s.sub.clear();
    }
    s.map.clear();
    s.exp.clear();
    s.tmp.clear();
    s.nb_sub = 0;
    s.fn_ = [None; TX_MAX_SUB];
}

/// `ff_tx_clear_ctx()`.
pub fn ff_tx_clear_ctx<T: TxSample>(s: &mut TxContext<T>) {
    reset_ctx(s, 0);
}

/// `av_tx_uninit()`: clears the context; Rust ownership frees the storage.
pub fn av_tx_uninit<T: TxSample>(ctx: &mut TxContext<T>) {
    reset_ctx(ctx, 1);
    *ctx = TxContext::default();
}

fn null_init<T: TxSample>(
    s: &mut TxContext<T>,
    _cd: &'static Codelet<T>,
    _flags: u64,
    _opts: Option<&CodeletOptions>,
    _len: i32,
    _inv: bool,
    _scale: Option<ScaleVal>,
) -> i32 {
    match kind_from_type_id(s.type_) {
        Some(TxKind::Mdct | TxKind::Rdft) => averror(EINVAL),
        _ => 0,
    }
}

fn ff_tx_null<T: TxSample>(_s: &mut TxContext<T>, out: &mut [T], inp: &[T], stride: isize) {
    let n = (stride as usize) / std::mem::size_of::<T>();
    out[..n].copy_from_slice(&inp[..n]);
}

/// The `ff_tx_null_def` codelet: handles length-1 transforms that are not
/// MDCT/RDFT and the one-sample-to-one-sample copies.
#[must_use]
pub fn null_codelet<T: TxSample>() -> Codelet<T> {
    let mut cd = Codelet::new(
        "null",
        ff_tx_null::<T>,
        None,
        FF_TX_ALIGNED | FF_TX_OUT_OF_PLACE | AV_TX_INPLACE | AV_TX_UNALIGNED,
    );
    cd.factors[0] = TX_FACTOR_ANY;
    cd.nb_factors = 0;
    cd.min_len = 1;
    cd.max_len = 1;
    cd.init = Some(null_init::<T>);
    cd.cpu_flags = FF_TX_CPU_FLAGS_ALL;
    cd.prio = FF_TX_PRIO_MAX;
    cd
}

/// Recover [`TxKind`] from an `AV_TX_*` id.
#[must_use]
pub fn kind_from_type_id(type_id: i32) -> Option<TxKind> {
    match type_id {
        0 | 2 | 4 => Some(TxKind::Fft),
        1 | 3 | 5 => Some(TxKind::Mdct),
        6 | 7 | 8 => Some(TxKind::Rdft),
        9 | 10 | 11 => Some(TxKind::Dct),
        12 | 13 | 14 => Some(TxKind::DctI),
        15 | 16 | 17 => Some(TxKind::DstI),
        _ => None,
    }
}

/// `get_codelet_prio()`.
pub fn get_codelet_prio<T: TxSample>(cd: &Codelet<T>, cpu_flags: i32, len: i32) -> i32 {
    let mut prio = cd.prio;
    let cpu_slow_penalties: [(i32, i32); 6] = [
        (1 << 10, 1 + 64),  // AV_CPU_FLAG_SSE2SLOW
        (1 << 12, 1 + 64),  // AV_CPU_FLAG_SSE3SLOW
        (1 << 13, 1 + 64),  // AV_CPU_FLAG_SSSE3SLOW
        (1 << 16, 1 + 128), // AV_CPU_FLAG_ATOM
        (1 << 17, 1 + 128), // AV_CPU_FLAG_AVXSLOW
        (1 << 25, 1 + 32),  // AV_CPU_FLAG_SLOW_GATHER
    ];
    for (flag, penalty) in cpu_slow_penalties {
        if (cpu_flags & cd.cpu_flags) & flag != 0 {
            prio -= penalty;
        }
    }
    if cd.flags & FF_TX_ALIGNED != 0 && cd.flags & AV_TX_UNALIGNED == 0 {
        prio += 64;
    }
    if len == cd.min_len && len == cd.max_len {
        prio += 64;
    }
    if cd.flags & (FF_TX_FORWARD_ONLY | FF_TX_INVERSE_ONLY) != 0 {
        prio += 64;
    }
    let mut max_factor = 0;
    for f in cd.factors {
        max_factor = f.max(max_factor);
    }
    if max_factor != 0 {
        prio += 16 * max_factor;
    }
    prio
}

/// `ff_tx_decompose_length()`.
pub fn ff_tx_decompose_length<T: TxSample>(
    dst: &mut [i32; TX_MAX_DECOMPOSITIONS],
    kind: TxKind,
    len: i32,
    inv: bool,
) -> i32 {
    #[derive(Clone, Copy)]
    struct LenDecomp<T: TxSample> {
        len: i32,
        len2: i32,
        prio: i32,
        cd: &'static Codelet<T>,
    }

    fn cmp_decomp<T: TxSample>(a: &LenDecomp<T>, b: &LenDecomp<T>) -> Ordering {
        b.prio.cmp(&a.prio)
    }

    let list = T::codelet_list();
    let mut ld: Vec<LenDecomp<T>> = Vec::new();
    let cpu_flags = crate::cpu::av_get_cpu_flags();

    for cd in list.iter().rev() {
        let mut fl = len;
        let mut factors_product = 1i32;
        let mut factors_mod = 0i32;

        if ld.len() >= TX_MAX_DECOMPOSITIONS {
            break;
        }

        if let Some(k) = cd.kind {
            if k != kind {
                continue;
            }
        }

        if ((cd.flags & FF_TX_FORWARD_ONLY != 0) && inv)
            || ((cd.flags & (FF_TX_INVERSE_ONLY | AV_TX_FULL_IMDCT) != 0) && !inv)
            || ((cd.flags & (FF_TX_FORWARD_ONLY | AV_TX_REAL_TO_REAL) != 0) && inv)
            || ((cd.flags & (FF_TX_FORWARD_ONLY | AV_TX_REAL_TO_IMAGINARY) != 0) && inv)
        {
            continue;
        }

        if cd.cpu_flags != FF_TX_CPU_FLAGS_ALL && cpu_flags & (cd.cpu_flags & !cpu_slow_mask()) == 0 {
            continue;
        }

        for i in 0..TX_MAX_FACTORS {
            if cd.factors[i] == 0 || fl == 1 {
                break;
            }
            if cd.factors[i] == TX_FACTOR_ANY {
                factors_mod += 1;
                factors_product *= fl;
            } else if fl % cd.factors[i] == 0 {
                factors_mod += 1;
                if cd.factors[i] == 2 {
                    let b = ff_ctz(fl);
                    fl >>= b;
                    factors_product <<= b;
                } else {
                    loop {
                        fl /= cd.factors[i];
                        factors_product *= cd.factors[i];
                        if fl % cd.factors[i] != 0 {
                            break;
                        }
                    }
                }
            }
        }

        if factors_mod < cd.nb_factors || len == factors_product {
            continue;
        }
        if av_gcd(i64::from(factors_product), i64::from(fl)) != 1 {
            continue;
        }
        if factors_product < cd.min_len
            || (cd.max_len != TX_LEN_UNLIMITED && factors_product > cd.max_len)
        {
            continue;
        }

        let prio = get_codelet_prio(cd, cpu_flags, factors_product).wrapping_mul(factors_product);

        let mut skip = false;
        for e in &mut ld {
            if factors_product == e.len {
                if prio > e.prio {
                    e.prio = prio;
                }
                skip = true;
                break;
            }
        }
        if !skip {
            ld.push(LenDecomp { cd, len: factors_product, len2: fl, prio });
        }
    }

    if ld.is_empty() {
        return averror(EINVAL);
    }

    ld.sort_by(cmp_decomp);

    for (i, e) in ld.iter().enumerate() {
        if e.cd.nb_factors > 1 {
            dst[i] = e.len2;
        } else {
            dst[i] = e.len;
        }
    }
    i32::try_from(ld.len()).unwrap_or(i32::MAX)
}

/// `cpu_slow_mask` from tx.c.
#[must_use]
pub fn cpu_slow_mask() -> i32 {
    (1 << 10) | (1 << 12) | (1 << 16) | (1 << 13) | (1 << 17) | (1 << 25)
}

/// `ff_tx_gen_default_map()`.
pub fn ff_tx_gen_default_map<T: TxSample>(s: &mut TxContext<T>, _opts: Option<&CodeletOptions>) -> i32 {
    s.map = vec![0; s.len as usize];
    s.map[0] = 0;
    if s.inv {
        for i in 1..s.len as usize {
            s.map[i] = s.len - i as i32;
        }
    } else {
        for i in 1..s.len as usize {
            s.map[i] = i as i32;
        }
    }
    s.map_dir = MapDir::Gather;
    0
}

/// `check_cd_factors()`.
fn check_cd_factors<T: TxSample>(cd: &Codelet<T>, len: i32) -> bool {
    let mut len = len;
    let mut matches = 0;
    let mut any_flag = false;

    for i in 0..TX_MAX_FACTORS {
        let factor = cd.factors[i];
        if factor == TX_FACTOR_ANY {
            any_flag = true;
            matches += 1;
            continue;
        } else if len <= 1 || factor == 0 {
            break;
        } else if factor == 2 {
            let bits_2 = ff_ctz(len);
            if bits_2 == 0 {
                continue;
            }
            len >>= bits_2;
            matches += 1;
        } else {
            let mut res = len % factor;
            if res != 0 {
                continue;
            }
            while res == 0 {
                len /= factor;
                res = len % factor;
            }
            matches += 1;
        }
    }

    cd.nb_factors <= matches && (any_flag || len == 1)
}

/// `ff_tx_init_subtx()`.
pub fn ff_tx_init_subtx<T: TxSample>(
    s: &mut TxContext<T>,
    kind: TxKind,
    flags: u64,
    opts: Option<&CodeletOptions>,
    len: i32,
    inv: bool,
    scale: Option<ScaleVal>,
) -> i32 {
    let mut ret = 0i32;
    let type_id = T::av_type(kind);

    let cpu_flags = crate::cpu::av_get_cpu_flags();
    let mut req_flags = flags;
    let inv_req_mask =
        AV_TX_FULL_IMDCT | AV_TX_REAL_TO_REAL | AV_TX_REAL_TO_IMAGINARY | FF_TX_PRESHUFFLE | FF_TX_ASM_CALL;

    if req_flags & FF_TX_ALIGNED != 0 {
        req_flags |= AV_TX_UNALIGNED;
    }
    if (req_flags & AV_TX_INPLACE != 0) && (req_flags & FF_TX_OUT_OF_PLACE != 0) {
        req_flags &= !(AV_TX_INPLACE | FF_TX_OUT_OF_PLACE);
    }
    if (req_flags & FF_TX_ALIGNED != 0) && (req_flags & AV_TX_UNALIGNED != 0) {
        req_flags &= !(FF_TX_ALIGNED | AV_TX_UNALIGNED);
    }

    let list = T::codelet_list();
    let mut matches: Vec<(&'static Codelet<T>, i32)> = Vec::new();

    for cd in list.iter().rev() {
        if let Some(k) = cd.kind {
            if k != kind {
                continue;
            }
        }

        if ((cd.flags & FF_TX_FORWARD_ONLY != 0) && inv)
            || ((cd.flags & (FF_TX_INVERSE_ONLY | AV_TX_FULL_IMDCT) != 0) && !inv)
            || ((cd.flags & (FF_TX_FORWARD_ONLY | AV_TX_REAL_TO_REAL) != 0) && inv)
            || ((cd.flags & (FF_TX_FORWARD_ONLY | AV_TX_REAL_TO_IMAGINARY) != 0) && inv)
        {
            continue;
        }

        if (req_flags & cd.flags) != req_flags || (inv_req_mask & cd.flags) != (req_flags & inv_req_mask)
        {
            continue;
        }

        if len < cd.min_len || (cd.max_len != -1 && len > cd.max_len) {
            continue;
        }

        if cd.cpu_flags != FF_TX_CPU_FLAGS_ALL && cpu_flags & (cd.cpu_flags & !cpu_slow_mask()) == 0 {
            continue;
        }

        if !check_cd_factors(cd, len) {
            continue;
        }

        matches.push((cd, get_codelet_prio(cd, cpu_flags, len)));
    }

    if matches.is_empty() {
        return averror(ENOSYS);
    }

    matches.sort_by(|a, b| b.1.cmp(&a.1));

    if s.sub.is_empty() {
        s.sub.resize_with(TX_MAX_SUB, TxContext::default);
    }

    for (cd, _prio) in matches {
        let nb = s.nb_sub;
        {
            let sctx = &mut s.sub[nb];
            sctx.len = len;
            sctx.inv = inv;
            sctx.type_ = type_id;
            sctx.flags = cd.flags | flags;
            sctx.cd_self = Some(cd);
        }

        s.fn_[nb] = Some(cd.function);
        s.cd[nb] = Some(cd);

        ret = 0;
        if let Some(init) = cd.init {
            ret = init(&mut s.sub[nb], cd, flags, opts, len, inv, scale);
        }

        if ret >= 0 {
            let sctx = &mut s.sub[nb];
            if let Some(o) = opts {
                if o.map_dir != MapDir::None && sctx.map_dir == MapDir::None {
                    sctx.map = vec![0; len as usize];
                    for (i, m) in sctx.map.iter_mut().enumerate() {
                        *m = i as i32;
                    }
                } else if o.map_dir != sctx.map_dir {
                    let tmp = sctx.map.clone();
                    for i in 0..len as usize {
                        let t = tmp[i];
                        sctx.map[t as usize] = i as i32;
                    }
                }
            }
            s.nb_sub += 1;
            return ret;
        }

        s.fn_[nb] = None;
        s.cd[nb] = None;
        reset_ctx(&mut s.sub[nb], 0);
        if ret == averror(ENOMEM) {
            break;
        }
    }

    if s.nb_sub == 0 {
        s.sub.clear();
    }

    ret
}

/// A successfully initialized transform: `(AVTXContext, av_tx_fn)`.
pub struct TxHandle<T: TxSample> {
    /// The root transform context.
    pub ctx: TxContext<T>,
    /// The transform function.
    pub func: TxFn<T>,
}

impl<T: TxSample> TxHandle<T> {
    /// `av_tx_fn(ctx, dst, src, stride)`; `stride` is in bytes like C.
    pub fn run(&mut self, dst: &mut [T], src: &[T], stride: isize) {
        (self.func)(&mut self.ctx, dst, src, stride);
    }

    /// In-place variant: the input is copied first (C allows `dst == src`).
    pub fn run_inplace(&mut self, buf: &mut [T], stride: isize) {
        let src = buf.to_vec();
        (self.func)(&mut self.ctx, buf, &src, stride);
    }

    /// The chosen codelet chain, root first (mirrors the `AV_LOG_TRACE`
    /// "Transform tree" output's names).
    #[must_use]
    pub fn debug_names(&self) -> Vec<String> {
        let mut out = Vec::new();
        collect_names(&self.ctx, &mut out);
        out
    }

    /// Transform length in samples.
    #[must_use]
    pub fn len(&self) -> i32 {
        self.ctx.len
    }

    /// Whether the transform length is zero.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.ctx.len == 0
    }
}

fn collect_names<T: TxSample>(ctx: &TxContext<T>, out: &mut Vec<String>) {
    if let Some(cd) = ctx.cd_self {
        out.push(cd.full_name());
    }
    for sub in &ctx.sub[..ctx.nb_sub] {
        collect_names(sub, out);
    }
}

/// `av_tx_init()` for one sample type.
pub fn av_tx_init<T: TxSample>(
    kind: TxKind,
    inv: bool,
    len: i32,
    scale: Option<f64>,
    flags: u64,
) -> Result<TxHandle<T>, i32> {
    let mut flags = flags;
    if len == 0 {
        return Err(averror(EINVAL));
    }
    if len < 0 {
        // No codelet accepts a negative length; upstream ends in ENOSYS.
        return Err(averror(ENOSYS));
    }
    if flags & AV_TX_UNALIGNED == 0 {
        flags |= FF_TX_ALIGNED;
    }
    if flags & AV_TX_INPLACE == 0 {
        flags |= FF_TX_OUT_OF_PLACE;
    }

    let scale = match scale {
        Some(v) => Some(T::make_scale(v)),
        None if kind != TxKind::Fft => Some(T::make_scale(1.0)),
        None => None,
    };

    let mut tmp = TxContext::default();
    let ret = ff_tx_init_subtx(&mut tmp, kind, flags, None, len, inv, scale);
    if ret < 0 {
        return Err(ret);
    }

    let func = tmp.fn_[0].ok_or_else(|| averror(ENOSYS))?;
    let ctx = tmp.sub.remove(0);
    Ok(TxHandle { ctx, func })
}

/// `av_tx_init()` dispatching on the C `enum AVTXType` id.
pub fn av_tx_init_any(
    type_id: i32,
    inv: bool,
    len: i32,
    scale: Option<f64>,
    flags: u64,
) -> Result<TxHandleAny, i32> {
    if !(0..AV_TX_NB).contains(&type_id) {
        return Err(averror(if type_id < 0 { ENOSYS } else { EINVAL }));
    }
    let kind = kind_from_type_id(type_id).ok_or_else(|| averror(EINVAL))?;
    match type_id {
        0 | 1 | 6 | 9 | 12 | 15 => av_tx_init::<f32>(kind, inv, len, scale, flags).map(TxHandleAny::Float),
        2 | 3 | 7 | 10 | 13 | 16 => av_tx_init::<f64>(kind, inv, len, scale, flags).map(TxHandleAny::Double),
        4 | 5 | 8 | 11 | 14 | 17 => av_tx_init::<i32>(kind, inv, len, scale, flags).map(TxHandleAny::Int32),
        _ => Err(averror(EINVAL)),
    }
}

/// A transform handle for any of the three sample types.
pub enum TxHandleAny {
    /// `AV_TX_FLOAT_*`.
    Float(TxHandle<f32>),
    /// `AV_TX_DOUBLE_*`.
    Double(TxHandle<f64>),
    /// `AV_TX_INT32_*`.
    Int32(TxHandle<i32>),
}

impl TxHandleAny {
    /// The chosen codelet chain (see [`TxHandle::debug_names`]).
    #[must_use]
    pub fn debug_names(&self) -> Vec<String> {
        match self {
            TxHandleAny::Float(h) => h.debug_names(),
            TxHandleAny::Double(h) => h.debug_names(),
            TxHandleAny::Int32(h) => h.debug_names(),
        }
    }

    /// Transform length in samples.
    #[must_use]
    pub fn len(&self) -> i32 {
        match self {
            TxHandleAny::Float(h) => h.len(),
            TxHandleAny::Double(h) => h.len(),
            TxHandleAny::Int32(h) => h.len(),
        }
    }

    /// Whether the transform length is zero.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}
