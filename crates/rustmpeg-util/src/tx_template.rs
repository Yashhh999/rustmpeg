//! `libavutil/tx_template.c` (release/9.1) port, instantiated for the three
//! sample types `float`, `double` and `int32` (`tx_float.c`, `tx_double.c`,
//! `tx_int32.c`).
//!
//! The C template is macro-expanded once per type. This port keeps a single
//! generic implementation over [`TxOps`] (a template-internal extension of
//! [`TxSample`]); the few places where the C code has `#ifdef TX_INT32`
//! structural differences are trait methods with a real-valued default and an
//! `i32` override (`fft3`/`fft7`/`fft9`, the DCT pre/post rounding).
//!
//! Every arithmetic expression keeps the C operand order and the C integer
//! conversion points (`(unsigned)` casts become wrapping operations, the
//! `+ 0x40000000 >> 31` fixed-point rounding is written out explicitly).

use std::sync::OnceLock;

use crate::tx::{
    ff_tx_gen_compound_mapping, ff_tx_gen_default_map, ff_tx_gen_inplace_map,
    ff_tx_gen_pfa_input_map, ff_tx_gen_ptwo_revtab, ff_tx_init_subtx, null_codelet, Codelet,
    CodeletOptions, Cpx, MapDir, ScaleVal, Tabs, TxContext, TxKind, TxSample, FF_TX_FORWARD_ONLY,
    FF_TX_INVERSE_ONLY, FF_TX_OUT_OF_PLACE, FF_TX_PRESHUFFLE, FF_TX_PRIO_BASE, FF_TX_PRIO_MIN,
    AV_TX_FULL_IMDCT, AV_TX_INPLACE, AV_TX_REAL_TO_IMAGINARY, AV_TX_REAL_TO_REAL, AV_TX_UNALIGNED,
    TX_FACTOR_ANY, TX_LEN_UNLIMITED, ENOMEM,
};
const M_PI: f64 = std::f64::consts::PI;
const M_PI_2: f64 = std::f64::consts::FRAC_PI_2;

// The C macros take overlapping lvalues (`BF(t[1].re, t[0].re, ...)`), which
// Rust borrow checking rejects. These expand to the same operations with the
// reads performed before the writes.
macro_rules! bf {
    ($T:ty, $x:expr, $y:expr, $a:expr, $b:expr) => {{
        let a_ = $a;
        let b_ = $b;
        let mut x_ = <$T as Default>::default();
        let mut y_ = <$T as Default>::default();
        <$T as TxSample>::bf(&mut x_, &mut y_, a_, b_);
        $x = x_;
        $y = y_;
    }};
}

macro_rules! cmul {
    ($T:ty, $dre:expr, $dim:expr, $are:expr, $aim:expr, $bre:expr, $bim:expr) => {{
        let are_ = $are;
        let aim_ = $aim;
        let bre_ = $bre;
        let bim_ = $bim;
        let mut dre_ = <$T as Default>::default();
        let mut dim_ = <$T as Default>::default();
        <$T as TxSample>::cmul(&mut dre_, &mut dim_, are_, aim_, bre_, bim_);
        $dre = dre_;
        $dim = dim_;
    }};
}

macro_rules! smul {
    ($T:ty, $dre:expr, $dim:expr, $are:expr, $aim:expr, $bre:expr, $bim:expr) => {{
        let are_ = $are;
        let aim_ = $aim;
        let bre_ = $bre;
        let bim_ = $bim;
        let mut dre_ = <$T as Default>::default();
        let mut dim_ = <$T as Default>::default();
        <$T as TxSample>::smul(&mut dre_, &mut dim_, are_, aim_, bre_, bim_);
        $dre = dre_;
        $dim = dim_;
    }};
}

/// Template-internal arithmetic: the C macros `BF`, `CMUL`, `SMUL`, `FOLD`,
/// `MULT`, `RESCALE`, `UNSCALE` plus the `TXUSample` conversions.
pub trait TxOps: TxSample {
    /// C `a + b` on `TXSample`.
    fn add(a: Self, b: Self) -> Self;
    /// C `a - b` on `TXSample`.
    fn sub(a: Self, b: Self) -> Self;
    /// C `a * b` on `TXSample`.
    fn mul(a: Self, b: Self) -> Self;
    /// C `-a` on `TXSample`.
    fn neg(a: Self) -> Self;

    /// C `(TXUSample)x`.
    fn to_us(x: Self) -> Self::USample;

    /// `BF(x, y, a, b)` with `x`, `y`, `a`, `b` all `TXUSample`.
    fn us_bf(x: &mut Self::USample, y: &mut Self::USample, a: Self::USample, b: Self::USample);
    /// `BF(x, y, a, b)` with `x: TXUSample`, `y/a/b: TXSample`.
    fn us_bf_self(x: &mut Self::USample, y: &mut Self, a: Self, b: Self);
    /// `BF(x, y, a, b)` with `x/y: TXSample`, `a/b: TXUSample`.
    fn self_bf_us(x: &mut Self, y: &mut Self, a: Self::USample, b: Self::USample);
    /// `CMUL` writing its results into `TXUSample` variables.
    fn cmul_us(
        dre: &mut Self::USample,
        dim: &mut Self::USample,
        are: Self,
        aim: Self,
        bre: Self,
        bim: Self,
    );

    /// `fft3` codelet (int32 has a fixed-point body).
    fn fft3(out: &mut [Cpx<Self>], inp: &[Cpx<Self>], stride: usize) {
        let tab = &Self::tabs().t53;
        let mut tmp = [inp[0], Cpx::default(), Cpx::default()];
        bf!(Self, tmp[1].re, tmp[2].im, inp[1].im, inp[2].im);
        bf!(Self, tmp[1].im, tmp[2].re, inp[1].re, inp[2].re);
        out[0].re = Self::add(tmp[0].re, tmp[2].re);
        out[0].im = Self::add(tmp[0].im, tmp[2].im);
        tmp[1].re = Self::mul(tab[8], tmp[1].re);
        tmp[1].im = Self::mul(tab[9], tmp[1].im);
        tmp[2].re = Self::mul(tab[10], tmp[2].re);
        tmp[2].im = Self::mul(tab[10], tmp[2].im);
        out[stride].re = Self::add(Self::sub(tmp[0].re, tmp[2].re), tmp[1].re);
        out[stride].im = Self::sub(Self::sub(tmp[0].im, tmp[2].im), tmp[1].im);
        out[2 * stride].re = Self::sub(Self::sub(tmp[0].re, tmp[2].re), tmp[1].re);
        out[2 * stride].im = Self::add(Self::sub(tmp[0].im, tmp[2].im), tmp[1].im);
    }

    /// `fft7` codelet (int32 has a fixed-point body).
    fn fft7(out: &mut [Cpx<Self>], inp: &[Cpx<Self>], stride: usize);

    /// `fft9` codelet (int32 has a fixed-point body).
    fn fft9(out: &mut [Cpx<Self>], inp: &[Cpx<Self>], stride: usize, alias: bool);

    /// `dctII` even/odd pre-rotation: returns the two values written back to
    /// `src[i]` and `src[len - i - 1]`.
    fn dct2_pre(in1: Self, in2: Self, s: Self) -> (Self, Self) {
        let tmp1 = Self::mul(Self::add(in1, in2), Self::from_f64(0.5));
        let tmp2 = Self::mul(Self::sub(in1, in2), s);
        (Self::add(tmp1, tmp2), Self::sub(tmp1, tmp2))
    }

    /// `dctIII` initial `tmp2`.
    fn dct3_tmp2(v: Self) -> Self {
        Self::mul(Self::from_f64(2.0), v)
    }

    /// `dctIII` final butterfly: returns the two output samples.
    fn dct3_post(in1: Self, in2: Self, c: Self) -> (Self, Self) {
        let tmp1 = Self::add(in1, in2);
        let tmp2 = Self::mul(Self::sub(in1, in2), c);
        (Self::add(tmp1, tmp2), Self::sub(tmp1, tmp2))
    }

    /// `dctII` final DC multiply.
    fn dct_dc_mul(a: Self, b: Self) -> Self {
        Self::mul(a, b)
    }

    /// `(double)` value as a sample (only used with exactly representable
    /// constants such as 0.5 and 2.0).
    fn from_f64(v: f64) -> Self;
}

macro_rules! impl_real_ops {
    ($t:ty) => {
        impl TxOps for $t {
            fn add(a: Self, b: Self) -> Self {
                a + b
            }
            fn sub(a: Self, b: Self) -> Self {
                a - b
            }
            fn mul(a: Self, b: Self) -> Self {
                a * b
            }
            fn neg(a: Self) -> Self {
                -a
            }
            fn to_us(x: Self) -> Self::USample {
                x
            }
            fn us_bf(
                x: &mut Self::USample,
                y: &mut Self::USample,
                a: Self::USample,
                b: Self::USample,
            ) {
                *x = a - b;
                *y = a + b;
            }
            fn us_bf_self(x: &mut Self::USample, y: &mut Self, a: Self, b: Self) {
                *x = a - b;
                *y = a + b;
            }
            fn self_bf_us(x: &mut Self, y: &mut Self, a: Self::USample, b: Self::USample) {
                *x = a - b;
                *y = a + b;
            }
            fn cmul_us(
                dre: &mut Self::USample,
                dim: &mut Self::USample,
                are: Self,
                aim: Self,
                bre: Self,
                bim: Self,
            ) {
                *dre = are * bre - aim * bim;
                *dim = are * bim + aim * bre;
            }
            fn fft7(out: &mut [Cpx<Self>], inp: &[Cpx<Self>], stride: usize) {
                fft7_real::<Self>(out, inp, stride);
            }
            fn fft9(out: &mut [Cpx<Self>], inp: &[Cpx<Self>], stride: usize, _alias: bool) {
                fft9_real::<Self>(out, inp, stride);
            }
            fn from_f64(v: f64) -> Self {
                v as $t
            }
        }
    };
}

impl_real_ops!(f32);
impl_real_ops!(f64);

impl TxOps for i32 {
    fn add(a: Self, b: Self) -> Self {
        a.wrapping_add(b)
    }
    fn sub(a: Self, b: Self) -> Self {
        a.wrapping_sub(b)
    }
    fn mul(a: Self, b: Self) -> Self {
        a.wrapping_mul(b)
    }
    fn neg(a: Self) -> Self {
        a.wrapping_neg()
    }
    fn to_us(x: Self) -> Self::USample {
        x as u32
    }
    fn us_bf(x: &mut Self::USample, y: &mut Self::USample, a: Self::USample, b: Self::USample) {
        *x = a.wrapping_sub(b);
        *y = a.wrapping_add(b);
    }
    fn us_bf_self(x: &mut Self::USample, y: &mut Self, a: Self, b: Self) {
        *x = a.wrapping_sub(b) as u32;
        *y = a.wrapping_add(b);
    }
    fn self_bf_us(x: &mut Self, y: &mut Self, a: Self::USample, b: Self::USample) {
        *x = a.wrapping_sub(b) as i32;
        *y = a.wrapping_add(b) as i32;
    }
    fn cmul_us(
        dre: &mut Self::USample,
        dim: &mut Self::USample,
        are: Self,
        aim: Self,
        bre: Self,
        bim: Self,
    ) {
        let (d, m);
        cmul!(Self, d, m, are, aim, bre, bim);
        *dre = d as u32;
        *dim = m as u32;
    }
    fn fft3(out: &mut [Cpx<Self>], inp: &[Cpx<Self>], stride: usize) {
        let tab = &Self::tabs().t53;
        let mut tmp = [inp[0], Cpx::default(), Cpx::default()];
        bf!(Self, tmp[1].re, tmp[2].im, inp[1].im, inp[2].im);
        bf!(Self, tmp[1].im, tmp[2].re, inp[1].re, inp[2].re);
        out[0].re = i64::from(tmp[0].re).wrapping_add(i64::from(tmp[2].re)) as i32;
        out[0].im = i64::from(tmp[0].im).wrapping_add(i64::from(tmp[2].im)) as i32;
        let m0 = i64::from(tab[8]).wrapping_mul(i64::from(tmp[1].re));
        let m1 = i64::from(tab[9]).wrapping_mul(i64::from(tmp[1].im));
        let m2 = i64::from(tab[10]).wrapping_mul(i64::from(tmp[2].re));
        let m3 = i64::from(tab[10]).wrapping_mul(i64::from(tmp[2].im));
        out[stride].re = i64::from(tmp[0].re)
            .wrapping_sub(m2.wrapping_add(m0).wrapping_add(0x4000_0000) >> 31)
            as i32;
        out[stride].im = i64::from(tmp[0].im)
            .wrapping_sub(m3.wrapping_sub(m1).wrapping_add(0x4000_0000) >> 31)
            as i32;
        out[2 * stride].re = i64::from(tmp[0].re)
            .wrapping_sub(m2.wrapping_sub(m0).wrapping_add(0x4000_0000) >> 31)
            as i32;
        out[2 * stride].im = i64::from(tmp[0].im)
            .wrapping_sub(m3.wrapping_add(m1).wrapping_add(0x4000_0000) >> 31)
            as i32;
    }
    fn fft7(out: &mut [Cpx<Self>], inp: &[Cpx<Self>], stride: usize) {
        fft7_int(out, inp, stride);
    }
    fn fft9(out: &mut [Cpx<Self>], inp: &[Cpx<Self>], stride: usize, alias: bool) {
        fft9_int(out, inp, stride, alias);
    }
    fn dct2_pre(in1: Self, in2: Self, s: Self) -> (Self, Self) {
        let tmp1 = i64::from(in1.wrapping_add(in2)) >> 1;
        let tmp2 = i64::from(in1.wrapping_sub(in2)).wrapping_mul(i64::from(s));
        let tmp2 = tmp2.wrapping_add(0x4000_0000) >> 31;
        ((tmp1.wrapping_add(tmp2)) as i32, (tmp1.wrapping_sub(tmp2)) as i32)
    }
    fn dct3_tmp2(v: Self) -> Self {
        (i64::from(v).wrapping_mul(2).wrapping_add(0x4000_0000) >> 31) as i32
    }
    fn dct3_post(in1: Self, in2: Self, c: Self) -> (Self, Self) {
        let tmp1 = i64::from(in1.wrapping_add(in2));
        let mut tmp2 = i64::from(in1.wrapping_sub(in2)).wrapping_mul(i64::from(c));
        tmp2 = tmp2.wrapping_add(0x4000_0000) >> 31;
        ((tmp1.wrapping_add(tmp2)) as i32, (tmp1.wrapping_sub(tmp2)) as i32)
    }
    fn dct_dc_mul(a: Self, b: Self) -> Self {
        round31(i64::from(a) * i64::from(b))
    }
    fn from_f64(v: f64) -> Self {
        v as i32
    }
}

/// Real-valued `fft7` body (C `#else` branch).
fn fft7_real<T: TxOps>(out: &mut [Cpx<T>], inp: &[Cpx<T>], stride: usize) {
    let t7 = &T::tabs().t7;
    let tab = [
        Cpx::new(t7[0], t7[1]),
        Cpx::new(t7[2], t7[3]),
        Cpx::new(t7[4], t7[5]),
    ];
    let dc = inp[0];
    let mut t = [Cpx::default(); 6];
    let mut z = [Cpx::default(); 3];

    bf!(T, t[1].re, t[0].re, inp[1].re, inp[6].re);
    bf!(T, t[1].im, t[0].im, inp[1].im, inp[6].im);
    bf!(T, t[3].re, t[2].re, inp[2].re, inp[5].re);
    bf!(T, t[3].im, t[2].im, inp[2].im, inp[5].im);
    bf!(T, t[5].re, t[4].re, inp[3].re, inp[4].re);
    bf!(T, t[5].im, t[4].im, inp[3].im, inp[4].im);

    out[0].re = T::add(T::add(T::add(dc.re, t[0].re), t[2].re), t[4].re);
    out[0].im = T::add(T::add(T::add(dc.im, t[0].im), t[2].im), t[4].im);

    z[0].re = T::sub(
        T::sub(T::mul(tab[0].re, t[0].re), T::mul(tab[2].re, t[4].re)),
        T::mul(tab[1].re, t[2].re),
    );
    z[1].re = T::sub(
        T::sub(T::mul(tab[0].re, t[4].re), T::mul(tab[1].re, t[0].re)),
        T::mul(tab[2].re, t[2].re),
    );
    z[2].re = T::sub(
        T::sub(T::mul(tab[0].re, t[2].re), T::mul(tab[2].re, t[0].re)),
        T::mul(tab[1].re, t[4].re),
    );
    z[0].im = T::sub(
        T::sub(T::mul(tab[0].re, t[0].im), T::mul(tab[1].re, t[2].im)),
        T::mul(tab[2].re, t[4].im),
    );
    z[1].im = T::sub(
        T::sub(T::mul(tab[0].re, t[4].im), T::mul(tab[1].re, t[0].im)),
        T::mul(tab[2].re, t[2].im),
    );
    z[2].im = T::sub(
        T::sub(T::mul(tab[0].re, t[2].im), T::mul(tab[2].re, t[0].im)),
        T::mul(tab[1].re, t[4].im),
    );

    t[0].re = T::sub(
        T::add(T::mul(tab[2].im, t[1].im), T::mul(tab[1].im, t[5].im)),
        T::mul(tab[0].im, t[3].im),
    );
    t[2].re = T::sub(
        T::add(T::mul(tab[0].im, t[5].im), T::mul(tab[2].im, t[3].im)),
        T::mul(tab[1].im, t[1].im),
    );
    t[4].re = T::add(
        T::add(T::mul(tab[2].im, t[5].im), T::mul(tab[1].im, t[3].im)),
        T::mul(tab[0].im, t[1].im),
    );
    t[0].im = T::add(
        T::add(T::mul(tab[0].im, t[1].re), T::mul(tab[1].im, t[3].re)),
        T::mul(tab[2].im, t[5].re),
    );
    t[2].im = T::sub(
        T::add(T::mul(tab[2].im, t[3].re), T::mul(tab[0].im, t[5].re)),
        T::mul(tab[1].im, t[1].re),
    );
    t[4].im = T::sub(
        T::add(T::mul(tab[2].im, t[1].re), T::mul(tab[1].im, t[5].re)),
        T::mul(tab[0].im, t[3].re),
    );

    bf!(T, t[1].re, z[0].re, z[0].re, t[4].re);
    bf!(T, t[3].re, z[1].re, z[1].re, t[2].re);
    bf!(T, t[5].re, z[2].re, z[2].re, t[0].re);
    bf!(T, t[1].im, z[0].im, z[0].im, t[0].im);
    bf!(T, t[3].im, z[1].im, z[1].im, t[2].im);
    bf!(T, t[5].im, z[2].im, z[2].im, t[4].im);

    out[stride].re = T::add(dc.re, z[0].re);
    out[stride].im = T::add(dc.im, t[1].im);
    out[2 * stride].re = T::add(dc.re, t[3].re);
    out[2 * stride].im = T::add(dc.im, z[1].im);
    out[3 * stride].re = T::add(dc.re, z[2].re);
    out[3 * stride].im = T::add(dc.im, t[5].im);
    out[4 * stride].re = T::add(dc.re, t[5].re);
    out[4 * stride].im = T::add(dc.im, z[2].im);
    out[5 * stride].re = T::add(dc.re, z[1].re);
    out[5 * stride].im = T::add(dc.im, t[3].im);
    out[6 * stride].re = T::add(dc.re, t[1].re);
    out[6 * stride].im = T::add(dc.im, z[0].im);
}

fn fft7_int(out: &mut [Cpx<i32>], inp: &[Cpx<i32>], stride: usize) {
    let t7 = &<i32 as TxSample>::tabs().t7;
    let tab = [
        Cpx::new(t7[0], t7[1]),
        Cpx::new(t7[2], t7[3]),
        Cpx::new(t7[4], t7[5]),
    ];
    let dc = inp[0];
    let mut t = [Cpx::default(); 6];
    let mut z = [Cpx::default(); 3];

    bf!(i32, t[1].re, t[0].re, inp[1].re, inp[6].re);
    bf!(i32, t[1].im, t[0].im, inp[1].im, inp[6].im);
    bf!(i32, t[3].re, t[2].re, inp[2].re, inp[5].re);
    bf!(i32, t[3].im, t[2].im, inp[2].im, inp[5].im);
    bf!(i32, t[5].re, t[4].re, inp[3].re, inp[4].re);
    bf!(i32, t[5].im, t[4].im, inp[3].im, inp[4].im);

    out[0].re = dc.re.wrapping_add(t[0].re).wrapping_add(t[2].re).wrapping_add(t[4].re);
    out[0].im = dc.im.wrapping_add(t[0].im).wrapping_add(t[2].im).wrapping_add(t[4].im);

    let mut mt = [0i64; 12];
    mt[0] = wsub(i64::from(tab[0].re) * i64::from(t[0].re), i64::from(tab[2].re) * i64::from(t[4].re));
    mt[1] = wsub(i64::from(tab[0].re) * i64::from(t[4].re), i64::from(tab[1].re) * i64::from(t[0].re));
    mt[2] = wsub(i64::from(tab[0].re) * i64::from(t[2].re), i64::from(tab[2].re) * i64::from(t[0].re));
    mt[3] = wsub(i64::from(tab[0].re) * i64::from(t[0].im), i64::from(tab[1].re) * i64::from(t[2].im));
    mt[4] = wsub(i64::from(tab[0].re) * i64::from(t[4].im), i64::from(tab[1].re) * i64::from(t[0].im));
    mt[5] = wsub(i64::from(tab[0].re) * i64::from(t[2].im), i64::from(tab[2].re) * i64::from(t[0].im));

    mt[6] = wadd(i64::from(tab[2].im) * i64::from(t[1].im), i64::from(tab[1].im) * i64::from(t[5].im));
    mt[7] = wadd(i64::from(tab[0].im) * i64::from(t[5].im), i64::from(tab[2].im) * i64::from(t[3].im));
    mt[8] = wadd(i64::from(tab[2].im) * i64::from(t[5].im), i64::from(tab[1].im) * i64::from(t[3].im));
    mt[9] = wadd(i64::from(tab[0].im) * i64::from(t[1].re), i64::from(tab[1].im) * i64::from(t[3].re));
    mt[10] = wadd(i64::from(tab[2].im) * i64::from(t[3].re), i64::from(tab[0].im) * i64::from(t[5].re));
    mt[11] = wadd(i64::from(tab[2].im) * i64::from(t[1].re), i64::from(tab[1].im) * i64::from(t[5].re));

    z[0].re = round31_sub(mt[0], i64::from(tab[1].re) * i64::from(t[2].re));
    z[1].re = round31_sub(mt[1], i64::from(tab[2].re) * i64::from(t[2].re));
    z[2].re = round31_sub(mt[2], i64::from(tab[1].re) * i64::from(t[4].re));
    z[0].im = round31_sub(mt[3], i64::from(tab[2].re) * i64::from(t[4].im));
    z[1].im = round31_sub(mt[4], i64::from(tab[2].re) * i64::from(t[2].im));
    z[2].im = round31_sub(mt[5], i64::from(tab[1].re) * i64::from(t[4].im));

    t[0].re = round31_sub(mt[6], i64::from(tab[0].im) * i64::from(t[3].im));
    t[2].re = round31_sub(mt[7], i64::from(tab[1].im) * i64::from(t[1].im));
    t[4].re = round31_add(mt[8], i64::from(tab[0].im) * i64::from(t[1].im));
    t[0].im = round31_add(mt[9], i64::from(tab[2].im) * i64::from(t[5].re));
    t[2].im = round31_sub(mt[10], i64::from(tab[1].im) * i64::from(t[1].re));
    t[4].im = round31_sub(mt[11], i64::from(tab[0].im) * i64::from(t[3].re));

    bf!(i32, t[1].re, z[0].re, z[0].re, t[4].re);
    bf!(i32, t[3].re, z[1].re, z[1].re, t[2].re);
    bf!(i32, t[5].re, z[2].re, z[2].re, t[0].re);
    bf!(i32, t[1].im, z[0].im, z[0].im, t[0].im);
    bf!(i32, t[3].im, z[1].im, z[1].im, t[2].im);
    bf!(i32, t[5].im, z[2].im, z[2].im, t[4].im);

    out[stride].re = dc.re.wrapping_add(z[0].re);
    out[stride].im = dc.im.wrapping_add(t[1].im);
    out[2 * stride].re = dc.re.wrapping_add(t[3].re);
    out[2 * stride].im = dc.im.wrapping_add(z[1].im);
    out[3 * stride].re = dc.re.wrapping_add(z[2].re);
    out[3 * stride].im = dc.im.wrapping_add(t[5].im);
    out[4 * stride].re = dc.re.wrapping_add(t[5].re);
    out[4 * stride].im = dc.im.wrapping_add(z[2].im);
    out[5 * stride].re = dc.re.wrapping_add(z[1].re);
    out[5 * stride].im = dc.im.wrapping_add(t[3].im);
    out[6 * stride].re = dc.re.wrapping_add(t[1].re);
    out[6 * stride].im = dc.im.wrapping_add(z[0].im);
}

#[inline]
fn round31(x: i64) -> i32 {
    (x.wrapping_add(0x4000_0000) >> 31) as i32
}

#[inline]
fn round31_add(a: i64, b: i64) -> i32 {
    round31((i128::from(a) + i128::from(b)) as i64)
}

#[inline]
fn round31_sub(a: i64, b: i64) -> i32 {
    round31((i128::from(a) - i128::from(b)) as i64)
}

#[inline]
fn wadd(a: i64, b: i64) -> i64 {
    a.wrapping_add(b)
}

#[inline]
fn wsub(a: i64, b: i64) -> i64 {
    a.wrapping_sub(b)
}

/// Real-valued `fft9` body (C `#else` branch).
fn fft9_real<T: TxOps>(out: &mut [Cpx<T>], inp: &[Cpx<T>], stride: usize) {
    let t9 = &T::tabs().t9;
    let tab = [
        Cpx::new(t9[0], t9[1]),
        Cpx::new(t9[2], t9[3]),
        Cpx::new(t9[4], t9[5]),
        Cpx::new(t9[6], t9[7]),
    ];
    let dc = inp[0];
    let mut t = [Cpx::default(); 16];
    let mut w = [Cpx::default(); 4];
    let mut x = [Cpx::default(); 5];
    let mut y = [Cpx::default(); 5];
    let mut z = [Cpx::default(); 2];

    bf!(T, t[1].re, t[0].re, inp[1].re, inp[8].re);
    bf!(T, t[1].im, t[0].im, inp[1].im, inp[8].im);
    bf!(T, t[3].re, t[2].re, inp[2].re, inp[7].re);
    bf!(T, t[3].im, t[2].im, inp[2].im, inp[7].im);
    bf!(T, t[5].re, t[4].re, inp[3].re, inp[6].re);
    bf!(T, t[5].im, t[4].im, inp[3].im, inp[6].im);
    bf!(T, t[7].re, t[6].re, inp[4].re, inp[5].re);
    bf!(T, t[7].im, t[6].im, inp[4].im, inp[5].im);

    w[0].re = T::sub(t[0].re, t[6].re);
    w[0].im = T::sub(t[0].im, t[6].im);
    w[1].re = T::sub(t[2].re, t[6].re);
    w[1].im = T::sub(t[2].im, t[6].im);
    w[2].re = T::sub(t[1].re, t[7].re);
    w[2].im = T::sub(t[1].im, t[7].im);
    w[3].re = T::add(t[3].re, t[7].re);
    w[3].im = T::add(t[3].im, t[7].im);

    z[0].re = T::add(dc.re, t[4].re);
    z[0].im = T::add(dc.im, t[4].im);

    z[1].re = T::add(T::add(t[0].re, t[2].re), t[6].re);
    z[1].im = T::add(T::add(t[0].im, t[2].im), t[6].im);

    out[0].re = T::add(z[0].re, z[1].re);
    out[0].im = T::add(z[0].im, z[1].im);

    y[3].re = T::mul(tab[0].im, T::add(T::sub(t[1].re, t[3].re), t[7].re));
    y[3].im = T::mul(tab[0].im, T::add(T::sub(t[1].im, t[3].im), t[7].im));

    x[3].re = T::add(z[0].re, T::mul(tab[0].re, z[1].re));
    x[3].im = T::add(z[0].im, T::mul(tab[0].re, z[1].im));
    z[0].re = T::add(dc.re, T::mul(tab[0].re, t[4].re));
    z[0].im = T::add(dc.im, T::mul(tab[0].re, t[4].im));

    x[1].re = T::add(T::mul(tab[1].re, w[0].re), T::mul(tab[2].im, w[1].re));
    x[1].im = T::add(T::mul(tab[1].re, w[0].im), T::mul(tab[2].im, w[1].im));
    x[2].re = T::sub(T::mul(tab[2].im, w[0].re), T::mul(tab[3].re, w[1].re));
    x[2].im = T::sub(T::mul(tab[2].im, w[0].im), T::mul(tab[3].re, w[1].im));
    y[1].re = T::add(T::mul(tab[1].im, w[2].re), T::mul(tab[2].re, w[3].re));
    y[1].im = T::add(T::mul(tab[1].im, w[2].im), T::mul(tab[2].re, w[3].im));
    y[2].re = T::sub(T::mul(tab[2].re, w[2].re), T::mul(tab[3].im, w[3].re));
    y[2].im = T::sub(T::mul(tab[2].re, w[2].im), T::mul(tab[3].im, w[3].im));

    y[0].re = T::mul(tab[0].im, t[5].re);
    y[0].im = T::mul(tab[0].im, t[5].im);

    x[4].re = T::add(x[1].re, x[2].re);
    x[4].im = T::add(x[1].im, x[2].im);

    y[4].re = T::sub(y[1].re, y[2].re);
    y[4].im = T::sub(y[1].im, y[2].im);
    x[1].re = T::add(z[0].re, x[1].re);
    x[1].im = T::add(z[0].im, x[1].im);
    y[1].re = T::add(y[0].re, y[1].re);
    y[1].im = T::add(y[0].im, y[1].im);
    x[2].re = T::add(z[0].re, x[2].re);
    x[2].im = T::add(z[0].im, x[2].im);
    y[2].re = T::sub(y[2].re, y[0].re);
    y[2].im = T::sub(y[2].im, y[0].im);
    x[4].re = T::sub(z[0].re, x[4].re);
    x[4].im = T::sub(z[0].im, x[4].im);
    y[4].re = T::sub(y[0].re, y[4].re);
    y[4].im = T::sub(y[0].im, y[4].im);

    out[stride] = Cpx::new(T::add(x[1].re, y[1].im), T::sub(x[1].im, y[1].re));
    out[2 * stride] = Cpx::new(T::add(x[2].re, y[2].im), T::sub(x[2].im, y[2].re));
    out[3 * stride] = Cpx::new(T::add(x[3].re, y[3].im), T::sub(x[3].im, y[3].re));
    out[4 * stride] = Cpx::new(T::add(x[4].re, y[4].im), T::sub(x[4].im, y[4].re));
    out[5 * stride] = Cpx::new(T::sub(x[4].re, y[4].im), T::add(x[4].im, y[4].re));
    out[6 * stride] = Cpx::new(T::sub(x[3].re, y[3].im), T::add(x[3].im, y[3].re));
    out[7 * stride] = Cpx::new(T::sub(x[2].re, y[2].im), T::add(x[2].im, y[2].re));
    out[8 * stride] = Cpx::new(T::sub(x[1].re, y[1].im), T::add(x[1].im, y[1].re));
}

fn fft9_int(out: &mut [Cpx<i32>], inp: &[Cpx<i32>], stride: usize, alias: bool) {
    let t9 = &<i32 as TxSample>::tabs().t9;
    let tab = [
        Cpx::new(t9[0], t9[1]),
        Cpx::new(t9[2], t9[3]),
        Cpx::new(t9[4], t9[5]),
        Cpx::new(t9[6], t9[7]),
    ];
    let dc = inp[0];
    let mut t = [Cpx::default(); 16];
    let mut w = [Cpx::default(); 4];
    let mut x = [Cpx::default(); 5];
    let mut y = [Cpx::default(); 5];
    let mut z = [Cpx::default(); 2];

    bf!(i32, t[1].re, t[0].re, inp[1].re, inp[8].re);
    bf!(i32, t[1].im, t[0].im, inp[1].im, inp[8].im);
    bf!(i32, t[3].re, t[2].re, inp[2].re, inp[7].re);
    bf!(i32, t[3].im, t[2].im, inp[2].im, inp[7].im);
    bf!(i32, t[5].re, t[4].re, inp[3].re, inp[6].re);
    bf!(i32, t[5].im, t[4].im, inp[3].im, inp[6].im);
    bf!(i32, t[7].re, t[6].re, inp[4].re, inp[5].re);
    bf!(i32, t[7].im, t[6].im, inp[4].im, inp[5].im);

    w[0].re = t[0].re.wrapping_sub(t[6].re);
    w[0].im = t[0].im.wrapping_sub(t[6].im);
    w[1].re = t[2].re.wrapping_sub(t[6].re);
    w[1].im = t[2].im.wrapping_sub(t[6].im);
    w[2].re = t[1].re.wrapping_sub(t[7].re);
    w[2].im = t[1].im.wrapping_sub(t[7].im);
    w[3].re = t[3].re.wrapping_add(t[7].re);
    w[3].im = t[3].im.wrapping_add(t[7].im);

    z[0].re = dc.re.wrapping_add(t[4].re);
    z[0].im = dc.im.wrapping_add(t[4].im);

    z[1].re = t[0].re.wrapping_add(t[2].re).wrapping_add(t[6].re);
    z[1].im = t[0].im.wrapping_add(t[2].im).wrapping_add(t[6].im);

    out[0].re = z[0].re.wrapping_add(z[1].re);
    out[0].im = z[0].im.wrapping_add(z[1].im);

    let mt0 = t[1].re.wrapping_sub(t[3].re).wrapping_add(t[7].re);
    let mt1 = t[1].im.wrapping_sub(t[3].im).wrapping_add(t[7].im);

    y[3].re = round31(i64::from(tab[0].im) * i64::from(mt0));
    y[3].im = round31(i64::from(tab[0].im) * i64::from(mt1));

    let m0 = round31(i64::from(tab[0].re) * i64::from(z[1].re));
    let m1 = round31(i64::from(tab[0].re) * i64::from(z[1].im));
    let m2 = round31(i64::from(tab[0].re) * i64::from(t[4].re));
    let m3 = round31(i64::from(tab[0].re) * i64::from(t[4].im));

    x[3].re = z[0].re.wrapping_add(m0);
    x[3].im = z[0].im.wrapping_add(m1);
    let in0 = if alias { out[0] } else { inp[0] };
    z[0].re = in0.re.wrapping_add(m2);
    z[0].im = in0.im.wrapping_add(m3);

    let a0 = i64::from(tab[1].re) * i64::from(w[0].re);
    let a1 = i64::from(tab[1].re) * i64::from(w[0].im);
    let a2 = i64::from(tab[2].im) * i64::from(w[0].re);
    let a3 = i64::from(tab[2].im) * i64::from(w[0].im);
    let a4 = i64::from(tab[1].im) * i64::from(w[2].re);
    let a5 = i64::from(tab[1].im) * i64::from(w[2].im);
    let a6 = i64::from(tab[2].re) * i64::from(w[2].re);
    let a7 = i64::from(tab[2].re) * i64::from(w[2].im);

    x[1].re = round31(a0 + i64::from(tab[2].im) * i64::from(w[1].re));
    x[1].im = round31(a1 + i64::from(tab[2].im) * i64::from(w[1].im));
    x[2].re = round31(a2 - i64::from(tab[3].re) * i64::from(w[1].re));
    x[2].im = round31(a3 - i64::from(tab[3].re) * i64::from(w[1].im));
    y[1].re = round31(a4 + i64::from(tab[2].re) * i64::from(w[3].re));
    y[1].im = round31(a5 + i64::from(tab[2].re) * i64::from(w[3].im));
    y[2].re = round31(a6 - i64::from(tab[3].im) * i64::from(w[3].re));
    y[2].im = round31(a7 - i64::from(tab[3].im) * i64::from(w[3].im));

    y[0].re = round31(i64::from(tab[0].im) * i64::from(t[5].re));
    y[0].im = round31(i64::from(tab[0].im) * i64::from(t[5].im));

    x[4].re = x[1].re.wrapping_add(x[2].re);
    x[4].im = x[1].im.wrapping_add(x[2].im);

    y[4].re = y[1].re.wrapping_sub(y[2].re);
    y[4].im = y[1].im.wrapping_sub(y[2].im);
    x[1].re = z[0].re.wrapping_add(x[1].re);
    x[1].im = z[0].im.wrapping_add(x[1].im);
    y[1].re = y[0].re.wrapping_add(y[1].re);
    y[1].im = y[0].im.wrapping_add(y[1].im);
    x[2].re = z[0].re.wrapping_add(x[2].re);
    x[2].im = z[0].im.wrapping_add(x[2].im);
    y[2].re = y[2].re.wrapping_sub(y[0].re);
    y[2].im = y[2].im.wrapping_sub(y[0].im);
    x[4].re = z[0].re.wrapping_sub(x[4].re);
    x[4].im = z[0].im.wrapping_sub(x[4].im);
    y[4].re = y[0].re.wrapping_sub(y[4].re);
    y[4].im = y[0].im.wrapping_sub(y[4].im);

    out[stride] = Cpx::new(x[1].re.wrapping_add(y[1].im), x[1].im.wrapping_sub(y[1].re));
    out[2 * stride] = Cpx::new(x[2].re.wrapping_add(y[2].im), x[2].im.wrapping_sub(y[2].re));
    out[3 * stride] = Cpx::new(x[3].re.wrapping_add(y[3].im), x[3].im.wrapping_sub(y[3].re));
    out[4 * stride] = Cpx::new(x[4].re.wrapping_add(y[4].im), x[4].im.wrapping_sub(y[4].re));
    out[5 * stride] = Cpx::new(x[4].re.wrapping_sub(y[4].im), x[4].im.wrapping_add(y[4].re));
    out[6 * stride] = Cpx::new(x[3].re.wrapping_sub(y[3].im), x[3].im.wrapping_add(y[3].re));
    out[7 * stride] = Cpx::new(x[2].re.wrapping_sub(y[2].im), x[2].im.wrapping_add(y[2].re));
    out[8 * stride] = Cpx::new(x[1].re.wrapping_sub(y[1].im), x[1].im.wrapping_add(y[1].re));
}

// ---------------------------------------------------------------------------
// FFT codelets
// ---------------------------------------------------------------------------

#[inline]
fn load_cpx<T: TxSample>(a: &[T], n: usize) -> Vec<Cpx<T>> {
    (0..n).map(|i| crate::tx::cx(a, i)).collect()
}

#[inline]
fn store_cpx<T: TxSample>(a: &mut [T], v: &[Cpx<T>]) {
    for (i, c) in v.iter().enumerate() {
        crate::tx::set_cx(a, i, *c);
    }
}

fn fft5<T: TxOps>(out: &mut [Cpx<T>], inp: &[Cpx<T>], stride: usize, d: [usize; 5]) {
    let tab = &T::tabs().t53;
    let mut z0 = [Cpx::default(); 4];
    let mut t = [Cpx::default(); 6];

    let dc = inp[0];
    bf!(T, t[1].im, t[0].re, inp[1].re, inp[4].re);
    bf!(T, t[1].re, t[0].im, inp[1].im, inp[4].im);
    bf!(T, t[3].im, t[2].re, inp[2].re, inp[3].re);
    bf!(T, t[3].re, t[2].im, inp[2].im, inp[3].im);

    out[d[0] * stride].re = T::add_wrap(T::add_wrap(dc.re, t[0].re), t[2].re);
    out[d[0] * stride].im = T::add_wrap(T::add_wrap(dc.im, t[0].im), t[2].im);

    let old_t0 = t[0].re;
    smul!(T, t[4].re, t[0].re, tab[0], tab[2], t[2].re, old_t0);
    let old_t0i = t[0].im;
    smul!(T, t[4].im, t[0].im, tab[0], tab[2], t[2].im, old_t0i);
    let old_t1 = t[1].re;
    cmul!(T, t[5].re, t[1].re, tab[4], tab[6], t[3].re, old_t1);
    let old_t1i = t[1].im;
    cmul!(T, t[5].im, t[1].im, tab[4], tab[6], t[3].im, old_t1i);

    bf!(T, z0[0].re, z0[3].re, t[0].re, t[1].re);
    bf!(T, z0[0].im, z0[3].im, t[0].im, t[1].im);
    bf!(T, z0[2].re, z0[1].re, t[4].re, t[5].re);
    bf!(T, z0[2].im, z0[1].im, t[4].im, t[5].im);

    out[d[1] * stride].re = T::add_wrap(dc.re, z0[3].re);
    out[d[1] * stride].im = T::add_wrap(dc.im, z0[0].im);
    out[d[2] * stride].re = T::add_wrap(dc.re, z0[2].re);
    out[d[2] * stride].im = T::add_wrap(dc.im, z0[1].im);
    out[d[3] * stride].re = T::add_wrap(dc.re, z0[1].re);
    out[d[3] * stride].im = T::add_wrap(dc.im, z0[2].im);
    out[d[4] * stride].re = T::add_wrap(dc.re, z0[0].re);
    out[d[4] * stride].im = T::add_wrap(dc.im, z0[3].im);
}

fn fft5_m1<T: TxOps>(out: &mut [Cpx<T>], inp: &[Cpx<T>], stride: usize) {
    fft5(out, inp, stride, [0, 6, 12, 3, 9]);
}

fn fft5_m2<T: TxOps>(out: &mut [Cpx<T>], inp: &[Cpx<T>], stride: usize) {
    fft5(out, inp, stride, [10, 1, 7, 13, 4]);
}

fn fft5_m3<T: TxOps>(out: &mut [Cpx<T>], inp: &[Cpx<T>], stride: usize) {
    fft5(out, inp, stride, [5, 11, 2, 8, 14]);
}

fn fft15<T: TxOps>(out: &mut [Cpx<T>], inp: &[Cpx<T>], stride: usize) {
    let mut tmp = [Cpx::default(); 15];
    for i in 0..5 {
        T::fft3(&mut tmp[i..], &inp[i * 3..i * 3 + 3], 5);
    }
    fft5_m1(out, &tmp[0..5], stride);
    fft5_m2(out, &tmp[5..10], stride);
    fft5_m3(out, &tmp[10..15], stride);
}

fn ff_tx_init_tabs<T: TxSample>(_len: i32) {
    let _ = T::tabs();
}

fn ff_tx_fft_factor_init<T: TxOps>(
    s: &mut TxContext<T>,
    _cd: &'static Codelet<T>,
    flags: u64,
    opts: Option<&CodeletOptions>,
    len: i32,
    _inv: bool,
    _scale: Option<ScaleVal>,
) -> i32 {
    ff_tx_init_tabs::<T>(len);
    if len == 15 {
        ff_tx_gen_pfa_input_map(s, opts, 3, 5)
    } else if flags & FF_TX_PRESHUFFLE != 0 {
        ff_tx_gen_default_map(s, opts)
    } else {
        0
    }
}

fn ff_tx_fft3<T: TxOps>(_s: &mut TxContext<T>, dst: &mut [T], src: &[T], stride: isize) {
    let str = (stride as usize) / std::mem::size_of::<Cpx<T>>();
    let maxc = (3 - 1) * str + 1;
    let mut o = load_cpx(dst, maxc);
    let i = load_cpx(src, 3);
    T::fft3(&mut o, &i, str);
    store_cpx(dst, &o);
}

fn ff_tx_fft5<T: TxOps>(_s: &mut TxContext<T>, dst: &mut [T], src: &[T], stride: isize) {
    let str = (stride as usize) / std::mem::size_of::<Cpx<T>>();
    let maxc = (5 - 1) * str + 1;
    let mut o = load_cpx(dst, maxc);
    let i = load_cpx(src, 5);
    fft5(&mut o, &i, str, [0, 1, 2, 3, 4]);
    store_cpx(dst, &o);
}

fn ff_tx_fft7<T: TxOps>(_s: &mut TxContext<T>, dst: &mut [T], src: &[T], stride: isize) {
    let str = (stride as usize) / std::mem::size_of::<Cpx<T>>();
    let maxc = (7 - 1) * str + 1;
    let mut o = load_cpx(dst, maxc);
    let i = load_cpx(src, 7);
    T::fft7(&mut o, &i, str);
    store_cpx(dst, &o);
}

fn ff_tx_fft9<T: TxOps>(_s: &mut TxContext<T>, dst: &mut [T], src: &[T], stride: isize) {
    let str = (stride as usize) / std::mem::size_of::<Cpx<T>>();
    let maxc = (9 - 1) * str + 1;
    let mut o = load_cpx(dst, maxc);
    let i = load_cpx(src, 9);
    T::fft9(&mut o, &i, str, _s.alias);
    store_cpx(dst, &o);
}

fn ff_tx_fft15<T: TxOps>(_s: &mut TxContext<T>, dst: &mut [T], src: &[T], stride: isize) {
    let str = (stride as usize) / std::mem::size_of::<Cpx<T>>();
    let maxc = (15 - 1) * str + 1;
    let mut o = load_cpx(dst, maxc);
    let i = load_cpx(src, 15);
    fft15(&mut o, &i, str);
    store_cpx(dst, &o);
}

/* --- split-radix power-of-two FFT codelets --- */

fn sr_combine<T: TxOps>(z: &mut [Cpx<T>], cos: &[T], len: usize) {
    let o1 = 2 * len;
    let o2 = 4 * len;
    let o3 = 6 * len;
    let mut zi = 0usize;
    let mut ci = 0usize;
    let mut wim: isize = (o1 - 7) as isize;
    let mut i = 0usize;
    while i < len {
        for k in [0usize, 2, 4, 6, 1, 3, 5, 7] {
            let (mut a0, mut a1, mut a2, mut a3) =
                (z[zi + k], z[zi + o1 + k], z[zi + o2 + k], z[zi + o3 + k]);
            transform(&mut a0, &mut a1, &mut a2, &mut a3, cos[ci + k], cos[(wim + 7 - k as isize) as usize]);
            z[zi + k] = a0;
            z[zi + o1 + k] = a1;
            z[zi + o2 + k] = a2;
            z[zi + o3 + k] = a3;
        }
        zi += 8;
        ci += 8;
        wim -= 8;
        i += 4;
    }
}

fn transform<T: TxOps>(
    a0: &mut Cpx<T>,
    a1: &mut Cpx<T>,
    a2: &mut Cpx<T>,
    a3: &mut Cpx<T>,
    wre: T,
    wim: T,
) {
    // The USample temporaries live in the caller in C; they are recreated
    // here per call, which is observationally identical because TRANSFORM's
    // BUTTERFLIES only reads the two CMUL results it just produced.
    let mut t = [T::USample::default(); 6];
    let (mut t0, mut t1) = (T::USample::default(), T::USample::default());
    T::cmul_us(&mut t0, &mut t1, a2.re, a2.im, wre, T::neg(wim));
    t[0] = t0;
    t[1] = t1;
    let (mut t4, mut t5) = (T::USample::default(), T::USample::default());
    T::cmul_us(&mut t4, &mut t5, a3.re, a3.im, wre, wim);
    t[4] = t4;
    t[5] = t5;
    butterflies(a0, a1, a2, a3, &mut t);
}

fn butterflies<T: TxOps>(
    a0: &mut Cpx<T>,
    a1: &mut Cpx<T>,
    a2: &mut Cpx<T>,
    a3: &mut Cpx<T>,
    t: &mut [T::USample; 6],
) {
    let r0 = a0.re;
    let i0 = a0.im;
    let r1 = a1.re;
    let i1 = a1.im;
    let (mut x, mut y) = (t[2], t[4]);
    T::us_bf(&mut x, &mut y, t[4], t[0]);
    t[2] = x;
    t[4] = y;
    T::self_bf_us(&mut a2.re, &mut a0.re, T::to_us(r0), t[4]);
    T::self_bf_us(&mut a3.im, &mut a1.im, T::to_us(i1), t[2]);
    let (mut x, mut y) = (t[3], t[5]);
    T::us_bf(&mut x, &mut y, t[1], t[5]);
    t[3] = x;
    t[5] = y;
    T::self_bf_us(&mut a3.re, &mut a1.re, T::to_us(r1), t[3]);
    T::self_bf_us(&mut a2.im, &mut a0.im, T::to_us(i0), t[5]);
}

fn fft2_ns<T: TxOps>(z: &mut [Cpx<T>]) {
    let mut tmp = Cpx::default();
    bf!(T, tmp.re, z[0].re, z[0].re, z[1].re);
    bf!(T, tmp.im, z[0].im, z[0].im, z[1].im);
    z[1] = tmp;
}

fn fft4_ns<T: TxOps>(z: &mut [Cpx<T>]) {
    let (t1, t2, t3, t4, t5, t6, t7, t8): (T, T, T, T, T, T, T, T);

    bf!(T, t3, t1, z[0].re, z[1].re);
    bf!(T, t8, t6, z[3].re, z[2].re);
    bf!(T, z[2].re, z[0].re, t1, t6);
    bf!(T, t4, t2, z[0].im, z[1].im);
    bf!(T, t7, t5, z[2].im, z[3].im);
    bf!(T, z[3].im, z[1].im, t4, t8);
    bf!(T, z[3].re, z[1].re, t3, t7);
    bf!(T, z[2].im, z[0].im, t2, t5);
}

fn fft8_ns<T: TxOps>(z: &mut [Cpx<T>]) {
    let cos = T::tabs().sr[0][1];
    fft4_ns(z);

    let mut t = [T::USample::default(); 6];
    let a = z[4].re;
    let b = T::neg(z[5].re);
    T::us_bf_self(&mut t[0], &mut z[5].re, a, b);
    let a = z[4].im;
    let b = T::neg(z[5].im);
    T::us_bf_self(&mut t[1], &mut z[5].im, a, b);
    let a = z[6].re;
    let b = T::neg(z[7].re);
    T::us_bf_self(&mut t[4], &mut z[7].re, a, b);
    let a = z[6].im;
    let b = T::neg(z[7].im);
    T::us_bf_self(&mut t[5], &mut z[7].im, a, b);

    {
        let (mut a0, mut a1, mut a2, mut a3) = (z[0], z[2], z[4], z[6]);
        butterflies(&mut a0, &mut a1, &mut a2, &mut a3, &mut t);
        z[0] = a0;
        z[2] = a1;
        z[4] = a2;
        z[6] = a3;
    }
    {
        let (mut a0, mut a1, mut a2, mut a3) = (z[1], z[3], z[5], z[7]);
        transform(&mut a0, &mut a1, &mut a2, &mut a3, cos, cos);
        z[1] = a0;
        z[3] = a1;
        z[5] = a2;
        z[7] = a3;
    }
}

fn fft16_ns<T: TxOps>(z: &mut [Cpx<T>]) {
    let cos = &T::tabs().sr[1];
    let cos_16_1 = cos[1];
    let cos_16_2 = cos[2];
    let cos_16_3 = cos[3];

    fft8_ns(&mut z[0..8]);
    fft4_ns(&mut z[8..12]);
    fft4_ns(&mut z[12..16]);

    let mut t = [T::USample::default(); 6];
    t[0] = T::to_us(z[8].re);
    t[1] = T::to_us(z[8].im);
    t[4] = T::to_us(z[12].re);
    t[5] = T::to_us(z[12].im);
    {
        let (mut a0, mut a1, mut a2, mut a3) = (z[0], z[4], z[8], z[12]);
        butterflies(&mut a0, &mut a1, &mut a2, &mut a3, &mut t);
        z[0] = a0;
        z[4] = a1;
        z[8] = a2;
        z[12] = a3;
    }
    {
        let (mut a0, mut a1, mut a2, mut a3) = (z[2], z[6], z[10], z[14]);
        transform(&mut a0, &mut a1, &mut a2, &mut a3, cos_16_2, cos_16_2);
        z[2] = a0;
        z[6] = a1;
        z[10] = a2;
        z[14] = a3;
    }
    {
        let (mut a0, mut a1, mut a2, mut a3) = (z[1], z[5], z[9], z[13]);
        transform(&mut a0, &mut a1, &mut a2, &mut a3, cos_16_1, cos_16_3);
        z[1] = a0;
        z[5] = a1;
        z[9] = a2;
        z[13] = a3;
    }
    {
        let (mut a0, mut a1, mut a2, mut a3) = (z[3], z[7], z[11], z[15]);
        transform(&mut a0, &mut a1, &mut a2, &mut a3, cos_16_3, cos_16_1);
        z[3] = a0;
        z[7] = a1;
        z[11] = a2;
        z[15] = a3;
    }
}

fn fft_sr_ns<T: TxOps>(n: usize, z: &mut [Cpx<T>]) {
    match n {
        2 => fft2_ns(z),
        4 => fft4_ns(z),
        8 => fft8_ns(z),
        16 => fft16_ns(z),
        _ => {
            fft_sr_ns(n / 2, &mut z[..n / 2]);
            fft_sr_ns(n / 4, &mut z[n / 2..n / 2 + n / 4]);
            fft_sr_ns(n / 4, &mut z[3 * n / 4..n]);
            let cos = &T::tabs().sr[(n.trailing_zeros() as usize) - 3];
            sr_combine(&mut z[..n], cos, n / 8);
        }
    }
}

fn ff_tx_fft_sr<T: TxOps>(_s: &mut TxContext<T>, dst: &mut [T], src: &[T], _stride: isize) {
    let n = _s.len as usize;
    let mut z = load_cpx(src, n);
    fft_sr_ns(n, &mut z);
    store_cpx(dst, &z);
}

fn ff_tx_fft_sr_codelet_init<T: TxOps>(
    s: &mut TxContext<T>,
    _cd: &'static Codelet<T>,
    _flags: u64,
    opts: Option<&CodeletOptions>,
    len: i32,
    _inv: bool,
    _scale: Option<ScaleVal>,
) -> i32 {
    ff_tx_init_tabs::<T>(len);
    ff_tx_gen_ptwo_revtab(s, opts)
}

fn ff_tx_fft_init<T: TxOps>(
    s: &mut TxContext<T>,
    _cd: &'static Codelet<T>,
    flags: u64,
    _opts: Option<&CodeletOptions>,
    len: i32,
    inv: bool,
    scale: Option<ScaleVal>,
) -> i32 {
    let is_inplace = flags & AV_TX_INPLACE != 0;
    let sub_opts = CodeletOptions {
        map_dir: if is_inplace { MapDir::Scatter } else { MapDir::Gather },
    };
    let flags = (flags & !FF_TX_OUT_OF_PLACE) | AV_TX_INPLACE | FF_TX_PRESHUFFLE;
    let ret = ff_tx_init_subtx(s, TxKind::Fft, flags, Some(&sub_opts), len, inv, scale);
    if ret != 0 {
        return ret;
    }
    if is_inplace {
        return ff_tx_gen_inplace_map(s, len);
    }
    0
}

fn ff_tx_fft_inplace_small_init<T: TxOps>(
    s: &mut TxContext<T>,
    cd: &'static Codelet<T>,
    flags: u64,
    opts: Option<&CodeletOptions>,
    len: i32,
    inv: bool,
    scale: Option<ScaleVal>,
) -> i32 {
    s.tmp = vec![T::default(); (len as usize) * 2];
    let flags = flags & !AV_TX_INPLACE;
    ff_tx_fft_init(s, cd, flags, opts, len, inv, scale)
}

fn ff_tx_fft<T: TxOps>(s: &mut TxContext<T>, dst: &mut [T], src: &[T], stride: isize) {
    let inplace = s.flags & AV_TX_INPLACE != 0;
    let len = s.len as usize;
    let map = s.sub[0].map.clone();
    let f = s.fn_[0].expect("fft subtransform");

    if inplace {
        s.tmp.resize(len * 2, T::default());
        for i in 0..len {
            let v = crate::tx::cx(src, map[i] as usize);
            crate::tx::set_cx(&mut s.tmp, i, v);
        }
        s.sub[0].alias = false;
        f(&mut s.sub[0], dst, &s.tmp, stride);
    } else {
        for i in 0..len {
            let v = crate::tx::cx(src, map[i] as usize);
            crate::tx::set_cx(dst, i, v);
        }
        let tmp = dst[..len * 2].to_vec();
        s.sub[0].alias = true;
        f(&mut s.sub[0], dst, &tmp, stride);
    }
}

fn ff_tx_fft_inplace<T: TxOps>(s: &mut TxContext<T>, dst: &mut [T], src: &[T], stride: isize) {
    let map = s.sub[0].map.clone();
    let inplace_idx = s.map.clone();
    let mut work = src.to_vec();

    let mut ip = 0usize;
    let mut src_idx = inplace_idx[ip];
    ip += 1;
    loop {
        let mut tmp = crate::tx::cx(&work, src_idx as usize);
        let mut dst_idx = map[src_idx as usize];
        loop {
            let old = crate::tx::cx(&work, dst_idx as usize);
            crate::tx::set_cx(&mut work, dst_idx as usize, tmp);
            tmp = old;
            dst_idx = map[dst_idx as usize];
            if dst_idx == src_idx {
                break;
            }
        }
        crate::tx::set_cx(&mut work, dst_idx as usize, tmp);
        src_idx = inplace_idx[ip];
        ip += 1;
        if src_idx == 0 {
            break;
        }
    }

    let f = s.fn_[0].expect("fft subtransform");
    f(&mut s.sub[0], dst, &work, stride);
}

fn ff_tx_fft_init_naive_small<T: TxOps>(
    s: &mut TxContext<T>,
    _cd: &'static Codelet<T>,
    _flags: u64,
    _opts: Option<&CodeletOptions>,
    len: i32,
    _inv: bool,
    _scale: Option<ScaleVal>,
) -> i32 {
    let phase = if s.inv { 2.0 * M_PI / f64::from(len) } else { -2.0 * M_PI / f64::from(len) };
    s.exp = vec![T::default(); (len as usize) * (len as usize) * 2];
    for i in 0..len {
        for j in 0..len {
            let factor = (phase * f64::from(i)) * f64::from(j);
            crate::tx::set_cx(
                &mut s.exp,
                (i * j) as usize,
                Cpx::new(T::rescale(factor.cos()), T::rescale(factor.sin())),
            );
        }
    }
    0
}

fn ff_tx_fft_naive<T: TxOps>(s: &mut TxContext<T>, dst: &mut [T], src: &[T], stride: isize) {
    let n = s.len as usize;
    let stride = (stride as usize) / std::mem::size_of::<Cpx<T>>();
    let phase = if s.inv { 2.0 * M_PI / n as f64 } else { -2.0 * M_PI / n as f64 };

    for i in 0..n {
        let mut tmp = Cpx::<T>::default();
        for j in 0..n {
            let factor = (phase * i as f64) * j as f64;
            let mult = Cpx::new(T::rescale(factor.cos()), T::rescale(factor.sin()));
            let mut res = Cpx::<T>::default();
            let sj = crate::tx::cx(src, j);
            cmul!(T, res.re, res.im, sj.re, sj.im, mult.re, mult.im);
            tmp.re = T::add(tmp.re, res.re);
            tmp.im = T::add(tmp.im, res.im);
        }
        crate::tx::set_cx(dst, i * stride, tmp);
    }
}

fn ff_tx_fft_naive_small<T: TxOps>(s: &mut TxContext<T>, dst: &mut [T], src: &[T], stride: isize) {
    let n = s.len as usize;
    let stride = (stride as usize) / std::mem::size_of::<Cpx<T>>();

    for i in 0..n {
        let mut tmp = Cpx::<T>::default();
        for j in 0..n {
            let mult = crate::tx::cx(&s.exp, i * j);
            let mut res = Cpx::<T>::default();
            let sj = crate::tx::cx(src, j);
            cmul!(T, res.re, res.im, sj.re, sj.im, mult.re, mult.im);
            tmp.re = T::add(tmp.re, res.re);
            tmp.im = T::add(tmp.im, res.im);
        }
        crate::tx::set_cx(dst, i * stride, tmp);
    }
}

fn ff_tx_fft_pfa_init<T: TxOps>(
    s: &mut TxContext<T>,
    _cd: &'static Codelet<T>,
    mut flags: u64,
    opts: Option<&CodeletOptions>,
    len: i32,
    inv: bool,
    scale: Option<ScaleVal>,
) -> i32 {
    let mut len_list = [0i32; crate::tx::TX_MAX_DECOMPOSITIONS];
    let mut ret = crate::tx::ff_tx_decompose_length::<T>(&mut len_list, TxKind::Fft, len, inv);
    if ret < 0 {
        return ret;
    }
    let ps = flags & FF_TX_PRESHUFFLE;
    let mut sub_opts = CodeletOptions { map_dir: MapDir::Gather };

    let mut success = false;
    for i in 0..ret as usize {
        let mut len1 = len_list[i];
        let mut len2 = len / len1;

        if len2 & (len2 - 1) != 0 {
            std::mem::swap(&mut len1, &mut len2);
        }

        crate::tx::ff_tx_clear_ctx(s);

        sub_opts.map_dir = MapDir::Gather;
        flags &= !AV_TX_INPLACE;
        flags |= FF_TX_OUT_OF_PLACE;
        flags |= FF_TX_PRESHUFFLE;
        ret = ff_tx_init_subtx(s, TxKind::Fft, flags, Some(&sub_opts), len1, inv, scale);

        if ret == crate::error::averror(ENOMEM) {
            return ret;
        } else if ret < 0 {
            flags &= !FF_TX_PRESHUFFLE;
            ret = ff_tx_init_subtx(s, TxKind::Fft, flags, Some(&sub_opts), len1, inv, scale);
            if ret == crate::error::averror(ENOMEM) {
                return ret;
            } else if ret < 0 {
                continue;
            }
        }

        sub_opts.map_dir = MapDir::Scatter;
        flags |= FF_TX_PRESHUFFLE;
        loop {
            flags &= !FF_TX_OUT_OF_PLACE;
            flags |= AV_TX_INPLACE;
            ret = ff_tx_init_subtx(s, TxKind::Fft, flags, Some(&sub_opts), len2, inv, scale);

            if ret == crate::error::averror(ENOMEM) {
                return ret;
            } else if ret < 0 {
                flags |= FF_TX_OUT_OF_PLACE;
                flags &= !AV_TX_INPLACE;
                ret = ff_tx_init_subtx(s, TxKind::Fft, flags, Some(&sub_opts), len2, inv, scale);
                if ret == crate::error::averror(ENOMEM) {
                    return ret;
                } else if ret < 0 {
                    if flags & FF_TX_PRESHUFFLE != 0 {
                        flags &= !FF_TX_PRESHUFFLE;
                        continue;
                    } else {
                        break;
                    }
                }
            }
            success = true;
            break;
        }
        if success {
            break;
        }
    }

    if ret < 0 {
        return ret;
    }

    let n0 = s.sub[0].len;
    let n1 = s.sub[1].len;
    ret = ff_tx_gen_compound_mapping(s, opts, false, n0, n1);
    if ret != 0 {
        return ret;
    }

    s.tmp = vec![T::default(); (len as usize) * 2];

    let sub0_map = s.sub[0].map.clone();
    let sub0_len = s.sub[0].len as usize;
    let mut tmpi = vec![0i32; sub0_len];
    let mut k = 0usize;
    while k < len as usize {
        tmpi.copy_from_slice(&s.map[k..k + sub0_len]);
        for i in 0..sub0_len {
            s.map[k + i] = tmpi[sub0_map[i] as usize];
        }
        k += sub0_len;
    }

    let extra_tmp_len = if s.sub[1].flags & AV_TX_INPLACE == 0 {
        len as usize
    } else if ps == 0 {
        s.sub[0].len as usize
    } else {
        0
    };
    if extra_tmp_len != 0 {
        s.exp = vec![T::default(); extra_tmp_len * 2];
    }

    0
}

fn ff_tx_fft_pfa<T: TxOps>(s: &mut TxContext<T>, dst: &mut [T], src: &[T], stride: isize) {
    let n = s.sub[0].len as usize;
    let m = s.sub[1].len as usize;
    let l = s.len as usize;
    let in_map = s.map.clone();
    let out_map: Vec<i32> = in_map[l..2 * l].to_vec();
    let sub_map = s.sub[1].map.clone();
    let stride = (stride as usize) / std::mem::size_of::<Cpx<T>>();
    let sub1_inplace = s.sub[1].flags & AV_TX_INPLACE != 0;
    let f0 = s.fn_[0].expect("pfa sub0");
    let f1 = s.fn_[1].expect("pfa sub1");

    let TxContext { sub, exp, tmp, .. } = s;

    for i in 0..m {
        for j in 0..n {
            let v = crate::tx::cx(src, in_map[i * n + j] as usize);
            crate::tx::set_cx(exp, j, v);
        }
        sub[0].alias = false;
        f0(
            &mut sub[0],
            &mut tmp[2 * sub_map[i] as usize..],
            exp,
            (m * std::mem::size_of::<Cpx<T>>()) as isize,
        );
    }

    for i in 0..n {
        let src_copy = tmp[2 * m * i..2 * m * (i + 1)].to_vec();
        let dst_off = 2 * m * i;
        sub[1].alias = sub1_inplace;
        if sub1_inplace {
            f1(
                &mut sub[1],
                &mut tmp[dst_off..],
                &src_copy,
                std::mem::size_of::<Cpx<T>>() as isize,
            );
        } else {
            f1(
                &mut sub[1],
                &mut exp[dst_off..],
                &src_copy,
                std::mem::size_of::<Cpx<T>>() as isize,
            );
        }
    }

    let tmp1: &[T] = if sub1_inplace { tmp } else { exp };
    for i in 0..l {
        let v = crate::tx::cx(tmp1, out_map[i] as usize);
        crate::tx::set_cx(dst, i * stride, v);
    }
}

fn ff_tx_fft_pfa_ns<T: TxOps>(s: &mut TxContext<T>, dst: &mut [T], src: &[T], stride: isize) {
    let n = s.sub[0].len as usize;
    let m = s.sub[1].len as usize;
    let l = s.len as usize;
    let in_map = s.map.clone();
    let out_map: Vec<i32> = in_map[l..2 * l].to_vec();
    let sub_map = s.sub[1].map.clone();
    let stride = (stride as usize) / std::mem::size_of::<Cpx<T>>();
    let sub1_inplace = s.sub[1].flags & AV_TX_INPLACE != 0;
    let f0 = s.fn_[0].expect("pfa sub0");
    let f1 = s.fn_[1].expect("pfa sub1");

    let TxContext { sub, exp, tmp, .. } = s;

    for i in 0..m {
        sub[0].alias = false;
        f0(
            &mut sub[0],
            &mut tmp[2 * sub_map[i] as usize..],
            &src[2 * i * n..],
            (m * std::mem::size_of::<Cpx<T>>()) as isize,
        );
    }

    for i in 0..n {
        let src_copy = tmp[2 * m * i..2 * m * (i + 1)].to_vec();
        let dst_off = 2 * m * i;
        sub[1].alias = sub1_inplace;
        if sub1_inplace {
            f1(
                &mut sub[1],
                &mut tmp[dst_off..],
                &src_copy,
                std::mem::size_of::<Cpx<T>>() as isize,
            );
        } else {
            f1(
                &mut sub[1],
                &mut exp[dst_off..],
                &src_copy,
                std::mem::size_of::<Cpx<T>>() as isize,
            );
        }
    }

    let tmp1: &[T] = if sub1_inplace { tmp } else { exp };
    for i in 0..l {
        let v = crate::tx::cx(tmp1, out_map[i] as usize);
        crate::tx::set_cx(dst, i * stride, v);
    }
}

// ---------------------------------------------------------------------------
// MDCT codelets
// ---------------------------------------------------------------------------

fn ff_tx_mdct_naive_init<T: TxOps>(
    s: &mut TxContext<T>,
    _cd: &'static Codelet<T>,
    _flags: u64,
    _opts: Option<&CodeletOptions>,
    _len: i32,
    _inv: bool,
    scale: Option<ScaleVal>,
) -> i32 {
    s.scale_d = T::get_scale(scale.expect("scale"));
    s.scale_f = s.scale_d as f32;
    0
}

fn ff_tx_mdct_naive_fwd<T: TxOps>(s: &mut TxContext<T>, dst: &mut [T], src: &[T], stride: isize) {
    let scale = s.scale_d;
    let len = s.len as usize;
    let stride = (stride as usize) / std::mem::size_of::<T>();
    let phase = M_PI / (4.0 * len as f64);

    for i in 0..len {
        let mut sum = 0.0f64;
        for j in 0..len * 2 {
            let a = (2 * j + 1 + len) * (2 * i + 1);
            sum += T::unscale(src[j]) * (a as f64 * phase).cos();
        }
        dst[i * stride] = T::rescale(sum * scale);
    }
}

fn ff_tx_mdct_naive_inv<T: TxOps>(s: &mut TxContext<T>, dst: &mut [T], src: &[T], stride: isize) {
    let scale = s.scale_d;
    let len = (s.len >> 1) as usize;
    let len2 = len * 2;
    let phase = M_PI / (4.0 * len2 as f64);
    let stride = (stride as usize) / std::mem::size_of::<T>();

    for i in 0..len {
        let mut sum_d = 0.0f64;
        let mut sum_u = 0.0f64;
        let i_d = phase * (4 * len - 2 * i - 1) as f64;
        let i_u = phase * (3 * len2 + 2 * i + 1) as f64;
        for j in 0..len2 {
            let a = (2 * j + 1) as f64;
            let a_d = (a * i_d).cos();
            let a_u = (a * i_u).cos();
            let val = T::unscale(src[j * stride]);
            sum_d += a_d * val;
            sum_u += a_u * val;
        }
        dst[i] = T::rescale(sum_d * scale);
        dst[i + len] = T::rescale(-sum_u * scale);
    }
}

fn ff_tx_mdct_init<T: TxOps>(
    s: &mut TxContext<T>,
    _cd: &'static Codelet<T>,
    mut flags: u64,
    _opts: Option<&CodeletOptions>,
    len: i32,
    inv: bool,
    scale: Option<ScaleVal>,
) -> i32 {
    let sub_opts = CodeletOptions {
        map_dir: if !inv { MapDir::Scatter } else { MapDir::Gather },
    };

    s.scale_d = T::get_scale(scale.expect("scale"));
    s.scale_f = s.scale_d as f32;

    flags &= !FF_TX_OUT_OF_PLACE;
    flags |= AV_TX_INPLACE;
    flags |= FF_TX_PRESHUFFLE;

    let mut ret = ff_tx_init_subtx(s, TxKind::Fft, flags, Some(&sub_opts), len >> 1, inv, scale);
    if ret != 0 {
        flags &= !FF_TX_PRESHUFFLE;
        ret = ff_tx_init_subtx(s, TxKind::Fft, flags, Some(&sub_opts), len >> 1, inv, scale);
        if ret != 0 {
            return ret;
        }
    }

    s.map = vec![0; (len >> 1) as usize];
    if s.sub[0].flags & FF_TX_PRESHUFFLE != 0 {
        let sub_map = s.sub[0].map.clone();
        s.map.copy_from_slice(&sub_map[..(len >> 1) as usize]);
    } else {
        for (i, m) in s.map.iter_mut().enumerate() {
            *m = i as i32;
        }
    }

    let pre = if inv { Some(s.map.clone()) } else { None };
    ret = ff_tx_mdct_gen_exp(s, pre.as_deref());
    if ret != 0 {
        return ret;
    }

    if inv {
        for i in 0..(s.len >> 1) as usize {
            s.map[i] <<= 1;
        }
    }

    0
}

fn ff_tx_mdct_fwd<T: TxOps>(s: &mut TxContext<T>, dst: &mut [T], src: &[T], stride: isize) {
    let len2 = (s.len >> 1) as usize;
    let len4 = (s.len >> 2) as usize;
    let len3 = len2 * 3;
    let sub_map = s.map.clone();
    let exp = s.exp.clone();
    let stride = (stride as usize) / std::mem::size_of::<T>();

    for i in 0..len2 {
        let k = 2 * i;
        let idx = sub_map[i] as usize;
        let (tr, ti) = if k < len2 {
            (
                T::fold(T::neg(src[len2 + k]), src[len2 - 1 - k]),
                T::fold(T::neg(src[len3 + k]), T::neg(src[len3 - 1 - k])),
            )
        } else {
            (
                T::fold(T::neg(src[len2 + k]), T::neg(src[5 * len2 - 1 - k])),
                T::fold(src[k - len2], T::neg(src[len3 - 1 - k])),
            )
        };
        let (d, m);
        let e = crate::tx::cx(&exp, i);
        cmul!(T, d, m, tr, ti, e.re, e.im);
        // C writes z[idx].im first (dre) then z[idx].re (dim).
        let mut zc = crate::tx::cx(dst, idx);
        zc.im = d;
        zc.re = m;
        crate::tx::set_cx(dst, idx, zc);
    }

    let f = s.fn_[0].expect("mdct sub");
    let mut zs: Vec<T> = dst[..2 * len2].to_vec();
    let zsrc = zs.clone();
    s.sub[0].alias = true;
    f(
        &mut s.sub[0],
        &mut zs,
        &zsrc,
        std::mem::size_of::<Cpx<T>>() as isize,
    );
    dst[..2 * len2].copy_from_slice(&zs);

    for i in 0..len4 {
        let i0 = len4 + i;
        let i1 = len4 - i - 1;
        let src1 = crate::tx::cx(dst, i1);
        let src0 = crate::tx::cx(dst, i0);
        let e0 = crate::tx::cx(&exp, i0);
        let e1 = crate::tx::cx(&exp, i1);

        let (d, m);
        cmul!(T, d, m, src0.re, src0.im, e0.im, e0.re);
        dst[2 * i1 * stride + stride] = d;
        dst[2 * i0 * stride] = m;

        let (d, m);
        cmul!(T, d, m, src1.re, src1.im, e1.im, e1.re);
        dst[2 * i0 * stride + stride] = d;
        dst[2 * i1 * stride] = m;
    }
}

fn ff_tx_mdct_inv<T: TxOps>(s: &mut TxContext<T>, dst: &mut [T], src: &[T], stride: isize) {
    let len2 = (s.len >> 1) as usize;
    let len4 = (s.len >> 2) as usize;
    let sub_map = s.map.clone();
    let exp = s.exp.clone();
    let stride = (stride as usize) / std::mem::size_of::<T>();

    for i in 0..len2 {
        let k = sub_map[i] as usize;
        let tmp = Cpx::new(src[(len2 * 2 - 1 - k) * stride], src[k * stride]);
        let e = crate::tx::cx(&exp, i);
        let mut zc = Cpx::default();
        cmul!(T, zc.re, zc.im, tmp.re, tmp.im, e.re, e.im);
        crate::tx::set_cx(dst, i, zc);
    }

    let f = s.fn_[0].expect("mdct sub");
    let mut zs: Vec<T> = dst[..2 * len2].to_vec();
    let zsrc = zs.clone();
    s.sub[0].alias = true;
    f(
        &mut s.sub[0],
        &mut zs,
        &zsrc,
        std::mem::size_of::<Cpx<T>>() as isize,
    );
    dst[..2 * len2].copy_from_slice(&zs);

    for i in 0..len4 {
        let i0 = len4 + i;
        let i1 = len4 - i - 1;
        let z1 = crate::tx::cx(dst, i1);
        let z0 = crate::tx::cx(dst, i0);
        let src1 = Cpx::new(z1.im, z1.re);
        let src0 = Cpx::new(z0.im, z0.re);
        let e0 = crate::tx::cx(&exp, len2 + i0);
        let e1 = crate::tx::cx(&exp, len2 + i1);

        let (d, m);
        cmul!(T, d, m, src1.re, src1.im, e1.im, e1.re);
        let mut zc = crate::tx::cx(dst, i1);
        zc.re = d;
        crate::tx::set_cx(dst, i1, zc);
        let mut zc = crate::tx::cx(dst, i0);
        zc.im = m;
        crate::tx::set_cx(dst, i0, zc);

        let (d, m);
        cmul!(T, d, m, src0.re, src0.im, e0.im, e0.re);
        let mut zc = crate::tx::cx(dst, i0);
        zc.re = d;
        crate::tx::set_cx(dst, i0, zc);
        let mut zc = crate::tx::cx(dst, i1);
        zc.im = m;
        crate::tx::set_cx(dst, i1, zc);
    }
}

fn ff_tx_mdct_inv_full_init<T: TxOps>(
    s: &mut TxContext<T>,
    _cd: &'static Codelet<T>,
    flags: u64,
    _opts: Option<&CodeletOptions>,
    len: i32,
    _inv: bool,
    scale: Option<ScaleVal>,
) -> i32 {
    s.scale_d = T::get_scale(scale.expect("scale"));
    s.scale_f = s.scale_d as f32;
    let flags = flags & !AV_TX_FULL_IMDCT;
    ff_tx_init_subtx(s, TxKind::Mdct, flags, None, len, true, scale)
}

fn ff_tx_mdct_inv_full<T: TxOps>(s: &mut TxContext<T>, dst: &mut [T], src: &[T], stride: isize) {
    let len = (s.len as usize) << 1;
    let len2 = len >> 1;
    let len4 = len >> 2;

    let f = s.fn_[0].expect("mdct sub");
    f(&mut s.sub[0], &mut dst[len4..], src, stride);

    let stride = (stride as usize) / std::mem::size_of::<T>();
    for i in 0..len4 {
        dst[i * stride] = T::neg(dst[(len2 - i - 1) * stride]);
        dst[(len - i - 1) * stride] = dst[(len2 + i) * stride];
    }
}

fn ff_tx_mdct_pfa_init<T: TxOps>(
    s: &mut TxContext<T>,
    cd: &'static Codelet<T>,
    mut flags: u64,
    opts: Option<&CodeletOptions>,
    len: i32,
    inv: bool,
    scale: Option<ScaleVal>,
) -> i32 {
    let sub_opts = CodeletOptions { map_dir: MapDir::Scatter };
    let len = len >> 1;
    let sub_len = len / cd.factors[0];

    s.scale_d = T::get_scale(scale.expect("scale"));
    s.scale_f = s.scale_d as f32;

    flags &= !FF_TX_OUT_OF_PLACE;
    flags |= AV_TX_INPLACE;
    flags |= FF_TX_PRESHUFFLE;

    let mut ret = ff_tx_init_subtx(s, TxKind::Fft, flags, Some(&sub_opts), sub_len, inv, scale);
    if ret != 0 {
        return ret;
    }

    ret = ff_tx_gen_compound_mapping(s, opts, s.inv, cd.factors[0], sub_len);
    if ret != 0 {
        return ret;
    }

    if cd.factors[0] == 15 {
        // TX_EMBED_INPUT_PFA_MAP(map, len, 3, 5)
        let mut mtmp = [0i32; 15];
        let mut k = 0usize;
        while k < len as usize {
            mtmp.copy_from_slice(&s.map[k..k + 15]);
            for m in 0..5 {
                for n in 0..3 {
                    s.map[k + m * 3 + n] = mtmp[(m * 3 + n * 5) % 15];
                }
            }
            k += 15;
        }
    }

    let pre = if inv { Some(s.map.clone()) } else { None };
    ret = ff_tx_mdct_gen_exp(s, pre.as_deref());
    if ret != 0 {
        return ret;
    }

    for i in 0..len as usize {
        s.map[i] <<= 1;
    }

    s.tmp = vec![T::default(); (len as usize) * 2];

    ff_tx_init_tabs::<T>(len / sub_len);

    0
}

fn fft_n<T: TxOps, const N: usize>(dst: &mut [T], inp: &[Cpx<T>], stride: usize) {
    // The codelet writes `out[d*stride]` (complex indices), so view the
    // touched region of the sample buffer as complex, transform it, and
    // write it back.
    let maxc = (N - 1) * stride + 1;
    let mut out: Vec<Cpx<T>> = (0..maxc).map(|i| crate::tx::cx(dst, i)).collect();
    if N == 3 {
        T::fft3(&mut out, inp, stride);
    } else if N == 5 {
        fft5(&mut out, inp, stride, [0, 1, 2, 3, 4]);
    } else if N == 7 {
        T::fft7(&mut out, inp, stride);
    } else if N == 9 {
        T::fft9(&mut out, inp, stride, false);
    } else {
        fft15(&mut out, inp, stride);
    }
    for (i, v) in out.iter().enumerate() {
        crate::tx::set_cx(dst, i, *v);
    }
}

fn mdct_pfa_inv<T: TxOps, const N: usize>(
    s: &mut TxContext<T>,
    dst: &mut [T],
    src: &[T],
    stride: isize,
) {
    let len4 = (s.len >> 2) as usize;
    let len2 = (s.len >> 1) as usize;
    let m = s.sub[0].len as usize;
    let in_map = s.map.clone();
    let out_map: Vec<i32> = in_map[N * m..].to_vec();
    let sub_map = s.sub[0].map.clone();
    let exp = s.exp.clone();
    let stride = (stride as usize) / std::mem::size_of::<T>();
    let in2_off = (N * m * 2 - 1) * stride;

    let mut fft_in = [Cpx::<T>::default(); N];
    let mut q = 0usize;
    let mut i = 0usize;
    while i < len2 {
        for j in 0..N {
            let k = in_map[q * N + j] as usize;
            let tmp = Cpx::new(src[in2_off - k * stride], src[k * stride]);
            let e = crate::tx::cx(&exp, q * N + j);
            cmul!(T, fft_in[j].re, fft_in[j].im, tmp.re, tmp.im, e.re, e.im);
        }
        let off = sub_map[q] as usize;
        fft_n::<T, N>(&mut s.tmp[2 * off..], &fft_in, m);
        q += 1;
        i += N;
    }

    let f = s.fn_[0].expect("mdct pfa sub");
    s.sub[0].alias = true;
    for i in 0..N {
        let src_copy = s.tmp[2 * m * i..2 * m * (i + 1)].to_vec();
        f(
            &mut s.sub[0],
            &mut s.tmp[2 * m * i..],
            &src_copy,
            std::mem::size_of::<Cpx<T>>() as isize,
        );
    }

    for i in 0..len4 {
        let i0 = len4 + i;
        let i1 = len4 - i - 1;
        let s0 = out_map[i0] as usize;
        let s1 = out_map[i1] as usize;
        let src1 = Cpx::new(s.tmp[2 * s1 + 1], s.tmp[2 * s1]);
        let src0 = Cpx::new(s.tmp[2 * s0 + 1], s.tmp[2 * s0]);
        let e0 = crate::tx::cx(&exp, len2 + i0);
        let e1 = crate::tx::cx(&exp, len2 + i1);

        let (d, m2);
        cmul!(T, d, m2, src1.re, src1.im, e1.im, e1.re);
        let mut zc = crate::tx::cx(dst, i1);
        zc.re = d;
        crate::tx::set_cx(dst, i1, zc);
        let mut zc = crate::tx::cx(dst, i0);
        zc.im = m2;
        crate::tx::set_cx(dst, i0, zc);

        let (d, m2);
        cmul!(T, d, m2, src0.re, src0.im, e0.im, e0.re);
        let mut zc = crate::tx::cx(dst, i0);
        zc.re = d;
        crate::tx::set_cx(dst, i0, zc);
        let mut zc = crate::tx::cx(dst, i1);
        zc.im = m2;
        crate::tx::set_cx(dst, i1, zc);
    }
}

fn mdct_pfa_fwd<T: TxOps, const N: usize>(
    s: &mut TxContext<T>,
    dst: &mut [T],
    src: &[T],
    stride: isize,
) {
    let m = s.sub[0].len as usize;
    let len4 = N * m;
    let len3 = len4 * 3;
    let len8 = (s.len >> 2) as usize;
    let in_map = s.map.clone();
    let out_map: Vec<i32> = in_map[N * m..].to_vec();
    let sub_map = s.sub[0].map.clone();
    let exp = s.exp.clone();
    let stride = (stride as usize) / std::mem::size_of::<T>();

    let mut fft_in = [Cpx::<T>::default(); N];
    for i in 0..m {
        for j in 0..N {
            let k = in_map[i * N + j] as usize;
            let (tr, ti) = if k < len4 {
                (
                    T::fold(T::neg(src[len4 + k]), src[len4 - 1 - k]),
                    T::fold(T::neg(src[len3 + k]), T::neg(src[len3 - 1 - k])),
                )
            } else {
                (
                    T::fold(T::neg(src[len4 + k]), T::neg(src[5 * len4 - 1 - k])),
                    T::fold(src[k - len4], T::neg(src[len3 - 1 - k])),
                )
            };
            let e = crate::tx::cx(&exp, k >> 1);
            // C: CMUL(fft_in[j].im, fft_in[j].re, ...) - dre is .im.
            cmul!(T, fft_in[j].im, fft_in[j].re, tr, ti, e.re, e.im);
        }
        let off = sub_map[i] as usize;
        fft_n::<T, N>(&mut s.tmp[2 * off..], &fft_in, m);
    }

    let f = s.fn_[0].expect("mdct pfa sub");
    s.sub[0].alias = true;
    for i in 0..N {
        let src_copy = s.tmp[2 * m * i..2 * m * (i + 1)].to_vec();
        f(
            &mut s.sub[0],
            &mut s.tmp[2 * m * i..],
            &src_copy,
            std::mem::size_of::<Cpx<T>>() as isize,
        );
    }

    for i in 0..len8 {
        let i0 = len8 + i;
        let i1 = len8 - i - 1;
        let s0 = out_map[i0] as usize;
        let s1 = out_map[i1] as usize;
        let src1 = Cpx::new(s.tmp[2 * s1], s.tmp[2 * s1 + 1]);
        let src0 = Cpx::new(s.tmp[2 * s0], s.tmp[2 * s0 + 1]);
        let e0 = crate::tx::cx(&exp, i0);
        let e1 = crate::tx::cx(&exp, i1);

        let (d, m2);
        cmul!(T, d, m2, src0.re, src0.im, e0.im, e0.re);
        dst[2 * i1 * stride + stride] = d;
        dst[2 * i0 * stride] = m2;

        let (d, m2);
        cmul!(T, d, m2, src1.re, src1.im, e1.im, e1.re);
        dst[2 * i0 * stride + stride] = d;
        dst[2 * i1 * stride] = m2;
    }
}

fn ff_tx_mdct_gen_exp<T: TxSample>(s: &mut TxContext<T>, pre_tab: Option<&[i32]>) -> i32 {
    let len4 = (s.len >> 1) as usize;
    let mut scale = s.scale_d;
    let theta = (if scale < 0.0 { len4 as f64 } else { 0.0 }) + 1.0 / 8.0;
    let alloc = if pre_tab.is_some() { 2 * len4 } else { len4 };

    s.exp = vec![T::default(); alloc * 2];

    scale = scale.abs().sqrt();
    let off = if pre_tab.is_some() { len4 } else { 0 };

    for i in 0..len4 {
        let alpha = M_PI_2 * (i as f64 + theta) / len4 as f64;
        crate::tx::set_cx(
            &mut s.exp,
            off + i,
            Cpx::new(T::rescale(alpha.cos() * scale), T::rescale(alpha.sin() * scale)),
        );
    }

    if let Some(pre) = pre_tab {
        for i in 0..len4 {
            let v = crate::tx::cx(&s.exp, len4 + pre[i] as usize);
            crate::tx::set_cx(&mut s.exp, i, v);
        }
    }

    0
}

// ---------------------------------------------------------------------------
// RDFT codelets
// ---------------------------------------------------------------------------

fn ff_tx_rdft_init<T: TxOps>(
    s: &mut TxContext<T>,
    _cd: &'static Codelet<T>,
    mut flags: u64,
    _opts: Option<&CodeletOptions>,
    len: i32,
    inv: bool,
    scale: Option<ScaleVal>,
) -> i32 {
    let r2r = flags & AV_TX_REAL_TO_REAL != 0;
    let len4 = (((len + 3) & !3) / 4) as usize;

    s.scale_d = T::get_scale(scale.expect("scale"));
    s.scale_f = s.scale_d as f32;

    flags &= !(AV_TX_REAL_TO_REAL | AV_TX_REAL_TO_IMAGINARY);

    let ret = ff_tx_init_subtx(s, TxKind::Fft, flags, None, len >> 1, inv, scale);
    if ret != 0 {
        return ret;
    }

    s.exp = vec![T::default(); (8 + 2 * len4) * 2];

    let f = 2.0 * M_PI / f64::from(len);
    let m = if inv { 2.0 * s.scale_d } else { s.scale_d };
    let invf = if inv { 1.0 } else { 0.0 };

    let mut ti = 0usize;
    s.exp[ti] = T::rescale(if inv { 0.5 } else { 1.0 } * m);
    ti += 1;
    s.exp[ti] = T::rescale(if inv { 0.5 * m } else { 1.0 * m });
    ti += 1;
    s.exp[ti] = T::rescale(m);
    ti += 1;
    s.exp[ti] = T::rescale(-m);
    ti += 1;
    s.exp[ti] = T::rescale((0.5 - 0.0) * m);
    ti += 1;
    if r2r {
        s.exp[ti] = T::from_f64(f64::from(1.0f32 / s.scale_f));
    } else {
        s.exp[ti] = T::rescale((0.0 - 0.5) * m);
    }
    ti += 1;
    s.exp[ti] = T::rescale((0.5 - invf) * m);
    ti += 1;
    s.exp[ti] = T::rescale(-(0.5 - invf) * m);
    ti += 1;

    for i in 0..len4 {
        s.exp[ti] = T::rescale((i as f64 * f).cos());
        ti += 1;
    }

    ti = len4 + 8;
    for i in 0..len4 {
        let v = T::rescale((((len - (i as i32) * 4) as f64) / 4.0 * f).cos());
        s.exp[ti] = T::mul(v, T::from_f64(if inv { 1.0 } else { -1.0 }));
        ti += 1;
    }

    0
}

fn rdft_complex<T: TxOps, const INV: bool>(
    s: &mut TxContext<T>,
    dst: &mut [T],
    src: &[T],
    _stride: isize,
) {
    let len2 = (s.len >> 1) as usize;
    let len4 = (s.len >> 2) as usize;
    let fact = s.exp.clone();

    let mut data: Vec<T> = if INV {
        let mut d = src[..2 * (len2 + 1)].to_vec();
        let v = crate::tx::cx(&d, len2).re;
        let mut c = crate::tx::cx(&d, 0);
        c.im = v;
        crate::tx::set_cx(&mut d, 0, c);
        d
    } else {
        let f = s.fn_[0].expect("rdft sub");
        f(
            &mut s.sub[0],
            dst,
            src,
            std::mem::size_of::<Cpx<T>>() as isize,
        );
        dst[..2 * (len2 + 1)].to_vec()
    };

    let mut t = [Cpx::<T>::default(); 3];
    t[0].re = crate::tx::cx(&data, 0).re;
    {
        let d = crate::tx::cx(&data, 0);
        let mut c = d;
        c.re = T::add(t[0].re, d.im);
        c.im = T::sub(t[0].re, d.im);
        crate::tx::set_cx(&mut data, 0, c);
    }
    {
        let d = crate::tx::cx(&data, 0);
        let mut c = d;
        c.re = T::mult(d.re, fact[0]);
        c.im = T::mult(d.im, fact[1]);
        crate::tx::set_cx(&mut data, 0, c);
    }
    {
        let d = crate::tx::cx(&data, len4);
        let mut c = d;
        c.re = T::mult(d.re, fact[2]);
        c.im = T::mult(d.im, fact[3]);
        crate::tx::set_cx(&mut data, len4, c);
    }

    for i in 1..len4 {
        let di = crate::tx::cx(&data, i);
        let dm = crate::tx::cx(&data, len2 - i);
        t[0].re = T::mult(T::add(di.re, dm.re), fact[4]);
        t[0].im = T::mult(T::sub(di.im, dm.im), fact[5]);
        t[1].re = T::mult(T::add(di.im, dm.im), fact[6]);
        t[1].im = T::mult(T::sub(di.re, dm.re), fact[7]);
        cmul!(T, t[2].re, t[2].im, t[1].re, t[1].im, fact[8 + i], fact[8 + len4 + i]);

        let mut ci = crate::tx::cx(&data, i);
        ci.re = T::add(t[0].re, t[2].re);
        ci.im = T::sub(t[2].im, t[0].im);
        crate::tx::set_cx(&mut data, i, ci);

        let mut cm = crate::tx::cx(&data, len2 - i);
        cm.re = T::sub(t[0].re, t[2].re);
        cm.im = T::add(t[2].im, t[0].im);
        crate::tx::set_cx(&mut data, len2 - i, cm);
    }

    if INV {
        let f = s.fn_[0].expect("rdft sub");
        f(
            &mut s.sub[0],
            dst,
            &data,
            std::mem::size_of::<Cpx<T>>() as isize,
        );
    } else {
        let v = crate::tx::cx(&data, 0).im;
        let mut cl = crate::tx::cx(&data, len2);
        cl.re = v;
        cl.im = T::default();
        crate::tx::set_cx(&mut data, len2, cl);
        let mut c0 = crate::tx::cx(&data, 0);
        c0.im = T::default();
        crate::tx::set_cx(&mut data, 0, c0);
        dst[..data.len()].copy_from_slice(&data);
    }
}

fn rdft_half<T: TxOps, const R2R: bool, const MOD2: bool>(
    s: &mut TxContext<T>,
    dst: &mut [T],
    src: &[T],
    _stride: isize,
) {
    let len = s.len as usize;
    let len2 = len >> 1;
    let len4 = len >> 2;
    let aligned_len4 = ((len + 3) & !3) / 4;
    let fact = s.exp.clone();

    let f = s.fn_[0].expect("rdft sub");
    f(
        &mut s.sub[0],
        dst,
        src,
        std::mem::size_of::<Cpx<T>>() as isize,
    );

    let mut tmp_dc = crate::tx::cx(dst, 0).re;
    {
        let d = crate::tx::cx(dst, 0);
        dst[0] = T::add(tmp_dc, d.im);
    }
    tmp_dc = T::sub(tmp_dc, crate::tx::cx(dst, 0).im);

    dst[0] = T::mult(crate::tx::cx(dst, 0).re, fact[0]);
    tmp_dc = T::mult(tmp_dc, fact[1]);
    {
        let mut d = crate::tx::cx(dst, len4);
        d.re = T::mult(d.re, fact[2]);
        crate::tx::set_cx(dst, len4, d);
    }

    let mut tmp_mid = T::default();
    if !MOD2 {
        let mut d = crate::tx::cx(dst, len4);
        d.im = T::mult(d.im, fact[3]);
        crate::tx::set_cx(dst, len4, d);
    } else {
        let sf = crate::tx::cx(dst, len4);
        let sl = crate::tx::cx(dst, len4 + 1);
        let tmp0 = if R2R {
            T::mult(T::add(sf.re, sl.re), fact[4])
        } else {
            T::mult(T::sub(sf.im, sl.im), fact[5])
        };
        let tmp1 = T::mult(T::add(sf.im, sl.im), fact[6]);
        let tmp2 = T::mult(T::sub(sf.re, sl.re), fact[7]);
        if R2R {
            let tmp3 = T::sub(
                T::mul(tmp1, fact[8 + len4]),
                T::mul(tmp2, fact[8 + len4 + aligned_len4]),
            );
            tmp_mid = T::sub(tmp0, tmp3);
        } else {
            let tmp3 = T::add(
                T::mul(tmp1, fact[8 + len4 + aligned_len4]),
                T::mul(tmp2, fact[8 + len4]),
            );
            tmp_mid = T::add(tmp0, tmp3);
        }
    }

    for i in 1..=len4 {
        let sf = crate::tx::cx(dst, i);
        let sl = crate::tx::cx(dst, len2 - i);
        let tmp0 = if R2R {
            T::mult(T::add(sf.re, sl.re), fact[4])
        } else {
            T::mult(T::sub(sf.im, sl.im), fact[5])
        };
        let tmp1 = T::mult(T::add(sf.im, sl.im), fact[6]);
        let tmp2 = T::mult(T::sub(sf.re, sl.re), fact[7]);
        if R2R {
            let tmp3 = T::sub(
                T::mul(tmp1, fact[8 + i]),
                T::mul(tmp2, fact[8 + aligned_len4 + i]),
            );
            dst[i] = T::add(tmp0, tmp3);
            dst[len - i] = T::sub(tmp0, tmp3);
        } else {
            let tmp3 = T::add(
                T::mul(tmp1, fact[8 + aligned_len4 + i]),
                T::mul(tmp2, fact[8 + i]),
            );
            dst[i - 1] = T::sub(tmp3, tmp0);
            dst[len - i - 1] = T::add(tmp0, tmp3);
        }
    }

    for i in 1..(len4 + usize::from(!R2R)) {
        dst[len2 - i] = dst[len - i];
    }

    if R2R {
        dst[len2] = tmp_dc;
        if MOD2 {
            dst[len4 + 1] = T::mul(tmp_mid, fact[5]);
        }
    } else if MOD2 {
        dst[len4] = tmp_mid;
    }
}

// ---------------------------------------------------------------------------
// DCT/DST codelets
// ---------------------------------------------------------------------------

fn ff_tx_dct_init<T: TxOps>(
    s: &mut TxContext<T>,
    _cd: &'static Codelet<T>,
    flags: u64,
    _opts: Option<&CodeletOptions>,
    len: i32,
    inv: bool,
    scale: Option<ScaleVal>,
) -> i32 {
    let mut len = len;
    let mut rsc = T::get_scale(scale.expect("scale"));

    if inv {
        len *= 2;
        s.len *= 2;
        rsc *= 0.5;
    }

    let ret = ff_tx_init_subtx(
        s,
        TxKind::Rdft,
        flags,
        None,
        len,
        inv,
        Some(T::make_scale(rsc)),
    );
    if ret != 0 {
        return ret;
    }

    s.exp = vec![T::default(); (len as usize / 2) * 3];

    let freq = M_PI / (f64::from(len) * 2.0);
    for i in 0..len as usize {
        s.exp[i] = T::rescale((i as f64 * freq).cos() * (if inv { 1.0 } else { 2.0 }));
    }

    if inv {
        for i in 0..(len as usize / 2) {
            s.exp[len as usize + i] = T::rescale(0.5 / (((2 * i + 1) as f64) * freq).sin());
        }
    } else {
        for i in 0..(len as usize / 2) {
            s.exp[len as usize + i] =
                T::rescale((((len - 2 * (i as i32) - 1) as f64) * freq).cos());
        }
    }

    0
}

fn ff_tx_dct2<T: TxOps>(s: &mut TxContext<T>, dst: &mut [T], src: &[T], _stride: isize) {
    let len = s.len as usize;
    let len2 = len >> 1;
    let exp = s.exp.clone();
    let mut srcw = src.to_vec();
    srcw.resize(len + 8, T::default());

    for i in 0..len2 {
        let in1 = srcw[i];
        let in2 = srcw[len - i - 1];
        let sv = exp[len + i];
        let (t1, t2) = T::dct2_pre(in1, in2, sv);
        srcw[i] = t1;
        srcw[len - i - 1] = t2;
    }

    let f = s.fn_[0].expect("dct sub");
    f(
        &mut s.sub[0],
        dst,
        &srcw,
        std::mem::size_of::<Cpx<T>>() as isize,
    );

    let mut next = dst[len];
    let mut i = len - 2;
    while i > 0 {
        let bre = dst[i];
        let bim = dst[i + 1];
        let (d, m);
        cmul!(T, d, m, exp[len - i], exp[i], bre, bim);
        dst[i] = m;
        dst[i + 1] = next;
        next = T::add(next, d);
        i -= 2;
    }

    dst[0] = T::dct_dc_mul(exp[0], dst[0]);
    dst[1] = next;
}

fn ff_tx_dct3<T: TxOps>(s: &mut TxContext<T>, dst: &mut [T], src: &[T], _stride: isize) {
    let len = s.len as usize;
    let len2 = len >> 1;
    let exp = s.exp.clone();
    let mut srcw = src.to_vec();
    srcw.resize(len + 2, T::default());

    srcw[len] = T::dct3_tmp2(srcw[len - 1]);

    let mut i = len - 2;
    while i >= 2 {
        let val1 = srcw[i];
        let val2 = T::sub(srcw[i - 1], srcw[i + 1]);
        let (d, m);
        cmul!(T, d, m, exp[len - i], exp[i], val1, val2);
        srcw[i + 1] = d;
        srcw[i] = m;
        i -= 2;
    }

    let f = s.fn_[0].expect("dct sub");
    // Upstream passes sizeof(float), even for double/int32.
    f(&mut s.sub[0], dst, &srcw, 4);

    for i in 0..len2 {
        let in1 = dst[i];
        let in2 = dst[len - i - 1];
        let c = exp[len + i];
        let (o1, o2) = T::dct3_post(in1, in2, c);
        dst[i] = o1;
        dst[len - i - 1] = o2;
    }
}

fn ff_tx_dcst_i_init<T: TxOps>(
    s: &mut TxContext<T>,
    cd: &'static Codelet<T>,
    mut flags: u64,
    _opts: Option<&CodeletOptions>,
    len: i32,
    inv: bool,
    scale: Option<ScaleVal>,
) -> i32 {
    let mut len = len;
    let mut rsc = T::get_scale(scale.expect("scale"));

    if inv {
        len *= 2;
        s.len *= 2;
        rsc *= 0.5;
    }

    flags |= if cd.kind == Some(TxKind::DctI) {
        AV_TX_REAL_TO_REAL
    } else {
        AV_TX_REAL_TO_IMAGINARY
    };

    let sub_len = (len - 1 + 2 * i32::from(cd.kind == Some(TxKind::DstI))) * 2;
    let ret = ff_tx_init_subtx(
        s,
        TxKind::Rdft,
        flags,
        None,
        sub_len,
        false,
        Some(T::make_scale(rsc)),
    );
    if ret != 0 {
        return ret;
    }

    s.tmp = vec![T::default(); (len as usize + 1) * 2 * 2];

    0
}

fn ff_tx_dct_i<T: TxOps>(s: &mut TxContext<T>, dst: &mut [T], src: &[T], stride: isize) {
    let len = (s.len - 1) as usize;
    let stride = (stride as usize) / std::mem::size_of::<T>();

    let mut tmp = s.tmp.clone();
    for i in 0..len {
        let v = src[i * stride];
        tmp[i] = v;
        tmp[2 * len - i] = v;
    }
    tmp[len] = src[len * stride];

    let f = s.fn_[0].expect("dct sub");
    f(&mut s.sub[0], dst, &tmp, std::mem::size_of::<T>() as isize);
}

fn ff_tx_dst_i<T: TxOps>(s: &mut TxContext<T>, dst: &mut [T], src: &[T], stride: isize) {
    let len = (s.len + 1) as usize;
    let stride = (stride as usize) / std::mem::size_of::<T>();

    let mut tmp = s.tmp.clone();
    tmp[0] = T::default();
    for i in 1..len {
        let a = src[(i - 1) * stride];
        tmp[i] = T::neg(a);
        tmp[2 * len - i] = a;
    }
    tmp[len] = T::default();

    let f = s.fn_[0].expect("dct sub");
    // Upstream passes sizeof(float), even for double/int32.
    f(&mut s.sub[0], dst, &tmp, 4);
}

// ---------------------------------------------------------------------------
// Shared twiddle tables
// ---------------------------------------------------------------------------

fn build_tabs<T: TxOps>() -> Tabs<T> {
    let mut sr = Vec::new();
    for log in 3..=17u32 {
        let len = 1usize << log;
        let freq = 2.0 * M_PI / len as f64;
        let mut tab = Vec::with_capacity(len / 4 + 1);
        for i in 0..len / 4 {
            tab.push(T::rescale((i as f64 * freq).cos()));
        }
        tab.push(T::default());
        sr.push(tab);
    }

    let mut t53 = vec![T::default(); 12];
    t53[0] = T::rescale((2.0 * M_PI / 5.0).cos());
    t53[1] = T::rescale((2.0 * M_PI / 5.0).cos());
    t53[2] = T::rescale((2.0 * M_PI / 10.0).cos());
    t53[3] = T::rescale((2.0 * M_PI / 10.0).cos());
    t53[4] = T::rescale((2.0 * M_PI / 5.0).sin());
    t53[5] = T::rescale((2.0 * M_PI / 5.0).sin());
    t53[6] = T::rescale((2.0 * M_PI / 10.0).sin());
    t53[7] = T::rescale((2.0 * M_PI / 10.0).sin());
    t53[8] = T::rescale((2.0 * M_PI / 12.0).cos());
    t53[9] = T::rescale((2.0 * M_PI / 12.0).cos());
    t53[10] = T::rescale((2.0 * M_PI / 6.0).cos());
    t53[11] = T::rescale((8.0 * M_PI / 6.0).cos());

    let mut t7 = vec![T::default(); 6];
    t7[0] = T::rescale((2.0 * M_PI / 7.0).cos());
    t7[1] = T::rescale((2.0 * M_PI / 7.0).sin());
    t7[2] = T::rescale((2.0 * M_PI / 28.0).sin());
    t7[3] = T::rescale((2.0 * M_PI / 28.0).cos());
    t7[4] = T::rescale((2.0 * M_PI / 14.0).cos());
    t7[5] = T::rescale((2.0 * M_PI / 14.0).sin());

    let mut t9 = vec![T::default(); 8];
    t9[0] = T::rescale((2.0 * M_PI / 3.0).cos());
    t9[1] = T::rescale((2.0 * M_PI / 3.0).sin());
    t9[2] = T::rescale((2.0 * M_PI / 9.0).cos());
    t9[3] = T::rescale((2.0 * M_PI / 9.0).sin());
    t9[4] = T::rescale((2.0 * M_PI / 36.0).cos());
    t9[5] = T::rescale((2.0 * M_PI / 36.0).sin());
    t9[6] = T::add(t9[2], t9[5]);
    t9[7] = T::sub(t9[3], t9[4]);

    Tabs { sr, t53, t7, t9 }
}

// ---------------------------------------------------------------------------
// Codelet tables
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn cd<T: TxOps>(
    base: &'static str,
    f: crate::tx::TxFn<T>,
    kind: TxKind,
    flags: u64,
    factors: &[i32],
    nb: i32,
    min: i32,
    max: i32,
    init: Option<crate::tx::TxInit<T>>,
    prio: i32,
) -> Codelet<T> {
    let mut c = Codelet::new(base, f, Some(kind), flags);
    for (i, &fa) in factors.iter().enumerate() {
        if i < crate::tx::TX_MAX_FACTORS {
            c.factors[i] = fa;
        }
    }
    c.nb_factors = nb;
    c.min_len = min;
    c.max_len = max;
    c.init = init;
    c.prio = prio;
    c
}

fn sr_cd<T: TxOps>(name: &'static str, n: i32) -> Codelet<T> {
    cd(
        name,
        ff_tx_fft_sr::<T>,
        TxKind::Fft,
        FF_TX_OUT_OF_PLACE | AV_TX_INPLACE | AV_TX_UNALIGNED | FF_TX_PRESHUFFLE,
        &[2],
        1,
        n,
        n,
        Some(ff_tx_fft_sr_codelet_init::<T>),
        FF_TX_PRIO_BASE,
    )
}

fn factor_ns<T: TxOps>(name: &'static str, f: crate::tx::TxFn<T>, n: i32) -> Codelet<T> {
    cd(
        name,
        f,
        TxKind::Fft,
        AV_TX_INPLACE | FF_TX_OUT_OF_PLACE | AV_TX_UNALIGNED | FF_TX_PRESHUFFLE,
        &[n],
        1,
        n,
        n,
        Some(ff_tx_fft_factor_init::<T>),
        FF_TX_PRIO_BASE,
    )
}

fn factor_fwd<T: TxOps>(name: &'static str, f: crate::tx::TxFn<T>, n: i32) -> Codelet<T> {
    cd(
        name,
        f,
        TxKind::Fft,
        AV_TX_INPLACE | FF_TX_OUT_OF_PLACE | AV_TX_UNALIGNED | FF_TX_FORWARD_ONLY,
        &[n],
        1,
        n,
        n,
        Some(ff_tx_fft_factor_init::<T>),
        FF_TX_PRIO_BASE,
    )
}

fn build_codelets<T: TxOps>() -> Vec<Codelet<T>> {
    let mut v: Vec<Codelet<T>> = Vec::new();

    /* Split-Radix codelets */
    v.push(sr_cd("fft2_ns", 2));
    v.push(sr_cd("fft4_ns", 4));
    v.push(sr_cd("fft8_ns", 8));
    v.push(sr_cd("fft16_ns", 16));
    let mut n = 32;
    while n <= 131072 {
        let name: &'static str = match n {
            32 => "fft32_ns",
            64 => "fft64_ns",
            128 => "fft128_ns",
            256 => "fft256_ns",
            512 => "fft512_ns",
            1024 => "fft1024_ns",
            2048 => "fft2048_ns",
            4096 => "fft4096_ns",
            8192 => "fft8192_ns",
            16384 => "fft16384_ns",
            32768 => "fft32768_ns",
            65536 => "fft65536_ns",
            _ => "fft131072_ns",
        };
        v.push(sr_cd(name, n));
        n <<= 1;
    }

    /* Prime factor codelets */
    v.push(factor_ns("fft3_ns", ff_tx_fft3::<T>, 3));
    v.push(factor_ns("fft5_ns", ff_tx_fft5::<T>, 5));
    v.push(factor_ns("fft7_ns", ff_tx_fft7::<T>, 7));
    v.push(factor_ns("fft9_ns", ff_tx_fft9::<T>, 9));
    v.push(factor_ns("fft15_ns", ff_tx_fft15::<T>, 15));

    /* We get these for free */
    v.push(factor_fwd("fft3_fwd", ff_tx_fft3::<T>, 3));
    v.push(factor_fwd("fft5_fwd", ff_tx_fft5::<T>, 5));
    v.push(factor_fwd("fft7_fwd", ff_tx_fft7::<T>, 7));
    v.push(factor_fwd("fft9_fwd", ff_tx_fft9::<T>, 9));

    /* Standalone transforms */
    v.push(cd(
        "fft",
        ff_tx_fft::<T>,
        TxKind::Fft,
        AV_TX_UNALIGNED | FF_TX_OUT_OF_PLACE,
        &[TX_FACTOR_ANY],
        1,
        2,
        TX_LEN_UNLIMITED,
        Some(ff_tx_fft_init::<T>),
        FF_TX_PRIO_BASE,
    ));
    v.push(cd(
        "fft_inplace",
        ff_tx_fft_inplace::<T>,
        TxKind::Fft,
        AV_TX_UNALIGNED | FF_TX_OUT_OF_PLACE | AV_TX_INPLACE,
        &[TX_FACTOR_ANY],
        1,
        2,
        TX_LEN_UNLIMITED,
        Some(ff_tx_fft_init::<T>),
        FF_TX_PRIO_BASE - 512,
    ));
    v.push(cd(
        "fft_inplace_small",
        ff_tx_fft::<T>,
        TxKind::Fft,
        AV_TX_UNALIGNED | FF_TX_OUT_OF_PLACE | AV_TX_INPLACE,
        &[TX_FACTOR_ANY],
        1,
        2,
        65536,
        Some(ff_tx_fft_inplace_small_init::<T>),
        FF_TX_PRIO_BASE - 256,
    ));
    v.push(cd(
        "fft_pfa",
        ff_tx_fft_pfa::<T>,
        TxKind::Fft,
        AV_TX_UNALIGNED | AV_TX_INPLACE | FF_TX_OUT_OF_PLACE,
        &[7, 5, 3, 2, TX_FACTOR_ANY],
        2,
        2 * 3,
        TX_LEN_UNLIMITED,
        Some(ff_tx_fft_pfa_init::<T>),
        FF_TX_PRIO_BASE,
    ));
    v.push(cd(
        "fft_pfa_ns",
        ff_tx_fft_pfa_ns::<T>,
        TxKind::Fft,
        AV_TX_UNALIGNED | AV_TX_INPLACE | FF_TX_OUT_OF_PLACE | FF_TX_PRESHUFFLE,
        &[7, 5, 3, 2, TX_FACTOR_ANY],
        2,
        2 * 3,
        TX_LEN_UNLIMITED,
        Some(ff_tx_fft_pfa_init::<T>),
        FF_TX_PRIO_BASE,
    ));
    v.push(cd(
        "fft_naive",
        ff_tx_fft_naive::<T>,
        TxKind::Fft,
        AV_TX_UNALIGNED | FF_TX_OUT_OF_PLACE,
        &[TX_FACTOR_ANY],
        1,
        2,
        TX_LEN_UNLIMITED,
        None,
        FF_TX_PRIO_MIN,
    ));
    v.push(cd(
        "fft_naive_small",
        ff_tx_fft_naive_small::<T>,
        TxKind::Fft,
        AV_TX_UNALIGNED | FF_TX_OUT_OF_PLACE,
        &[TX_FACTOR_ANY],
        1,
        2,
        1024,
        Some(ff_tx_fft_init_naive_small::<T>),
        FF_TX_PRIO_MIN / 2,
    ));

    v.push(cd(
        "mdct_fwd",
        ff_tx_mdct_fwd::<T>,
        TxKind::Mdct,
        AV_TX_UNALIGNED | FF_TX_OUT_OF_PLACE | FF_TX_FORWARD_ONLY,
        &[2, TX_FACTOR_ANY],
        2,
        2,
        TX_LEN_UNLIMITED,
        Some(ff_tx_mdct_init::<T>),
        FF_TX_PRIO_BASE,
    ));
    v.push(cd(
        "mdct_inv",
        ff_tx_mdct_inv::<T>,
        TxKind::Mdct,
        AV_TX_UNALIGNED | FF_TX_OUT_OF_PLACE | FF_TX_INVERSE_ONLY,
        &[2, TX_FACTOR_ANY],
        2,
        2,
        TX_LEN_UNLIMITED,
        Some(ff_tx_mdct_init::<T>),
        FF_TX_PRIO_BASE,
    ));

    // Each N is a distinct const-generic instantiation.
    v.push(mdct_pfa_cd::<T, 3>(false));
    v.push(mdct_pfa_cd::<T, 5>(false));
    v.push(mdct_pfa_cd::<T, 7>(false));
    v.push(mdct_pfa_cd::<T, 9>(false));
    v.push(mdct_pfa_cd::<T, 15>(false));
    v.push(mdct_pfa_cd::<T, 3>(true));
    v.push(mdct_pfa_cd::<T, 5>(true));
    v.push(mdct_pfa_cd::<T, 7>(true));
    v.push(mdct_pfa_cd::<T, 9>(true));
    v.push(mdct_pfa_cd::<T, 15>(true));

    v.push(cd(
        "mdct_naive_fwd",
        ff_tx_mdct_naive_fwd::<T>,
        TxKind::Mdct,
        AV_TX_UNALIGNED | FF_TX_OUT_OF_PLACE | FF_TX_FORWARD_ONLY,
        &[2, TX_FACTOR_ANY],
        2,
        2,
        TX_LEN_UNLIMITED,
        Some(ff_tx_mdct_naive_init::<T>),
        FF_TX_PRIO_MIN,
    ));
    v.push(cd(
        "mdct_naive_inv",
        ff_tx_mdct_naive_inv::<T>,
        TxKind::Mdct,
        AV_TX_UNALIGNED | FF_TX_OUT_OF_PLACE | FF_TX_INVERSE_ONLY,
        &[2, TX_FACTOR_ANY],
        2,
        2,
        TX_LEN_UNLIMITED,
        Some(ff_tx_mdct_naive_init::<T>),
        FF_TX_PRIO_MIN,
    ));
    v.push(cd(
        "mdct_inv_full",
        ff_tx_mdct_inv_full::<T>,
        TxKind::Mdct,
        AV_TX_UNALIGNED | AV_TX_INPLACE | FF_TX_OUT_OF_PLACE | AV_TX_FULL_IMDCT,
        &[2, TX_FACTOR_ANY],
        2,
        2,
        TX_LEN_UNLIMITED,
        Some(ff_tx_mdct_inv_full_init::<T>),
        FF_TX_PRIO_BASE,
    ));

    v.push(cd(
        "rdft_r2c",
        rdft_complex::<T, false>,
        TxKind::Rdft,
        AV_TX_UNALIGNED | AV_TX_INPLACE | FF_TX_OUT_OF_PLACE | FF_TX_FORWARD_ONLY,
        &[4, TX_FACTOR_ANY],
        2,
        4,
        TX_LEN_UNLIMITED,
        Some(ff_tx_rdft_init::<T>),
        FF_TX_PRIO_BASE,
    ));
    v.push(rdft_half_cd::<T, true, false>("rdft_r2r"));
    v.push(rdft_half_cd::<T, true, true>("rdft_r2r_mod2"));
    v.push(rdft_half_cd::<T, false, false>("rdft_r2i"));
    v.push(rdft_half_cd::<T, false, true>("rdft_r2i_mod2"));
    v.push(cd(
        "rdft_c2r",
        rdft_complex::<T, true>,
        TxKind::Rdft,
        AV_TX_UNALIGNED | AV_TX_INPLACE | FF_TX_OUT_OF_PLACE | FF_TX_INVERSE_ONLY,
        &[4, TX_FACTOR_ANY],
        2,
        4,
        TX_LEN_UNLIMITED,
        Some(ff_tx_rdft_init::<T>),
        FF_TX_PRIO_BASE,
    ));

    v.push(cd(
        "dctII",
        ff_tx_dct2::<T>,
        TxKind::Dct,
        AV_TX_UNALIGNED | AV_TX_INPLACE | FF_TX_OUT_OF_PLACE | FF_TX_FORWARD_ONLY,
        &[2, TX_FACTOR_ANY],
        0,
        2,
        TX_LEN_UNLIMITED,
        Some(ff_tx_dct_init::<T>),
        FF_TX_PRIO_BASE,
    ));
    v.push(cd(
        "dctIII",
        ff_tx_dct3::<T>,
        TxKind::Dct,
        AV_TX_UNALIGNED | AV_TX_INPLACE | FF_TX_OUT_OF_PLACE | FF_TX_INVERSE_ONLY,
        &[2, TX_FACTOR_ANY],
        0,
        2,
        TX_LEN_UNLIMITED,
        Some(ff_tx_dct_init::<T>),
        FF_TX_PRIO_BASE,
    ));
    v.push(cd(
        "dctI",
        ff_tx_dct_i::<T>,
        TxKind::DctI,
        AV_TX_UNALIGNED | AV_TX_INPLACE | FF_TX_OUT_OF_PLACE,
        &[2, TX_FACTOR_ANY],
        2,
        2,
        TX_LEN_UNLIMITED,
        Some(ff_tx_dcst_i_init::<T>),
        FF_TX_PRIO_BASE,
    ));
    v.push(cd(
        "dstI",
        ff_tx_dst_i::<T>,
        TxKind::DstI,
        AV_TX_UNALIGNED | AV_TX_INPLACE | FF_TX_OUT_OF_PLACE,
        &[2, TX_FACTOR_ANY],
        2,
        2,
        TX_LEN_UNLIMITED,
        Some(ff_tx_dcst_i_init::<T>),
        FF_TX_PRIO_BASE,
    ));

    v.push(null_codelet::<T>());
    v
}

fn mdct_pfa_cd<T: TxOps, const N: usize>(inverse: bool) -> Codelet<T> {
    let name: &'static str = match (N, inverse) {
        (3, false) => "mdct_pfa_3xM_fwd",
        (5, false) => "mdct_pfa_5xM_fwd",
        (7, false) => "mdct_pfa_7xM_fwd",
        (9, false) => "mdct_pfa_9xM_fwd",
        (15, false) => "mdct_pfa_15xM_fwd",
        (3, true) => "mdct_pfa_3xM_inv",
        (5, true) => "mdct_pfa_5xM_inv",
        (7, true) => "mdct_pfa_7xM_inv",
        (9, true) => "mdct_pfa_9xM_inv",
        _ => "mdct_pfa_15xM_inv",
    };
    let f: crate::tx::TxFn<T> = if inverse {
        mdct_pfa_inv::<T, N>
    } else {
        mdct_pfa_fwd::<T, N>
    };
    let flags = AV_TX_UNALIGNED
        | FF_TX_OUT_OF_PLACE
        | if inverse { FF_TX_INVERSE_ONLY } else { FF_TX_FORWARD_ONLY };
    cd(
        name,
        f,
        TxKind::Mdct,
        flags,
        &[N as i32, TX_FACTOR_ANY],
        2,
        N as i32 * 2,
        TX_LEN_UNLIMITED,
        Some(ff_tx_mdct_pfa_init::<T>),
        FF_TX_PRIO_BASE,
    )
}

fn rdft_half_cd<T: TxOps, const R2R: bool, const MOD2: bool>(name: &'static str) -> Codelet<T> {
    let mode = if R2R { AV_TX_REAL_TO_REAL } else { AV_TX_REAL_TO_IMAGINARY };
    let f1 = if MOD2 { 2 } else { 4 };
    cd(
        name,
        rdft_half::<T, R2R, MOD2>,
        TxKind::Rdft,
        AV_TX_UNALIGNED | AV_TX_INPLACE | mode | FF_TX_OUT_OF_PLACE | FF_TX_FORWARD_ONLY,
        &[f1, TX_FACTOR_ANY],
        2,
        f1,
        TX_LEN_UNLIMITED,
        Some(ff_tx_rdft_init::<T>),
        FF_TX_PRIO_BASE,
    )
}

// ---------------------------------------------------------------------------
// TxSample implementations (one per C instantiation)
// ---------------------------------------------------------------------------

impl TxSample for f32 {
    type USample = f32;
    const IS_INT32: bool = false;
    const SUFFIX: &'static str = "float";

    fn rescale(x: f64) -> Self {
        x as f32
    }
    fn unscale(x: Self) -> f64 {
        f64::from(x)
    }
    fn mult(x: Self, m: Self) -> Self {
        x * m
    }
    fn bf(x: &mut Self, y: &mut Self, a: Self, b: Self) {
        *x = a - b;
        *y = a + b;
    }
    fn cmul(dre: &mut Self, dim: &mut Self, are: Self, aim: Self, bre: Self, bim: Self) {
        *dre = are * bre - aim * bim;
        *dim = are * bim + aim * bre;
    }
    fn smul(dre: &mut Self, dim: &mut Self, are: Self, aim: Self, bre: Self, bim: Self) {
        *dre = are * bre - aim * bim;
        *dim = are * bim - aim * bre;
    }
    fn fold(a: Self, b: Self) -> Self {
        a + b
    }
    fn add_wrap(a: Self, b: Self) -> Self {
        a + b
    }
    fn make_scale(v: f64) -> ScaleVal {
        ScaleVal::F(v as f32)
    }
    fn get_scale(s: ScaleVal) -> f64 {
        f64::from(s.as_f32())
    }
    fn av_type(kind: TxKind) -> i32 {
        match kind {
            TxKind::Fft => 0,
            TxKind::Mdct => 1,
            TxKind::Rdft => 6,
            TxKind::Dct => 9,
            TxKind::DctI => 12,
            TxKind::DstI => 15,
        }
    }
    fn codelet_list() -> &'static [Codelet<f32>] {
        static LIST: OnceLock<Vec<Codelet<f32>>> = OnceLock::new();
        LIST.get_or_init(build_codelets::<f32>)
    }
    fn tabs() -> &'static Tabs<f32> {
        static TABS: OnceLock<Tabs<f32>> = OnceLock::new();
        TABS.get_or_init(build_tabs::<f32>)
    }
}

impl TxSample for f64 {
    type USample = f64;
    const IS_INT32: bool = false;
    const SUFFIX: &'static str = "double";

    fn rescale(x: f64) -> Self {
        x
    }
    fn unscale(x: Self) -> f64 {
        x
    }
    fn mult(x: Self, m: Self) -> Self {
        x * m
    }
    fn bf(x: &mut Self, y: &mut Self, a: Self, b: Self) {
        *x = a - b;
        *y = a + b;
    }
    fn cmul(dre: &mut Self, dim: &mut Self, are: Self, aim: Self, bre: Self, bim: Self) {
        *dre = are * bre - aim * bim;
        *dim = are * bim + aim * bre;
    }
    fn smul(dre: &mut Self, dim: &mut Self, are: Self, aim: Self, bre: Self, bim: Self) {
        *dre = are * bre - aim * bim;
        *dim = are * bim - aim * bre;
    }
    fn fold(a: Self, b: Self) -> Self {
        a + b
    }
    fn add_wrap(a: Self, b: Self) -> Self {
        a + b
    }
    fn make_scale(v: f64) -> ScaleVal {
        ScaleVal::D(v)
    }
    fn get_scale(s: ScaleVal) -> f64 {
        s.as_f64()
    }
    fn av_type(kind: TxKind) -> i32 {
        match kind {
            TxKind::Fft => 2,
            TxKind::Mdct => 3,
            TxKind::Rdft => 7,
            TxKind::Dct => 10,
            TxKind::DctI => 13,
            TxKind::DstI => 16,
        }
    }
    fn codelet_list() -> &'static [Codelet<f64>] {
        static LIST: OnceLock<Vec<Codelet<f64>>> = OnceLock::new();
        LIST.get_or_init(build_codelets::<f64>)
    }
    fn tabs() -> &'static Tabs<f64> {
        static TABS: OnceLock<Tabs<f64>> = OnceLock::new();
        TABS.get_or_init(build_tabs::<f64>)
    }
}

impl TxSample for i32 {
    type USample = u32;
    const IS_INT32: bool = true;
    const SUFFIX: &'static str = "int32";

    fn rescale(x: f64) -> Self {
        // C: av_clip64(llrintf((x) * 2147483648.0), INT32_MIN, INT32_MAX).
        // llrintf takes a float argument, so the double product is rounded to
        // float before the (nearest-even) integer conversion.
        let v = (x * 2147483648.0) as f32;
        let r = v.round_ties_even();
        if r < -2147483648.0 {
            i32::MIN
        } else if r > 2147483647.0 {
            i32::MAX
        } else {
            r as i32
        }
    }
    fn unscale(x: Self) -> f64 {
        f64::from(x) / 2147483648.0
    }
    fn mult(x: Self, m: Self) -> Self {
        round31(i64::from(x) * i64::from(m))
    }
    fn bf(x: &mut Self, y: &mut Self, a: Self, b: Self) {
        *x = a.wrapping_sub(b);
        *y = a.wrapping_add(b);
    }
    fn cmul(dre: &mut Self, dim: &mut Self, are: Self, aim: Self, bre: Self, bim: Self) {
        let accu = i64::from(bre)
            .wrapping_mul(i64::from(are))
            .wrapping_sub(i64::from(bim).wrapping_mul(i64::from(aim)));
        *dre = (accu.wrapping_add(0x4000_0000) >> 31) as i32;
        let accu = i64::from(bim)
            .wrapping_mul(i64::from(are))
            .wrapping_add(i64::from(bre).wrapping_mul(i64::from(aim)));
        *dim = (accu.wrapping_add(0x4000_0000) >> 31) as i32;
    }
    fn smul(dre: &mut Self, dim: &mut Self, are: Self, aim: Self, bre: Self, bim: Self) {
        let accu = i64::from(bre)
            .wrapping_mul(i64::from(are))
            .wrapping_sub(i64::from(bim).wrapping_mul(i64::from(aim)));
        *dre = (accu.wrapping_add(0x4000_0000) >> 31) as i32;
        let accu = i64::from(bim)
            .wrapping_mul(i64::from(are))
            .wrapping_sub(i64::from(bre).wrapping_mul(i64::from(aim)));
        *dim = (accu.wrapping_add(0x4000_0000) >> 31) as i32;
    }
    fn fold(a: Self, b: Self) -> Self {
        (((a as u32).wrapping_add(b as u32).wrapping_add(32)) as i32) >> 6
    }
    fn add_wrap(a: Self, b: Self) -> Self {
        a.wrapping_add(b)
    }
    fn make_scale(v: f64) -> ScaleVal {
        ScaleVal::F(v as f32)
    }
    fn get_scale(s: ScaleVal) -> f64 {
        f64::from(s.as_f32())
    }
    fn av_type(kind: TxKind) -> i32 {
        match kind {
            TxKind::Fft => 4,
            TxKind::Mdct => 5,
            TxKind::Rdft => 8,
            TxKind::Dct => 11,
            TxKind::DctI => 14,
            TxKind::DstI => 17,
        }
    }
    fn codelet_list() -> &'static [Codelet<i32>] {
        static LIST: OnceLock<Vec<Codelet<i32>>> = OnceLock::new();
        LIST.get_or_init(build_codelets::<i32>)
    }
    fn tabs() -> &'static Tabs<i32> {
        static TABS: OnceLock<Tabs<i32>> = OnceLock::new();
        TABS.get_or_init(build_tabs::<i32>)
    }
}

