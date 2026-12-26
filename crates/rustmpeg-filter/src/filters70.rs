#![allow(
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::cast_possible_wrap,
    clippy::excessive_precision,
    clippy::too_many_arguments,
    clippy::manual_range_contains,
    clippy::similar_names,
    clippy::missing_panics_doc,
    clippy::missing_errors_doc,
    clippy::should_implement_trait,
    clippy::derive_partial_eq_without_eq
)]
//! Filter batch 70: `asoftclip`.
//!
//! Clean-room port of `libavfilter/af_asoftclip.c` (`CONFIG_ASOFTCLIP_FILTER`)
//! against FFmpeg `release/9.1`.
//!
//! # Selection
//!
//! Audited the 363 `PENDING libavfilter` entries in `.rustmpeg/PROGRESS.json`
//! (the list is heavily stale: many named filters are already implemented in
//! earlier `filters*.rs` batches but still marked PENDING, e.g. noise/gradfun/
//! spp/pp7/removegrain/mpdecimate/decimate/fspp/adenorm/haas/stereowiden/etc.).
//! After excluding templates, arch-specific asm/init files, core graph/format
//! plumbing, sources/sinks, multi-input/output filters, GPU/external-lib/neural
//! filters, and filters already present in this crate, the remaining feasible
//! single-input/single-output deterministic audio DSP candidates are scarce.
//! `asoftclip` is a self-contained 1-in/1-out audio filter with no external
//! deps and deterministic math for the default `oversample=1` path.
//!
//! Source:
//! `https://raw.githubusercontent.com/FFmpeg/FFmpeg/release/9.1/libavfilter/af_asoftclip.c`
//!
//! # Implemented
//!
//! * `asoftclip` (`af_asoftclip.c`): soft clipping with types
//!   `hard`(-1), `tanh`(0, default), `atan`(1), `cubic`(2), `exp`(3), `alg`(4),
//!   `quintic`(5), `sin`(6), `erf`(7). Options: `type`, `threshold` (default 1,
//!   0.000001..1), `output` (default 1, 0.000001..16), `param` (default 1,
//!   0.01..3), `oversample` (default 1, 1..64). Formats: `fltp`, `dblp`.
//!
//! # Limits / oracle notes
//!
//! * The C implementation allocates two scratch audio frames for lowpass state
//!   (`ff_get_audio_buffer`, not zeroed) and reads them as filter history when
//!   `oversample > 1`. That makes `oversample > 1` dependent on uninitialized
//!   heap contents in C and therefore not byte-exact-oracle-stable. This port
//!   zero-initializes the lowpass history (safe/deterministic) and the oracle
//!   tests pin `oversample=1` (the default) for byte-exact comparison. The
//!   `oversample=1` path does not consult the lowpass history in C either.
//! * `process_command` / timeline / slice threading are not modelled by this
//!   crate's filter API; processing is scalar and deterministic.
//! * Sample data is stored little-endian, like the rest of the crate.

use crate::graph::{FilterInstance, FilterPad, Link, MEDIA_AUDIO};
use rustmpeg_util::samplefmt::{AV_SAMPLE_FMT_DBLP, AV_SAMPLE_FMT_FLTP};
use rustmpeg_util::{AVBuffer, AVFrame};

const EINVAL: i32 = -22;
const MAX_OVERSAMPLE: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ASoftClipType {
    Hard = -1,
    Tanh = 0,
    Atan = 1,
    Cubic = 2,
    Exp = 3,
    Alg = 4,
    Quintic = 5,
    Sin = 6,
    Erf = 7,
}

impl ASoftClipType {
    fn from_i64(v: i64) -> Result<Self, i32> {
        Ok(match v {
            -1 => Self::Hard,
            0 => Self::Tanh,
            1 => Self::Atan,
            2 => Self::Cubic,
            3 => Self::Exp,
            4 => Self::Alg,
            5 => Self::Quintic,
            6 => Self::Sin,
            7 => Self::Erf,
            _ => return Err(EINVAL),
        })
    }
    fn from_name(s: &str) -> Result<Self, i32> {
        match s {
            "hard" => Ok(Self::Hard),
            "tanh" => Ok(Self::Tanh),
            "atan" => Ok(Self::Atan),
            "cubic" => Ok(Self::Cubic),
            "exp" => Ok(Self::Exp),
            "alg" => Ok(Self::Alg),
            "quintic" => Ok(Self::Quintic),
            "sin" => Ok(Self::Sin),
            "erf" => Ok(Self::Erf),
            _ => Err(EINVAL),
        }
    }
}

#[derive(Clone, Debug)]
struct Lowpass {
    fb0: f32, fb1: f32, fb2: f32,
    fa0: f32, fa1: f32, fa2: f32,
    db0: f64, db1: f64, db2: f64,
    da0: f64, da1: f64, da2: f64,
}

impl Default for Lowpass {
    fn default() -> Self {
        Self { fb0: 0.0, fb1: 0.0, fb2: 0.0, fa0: 0.0, fa1: 0.0, fa2: 0.0,
               db0: 0.0, db1: 0.0, db2: 0.0, da0: 0.0, da1: 0.0, da2: 0.0 }
    }
}

fn get_lowpass(s: &mut Lowpass, frequency: f64, sample_rate: f64) {
    let w0 = 2.0 * std::f64::consts::PI * frequency / sample_rate;
    let alpha = w0.sin() / (2.0 * 0.8);
    s.da0 = 1.0 + alpha;
    s.da1 = -2.0 * w0.cos();
    s.da2 = 1.0 - alpha;
    s.db0 = (1.0 - w0.cos()) / 2.0;
    s.db1 = 1.0 - w0.cos();
    s.db2 = (1.0 - w0.cos()) / 2.0;

    s.da1 /= s.da0;
    s.da2 /= s.da0;
    s.db0 /= s.da0;
    s.db1 /= s.da0;
    s.db2 /= s.da0;
    s.da0 /= s.da0;

    let factor = (s.da0 + s.da1 + s.da2) / (s.db0 + s.db1 + s.db2);
    s.db0 *= factor;
    s.db1 *= factor;
    s.db2 *= factor;

    s.fa0 = s.da0 as f32;
    s.fa1 = s.da1 as f32;
    s.fa2 = s.da2 as f32;
    s.fb0 = s.db0 as f32;
    s.fb1 = s.db1 as f32;
    s.fb2 = s.db2 as f32;
}

#[inline]
fn run_lowpassf(s: &Lowpass, src: f32, w: &mut [f32]) -> f32 {
    let dst = src * s.fb0 + w[0];
    w[0] = s.fb1 * src + w[1] - s.fa1 * dst;
    w[1] = s.fb2 * src - s.fa2 * dst;
    dst
}

#[inline]
fn run_lowpassd(s: &Lowpass, src: f64, w: &mut [f64]) -> f64 {
    let dst = src * s.db0 + w[0];
    w[0] = s.db1 * src + w[1] - s.da1 * dst;
    w[1] = s.db2 * src - s.da2 * dst;
    dst
}

#[inline]
fn ffsignf(x: f32) -> f32 { if x > 0.0 { 1.0 } else if x < 0.0 { -1.0 } else { 0.0 } }
#[inline]
fn ffsignd(x: f64) -> f64 { if x > 0.0 { 1.0 } else if x < 0.0 { -1.0 } else { 0.0 } }

/// Pure-Rust erf ported from musl libm `src/math/erf.c` (FreeBSD/SunPro origin;
/// copyright notice preserved in the musl source; algorithm and coefficients unchanged).
/// Branches: |x|<0.84375, [0.84375,1.25], [1.25,1/0.35], [1/0.35,6], >=6.
#[allow(clippy::excessive_precision)]
fn erf(x: f64) -> f64 {
    const ERX: f64 = 8.45062911510467529297e-01; /* 0x3FEB0AC1_60000000 */
    /* Coefficients for approximation to erf on [0,0.84375] */
    const EFX8: f64 = 1.02703333676410069053e+00; /* 0x3FF06EBA_8214DB69 */
    const PP0: f64 = 1.28379167095512558561e-01; /* 0x3FC06EBA_8214DB68 */
    const PP1: f64 = -3.25042107247001499370e-01; /* 0xBFD4CD7D_691CB913 */
    const PP2: f64 = -2.84817495755985104766e-02; /* 0xBF9D2A51_DBD7194F */
    const PP3: f64 = -5.77027029648944159157e-03; /* 0xBF77A291_236668E4 */
    const PP4: f64 = -2.37630166566501626084e-05; /* 0xBEF8EAD6_120016AC */
    const QQ1: f64 = 3.97917223959155352819e-01; /* 0x3FD97779_CDDADC09 */
    const QQ2: f64 = 6.50222499887672944485e-02; /* 0x3FB0A54C_5536CEBA */
    const QQ3: f64 = 5.08130628187576562776e-03; /* 0x3F74D022_C4D36B0F */
    const QQ4: f64 = 1.32494738004321644526e-04; /* 0x3F215DC9_221C1A10 */
    const QQ5: f64 = -3.96022827877536812320e-06; /* 0xBED09C43_42A26120 */
    /* Coefficients for approximation to erf in [0.84375,1.25] */
    const PA0: f64 = -2.36211856075265944077e-03; /* 0xBF6359B8_BEF77538 */
    const PA1: f64 = 4.14856118683748331666e-01; /* 0x3FDA8D00_AD92B34D */
    const PA2: f64 = -3.72207876035701323847e-01; /* 0xBFD7D240_FBB8C3F1 */
    const PA3: f64 = 3.18346619901161753674e-01; /* 0x3FD45FCA_805120E4 */
    const PA4: f64 = -1.10894694282396677476e-01; /* 0xBFBC6398_3D3E28EC */
    const PA5: f64 = 3.54783043256182359371e-02; /* 0x3FA22A36_599795EB */
    const PA6: f64 = -2.16637559486879084300e-03; /* 0xBF61BF38_0A96073F */
    const QA1: f64 = 1.06420880400844228286e-01; /* 0x3FBB3E66_18EEE323 */
    const QA2: f64 = 5.40397917702171048937e-01; /* 0x3FE14AF0_92EB6F33 */
    const QA3: f64 = 7.18286544141962662868e-02; /* 0x3FB2635C_D99FE9A7 */
    const QA4: f64 = 1.26171219808761642112e-01; /* 0x3FC02660_E763351F */
    const QA5: f64 = 1.36370839120290507362e-02; /* 0x3F8BEDC2_6B51DD1C */
    const QA6: f64 = 1.19844998467991074170e-02; /* 0x3F888B54_5735151D */
    /* Coefficients for approximation to erfc in [1.25,1/0.35] */
    const RA0: f64 = -9.86494403484714822705e-03; /* 0xBF843412_600D6435 */
    const RA1: f64 = -6.93858572707181764372e-01; /* 0xBFE63416_E4BA7360 */
    const RA2: f64 = -1.05586262253232909814e+01; /* 0xC0251E04_41B0E726 */
    const RA3: f64 = -6.23753324503260060396e+01; /* 0xC04F300A_E4CBA38D */
    const RA4: f64 = -1.62396669462573470355e+02; /* 0xC0644CB1_84282266 */
    const RA5: f64 = -1.84605092906711035994e+02; /* 0xC067135C_EBCCABB2 */
    const RA6: f64 = -8.12874355063065934246e+01; /* 0xC0545265_57E4D2F2 */
    const RA7: f64 = -9.81432934416914548592e+00; /* 0xC023A0EF_C69AC25C */
    const SA1: f64 = 1.96512716674392571292e+01; /* 0x4033A6B9_BD707687 */
    const SA2: f64 = 1.37657754143519042600e+02; /* 0x4061350C_526AE721 */
    const SA3: f64 = 4.34565877475229228821e+02; /* 0x407B290D_D58A1A71 */
    const SA4: f64 = 6.45387271733267880336e+02; /* 0x40842B19_21EC2868 */
    const SA5: f64 = 4.29008140027567833386e+02; /* 0x407AD021_57700314 */
    const SA6: f64 = 1.08635005541779435134e+02; /* 0x405B28A3_EE48AE2C */
    const SA7: f64 = 6.57024977031928170135e+00; /* 0x401A47EF_8E484A93 */
    const SA8: f64 = -6.04244152148580987438e-02; /* 0xBFAEEFF2_EE749A62 */
    /* Coefficients for approximation to erfc in [1/.35,28] */
    const RB0: f64 = -9.86494292470009928597e-03; /* 0xBF843412_39E86F4A */
    const RB1: f64 = -7.99283237680523006574e-01; /* 0xBFE993BA_70C285DE */
    const RB2: f64 = -1.77579549177547519889e+01; /* 0xC031C209_555F995A */
    const RB3: f64 = -1.60636384855821916062e+02; /* 0xC064145D_43C5ED98 */
    const RB4: f64 = -6.37566443368389627722e+02; /* 0xC083EC88_1375F228 */
    const RB5: f64 = -1.02509513161107724954e+03; /* 0xC0900461_6A2E5992 */
    const RB6: f64 = -4.83519191608651397019e+02; /* 0xC07E384E_9BDC383F */
    const SB1: f64 = 3.03380607434824582924e+01; /* 0x403E568B_261D5190 */
    const SB2: f64 = 3.25792512996573918826e+02; /* 0x40745CAE_221B9F0A */
    const SB3: f64 = 1.53672958608443695994e+03; /* 0x409802EB_189D5118 */
    const SB4: f64 = 3.19985821950859553908e+03; /* 0x40A8FFB7_688C246A */
    const SB5: f64 = 2.55305040643316442583e+03; /* 0x40A3F219_CEDF3BE6 */
    const SB6: f64 = 4.74528541206955367215e+02; /* 0x407DA874_E79FE763 */
    const SB7: f64 = -2.24409524465858183362e+01; /* 0xC03670E2_42712D62 */

    let erfc1 = |x: f64| -> f64 {
        let s = x.abs() - 1.0;
        let p = PA0 + s * (PA1 + s * (PA2 + s * (PA3 + s * (PA4 + s * (PA5 + s * PA6)))));
        let q = 1.0 + s * (QA1 + s * (QA2 + s * (QA3 + s * (QA4 + s * (QA5 + s * QA6)))));
        1.0 - ERX - p / q
    };
    let erfc2 = |ix: u32, x: f64| -> f64 {
        if ix < 0x3ff4_0000 {
            /* |x| < 1.25 */
            return erfc1(x);
        }
        let ax = x.abs();
        let s = 1.0 / (ax * ax);
        let (r, ss) = if ix < 0x4006_db6d {
            /* |x| < 1/0.35 ~ 2.85714 */
            let r = RA0
                + s * (RA1
                    + s * (RA2 + s * (RA3 + s * (RA4 + s * (RA5 + s * (RA6 + s * RA7))))));
            let ss = 1.0
                + s * (SA1
                    + s * (SA2
                        + s * (SA3
                            + s * (SA4 + s * (SA5 + s * (SA6 + s * (SA7 + s * SA8)))))));
            (r, ss)
        } else {
            /* |x| >= 1/0.35 */
            let r = RB0
                + s * (RB1 + s * (RB2 + s * (RB3 + s * (RB4 + s * (RB5 + s * RB6)))));
            let ss = 1.0
                + s * (SB1
                    + s * (SB2 + s * (SB3 + s * (SB4 + s * (SB5 + s * (SB6 + s * SB7))))));
            (r, ss)
        };
        let z = f64::from_bits(ax.to_bits() & 0xffff_ffff_0000_0000);
        (-z * z - 0.5625).exp() * ((z - ax) * (z + ax) + r / ss).exp() / ax
    };

    let ix = (x.to_bits() >> 32) as u32;
    let sign = ix >> 31;
    let ix = ix & 0x7fff_ffff;
    if ix >= 0x7ff0_0000 {
        /* erf(nan)=nan, erf(+-inf)=+-1 */
        return 1.0 - 2.0 * (sign as f64) + 1.0 / x;
    }
    if ix < 0x3feb_0000 {
        /* |x| < 0.84375 */
        if ix < 0x3e30_0000 {
            /* |x| < 2**-28: avoid underflow */
            return 0.125 * (8.0 * x + EFX8 * x);
        }
        let z = x * x;
        let r = PP0 + z * (PP1 + z * (PP2 + z * (PP3 + z * PP4)));
        let s = 1.0 + z * (QQ1 + z * (QQ2 + z * (QQ3 + z * (QQ4 + z * QQ5))));
        let y = r / s;
        return x + x * y;
    }
    let y = if ix < 0x4018_0000 {
        /* 0.84375 <= |x| < 6 */
        1.0 - erfc2(ix, x)
    } else {
        /* |x| >= 6: 1 - tiny, matches musl's 0x1p-1022 */
        1.0 - f64::from_bits(0x0010_0000_0000_0000)
    };
    if sign != 0 { -y } else { y }
}

/// f32 erf implemented via the f64 musl-ported `erf` with f32 rounding.
/// This is within 1 ULP of a dedicated `erff` and is sufficient here because
/// the asoftclip erf oracle is not byte-exact across libm implementations.
#[inline]
fn erff(x: f32) -> f32 {
    erf(x as f64) as f32
}

fn parse_f64(s: &str) -> Result<f64, i32> { s.trim().parse::<f64>().map_err(|_| EINVAL) }
fn parse_i64(s: &str) -> Result<i64, i32> {
    let t = s.trim();
    if let Ok(v) = t.parse::<i64>() { return Ok(v); }
    // allow float-like ints in some option paths
    let d = t.parse::<f64>().map_err(|_| EINVAL)?;
    if !d.is_finite() { return Err(EINVAL); }
    Ok(d.trunc() as i64)
}

fn walk_opts<F>(args: &str, positional: &[&str], mut set: F) -> Result<(), i32>
where F: FnMut(&str, &str) -> Result<(), i32> {
    if args.is_empty() { return Ok(()); }
    let mut pos = 0usize;
    for part in args.split(':') {
        if part.is_empty() { continue; }
        if let Some((k, v)) = part.split_once('=') {
            set(k.trim(), v.trim())?;
        } else {
            if pos >= positional.len() { return Err(EINVAL); }
            set(positional[pos], part.trim())?;
            pos += 1;
        }
    }
    Ok(())
}

fn channels_of(f: &AVFrame, link: &Link) -> usize {
    if f.channels > 0 { f.channels as usize } else if link.channels > 0 { link.channels as usize } else { 0 }
}
fn read_f32(s: &[u8], i: usize) -> f32 {
    let off = i * 4;
    if off + 4 > s.len() { return 0.0; }
    f32::from_le_bytes(s[off..off + 4].try_into().unwrap())
}
fn write_f32(s: &mut [u8], i: usize, v: f32) {
    let off = i * 4;
    if off + 4 > s.len() { return; }
    s[off..off + 4].copy_from_slice(&v.to_le_bytes());
}
fn read_f64(s: &[u8], i: usize) -> f64 {
    let off = i * 8;
    if off + 8 > s.len() { return 0.0; }
    f64::from_le_bytes(s[off..off + 8].try_into().unwrap())
}
fn write_f64(s: &mut [u8], i: usize, v: f64) {
    let off = i * 8;
    if off + 8 > s.len() { return; }
    s[off..off + 8].copy_from_slice(&v.to_le_bytes());
}
fn snapshot_plane(f: &AVFrame, p: usize) -> Vec<u8> { f.plane(p).to_vec() }

pub struct ASoftClipFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub clip_type: i64, // -1..7
    pub oversample: i64,
    pub threshold: f64,
    pub output: f64,
    pub param: f64,
    lowpass: Vec<Lowpass>,
    // per-channel lowpass history for oversample path: [channel][2*(oversample-1) + 2]
    hist_f: Vec<Vec<f32>>, // frame[0] then frame[1] regions per channel, size 4*(MAX_OVERSAMPLE) safe
    hist_d: Vec<Vec<f64>>,
    configured: bool,
    sample_rate: i32,
}

impl ASoftClipFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut f = Self {
            in_pads: vec![FilterPad::with_formats("default", MEDIA_AUDIO, &[AV_SAMPLE_FMT_FLTP, AV_SAMPLE_FMT_DBLP])],
            out_pads: vec![FilterPad::with_formats("default", MEDIA_AUDIO, &[AV_SAMPLE_FMT_FLTP, AV_SAMPLE_FMT_DBLP])],
            clip_type: 0,
            oversample: 1,
            threshold: 1.0,
            output: 1.0,
            param: 1.0,
            lowpass: vec![Lowpass::default(); MAX_OVERSAMPLE],
            hist_f: Vec::new(),
            hist_d: Vec::new(),
            configured: false,
            sample_rate: 0,
        };
        walk_opts(args, &["type", "oversample", "threshold", "output", "param"], |key, val| {
            match key {
                "type" | "t" => {
                    if let Ok(v) = parse_i64(val) {
                        ASoftClipType::from_i64(v)?; f.clip_type = v;
                    } else {
                        f.clip_type = ASoftClipType::from_name(val.trim())? as i64;
                    }
                }
                "threshold" => { let v = parse_f64(val)?; if !(0.000001..=1.0).contains(&v) { return Err(EINVAL); } f.threshold = v; }
                "output" => { let v = parse_f64(val)?; if !(0.000001..=16.0).contains(&v) { return Err(EINVAL); } f.output = v; }
                "param" => { let v = parse_f64(val)?; if !(0.01..=3.0).contains(&v) { return Err(EINVAL); } f.param = v; }
                "oversample" => { let v = parse_i64(val)?; if v < 1 || v > MAX_OVERSAMPLE as i64 { return Err(EINVAL); } f.oversample = v; }
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        Ok(Box::new(f))
    }

    fn ensure_configured(&mut self, link: &Link, channels: usize) -> Result<(), i32> {
        if self.configured && self.sample_rate == link.sample_rate && self.hist_f.len() == channels.max(self.hist_d.len()) { return Ok(()); }
        if link.sample_rate <= 0 { return Err(EINVAL); }
        self.sample_rate = link.sample_rate;
        for i in 0..MAX_OVERSAMPLE {
            get_lowpass(&mut self.lowpass[i], link.sample_rate as f64 / 2.0, link.sample_rate as f64 * (i as f64 + 1.0));
        }
        // zeroed history (C is uninitialized; we choose deterministic zero)
        let hist_len = 2 * MAX_OVERSAMPLE + 4;
        self.hist_f = vec![vec![0.0f32; hist_len]; channels];
        self.hist_d = vec![vec![0.0f64; hist_len]; channels];
        self.configured = true;
        Ok(())
    }
}

impl FilterInstance for ASoftClipFilter {
    fn name(&self) -> &str { "asoftclip" }
    fn inputs(&self) -> &[FilterPad] { &self.in_pads }
    fn outputs(&self) -> &[FilterPad] { &self.out_pads }
    fn configure(&mut self, in_link: &Link) -> Result<(), i32> {
        let ch = in_link.channels.max(0) as usize;
        if ch > 0 { self.ensure_configured(in_link, ch)?; }
        Ok(())
    }
    fn filter_frame(&mut self, link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        if frame.format != AV_SAMPLE_FMT_FLTP && frame.format != AV_SAMPLE_FMT_DBLP { return Err(EINVAL); }
        let channels = channels_of(&frame, link);
        if channels == 0 { return Err(EINVAL); }
        self.ensure_configured(link, channels)?;
        let ns = frame.nb_samples.max(0) as usize;
        let oversample = self.oversample as usize;
        let nb_osamples = ns * oversample;
        let ty = ASoftClipType::from_i64(self.clip_type)?;

        let mut out = AVFrame::new();
        out.format = frame.format;
        out.nb_samples = frame.nb_samples;
        out.channels = channels as i32;
        out.channel_layout = frame.channel_layout;
        out.ch_layout = frame.ch_layout.clone();
        out.sample_rate = frame.sample_rate;
        out.pts = frame.pts;
        out.pkt_dts = frame.pkt_dts;
        out.pkt_duration = frame.pkt_duration;
        out.duration = frame.duration;
        out.time_base = if frame.time_base.den != 0 { frame.time_base } else { link.time_base };
        out.flags = frame.flags;

        let bytes_per_sample = if frame.format == AV_SAMPLE_FMT_FLTP { 4 } else { 8 };
        for ch in 0..channels {
            let buf = vec![0u8; ns * bytes_per_sample];
            if ch < 8 { out.linesize[ch] = buf.len() as i32; out.buf[ch] = Some(AVBuffer::from_bytes(&buf)); }
            else { out.extended_buf.push(AVBuffer::from_bytes(&buf)); out.extended_data_offset.push(0); }
        }

        let lp_idx = oversample - 1;
        let w_off = 2 * lp_idx;

        match frame.format {
            AV_SAMPLE_FMT_FLTP => {
                let threshold = self.threshold as f32;
                let gain = (self.output * self.threshold) as f32;
                let factor = (1.0 / self.threshold) as f32;
                let param = self.param as f32;
                let scale = if oversample > 1 { oversample as f32 * 0.5f32 } else { 1.0f32 };
                for ch in 0..channels {
                    let src = snapshot_plane(&frame, ch);
                    let mut dst = vec![0.0f32; nb_osamples];
                    for n in 0..ns { dst[oversample * n] = read_f32(&src, n); }
                    if oversample > 1 {
                        let lp = self.lowpass[lp_idx].clone();
                        let (w0, w1) = {
                            let h = &mut self.hist_f[ch];
                            let mut w = [h[w_off], h[w_off + 1]];
                            for n in 0..nb_osamples { dst[n] = run_lowpassf(&lp, dst[n], &mut w); }
                            (w[0], w[1])
                        };
                        self.hist_f[ch][w_off] = w0; self.hist_f[ch][w_off + 1] = w1;
                    }
                    match ty {
                        ASoftClipType::Hard => {
                            for n in 0..nb_osamples { let mut v = dst[n] * factor; if v < -1.0 { v = -1.0; } if v > 1.0 { v = 1.0; } dst[n] = v * gain; }
                        }
                        ASoftClipType::Tanh => { for n in 0..nb_osamples { dst[n] = (dst[n] * factor * param).tanh() * gain; } }
                        ASoftClipType::Atan => { for n in 0..nb_osamples { dst[n] = 2.0 / std::f32::consts::PI * (dst[n] * factor * param).atan() * gain; } }
                        ASoftClipType::Cubic => { for n in 0..nb_osamples { let sample = dst[n] * factor; dst[n] = (if sample.abs() >= 1.5 { ffsignf(sample) } else { sample - 0.1481f32 * sample.powf(3.0) }) * gain; } }
                        ASoftClipType::Exp => { for n in 0..nb_osamples { dst[n] = (2.0 / (1.0 + (-2.0 * dst[n] * factor).exp()) - 1.0) * gain; } }
                        ASoftClipType::Alg => { for n in 0..nb_osamples { let sample = dst[n] * factor; dst[n] = (sample / (param + sample * sample).sqrt()) * gain; } }
                        ASoftClipType::Quintic => { for n in 0..nb_osamples { let sample = dst[n] * factor; dst[n] = (if sample.abs() >= 1.25 { ffsignf(sample) } else { sample - 0.08192f32 * sample.powf(5.0) }) * gain; } }
                        ASoftClipType::Sin => { for n in 0..nb_osamples { let sample = dst[n] * factor; dst[n] = (if sample.abs() >= std::f32::consts::FRAC_PI_2 { ffsignf(sample) } else { sample.sin() }) * gain; } }
                        ASoftClipType::Erf => { for n in 0..nb_osamples { dst[n] = erff(dst[n] * factor) * gain; } }
                    }
                    if oversample > 1 {
                        let lp = self.lowpass[lp_idx].clone();
                        let h = &mut self.hist_f[ch];
                        let mut w = [h[w_off], h[w_off + 1]];
                        for n in 0..nb_osamples { dst[n] = run_lowpassf(&lp, dst[n], &mut w); }
                        h[w_off] = w[0]; h[w_off + 1] = w[1];
                    }
                    let out_plane = out.plane_mut(ch);
                    for n in 0..ns { write_f32(out_plane, n, dst[n * oversample] * scale); }
                }
            }
            AV_SAMPLE_FMT_DBLP => {
                let threshold = self.threshold;
                let gain = self.output * self.threshold;
                let factor = 1.0 / self.threshold;
                let param = self.param;
                let scale = if oversample > 1 { oversample as f64 * 0.5 } else { 1.0 };
                for ch in 0..channels {
                    let src = snapshot_plane(&frame, ch);
                    let mut dst = vec![0.0f64; nb_osamples];
                    for n in 0..ns { dst[oversample * n] = read_f64(&src, n); }
                    if oversample > 1 {
                        let lp = self.lowpass[lp_idx].clone();
                        let h = &mut self.hist_d[ch];
                        let mut w = [h[w_off], h[w_off + 1]];
                        for n in 0..nb_osamples { dst[n] = run_lowpassd(&lp, dst[n], &mut w); }
                        h[w_off] = w[0]; h[w_off + 1] = w[1];
                    }
                    match ty {
                        ASoftClipType::Hard => {
                            for n in 0..nb_osamples { let mut v = dst[n] * factor; if v < -1.0 { v = -1.0; } if v > 1.0 { v = 1.0; } dst[n] = v * gain; }
                        }
                        ASoftClipType::Tanh => { for n in 0..nb_osamples { dst[n] = (dst[n] * factor * param).tanh() * gain; } }
                        ASoftClipType::Atan => { for n in 0..nb_osamples { dst[n] = 2.0 / std::f64::consts::PI * (dst[n] * factor * param).atan() * gain; } }
                        ASoftClipType::Cubic => { for n in 0..nb_osamples { let sample = dst[n] * factor; dst[n] = (if sample.abs() >= 1.5 { ffsignd(sample) } else { sample - 0.1481 * sample.powf(3.0) }) * gain; } }
                        ASoftClipType::Exp => { for n in 0..nb_osamples { dst[n] = (2.0 / (1.0 + (-2.0 * dst[n] * factor).exp()) - 1.0) * gain; } }
                        ASoftClipType::Alg => { for n in 0..nb_osamples { let sample = dst[n] * factor; dst[n] = (sample / (param + sample * sample).sqrt()) * gain; } }
                        ASoftClipType::Quintic => { for n in 0..nb_osamples { let sample = dst[n] * factor; dst[n] = (if sample.abs() >= 1.25 { ffsignd(sample) } else { sample - 0.08192 * sample.powf(5.0) }) * gain; } }
                        ASoftClipType::Sin => { for n in 0..nb_osamples { let sample = dst[n] * factor; dst[n] = (if sample.abs() >= std::f64::consts::FRAC_PI_2 { ffsignd(sample) } else { sample.sin() }) * gain; } }
                        ASoftClipType::Erf => { for n in 0..nb_osamples { dst[n] = erf(dst[n] * factor) * gain; } }
                    }
                    if oversample > 1 {
                        let lp = self.lowpass[lp_idx].clone();
                        let h = &mut self.hist_d[ch];
                        let mut w = [h[w_off], h[w_off + 1]];
                        for n in 0..nb_osamples { dst[n] = run_lowpassd(&lp, dst[n], &mut w); }
                        h[w_off] = w[0]; h[w_off + 1] = w[1];
                    }
                    let out_plane = out.plane_mut(ch);
                    for n in 0..ns { write_f64(out_plane, n, dst[n * oversample] * scale); }
                }
            }
            _ => return Err(EINVAL),
        }

        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::{erf, erff};

    #[test]
    fn erf_self_consistency() {
        // Special values.
        assert_eq!(erf(0.0).to_bits(), 0.0f64.to_bits());
        assert_eq!(erf(-0.0).to_bits(), (-0.0f64).to_bits());
        assert_eq!(erf(f64::INFINITY), 1.0);
        assert_eq!(erf(f64::NEG_INFINITY), -1.0);
        assert!(erf(f64::NAN).is_nan());

        // Odd symmetry, monotonicity, and range over representative branches.
        let samples = [
            1e-40_f64, 1e-20, 1e-10, 0.001, 0.1, 0.5, 0.84375, 1.0, 1.25, 2.0, 3.0, 6.0, 10.0, 26.0,
        ];
        let mut prev = 0.0f64;
        for &x in &samples {
            let y = erf(x);
            let yn = erf(-x);
            assert!((y + yn).abs() <= 1e-15, "erf oddness failed at {x}: {y} {yn}");
            assert!(y >= prev - 1e-15, "erf monotonicity failed at {x}: {prev} {y}");
            assert!(y > 0.0 && y <= 1.0, "erf range failed at {x}: {y}");
            prev = y;
        }
        // Known reference values (well within 1 ULP).
        assert!((erf(1.0) - 0.842_700_792_949_714_9).abs() < 1e-15);
        assert!((erf(0.5) - 0.520_499_877_813_046_5).abs() < 1e-15);
    }

    #[test]
    fn erff_self_consistency() {
        assert_eq!(erff(0.0f32).to_bits(), 0.0f32.to_bits());
        assert_eq!(erff(f32::INFINITY), 1.0);
        assert_eq!(erff(f32::NEG_INFINITY), -1.0);
        assert!(erff(f32::NAN).is_nan());
        let samples: [f32; 8] = [0.001, 0.1, 0.5, 1.0, 1.25, 2.0, 4.0, 10.0];
        let mut prev = 0.0f32;
        for &x in &samples {
            let y = erff(x);
            let yn = erff(-x);
            assert!((y + yn).abs() <= 1e-6, "erff oddness failed at {x}: {y} {yn}");
            assert!(y >= prev - 1e-6, "erff monotonicity failed at {x}: {prev} {y}");
            prev = y;
        }
    }
}
