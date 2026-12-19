//! Filter batch 64: asoftclip plus the asupercut family (asupercut, asubcut,
//! asuperpass, asuperstop).
//!
//! Clean-room ports of `libavfilter/af_asoftclip.c` (`CONFIG_ASOFTCLIP_FILTER`)
//! and `libavfilter/af_asupercut.c` (`CONFIG_ASUPERCUT_FILTER`,
//! `CONFIG_ASUBCUT_FILTER`, `CONFIG_ASUPERPASS_FILTER`,
//! `CONFIG_ASUPERSTOP_FILTER`) against FFmpeg `release/9.1`.
//!
//! # Selection
//!
//! Checked against `.rustmpeg/PROGRESS.json`: `af_asoftclip.c` and
//! `af_asupercut.c` are PENDING for `libavfilter` and no entry is IN_PROGRESS
//! (the locks directory is empty). Every filter class was also checked against
//! the modules already present in this crate (the PROGRESS list is stale for
//! several entries). The system ffmpeg 9.1 on PATH exposes `asoftclip`,
//! `asupercut`, `asubcut`, `asuperpass` and `asuperstop`. All are
//! deterministic scalar C once `-cpuflags 0` disables SIMD and
//! `-filter_threads 1` forces a single job; none needs a GPU, an external
//! library, a neural-network backend or a codec. Every source was confirmed
//! at
//! `https://raw.githubusercontent.com/FFmpeg/FFmpeg/release/9.1/libavfilter/
//! <name>`.
//!
//! Rejected candidates from the same wave pool: the `vsrc_*` generators and
//! the other source/sink filters (this crate's graph is input -> output),
//! `amerge`/`amix`/`amultiply`/`join`/`axcorrelate`/`sidechaincompress`
//! (multiple inputs), `channelsplit` (multiple outputs), `vibrato`/`flanger`/
//! `chorus` (uninitialized C heap state), `adecorrelate` (default `seed=-1`
//! draws from `av_get_random_seed()`), `dynaudnorm` (`erf()` last-bit
//! differences), `uspp`/`mcdeint` (Snow codec-backed), `drawvg` (needs
//! cairo), the `*_opencl`/`*_cuda`/`*_vulkan`/`*_vaapi`/`*_qsv`/`*_d3d12`
//! wrappers (GPU) and the external-library/neural filters (`ladspa`, `lv2`,
//! `bs2b`, `rubberband`, `whisper`, `sofalizer`, `arnndn`, `asr`, `sr`,
//! `derain`, `nnedi`, `quirc`, `lensfun`, `zscale`, `libvmaf`, `libplacebo`,
//! `libopencv`, `opencolorio`, `subtitles`, `vidstab*`).
//!
//! # Per-filter option coverage (upstream `AVOption` tables)
//!
//! * `asoftclip`:
//!   - `type` (int, default `tanh`=0, range -1..7, unit `types`):
//!     `hard`=-1, `tanh`=0, `atan`=1, `cubic`=2, `exp`=3, `alg`=4,
//!     `quintic`=5, `sin`=6, `erf`=7.
//!   - `threshold` (double, default 1, range 0.000001..1).
//!   - `output` (double, default 1, range 0.000001..16).
//!   - `param` (double, default 1, range 0.01..3).
//!   - `oversample` (int, default 1, range 1..64).
//!   - Positional: `type threshold output param oversample`.
//! * `asupercut`:
//!   - `cutoff` (double, default 20000, range 20000..192000).
//!   - `order` (int, default 10, range 3..20).
//!   - `level` (double, default 1, range 0..1).
//!   - Positional: `cutoff order level`.
//! * `asubcut`:
//!   - `cutoff` (double, default 20, range 2..200).
//!   - `order` (int, default 10, range 3..20).
//!   - `level` (double, default 1, range 0..1).
//!   - Positional: `cutoff order level`.
//! * `asuperpass`/`asuperstop` (shared option table):
//!   - `centerf` (double, default 1000, range 2..999999).
//!   - `order` (int, default 4, range 4..20).
//!   - `qfactor` (double, default 1, range 0.01..100).
//!   - `level` (double, default 1, range 0..2).
//!   - Positional: `centerf order qfactor level`.
//!
//! Options are parsed with the release/9.1 `libavutil/opt.c` semantics used
//! across this crate (numeric options are range-checked as doubles before
//! `llrint`; unit constants are matched before the numeric form).
//!
//! # Accepted formats
//!
//! * `asoftclip`: input and output `AV_SAMPLE_FMT_FLTP` or
//!   `AV_SAMPLE_FMT_DBLP`, any channel count or layout.
//! * `asupercut`/`asubcut`/`asuperpass`/`asuperstop`: input and output
//!   `AV_SAMPLE_FMT_FLTP` or `AV_SAMPLE_FMT_DBLP`, any channel count or
//!   layout.
//!
//! A mismatching frame is rejected with `EINVAL` (the C graph would have
//! auto-inserted `aformat`/`aresample`, which is the CLI's job in this crate
//! too).
//!
//! # Port notes / limits
//!
//! * Runtime `process_command` updates, slice threading and timeline
//!   handling are not modelled by this crate's filter API: options apply at
//!   configure time. `ctx->is_disabled` pass-through is not modelled either.
//! * `asoftclip` keeps the two internal lowpass state frames
//!   (`s->frame[0]`/`s->frame[1]`, `2 * MAX_OVERSAMPLE` samples per channel)
//!   as per-channel vectors, and the 64-entry `Lowpass` table with both the
//!   `float` and `double` coefficient copies exactly like the C struct.
//!   `av_frame_is_writable(in) && oversample == 1` is modelled (the input
//!   frame is filtered in place); otherwise a fresh output frame with
//!   `nb_samples * oversample` samples is allocated and its `nb_samples` is
//!   divided by `oversample` afterwards, like upstream.
//! * `asupercut`: the shared context of `af_asupercut.c` is one struct with a
//!   [`SuperCutKind`] discriminant; `get_coeffs()` is a literal port of all
//!   four branches (`asubcut`, `asupercut`, `asuperpass`, `asuperstop`).
//!   `asuperpass`/`asuperstop` with an odd `order/2` write one coefficient
//!   set past `filter_count` (upstream does the same; the extra set is never
//!   processed). The state buffer `s->w` (2 * 10 samples per channel) is kept
//!   at the sample type's precision (`f32` for FLTP, `f64` for DBLP).
//! * `w0 = cutoff / sample_rate` is computed in double; `asupercut`
//!   bypasses (input passthrough) when `w0 >= 0.5`, exactly like upstream.
//! * `asoftclip` `type=erf`: the C oracle's `erff()`/`erf()` resolve to the
//!   host UCRT math DLL, whose implementation is not reproducible from
//!   source here. The float path ships a literal port of mingw-w64's fdlibm
//!   `sf_erf.c` and the double path a series/continued-fraction `erf`; the
//!   `erf` type is therefore a documented 1-ulp-level limit and is not
//!   oracle-tested. All other types (`hard`, `tanh`, `atan`, `cubic`, `exp`,
//!   `alg`, `quintic`, `sin`) are byte-exact.
//! * The sample data is stored little-endian (the x86 oracle's native
//!   order), like the rest of the crate.
//!
//! # Skipped template paths
//!
//! * `af_asoftclip.c`, `af_asupercut.c`: scalar C, no `*_template.c` and no
//!   per-architecture DSP file.
//! * All five: `query_formats` negotiation (advertised as pad lists), the
//!   `activate`/`request_frame` scheduling, `process_command` plumbing and
//!   `AVFILTER_FLAG_SUPPORT_TIMELINE_*` / `ctx->is_disabled` handling.
//! * `af_asoftclip.c`: slice threading over channels (`ff_filter_execute`);
//!   one job is byte-identical.
//! * `af_asupercut.c`: slice threading over channels; one job is
//!   byte-identical.

#![allow(
    clippy::too_many_arguments,
    clippy::needless_range_loop,
    clippy::manual_memcpy,
    clippy::manual_range_contains,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::cast_possible_wrap,
    clippy::cast_lossless,
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::doc_markdown,
    clippy::missing_errors_doc,
    clippy::wildcard_imports,
    clippy::unreadable_literal,
    clippy::module_name_repetitions,
    clippy::needless_borrow,
    clippy::explicit_iter_loop,
    clippy::must_use_candidate,
    clippy::suboptimal_flops,
    clippy::comparison_chain,
    clippy::too_many_lines,
    clippy::float_cmp,
    clippy::option_if_let_else,
    clippy::match_same_arms,
    clippy::unused_self,
    clippy::missing_panics_doc,
    clippy::nonminimal_bool,
    clippy::needless_pass_by_value,
    clippy::items_after_statements,
    clippy::identity_op,
    clippy::excessive_precision,
    clippy::redundant_clone,
    clippy::assign_op_pattern,
    clippy::manual_clamp,
    clippy::manual_midpoint,
    clippy::unnecessary_literal_bound,
    clippy::if_same_then_else
)]

use crate::graph::{FilterInstance, FilterPad, Link, MEDIA_AUDIO};
use rustmpeg_util::samplefmt::{AV_SAMPLE_FMT_DBLP, AV_SAMPLE_FMT_FLTP};
use rustmpeg_util::{AV_CHANNEL_ORDER_NATIVE, AVBuffer, AVChannelLayout, AVFrame, AVRational};

const EINVAL: i32 = -22;

// ------------------------------------------------------------------ args
//
// Filter argument syntax: `key=value` pairs separated by ':' plus the
// positional shorthand of `ff_filter_opt_parse` (walks the AVOption table by
// unique offset).

/// Split a filter argument string on ':' outside quotes (graphparser-style).
fn split_segments(args: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    for c in args.chars() {
        if escaped {
            cur.push(c);
            escaped = false;
            continue;
        }
        match c {
            '\\' => escaped = true,
            '\'' if !in_double => {
                in_single = !in_single;
                cur.push(c);
            }
            '"' if !in_single => {
                in_double = !in_double;
                cur.push(c);
            }
            ':' if !in_single && !in_double => out.push(std::mem::take(&mut cur)),
            _ => cur.push(c),
        }
    }
    if !cur.is_empty() || !out.is_empty() {
        out.push(cur);
    }
    out
}

fn strip_quotes(s: &str) -> String {
    let mut t = s.trim();
    loop {
        let b = t.as_bytes();
        if b.len() >= 2
            && ((b[0] == b'\'' && b[b.len() - 1] == b'\'')
                || (b[0] == b'"' && b[b.len() - 1] == b'"'))
        {
            t = t[1..t.len() - 1].trim();
        } else {
            return t.to_string();
        }
    }
}

/// `key=value`, split on the first '=' outside quotes.
fn segment_kv(seg: &str) -> Option<(String, String)> {
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    for (i, c) in seg.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        match c {
            '\\' => escaped = true,
            '\'' if !in_double => in_single = !in_single,
            '"' if !in_single => in_double = !in_double,
            '=' if !in_single && !in_double => {
                let key = seg[..i].trim();
                let valid = !key.is_empty()
                    && key
                        .chars()
                        .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-');
                if valid {
                    return Some((key.to_string(), seg[i + 1..].to_string()));
                }
                return None;
            }
            _ => {}
        }
    }
    None
}

fn parse_f64(s: &str) -> Result<f64, i32> {
    strip_quotes(s).trim().parse::<f64>().map_err(|_| EINVAL)
}

/// `AV_OPT_TYPE_INT` value parsing: `opt.c` range-checks the parsed double
/// and then stores `llrint(value)`.
fn parse_int_opt(s: &str, min: f64, max: f64) -> Result<i64, i32> {
    let v = parse_f64(s)?;
    if v < min || v > max {
        return Err(EINVAL);
    }
    Ok(v.round_ties_even() as i64)
}

/// `AV_OPT_TYPE_DOUBLE`: range-check and store the double.
fn parse_double_opt(s: &str, min: f64, max: f64) -> Result<f64, i32> {
    let v = parse_f64(s)?;
    if v < min || v > max {
        return Err(EINVAL);
    }
    Ok(v)
}

/// `AV_OPT_TYPE_INT` with a unit's named constants.
fn parse_int_named(s: &str, names: &[(&str, i64)], min: f64, max: f64) -> Result<i64, i32> {
    let t = strip_quotes(s);
    let t = t.trim();
    if let Some((_, v)) = names.iter().find(|(n, _)| *n == t) {
        return Ok(*v);
    }
    parse_int_opt(t, min, max)
}

/// Walk `args` segment by segment with the shorthand rules of
/// `avfilter.c:ff_filter_opt_parse`.
fn walk_opts<F>(args: &str, positional: &[&str], mut set: F) -> Result<(), i32>
where
    F: FnMut(&str, &str) -> Result<(), i32>,
{
    let mut pos = 0usize;
    let mut no_more_shorthand = false;
    for seg in split_segments(args.trim()) {
        if seg.trim().is_empty() {
            if !no_more_shorthand {
                pos += 1;
            }
            continue;
        }
        let (key, val) = if let Some((k, v)) = segment_kv(&seg) {
            no_more_shorthand = true;
            (k, v)
        } else {
            if no_more_shorthand {
                return Err(EINVAL);
            }
            let k = *positional.get(pos).ok_or(EINVAL)?;
            pos += 1;
            (k.to_string(), strip_quotes(&seg))
        };
        set(&key, &val)?;
    }
    Ok(())
}

// ------------------------------------------------------------- frame utils

fn channels_of(f: &AVFrame, link: &Link) -> usize {
    if f.channels > 0 {
        f.channels as usize
    } else if f.ch_layout.nb_channels > 0 {
        f.ch_layout.nb_channels as usize
    } else if link.channels > 0 {
        link.channels as usize
    } else if link.channel_layout != 0 {
        link.channel_layout.count_ones() as usize
    } else {
        0
    }
}

fn sample_rate_of(f: &AVFrame, link: &Link) -> i32 {
    if f.sample_rate > 0 {
        f.sample_rate
    } else {
        link.sample_rate
    }
}

fn tb_of(f: &AVFrame, link: &Link) -> AVRational {
    if f.time_base.den != 0 {
        f.time_base
    } else {
        link.time_base
    }
}

fn read_f32(s: &[u8], i: usize) -> f32 {
    f32::from_le_bytes([s[i * 4], s[i * 4 + 1], s[i * 4 + 2], s[i * 4 + 3]])
}

fn write_f32(s: &mut [u8], i: usize, v: f32) {
    s[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
}

fn read_f64(s: &[u8], i: usize) -> f64 {
    f64::from_le_bytes([
        s[i * 8],
        s[i * 8 + 1],
        s[i * 8 + 2],
        s[i * 8 + 3],
        s[i * 8 + 4],
        s[i * 8 + 5],
        s[i * 8 + 6],
        s[i * 8 + 7],
    ])
}

fn write_f64(s: &mut [u8], i: usize, v: f64) {
    s[i * 8..i * 8 + 8].copy_from_slice(&v.to_le_bytes());
}

/// `av_clipf_c()` (`FFMIN(FFMAX(a, amin), amax)`; NaN maps to `amin`).
fn av_clipf(a: f32, amin: f32, amax: f32) -> f32 {
    let t = if a > amin { a } else { amin };
    if t > amax { amax } else { t }
}

/// `av_clipd_c()`.
fn av_clipd(a: f64, amin: f64, amax: f64) -> f64 {
    let t = if a > amin { a } else { amin };
    if t > amax { amax } else { t }
}

/// `FFSIGN()` (`a > 0 ? 1 : -1`, so zero is -1).
fn ffsign(a: f32) -> f32 {
    if a > 0.0 { 1.0 } else { -1.0 }
}

fn ffsignd(a: f64) -> f64 {
    if a > 0.0 { 1.0 } else { -1.0 }
}

/// Double-precision error function.
///
/// `f64::erf` is still unstable in this toolchain, and the C oracle's
/// `erff()`/`erf()` come from the platform libm. This is the textbook
/// Maclaurin series for `|x| < 1` and the `erfc` continued fraction
/// (`erfc(x) = exp(-x^2)/sqrt(pi) / (x + 1/2/(x + 1/(x + 3/2/(x + ...))))`,
/// evaluated with modified Lentz) above it, accurate to well under 1 ulp of
/// `f32` everywhere and to ~1e-15 relative for `f64`.
fn erf(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    let ax = x.abs();
    if ax > 27.0 {
        return if x > 0.0 { 1.0 } else { -1.0 };
    }
    let r = if ax < 1.0 {
        erf_series(ax)
    } else {
        1.0 - erfc_cf(ax)
    };
    if x < 0.0 { -r } else { r }
}

/// `erf(x) = 2/sqrt(pi) * sum_{n>=0} (-1)^n x^(2n+1) / (n! (2n+1))`.
fn erf_series(x: f64) -> f64 {
    let x2 = x * x;
    let mut term = x; // x^(2n+1) / n! at n = 0
    let mut sum = x;
    let mut n = 0u32;
    loop {
        n += 1;
        term *= -x2 / f64::from(n);
        let add = term / f64::from(2 * n + 1);
        sum += add;
        if add.abs() <= 1e-18 * sum.abs() || n >= 200 {
            break;
        }
    }
    2.0 / std::f64::consts::PI.sqrt() * sum
}

/// `erfc(x)` by the continued fraction, modified Lentz, for `x >= 1`.
fn erfc_cf(x: f64) -> f64 {
    const TINY: f64 = 1e-300;
    let mut f = x;
    let mut c = f;
    let mut d = 0.0f64;
    let mut n = 0u32;
    loop {
        n += 1;
        let a = f64::from(n) / 2.0;
        d = x + a * d;
        if d.abs() < TINY {
            d = TINY;
        }
        c = x + a / c;
        if c.abs() < TINY {
            c = TINY;
        }
        d = 1.0 / d;
        let delta = c * d;
        f *= delta;
        if (delta - 1.0).abs() <= 1e-17 || n >= 500 {
            break;
        }
    }
    (-x * x).exp() / std::f64::consts::PI.sqrt() / f
}

fn erff(x: f32) -> f32 {
    // Literal port of mingw-w64's `sf_erf.c` (fdlibm float erf, SunPro
    // 1993), which is what the Windows C oracle resolves `erff` to. Every
    // constant is the exact bit pattern from the upstream comments.
    const TINY: f32 = 1e-30;
    const ONE: f32 = f32::from_bits(0x3F80_0000);
    const ERX: f32 = f32::from_bits(0x3f58_560b);
    const EFX: f32 = f32::from_bits(0x3e03_75d4);
    const EFX8: f32 = f32::from_bits(0x3f83_75d4);
    const PP0: f32 = f32::from_bits(0x3e03_75d4);
    const PP1: f32 = f32::from_bits(0xbea6_6beb);
    const PP2: f32 = f32::from_bits(0xbce9_528f);
    const PP3: f32 = f32::from_bits(0xbbbd_1489);
    const PP4: f32 = f32::from_bits(0xb7c7_56b1);
    const QQ1: f32 = f32::from_bits(0x3ecb_bbce);
    const QQ2: f32 = f32::from_bits(0x3d85_2a63);
    const QQ3: f32 = f32::from_bits(0x3ba6_8116);
    const QQ4: f32 = f32::from_bits(0x390a_ee49);
    const QQ5: f32 = f32::from_bits(0xb684_e21a);
    const PA0: f32 = f32::from_bits(0xbb1a_cdc6);
    const PA1: f32 = f32::from_bits(0x3ed4_6805);
    const PA2: f32 = f32::from_bits(0xbebe_9208);
    const PA3: f32 = f32::from_bits(0x3ea2_fe54);
    const PA4: f32 = f32::from_bits(0xbde3_1cc2);
    const PA5: f32 = f32::from_bits(0x3d11_51b3);
    const PA6: f32 = f32::from_bits(0xbb0d_f9c0);
    const QA1: f32 = f32::from_bits(0x3dd9_f331);
    const QA2: f32 = f32::from_bits(0x3f0a_5785);
    const QA3: f32 = f32::from_bits(0x3d93_1ae7);
    const QA4: f32 = f32::from_bits(0x3e01_3307);
    const QA5: f32 = f32::from_bits(0x3c5f_6e13);
    const QA6: f32 = f32::from_bits(0x3c44_5aa3);
    const RA0: f32 = f32::from_bits(0xbc21_a093);
    const RA1: f32 = f32::from_bits(0xbf31_a0b7);
    const RA2: f32 = f32::from_bits(0xc128_f022);
    const RA3: f32 = f32::from_bits(0xc279_8057);
    const RA4: f32 = f32::from_bits(0xc322_658c);
    const RA5: f32 = f32::from_bits(0xc338_9ae7);
    const RA6: f32 = f32::from_bits(0xc2a2_932b);
    const RA7: f32 = f32::from_bits(0xc11d_077e);
    const SA1: f32 = f32::from_bits(0x419d_35ce);
    const SA2: f32 = f32::from_bits(0x4309_a863);
    const SA3: f32 = f32::from_bits(0x43d9_486f);
    const SA4: f32 = f32::from_bits(0x4421_58c9);
    const SA5: f32 = f32::from_bits(0x43d6_810b);
    const SA6: f32 = f32::from_bits(0x42d9_451f);
    const SA7: f32 = f32::from_bits(0x40d2_3f7c);
    const SA8: f32 = f32::from_bits(0xbd77_7f97);
    const RB0: f32 = f32::from_bits(0xbc21_a092);
    const RB1: f32 = f32::from_bits(0xbf4c_9dd4);
    const RB2: f32 = f32::from_bits(0xc18e_104b);
    const RB3: f32 = f32::from_bits(0xc320_a2ea);
    const RB4: f32 = f32::from_bits(0xc41f_6441);
    const RB5: f32 = f32::from_bits(0xc480_230b);
    const RB6: f32 = f32::from_bits(0xc3f1_c275);
    const SB1: f32 = f32::from_bits(0x41f2_b459);
    const SB2: f32 = f32::from_bits(0x43a2_e571);
    const SB3: f32 = f32::from_bits(0x44c0_1759);
    const SB4: f32 = f32::from_bits(0x4547_fdbb);
    const SB5: f32 = f32::from_bits(0x451f_90ce);
    const SB6: f32 = f32::from_bits(0x43ed_43a7);
    const SB7: f32 = f32::from_bits(0xc1b3_8712);

    let hx = x.to_bits() as i32;
    let ix = hx & 0x7fff_ffff;
    if ix >= 0x7f80_0000 {
        // erf(nan) = nan; erf(+-inf) = +-1.
        let i = ((hx as u32) >> 31) << 1;
        return (1 - i as i32) as f32 + ONE / x;
    }

    if ix < 0x3f58_0000 {
        // |x| < 0.84375
        if ix < 0x3180_0000 {
            // |x| < 2**-28
            if ix < 0x0400_0000 {
                // avoid underflow
                return 0.125f32 * (8.0f32 * x + EFX8 * x);
            }
            return x + EFX * x;
        }
        let z = x * x;
        let r = PP0 + z * (PP1 + z * (PP2 + z * (PP3 + z * PP4)));
        let s = ONE + z * (QQ1 + z * (QQ2 + z * (QQ3 + z * (QQ4 + z * QQ5))));
        let y = r / s;
        return x + x * y;
    }
    if ix < 0x3fa0_0000 {
        // 0.84375 <= |x| < 1.25
        let s = x.abs() - ONE;
        let p = PA0 + s * (PA1 + s * (PA2 + s * (PA3 + s * (PA4 + s * (PA5 + s * PA6)))));
        let q = ONE + s * (QA1 + s * (QA2 + s * (QA3 + s * (QA4 + s * (QA5 + s * QA6)))));
        if hx >= 0 {
            return ERX + p / q;
        }
        return -ERX - p / q;
    }
    if ix >= 0x40c0_0000 {
        // inf > |x| >= 6
        if hx >= 0 {
            return ONE - TINY;
        }
        return TINY - ONE;
    }
    let x = x.abs();
    let s = ONE / (x * x);
    let (r, sc) = if ix < 0x4036_DB6E {
        // |x| < 1/0.35
        let r =
            RA0 + s * (RA1 + s * (RA2 + s * (RA3 + s * (RA4 + s * (RA5 + s * (RA6 + s * RA7))))));
        let sc = ONE
            + s * (SA1
                + s * (SA2 + s * (SA3 + s * (SA4 + s * (SA5 + s * (SA6 + s * (SA7 + s * SA8)))))));
        (r, sc)
    } else {
        // |x| >= 1/0.35
        let r = RB0 + s * (RB1 + s * (RB2 + s * (RB3 + s * (RB4 + s * (RB5 + s * RB6)))));
        let sc =
            ONE + s * (SB1 + s * (SB2 + s * (SB3 + s * (SB4 + s * (SB5 + s * (SB6 + s * SB7))))));
        (r, sc)
    };

    // z = x with the low 12 mantissa bits cleared (__trunc_float_word).
    // NOTE: mingw's float helper computes the masked word but never stores it
    // back into *x (the double version does), so the compiled oracle uses
    // z == x. Match that faithfully.
    let z = x;
    let r = (-z * z - 0.5625f32).exp() * ((z - x) * (z + x) + r / sc).exp();
    if hx >= 0 { ONE - r / x } else { r / x - ONE }
}

/// `ff_get_audio_buffer()`: zeroed planar audio frame of `ns` samples.
fn alloc_audio_frame(
    format: i32,
    channels: usize,
    channel_layout: u64,
    sample_rate: i32,
    time_base: AVRational,
    ns: usize,
) -> AVFrame {
    let bps = rustmpeg_util::samplefmt::av_get_bytes_per_sample(format).max(0) as usize;
    let mut out = AVFrame::new();
    out.format = format;
    out.channels = channels as i32;
    out.channel_layout = channel_layout;
    out.sample_rate = sample_rate;
    out.time_base = time_base;
    out.nb_samples = ns as i32;
    if channel_layout != 0 {
        out.ch_layout = AVChannelLayout {
            order: AV_CHANNEL_ORDER_NATIVE,
            nb_channels: channels as i32,
            mask: channel_layout,
            map: Vec::new(),
        };
    }
    for ch in 0..channels {
        let buf = vec![0u8; ns * bps];
        if ch < 8 {
            out.linesize[ch] = buf.len() as i32;
            out.buf[ch] = Some(AVBuffer::from_bytes(&buf));
        } else {
            out.extended_buf.push(AVBuffer::from_bytes(&buf));
            out.extended_data_offset.push(0);
        }
    }
    out
}

/// `av_frame_copy_props()` subset needed by the raw-stream comparison.
fn copy_props(dst: &mut AVFrame, src: &AVFrame) {
    dst.pts = src.pts;
    dst.duration = src.duration;
    dst.pkt_duration = src.pkt_duration;
    dst.sample_rate = src.sample_rate;
    dst.ch_layout = src.ch_layout.clone();
    dst.channel_layout = src.channel_layout;
    dst.channels = src.channels;
    dst.time_base = src.time_base;
}

/// Snapshot of the input planes (the source a filter reads while writing the
/// output, which may alias it in the in-place path).
fn plane_snapshot(frame: &AVFrame, channels: usize) -> Vec<Vec<u8>> {
    (0..channels).map(|c| frame.plane(c).to_vec()).collect()
}

fn audio_link_params(link: &Link, frame: &AVFrame) -> (usize, u64, i32, AVRational) {
    let channels = channels_of(frame, link);
    let layout = if frame.channel_layout != 0 {
        frame.channel_layout
    } else if frame.ch_layout.mask != 0 {
        frame.ch_layout.mask
    } else {
        link.channel_layout
    };
    (
        channels,
        layout,
        sample_rate_of(frame, link),
        tb_of(frame, link),
    )
}

// ================================================================ asoftclip
//
// libavfilter/af_asoftclip.c

/// `MAX_OVERSAMPLE` (af_asoftclip.c).
pub const MAX_OVERSAMPLE: usize = 64;

pub const ASC_HARD: i64 = -1;
pub const ASC_TANH: i64 = 0;
pub const ASC_ATAN: i64 = 1;
pub const ASC_CUBIC: i64 = 2;
pub const ASC_EXP: i64 = 3;
pub const ASC_ALG: i64 = 4;
pub const ASC_QUINTIC: i64 = 5;
pub const ASC_SIN: i64 = 6;
pub const ASC_ERF: i64 = 7;
pub const NB_TYPES: i64 = 8;

/// `Lowpass` (af_asoftclip.c): the float and double coefficient copies.
#[derive(Clone, Copy, Default)]
struct Lowpass {
    fb0: f32,
    fb1: f32,
    fb2: f32,
    fa0: f32,
    fa1: f32,
    fa2: f32,
    db0: f64,
    db1: f64,
    db2: f64,
    da0: f64,
    da1: f64,
    da2: f64,
}

/// `get_lowpass()`: a second-order lowpass as a biquad, with the coefficients
/// normalized and stored both as float and as double.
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

/// `run_lowpassf()`: float biquad step; `w` is the two-sample state.
fn run_lowpassf(s: &Lowpass, src: f32, w: &mut [f32]) -> f32 {
    let dst = src * s.fb0 + w[0];
    w[0] = s.fb1 * src + w[1] - s.fa1 * dst;
    w[1] = s.fb2 * src - s.fa2 * dst;
    dst
}

/// `run_lowpassd()`.
fn run_lowpassd(s: &Lowpass, src: f64, w: &mut [f64]) -> f64 {
    let dst = src * s.db0 + w[0];
    w[0] = s.db1 * src + w[1] - s.da1 * dst;
    w[1] = s.db2 * src - s.da2 * dst;
    dst
}

/// The type switch of `filter_flt()` / `filter_dbl()`, before the gain.
fn softclip_f32(kind: i64, x: f32, factor: f32, param: f32) -> f32 {
    match kind {
        ASC_HARD => av_clipf(x * factor, -1.0, 1.0),
        ASC_TANH => (x * factor * param).tanh(),
        ASC_ATAN => 2.0 / std::f32::consts::PI * (x * factor * param).atan(),
        ASC_CUBIC => {
            let sample = x * factor;
            if sample.abs() >= 1.5 {
                ffsign(sample)
            } else {
                sample - 0.1481f32 * sample.powf(3.0)
            }
        }
        ASC_EXP => 2.0 / (1.0 + (-2.0 * x * factor).exp()) - 1.0,
        ASC_ALG => {
            let sample = x * factor;
            sample / (param + sample * sample).sqrt()
        }
        ASC_QUINTIC => {
            let sample = x * factor;
            if sample.abs() >= 1.25 {
                ffsign(sample)
            } else {
                sample - 0.08192f32 * sample.powf(5.0)
            }
        }
        ASC_SIN => {
            let sample = x * factor;
            if f64::from(sample.abs()) >= std::f64::consts::FRAC_PI_2 {
                ffsign(sample)
            } else {
                sample.sin()
            }
        }
        ASC_ERF => erff(x * factor),
        _ => 0.0,
    }
}

fn softclip_f64(kind: i64, x: f64, factor: f64, param: f64) -> f64 {
    match kind {
        ASC_HARD => av_clipd(x * factor, -1.0, 1.0),
        ASC_TANH => (x * factor * param).tanh(),
        ASC_ATAN => 2.0 / std::f64::consts::PI * (x * factor * param).atan(),
        ASC_CUBIC => {
            let sample = x * factor;
            if sample.abs() >= 1.5 {
                ffsignd(sample)
            } else {
                sample - 0.1481 * sample.powf(3.0)
            }
        }
        ASC_EXP => 2.0 / (1.0 + (-2.0 * x * factor).exp()) - 1.0,
        ASC_ALG => {
            let sample = x * factor;
            sample / (param + sample * sample).sqrt()
        }
        ASC_QUINTIC => {
            let sample = x * factor;
            if sample.abs() >= 1.25 {
                ffsignd(sample)
            } else {
                sample - 0.08192 * sample.powf(5.0)
            }
        }
        ASC_SIN => {
            let sample = x * factor;
            if sample.abs() >= std::f64::consts::FRAC_PI_2 {
                ffsignd(sample)
            } else {
                sample.sin()
            }
        }
        ASC_ERF => erf(x * factor),
        _ => 0.0,
    }
}

/// `af_asoftclip.c` - audio soft clipper.
pub struct ASoftClipFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `type` (default `tanh`=0, -1..7).
    pub softclip_type: i32,
    /// `oversample` (default 1, 1..64).
    pub oversample: i32,
    /// `delay` (declared but never set by any option in 9.1; kept for
    /// layout parity).
    pub delay: i64,
    /// `threshold` (default 1, 0.000001..1).
    pub threshold: f64,
    /// `output` (default 1, 0.000001..16).
    pub output: f64,
    /// `param` (default 1, 0.01..3).
    pub param: f64,
    lowpass: [Lowpass; MAX_OVERSAMPLE],
    /// `s->frame[0]`: up-sampling lowpass state per channel (float path).
    up_state: Vec<Vec<f32>>,
    /// `s->frame[0]` for the double path.
    up_state_d: Vec<Vec<f64>>,
    /// `s->frame[1]`: down-sampling lowpass state per channel (float path).
    down_state: Vec<Vec<f32>>,
    /// `s->frame[1]` for the double path.
    down_state_d: Vec<Vec<f64>>,
    channels: usize,
    format: i32,
    configured: bool,
}

impl ASoftClipFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Self {
            in_pads: vec![FilterPad::with_formats(
                "default",
                MEDIA_AUDIO,
                &[AV_SAMPLE_FMT_FLTP, AV_SAMPLE_FMT_DBLP],
            )],
            out_pads: vec![FilterPad::with_formats(
                "default",
                MEDIA_AUDIO,
                &[AV_SAMPLE_FMT_FLTP, AV_SAMPLE_FMT_DBLP],
            )],
            softclip_type: ASC_TANH as i32,
            oversample: 1,
            delay: 0,
            threshold: 1.0,
            output: 1.0,
            param: 1.0,
            lowpass: [Lowpass::default(); MAX_OVERSAMPLE],
            up_state: Vec::new(),
            up_state_d: Vec::new(),
            down_state: Vec::new(),
            down_state_d: Vec::new(),
            channels: 0,
            format: -1,
            configured: false,
        };
        walk_opts(
            args,
            &["type", "threshold", "output", "param", "oversample"],
            |key, val| match key {
                "type" => {
                    s.softclip_type = parse_int_named(
                        val,
                        &[
                            ("hard", ASC_HARD),
                            ("tanh", ASC_TANH),
                            ("atan", ASC_ATAN),
                            ("cubic", ASC_CUBIC),
                            ("exp", ASC_EXP),
                            ("alg", ASC_ALG),
                            ("quintic", ASC_QUINTIC),
                            ("sin", ASC_SIN),
                            ("erf", ASC_ERF),
                        ],
                        -1.0,
                        (NB_TYPES - 1) as f64,
                    )? as i32;
                    Ok(())
                }
                "threshold" => {
                    s.threshold = parse_double_opt(val, 0.000001, 1.0)?;
                    Ok(())
                }
                "output" => {
                    s.output = parse_double_opt(val, 0.000001, 16.0)?;
                    Ok(())
                }
                "param" => {
                    s.param = parse_double_opt(val, 0.01, 3.0)?;
                    Ok(())
                }
                "oversample" => {
                    s.oversample = parse_int_opt(val, 1.0, MAX_OVERSAMPLE as f64)? as i32;
                    Ok(())
                }
                _ => Err(EINVAL),
            },
        )?;
        Ok(Box::new(s))
    }

    /// `config_input()`.
    fn config_input(&mut self, link: &Link) -> Result<(), i32> {
        if link.media_type != MEDIA_AUDIO {
            return Err(EINVAL);
        }
        if link.format != AV_SAMPLE_FMT_FLTP && link.format != AV_SAMPLE_FMT_DBLP {
            return Err(EINVAL);
        }
        let channels = if link.channels > 0 {
            link.channels as usize
        } else if link.channel_layout != 0 {
            link.channel_layout.count_ones() as usize
        } else {
            0
        };
        if channels == 0 || link.sample_rate <= 0 {
            return Err(EINVAL);
        }
        self.format = link.format;
        self.channels = channels;
        self.up_state = vec![vec![0.0; 2 * MAX_OVERSAMPLE]; channels];
        self.down_state = vec![vec![0.0; 2 * MAX_OVERSAMPLE]; channels];
        self.up_state_d = vec![vec![0.0; 2 * MAX_OVERSAMPLE]; channels];
        self.down_state_d = vec![vec![0.0; 2 * MAX_OVERSAMPLE]; channels];
        for i in 0..MAX_OVERSAMPLE {
            get_lowpass(
                &mut self.lowpass[i],
                f64::from(link.sample_rate) / 2.0,
                f64::from(link.sample_rate) * (i as f64 + 1.0),
            );
        }
        self.configured = true;
        Ok(())
    }

    /// `filter_flt()` for one channel.
    fn filter_channel_f32(&mut self, dst: &mut [u8], src: &[u8], ns: usize, ch: usize) {
        let oversample = self.oversample.max(1) as usize;
        let nb_osamples = ns * oversample;
        let scale = if oversample > 1 {
            oversample as f32 * 0.5
        } else {
            1.0
        };
        let threshold = self.threshold as f32;
        let gain = (self.output * f64::from(threshold)) as f32;
        let factor = 1.0f32 / threshold;
        let param = self.param as f32;
        let lp = self.lowpass[oversample - 1];
        let kind = self.softclip_type as i64;
        let off = 2 * (oversample - 1);

        for n in 0..ns {
            let v = read_f32(src, n);
            write_f32(dst, oversample * n, v);
            for m in 1..oversample {
                write_f32(dst, oversample * n + m, 0.0);
            }
        }

        if oversample > 1 {
            let w = &mut self.up_state[ch][off..off + 2];
            for n in 0..nb_osamples {
                let v = read_f32(dst, n);
                let r = run_lowpassf(&lp, v, w);
                write_f32(dst, n, r);
            }
        }

        for n in 0..nb_osamples {
            let v = read_f32(dst, n);
            let r = softclip_f32(kind, v, factor, param) * gain;
            write_f32(dst, n, r);
        }

        if oversample > 1 {
            let w = &mut self.down_state[ch][off..off + 2];
            for n in 0..nb_osamples {
                let v = read_f32(dst, n);
                let r = run_lowpassf(&lp, v, w);
                write_f32(dst, n, r);
            }
        }

        for n in 0..ns {
            let v = read_f32(dst, n * oversample);
            write_f32(dst, n, v * scale);
        }
    }

    /// `filter_dbl()` for one channel.
    fn filter_channel_f64(&mut self, dst: &mut [u8], src: &[u8], ns: usize, ch: usize) {
        let oversample = self.oversample.max(1) as usize;
        let nb_osamples = ns * oversample;
        let scale = if oversample > 1 {
            f64::from(oversample as i32) * 0.5
        } else {
            1.0
        };
        let threshold = self.threshold;
        let gain = self.output * threshold;
        let factor = 1.0 / threshold;
        let param = self.param;
        let lp = self.lowpass[oversample - 1];
        let kind = self.softclip_type as i64;
        let off = 2 * (oversample - 1);

        for n in 0..ns {
            let v = read_f64(src, n);
            write_f64(dst, oversample * n, v);
            for m in 1..oversample {
                write_f64(dst, oversample * n + m, 0.0);
            }
        }

        if oversample > 1 {
            let w = &mut self.up_state_d[ch][off..off + 2];
            for n in 0..nb_osamples {
                let v = read_f64(dst, n);
                let r = run_lowpassd(&lp, v, w);
                write_f64(dst, n, r);
            }
        }

        for n in 0..nb_osamples {
            let v = read_f64(dst, n);
            let r = softclip_f64(kind, v, factor, param) * gain;
            write_f64(dst, n, r);
        }

        if oversample > 1 {
            let w = &mut self.down_state_d[ch][off..off + 2];
            for n in 0..nb_osamples {
                let v = read_f64(dst, n);
                let r = run_lowpassd(&lp, v, w);
                write_f64(dst, n, r);
            }
        }

        for n in 0..ns {
            let v = read_f64(dst, n * oversample);
            write_f64(dst, n, v * scale);
        }
    }
}

impl FilterInstance for ASoftClipFilter {
    fn name(&self) -> &str {
        "asoftclip"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn query_formats(&self, _in_fmt: i32) -> Vec<i32> {
        vec![AV_SAMPLE_FMT_FLTP, AV_SAMPLE_FMT_DBLP]
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        self.config_input(link)
    }
    fn filter_frame(&mut self, link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            self.config_input(link)?;
        }
        if link.media_type != MEDIA_AUDIO || frame.format != self.format {
            return Err(EINVAL);
        }
        let channels = channels_of(&frame, link);
        if channels != self.channels {
            return Err(EINVAL);
        }
        let ns = frame.nb_samples.max(0) as usize;
        if ns == 0 {
            return Ok(frame);
        }
        let oversample = self.oversample.max(1) as usize;
        let (_, layout, rate, tb) = audio_link_params(link, &frame);
        let src = plane_snapshot(&frame, channels);

        let inplace = frame.is_writable() && oversample == 1;
        let mut out = if inplace {
            frame
        } else {
            let mut o = alloc_audio_frame(self.format, channels, layout, rate, tb, ns * oversample);
            copy_props(&mut o, &frame);
            o
        };

        for c in 0..channels {
            let mut local = out.plane(c).to_vec();
            if self.format == AV_SAMPLE_FMT_FLTP {
                self.filter_channel_f32(&mut local, &src[c], ns, c);
            } else {
                self.filter_channel_f64(&mut local, &src[c], ns, c);
            }
            let dst = out.plane_mut(c);
            let n = local.len().min(dst.len());
            dst[..n].copy_from_slice(&local[..n]);
        }

        if !inplace {
            out.nb_samples /= oversample as i32;
        }
        Ok(out)
    }
}

// ================================================================ asupercut
//
// libavfilter/af_asupercut.c

/// Which of the four filter classes sharing `af_asupercut.c` this instance is.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SuperCutKind {
    SubCut,
    SuperCut,
    SuperPass,
    SuperStop,
}

impl SuperCutKind {
    fn name(self) -> &'static str {
        match self {
            SuperCutKind::SubCut => "asubcut",
            SuperCutKind::SuperCut => "asupercut",
            SuperCutKind::SuperPass => "asuperpass",
            SuperCutKind::SuperStop => "asuperstop",
        }
    }
}

/// `BiquadCoeffs` (af_asupercut.c).
#[derive(Clone, Copy, Default)]
struct BiquadCoeffs {
    a1: f64,
    a2: f64,
    b0: f64,
    b1: f64,
    b2: f64,
}

/// `af_asupercut.c` - the shared high-order Butterworth filter context.
pub struct ASuperCutFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    kind: SuperCutKind,
    /// `cutoff`/`centerf` (default depends on the class).
    pub cutoff: f64,
    /// `order`.
    pub order: i32,
    /// `level`.
    pub level: f64,
    /// `qfactor` (asuperpass/asuperstop only).
    pub qfactor: f64,
    filter_count: i32,
    bypass: bool,
    coeffs: [BiquadCoeffs; 10],
    /// `s->w` at float precision (FLTP).
    w_f32: Vec<[f32; 20]>,
    /// `s->w` at double precision (DBLP).
    w_f64: Vec<[f64; 20]>,
    channels: usize,
    format: i32,
    configured: bool,
}

impl ASuperCutFilter {
    pub fn parse(args: &str, kind: SuperCutKind) -> Result<Box<Self>, i32> {
        let cutoff = match kind {
            SuperCutKind::SubCut => 20.0,
            SuperCutKind::SuperCut => 20000.0,
            SuperCutKind::SuperPass | SuperCutKind::SuperStop => 1000.0,
        };
        let order = match kind {
            SuperCutKind::SubCut | SuperCutKind::SuperCut => 10,
            SuperCutKind::SuperPass | SuperCutKind::SuperStop => 4,
        };
        let mut s = Self {
            in_pads: vec![FilterPad::with_formats(
                "default",
                MEDIA_AUDIO,
                &[AV_SAMPLE_FMT_FLTP, AV_SAMPLE_FMT_DBLP],
            )],
            out_pads: vec![FilterPad::with_formats(
                "default",
                MEDIA_AUDIO,
                &[AV_SAMPLE_FMT_FLTP, AV_SAMPLE_FMT_DBLP],
            )],
            kind,
            cutoff,
            order,
            level: 1.0,
            qfactor: 1.0,
            filter_count: 0,
            bypass: false,
            coeffs: [BiquadCoeffs::default(); 10],
            w_f32: Vec::new(),
            w_f64: Vec::new(),
            channels: 0,
            format: -1,
            configured: false,
        };
        let positional: &[&str] = match kind {
            SuperCutKind::SubCut | SuperCutKind::SuperCut => &["cutoff", "order", "level"],
            SuperCutKind::SuperPass | SuperCutKind::SuperStop => {
                &["centerf", "order", "qfactor", "level"]
            }
        };
        walk_opts(args, positional, |key, val| {
            match (kind, key) {
                (SuperCutKind::SubCut | SuperCutKind::SuperCut, "cutoff") => {
                    let (lo, hi) = if kind == SuperCutKind::SubCut {
                        (2.0, 200.0)
                    } else {
                        (20000.0, 192000.0)
                    };
                    s.cutoff = parse_double_opt(val, lo, hi)?;
                }
                (SuperCutKind::SuperPass | SuperCutKind::SuperStop, "centerf") => {
                    s.cutoff = parse_double_opt(val, 2.0, 999999.0)?;
                }
                (_, "order") => {
                    let (lo, hi) = match kind {
                        SuperCutKind::SubCut | SuperCutKind::SuperCut => (3.0, 20.0),
                        _ => (4.0, 20.0),
                    };
                    s.order = parse_int_opt(val, lo, hi)? as i32;
                }
                (SuperCutKind::SubCut | SuperCutKind::SuperCut, "level") => {
                    s.level = parse_double_opt(val, 0.0, 1.0)?;
                }
                (SuperCutKind::SuperPass | SuperCutKind::SuperStop, "level") => {
                    s.level = parse_double_opt(val, 0.0, 2.0)?;
                }
                (SuperCutKind::SuperPass | SuperCutKind::SuperStop, "qfactor") => {
                    s.qfactor = parse_double_opt(val, 0.01, 100.0)?;
                }
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        Ok(Box::new(s))
    }

    /// `calc_q_factors()`.
    fn calc_q_factors(n: i32, q: &mut [f64; 10]) {
        let nd = f64::from(n);
        for i in 0..(n / 2) as usize {
            q[i] = 1.0
                / (-2.0
                    * (std::f64::consts::PI * (2.0 * (i as f64 + 1.0) + nd - 1.0) / (2.0 * nd))
                        .cos());
        }
    }

    /// `get_coeffs()`.
    fn get_coeffs(&mut self, sample_rate: i32) {
        let w0 = self.cutoff / f64::from(sample_rate);
        let k = (std::f64::consts::PI * w0).tan();
        let mut q = [0.0f64; 10];

        self.bypass = w0 >= 0.5;
        if self.bypass {
            return;
        }

        match self.kind {
            SuperCutKind::SubCut => {
                self.filter_count = self.order / 2 + (self.order & 1);
                Self::calc_q_factors(self.order, &mut q);
                if self.order & 1 != 0 {
                    let coeffs = &mut self.coeffs[0];
                    let omega = 2.0 * (std::f64::consts::PI * w0).tan();
                    coeffs.b0 = 2.0 / (2.0 + omega);
                    coeffs.b1 = -coeffs.b0;
                    coeffs.b2 = 0.0;
                    coeffs.a1 = -(omega - 2.0) / (2.0 + omega);
                    coeffs.a2 = 0.0;
                }
                for b in (self.order & 1) as usize..self.filter_count as usize {
                    let idx = b - (self.order & 1) as usize;
                    let norm = 1.0 / (1.0 + k / q[idx] + k * k);
                    let coeffs = &mut self.coeffs[b];
                    coeffs.b0 = norm;
                    coeffs.b1 = -2.0 * coeffs.b0;
                    coeffs.b2 = coeffs.b0;
                    coeffs.a1 = -2.0 * (k * k - 1.0) * norm;
                    coeffs.a2 = -(1.0 - k / q[idx] + k * k) * norm;
                }
            }
            SuperCutKind::SuperCut => {
                self.filter_count = self.order / 2 + (self.order & 1);
                Self::calc_q_factors(self.order, &mut q);
                if self.order & 1 != 0 {
                    let coeffs = &mut self.coeffs[0];
                    let omega = 2.0 * (std::f64::consts::PI * w0).tan();
                    coeffs.b0 = omega / (2.0 + omega);
                    coeffs.b1 = coeffs.b0;
                    coeffs.b2 = 0.0;
                    coeffs.a1 = -(omega - 2.0) / (2.0 + omega);
                    coeffs.a2 = 0.0;
                }
                for b in (self.order & 1) as usize..self.filter_count as usize {
                    let idx = b - (self.order & 1) as usize;
                    let norm = 1.0 / (1.0 + k / q[idx] + k * k);
                    let coeffs = &mut self.coeffs[b];
                    coeffs.b0 = k * k * norm;
                    coeffs.b1 = 2.0 * coeffs.b0;
                    coeffs.b2 = coeffs.b0;
                    coeffs.a1 = -2.0 * (k * k - 1.0) * norm;
                    coeffs.a2 = -(1.0 - k / q[idx] + k * k) * norm;
                }
            }
            SuperCutKind::SuperPass => {
                let theta_0 = 2.0 * std::f64::consts::PI * (self.cutoff / f64::from(sample_rate));
                self.filter_count = self.order / 2;
                let d_e = (2.0 * (theta_0 / (2.0 * self.qfactor)).tan()) / theta_0.sin();
                let mut b = 0usize;
                while b < self.filter_count as usize {
                    let d = 2.0
                        * (((b + 1) as f64 * std::f64::consts::PI)
                            / (2.0 * f64::from(self.filter_count)))
                        .sin();
                    let a = (1.0 + (d_e / 2.0).powf(2.0)) / (d * d_e / 2.0);
                    let dd = ((d_e * d) / (a + (a * a - 1.0).sqrt())).sqrt();
                    let bb = d * (d_e / 2.0) / dd;
                    let ww = bb + (bb * bb - 1.0).sqrt();
                    for j in 0..2 {
                        let theta = if j == 1 {
                            2.0 * ((theta_0 / 2.0).tan() / ww).atan()
                        } else {
                            2.0 * (ww * (theta_0 / 2.0).tan()).atan()
                        };
                        let beta = 0.5
                            * ((1.0 - (dd / 2.0) * theta.sin()) / (1.0 + (dd / 2.0) * theta.sin()));
                        let gamma = (0.5 + beta) * theta.cos();
                        let alpha =
                            0.5 * (0.5 - beta) * (1.0 + ((ww - (1.0 / ww)) / dd).powf(2.0)).sqrt();
                        let coeffs = &mut self.coeffs[b + j];
                        coeffs.a1 = 2.0 * gamma;
                        coeffs.a2 = -2.0 * beta;
                        coeffs.b0 = 2.0 * alpha;
                        coeffs.b1 = 0.0;
                        coeffs.b2 = -2.0 * alpha;
                    }
                    b += 2;
                }
            }
            SuperCutKind::SuperStop => {
                let theta_0 = 2.0 * std::f64::consts::PI * (self.cutoff / f64::from(sample_rate));
                self.filter_count = self.order / 2;
                let d_e = (2.0 * (theta_0 / (2.0 * self.qfactor)).tan()) / theta_0.sin();
                let mut b = 0usize;
                while b < self.filter_count as usize {
                    let d = 2.0
                        * (((b + 1) as f64 * std::f64::consts::PI)
                            / (2.0 * f64::from(self.filter_count)))
                        .sin();
                    let a = (1.0 + (d_e / 2.0).powf(2.0)) / (d * d_e / 2.0);
                    let dd = ((d_e * d) / (a + (a * a - 1.0).sqrt())).sqrt();
                    let bb = d * (d_e / 2.0) / dd;
                    let ww = bb + (bb * bb - 1.0).sqrt();
                    for j in 0..2 {
                        let theta = if j == 1 {
                            2.0 * ((theta_0 / 2.0).tan() / ww).atan()
                        } else {
                            2.0 * (ww * (theta_0 / 2.0).tan()).atan()
                        };
                        let beta = 0.5
                            * ((1.0 - (dd / 2.0) * theta.sin()) / (1.0 + (dd / 2.0) * theta.sin()));
                        let gamma = (0.5 + beta) * theta.cos();
                        let alpha =
                            0.5 * (0.5 + beta) * ((1.0 - theta.cos()) / (1.0 - theta_0.cos()));
                        let coeffs = &mut self.coeffs[b + j];
                        coeffs.a1 = 2.0 * gamma;
                        coeffs.a2 = -2.0 * beta;
                        coeffs.b0 = 2.0 * alpha;
                        coeffs.b1 = -4.0 * alpha * theta_0.cos();
                        coeffs.b2 = 2.0 * alpha;
                    }
                    b += 2;
                }
            }
        }
    }

    fn config_input(&mut self, link: &Link) -> Result<(), i32> {
        if link.media_type != MEDIA_AUDIO {
            return Err(EINVAL);
        }
        if link.format != AV_SAMPLE_FMT_FLTP && link.format != AV_SAMPLE_FMT_DBLP {
            return Err(EINVAL);
        }
        let channels = if link.channels > 0 {
            link.channels as usize
        } else if link.channel_layout != 0 {
            link.channel_layout.count_ones() as usize
        } else {
            0
        };
        if channels == 0 || link.sample_rate <= 0 {
            return Err(EINVAL);
        }
        self.format = link.format;
        self.channels = channels;
        self.w_f32 = vec![[0.0; 20]; channels];
        self.w_f64 = vec![[0.0; 20]; channels];
        self.get_coeffs(link.sample_rate);
        self.configured = true;
        Ok(())
    }

    /// `FILTER(fltp, float)` body for one channel.
    fn filter_channel_f32(&mut self, src: &[u8], dst: &mut [u8], ns: usize, ch: usize) {
        let level = self.level;
        for b in 0..self.filter_count as usize {
            let coeffs = self.coeffs[b];
            let a1 = coeffs.a1 as f32;
            let a2 = coeffs.a2 as f32;
            let b0 = coeffs.b0 as f32;
            let b1 = coeffs.b1 as f32;
            let b2 = coeffs.b2 as f32;
            let w = &mut self.w_f32[ch][b * 2..b * 2 + 2];
            for n in 0..ns {
                let sin = if b > 0 {
                    read_f32(dst, n)
                } else {
                    (f64::from(read_f32(src, n)) * level) as f32
                };
                let sout = sin * b0 + w[0];
                w[0] = b1 * sin + w[1] + a1 * sout;
                w[1] = b2 * sin + a2 * sout;
                write_f32(dst, n, sout);
            }
        }
    }

    /// `FILTER(dblp, double)` body for one channel.
    fn filter_channel_f64(&mut self, src: &[u8], dst: &mut [u8], ns: usize, ch: usize) {
        let level = self.level;
        for b in 0..self.filter_count as usize {
            let coeffs = self.coeffs[b];
            let a1 = coeffs.a1;
            let a2 = coeffs.a2;
            let b0 = coeffs.b0;
            let b1 = coeffs.b1;
            let b2 = coeffs.b2;
            let w = &mut self.w_f64[ch][b * 2..b * 2 + 2];
            for n in 0..ns {
                let sin = if b > 0 {
                    read_f64(dst, n)
                } else {
                    read_f64(src, n) * level
                };
                let sout = sin * b0 + w[0];
                w[0] = b1 * sin + w[1] + a1 * sout;
                w[1] = b2 * sin + a2 * sout;
                write_f64(dst, n, sout);
            }
        }
    }
}

impl FilterInstance for ASuperCutFilter {
    fn name(&self) -> &str {
        self.kind.name()
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn query_formats(&self, _in_fmt: i32) -> Vec<i32> {
        vec![AV_SAMPLE_FMT_FLTP, AV_SAMPLE_FMT_DBLP]
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        self.config_input(link)
    }
    fn filter_frame(&mut self, link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            self.config_input(link)?;
        }
        if link.media_type != MEDIA_AUDIO || frame.format != self.format {
            return Err(EINVAL);
        }
        let channels = channels_of(&frame, link);
        if channels != self.channels {
            return Err(EINVAL);
        }
        if self.bypass {
            return Ok(frame);
        }
        let ns = frame.nb_samples.max(0) as usize;
        if ns == 0 {
            return Ok(frame);
        }
        let (_, layout, rate, tb) = audio_link_params(link, &frame);
        let src = plane_snapshot(&frame, channels);
        let inplace = frame.is_writable();
        let mut out = if inplace {
            frame
        } else {
            let mut o = alloc_audio_frame(self.format, channels, layout, rate, tb, ns);
            copy_props(&mut o, &frame);
            o
        };

        for ch in 0..channels {
            let mut local = out.plane(ch).to_vec();
            if self.format == AV_SAMPLE_FMT_FLTP {
                self.filter_channel_f32(&src[ch], &mut local, ns, ch);
            } else {
                self.filter_channel_f64(&src[ch], &mut local, ns, ch);
            }
            let dst = out.plane_mut(ch);
            let n = local.len().min(dst.len());
            dst[..n].copy_from_slice(&local[..n]);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn soft(args: &str) -> ASoftClipFilter {
        *ASoftClipFilter::parse(args).unwrap()
    }

    fn cut(kind: SuperCutKind, args: &str) -> ASuperCutFilter {
        *ASuperCutFilter::parse(args, kind).unwrap()
    }

    #[test]
    fn softclip_defaults() {
        let f = soft("");
        assert_eq!(f.softclip_type, ASC_TANH as i32);
        assert_eq!(f.oversample, 1);
        assert_eq!(f.threshold, 1.0);
        assert_eq!(f.output, 1.0);
        assert_eq!(f.param, 1.0);
    }

    #[test]
    fn softclip_named_and_positional() {
        assert_eq!(soft("hard").softclip_type, ASC_HARD as i32);
        assert_eq!(soft("erf").softclip_type, ASC_ERF as i32);
        let f = soft("sin:0.5:2:3:4");
        assert_eq!(f.softclip_type, ASC_SIN as i32);
        assert_eq!(f.threshold, 0.5);
        assert_eq!(f.output, 2.0);
        assert_eq!(f.param, 3.0);
        assert_eq!(f.oversample, 4);
        // range checks (opt.c checks the parsed double)
        assert!(ASoftClipFilter::parse("type=8").is_err());
        assert!(ASoftClipFilter::parse("type=-2").is_err());
        assert!(ASoftClipFilter::parse("threshold=0").is_err());
        assert!(ASoftClipFilter::parse("threshold=2").is_err());
        assert!(ASoftClipFilter::parse("output=0").is_err());
        assert!(ASoftClipFilter::parse("output=17").is_err());
        assert!(ASoftClipFilter::parse("param=0").is_err());
        assert!(ASoftClipFilter::parse("param=4").is_err());
        assert!(ASoftClipFilter::parse("oversample=0").is_err());
        assert!(ASoftClipFilter::parse("oversample=65").is_err());
        assert!(ASoftClipFilter::parse("bogus=1").is_err());
        assert!(ASoftClipFilter::parse("type").is_err());
    }

    #[test]
    fn supercut_defaults_and_ranges() {
        let f = cut(SuperCutKind::SuperCut, "");
        assert_eq!(f.cutoff, 20000.0);
        assert_eq!(f.order, 10);
        assert_eq!(f.level, 1.0);
        let f = cut(SuperCutKind::SuperCut, "30000:7:0.5");
        assert_eq!(f.cutoff, 30000.0);
        assert_eq!(f.order, 7);
        assert_eq!(f.level, 0.5);
        assert!(ASuperCutFilter::parse("3000", SuperCutKind::SuperCut).is_err());
        assert!(ASuperCutFilter::parse("cutoff=200000", SuperCutKind::SuperCut).is_err());
        assert!(ASuperCutFilter::parse("order=2", SuperCutKind::SuperCut).is_err());
        assert!(ASuperCutFilter::parse("order=21", SuperCutKind::SuperCut).is_err());
        assert!(ASuperCutFilter::parse("level=2", SuperCutKind::SuperCut).is_err());
    }

    #[test]
    fn subcut_defaults_and_ranges() {
        let f = cut(SuperCutKind::SubCut, "");
        assert_eq!(f.cutoff, 20.0);
        assert_eq!(f.order, 10);
        assert!(ASuperCutFilter::parse("cutoff=1", SuperCutKind::SubCut).is_err());
        assert!(ASuperCutFilter::parse("cutoff=201", SuperCutKind::SubCut).is_err());
        assert!(ASuperCutFilter::parse("centerf=100", SuperCutKind::SubCut).is_err());
    }

    #[test]
    fn superpass_superstop_options() {
        let f = cut(SuperCutKind::SuperPass, "");
        assert_eq!(f.cutoff, 1000.0);
        assert_eq!(f.order, 4);
        assert_eq!(f.qfactor, 1.0);
        assert_eq!(f.level, 1.0);
        let f = cut(SuperCutKind::SuperStop, "2000:6:2:0.5");
        assert_eq!(f.cutoff, 2000.0);
        assert_eq!(f.order, 6);
        assert_eq!(f.qfactor, 2.0);
        assert_eq!(f.level, 0.5);
        assert!(ASuperCutFilter::parse("qfactor=0", SuperCutKind::SuperPass).is_err());
        assert!(ASuperCutFilter::parse("qfactor=101", SuperCutKind::SuperPass).is_err());
        assert!(ASuperCutFilter::parse("order=3", SuperCutKind::SuperPass).is_err());
        assert!(ASuperCutFilter::parse("level=3", SuperCutKind::SuperStop).is_err());
        assert!(ASuperCutFilter::parse("cutoff=100", SuperCutKind::SuperPass).is_err());
    }

    #[test]
    fn supercut_bypass_flag() {
        let mut f = cut(SuperCutKind::SuperCut, "cutoff=192000");
        let mut link = Link::new(MEDIA_AUDIO);
        link.format = AV_SAMPLE_FMT_FLTP;
        link.channels = 1;
        link.sample_rate = 44100;
        f.configure(&link).unwrap();
        assert!(f.bypass);
    }

    #[test]
    fn erf_values() {
        // High-accuracy reference values.
        assert!((erf(0.5) - 0.5204998778130465).abs() < 1e-15);
        assert!((erf(1.0) - 0.8427007929497149).abs() < 1e-15);
        assert!((erf(2.0) - 0.9953222650189527).abs() < 1e-15);
        assert!((erf(-1.5) + 0.9661051464753107).abs() < 1e-15);
        assert_eq!(erf(0.0), 0.0);
        assert!(erf(f64::NAN).is_nan());
        // fdlibm float path.
        assert_eq!(erff(0.0), 0.0);
        assert!((erff(1.0) - 0.8427008).abs() < 1e-6);
        assert!((erff(-1.0) + 0.8427008).abs() < 1e-6);
    }

    #[test]
    fn clip_nan_maps_to_min() {
        assert_eq!(av_clipf(f32::NAN, -1.0, 1.0), -1.0);
        assert_eq!(av_clipd(f64::NAN, -2.0, 3.0), -2.0);
    }
}
