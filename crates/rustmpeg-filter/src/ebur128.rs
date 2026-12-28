//! Port of `libavfilter/ebur128.c` + `ebur128.h` (FFmpeg release/9.1): the
//! EBU R128 / ITU-R BS.1770 loudness measurement core used by the `ebur128`
//! and `loudnorm` filters.
//!
//! Clean-room, literal port of the C source (725 lines).  Every function keeps
//! its upstream name and signature shape; the floating-point expressions are
//! transcribed in the exact source order (no reassociation, no FMA — Rust
//! never contracts, and the oracle was built with baseline `gcc -O2 -fwrapv`,
//! which neither contracts nor reassociates).  Integer accumulators use
//! `wrapping_*` where C's unsigned arithmetic wraps.
//!
//! # Layout / ownership differences (forced by safe Rust)
//!
//! * The C `FFEBUR128State` + heap-allocated `FFEBUR128StateInternal` (`st->d`)
//!   become one owned struct with an inline `d`; the `double *audio_data` ring
//!   buffer, the two 1000-entry histograms, `channel_map`, `sample_peak` and
//!   `data_ptrs` are `Vec`s.  `av_malloc`/`av_calloc`/`av_mallocz` therefore
//!   never fail here (they abort on OOM), so the only reachable `None` from
//!   [`ff_ebur128_init`] is the upstream "neither MODE_S nor MODE_M set" path.
//!   `av_malloc(0)` returning a valid pointer upstream is mirrored by empty
//!   `Vec`s, so `channels == 0` initialises successfully exactly like C.
//! * `ff_thread_once(&histogram_init, &init_histogram)` becomes a
//!   [`std::sync::OnceLock`]; the tables are computed with the same libm
//!   `pow` calls in the same order, so they are bit-identical (verified
//!   against the C oracle, see the unit test).
//! * The C `void **data_ptrs` indirection in `ff_ebur128_add_frames_double`
//!   (`buf[i] = src + i`, stride = channels) is modelled as a slice of
//!   per-channel subslices `&src[i..]`; `ebur128_filter_double` indexes
//!   `srcs[c][src_index + i * stride]` exactly like the pointer version.
//! * [`ff_ebur128_destroy`] takes `&mut Option<FFEBUR128State>` (like
//!   `av_frame_free`); dropping the struct frees every allocation.
//!
//! # Documented limits / upstream quirks preserved
//!
//! * `v[5][5]` is indexed by `channel_map[c] - 1`, so only channel-map values
//!   `0..=6` (`UNUSED`, `LEFT`, `RIGHT`, `CENTER`, `LEFT_SURROUND`/`Mp110`,
//!   `RIGHT_SURROUND`/`Mm110`, `DUAL_MONO`) are well defined.  Upstream
//!   `ff_ebur128_set_channel` happily accepts larger ITU values (`MpSC`,
//!   `Mp060`, `Mp090`, ...) which then write `v[ci]` out of bounds (UB / heap
//!   corruption); the Rust port panics on the out-of-bounds index instead.
//!   The oracle therefore only feeds audio for channel maps in `0..=6`.
//! * `Mp110 == LEFT_SURROUND == 4` and `Mm110 == RIGHT_SURROUND == 5`, so the
//!   1.41 surround weight in `ebur128_calc_gating_block` applies to the
//!   default 4/5/6-channel maps' surround channels.
//! * `samples_in_100ms == (samplerate + 5) / 10`; sample rates below 5 make it
//!   0 and upstream divides by zero.  Not reachable through normal use.
//! * `unsigned long` / `size_t` are modelled as `usize` (64-bit on every
//!   supported target), `unsigned int` as `u32`, `int` as `i32`.
//! * `ebur128_calc_relative_threshold` accumulates `above_thresh_counter`
//!   into a plain C `int` (32-bit) while `ebur128_gated_loudness` uses
//!   `size_t`; the port preserves that asymmetry (the int add promotes to
//!   `unsigned long` then truncates, reproduced with a 64-bit intermediate +
//!   `as i32`).  Only observable past 2^31 gating blocks.
//!
//! # Oracle
//!
//! `tests/oracle_filter_ebur128.rs` replays the transcript produced by a C
//! harness that `#include`s the verbatim `ebur128.c` and links the release/9.1
//! static `libavutil.a` (`gcc -O2 -fwrapv`, ASan+UBSan clean).  The
//! `HISTE`/`HISTB` records are checked bit-for-bit by the unit test below.

// The upstream `enum channel` / `enum mode` enumerators (FF_EBUR128_Mp030,
// FF_EBUR128_Up000, ...) are mixed-case by definition and must be kept
// verbatim for API parity.
#![allow(non_upper_case_globals)]

use std::sync::OnceLock;

use rustmpeg_util::error::averror;
use rustmpeg_util::mem::EINVAL;

/// `ALMOST_ZERO` (unused by the 9.1 source but kept for parity).
#[allow(dead_code)]
const ALMOST_ZERO: f64 = 0.000001;

/// `RELATIVE_GATE` (-10.0).
const RELATIVE_GATE: f64 = -10.0;

// ---------------------------------------------------------------------------
// enum channel (ebur128.h)
// ---------------------------------------------------------------------------

pub const FF_EBUR128_UNUSED: i32 = 0;
pub const FF_EBUR128_LEFT: i32 = 1;
pub const FF_EBUR128_Mp030: i32 = 1;
pub const FF_EBUR128_RIGHT: i32 = 2;
pub const FF_EBUR128_Mm030: i32 = 2;
pub const FF_EBUR128_CENTER: i32 = 3;
pub const FF_EBUR128_Mp000: i32 = 3;
pub const FF_EBUR128_LEFT_SURROUND: i32 = 4;
pub const FF_EBUR128_Mp110: i32 = 4;
pub const FF_EBUR128_RIGHT_SURROUND: i32 = 5;
pub const FF_EBUR128_Mm110: i32 = 5;
pub const FF_EBUR128_DUAL_MONO: i32 = 6;
pub const FF_EBUR128_MpSC: i32 = 7;
pub const FF_EBUR128_MmSC: i32 = 8;
pub const FF_EBUR128_Mp060: i32 = 9;
pub const FF_EBUR128_Mm060: i32 = 10;
pub const FF_EBUR128_Mp090: i32 = 11;
pub const FF_EBUR128_Mm090: i32 = 12;
pub const FF_EBUR128_Mp135: i32 = 13;
pub const FF_EBUR128_Mm135: i32 = 14;
pub const FF_EBUR128_Mp180: i32 = 15;
pub const FF_EBUR128_Up000: i32 = 16;
pub const FF_EBUR128_Up030: i32 = 17;
pub const FF_EBUR128_Um030: i32 = 18;
pub const FF_EBUR128_Up045: i32 = 19;
pub const FF_EBUR128_Um045: i32 = 20;
pub const FF_EBUR128_Up090: i32 = 21;
pub const FF_EBUR128_Um090: i32 = 22;
pub const FF_EBUR128_Up110: i32 = 23;
pub const FF_EBUR128_Um110: i32 = 24;
pub const FF_EBUR128_Up135: i32 = 25;
pub const FF_EBUR128_Um135: i32 = 26;
pub const FF_EBUR128_Up180: i32 = 27;
pub const FF_EBUR128_Tp000: i32 = 28;
pub const FF_EBUR128_Bp000: i32 = 29;
pub const FF_EBUR128_Bp045: i32 = 30;
pub const FF_EBUR128_Bm045: i32 = 31;

// ---------------------------------------------------------------------------
// enum mode (ebur128.h)
// ---------------------------------------------------------------------------

pub const FF_EBUR128_MODE_M: i32 = 1 << 0;
pub const FF_EBUR128_MODE_S: i32 = (1 << 1) | FF_EBUR128_MODE_M;
pub const FF_EBUR128_MODE_I: i32 = (1 << 2) | FF_EBUR128_MODE_M;
pub const FF_EBUR128_MODE_LRA: i32 = (1 << 3) | FF_EBUR128_MODE_S;
pub const FF_EBUR128_MODE_SAMPLE_PEAK: i32 = (1 << 4) | FF_EBUR128_MODE_M;

/// `DECLARE_ALIGNED(32, double, histogram_energies)[1000]` +
/// `histogram_energy_boundaries[1001]`, filled once by [`init_histogram`].
struct HistogramTables {
    energies: [f64; 1000],
    boundaries: [f64; 1001],
}

/// `static AVOnce histogram_init = AV_ONCE_INIT;`
static HISTOGRAM_INIT: OnceLock<HistogramTables> = OnceLock::new();

/// `static void init_histogram(void)` — verbatim, including the evaluation
/// order of the `pow` arguments.
fn init_histogram() -> HistogramTables {
    let mut energies = [0.0f64; 1000];
    let mut boundaries = [0.0f64; 1001];
    boundaries[0] = 10.0f64.powf((-70.0 + 0.691) / 10.0);
    for i in 0..1000 {
        energies[i] = 10.0f64.powf(((i as f64) / 10.0 - 69.95 + 0.691) / 10.0);
    }
    for i in 1..1001 {
        boundaries[i] = 10.0f64.powf(((i as f64) / 10.0 - 70.0 + 0.691) / 10.0);
    }
    HistogramTables {
        energies,
        boundaries,
    }
}

/// Accessor that triggers the one-time initialisation (`ff_thread_once`).
fn histograms() -> &'static HistogramTables {
    HISTOGRAM_INIT.get_or_init(init_histogram)
}

/// `struct FFEBUR128StateInternal` (ebur128.c).  `data_ptrs` is not stored:
/// the interleaved entry point builds per-channel subslices on the fly.
#[derive(Debug)]
struct FFEBUR128StateInternal {
    /// Filtered audio data (ring buffer), `audio_data_frames * channels`.
    audio_data: Vec<f64>,
    audio_data_frames: usize,
    audio_data_index: usize,
    needed_frames: usize,
    channel_map: Vec<i32>,
    samples_in_100ms: usize,
    b: [f64; 5],
    a: [f64; 5],
    v: [[f64; 5]; 5],
    block_energy_histogram: Vec<u64>,
    short_term_block_energy_histogram: Vec<u64>,
    short_term_frame_counter: usize,
    sample_peak: Vec<f64>,
    window: usize,
}

/// `typedef struct FFEBUR128State` (ebur128.h) — public fields match.
#[derive(Debug)]
pub struct FFEBUR128State {
    pub mode: i32,
    pub channels: u32,
    pub samplerate: u64,
    d: FFEBUR128StateInternal,
}

/// `static void ebur128_init_filter(FFEBUR128State * st)`.
fn ebur128_init_filter(st: &mut FFEBUR128State) {
    let samplerate = st.samplerate as f64;

    let mut f0 = 1681.974450955533f64;
    let g = 3.999843853973347f64;
    let mut q = 0.7071752369554196f64;

    let mut k = (std::f64::consts::PI * f0 / samplerate).tan();
    let vh = 10.0f64.powf(g / 20.0);
    let vb = vh.powf(0.4996667741545416);

    let mut pb = [0.0f64; 3];
    let mut pa = [1.0f64, 0.0, 0.0];
    let rb = [1.0f64, -2.0, 1.0];
    let mut ra = [1.0f64, 0.0, 0.0];

    let a0 = 1.0 + k / q + k * k;
    pb[0] = (vh + vb * k / q + k * k) / a0;
    pb[1] = 2.0 * (k * k - vh) / a0;
    pb[2] = (vh - vb * k / q + k * k) / a0;
    pa[1] = 2.0 * (k * k - 1.0) / a0;
    pa[2] = (1.0 - k / q + k * k) / a0;

    f0 = 38.13547087602444;
    q = 0.5003270373238773;
    k = (std::f64::consts::PI * f0 / samplerate).tan();

    let denom = 1.0 + k / q + k * k;
    ra[1] = 2.0 * (k * k - 1.0) / denom;
    ra[2] = (1.0 - k / q + k * k) / denom;

    st.d.b[0] = pb[0] * rb[0];
    st.d.b[1] = pb[0] * rb[1] + pb[1] * rb[0];
    st.d.b[2] = pb[0] * rb[2] + pb[1] * rb[1] + pb[2] * rb[0];
    st.d.b[3] = pb[1] * rb[2] + pb[2] * rb[1];
    st.d.b[4] = pb[2] * rb[2];

    st.d.a[0] = pa[0] * ra[0];
    st.d.a[1] = pa[0] * ra[1] + pa[1] * ra[0];
    st.d.a[2] = pa[0] * ra[2] + pa[1] * ra[1] + pa[2] * ra[0];
    st.d.a[3] = pa[1] * ra[2] + pa[2] * ra[1];
    st.d.a[4] = pa[2] * ra[2];

    for i in 0..5 {
        for j in 0..5 {
            st.d.v[i][j] = 0.0;
        }
    }
}

/// `static int ebur128_init_channel_map(FFEBUR128State * st)` (allocation
/// failure folded into the caller's `Option`).
fn ebur128_init_channel_map(st: &mut FFEBUR128State) {
    let channels = st.channels as usize;
    st.d.channel_map = vec![0i32; channels];
    if st.channels == 4 {
        st.d.channel_map[0] = FF_EBUR128_LEFT;
        st.d.channel_map[1] = FF_EBUR128_RIGHT;
        st.d.channel_map[2] = FF_EBUR128_LEFT_SURROUND;
        st.d.channel_map[3] = FF_EBUR128_RIGHT_SURROUND;
    } else if st.channels == 5 {
        st.d.channel_map[0] = FF_EBUR128_LEFT;
        st.d.channel_map[1] = FF_EBUR128_RIGHT;
        st.d.channel_map[2] = FF_EBUR128_CENTER;
        st.d.channel_map[3] = FF_EBUR128_LEFT_SURROUND;
        st.d.channel_map[4] = FF_EBUR128_RIGHT_SURROUND;
    } else {
        for i in 0..channels {
            st.d.channel_map[i] = match i {
                0 => FF_EBUR128_LEFT,
                1 => FF_EBUR128_RIGHT,
                2 => FF_EBUR128_CENTER,
                3 => FF_EBUR128_UNUSED,
                4 => FF_EBUR128_LEFT_SURROUND,
                5 => FF_EBUR128_RIGHT_SURROUND,
                _ => FF_EBUR128_UNUSED,
            };
        }
    }
}

/// `FFEBUR128State *ff_ebur128_init(unsigned int channels, unsigned long
/// samplerate, unsigned long window, int mode)`.
///
/// Returns `None` exactly where upstream returns `NULL`: when neither
/// `FF_EBUR128_MODE_S` nor `FF_EBUR128_MODE_M` is set (the allocation-failure
/// paths are unreachable with infallible `Vec` allocation).
pub fn ff_ebur128_init(
    channels: u32,
    samplerate: u64,
    window: u64,
    mode: i32,
) -> Option<FFEBUR128State> {
    let mut st = FFEBUR128State {
        mode,
        channels,
        samplerate,
        d: FFEBUR128StateInternal {
            audio_data: Vec::new(),
            audio_data_frames: 0,
            audio_data_index: 0,
            needed_frames: 0,
            channel_map: Vec::new(),
            samples_in_100ms: 0,
            b: [0.0; 5],
            a: [0.0; 5],
            v: [[0.0; 5]; 5],
            block_energy_histogram: Vec::new(),
            short_term_block_energy_histogram: Vec::new(),
            short_term_frame_counter: 0,
            sample_peak: Vec::new(),
            window: 0,
        },
    };

    ebur128_init_channel_map(&mut st);

    st.d.sample_peak = vec![0.0f64; channels as usize];

    st.d.samples_in_100ms = samplerate.wrapping_add(5) as usize / 10;
    st.mode = mode;
    if (mode & FF_EBUR128_MODE_S) == FF_EBUR128_MODE_S {
        st.d.window = window.max(3000) as usize;
    } else if (mode & FF_EBUR128_MODE_M) == FF_EBUR128_MODE_M {
        st.d.window = window.max(400) as usize;
    } else {
        return None;
    }
    st.d.audio_data_frames =
        (st.samplerate.wrapping_mul(st.d.window as u64) / 1000) as usize;
    if st.d.audio_data_frames % st.d.samples_in_100ms != 0 {
        /* round up to multiple of samples_in_100ms */
        st.d.audio_data_frames = st.d.audio_data_frames
            + st.d.samples_in_100ms
            - (st.d.audio_data_frames % st.d.samples_in_100ms);
    }
    st.d.audio_data = vec![0.0f64; st.d.audio_data_frames * channels as usize];

    ebur128_init_filter(&mut st);

    st.d.block_energy_histogram = vec![0u64; 1000];
    st.d.short_term_block_energy_histogram = vec![0u64; 1000];
    st.d.short_term_frame_counter = 0;

    /* the first block needs 400ms of audio data */
    st.d.needed_frames = st.d.samples_in_100ms * 4;
    /* start at the beginning of the buffer */
    st.d.audio_data_index = 0;

    /* ff_thread_once(&histogram_init, &init_histogram) */
    let _ = histograms();

    Some(st)
}

/// `void ff_ebur128_destroy(FFEBUR128State ** st)`.
pub fn ff_ebur128_destroy(st: &mut Option<FFEBUR128State>) {
    *st = None;
}

/// `EBUR128_FILTER(double, 1.0)` → `ebur128_filter_double`.
fn ebur128_filter_double(
    st: &mut FFEBUR128State,
    srcs: &[&[f64]],
    src_index: usize,
    frames: usize,
    stride: usize,
) {
    let channels = st.channels as usize;
    let mode = st.mode;
    let FFEBUR128StateInternal {
        audio_data,
        audio_data_index,
        channel_map,
        b,
        a,
        v,
        sample_peak,
        ..
    } = &mut st.d;
    let audio_data = &mut audio_data[*audio_data_index..];

    if (mode & FF_EBUR128_MODE_SAMPLE_PEAK) == FF_EBUR128_MODE_SAMPLE_PEAK {
        for c in 0..channels {
            let mut max = 0.0f64;
            for i in 0..frames {
                let v = srcs[c][src_index + i * stride];
                if v > max {
                    max = v;
                } else if -v > max {
                    max = -1.0 * v;
                }
            }
            max /= 1.0;
            if max > sample_peak[c] {
                sample_peak[c] = max;
            }
        }
    }
    for c in 0..channels {
        let mut ci = channel_map[c] - 1;
        if ci < 0 {
            continue;
        } else if ci == FF_EBUR128_DUAL_MONO - 1 {
            ci = 0; /* dual mono */
        }
        let ci = ci as usize;
        for i in 0..frames {
            v[ci][0] = (srcs[c][src_index + i * stride] / 1.0)
                - a[1] * v[ci][1]
                - a[2] * v[ci][2]
                - a[3] * v[ci][3]
                - a[4] * v[ci][4];
            audio_data[i * channels + c] = b[0] * v[ci][0]
                + b[1] * v[ci][1]
                + b[2] * v[ci][2]
                + b[3] * v[ci][3]
                + b[4] * v[ci][4];
            v[ci][4] = v[ci][3];
            v[ci][3] = v[ci][2];
            v[ci][2] = v[ci][1];
            v[ci][1] = v[ci][0];
        }
        v[ci][4] = if v[ci][4].abs() < f64::MIN_POSITIVE {
            0.0
        } else {
            v[ci][4]
        };
        v[ci][3] = if v[ci][3].abs() < f64::MIN_POSITIVE {
            0.0
        } else {
            v[ci][3]
        };
        v[ci][2] = if v[ci][2].abs() < f64::MIN_POSITIVE {
            0.0
        } else {
            v[ci][2]
        };
        v[ci][1] = if v[ci][1].abs() < f64::MIN_POSITIVE {
            0.0
        } else {
            v[ci][1]
        };
    }
}

/// `static double ebur128_energy_to_loudness(double energy)`.
fn ebur128_energy_to_loudness(energy: f64) -> f64 {
    10.0 * energy.log10() - 0.691
}

/// `static size_t find_histogram_index(double energy)`.
fn find_histogram_index(energy: f64) -> usize {
    let hist = histograms();
    let mut index_min = 0usize;
    let mut index_max = 1000usize;
    loop {
        let index_mid = (index_min + index_max) / 2;
        if energy >= hist.boundaries[index_mid] {
            index_min = index_mid;
        } else {
            index_max = index_mid;
        }
        if index_max - index_min == 1 {
            break;
        }
    }
    index_min
}

/// `static void ebur128_calc_gating_block(FFEBUR128State * st, size_t
/// frames_per_block, double *optional_output)`.
fn ebur128_calc_gating_block(
    st: &mut FFEBUR128State,
    frames_per_block: usize,
    optional_output: Option<&mut f64>,
) {
    let channels = st.channels as usize;
    let hist = histograms();
    let d = &mut st.d;
    let mut sum = 0.0f64;
    for c in 0..channels {
        if d.channel_map[c] == FF_EBUR128_UNUSED {
            continue;
        }
        let mut channel_sum = 0.0f64;
        if d.audio_data_index < frames_per_block * channels {
            for i in 0..d.audio_data_index / channels {
                let x = d.audio_data[i * channels + c];
                channel_sum += x * x;
            }
            let start =
                d.audio_data_frames - (frames_per_block - d.audio_data_index / channels);
            for i in start..d.audio_data_frames {
                let x = d.audio_data[i * channels + c];
                channel_sum += x * x;
            }
        } else {
            let start = d.audio_data_index / channels - frames_per_block;
            let end = d.audio_data_index / channels;
            for i in start..end {
                let x = d.audio_data[i * channels + c];
                channel_sum += x * x;
            }
        }
        let map = d.channel_map[c];
        if map == FF_EBUR128_Mp110
            || map == FF_EBUR128_Mm110
            || map == FF_EBUR128_Mp060
            || map == FF_EBUR128_Mm060
            || map == FF_EBUR128_Mp090
            || map == FF_EBUR128_Mm090
        {
            channel_sum *= 1.41;
        } else if map == FF_EBUR128_DUAL_MONO {
            channel_sum *= 2.0;
        }
        sum += channel_sum;
    }
    sum /= frames_per_block as f64;
    match optional_output {
        Some(out) => *out = sum,
        None => {
            if sum >= hist.boundaries[0] {
                let idx = find_histogram_index(sum);
                d.block_energy_histogram[idx] =
                    d.block_energy_histogram[idx].wrapping_add(1);
            }
        }
    }
}

/// `int ff_ebur128_set_channel(FFEBUR128State * st, unsigned int channel_number,
/// int value)`.
pub fn ff_ebur128_set_channel(st: &mut FFEBUR128State, channel_number: u32, value: i32) -> i32 {
    if channel_number >= st.channels {
        return 1;
    }
    if value == FF_EBUR128_DUAL_MONO && (st.channels != 1 || channel_number != 0) {
        return 1;
    }
    st.d.channel_map[channel_number as usize] = value;
    0
}

/// `EBUR128_ADD_FRAMES_PLANAR(double)` → `ebur128_add_frames_planar_double`.
fn ebur128_add_frames_planar_double(
    st: &mut FFEBUR128State,
    srcs: &[&[f64]],
    frames: usize,
    stride: usize,
) {
    let channels = st.channels as usize;
    let mut src_index = 0usize;
    let mut frames = frames;
    while frames > 0 {
        let needed_frames = st.d.needed_frames;
        if frames >= needed_frames {
            ebur128_filter_double(st, srcs, src_index, needed_frames, stride);
            src_index += needed_frames * stride;
            frames -= needed_frames;
            st.d.audio_data_index += needed_frames * channels;
            /* calculate the new gating block */
            let mode = st.mode;
            if (mode & FF_EBUR128_MODE_I) == FF_EBUR128_MODE_I {
                let frames_per_block = st.d.samples_in_100ms * 4;
                ebur128_calc_gating_block(st, frames_per_block, None);
            }
            if (mode & FF_EBUR128_MODE_LRA) == FF_EBUR128_MODE_LRA {
                st.d.short_term_frame_counter += needed_frames;
                if st.d.short_term_frame_counter == st.d.samples_in_100ms * 30 {
                    let mut st_energy = 0.0f64;
                    ebur128_energy_shortterm(st, &mut st_energy);
                    let hist = histograms();
                    if st_energy >= hist.boundaries[0] {
                        let idx = find_histogram_index(st_energy);
                        st.d.short_term_block_energy_histogram[idx] =
                            st.d.short_term_block_energy_histogram[idx].wrapping_add(1);
                    }
                    st.d.short_term_frame_counter = st.d.samples_in_100ms * 20;
                }
            }
            /* 100ms are needed for all blocks besides the first one */
            st.d.needed_frames = st.d.samples_in_100ms;
            /* reset audio_data_index when buffer full */
            if st.d.audio_data_index == st.d.audio_data_frames * channels {
                st.d.audio_data_index = 0;
            }
        } else {
            ebur128_filter_double(st, srcs, src_index, frames, stride);
            st.d.audio_data_index += frames * channels;
            let mode = st.mode;
            if (mode & FF_EBUR128_MODE_LRA) == FF_EBUR128_MODE_LRA {
                st.d.short_term_frame_counter += frames;
            }
            st.d.needed_frames -= frames;
            frames = 0;
        }
    }
}

/// `FF_EBUR128_ADD_FRAMES(double)` → `ff_ebur128_add_frames_double`.
///
/// `src` holds `frames * channels` interleaved samples.
pub fn ff_ebur128_add_frames_double(st: &mut FFEBUR128State, src: &[f64], frames: usize) {
    let channels = st.channels as usize;
    let srcs: Vec<&[f64]> = (0..channels)
        .map(|i| src.get(i..).unwrap_or(&[]))
        .collect();
    ebur128_add_frames_planar_double(st, &srcs, frames, channels);
}

/// `static int ebur128_calc_relative_threshold(FFEBUR128State **sts, size_t
/// size, double *relative_threshold)`.
///
/// Upstream accumulates into a plain `int` (not `size_t` like
/// `ebur128_gated_loudness`): `above_thresh_counter += block_energy_histogram[j]`
/// promotes the int to `unsigned long`, adds, then truncates back to `int`.
/// The 64-bit intermediate + `as i32` below reproduces that conversion chain
/// exactly (including the 32-bit wrap and the signed reinterpretation).
fn ebur128_calc_relative_threshold(
    sts: &[&FFEBUR128State],
    relative_threshold: &mut f64,
) -> i32 {
    let hist = histograms();
    let mut above_thresh_counter: i32 = 0;
    *relative_threshold = 0.0;

    for st in sts {
        for j in 0..1000 {
            *relative_threshold +=
                st.d.block_energy_histogram[j] as f64 * hist.energies[j];
            above_thresh_counter = (above_thresh_counter as u64)
                .wrapping_add(st.d.block_energy_histogram[j]) as i32;
        }
    }

    if above_thresh_counter != 0 {
        *relative_threshold /= above_thresh_counter as f64;
        *relative_threshold *= 10.0f64.powf(RELATIVE_GATE / 10.0);
    }

    above_thresh_counter
}

/// `static int ebur128_gated_loudness(FFEBUR128State ** sts, size_t size,
/// double *out)`.
fn ebur128_gated_loudness(sts: &[&FFEBUR128State], out: &mut f64) -> i32 {
    let hist = histograms();
    let mut gated_loudness = 0.0f64;
    let mut relative_threshold = 0.0f64;

    for st in sts {
        if (st.mode & FF_EBUR128_MODE_I) != FF_EBUR128_MODE_I {
            return averror(EINVAL);
        }
    }

    if ebur128_calc_relative_threshold(sts, &mut relative_threshold) == 0 {
        *out = f64::NEG_INFINITY;
        return 0;
    }

    let mut above_thresh_counter = 0usize;
    let start_index = if relative_threshold < hist.boundaries[0] {
        0
    } else {
        let mut start_index = find_histogram_index(relative_threshold);
        if relative_threshold > hist.energies[start_index] {
            start_index += 1;
        }
        start_index
    };
    for st in sts {
        for j in start_index..1000 {
            gated_loudness +=
                st.d.block_energy_histogram[j] as f64 * hist.energies[j];
            above_thresh_counter =
                above_thresh_counter.wrapping_add(st.d.block_energy_histogram[j] as usize);
        }
    }
    if above_thresh_counter == 0 {
        *out = f64::NEG_INFINITY;
        return 0;
    }
    gated_loudness /= above_thresh_counter as f64;
    *out = ebur128_energy_to_loudness(gated_loudness);
    0
}

/// `int ff_ebur128_relative_threshold(FFEBUR128State * st, double *out)`.
pub fn ff_ebur128_relative_threshold(st: &FFEBUR128State, out: &mut f64) -> i32 {
    let mut relative_threshold = 0.0f64;

    if (st.mode & FF_EBUR128_MODE_I) != FF_EBUR128_MODE_I {
        return averror(EINVAL);
    }

    if ebur128_calc_relative_threshold(&[st], &mut relative_threshold) == 0 {
        *out = -70.0;
        return 0;
    }

    *out = ebur128_energy_to_loudness(relative_threshold);
    0
}

/// `int ff_ebur128_loudness_global(FFEBUR128State * st, double *out)`.
pub fn ff_ebur128_loudness_global(st: &FFEBUR128State, out: &mut f64) -> i32 {
    ebur128_gated_loudness(&[st], out)
}

/// `static int ebur128_energy_in_interval(FFEBUR128State * st, size_t
/// interval_frames, double *out)`.
fn ebur128_energy_in_interval(
    st: &mut FFEBUR128State,
    interval_frames: usize,
    out: &mut f64,
) -> i32 {
    if interval_frames > st.d.audio_data_frames {
        return averror(EINVAL);
    }
    ebur128_calc_gating_block(st, interval_frames, Some(out));
    0
}

/// `static int ebur128_energy_shortterm(FFEBUR128State * st, double *out)`.
fn ebur128_energy_shortterm(st: &mut FFEBUR128State, out: &mut f64) -> i32 {
    let interval_frames = st.d.samples_in_100ms * 30;
    ebur128_energy_in_interval(st, interval_frames, out)
}

/// `int ff_ebur128_loudness_shortterm(FFEBUR128State * st, double *out)`.
///
/// Takes `&mut` (like the C non-const pointer) because the energy probe runs
/// `ebur128_calc_gating_block`, which is `&mut` upstream.
pub fn ff_ebur128_loudness_shortterm(st: &mut FFEBUR128State, out: &mut f64) -> i32 {
    let mut energy = 0.0f64;
    let error = ebur128_energy_shortterm(st, &mut energy);
    if error != 0 {
        return error;
    } else if energy <= 0.0 {
        *out = f64::NEG_INFINITY;
        return 0;
    }
    *out = ebur128_energy_to_loudness(energy);
    0
}

/// `int ff_ebur128_loudness_range_multiple(FFEBUR128State ** sts, size_t size,
/// double *out)` — EBU - TECH 3342.
pub fn ff_ebur128_loudness_range_multiple(
    sts: &[Option<&FFEBUR128State>],
    out: &mut f64,
) -> i32 {
    let hist = histograms();
    let mut hist_arr = [0u64; 1000];
    let mut stl_size = 0usize;
    let mut stl_power = 0.0f64;

    for st in sts {
        if let Some(st) = st {
            if (st.mode & FF_EBUR128_MODE_LRA) != FF_EBUR128_MODE_LRA {
                return averror(EINVAL);
            }
        }
    }

    for st in sts {
        let Some(st) = st else {
            continue;
        };
        for j in 0..1000 {
            hist_arr[j] = hist_arr[j].wrapping_add(st.d.short_term_block_energy_histogram[j]);
            stl_size = stl_size.wrapping_add(st.d.short_term_block_energy_histogram[j] as usize);
            stl_power +=
                st.d.short_term_block_energy_histogram[j] as f64 * hist.energies[j];
        }
    }
    if stl_size == 0 {
        *out = 0.0;
        return 0;
    }

    stl_power /= stl_size as f64;
    let stl_integrated = 10.0f64.powf(-20.0 / 10.0) * stl_power;

    let index = if stl_integrated < hist.boundaries[0] {
        0
    } else {
        let mut index = find_histogram_index(stl_integrated);
        if stl_integrated > hist.energies[index] {
            index += 1;
        }
        index
    };
    stl_size = 0;
    for j in index..1000 {
        stl_size = stl_size.wrapping_add(hist_arr[j] as usize);
    }
    if stl_size == 0 {
        *out = 0.0;
        return 0;
    }

    let percentile_low = ((stl_size - 1) as f64 * 0.1 + 0.5) as usize;
    let percentile_high = ((stl_size - 1) as f64 * 0.95 + 0.5) as usize;

    stl_size = 0;
    let mut j = index;
    while stl_size <= percentile_low {
        stl_size = stl_size.wrapping_add(hist_arr[j] as usize);
        j += 1;
    }
    let l_en = hist.energies[j - 1];
    while stl_size <= percentile_high {
        stl_size = stl_size.wrapping_add(hist_arr[j] as usize);
        j += 1;
    }
    let h_en = hist.energies[j - 1];
    *out = ebur128_energy_to_loudness(h_en) - ebur128_energy_to_loudness(l_en);
    0
}

/// `int ff_ebur128_loudness_range(FFEBUR128State * st, double *out)`.
pub fn ff_ebur128_loudness_range(st: &FFEBUR128State, out: &mut f64) -> i32 {
    ff_ebur128_loudness_range_multiple(&[Some(st)], out)
}

/// `int ff_ebur128_sample_peak(FFEBUR128State * st, unsigned int channel_number,
/// double *out)`.
pub fn ff_ebur128_sample_peak(
    st: &FFEBUR128State,
    channel_number: u32,
    out: &mut f64,
) -> i32 {
    if (st.mode & FF_EBUR128_MODE_SAMPLE_PEAK) != FF_EBUR128_MODE_SAMPLE_PEAK {
        return averror(EINVAL);
    } else if channel_number >= st.channels {
        return averror(EINVAL);
    }
    *out = st.d.sample_peak[channel_number as usize];
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The `HISTE`/`HISTB` records of the C oracle transcript are the bits of
    /// the verbatim upstream static tables; the `OnceLock` initialisation must
    /// reproduce them exactly (libm `pow` is correctly rounded, so it matches
    /// gcc's MPFR constant folding).
    #[test]
    fn ebur128_histogram_tables_match_c_oracle() {
        let fixture = include_str!("../tests/fixtures/ebur128_oracle.txt");
        let hist = histograms();
        let mut e_count = 0usize;
        let mut b_count = 0usize;
        for line in fixture.lines() {
            let mut it = line.split(' ');
            match it.next().unwrap_or("") {
                "HISTE" => {
                    let i: usize = it.next().unwrap().parse().unwrap();
                    let bits = u64::from_str_radix(it.next().unwrap(), 16).unwrap();
                    assert_eq!(hist.energies[i].to_bits(), bits, "energies[{i}]");
                    e_count += 1;
                }
                "HISTB" => {
                    let i: usize = it.next().unwrap().parse().unwrap();
                    let bits = u64::from_str_radix(it.next().unwrap(), 16).unwrap();
                    assert_eq!(
                        hist.boundaries[i].to_bits(),
                        bits,
                        "boundaries[{i}]"
                    );
                    b_count += 1;
                }
                _ => {}
            }
        }
        assert_eq!(e_count, 1000, "HISTE record count");
        assert_eq!(b_count, 1001, "HISTB record count");
    }

    /// Smoke test: the BS.1770 coefficients for 44.1 kHz are finite and the
    /// state initialises for every mode bit combination that upstream accepts.
    #[test]
    fn ebur128_init_modes() {
        for mode in [
            FF_EBUR128_MODE_M,
            FF_EBUR128_MODE_S,
            FF_EBUR128_MODE_I,
            FF_EBUR128_MODE_LRA,
            FF_EBUR128_MODE_SAMPLE_PEAK,
            31,
        ] {
            let st = ff_ebur128_init(2, 44100, 0, mode).expect("init");
            assert!(st.d.b.iter().all(|x| x.is_finite()));
            assert!(st.d.a.iter().all(|x| x.is_finite()));
            assert_eq!(st.d.samples_in_100ms, 4410);
            assert_eq!(st.d.needed_frames, 4410 * 4);
        }
        assert!(ff_ebur128_init(2, 44100, 0, 0).is_none());
        assert!(ff_ebur128_init(2, 44100, 0, 4).is_none());
    }
}
