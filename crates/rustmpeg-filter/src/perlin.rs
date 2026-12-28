//! Port of `libavfilter/perlin.c` + `perlin.h` (FFmpeg release/9.1): the
//! Perlin noise generator used by the `perlin` video source (`vsrc_perlin.c`).
//!
//! Clean-room, literal port of the C source (223 lines).  Every function keeps
//! its upstream name and signature shape; the floating-point expressions are
//! transcribed in the exact source order (no reassociation, no FMA — Rust
//! never contracts, and the oracle was built with baseline `gcc -O2 -fwrapv`,
//! which neither contracts nor reassociates).  Integer accumulators use
//! `wrapping_*` where C's `-fwrapv` wraps.
//!
//! # Layout / ownership differences (forced by safe Rust)
//!
//! * `FFPerlin` is a plain owned struct with the exact C field order; the
//!   `uint8_t permutations[512]` becomes `[u8; 512]`, the `enum
//!   FFPerlinRandomMode` becomes the [`FFPerlinRandomMode`] enum and the
//!   `unsigned int random_seed` a `u32`.
//! * `ff_perlin_init()` takes `&mut FFPerlin` (the C `FFPerlin *`) and
//!   `ff_perlin_get()` takes `&FFPerlin`.
//! * The file-scope `static uint8_t ken_permutations[]` becomes the private
//!   `KEN_PERMUTATIONS` table; `inc()`/`grad()`/`fade()`/`lerp()`/
//!   `perlin_get()` are private (C `static`).
//! * The C `AVLFG lfg` stack context is [`rustmpeg_util::lfg::AVLFG`] from
//!   the workspace `libavutil/lfg.c` port; `av_get_random_seed()` is the
//!   workspace `libavutil/random_seed.c` port.
//!
//! # Documented limits / upstream quirks preserved
//!
//! * `inc(int num, int period)` is called from `perlin_get()` as
//!   `inc(yi, period)` where the C `period` is a `double`: the implicit
//!   double→int conversion truncates toward zero, so a fractional period
//!   (e.g. `2.5`) wraps coordinates with `fmod(x, 2.5)` but wraps the
//!   lattice with `(int)2.5 == 2`.  The port reproduces this by converting
//!   once with [`c_int`].
//! * C `(int)x` / `(int)period` float→int conversions are UB when out of
//!   `i32` range or NaN.  The reference x86-64 gcc `-O2 -fwrapv` build
//!   emits `cvttsd2si`, which yields `i32::MIN` ("integer indefinite") for
//!   those inputs; [`c_int`] reproduces that exactly, so the port is
//!   bit-exact with the oracle even for the out-of-range coordinates that
//!   high octaves produce (`x * frequency` past 2^31).  On a
//!   saturating-conversion target (ARM `FCVTZS`) the C oracle itself would
//!   differ; this port matches the x86-64 reference build.
//! * `ff_perlin_get()` with `octaves <= 0` returns `0.0 / 0.0` (NaN), exactly
//!   like C; the accumulation loop is simply skipped.
//! * `FF_PERLIN_RANDOM_MODE_RANDOM` reseeds from [`av_get_random_seed`]
//!   (OS entropy) and is therefore non-deterministic, exactly like C.  The
//!   oracle fixture only covers the deterministic `KEN` and `SEED` modes.
//! * `FF_PERLIN_RANDOM_MODE_NB` (3) and any other mode value fall into the
//!   C `else` branch (LFG shuffle with the caller's seed); the Rust enum
//!   maps `3` to [`FFPerlinRandomMode::Nb`] and normalises truly unknown
//!   `from_i32` values to [`FFPerlinRandomMode::Seed`], which is
//!   behaviourally identical (the stored mode is never read after init).
//!
//! # Oracle
//!
//! `tests/oracle_filter_perlin.rs` replays the transcript produced by a C
//! harness that `#include`s the **verbatim** upstream `perlin.c` and links
//! the release/9.1 static `libavutil.a` (`gcc -O2 -fwrapv`).  Every
//! `ff_perlin_init()` permutations table (512 bytes) and every
//! `ff_perlin_get()` result (raw IEEE-754 bits) is checked bit-for-bit.

use rustmpeg_util::lfg::{av_lfg_get, av_lfg_init, AVLFG};
use rustmpeg_util::random_seed::av_get_random_seed;

/// `enum FFPerlinRandomMode` (perlin.h).
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum FFPerlinRandomMode {
    /// `FF_PERLIN_RANDOM_MODE_RANDOM` (0): reseed from `av_get_random_seed()`.
    #[default]
    Random = 0,
    /// `FF_PERLIN_RANDOM_MODE_KEN` (1): Ken Perlin's fixed 256-byte table.
    Ken = 1,
    /// `FF_PERLIN_RANDOM_MODE_SEED` (2): LFG shuffle with `random_seed`.
    Seed = 2,
    /// `FF_PERLIN_RANDOM_MODE_NB` (3): sentinel, behaves like `Seed`.
    Nb = 3,
}

impl FFPerlinRandomMode {
    /// Parse a raw C `enum` value (e.g. an `AVOption` int).  Values outside
    /// `0..=3` normalise to [`FFPerlinRandomMode::Seed`]: upstream routes
    /// everything that is not `KEN`/`RANDOM` through the seeded LFG shuffle.
    #[must_use]
    pub fn from_i32(v: i32) -> Self {
        match v {
            0 => Self::Random,
            1 => Self::Ken,
            2 => Self::Seed,
            3 => Self::Nb,
            _ => Self::Seed,
        }
    }

    /// The raw C `enum` value.
    #[must_use]
    pub fn to_i32(self) -> i32 {
        self as i32
    }
}

/// `FFPerlin` (perlin.h): the Perlin noise generator context.
///
/// A zeroed/default instance mirrors a C `FFPerlin` in static storage
/// (`random_mode == RANDOM`, `random_seed == 0`, all-zero permutations);
/// call [`ff_perlin_init`] before [`ff_perlin_get`].
///
/// `Default` is manual because `[u8; 512]` has no `Default` impl (std only
/// provides it for arrays up to 32 elements).
#[derive(Debug, Clone, PartialEq)]
pub struct FFPerlin {
    /// `double period`: spatial repeat period, if negative it is ignored.
    pub period: f64,
    /// `int octaves`: total number of components, each with doubled frequency.
    pub octaves: i32,
    /// `double persistence`: amplitude ratio between octaves.
    pub persistence: f64,
    /// `uint8_t permutations[512]`: hash lookup table.
    pub permutations: [u8; 512],
    /// `enum FFPerlinRandomMode random_mode`: how the table was built.
    pub random_mode: FFPerlinRandomMode,
    /// `unsigned int random_seed`: seed used when `random_mode` is `SEED`.
    pub random_seed: u32,
}

impl Default for FFPerlin {
    fn default() -> Self {
        Self {
            period: 0.0,
            octaves: 0,
            persistence: 0.0,
            permutations: [0; 512],
            random_mode: FFPerlinRandomMode::Random,
            random_seed: 0,
        }
    }
}

/// C `(int)d` on the reference x86-64 build (`cvttsd2si`): truncate toward
/// zero, but yield `i32::MIN` (the x86 "integer indefinite" pattern) when
/// `d` is NaN, infinite, or truncates outside `[-2^31, 2^31-1]`.
///
/// Upstream perlin.c relies on this *undefined* behaviour for out-of-range
/// coordinates (e.g. `x * frequency` past 2^31 at high octaves): the C
/// compiler emits `cvttsd2si`, whose result feeds both the `& 255` lattice
/// mask and the `x - (int)x` fractional part.  Rust's `as` instead saturates
/// (NaN→0), which diverges, so this helper reproduces the reference build
/// bit-for-bit.  On a saturating-conversion target (e.g. ARM `FCVTZS`) the
/// C oracle itself would differ; the port matches the x86-64 gcc `-O2
/// -fwrapv` oracle used by `tests/oracle_filter_perlin.rs`.
#[inline]
fn c_int(d: f64) -> i32 {
    if d.is_nan() {
        return i32::MIN;
    }
    let t = d.trunc();
    if t >= 2147483648.0 || t < -2147483648.0 {
        i32::MIN
    } else {
        t as i32
    }
}

/// `inc()` (static inline in perlin.c): `num + 1`, wrapped modulo `period`
/// when `period > 0`.  `num` is always a masked lattice coordinate
/// (`0..=255`), so the `+1` cannot overflow in practice; `wrapping_add`
/// keeps the `-fwrapv` contract explicit.
#[inline]
fn inc(num: i32, period: i32) -> i32 {
    let num = num.wrapping_add(1);
    if period > 0 {
        num % period
    } else {
        num
    }
}

/// `grad()` (static inline in perlin.c): dot product of the hashed gradient
/// with the corner offset.  Kept in the exact upstream branch order.
#[inline]
fn grad(hash: i32, x: f64, y: f64, z: f64) -> f64 {
    // Take the hashed value and take the first 4 bits of it (15 == 0b1111).
    let h = hash & 15;
    // If the MSB of the hash is 0 then set u = x.  Otherwise y.
    let u = if h < 8 { x } else { y };
    let v;
    // If the first and second significant bits are 0 set v = y.
    if h < 4 {
        v = y;
    }
    // If the first and second significant bits are 1 set v = x.
    else if h == 12 || h == 14 {
        v = x;
    }
    // If the first and second significant bits are not equal set v = z.
    else {
        v = z;
    }
    // Use the last 2 bits to decide if u and v are positive or negative.
    let u = if h & 1 == 0 { u } else { -u };
    let v = if h & 2 == 0 { v } else { -v };
    u + v
}

/// `fade()` (static inline in perlin.c): `6t^5 - 15t^4 + 10t^3` via Horner.
/// The C integer literals `6`/`15`/`10` are converted to `double` exactly
/// (all < 2^53), so the `f64` literals below are bit-identical.
#[inline]
fn fade(t: f64) -> f64 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

/// `lerp()` (static in perlin.c).
fn lerp(a: f64, b: f64, x: f64) -> f64 {
    a + x * (b - a)
}

/// `ken_permutations[]` (perlin.c): Ken Perlin's fixed 256-byte table.
const KEN_PERMUTATIONS: [u8; 256] = [
    151, 160, 137, 91, 90, 15, 131, 13, 201, 95, 96, 53, 194, 233, 7, 225, 140, 36, 103, 30, 69,
    142, 8, 99, 37, 240, 21, 10, 23, 190, 6, 148, 247, 120, 234, 75, 0, 26, 197, 62, 94, 252, 219,
    203, 117, 35, 11, 32, 57, 177, 33, 88, 237, 149, 56, 87, 174, 20, 125, 136, 171, 168, 68, 175,
    74, 165, 71, 134, 139, 48, 27, 166, 77, 146, 158, 231, 83, 111, 229, 122, 60, 211, 133, 230,
    220, 105, 92, 41, 55, 46, 245, 40, 244, 102, 143, 54, 65, 25, 63, 161, 1, 216, 80, 73, 209,
    76, 132, 187, 208, 89, 18, 169, 200, 196, 135, 130, 116, 188, 159, 86, 164, 100, 109, 198,
    173, 186, 3, 64, 52, 217, 226, 250, 124, 123, 5, 202, 38, 147, 118, 126, 255, 82, 85, 212, 207,
    206, 59, 227, 47, 16, 58, 17, 182, 189, 28, 42, 223, 183, 170, 213, 119, 248, 152, 2, 44, 154,
    163, 70, 221, 153, 101, 155, 167, 43, 172, 9, 129, 22, 39, 253, 19, 98, 108, 110, 79, 113, 224,
    232, 178, 185, 112, 104, 218, 246, 97, 228, 251, 34, 242, 193, 238, 210, 144, 12, 191, 179,
    162, 241, 81, 51, 145, 235, 249, 14, 239, 107, 49, 192, 214, 31, 181, 199, 106, 157, 184, 84,
    204, 176, 115, 121, 50, 45, 127, 4, 150, 254, 138, 236, 205, 93, 222, 114, 67, 29, 24, 72, 243,
    141, 128, 195, 78, 66, 215, 61, 156, 180,
];

/// `ff_perlin_init()` (perlin.c): fill the context and build the 512-byte
/// permutation table.  Returns the C `int` (always `0`).
///
/// In `Random` mode `perlin.random_seed` is overwritten with
/// [`av_get_random_seed`] before the LFG is seeded, exactly like C; in `Ken`
/// mode the seed is stored but unused; in `Seed` mode (and any other value)
/// the caller's seed drives the LFG shuffle.
pub fn ff_perlin_init(
    perlin: &mut FFPerlin,
    period: f64,
    octaves: i32,
    persistence: f64,
    random_mode: FFPerlinRandomMode,
    random_seed: u32,
) -> i32 {
    perlin.period = period;
    perlin.octaves = octaves;
    perlin.persistence = persistence;
    perlin.random_mode = random_mode;
    perlin.random_seed = random_seed;

    if random_mode == FFPerlinRandomMode::Ken {
        for i in 0..512 {
            perlin.permutations[i] = KEN_PERMUTATIONS[i % 256];
        }
    } else {
        let mut lfg = AVLFG::default();
        let mut random_permutations = [0u8; 256];

        if random_mode == FFPerlinRandomMode::Random {
            perlin.random_seed = av_get_random_seed();
        }

        av_lfg_init(&mut lfg, perlin.random_seed);

        for i in 0..256 {
            random_permutations[i] = i as u8;
        }

        for i in 0..256 {
            // C: unsigned int random_idx = av_lfg_get(&lfg) % (256-i);
            let random_idx = (av_lfg_get(&mut lfg) % (256 - i as u32)) as usize;
            let random_val = random_permutations[random_idx];
            random_permutations[random_idx] = random_permutations[255 - i];

            // C: perlin->permutations[i] = perlin->permutations[i+256] = random_val;
            perlin.permutations[i] = random_val;
            perlin.permutations[i + 256] = random_val;
        }
    }

    0
}

/// `perlin_get()` (static in perlin.c): one octave of Perlin noise at
/// `(x, y, z)`, normalised to `0.0..=1.0`.
fn perlin_get(perlin: &FFPerlin, x: f64, y: f64, z: f64) -> f64 {
    let p = &perlin.permutations;
    let period = perlin.period;

    let (mut x, mut y, mut z) = (x, y, z);
    if period > 0.0 {
        // If we have any period on, change the coordinates to their "local"
        // repetitions.  Rust `%` on f64 is C `fmod()` (sign of the dividend).
        x %= period;
        y %= period;
        z %= period;
    }

    // Calculate the "unit cube" that the point asked will be located in.
    // The left bound is ( |_x_|,|_y_|,|_z_| ) and the right bound is that
    // plus 1.  Next we calculate the location (from 0.0 to 1.0) in that cube.
    // C: xi = (int)x & 255;  (cvttsd2si truncation, then bitwise AND)
    let xi_full = c_int(x);
    let yi_full = c_int(y);
    let zi_full = c_int(z);
    let xi = xi_full & 255;
    let yi = yi_full & 255;
    let zi = zi_full & 255;

    let xf = x - xi_full as f64;
    let yf = y - yi_full as f64;
    let zf = z - zi_full as f64;

    // We also fade the location to smooth the result.
    let u = fade(xf);
    let v = fade(yf);
    let w = fade(zf);

    // C passes the double `period` to inc(int, int): the implicit
    // double→int conversion is a cvttsd2si truncation (see c_int).
    let period_i = c_int(period);
    let (xi, yi, zi) = (xi as usize, yi as usize, zi as usize);
    let xi_inc = inc(xi as i32, period_i) as usize;
    let yi_inc = inc(yi as i32, period_i) as usize;
    let zi_inc = inc(zi as i32, period_i) as usize;

    // All indices are bounded: p[] <= 255 and the lattice coordinates are
    // <= 256, so every access stays within the 512-byte table.
    let aaa = p[p[p[xi] as usize + yi] as usize + zi];
    let aba = p[p[p[xi] as usize + yi_inc] as usize + zi];
    let aab = p[p[p[xi] as usize + yi] as usize + zi_inc];
    let abb = p[p[p[xi] as usize + yi_inc] as usize + zi_inc];
    let baa = p[p[p[xi_inc] as usize + yi] as usize + zi];
    let bba = p[p[p[xi_inc] as usize + yi_inc] as usize + zi];
    let bab = p[p[p[xi_inc] as usize + yi] as usize + zi_inc];
    let bbb = p[p[p[xi_inc] as usize + yi_inc] as usize + zi_inc];

    // The gradient function calculates the dot product between a pseudorandom
    // gradient vector and the vector from the input coordinate to the 8
    // surrounding points in its unit cube.
    // This is all then lerped together as a sort of weighted average based on
    // the faded (u,v,w) values we made earlier.
    let x1 = lerp(
        grad(aaa as i32, xf, yf, zf),
        grad(baa as i32, xf - 1.0, yf, zf),
        u,
    );
    let x2 = lerp(
        grad(aba as i32, xf, yf - 1.0, zf),
        grad(bba as i32, xf - 1.0, yf - 1.0, zf),
        u,
    );
    let y1 = lerp(x1, x2, v);

    let x1 = lerp(
        grad(aab as i32, xf, yf, zf - 1.0),
        grad(bab as i32, xf - 1.0, yf, zf - 1.0),
        u,
    );
    let x2 = lerp(
        grad(abb as i32, xf, yf - 1.0, zf - 1.0),
        grad(bbb as i32, xf - 1.0, yf - 1.0, zf - 1.0),
        u,
    );
    let y2 = lerp(x1, x2, v);

    // For convenience we bound it to 0 - 1 (theoretical min/max before is -1 - 1).
    (lerp(y1, y2, w) + 1.0) / 2.0
}

/// `ff_perlin_get()` (perlin.c): sum `octaves` octaves of Perlin noise at
/// `(x, y, z)`, normalised to `0.0..=1.0`.
///
/// With `octaves <= 0` the loop is skipped and the C `0.0 / 0.0` NaN is
/// returned (Rust float division by zero yields NaN, no panic).
pub fn ff_perlin_get(perlin: &FFPerlin, x: f64, y: f64, z: f64) -> f64 {
    let mut total = 0.0;
    let mut frequency = 1.0;
    let mut amplitude = 1.0;
    let mut max_value = 0.0; // Used for normalizing result to 0.0 - 1.0

    // C: for (int i = 0; i < perlin->octaves; i++)
    for _ in 0..perlin.octaves {
        total += perlin_get(perlin, x * frequency, y * frequency, z * frequency) * amplitude;
        max_value += amplitude;
        amplitude *= perlin.persistence;
        frequency *= 2.0;
    }

    total / max_value
}
