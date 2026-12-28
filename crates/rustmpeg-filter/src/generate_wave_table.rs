//! `libavfilter/generate_wave_table.c` + `generate_wave_table.h` (FFmpeg
//! release/9.1) — literal port of `ff_generate_wave_table()`, the shared
//! sine/triangle LFO table generator used by `af_vibrato` (SIN/DBL),
//! `af_flanger` (SIN/TRI/FLT), `af_aphaser` (SIN/TRI/S32) and `af_chorus`
//! (SIN/S32).
//!
//! # Coverage
//!
//! * `enum WaveType` ([`WAVE_SIN`], [`WAVE_TRI`], [`WAVE_NB`]) and the
//!   four `AVSampleFormat`s the C function handles (`AV_SAMPLE_FMT_S16`,
//!   `AV_SAMPLE_FMT_S32`, `AV_SAMPLE_FMT_FLT`, `AV_SAMPLE_FMT_DBL`).
//! * [`ff_generate_wave_table`] with the exact upstream expression order:
//!   `phase_offset = phase / M_PI / 2 * table_size + 0.5` (one double
//!   expression, truncated into `uint32_t`), `(i + phase_offset) %
//!   table_size` in wrapping `u32`, `sin((double)point / table_size * 2 *
//!   M_PI)`, the triangle piecewise map keyed on `4 * point / table_size`
//!   (wrapping `u32` multiply), the `d * (max - min) + min` rescale, the
//!   `d += d < 0 ? -0.5 : 0.5` integer-format rounding and the
//!   format-specific stores.
//!
//! # Mapping onto the local model
//!
//! * The C `void *table` plus per-format pointer bumping becomes one
//!   `&mut [u8]` of **native-endian** elements (`f32`/`f64`/`i16`/`i32`
//!   written with `to_ne_bytes`).  The C contract is "`table` holds
//!   `table_size` elements of `sample_fmt`"; the Rust side bounds-checks
//!   every store, so a short slice panics instead of corrupting memory,
//!   and — unlike C — no alignment is required.  Bytes past the
//!   `table_size` elements are never touched (the C pointer only advances
//!   forward), which the oracle fixture proves with 16 trailing sentinel
//!   bytes.
//! * `av_assert0(0)` on an unknown `wave_type` / `sample_fmt` maps to
//!   `panic!` (the crate-wide convention for the always-on assert).
//! * The C `double`→`uint32_t` / `int16_t` / `int32_t` conversions are
//!   x86-64 `cvttsd2si`: gcc `-O2` emits `cvttsd2siq` + 32-bit truncation
//!   for `(uint32_t)`, `cvttsd2sil` + `movswl` for `(int16_t)` and
//!   `cvttsd2sil` for `(int32_t)`.  Rust's saturating `as` differs, so the
//!   conversions go through the private `cvt_f64_i64` / `cvt_f64_i32`
//!   helpers (the same modelling as `colorspace.rs` / `ratecontrol.rs`):
//!   truncation toward zero, integer-indefinite `MIN` for NaN /
//!   out-of-range.  This reproduces gcc bit-for-bit for every `double`,
//!   including the out-of-range casts the C standard leaves undefined.
//! * `M_PI` is `std::f64::consts::PI` (the same correctly-rounded f64) and
//!   `sin()` is the platform libm on both sides, so results are
//!   bit-identical on the machine that produced the oracle fixture
//!   (x86-64 little-endian, glibc).
//!
//! # Documented limits / upstream quirks preserved
//!
//! * `table_size < 0`: the C loop condition `i < table_size` compares
//!   `uint32_t` against `int` (the `int` converts to `uint32_t`), so a
//!   negative size would iterate ~2^32 times and scribble out of bounds
//!   (UB).  The port keeps the same wrapping value and panics on the first
//!   out-of-bounds store.  `table_size == 0` writes nothing.
//! * `4 * point / table_size` can never exceed 3 (`point < table_size`), so
//!   the C `switch` has no reachable default; the port marks it
//!   `unreachable!()`.  The multiply is wrapping `u32` exactly like C.
//! * The C `switch (sample_fmt)` handles only S16/S32/FLT/DBL; every other
//!   format (including the planar variants and U8) falls into
//!   `av_assert0(0)`.  Same for `wave_type >= WAVE_NB`.
//!
//! # Oracle
//!
//! `tests/oracle_filter_generate_wave_table.rs` replays
//! `tests/fixtures/oracle_filter_generate_wave_table.txt`, the transcript
//! of a C harness that compiles the **verbatim** release/9.1
//! `generate_wave_table.c` against the configured FFmpeg 9.1 tree
//! (`/home/vscode/ffmpeg9`, static `libavutil.a` from
//! `/home/vscode/ffmpeg9-inst`) with `gcc -O2 -fwrapv -ffp-contract=off`
//! (gcc 12.2.0).  The harness drives 954 deterministic cases (curated edge
//! cases plus a splitmix64 sweep) over both wave types, all four sample
//! formats, sizes 0..4096, and min/max/phase values including ±0, ±inf,
//! NaN, huge, subnormal and out-of-range integer casts; every case dumps
//! the whole buffer (prefilled with `0xA5`, plus 16 trailing sentinel
//! bytes) so over- and under-writes are caught.  The transcript is
//! deterministic across runs and byte-identical under ASan+UBSan (the only
//! UBSan `float-cast-overflow` reports are the three intentional
//! out-of-range casts that the port models).
//!
//! No live-ffmpeg test: `ff_generate_wave_table` is internal to
//! libavfilter and has no CLI-visible output of its own — its callers
//! (vibrato/flanger/aphaser/chorus) mix the table into many other
//! computations, so a CLI differential would not isolate this function.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::missing_panics_doc,
    clippy::doc_markdown,
    // The cvttsd2si range limits are powers of two (2^31 / 2^63); the
    // unspaced literal reads better than 9_223_372_036_854_775_808.0.
    clippy::unreadable_literal,
    // `(sin(...) + 1.0) / 2.0` is the verbatim C expression; f64::midpoint
    // is a different (correctly-rounded) algorithm and must not be
    // substituted in a bit-exact port.
    clippy::manual_midpoint
)]

use rustmpeg_util::samplefmt::{
    AV_SAMPLE_FMT_DBL, AV_SAMPLE_FMT_FLT, AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_S32,
};

/// `enum WaveType` (generate_wave_table.h).
pub const WAVE_SIN: i32 = 0;
pub const WAVE_TRI: i32 = 1;
pub const WAVE_NB: i32 = 2;

/// `M_PI` (math.h): the correctly-rounded f64 of π.
const PI: f64 = std::f64::consts::PI;

/// x86-64 `cvttsd2si` (64-bit): truncation toward zero, `i64::MIN` for
/// NaN / out-of-range.  gcc emits this (then truncates to 32 bits) for the
/// C `(uint32_t)(double)` conversion of `phase_offset`.
#[inline]
fn cvt_f64_i64(v: f64) -> i64 {
    if v.is_nan() || v >= 9223372036854775808.0 || v < -9223372036854775808.0 {
        i64::MIN
    } else {
        v as i64
    }
}

/// x86-64 `cvttsd2si` (32-bit): truncation toward zero, `i32::MIN` for
/// NaN / out-of-range.  gcc emits this (plus `movswl` for `int16_t`) for
/// the C `(int32_t)(double)` / `(int16_t)(double)` conversions.
#[inline]
fn cvt_f64_i32(v: f64) -> i32 {
    if v.is_nan() || v >= 2147483648.0 || v < -2147483648.0 {
        i32::MIN
    } else {
        v as i32
    }
}

/// `void ff_generate_wave_table(enum WaveType wave_type, enum
/// AVSampleFormat sample_fmt, void *table, int table_size, double min,
/// double max, double phase)`.
///
/// `table` must hold at least `table_size` native-endian elements of
/// `sample_fmt` (2 bytes for S16, 4 for S32/FLT, 8 for DBL).  The C
/// function writes exactly that many elements and never touches the rest
/// of the buffer.  Panics like the C `av_assert0(0)` on an unknown
/// `wave_type` / `sample_fmt`, and on a too-short `table`.
pub fn ff_generate_wave_table(
    wave_type: i32,
    sample_fmt: i32,
    table: &mut [u8],
    table_size: i32,
    min: f64,
    max: f64,
    phase: f64,
) {
    // uint32_t phase_offset = phase / M_PI / 2 * table_size + 0.5;
    let phase_offset = cvt_f64_i64(phase / PI / 2.0 * f64::from(table_size) + 0.5) as u32;
    // The C loop compares uint32_t i against int table_size (converted to
    // uint32_t); a negative table_size therefore means a ~2^32-iteration
    // out-of-bounds run (UB).  Keep the same wrapping value.
    let size = table_size as u32;
    let mut off = 0usize;

    for i in 0..size {
        // uint32_t point = (i + phase_offset) % table_size;
        let point = i.wrapping_add(phase_offset) % size;

        // switch (wave_type) { ... } — d is assigned in every reachable arm.
        let d = match wave_type {
            WAVE_SIN => {
                // d = (sin((double)point / table_size * 2 * M_PI) + 1) / 2;
                ((f64::from(point) / f64::from(table_size) * 2.0 * PI).sin() + 1.0) / 2.0
            }
            WAVE_TRI => {
                // d = (double)point * 2 / table_size;
                let mut d = f64::from(point) * 2.0 / f64::from(table_size);
                // switch (4 * point / table_size) — uint32_t arithmetic.
                match 4u32.wrapping_mul(point) / size {
                    0 => d += 0.5,
                    1 | 2 => d = 1.5 - d,
                    3 => d -= 1.5,
                    // point < table_size => quotient <= 3; unreachable.
                    _ => unreachable!(),
                }
                d
            }
            _ => panic!("av_assert0(0): invalid wave_type"), // av_assert0(0)
        };

        // d = d * (max - min) + min;
        let d = d * (max - min) + min;

        // switch (sample_fmt) — FLT/DBL `continue` before the rounding.
        match sample_fmt {
            AV_SAMPLE_FMT_FLT => {
                let v = d as f32;
                table[off..off + 4].copy_from_slice(&v.to_ne_bytes());
                off += 4;
            }
            AV_SAMPLE_FMT_DBL => {
                table[off..off + 8].copy_from_slice(&d.to_ne_bytes());
                off += 8;
            }
            _ => {
                // d += d < 0 ? -0.5 : 0.5;
                let d = d + if d < 0.0 { -0.5 } else { 0.5 };
                match sample_fmt {
                    AV_SAMPLE_FMT_S16 => {
                        let v = cvt_f64_i32(d) as i16;
                        table[off..off + 2].copy_from_slice(&v.to_ne_bytes());
                        off += 2;
                    }
                    AV_SAMPLE_FMT_S32 => {
                        let v = cvt_f64_i32(d);
                        table[off..off + 4].copy_from_slice(&v.to_ne_bytes());
                        off += 4;
                    }
                    _ => panic!("av_assert0(0): invalid sample_fmt"), // av_assert0(0)
                }
            }
        }
    }
}
