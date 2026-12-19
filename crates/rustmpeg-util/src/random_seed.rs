//! `libavutil/random_seed.c` + `random_seed.h` (release/9.1) port: OS random
//! bytes and the SHA-1-mixed generic seed fallback.
//!
//! API mapping vs the C header:
//! * `av_random_bytes(uint8_t *buf, size_t len)` is
//!   [`av_random_bytes(&mut [u8])`](av_random_bytes) returning the same
//!   `0`/negative `AVERROR` result.
//! * `av_get_random_seed(void)` / the file-static `get_generic_seed(void)` are
//!   [`av_get_random_seed`] / [`get_generic_seed`].
//!
//! Platform mapping (documented limits):
//! * the C `HAVE_BCRYPT` path is Windows-only FFI (`BCryptGenRandom`), which
//!   safe Rust cannot call: [`av_random_bytes`] therefore only tries
//!   `/dev/urandom` (the same `read_random()` the C code falls back to) and
//!   returns `AVERROR_UNKNOWN` when that is unavailable (e.g. on Windows),
//!   after which [`av_get_random_seed`] uses the generic seed - exactly the
//!   upstream fallback. `arc4random_buf` and the gcrypt/openssl backends are
//!   likewise not modelled.
//! * `clock()` is modelled as milliseconds from a process-wide monotonic
//!   [`Instant`] (`CLOCKS_PER_SEC` = 1000, the Windows oracle value); C uses
//!   CPU time, which std does not expose.
//! * `AV_READ_TIME` (x86 `rdtsc`) entropy is not mixed in (it needs
//!   intrinsics/`unsafe`); the `TEST` build never executes those branches.
//!
//! The generic-seed state (`static uint64_t i`, `static uint32_t buffer[512]`)
//! keeps its cross-call persistence behind a `Mutex`, like the C statics minus
//! the data races.

use std::fs::File;
use std::io::Read;
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use crate::error::AVERROR_UNKNOWN;
use crate::hashes::{av_sha_final, av_sha_init, av_sha_update, AvSha};

/// `CLOCKS_PER_SEC` of the oracle build (Windows: 1000).
pub const CLOCKS_PER_SEC: i32 = 1000;

/// `clock_t` of the oracle build (32-bit `long`).
type ClockT = i32;

/// The persistent part of `get_generic_seed()`.
struct GenericSeedState {
    i: u64,
    buffer: [u32; 512],
}

static GENERIC_SEED_STATE: Mutex<GenericSeedState> = Mutex::new(GenericSeedState {
    i: 0,
    buffer: [0; 512],
});

/// `read_random()`: fill `dst` from an OS entropy source.
fn read_random(dst: &mut [u8], file: &str) -> i32 {
    let Ok(mut fp) = File::open(file) else {
        return AVERROR_UNKNOWN;
    };
    // C uses fread() once and treats a short read as failure; read_exact()
    // has exactly that contract.
    if fp.read_exact(dst).is_err() {
        return AVERROR_UNKNOWN;
    }
    0
}

/// `av_random_bytes()`: cryptographically secure random data.
///
/// Returns 0 on success, or a negative `AVERROR`. On platforms without
/// `/dev/urandom` this is `AVERROR_UNKNOWN` (see the module docs: the Windows
/// BCrypt backend needs FFI and is not ported).
pub fn av_random_bytes(buf: &mut [u8]) -> i32 {
    read_random(buf, "/dev/urandom")
}

/// `clock()` model: milliseconds since a process-wide monotonic epoch.
fn clock_ms() -> ClockT {
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    EPOCH.get_or_init(Instant::now).elapsed().as_millis() as ClockT
}

/// `get_generic_seed()`: the entropy-mixing fallback (TEST = 0 build).
pub fn get_generic_seed() -> u32 {
    get_generic_seed_impl(false, &mut clock_ms)
}

/// Replay hook for the `TEST` build of `get_generic_seed()` with a scripted
/// `clock()`: `clock` is called exactly where C calls `clock()`.
///
/// This exists so the upstream test's deterministic-clock replay can be
/// checked against the C code; production code should use
/// [`get_generic_seed`].
#[doc(hidden)]
pub fn get_generic_seed_replay(clock: &mut dyn FnMut() -> ClockT) -> u32 {
    get_generic_seed_impl(true, clock)
}

/// `av_get_random_seed()`: OS entropy when available, generic seed otherwise.
pub fn av_get_random_seed() -> u32 {
    let mut seed = [0u8; 4];
    if av_random_bytes(&mut seed) < 0 {
        return get_generic_seed();
    }
    u32::from_ne_bytes(seed)
}

/// The body of `get_generic_seed()`; `test` is the C `TEST` macro.
fn get_generic_seed_impl<F: FnMut() -> ClockT + ?Sized>(test: bool, clock: &mut F) -> u32 {
    let mut state = GENERIC_SEED_STATE
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());

    let mut last_t: ClockT = 0;
    let mut last_td: ClockT = 0;
    let mut init_t: ClockT = 0;
    let mut last_i = state.i;
    let mut repeats = [0i32; 3];

    if test {
        state.buffer = [0; 512];
        last_i = 0;
        state.i = 0;
    }

    loop {
        let t = clock();
        let mut incremented_i = false;
        let cur_td = t.wrapping_sub(last_t);
        if last_t
            .wrapping_add(last_td.wrapping_mul(2))
            .wrapping_add((CLOCKS_PER_SEC > 1000) as i32)
            < t
        {
            // If the timer incremented by more than 2*last_td at once, we may
            // e.g. have had a context switch.
            state.i = state.i.wrapping_add(1);
            let idx = (state.i & 511) as usize;
            state.buffer[idx] = state.buffer[idx].wrapping_add((cur_td as u32) % 3294638521);
            incremented_i = true;
        } else if t != last_t
            && repeats[0] > 0
            && repeats[1] > 0
            && repeats[2] > 0
            && repeats[0] != repeats[1]
            && repeats[0] != repeats[2]
        {
            // Variances in the number of repeats of each timer value are
            // entropy too.
            state.i = state.i.wrapping_add(1);
            let idx = (state.i & 511) as usize;
            let sum = repeats[0].wrapping_add(repeats[1]).wrapping_add(repeats[2]);
            state.buffer[idx] = state.buffer[idx].wrapping_add((sum as u32) % 3294638521);
            incremented_i = true;
        } else {
            let idx = (state.i & 511) as usize;
            state.buffer[idx] = 1664525u32
                .wrapping_mul(state.buffer[idx])
                .wrapping_add(1013904223)
                .wrapping_add((cur_td as u32) % 3294638521);
        }
        if incremented_i && t.wrapping_sub(init_t) >= CLOCKS_PER_SEC >> 5 {
            let delta = state.i.wrapping_sub(last_i);
            if (last_i != 0 && delta > 4) || delta > 64 || (test && delta > 8) {
                break;
            }
        }
        if t == last_t {
            repeats[0] += 1;
        } else {
            // If we got a new unique number of repeats, update the history.
            if repeats[0] != repeats[1] {
                repeats[2] = repeats[1];
                repeats[1] = repeats[0];
            }
            repeats[0] = 0;
        }
        last_t = t;
        last_td = cur_td;
        if init_t == 0 {
            init_t = t;
        }
    }

    if test {
        state.buffer[0] = 0;
        state.buffer[1] = 0;
    }

    let mut sha = AvSha::default();
    av_sha_init(&mut sha, 160);
    let mut bytes = [0u8; 512 * 4];
    for (chunk, value) in bytes.chunks_exact_mut(4).zip(state.buffer.iter()) {
        chunk.copy_from_slice(&value.to_ne_bytes());
    }
    av_sha_update(&mut sha, &bytes);
    let mut digest = [0u8; 20];
    av_sha_final(&mut sha, &mut digest);
    u32::from_be_bytes(digest[0..4].try_into().expect("4 bytes"))
        .wrapping_add(u32::from_be_bytes(digest[16..20].try_into().expect("4 bytes")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn random_bytes_or_documented_failure() {
        let mut buf = [0u8; 16];
        let ret = av_random_bytes(&mut buf);
        // /dev/urandom exists on the Unix CI; on Windows the documented
        // AVERROR_UNKNOWN is returned.
        if std::path::Path::new("/dev/urandom").exists() {
            assert_eq!(ret, 0);
            assert_ne!(buf, [0u8; 16]);
        } else {
            assert_eq!(ret, AVERROR_UNKNOWN);
        }
    }

    #[test]
    fn generic_seed_is_stable_for_a_scripted_clock() {
        // Same LCG-driven scripted clock as the C oracle harness
        // (raw clock values 0..999): reproducible and terminating.
        fn run() -> u32 {
            let mut s: u32 = 12345;
            let mut clock = move || {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                (s % 1000) as i32
            };
            get_generic_seed_replay(&mut clock)
        }
        assert_eq!(run(), run());
    }

    #[test]
    fn random_seed_is_a_u32() {
        // Just exercise the public entry points; values are not reproducible.
        let _ = av_get_random_seed();
        let _ = get_generic_seed();
    }
}
