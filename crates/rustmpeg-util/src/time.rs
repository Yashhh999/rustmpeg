//! `libavutil/time.c` + `time.h` (release/9.1) port: wall clock, monotonic
//! clock and sleeping.
//!
//! The C file picks a platform backend per function; the port maps each
//! chosen backend onto `std`:
//!
//! | C | Rust |
//! |---|------|
//! | `av_gettime()`: `gettimeofday()` / `GetSystemTimeAsFileTime()` | `SystemTime::now()` since `UNIX_EPOCH`, in µs |
//! | `av_gettime_relative()`: `clock_gettime(CLOCK_MONOTONIC)` / `QueryPerformanceCounter()` | `Instant`, anchored at the first call |
//! | `av_gettime_relative_is_monotonic()` | `1` (`Instant` is monotonic on every supported platform) |
//! | `av_usleep()`: `nanosleep()` / `usleep()` / `Sleep()` | `std::thread::sleep(Duration::from_micros())` |
//!
//! Limits:
//! * `av_gettime_relative()` in C counts from system boot (or another
//!   unspecified monotonic epoch); the port anchors it at the first call. Only
//!   differences are meaningful, exactly as documented upstream.
//! * On Windows builds without `nanosleep`, C rounds the sleep down to
//!   milliseconds (`Sleep(usec / 1000)`); `std::thread::sleep` always honours
//!   the microseconds requested, matching the `nanosleep` backend used by the
//!   MSYS2 build this port was verified against.
//! * `av_usleep()` in C can return an error from `usleep()`; Rust's sleep is
//!   infallible, so the port always returns 0.

use std::sync::OnceLock;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// `int64_t av_gettime(void)`: current time in microseconds since the epoch.
#[must_use]
pub fn av_gettime() -> i64 {
    match SystemTime::now().duration_since(UNIX_EPOCH) {
        Ok(d) => (d.as_secs() as i64)
            .wrapping_mul(1_000_000)
            .wrapping_add(i64::from(d.subsec_micros())),
        // C: negative tv_sec plus positive tv_usec.
        Err(e) => {
            let d = e.duration();
            -((d.as_secs() as i64)
                .wrapping_mul(1_000_000)
                .wrapping_add(i64::from(d.subsec_micros())))
        }
    }
}

/// Epoch of [`av_gettime_relative`]: the first call in this process.
fn relative_epoch() -> &'static Instant {
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    EPOCH.get_or_init(Instant::now)
}

/// `int64_t av_gettime_relative(void)`: microseconds from a monotonic clock.
#[must_use]
pub fn av_gettime_relative() -> i64 {
    let elapsed = relative_epoch().elapsed();
    i64::try_from(elapsed.as_micros()).unwrap_or(i64::MAX)
}

/// `int av_gettime_relative_is_monotonic(void)`.
#[must_use]
pub fn av_gettime_relative_is_monotonic() -> i32 {
    1
}

/// `int av_usleep(unsigned usec)`: sleep for `usec` microseconds; always 0.
pub fn av_usleep(usec: u32) -> i32 {
    std::thread::sleep(Duration::from_micros(u64::from(usec)));
    0
}
