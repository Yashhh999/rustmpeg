//! `libavformat/rtmpdigest.c` -- RTMP protocol digest helpers
//! (FFmpeg release/9.1).
//!
//! Ported literally:
//! - [`ff_rtmp_calc_digest`]
//! - [`ff_rtmp_calc_digest_pos`]
//!
//! # Rust model
//!
//! * `const uint8_t *src, int len` and `const uint8_t *key, int keylen` are
//!   kept with the explicit C lengths, exactly like the C prototypes: `len`
//!   is the number of source bytes to digest and `keylen` the key length.
//! * `uint8_t *dst` is `&mut [u8]`; C calls `av_hmac_final(hmac, dst, 32)`,
//!   so `dst` must be at least 32 bytes long (shorter slices make
//!   `av_hmac_final` return `AVERROR(EINVAL)` without writing, which C
//!   ignores).
//! * HMAC-SHA256 uses [`rustmpeg_util::hmac`] (`av_hmac_alloc`,
//!   `av_hmac_init`, `av_hmac_update`, `av_hmac_final`, `av_hmac_free`).
//!
//! # Documented skips
//!
//! * The allocation-failure branch of `av_hmac_alloc()` (`AVERROR(ENOMEM)`)
//!   is kept as a defensive check but is not reachable with the Rust HMAC
//!   allocator.
//! * No `av_log()` calls exist in `rtmpdigest.c`.
//! * Network/protocol servers are out of scope for this port; `rtmpdigest.c`
//!   is the pure-CPU digest helper used by the RTMP/RTMPE handshake.
//!
//! # Traps
//!
//! * `gap <= 0` hashes the first `len` bytes of `src`.
//! * `gap > 0` skips the 32-byte digest field: it hashes `src[0..gap]`
//!   followed by `src[gap + 32 .. len]` (the skipped length is fixed at 32,
//!   not `gap`).
//! * `ff_rtmp_calc_digest_pos()` sums the four bytes at `buf[off..off+4]` as
//!   unsigned bytes and computes `sum % mod_val + add_val`; `off` is the
//!   offset passed by the caller (e.g. `768`, `1532`, or `off = 0` over a
//!   single buffer in upstream's `rtmp.c`).
//! * The C code trusts the caller's lengths and performs no bounds checks.
//!   This safe port clamps negative lengths to zero and never reads past the
//!   passed slices; out-of-range bytes in `ff_rtmp_calc_digest_pos()` are
//!   treated as zero (the C caller always passes a sufficiently large
//!   handshake buffer). `mod_val == 0` is undefined behaviour in C and
//!   returns `0` here.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::must_use_candidate,
    clippy::similar_names
)]

use rustmpeg_util::error::averror;
use rustmpeg_util::hmac::{
    AVHMACType, av_hmac_alloc, av_hmac_final, av_hmac_free, av_hmac_init, av_hmac_update,
};

use crate::errno::ENOMEM;

/// `ff_rtmp_calc_digest()` (`rtmpdigest.c`, declared in `rtmp.h`).
///
/// Computes HMAC-SHA256 over `src[..len]` (or over `src[..gap]` plus
/// `src[gap + 32 .. len]` when `gap > 0`) with `key[..keylen]` and writes
/// the 32-byte digest to `dst`.
///
/// Returns `0` on success or a negative `AVERROR` on allocation failure.
pub fn ff_rtmp_calc_digest(
    src: &[u8],
    len: i32,
    gap: i32,
    key: &[u8],
    keylen: i32,
    dst: &mut [u8],
) -> i32 {
    let Some(mut hmac) = av_hmac_alloc(AVHMACType::AV_HMAC_SHA256) else {
        return averror(ENOMEM);
    };

    let key_len = keylen.max(0) as usize;
    let key_len = key_len.min(key.len());
    av_hmac_init(&mut hmac, &key[..key_len]);

    if gap <= 0 {
        let update_len = len.max(0) as usize;
        let update_len = update_len.min(src.len());
        av_hmac_update(&mut hmac, &src[..update_len]);
    } else {
        // skip 32 bytes used for storing digest
        let first_len = (gap as usize).min(src.len());
        av_hmac_update(&mut hmac, &src[..first_len]);

        let update_len = len.max(0) as usize;
        let end = update_len.min(src.len());
        let start = (gap as usize).saturating_add(32);
        if start < end {
            av_hmac_update(&mut hmac, &src[start..end]);
        }
    }

    // av_hmac_final(hmac, dst, 32);
    av_hmac_final(&mut hmac, dst);

    let mut hmac_opt = Some(hmac);
    av_hmac_free(&mut hmac_opt);

    0
}

/// `ff_rtmp_calc_digest_pos()` (`rtmpdigest.c`, declared in `rtmp.h`).
///
/// Sums `buf[off..off + 4]` (as unsigned bytes) and returns
/// `sum % mod_val + add_val`.
#[must_use]
pub fn ff_rtmp_calc_digest_pos(buf: &[u8], off: i32, mod_val: i32, add_val: i32) -> i32 {
    let mut digest_pos: i32 = 0;

    // for (i = 0; i < 4; i++)
    //     digest_pos += buf[i + off];
    for i in 0..4 {
        let idx = off.wrapping_add(i);
        let byte = if idx >= 0 {
            buf.get(idx as usize).copied().unwrap_or(0)
        } else {
            0
        };
        digest_pos = digest_pos.wrapping_add(i32::from(byte));
    }

    // digest_pos = digest_pos % mod_val + add_val;
    // mod_val == 0 is undefined behaviour (division by zero) in C.
    if mod_val == 0 {
        return 0;
    }
    digest_pos.wrapping_rem(mod_val).wrapping_add(add_val)
}
