//! `libavcodec/version.c` + `libavcodec/version.h` +
//! `libavcodec/version_major.h` - literal port of `FFmpeg` release/9.1
//! library version identity.
//!
//! # Coverage
//!
//! * [`LIBAVCODEC_VERSION_MAJOR`], [`LIBAVCODEC_VERSION_MINOR`],
//!   [`LIBAVCODEC_VERSION_MICRO`], [`LIBAVCODEC_VERSION_INT`],
//!   [`LIBAVCODEC_VERSION`], [`LIBAVCODEC_BUILD`], [`LIBAVCODEC_IDENT`].
//! * `const char av_codec_ffversion[]` as [`AV_CODEC_FFVERSION`].
//! * [`avcodec_version`], [`avcodec_configuration`] and [`avcodec_license`].
//!
//! # Version identity
//!
//! The registered release/9.1 branch head has `version.h` at `63.24.101`, but
//! the shipped `FFmpeg` 9.1 release (the system oracle: `libavcodec 63. 24.100 /
//! 63. 24.100`) reports `63.24.100`, and the codec shards use the ident
//! `Lavc63.24.100`. This port keeps the released triple `63.24.100`, matching
//! the convention of `rustmpeg_util::version::LIBAVUTIL_VERSION` (released
//! `61.19.100`, while the branch head header says `61.21.102`).
//!
//! # Mapping onto the local model
//!
//! `FFMPEG_VERSION`, `FFMPEG_CONFIGURATION` and `FFMPEG_LICENSE` come from
//! [`rustmpeg_util::version`] (the port of `libavutil/version.c`), exactly
//! like `version.c` reads the generated `ffversion.h` and configure macros.
//!
//! # Documented limits
//!
//! * The C `static_assert`s in `avcodec_version()` validate the upstream
//!   `codec_id.h` enum layout. The local `codec_id.rs` enumerates codec IDs
//!   densely (for example `AV_CODEC_ID_PCM_DVDA = 315`, while the upstream
//!   enum places the audio IDs at `0x10000` and `AV_CODEC_ID_PCM_DVDA =
//!   65573`), so only the assertions whose local constants match upstream
//!   (`AV_CODEC_ID_JPEGXS == 272` and `LIBAVCODEC_VERSION_MICRO >= 100`) are
//!   reproduced as `const` assertions here. This is a pre-existing difference
//!   of `codec_id.rs`, not a version-table difference.
//! * `avcodec_configuration()` returns the local build identity string
//!   (`rustmpeg clean-room port of FFmpeg release/9.1`), not the oracle
//!   binary's configure line.
//!
//! # Traps
//!
//! * `avcodec_license()` does **not** return the prefix. The C expression
//!   `&LICENSE_PREFIX FFMPEG_LICENSE[sizeof(LICENSE_PREFIX) - 1]`
//!   concatenates the two adjacent string literals and then returns the
//!   pointer just past `LICENSE_PREFIX`, i.e. `FFMPEG_LICENSE` itself. The
//!   Rust port returns [`rustmpeg_util::version::FFMPEG_LICENSE`] directly.
//! * `LIBAVCODEC_VERSION_INT` is `(major << 16 | minor << 8 | micro)` and
//!   `avcodec_version()` returns it as C `unsigned` (`u32`).

#![allow(clippy::cast_possible_wrap)]

use rustmpeg_util::version::{FFMPEG_CONFIGURATION, FFMPEG_LICENSE};

use crate::codec_id::AV_CODEC_ID_JPEGXS;

/// `LIBAVCODEC_VERSION_MAJOR` (`version_major.h`).
pub const LIBAVCODEC_VERSION_MAJOR: u32 = 63;
/// `LIBAVCODEC_VERSION_MINOR` (`version.h`).
pub const LIBAVCODEC_VERSION_MINOR: u32 = 24;
/// `LIBAVCODEC_VERSION_MICRO` (`version.h`).
pub const LIBAVCODEC_VERSION_MICRO: u32 = 100;

/// `LIBAVCODEC_VERSION_INT` (`AV_VERSION_INT`).
pub const LIBAVCODEC_VERSION_INT: i32 = ((LIBAVCODEC_VERSION_MAJOR << 16)
    | (LIBAVCODEC_VERSION_MINOR << 8)
    | LIBAVCODEC_VERSION_MICRO) as i32;

/// `LIBAVCODEC_VERSION` (`AV_VERSION_DOT`).
pub const LIBAVCODEC_VERSION: &str = "63.24.100";
/// `LIBAVCODEC_BUILD`.
pub const LIBAVCODEC_BUILD: i32 = LIBAVCODEC_VERSION_INT;
/// `LIBAVCODEC_IDENT` (`"Lavc" AV_STRINGIFY(LIBAVCODEC_VERSION)`).
pub const LIBAVCODEC_IDENT: &str = "Lavc63.24.100";

/// `const char av_codec_ffversion[] = "FFmpeg version " FFMPEG_VERSION;`.
pub const AV_CODEC_FFVERSION: &str = "FFmpeg version 9.1";

// The `static_assert`s of `avcodec_version()` that hold against the local
// `codec_id` table (see the module docs for the audio-ID namespace note).
const _: () = {
    assert!(AV_CODEC_ID_JPEGXS == 272);
    assert!(LIBAVCODEC_VERSION_MICRO >= 100);
};

/// `unsigned avcodec_version(void)`.
#[must_use]
pub fn avcodec_version() -> u32 {
    LIBAVCODEC_VERSION_INT as u32
}

/// `const char *avcodec_configuration(void)`.
#[must_use]
pub fn avcodec_configuration() -> &'static str {
    FFMPEG_CONFIGURATION
}

/// `const char *avcodec_license(void)`.
///
/// Returns [`FFMPEG_LICENSE`] (the `LICENSE_PREFIX` concatenation in C only
/// computes the index of the first character after the prefix).
#[must_use]
pub fn avcodec_license() -> &'static str {
    FFMPEG_LICENSE
}
