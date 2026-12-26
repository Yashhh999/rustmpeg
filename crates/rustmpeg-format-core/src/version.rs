/*
 * Version functions.
 *
 * This file is part of FFmpeg.
 *
 * FFmpeg is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * FFmpeg is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with FFmpeg; if not, write to the Free Software
 * Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA
 */

//! `libavformat/version.c` -- version/identity helpers (FFmpeg 9.1).
//!
//! Ported literally for the version macros/constants and function shapes.
//! Build-config strings are RustMPEG-specific because this is a clean-room port.

pub const LIBAVFORMAT_VERSION_MAJOR: u32 = 63;
pub const LIBAVFORMAT_VERSION_MINOR: u32 = 16;
pub const LIBAVFORMAT_VERSION_MICRO: u32 = 100;

pub const fn av_version_int(major: u32, minor: u32, micro: u32) -> u32 {
    (major << 16) | (minor << 8) | micro
}

pub const LIBAVFORMAT_VERSION_INT: u32 =
    av_version_int(LIBAVFORMAT_VERSION_MAJOR, LIBAVFORMAT_VERSION_MINOR, LIBAVFORMAT_VERSION_MICRO);

/// `avformat_version()` as in libavformat/version.c.
pub const fn avformat_version() -> u32 {
    // static_assert(LIBAVFORMAT_VERSION_MICRO >= 100, ...)
    debug_assert!(LIBAVFORMAT_VERSION_MICRO >= 100);
    LIBAVFORMAT_VERSION_INT
}

/// `avformat_configuration()`.
pub fn avformat_configuration() -> &'static str {
    // C returns FFMPEG_CONFIGURATION. In this clean-room port we expose a
    // deterministic identifier.
    "--enable-rustmpeg --clean-room"
}

/// `avformat_license()`.
pub fn avformat_license() -> &'static str {
    // C: "libavformat license: " + FFMPEG_LICENSE
    "libavformat license: LGPL version 2.1 or later"
}

/// `av_format_ffversion` equivalent.
pub fn av_format_ffversion() -> &'static str {
    "FFmpeg version 9.1-rustmpeg"
}
