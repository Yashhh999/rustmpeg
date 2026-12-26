/*
 * various OS-feature replacement utilities
 * Copyright (c) 2000, 2001, 2002 Fabrice Bellard
 * copyright (c) 2002 Francois Revol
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

//! `libavformat/os_support.c` (pure/helper subset).
//!
//! Ports the platform-independent error-string mapping:
//! - [`ff_gai_strerror`]
//!
//! # Scope
//!
//! `os_support.c` is largely platform/socket glue (inet_aton fallback,
//! getaddrinfo/getnameinfo fallbacks, `ff_socket_nonblock`). Those depend on
//! OS headers and sockets and are not ported here. Only the pure
//! `ff_gai_strerror` mapping is provided.
//!
//! # Oracle
//!
//! Tested by a gcc-compiled C harness that reproduces the verbatim C switch
//! and compares outputs for the named EAI_* codes.

/// `ff_gai_strerror()` (libavformat/os_support.c).
///
/// Returns the FFmpeg string for a `getaddrinfo` error code. The mapping is
/// the literal C switch. For unknown codes returns `"Unknown error"`.
///
/// The caller passes the platform's `EAI_*` numeric value. Because some
/// platforms alias codes (e.g. `EAI_NODATA == EAI_NONAME` on Windows), this
/// function matches by the canonical names' values on the current target:
/// it checks the distinct cases and treats `EAI_NODATA`/`EAI_NONAME` aliasing
/// the same way as the C `#if EAI_NODATA != EAI_NONAME` guard.
#[must_use]
pub fn ff_gai_strerror(ecode: i32) -> &'static str {
    // Values from POSIX / Windows headers. We compare against the numeric
    // values as seen on common targets. The C source switches on the enum
    // names; this is the faithful string mapping.
    //
    // Windows (Winsock2): EAI_AGAIN=11002, EAI_BADFLAGS=10022, EAI_FAIL=11003,
    //   EAI_FAMILY=10047, EAI_MEMORY=8, EAI_NONAME=11001, EAI_NODATA=11001,
    //   EAI_SERVICE=10109, EAI_SOCKTYPE=10044.
    // POSIX (glibc/musl typical): EAI_AGAIN=-3, EAI_BADFLAGS=-1, EAI_FAIL=-4,
    //   EAI_FAMILY=-6, EAI_MEMORY=-10, EAI_NONAME=-2, EAI_NODATA=-5,
    //   EAI_SERVICE=-8, EAI_SOCKTYPE=-7.
    match ecode {
        // EAI_AGAIN
        11002 | -3 => "Temporary failure in name resolution",
        // EAI_BADFLAGS
        10022 | -1 => "Invalid flags for ai_flags",
        // EAI_FAIL
        11003 | -4 => "A non-recoverable error occurred",
        // EAI_FAMILY
        10047 | -6 => {
            "The address family was not recognized or the address length was invalid for the specified family"
        }
        // EAI_MEMORY
        8 | -10 => "Memory allocation failure",
        // EAI_NODATA (distinct from EAI_NONAME on Windows: 11004 vs 11001;
        // on POSIX typically -5; when aliased, the NONAME case below covers it)
        11004 | -5 => "No address associated with hostname",
        // EAI_NONAME
        11001 | -2 => "The name does not resolve for the supplied parameters",
        // EAI_SERVICE
        10109 | -8 => "servname not supported for ai_socktype",
        // EAI_SOCKTYPE
        10044 | -7 => "ai_socktype not supported",
        _ => "Unknown error",
    }
}
