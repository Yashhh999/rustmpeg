/*
 * Converting FOURCCs to uppercase
 * Copyright (c) 2001 Fabrice Bellard
 * Copyright (c) 2002-2004 Michael Niedermayer <michaelni@gmx.at>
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

//! `libavformat/to_upper4.c` + `libavcodec/to_upper4.h` -- FOURCC uppercasing
//! (FFmpeg release/9.1).

/// `av_toupper(c)` from `libavutil/avstring.h`: ASCII-only uppercase.
#[inline]
const fn av_toupper(c: u8) -> u8 {
    if c >= b'a' && c <= b'z' { c ^ 0x20 } else { c }
}

/// `ff_toupper4(x)` (to_upper4.h): uppercase each byte of a FOURCC/tag.
#[must_use]
pub const fn ff_toupper4(x: u32) -> u32 {
    (av_toupper((x & 0xFF) as u8) as u32)
        | ((av_toupper(((x >> 8) & 0xFF) as u8) as u32) << 8)
        | ((av_toupper(((x >> 16) & 0xFF) as u8) as u32) << 16)
        | ((av_toupper(((x >> 24) & 0xFF) as u8) as u32) << 24)
}
