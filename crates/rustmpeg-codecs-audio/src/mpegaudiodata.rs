/*
 * MPEG Audio common tables
 * copyright (c) 2002 Fabrice Bellard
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

//! `libavcodec/mpegaudiodata.c` - literal port (MPEG audio layer common tables).
//!
//! Only the symbols defined in `mpegaudiodata.c` itself are ported here:
//! `ff_mpa_sblimit_table`, `ff_mpa_quant_steps`, `ff_mpa_quant_bits`,
//! the three allocation tables, and `ff_mpa_alloc_tables`.

/// `ff_mpa_sblimit_table[5]`
pub const FF_MPA_SBLIMIT_TABLE: [i32; 5] = [27, 30, 8, 12, 30];

/// `ff_mpa_quant_steps[17]`
pub const FF_MPA_QUANT_STEPS: [i32; 17] = [
    3, 5, 7, 9, 15, 31, 63, 127, 255, 511, 1023, 2047, 4095, 8191, 16383, 32767, 65535,
];

/// `ff_mpa_quant_bits[17]` - negative value means grouped.
pub const FF_MPA_QUANT_BITS: [i32; 17] = [
    -5, -7, 3, -10, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
];

/// `alloc_table_1` (static in C).
pub const ALLOC_TABLE_1: [u8; 300] = [
    4, 0, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
    4, 0, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
    4, 0, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
    4, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 16,
    4, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 16,
    4, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 16,
    4, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 16,
    4, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 16,
    4, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 16,
    4, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 16,
    4, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 16,
    3, 0, 1, 2, 3, 4, 5, 16,
    3, 0, 1, 2, 3, 4, 5, 16,
    3, 0, 1, 2, 3, 4, 5, 16,
    3, 0, 1, 2, 3, 4, 5, 16,
    3, 0, 1, 2, 3, 4, 5, 16,
    3, 0, 1, 2, 3, 4, 5, 16,
    3, 0, 1, 2, 3, 4, 5, 16,
    3, 0, 1, 2, 3, 4, 5, 16,
    3, 0, 1, 2, 3, 4, 5, 16,
    3, 0, 1, 2, 3, 4, 5, 16,
    3, 0, 1, 2, 3, 4, 5, 16,
    3, 0, 1, 2, 3, 4, 5, 16,
    2, 0, 1, 16,
    2, 0, 1, 16,
    2, 0, 1, 16,
    2, 0, 1, 16,
    2, 0, 1, 16,
    2, 0, 1, 16,
    2, 0, 1, 16,
];

/// `alloc_table_3` (static in C).
pub const ALLOC_TABLE_3: [u8; 112] = [
    4, 0, 1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
    4, 0, 1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
    3, 0, 1, 3, 4, 5, 6, 7,
    3, 0, 1, 3, 4, 5, 6, 7,
    3, 0, 1, 3, 4, 5, 6, 7,
    3, 0, 1, 3, 4, 5, 6, 7,
    3, 0, 1, 3, 4, 5, 6, 7,
    3, 0, 1, 3, 4, 5, 6, 7,
    3, 0, 1, 3, 4, 5, 6, 7,
    3, 0, 1, 3, 4, 5, 6, 7,
    3, 0, 1, 3, 4, 5, 6, 7,
    3, 0, 1, 3, 4, 5, 6, 7,
];

/// `alloc_table_4` (static in C).
pub const ALLOC_TABLE_4: [u8; 196] = [
    4, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14,
    4, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14,
    4, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14,
    4, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14,
    3, 0, 1, 3, 4, 5, 6, 7,
    3, 0, 1, 3, 4, 5, 6, 7,
    3, 0, 1, 3, 4, 5, 6, 7,
    3, 0, 1, 3, 4, 5, 6, 7,
    3, 0, 1, 3, 4, 5, 6, 7,
    3, 0, 1, 3, 4, 5, 6, 7,
    3, 0, 1, 3, 4, 5, 6, 7,
    2, 0, 1, 3,
    2, 0, 1, 3,
    2, 0, 1, 3,
    2, 0, 1, 3,
    2, 0, 1, 3,
    2, 0, 1, 3,
    2, 0, 1, 3,
    2, 0, 1, 3,
    2, 0, 1, 3,
    2, 0, 1, 3,
    2, 0, 1, 3,
    2, 0, 1, 3,
    2, 0, 1, 3,
    2, 0, 1, 3,
    2, 0, 1, 3,
    2, 0, 1, 3,
    2, 0, 1, 3,
    2, 0, 1, 3,
    2, 0, 1, 3,
];

/// `ff_mpa_alloc_tables[5]`
pub const FF_MPA_ALLOC_TABLES: [&[u8]; 5] = [
    &ALLOC_TABLE_1,
    &ALLOC_TABLE_1,
    &ALLOC_TABLE_3,
    &ALLOC_TABLE_3,
    &ALLOC_TABLE_4,
];
