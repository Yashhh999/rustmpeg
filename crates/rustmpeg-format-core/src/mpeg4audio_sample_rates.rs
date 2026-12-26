/*
 * MPEG-4 Audio sample rates
 * Copyright (c) 2008 Baptiste Coudurier <baptiste.coudurier@free.fr>
 * Copyright (c) 2009 Alex Converse <alex.converse@gmail.com>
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

//! `libavformat/mpeg4audio_sample_rates.c` (wrapper over
//! `libavcodec/mpeg4audio_sample_rates.h`) -- MPEG-4 Audio sample rates
//! (FFmpeg release/9.1).

/// `ff_mpeg4audio_sample_rates[16]`.
///
/// This table contains only 13 real elements and is padded with zeroes.
/// It is used by the AAC encoder as sample rate table, so the encoder
/// needs to actually support all of these rates and it needs to have
/// a trailing zero.
pub const FF_MPEG4AUDIO_SAMPLE_RATES: [i32; 16] = [
    96_000, 88_200, 64_000, 48_000, 44_100, 32_000, 24_000, 22_050, 16_000, 12_000, 11_025, 8_000,
    7_350, 0, 0, 0,
];
