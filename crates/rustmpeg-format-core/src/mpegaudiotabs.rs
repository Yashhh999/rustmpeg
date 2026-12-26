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

//! `libavformat/mpegaudiotabs.c` (wrapper over `libavcodec/mpegaudiotabs.h`)
//! -- MPEG Audio common tables (FFmpeg release/9.1).

/// `ff_mpa_bitrate_tab[2][3][15]`.
#[allow(clippy::unreadable_literal)]
pub const FF_MPA_BITRATE_TAB: [[[u16; 15]; 3]; 2] = [
    [
        [0, 32, 64, 96, 128, 160, 192, 224, 256, 288, 320, 352, 384, 416, 448],
        [0, 32, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384],
        [0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320],
    ],
    [
        [0, 32, 48, 56, 64, 80, 96, 112, 128, 144, 160, 176, 192, 224, 256],
        [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160],
        [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160],
    ],
];

/// `ff_mpa_freq_tab[3]`.
pub const FF_MPA_FREQ_TAB: [u16; 3] = [44100, 48000, 32000];

// AV_CH_LAYOUT_* values from libavutil/channel_layout.h (FFmpeg release/9.1).
const AV_CH_LAYOUT_MONO: u64 = 0x0000_0004;
const AV_CH_LAYOUT_STEREO: u64 = 0x0000_0003;
const AV_CH_LAYOUT_SURROUND: u64 = 0x0000_0007;
const AV_CH_LAYOUT_4POINT0: u64 = 0x0000_0107;
const AV_CH_LAYOUT_5POINT0: u64 = 0x0000_0607;
const AV_CH_LAYOUT_5POINT1: u64 = 0x0000_060F;
const AV_CH_LAYOUT_7POINT1_WIDE: u64 = 0x0000_06CF;
const AV_CH_LAYOUT_2_1: u64 = 0x0000_0103;
const AV_CH_LAYOUT_2_2: u64 = 0x0000_0603;
const AV_CH_LAYOUT_6POINT1: u64 = 0x0000_070F;
const AV_CH_LAYOUT_7POINT1: u64 = 0x0000_063F;
const AV_CH_LAYOUT_22POINT2: u64 = 0x01F8_0003_FFFF;
const AV_CH_LAYOUT_5POINT1POINT2: u64 = 0x0000_560F;
const AV_CH_LAYOUT_7POINT2POINT3: u64 = 0x0008_0001_563F;
const AV_CH_LAYOUT_5POINT1POINT4: u64 = 0x0002_D60F;
const AV_CH_LAYOUT_5POINT1POINT6: u64 = 0x0002_FE0F;
const AV_CH_LAYOUT_7POINT1POINT6: u64 = 0x0002_FE3F;
const AV_CH_LAYOUT_7POINT1POINT4: u64 = 0x0002_D63F;

/// `ff_mpa_cicp_channel_layout_masks[20]`.
#[allow(clippy::unreadable_literal)]
pub const FF_MPA_CICP_CHANNEL_LAYOUT_MASKS: [u64; 20] = [
    0,
    AV_CH_LAYOUT_MONO,
    AV_CH_LAYOUT_STEREO,
    AV_CH_LAYOUT_SURROUND,
    AV_CH_LAYOUT_4POINT0,
    AV_CH_LAYOUT_5POINT0,
    AV_CH_LAYOUT_5POINT1,
    AV_CH_LAYOUT_7POINT1_WIDE,
    0,
    AV_CH_LAYOUT_2_1,
    AV_CH_LAYOUT_2_2,
    AV_CH_LAYOUT_6POINT1,
    AV_CH_LAYOUT_7POINT1,
    AV_CH_LAYOUT_22POINT2,
    AV_CH_LAYOUT_5POINT1POINT2,
    AV_CH_LAYOUT_7POINT2POINT3,
    AV_CH_LAYOUT_5POINT1POINT4,
    AV_CH_LAYOUT_5POINT1POINT6,
    AV_CH_LAYOUT_7POINT1POINT6,
    AV_CH_LAYOUT_7POINT1POINT4,
];
