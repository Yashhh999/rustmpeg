/*
 * AC-3 channel layout table
 * copyright (c) 2001 Fabrice Bellard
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

//! `libavcodec/ac3_channel_layout_tab.c` / `ac3_channel_layout_tab.h` -
//! literal port of the AC-3 audio-coding-mode -> channel-layout mask table.

/// AV_CH_LAYOUT_* masks from `libavutil/channel_layout.h` (release/9.1).
pub const AV_CH_LAYOUT_MONO: u16 = 0x0004;
pub const AV_CH_LAYOUT_STEREO: u16 = 0x0003;
pub const AV_CH_LAYOUT_SURROUND: u16 = 0x0007;
pub const AV_CH_LAYOUT_2_1: u16 = 0x000B;
pub const AV_CH_LAYOUT_4POINT0: u16 = 0x0107;
pub const AV_CH_LAYOUT_2_2: u16 = 0x0603;
pub const AV_CH_LAYOUT_5POINT0: u16 = 0x0607;

/// Map audio coding mode (acmod) to channel layout mask.
/// `ff_ac3_channel_layout_tab[8]`
pub const FF_AC3_CHANNEL_LAYOUT_TAB: [u16; 8] = [
    AV_CH_LAYOUT_STEREO,
    AV_CH_LAYOUT_MONO,
    AV_CH_LAYOUT_STEREO,
    AV_CH_LAYOUT_SURROUND,
    AV_CH_LAYOUT_2_1,
    AV_CH_LAYOUT_4POINT0,
    AV_CH_LAYOUT_2_2,
    AV_CH_LAYOUT_5POINT0,
];
