//! `libavcodec/opus/parse.c` + `parse.h` (release/9.1) - Opus packet header
//! parsing and extradata/channel-mapping setup.
//!
//! The C context pointers (`avctx->extradata`, `ch_layout`) become explicit
//! Rust parameters; the channel layout that C stores in `avctx->ch_layout` is
//! returned in [`ExtradataInfo`].

#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::excessive_precision,
    clippy::float_cmp,
    clippy::if_same_then_else,
    clippy::many_single_char_names,
    clippy::missing_errors_doc,
    clippy::missing_panics_doc,
    clippy::module_name_repetitions,
    clippy::must_use_candidate,
    clippy::needless_range_loop,
    clippy::precedence,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::unreadable_literal,
    clippy::unnecessary_cast,
    clippy::wildcard_imports
)]

use rustmpeg_util::error::AVERROR_INVALIDDATA;
use rustmpeg_util::frame::{
    AVChannelLayout, AV_CHANNEL_ORDER_AMBISONIC, AV_CHANNEL_ORDER_UNSPEC,
};

use crate::opus_rc::ff_sqrt;
use crate::opus_tables::ff_opus_frame_duration;

/// `ff_vorbis_channel_layout_offsets` (vorbis_data.c): output plane index ->
/// internal channel index for 1..=8 channels.
pub const FF_VORBIS_CHANNEL_LAYOUT_OFFSETS: [[u8; 8]; 8] = [
    [0, 0, 0, 0, 0, 0, 0, 0],
    [0, 1, 0, 0, 0, 0, 0, 0],
    [0, 2, 1, 0, 0, 0, 0, 0],
    [0, 1, 2, 3, 0, 0, 0, 0],
    [0, 2, 1, 3, 4, 0, 0, 0],
    [0, 2, 1, 5, 3, 4, 0, 0],
    [0, 2, 1, 6, 5, 3, 4, 0],
    [0, 2, 1, 7, 5, 6, 3, 4],
];

/// `OPUS_MAX_FRAME_SIZE`.
pub const OPUS_MAX_FRAME_SIZE: i32 = 1275;
/// `OPUS_MAX_FRAMES`.
pub const OPUS_MAX_FRAMES: usize = 48;
/// `OPUS_MAX_PACKET_DUR`.
pub const OPUS_MAX_PACKET_DUR: i32 = 5760;

/// `AVERROR_PATCHWELCOME`.
pub const AVERROR_PATCHWELCOME: i32 = rustmpeg_util::error::AVERROR_PATCHWELCOME;

/// `ff_vorbis_ch_layouts` masks for 1..=8 channels (vorbis_data.c):
/// MONO, STEREO, 2.1, QUAD, 5.0, 5.1, 6.1, 7.1.
pub const FF_VORBIS_CH_LAYOUT_MASKS: [u64; 8] =
    [0x4, 0x3, 0xB, 0x33, 0x37, 0x3F, 0x13F, 0x63F];

/// `enum OpusMode`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum OpusMode {
    #[default]
    Silk,
    Hybrid,
    Celt,
    /// `OPUS_MODE_NB` sentinel (not a real mode).
    Nb,
}

/// `enum OpusBandwidth`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum OpusBandwidth {
    #[default]
    Narrowband,
    Mediumband,
    Wideband,
    Superwideband,
    Fullband,
}

/// `OpusPacket`.
#[derive(Clone, Debug)]
pub struct OpusPacket {
    pub packet_size: i32,
    pub data_size: i32,
    pub code: i32,
    pub stereo: i32,
    pub vbr: i32,
    pub config: i32,
    pub frame_count: i32,
    pub frame_offset: [i32; OPUS_MAX_FRAMES],
    pub frame_size: [i32; OPUS_MAX_FRAMES],
    pub frame_duration: i32,
    pub mode: OpusMode,
    pub bandwidth: OpusBandwidth,
}

impl Default for OpusPacket {
    fn default() -> Self {
        Self {
            packet_size: 0,
            data_size: 0,
            code: 0,
            stereo: 0,
            vbr: 0,
            config: 0,
            frame_count: 0,
            frame_offset: [0; OPUS_MAX_FRAMES],
            frame_size: [0; OPUS_MAX_FRAMES],
            frame_duration: 0,
            mode: OpusMode::Silk,
            bandwidth: OpusBandwidth::Narrowband,
        }
    }
}

/// `ChannelMap`: mapping between an Opus stream and an output channel.
#[derive(Clone, Copy, Debug, Default)]
pub struct ChannelMap {
    pub stream_idx: i32,
    pub channel_idx: i32,
    /// When a single decoded channel is mapped to multiple output channels,
    /// write to the first and copy from it to the others.
    pub copy: i32,
    /// Output channel to copy from.
    pub copy_idx: i32,
    /// This channel is silent.
    pub silence: i32,
}

/// `OpusParseContext`.
#[derive(Clone, Debug, Default)]
pub struct OpusParseContext {
    pub nb_streams: i32,
    pub nb_stereo_streams: i32,
    pub gain_i: i16,
    pub channel_maps: Vec<ChannelMap>,
}

/// `xiph_lacing_16bit()`: read a 1- or 2-byte frame length.
fn xiph_lacing_16bit(ptr: &mut usize, buf: &[u8], end: usize) -> Result<i32, i32> {
    if *ptr >= end {
        return Err(AVERROR_INVALIDDATA);
    }
    let mut val = i32::from(buf[*ptr]);
    *ptr += 1;
    if val >= 252 {
        if *ptr >= end {
            return Err(AVERROR_INVALIDDATA);
        }
        val += 4 * i32::from(buf[*ptr]);
        *ptr += 1;
    }
    Ok(val)
}

/// `xiph_lacing_full()`: read a multi-byte length (code 3 padding size).
fn xiph_lacing_full(ptr: &mut usize, buf: &[u8], end: usize) -> Result<i32, i32> {
    let mut val = 0i32;
    loop {
        if *ptr >= end || val > i32::MAX - 254 {
            return Err(AVERROR_INVALIDDATA);
        }
        let next = i32::from(buf[*ptr]);
        *ptr += 1;
        val += next;
        if next < 255 {
            break;
        } else {
            val -= 1;
        }
    }
    Ok(val)
}

/// The C `fail:` label: zero the packet and return AVERROR_INVALIDDATA.
fn fail(pkt: &mut OpusPacket) -> i32 {
    *pkt = OpusPacket::default();
    AVERROR_INVALIDDATA
}

/// `ff_opus_parse_packet()`: parse Opus packet info from raw packet data.
pub fn ff_opus_parse_packet(
    pkt: &mut OpusPacket,
    buf: &[u8],
    self_delimiting: bool,
) -> Result<(), i32> {
    let mut ptr = 0usize;
    let mut end = buf.len();
    let mut buf_size = buf.len();
    let mut padding = 0i32;
    let mut frame_bytes: i32;

    if buf_size < 1 {
        return Err(fail(pkt));
    }

    // TOC byte
    let toc = i32::from(buf[ptr]);
    ptr += 1;
    pkt.code = toc & 0x3;
    pkt.stereo = (toc >> 2) & 0x1;
    pkt.config = (toc >> 3) & 0x1F;

    // code 2 and code 3 packets have at least 1 byte after the TOC
    if pkt.code >= 2 && buf_size < 2 {
        return Err(fail(pkt));
    }

    match pkt.code {
        0 => {
            // 1 frame
            pkt.frame_count = 1;
            pkt.vbr = 0;

            if self_delimiting {
                let len = match xiph_lacing_16bit(&mut ptr, buf, end) {
                    Ok(v) => v,
                    Err(_) => return Err(fail(pkt)),
                };
                if len < 0 || len > (end - ptr) as i32 {
                    return Err(fail(pkt));
                }
                end = ptr + len as usize;
                buf_size = end;
            }

            frame_bytes = (end - ptr) as i32;
            if frame_bytes > OPUS_MAX_FRAME_SIZE {
                return Err(fail(pkt));
            }
            pkt.frame_offset[0] = ptr as i32;
            pkt.frame_size[0] = frame_bytes;
        }
        1 => {
            // 2 frames, equal size
            pkt.frame_count = 2;
            pkt.vbr = 0;

            if self_delimiting {
                let len = match xiph_lacing_16bit(&mut ptr, buf, end) {
                    Ok(v) => v,
                    Err(_) => return Err(fail(pkt)),
                };
                if len < 0 || 2 * len > (end - ptr) as i32 {
                    return Err(fail(pkt));
                }
                end = ptr + 2 * len as usize;
                buf_size = end;
            }

            frame_bytes = (end - ptr) as i32;
            if frame_bytes & 1 != 0 || frame_bytes >> 1 > OPUS_MAX_FRAME_SIZE {
                return Err(fail(pkt));
            }
            pkt.frame_offset[0] = ptr as i32;
            pkt.frame_size[0] = frame_bytes >> 1;
            pkt.frame_offset[1] = pkt.frame_offset[0] + pkt.frame_size[0];
            pkt.frame_size[1] = frame_bytes >> 1;
        }
        2 => {
            // 2 frames, different sizes
            pkt.frame_count = 2;
            pkt.vbr = 1;

            // read 1st frame size
            frame_bytes = match xiph_lacing_16bit(&mut ptr, buf, end) {
                Ok(v) => v,
                Err(_) => return Err(fail(pkt)),
            };

            if self_delimiting {
                let len = match xiph_lacing_16bit(&mut ptr, buf, end) {
                    Ok(v) => v,
                    Err(_) => return Err(fail(pkt)),
                };
                if len < 0 || len + frame_bytes > (end - ptr) as i32 {
                    return Err(fail(pkt));
                }
                end = ptr + (frame_bytes + len) as usize;
                buf_size = end;
            }

            pkt.frame_offset[0] = ptr as i32;
            pkt.frame_size[0] = frame_bytes;

            // calculate 2nd frame size
            frame_bytes = (end - ptr) as i32 - pkt.frame_size[0];
            if frame_bytes < 0 || frame_bytes > OPUS_MAX_FRAME_SIZE {
                return Err(fail(pkt));
            }
            pkt.frame_offset[1] = pkt.frame_offset[0] + pkt.frame_size[0];
            pkt.frame_size[1] = frame_bytes;
        }
        _ => {
            // 1 to 48 frames, can be different sizes
            let i = i32::from(buf[ptr]);
            ptr += 1;
            pkt.frame_count = i & 0x3F;
            let padding_flag = (i >> 6) & 0x01;
            pkt.vbr = (i >> 7) & 0x01;

            if pkt.frame_count == 0 || pkt.frame_count as usize > OPUS_MAX_FRAMES {
                return Err(fail(pkt));
            }

            // read padding size
            if padding_flag != 0 {
                padding = match xiph_lacing_full(&mut ptr, buf, end) {
                    Ok(v) => v,
                    Err(_) => return Err(fail(pkt)),
                };
                if padding < 0 {
                    return Err(fail(pkt));
                }
            }

            // read frame sizes
            if pkt.vbr != 0 {
                // for VBR, all frames except the final one have their size
                // coded in the bitstream; the last frame size is implicit.
                let mut total_bytes = 0i32;
                for i in 0..pkt.frame_count - 1 {
                    frame_bytes = match xiph_lacing_16bit(&mut ptr, buf, end) {
                        Ok(v) => v,
                        Err(_) => return Err(fail(pkt)),
                    };
                    pkt.frame_size[i as usize] = frame_bytes;
                    total_bytes += frame_bytes;
                }

                if self_delimiting {
                    let len = match xiph_lacing_16bit(&mut ptr, buf, end) {
                        Ok(v) => v,
                        Err(_) => return Err(fail(pkt)),
                    };
                    if len < 0 || len + total_bytes + padding > (end - ptr) as i32 {
                        return Err(fail(pkt));
                    }
                    end = ptr + (total_bytes + len + padding) as usize;
                    buf_size = end;
                }

                frame_bytes = (end - ptr) as i32 - padding;
                if total_bytes > frame_bytes {
                    return Err(fail(pkt));
                }
                pkt.frame_offset[0] = ptr as i32;
                for i in 1..pkt.frame_count {
                    let i = i as usize;
                    pkt.frame_offset[i] = pkt.frame_offset[i - 1] + pkt.frame_size[i - 1];
                }
                pkt.frame_size[(pkt.frame_count - 1) as usize] = frame_bytes - total_bytes;
            } else {
                // for CBR, the remaining packet bytes are divided evenly
                // between the frames
                if self_delimiting {
                    frame_bytes = match xiph_lacing_16bit(&mut ptr, buf, end) {
                        Ok(v) => v,
                        Err(_) => return Err(fail(pkt)),
                    };
                    if frame_bytes < 0
                        || pkt.frame_count * frame_bytes + padding > (end - ptr) as i32
                    {
                        return Err(fail(pkt));
                    }
                    end = ptr + (pkt.frame_count * frame_bytes + padding) as usize;
                    buf_size = end;
                } else {
                    frame_bytes = (end - ptr) as i32 - padding;
                    if frame_bytes % pkt.frame_count != 0
                        || frame_bytes / pkt.frame_count > OPUS_MAX_FRAME_SIZE
                    {
                        return Err(fail(pkt));
                    }
                    frame_bytes /= pkt.frame_count;
                }

                pkt.frame_offset[0] = ptr as i32;
                pkt.frame_size[0] = frame_bytes;
                for i in 1..pkt.frame_count {
                    let i = i as usize;
                    pkt.frame_offset[i] = pkt.frame_offset[i - 1] + pkt.frame_size[i - 1];
                    pkt.frame_size[i] = frame_bytes;
                }
            }
        }
    }

    pkt.packet_size = buf_size as i32;
    pkt.data_size = pkt.packet_size - padding;

    // total packet duration cannot be larger than 120ms
    pkt.frame_duration = i32::from(ff_opus_frame_duration[pkt.config as usize]);
    if pkt.frame_duration * pkt.frame_count > OPUS_MAX_PACKET_DUR {
        return Err(fail(pkt));
    }

    // set mode and bandwidth
    if pkt.config < 12 {
        pkt.mode = OpusMode::Silk;
        pkt.bandwidth = bandwidth_from_index(pkt.config >> 2);
    } else if pkt.config < 16 {
        pkt.mode = OpusMode::Hybrid;
        pkt.bandwidth = if pkt.config >= 14 {
            OpusBandwidth::Fullband
        } else {
            OpusBandwidth::Superwideband
        };
    } else {
        pkt.mode = OpusMode::Celt;
        let mut bw = (pkt.config - 16) >> 2;
        // skip medium band
        if bw != 0 {
            bw += 1;
        }
        pkt.bandwidth = bandwidth_from_index(bw);
    }

    Ok(())
}

/// `(enum OpusBandwidth)index` for the 0..=4 range.
fn bandwidth_from_index(index: i32) -> OpusBandwidth {
    match index {
        0 => OpusBandwidth::Narrowband,
        1 => OpusBandwidth::Mediumband,
        2 => OpusBandwidth::Wideband,
        3 => OpusBandwidth::Superwideband,
        _ => OpusBandwidth::Fullband,
    }
}

/// `channel_reorder_vorbis()`.
fn channel_reorder_vorbis(nb_channels: i32, channel_idx: i32) -> i32 {
    i32::from(FF_VORBIS_CHANNEL_LAYOUT_OFFSETS[(nb_channels - 1) as usize][channel_idx as usize])
}

/// `channel_reorder_unknown()`.
fn channel_reorder_unknown(_nb_channels: i32, channel_idx: i32) -> i32 {
    channel_idx
}

/// Result of [`ff_opus_parse_extradata`]: the fields C writes into
/// `avctx` (`ch_layout`, `delay`).
#[derive(Debug)]
pub struct ExtradataInfo {
    pub layout: AVChannelLayout,
    pub delay: i32,
}

/// `ff_opus_parse_extradata()`.
pub fn ff_opus_parse_extradata(
    extradata_arg: Option<&[u8]>,
    channels_in: i32,
    s: &mut OpusParseContext,
) -> Result<ExtradataInfo, i32> {
    let mut channel_reorder: fn(i32, i32) -> i32 = channel_reorder_unknown;

    const EXTRADATA_DEFAULT: [u8; 30] = [
        b'O', b'p', b'u', b's', b'H', b'e', b'a', b'd', 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0,
    ];
    let extradata: &[u8] = match extradata_arg {
        Some(e) => e,
        None => {
            if channels_in > 2 {
                return Err(-22); // AVERROR(EINVAL)
            }
            &EXTRADATA_DEFAULT
        }
    };
    let extradata_size = extradata.len();

    if extradata_size < 19 {
        return Err(AVERROR_INVALIDDATA);
    }

    let version = i32::from(extradata[8]);
    if version > 15 {
        return Err(AVERROR_PATCHWELCOME);
    }

    let delay = i32::from(u16::from_le_bytes([extradata[10], extradata[11]]));

    let channels = if extradata_arg.is_some() {
        i32::from(extradata[9])
    } else if channels_in == 1 {
        1
    } else {
        2
    };
    if channels == 0 {
        return Err(AVERROR_INVALIDDATA);
    }

    s.gain_i = i16::from_le_bytes([extradata[16], extradata[17]]);

    let map_type = i32::from(extradata[18]);
    let layout: AVChannelLayout;
    let streams;
    let stereo_streams;
    let channel_map: &[u8];

    if map_type == 0 {
        if channels > 2 {
            return Err(AVERROR_INVALIDDATA);
        }
        layout = AVChannelLayout::from_mask(if channels == 1 { 0x4 } else { 0x3 })
            .map_err(|_| AVERROR_INVALIDDATA)?;
        streams = 1;
        stereo_streams = channels - 1;
        channel_map = &[0, 1];
    } else if map_type == 1 || map_type == 2 || map_type == 255 {
        if extradata_size < 21 + channels as usize {
            return Err(AVERROR_INVALIDDATA);
        }

        streams = i32::from(extradata[19]);
        stereo_streams = i32::from(extradata[20]);
        if streams == 0 || stereo_streams > streams || streams + stereo_streams > 255 {
            return Err(AVERROR_INVALIDDATA);
        }

        if map_type == 1 {
            if channels > 8 {
                return Err(AVERROR_INVALIDDATA);
            }
            layout = AVChannelLayout::from_mask(FF_VORBIS_CH_LAYOUT_MASKS[(channels - 1) as usize])
                .map_err(|_| AVERROR_INVALIDDATA)?;
            channel_reorder = channel_reorder_vorbis;
        } else if map_type == 2 {
            let ambisonic_order = ff_sqrt(channels as u32) as i32 - 1;
            if channels != (ambisonic_order + 1) * (ambisonic_order + 1)
                && channels != (ambisonic_order + 1) * (ambisonic_order + 1) + 2
            {
                return Err(AVERROR_INVALIDDATA);
            }
            if channels > 227 {
                return Err(AVERROR_INVALIDDATA);
            }

            layout = AVChannelLayout {
                order: AV_CHANNEL_ORDER_AMBISONIC,
                nb_channels: channels,
                mask: if channels != (ambisonic_order + 1) * (ambisonic_order + 1) {
                    0x3
                } else {
                    0
                },
                map: Vec::new(),
            };
        } else {
            layout = AVChannelLayout {
                order: AV_CHANNEL_ORDER_UNSPEC,
                nb_channels: channels,
                mask: 0,
                map: Vec::new(),
            };
        }

        channel_map = &extradata[21..];
    } else {
        return Err(AVERROR_PATCHWELCOME);
    }

    s.channel_maps = vec![ChannelMap::default(); channels as usize];

    for i in 0..channels {
        let map = &mut s.channel_maps[i as usize];
        let idx = channel_map[channel_reorder(channels, i) as usize];

        if idx == 255 {
            map.silence = 1;
            continue;
        } else if i32::from(idx) >= streams + stereo_streams {
            s.channel_maps.clear();
            return Err(AVERROR_INVALIDDATA);
        }

        // check that we did not see this index yet
        map.copy = 0;
        for j in 0..i {
            if channel_map[channel_reorder(channels, j) as usize] == idx {
                map.copy = 1;
                map.copy_idx = j;
                break;
            }
        }

        if i32::from(idx) < 2 * stereo_streams {
            map.stream_idx = i32::from(idx) / 2;
            map.channel_idx = i32::from(idx) & 1;
        } else {
            map.stream_idx = i32::from(idx) - stereo_streams;
            map.channel_idx = 0;
        }
    }

    s.nb_streams = streams;
    s.nb_stereo_streams = stereo_streams;

    Ok(ExtradataInfo { layout, delay })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(data: &[u8], self_delim: bool) -> Result<OpusPacket, i32> {
        let mut pkt = OpusPacket::default();
        ff_opus_parse_packet(&mut pkt, data, self_delim)?;
        Ok(pkt)
    }

    #[test]
    fn packet_code0() {
        let mut data = vec![0x08u8]; // config 1 (20ms), mono, code 0
        data.extend_from_slice(&[0xAA; 10]);
        let pkt = parse(&data, false).unwrap();
        assert_eq!(pkt.frame_count, 1);
        assert_eq!(pkt.frame_size[0], 10);
        assert_eq!(pkt.frame_offset[0], 1);
        assert_eq!(pkt.frame_duration, 960);
        assert_eq!(pkt.packet_size, 11);
        assert_eq!(pkt.data_size, 11);
        assert_eq!(pkt.mode, OpusMode::Silk);
        assert_eq!(pkt.bandwidth, OpusBandwidth::Narrowband);
        assert_eq!(pkt.stereo, 0);
    }

    #[test]
    fn packet_code1() {
        let mut data = vec![0x09u8];
        data.extend_from_slice(&[0xAA; 10]);
        let pkt = parse(&data, false).unwrap();
        assert_eq!(pkt.frame_count, 2);
        assert_eq!(pkt.frame_size[0], 5);
        assert_eq!(pkt.frame_size[1], 5);
        assert_eq!(pkt.frame_offset[1], 6);
    }

    #[test]
    fn packet_code2() {
        let mut data = vec![0x0Au8, 4];
        data.extend_from_slice(&[0xAA; 10]);
        let pkt = parse(&data, false).unwrap();
        assert_eq!(pkt.frame_count, 2);
        assert_eq!(pkt.vbr, 1);
        assert_eq!(pkt.frame_size[0], 4);
        assert_eq!(pkt.frame_size[1], 6);
        assert_eq!(pkt.frame_offset[0], 2);
        assert_eq!(pkt.frame_offset[1], 6);
    }

    #[test]
    fn packet_code3_cbr() {
        let mut data = vec![0x0Bu8, 0x02];
        data.extend_from_slice(&[0xAA; 10]);
        let pkt = parse(&data, false).unwrap();
        assert_eq!(pkt.frame_count, 2);
        assert_eq!(pkt.vbr, 0);
        assert_eq!(pkt.frame_size[0], 5);
        assert_eq!(pkt.frame_size[1], 5);
    }

    #[test]
    fn packet_code3_vbr() {
        let mut data = vec![0x0Bu8, 0x82, 4];
        data.extend_from_slice(&[0xAA; 10]);
        let pkt = parse(&data, false).unwrap();
        assert_eq!(pkt.frame_count, 2);
        assert_eq!(pkt.vbr, 1);
        assert_eq!(pkt.frame_size[0], 4);
        assert_eq!(pkt.frame_size[1], 6);
    }

    #[test]
    fn packet_code3_padding() {
        let mut data = vec![0x0Bu8, 0x42, 2];
        data.extend_from_slice(&[0xAA; 8]);
        let pkt = parse(&data, false).unwrap();
        assert_eq!(pkt.frame_count, 2);
        assert_eq!(pkt.frame_size[0], 3);
        assert_eq!(pkt.frame_size[1], 3);
        assert_eq!(pkt.packet_size, 11);
        assert_eq!(pkt.data_size, 9);
    }

    #[test]
    fn packet_code0_self_delimited() {
        let data = [0x08u8, 5, 1, 2, 3, 4, 5, 9, 9];
        let pkt = parse(&data, true).unwrap();
        assert_eq!(pkt.frame_size[0], 5);
        assert_eq!(pkt.packet_size, 7);
    }

    #[test]
    fn packet_code3_self_delimited() {
        let mut data = vec![0x0Bu8, 0x02, 5];
        data.extend_from_slice(&[0xAA; 10]);
        let pkt = parse(&data, true).unwrap();
        assert_eq!(pkt.frame_count, 2);
        assert_eq!(pkt.frame_size[0], 5);
        assert_eq!(pkt.frame_size[1], 5);
    }

    #[test]
    fn packet_invalid() {
        assert!(parse(&[], false).is_err());
        assert!(parse(&[0x02], false).is_err()); // code 2 needs 1 more byte
        assert!(parse(&[0x03], false).is_err());
        assert!(parse(&[0x03, 0x00], false).is_err()); // zero frames
        // 3 x 60ms > 120ms
        let mut data = vec![0x1Bu8, 0x03];
        data.extend_from_slice(&[0xAA; 9]);
        assert!(parse(&data, false).is_err());
    }

    #[test]
    fn packet_mode_bandwidth() {
        let check = |toc: u8, mode: OpusMode, bw: OpusBandwidth| {
            let data = [toc, 0, 0];
            let pkt = parse(&data, false).unwrap();
            assert_eq!(pkt.mode, mode, "toc {toc:#x}");
            assert_eq!(pkt.bandwidth, bw, "toc {toc:#x}");
        };
        check(0x00, OpusMode::Silk, OpusBandwidth::Narrowband);
        check(0x60, OpusMode::Hybrid, OpusBandwidth::Superwideband);
        check(0x70, OpusMode::Hybrid, OpusBandwidth::Fullband);
        check(0x80, OpusMode::Celt, OpusBandwidth::Narrowband);
        check(0xA0, OpusMode::Celt, OpusBandwidth::Wideband);
        check(0xC0, OpusMode::Celt, OpusBandwidth::Superwideband);
        check(0xE0, OpusMode::Celt, OpusBandwidth::Fullband);
    }

    fn head(channels: u8, family: u8, extra: &[u8]) -> Vec<u8> {
        let mut e = b"OpusHead".to_vec();
        e.push(1); // version
        e.push(channels);
        e.extend_from_slice(&312u16.to_le_bytes()); // pre-skip
        e.extend_from_slice(&48000u32.to_le_bytes());
        e.extend_from_slice(&0i16.to_le_bytes());
        e.push(family);
        e.extend_from_slice(extra);
        e
    }

    #[test]
    fn extradata_default() {
        let mut p = OpusParseContext::default();
        let info = ff_opus_parse_extradata(None, 1, &mut p).unwrap();
        assert_eq!(p.nb_streams, 1);
        assert_eq!(p.nb_stereo_streams, 0);
        assert_eq!(info.layout.nb_channels, 1);
        assert_eq!(info.delay, 0); // the default OpusHead has a zero pre-skip

        let mut p = OpusParseContext::default();
        let info = ff_opus_parse_extradata(None, 2, &mut p).unwrap();
        assert_eq!(p.nb_streams, 1);
        assert_eq!(p.nb_stereo_streams, 1);
        assert_eq!(info.layout.nb_channels, 2);

        let mut p = OpusParseContext::default();
        assert!(ff_opus_parse_extradata(None, 6, &mut p).is_err());
    }

    #[test]
    fn extradata_family0() {
        let e = head(2, 0, &[]);
        let mut p = OpusParseContext::default();
        let info = ff_opus_parse_extradata(Some(&e), 2, &mut p).unwrap();
        assert_eq!(p.nb_streams, 1);
        assert_eq!(p.nb_stereo_streams, 1);
        assert_eq!(info.layout.mask, 0x3);
        assert_eq!(p.channel_maps.len(), 2);
        assert_eq!(p.channel_maps[1].stream_idx, 0);
        assert_eq!(p.channel_maps[1].channel_idx, 1);
    }

    #[test]
    fn extradata_family1() {
        // 6 channels, mapping family 1, 4 streams, 2 coupled, identity map
        let e = head(6, 1, &[4, 2, 0, 1, 2, 3, 4, 5]);
        let mut p = OpusParseContext::default();
        let info = ff_opus_parse_extradata(Some(&e), 6, &mut p).unwrap();
        assert_eq!(p.nb_streams, 4);
        assert_eq!(p.nb_stereo_streams, 2);
        assert_eq!(info.layout.nb_channels, 6);
        // Vorbis channel reorder for 6 channels is [0, 2, 1, 5, 3, 4], so the
        // identity map is permuted before deriving the stream/channel pair.
        let expect = [
            (0, 0), // idx 0
            (1, 0), // idx 2
            (0, 1), // idx 1
            (3, 0), // idx 5
            (1, 1), // idx 3
            (2, 0), // idx 4
        ];
        for (i, (stream, ch)) in expect.iter().enumerate() {
            assert_eq!(p.channel_maps[i].stream_idx, *stream, "channel {i}");
            assert_eq!(p.channel_maps[i].channel_idx, *ch, "channel {i}");
            assert_eq!(p.channel_maps[i].copy, 0, "channel {i}");
        }
    }

    #[test]
    fn extradata_family255() {
        // 2 channels, mapping family 255 (discrete), 1 stream, 1 coupled
        let e = head(2, 255, &[1, 1, 0, 1]);
        let mut p = OpusParseContext::default();
        let info = ff_opus_parse_extradata(Some(&e), 2, &mut p).unwrap();
        assert_eq!(p.nb_streams, 1);
        assert_eq!(p.nb_stereo_streams, 1);
        assert_eq!(info.layout.order, AV_CHANNEL_ORDER_UNSPEC);
        assert_eq!(info.layout.nb_channels, 2);
    }

    #[test]
    fn extradata_invalid() {
        // too short
        let mut p = OpusParseContext::default();
        assert!(ff_opus_parse_extradata(Some(&[0u8; 8]), 2, &mut p).is_err());

        // version 16 -> PATCHWELCOME
        let mut e = head(2, 0, &[]);
        e[8] = 16;
        let mut p = OpusParseContext::default();
        assert_eq!(
            ff_opus_parse_extradata(Some(&e), 2, &mut p).unwrap_err(),
            AVERROR_PATCHWELCOME
        );

        // mapping family 3 -> PATCHWELCOME
        let e = head(2, 3, &[0, 0]);
        let mut p = OpusParseContext::default();
        assert_eq!(
            ff_opus_parse_extradata(Some(&e), 2, &mut p).unwrap_err(),
            AVERROR_PATCHWELCOME
        );

        // zero channels
        let mut e = head(0, 0, &[]);
        e[9] = 0;
        let mut p = OpusParseContext::default();
        assert!(ff_opus_parse_extradata(Some(&e), 2, &mut p).is_err());
    }
}
