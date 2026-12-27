//! `libavformat/avc.c` -- AVC helper functions for muxers (FFmpeg
//! release/9.1).
//!
//! Ported literally:
//! - [`ff_isom_write_avcc`] (`ff_isom_write_avcc`)
//! - [`ff_avc_write_annexb_extradata`]
//! - the `avc_sample_aspect_ratio` table and [`ff_avc_decode_sps`]
//!
//! # Rust model
//!
//! * `AVIOContext *pb` is `&mut AVIOContext<O>`; the C dynamic buffers are
//!   [`rustmpeg_format_core::aviobuf::avio_open_dyn_buf`] contexts.
//! * `ff_avc_write_annexb_extradata(in, &buf, &size)` keeps its out-parameters:
//!   `buf` is `&mut Option<Vec<u8>>` (C `uint8_t **`, always set to NULL on
//!   entry) and `size` is the `int *` input/output length.
//! * [`ff_avc_decode_sps`] returns the C `int` status; the parsed
//!   [`H264SPS`] is an out-parameter.
//! * `av_malloc`/`av_mallocz` failure (`AVERROR(ENOMEM)`) is not modellable:
//!   `Vec` aborts on OOM.
//!
//! # Dependencies
//!
//! * The NAL helpers (`ff_nal_parse_units_buf`, `ff_nal_unit_extract_rbsp`)
//!   are the literal `libavformat/nal.c` ports in
//!   [`rustmpeg_format_core::nal`].
//! * The bit reader is [`rustmpeg_bitstream::GetBitContext`] (checked mode,
//!   the upstream default) with [`rustmpeg_bitstream::get_ue_golomb_long`].
//! * [`get_se_golomb_long`] is reproduced locally: the C code keeps the
//!   Exp-Golomb code number in `unsigned int` and shifts it logically, while
//!   `rustmpeg_bitstream::get_se_golomb_long` casts to `i32` first (arithmetic
//!   shift). The two differ for code numbers >= 2^31, so the C-exact `u32`
//!   form is used here.
//!
//! # Documented skips
//!
//! * Log messages (no log context).
//! * `ffio_free_dyn_buf` on the failure paths is Rust drop.
//!
//! # Limits
//!
//! * [`ff_avc_write_annexb_extradata`] reads `input` according to `*size` like
//!   the C code reads `in`; callers must pass a slice of at least `*size`
//!   bytes (FFmpeg's contract).
//! * `init_get_bits8()`'s argument validation (`bit_size < 0 || bit_size >
//!   INT_MAX - 7` -> `AVERROR_INVALIDDATA`) is not representable: the Rust
//!   reader cannot fail. Inputs above `INT_MAX` bits are outside the C
//!   contract.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::identity_op,
    clippy::if_not_else,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::unusual_byte_groupings
)]

use rustmpeg_bitstream::{GetBitContext, get_ue_golomb_long};
use rustmpeg_format_core::aviobuf::{
    AV_INPUT_BUFFER_PADDING_SIZE, AVIOContext, avio_get_dyn_buf, avio_open_dyn_buf,
};
use rustmpeg_format_core::nal::{ff_nal_parse_units_buf, ff_nal_unit_extract_rbsp};
use rustmpeg_util::{AVERROR_INVALIDDATA, AVRational};
use rustmpeg_util::intreadwrite::{av_rb16, av_rb24, av_rb32, av_wb32};

/// `H264_MAX_SPS_COUNT` (libavcodec/h264.h).
pub const H264_MAX_SPS_COUNT: usize = 32;
/// `H264_MAX_PPS_COUNT` (libavcodec/h264.h).
pub const H264_MAX_PPS_COUNT: usize = 256;

/// `H264SPS` (libavformat/avc.h): the subset parsed by
/// [`ff_avc_decode_sps`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct H264SPS {
    pub id: u8,
    pub profile_idc: u8,
    pub level_idc: u8,
    pub constraint_set_flags: u8,
    pub chroma_format_idc: u8,
    pub bit_depth_luma: u8,
    pub bit_depth_chroma: u8,
    pub frame_mbs_only_flag: u8,
    pub sar: AVRational,
}

impl Default for H264SPS {
    fn default() -> Self {
        // memset(sps, 0, sizeof(*sps))
        Self {
            id: 0,
            profile_idc: 0,
            level_idc: 0,
            constraint_set_flags: 0,
            chroma_format_idc: 0,
            bit_depth_luma: 0,
            bit_depth_chroma: 0,
            frame_mbs_only_flag: 0,
            sar: AVRational::new(0, 0),
        }
    }
}

/// `ff_isom_write_avcc()`: write the AVCDecoderConfigurationRecord for an
/// Annex B input (or pass through already-configured data).
pub fn ff_isom_write_avcc<O>(pb: &mut AVIOContext<O>, data: &[u8]) -> i32 {
    if data.len() <= 6 {
        return AVERROR_INVALIDDATA;
    }

    // check for H.264 start code
    if av_rb32(data) != 0x0000_0001 && av_rb24(data) != 0x0000_01 {
        pb.avio_write(data);
        return 0;
    }

    // ff_nal_parse_units_buf() cannot fail in Rust (no OOM); the returned
    // size is the payload length of the length-prefixed buffer.
    let (len, buf) = ff_nal_parse_units_buf(data);
    let buf = &buf[..len as usize];

    let mut sps_pb = avio_open_dyn_buf();
    let mut pps_pb = avio_open_dyn_buf();
    let mut sps_ext_pb = avio_open_dyn_buf();

    let mut nb_sps: i32 = 0;
    let mut nb_pps: i32 = 0;
    let mut nb_sps_ext: i32 = 0;

    // look for sps and pps
    let mut pos = 0usize;
    while buf.len() - pos > 4 {
        // C: FFMIN(AV_RB32(buf), end - buf - 4); the pointer difference is
        // 64-bit, so compare in i64 before truncating to uint32_t.
        let size = i64::from(av_rb32(&buf[pos..])).min((buf.len() - pos - 4) as i64) as u32;
        pos += 4;
        let nal_type = buf[pos] & 0x1f;

        let size_usize = size as usize;
        if nal_type == 7 {
            // SPS
            nb_sps += 1;
            if size > u32::from(u16::MAX) || nb_sps as usize >= H264_MAX_SPS_COUNT {
                return AVERROR_INVALIDDATA;
            }
            sps_pb.avio_wb16(size);
            sps_pb.avio_write(&buf[pos..pos + size_usize]);
        } else if nal_type == 8 {
            // PPS
            nb_pps += 1;
            if size > u32::from(u16::MAX) || nb_pps as usize >= H264_MAX_PPS_COUNT {
                return AVERROR_INVALIDDATA;
            }
            pps_pb.avio_wb16(size);
            pps_pb.avio_write(&buf[pos..pos + size_usize]);
        } else if nal_type == 13 {
            // SPS_EXT
            nb_sps_ext += 1;
            if size > u32::from(u16::MAX) || nb_sps_ext >= 256 {
                return AVERROR_INVALIDDATA;
            }
            sps_ext_pb.avio_wb16(size);
            sps_ext_pb.avio_write(&buf[pos..pos + size_usize]);
        }

        pos += size_usize;
    }

    let (sps_size, sps) = avio_get_dyn_buf(&mut sps_pb);
    let (pps_size, pps) = avio_get_dyn_buf(&mut pps_pb);
    let (sps_ext_size, sps_ext) = avio_get_dyn_buf(&mut sps_ext_pb);

    if sps_size < 6 || pps_size == 0 {
        return AVERROR_INVALIDDATA;
    }

    pb.avio_w8(1); // version
    pb.avio_w8(i32::from(sps[3])); // profile
    pb.avio_w8(i32::from(sps[4])); // profile compat
    pb.avio_w8(i32::from(sps[5])); // level
    pb.avio_w8(0xff); // 6 bits reserved (111111) + 2 bits nal size length - 1 (11)
    pb.avio_w8(0xe0 | nb_sps); // 3 bits reserved (111) + 5 bits number of sps

    pb.avio_write(&sps[..sps_size as usize]);
    pb.avio_w8(nb_pps); // number of pps
    pb.avio_write(&pps[..pps_size as usize]);

    if sps[3] != 66 && sps[3] != 77 && sps[3] != 88 {
        let mut seq = H264SPS::default();
        let ret = ff_avc_decode_sps(&mut seq, &sps[3..sps_size as usize]);
        if ret < 0 {
            return ret;
        }

        pb.avio_w8(i32::from(0xfc | seq.chroma_format_idc)); // 6 bits reserved (111111) + chroma_format_idc
        pb.avio_w8(i32::from(0xf8 | seq.bit_depth_luma.wrapping_sub(8))); // 5 bits reserved (11111) + bit_depth_luma_minus8
        pb.avio_w8(i32::from(
            0xf8 | seq.bit_depth_chroma.wrapping_sub(8),
        )); // 5 bits reserved (11111) + bit_depth_chroma_minus8
        pb.avio_w8(nb_sps_ext); // number of sps ext
        if nb_sps_ext != 0 {
            pb.avio_write(&sps_ext[..sps_ext_size as usize]);
        }
    }

    0
}

/// `ff_avc_write_annexb_extradata()`: convert avcC extradata to Annex B.
///
/// `size` is the C `int *size` (input length on entry, output length on
/// success); `buf` is the C `uint8_t **buf`.
pub fn ff_avc_write_annexb_extradata(
    input: &[u8],
    buf: &mut Option<Vec<u8>>,
    size: &mut i32,
) -> i32 {
    *buf = None;
    let in_size = *size;
    if in_size >= 4 && (av_rb32(input) == 0x0000_0001 || av_rb24(input) == 0x0000_01) {
        return 0;
    }
    if in_size < 11 || input[0] != 1 {
        return AVERROR_INVALIDDATA;
    }

    let sps_size = i32::from(av_rb16(&input[6..]));
    if 11 + sps_size > in_size {
        return AVERROR_INVALIDDATA;
    }
    let pps_size = i32::from(av_rb16(&input[9 + sps_size as usize..]));
    if 11 + sps_size + pps_size > in_size {
        return AVERROR_INVALIDDATA;
    }
    let out_size = 8 + sps_size + pps_size;
    // av_mallocz(out_size + AV_INPUT_BUFFER_PADDING_SIZE)
    let mut out = vec![0u8; out_size as usize + AV_INPUT_BUFFER_PADDING_SIZE as usize];
    av_wb32(&mut out[0..4], 0x0000_0001);
    out[4..4 + sps_size as usize]
        .copy_from_slice(&input[8..8 + sps_size as usize]);
    av_wb32(
        &mut out[4 + sps_size as usize..8 + sps_size as usize],
        0x0000_0001,
    );
    out[8 + sps_size as usize..8 + sps_size as usize + pps_size as usize]
        .copy_from_slice(
            &input[11 + sps_size as usize..11 + sps_size as usize + pps_size as usize],
        );
    *buf = Some(out);
    *size = out_size;
    0
}

/// `avc_sample_aspect_ratio[17]` (avc.c).
pub const AVC_SAMPLE_ASPECT_RATIO: [AVRational; 17] = [
    AVRational { num: 0, den: 1 },
    AVRational { num: 1, den: 1 },
    AVRational { num: 12, den: 11 },
    AVRational { num: 10, den: 11 },
    AVRational { num: 16, den: 11 },
    AVRational { num: 40, den: 33 },
    AVRational { num: 24, den: 11 },
    AVRational { num: 20, den: 11 },
    AVRational { num: 32, den: 11 },
    AVRational { num: 80, den: 33 },
    AVRational { num: 18, den: 11 },
    AVRational { num: 15, den: 11 },
    AVRational { num: 64, den: 33 },
    AVRational { num: 160, den: 99 },
    AVRational { num: 4, den: 3 },
    AVRational { num: 3, den: 2 },
    AVRational { num: 2, den: 1 },
];

/// `get_se_golomb_long()` (libavcodec/golomb.h), C-exact:
///
/// ```c
/// unsigned int buf = get_ue_golomb_long(gb);
/// int sign = (buf & 1) - 1;
/// return ((buf >> 1) ^ sign) + 1;
/// ```
///
/// The code number stays in `u32` so `buf >> 1` is the C logical shift;
/// `rustmpeg_bitstream::get_se_golomb_long` casts to `i32` first, which
/// differs for code numbers >= 2^31.
fn get_se_golomb_long(gb: &mut GetBitContext) -> i32 {
    let buf = get_ue_golomb_long(gb);
    let sign = (buf & 1).wrapping_sub(1);
    ((buf >> 1) ^ sign).wrapping_add(1) as i32
}

/// `ff_avc_decode_sps()`: parse the SPS fields used by the muxer helpers.
pub fn ff_avc_decode_sps(sps: &mut H264SPS, buf: &[u8]) -> i32 {
    let (rbsp_buf, rbsp_size) = ff_nal_unit_extract_rbsp(buf, 0);
    let mut gb = GetBitContext::init_get_bits(&rbsp_buf[..rbsp_size as usize]);

    // memset(sps, 0, sizeof(*sps))
    *sps = H264SPS::default();

    sps.profile_idc = gb.get_bits(8) as u8;
    sps.constraint_set_flags |= (gb.get_bits1() as u8) << 0; // constraint_set0_flag
    sps.constraint_set_flags |= (gb.get_bits1() as u8) << 1; // constraint_set1_flag
    sps.constraint_set_flags |= (gb.get_bits1() as u8) << 2; // constraint_set2_flag
    sps.constraint_set_flags |= (gb.get_bits1() as u8) << 3; // constraint_set3_flag
    sps.constraint_set_flags |= (gb.get_bits1() as u8) << 4; // constraint_set4_flag
    sps.constraint_set_flags |= (gb.get_bits1() as u8) << 5; // constraint_set5_flag
    gb.skip_bits(2); // reserved_zero_2bits
    sps.level_idc = gb.get_bits(8) as u8;
    sps.id = get_ue_golomb_long(&mut gb) as u8;

    if matches!(
        sps.profile_idc,
        100 | 110 | 122 | 244 | 44 | 83 | 86 | 118 | 128 | 138 | 139 | 134
    ) {
        sps.chroma_format_idc = get_ue_golomb_long(&mut gb) as u8; // chroma_format_idc
        if sps.chroma_format_idc == 3 {
            gb.skip_bits1(); // separate_colour_plane_flag
        }
        // C: get_ue_golomb_long(&gb) + 8 in unsigned arithmetic, truncated
        // to uint8_t; wrapping_add keeps the debug build panic-free.
        sps.bit_depth_luma = get_ue_golomb_long(&mut gb).wrapping_add(8) as u8;
        sps.bit_depth_chroma = get_ue_golomb_long(&mut gb).wrapping_add(8) as u8;
        gb.skip_bits1(); // qpprime_y_zero_transform_bypass_flag
        if gb.get_bits1() != 0 {
            // seq_scaling_matrix_present_flag
            let count = if sps.chroma_format_idc != 3 { 8 } else { 12 };
            for i in 0..count {
                if gb.get_bits1() == 0 {
                    // seq_scaling_list_present_flag
                    continue;
                }
                let mut last_scale: i32 = 8;
                let mut next_scale: i32 = 8;
                let size_of_scaling_list = if i < 6 { 16 } else { 64 };
                for _ in 0..size_of_scaling_list {
                    if next_scale != 0 {
                        let delta_scale = get_se_golomb_long(&mut gb);
                        next_scale = last_scale.wrapping_add(delta_scale) & 0xff;
                    }
                    last_scale = if next_scale == 0 { last_scale } else { next_scale };
                }
            }
        }
    } else {
        sps.chroma_format_idc = 1;
        sps.bit_depth_luma = 8;
        sps.bit_depth_chroma = 8;
    }

    get_ue_golomb_long(&mut gb); // log2_max_frame_num_minus4
    let pic_order_cnt_type = get_ue_golomb_long(&mut gb);

    if pic_order_cnt_type == 0 {
        get_ue_golomb_long(&mut gb); // log2_max_pic_order_cnt_lsb_minus4
    } else if pic_order_cnt_type == 1 {
        gb.skip_bits1(); // delta_pic_order_always_zero
        get_se_golomb_long(&mut gb); // offset_for_non_ref_pic
        get_se_golomb_long(&mut gb); // offset_for_top_to_bottom_field
        let num_ref_frames_in_pic_order_cnt_cycle = get_ue_golomb_long(&mut gb);
        for _ in 0..num_ref_frames_in_pic_order_cnt_cycle {
            get_se_golomb_long(&mut gb); // offset_for_ref_frame
        }
    }

    get_ue_golomb_long(&mut gb); // max_num_ref_frames
    gb.skip_bits1(); // gaps_in_frame_num_value_allowed_flag
    get_ue_golomb_long(&mut gb); // pic_width_in_mbs_minus1
    get_ue_golomb_long(&mut gb); // pic_height_in_map_units_minus1

    sps.frame_mbs_only_flag = gb.get_bits1() as u8;
    if sps.frame_mbs_only_flag == 0 {
        gb.skip_bits1(); // mb_adaptive_frame_field_flag
    }

    gb.skip_bits1(); // direct_8x8_inference_flag

    if gb.get_bits1() != 0 {
        // frame_cropping_flag
        get_ue_golomb_long(&mut gb); // frame_crop_left_offset
        get_ue_golomb_long(&mut gb); // frame_crop_right_offset
        get_ue_golomb_long(&mut gb); // frame_crop_top_offset
        get_ue_golomb_long(&mut gb); // frame_crop_bottom_offset
    }

    if gb.get_bits1() != 0 {
        // vui_parameters_present_flag
        if gb.get_bits1() != 0 {
            // aspect_ratio_info_present_flag
            let aspect_ratio_idc = gb.get_bits(8);
            if aspect_ratio_idc == 0xff {
                sps.sar.num = gb.get_bits(16) as i32;
                sps.sar.den = gb.get_bits(16) as i32;
            } else if (aspect_ratio_idc as usize) < AVC_SAMPLE_ASPECT_RATIO.len() {
                sps.sar = AVC_SAMPLE_ASPECT_RATIO[aspect_ratio_idc as usize];
            }
        }
    }

    if sps.sar.den == 0 {
        sps.sar.num = 1;
        sps.sar.den = 1;
    }

    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_sps_empty_returns_zero() {
        // All-zero RBSP: the SAR falls back to 1/1 and the status is 0.
        let mut sps = H264SPS::default();
        assert_eq!(ff_avc_decode_sps(&mut sps, &[]), 0);
        assert_eq!(sps.profile_idc, 0);
        assert_eq!(sps.sar, AVRational::new(1, 1));
    }

    #[test]
    fn decode_sps_baseline() {
        // profile 66, level 10, sps_id 0, SAR 1/1 (aspect_ratio_idc 1).
        let rbsp = [0x42, 0x00, 0x0a, 0xf4, 0x23, 0xc8];
        let mut sps = H264SPS::default();
        assert_eq!(ff_avc_decode_sps(&mut sps, &rbsp), 0);
        assert_eq!(sps.profile_idc, 66);
        assert_eq!(sps.level_idc, 10);
        assert_eq!(sps.chroma_format_idc, 1);
        assert_eq!(sps.bit_depth_luma, 8);
        assert_eq!(sps.bit_depth_chroma, 8);
        assert_eq!(sps.frame_mbs_only_flag, 1);
        assert_eq!(sps.sar, AVRational::new(1, 1));
    }

    #[test]
    fn decode_sps_high_profile_sar() {
        // profile 100, level 30, chroma 1, 8-bit, SAR 4/3 (idc 14).
        let rbsp = [
            0x64, 0x00, 0x1e, 0xac, 0xe8, 0x47, 0xb0, 0xe8,
        ];
        let mut sps = H264SPS::default();
        assert_eq!(ff_avc_decode_sps(&mut sps, &rbsp), 0);
        assert_eq!(sps.profile_idc, 100);
        assert_eq!(sps.level_idc, 30);
        assert_eq!(sps.chroma_format_idc, 1);
        assert_eq!(sps.sar, AVRational::new(4, 3));
    }

    #[test]
    fn sample_aspect_ratio_table() {
        assert_eq!(AVC_SAMPLE_ASPECT_RATIO.len(), 17);
        assert_eq!(AVC_SAMPLE_ASPECT_RATIO[0], AVRational::new(0, 1));
        assert_eq!(AVC_SAMPLE_ASPECT_RATIO[1], AVRational::new(1, 1));
        assert_eq!(AVC_SAMPLE_ASPECT_RATIO[2], AVRational::new(12, 11));
        assert_eq!(AVC_SAMPLE_ASPECT_RATIO[13], AVRational::new(160, 99));
        assert_eq!(AVC_SAMPLE_ASPECT_RATIO[14], AVRational::new(4, 3));
        assert_eq!(AVC_SAMPLE_ASPECT_RATIO[15], AVRational::new(3, 2));
        assert_eq!(AVC_SAMPLE_ASPECT_RATIO[16], AVRational::new(2, 1));
    }

    #[test]
    fn h264_sps_default_is_zeroed() {
        let sps = H264SPS::default();
        assert_eq!(sps.id, 0);
        assert_eq!(sps.profile_idc, 0);
        assert_eq!(sps.level_idc, 0);
        assert_eq!(sps.constraint_set_flags, 0);
        assert_eq!(sps.chroma_format_idc, 0);
        assert_eq!(sps.bit_depth_luma, 0);
        assert_eq!(sps.bit_depth_chroma, 0);
        assert_eq!(sps.frame_mbs_only_flag, 0);
        assert_eq!(sps.sar, AVRational::new(0, 0));
    }

    #[test]
    fn isom_write_avcc_rejects_short_input() {
        let mut pb = avio_open_dyn_buf();
        assert_eq!(
            ff_isom_write_avcc(&mut pb, &[0u8; 6]),
            AVERROR_INVALIDDATA
        );
    }

    #[test]
    fn annexb_extradata_rejects_short_input() {
        let mut buf = None;
        let mut size = 10;
        assert_eq!(
            ff_avc_write_annexb_extradata(&[1u8; 10], &mut buf, &mut size),
            AVERROR_INVALIDDATA
        );
        assert!(buf.is_none());
    }
}
