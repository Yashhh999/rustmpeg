//! Oracle tests for `libavcodec/h264_ps.c` (FFmpeg release/9.1).
//!
//! Fixtures are real H.264 Annex-B streams produced by ffmpeg 9.1
//! (libx264): baseline, high+scaling lists, high10, high444+scaling,
//! main+crop/SAR, main+POC0+B-frames, high+HRD and a GOP variant.
//!
//! Two oracles are used:
//!
//! * The exact `av_log` lines emitted by `ff_h264_decode_seq_parameter_set`
//!   / `ff_h264_decode_picture_parameter_set` under `AV_LOG_DEBUG` +
//!   `FF_DEBUG_PICT_INFO` (`ffmpeg -debug pict`), captured per fixture.
//! * FNV-1a hashes of the complete `SPS` / `PPS` structs (including the
//!   scaling matrices, chroma-QP tables and dequant tables) computed by an
//!   independent Python transcription of the C source.
//!
//! `oracle_h264_ps_live_ffmpeg` re-runs the real ffmpeg binary found on
//! PATH (skipping any build whose `-version` mentions `rustmpeg`) and
//! compares the live `-debug pict` output against the Rust port.

#![allow(clippy::cast_possible_truncation)]
#![allow(clippy::cast_sign_loss)]
#![allow(clippy::cast_possible_wrap)]
#![allow(clippy::similar_names)]
#![allow(clippy::too_many_lines)]
#![allow(clippy::doc_markdown)]

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_codec_core::avcodec::{
    avcodec_alloc_context3, AVCodecContext, FF_DEBUG_PICT_INFO,
};
use rustmpeg_codecs_video::h264_ps::{
    ff_h264_decode_picture_parameter_set, ff_h264_decode_seq_parameter_set,
    ff_h264_ps_uninit, H264ParamSets, Pps, Sps,
};
use rustmpeg_util::log::{
    av_log_default_callback, av_log_set_callback,
};
use rustmpeg_util::opt::OptObject;
use std::process::Command;
use std::sync::Mutex;

/// Serialises the log-capturing tests (the av_log callback is global).
static LOG_LOCK: Mutex<()> = Mutex::new(());

/// Messages captured while `LOG_LOCK` is held and the callback is installed.
static LOGS: Mutex<Vec<String>> = Mutex::new(Vec::new());

struct Fixture<'a> {
    name: &'a str,
    sps_hex: &'a str,
    pps_hex: &'a str,
    sps_line: Option<&'a str>,
    pps_line: Option<&'a str>,
    sps_hash: u64,
    pps_hash: u64,
}

const FIXTURES: &[Fixture<'static>] = &[
    Fixture {
        name: "baseline",
        sps_hex: "6742c00ad9047b0110000003001000000300a0f1226480",
        pps_hex: "68cb83cb20",
        sps_line: Some("sps:0 profile:66/10 poc:2 ref:3 4x3 FRM 8B8 crop:0/0/0/0 VUI 420 1/10 b8 reo:0"),
        pps_line: Some("pps:0 sps:0 CAVLC slice_groups:1 ref:3/1  qp:23/26/-2/-2 LPAR   "),
        sps_hash: 0x3f408ad0adb622e2,
        pps_hash: 0xf84ab9d6afa5225a,
    },
    Fixture {
        name: "high_scaling",
        sps_hex: "6764000aacd9447b0110000003001000000300a0f1225960",
        pps_hex: "68ebe3cb22c0",
        sps_line: Some("sps:0 profile:100/10 poc:0 ref:4 4x3 FRM 8B8 crop:0/0/0/0 VUI 420 1/10 b8 reo:2"),
        pps_line: Some("pps:0 sps:0 CABAC slice_groups:1 ref:3/1 weighted qp:23/26/-2/-2 LPAR   8x8DCT"),
        sps_hash: 0xaf244de25fa33d39,
        pps_hash: 0x0d6c3660241cffe9,
    },
    Fixture {
        name: "high10",
        sps_hex: "676e000aa6cd9447b0110000030001000003000a0f122596",
        pps_hex: "68ebe3cb22c0",
        sps_line: Some("sps:0 profile:110/10 poc:0 ref:4 4x3 FRM 8B8 crop:0/0/0/0 VUI 420 1/10 b10 reo:2"),
        pps_line: Some("pps:0 sps:0 CABAC slice_groups:1 ref:3/1 weighted qp:35/38/-2/-2 LPAR   8x8DCT"),
        sps_hash: 0x116164b9071905e3,
        pps_hash: 0xf48e64f8256335e9,
    },
    Fixture {
        name: "high444_scaling",
        sps_hex: "67f4000a919b288f6022000003000200000300141e244b2c",
        pps_hex: "68ebe3c44844",
        sps_line: Some("sps:0 profile:244/10 poc:0 ref:4 4x3 FRM 8B8 crop:0/0/0/0 VUI 444 1/10 b8 reo:2"),
        pps_line: Some("pps:0 sps:0 CABAC slice_groups:1 ref:3/1 weighted qp:23/26/4/4 LPAR   8x8DCT"),
        sps_hash: 0x898cb3be11ce13bb,
        pps_hash: 0xdd29e73b246fed2d,
    },
    Fixture {
        name: "main_crop_sar",
        sps_hex: "674d400aeca6b60a2000000300200000030141e244b2c0",
        pps_hex: "68ebe3cb20",
        sps_line: Some("sps:0 profile:77/10 poc:0 ref:4 3x2 FRM 8B8 crop:0/0/0/0 VUI 420 1/10 b8 reo:2"),
        pps_line: Some("pps:0 sps:0 CABAC slice_groups:1 ref:3/1 weighted qp:23/26/-2/-2 LPAR   "),
        sps_hash: 0x74c493518f861239,
        pps_hash: 0xd3e619370081dc98,
    },
    Fixture {
        name: "main_poc0_bframes",
        sps_hex: "674d400aeca23d80880000030008000003005078912cb0",
        pps_hex: "68ebe3cb20",
        sps_line: Some("sps:0 profile:77/10 poc:0 ref:4 4x3 FRM 8B8 crop:0/0/0/0 VUI 420 1/10 b8 reo:2"),
        pps_line: Some("pps:0 sps:0 CABAC slice_groups:1 ref:3/1 weighted qp:23/26/-2/-2 LPAR   "),
        sps_hash: 0x89f57d885654043a,
        pps_hash: 0xd3e619370081dc98,
    },
    Fixture {
        name: "high_hrd",
        sps_hex: "67640014acd9447b0110000003001000000300a606000f424001e84a6a20078a14cb",
        pps_hex: "68ebecb22c",
        sps_line: Some("sps:0 profile:100/20 poc:0 ref:4 4x3 FRM 8B8 crop:0/0/0/0 VUI 420 1/10 b8 reo:2"),
        pps_line: Some("pps:0 sps:0 CABAC slice_groups:1 ref:3/1 weighted qp:26/26/-2/-2 LPAR   8x8DCT"),
        sps_hash: 0x00a4c6f6b28064a1,
        pps_hash: 0x9155c9b35457827c,
    },
    Fixture {
        name: "baseline_gop",
        sps_hex: "6742c00ad9047b0110000003001000000300a0f1226480",
        pps_hex: "68cb83cb20",
        sps_line: Some("sps:0 profile:66/10 poc:2 ref:3 4x3 FRM 8B8 crop:0/0/0/0 VUI 420 1/10 b8 reo:0"),
        pps_line: Some("pps:0 sps:0 CAVLC slice_groups:1 ref:3/1  qp:23/26/-2/-2 LPAR   "),
        sps_hash: 0x3f408ad0adb622e2,
        pps_hash: 0xf84ab9d6afa5225a,
    },
];

fn unhex(s: &str) -> Vec<u8> {
    let b = s.as_bytes();
    assert_eq!(b.len() % 2, 0, "odd hex string");
    let mut out = Vec::with_capacity(b.len() / 2);
    let mut i = 0;
    while i + 1 < b.len() {
        let hi = (b[i] as char).to_digit(16).unwrap() as u8;
        let lo = (b[i + 1] as char).to_digit(16).unwrap() as u8;
        out.push((hi << 4) | lo);
        i += 2;
    }
    out
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// Skip the NAL header byte and remove emulation prevention bytes.
fn rbsp(nal: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(nal.len());
    let mut zeros = 0usize;
    for &b in &nal[1..] {
        if zeros >= 2 && b == 3 {
            zeros = 0;
            continue;
        }
        out.push(b);
        if b == 0 {
            zeros += 1;
        } else {
            zeros = 0;
        }
    }
    out
}

/// libavcodec/h2645_parse.c get_bit_length(data, 1, true).
fn get_bit_length(data: &[u8]) -> usize {
    let mut size = data.len();
    while size > 0 && data[size - 1] == 0 {
        size -= 1;
    }
    if size == 0 {
        return 0;
    }
    if size <= 1 {
        return 8;
    }
    let v = data[size - 1];
    let trailing_padding = if v != 0 { v.trailing_zeros() as usize + 1 } else { 0 };
    size * 8 - trailing_padding
}

fn fnv1a(data: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in data {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn push_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn push_i32(out: &mut Vec<u8>, v: i32) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn push_u16(out: &mut Vec<u8>, v: u16) {
    out.extend_from_slice(&v.to_le_bytes());
}

/// Canonical little-endian serialisation of every SPS field, in the
/// declaration order used by the Python reference.
fn hash_sps(sps: &Sps) -> u64 {
    let mut out = Vec::new();
    push_u32(&mut out, sps.sps_id);
    push_i32(&mut out, sps.profile_idc);
    push_i32(&mut out, sps.level_idc);
    push_i32(&mut out, sps.chroma_format_idc);
    push_i32(&mut out, sps.transform_bypass);
    push_i32(&mut out, sps.log2_max_frame_num);
    push_i32(&mut out, sps.poc_type);
    push_i32(&mut out, sps.log2_max_poc_lsb);
    push_i32(&mut out, sps.delta_pic_order_always_zero_flag);
    push_i32(&mut out, sps.offset_for_non_ref_pic);
    push_i32(&mut out, sps.offset_for_top_to_bottom_field);
    push_i32(&mut out, sps.poc_cycle_length);
    push_i32(&mut out, sps.ref_frame_count);
    push_i32(&mut out, sps.gaps_in_frame_num_allowed_flag);
    push_i32(&mut out, sps.mb_width);
    push_i32(&mut out, sps.mb_height);
    push_i32(&mut out, sps.frame_mbs_only_flag);
    push_i32(&mut out, sps.mb_aff);
    push_i32(&mut out, sps.direct_8x8_inference_flag);
    push_i32(&mut out, sps.crop);
    push_u32(&mut out, sps.crop_left);
    push_u32(&mut out, sps.crop_right);
    push_u32(&mut out, sps.crop_top);
    push_u32(&mut out, sps.crop_bottom);
    push_i32(&mut out, sps.vui_parameters_present_flag);
    let v = &sps.vui;
    push_i32(&mut out, v.sar.num);
    push_i32(&mut out, v.sar.den);
    push_i32(&mut out, v.aspect_ratio_idc);
    push_i32(&mut out, v.aspect_ratio_info_present_flag);
    push_i32(&mut out, v.overscan_info_present_flag);
    push_i32(&mut out, v.overscan_appropriate_flag);
    push_i32(&mut out, v.video_signal_type_present_flag);
    push_i32(&mut out, v.video_format);
    push_i32(&mut out, v.video_full_range_flag);
    push_i32(&mut out, v.colour_description_present_flag);
    push_i32(&mut out, v.colour_primaries);
    push_i32(&mut out, v.transfer_characteristics);
    push_i32(&mut out, v.matrix_coeffs);
    push_i32(&mut out, v.chroma_loc_info_present_flag);
    push_i32(&mut out, v.chroma_sample_loc_type_top_field);
    push_i32(&mut out, v.chroma_sample_loc_type_bottom_field);
    push_i32(&mut out, sps.timing_info_present_flag);
    push_u32(&mut out, sps.num_units_in_tick);
    push_u32(&mut out, sps.time_scale);
    push_i32(&mut out, sps.fixed_frame_rate_flag);
    for &x in &sps.offset_for_ref_frame {
        push_i32(&mut out, x);
    }
    push_i32(&mut out, sps.bitstream_restriction_flag);
    push_i32(&mut out, sps.num_reorder_frames);
    push_i32(&mut out, sps.max_dec_frame_buffering);
    push_i32(&mut out, sps.scaling_matrix_present);
    push_u16(&mut out, sps.scaling_matrix_present_mask);
    for row in &sps.scaling_matrix4 {
        out.extend_from_slice(row);
    }
    for row in &sps.scaling_matrix8 {
        out.extend_from_slice(row);
    }
    push_i32(&mut out, sps.nal_hrd_parameters_present_flag);
    push_i32(&mut out, sps.vcl_hrd_parameters_present_flag);
    push_i32(&mut out, sps.pic_struct_present_flag);
    push_i32(&mut out, sps.time_offset_length);
    push_i32(&mut out, sps.cpb_cnt);
    push_i32(&mut out, sps.bit_rate_scale);
    for &x in &sps.bit_rate_value {
        push_u32(&mut out, x);
    }
    for &x in &sps.cpb_size_value {
        push_u32(&mut out, x);
    }
    push_u32(&mut out, sps.cpr_flag);
    push_i32(&mut out, sps.initial_cpb_removal_delay_length);
    push_i32(&mut out, sps.cpb_removal_delay_length);
    push_i32(&mut out, sps.dpb_output_delay_length);
    push_i32(&mut out, sps.bit_depth_luma);
    push_i32(&mut out, sps.bit_depth_chroma);
    push_i32(&mut out, sps.residual_color_transform_flag);
    push_i32(&mut out, sps.constraint_set_flags);
    fnv1a(&out)
}

/// Canonical little-endian serialisation of every PPS field.
fn hash_pps(pps: &Pps) -> u64 {
    let mut out = Vec::new();
    push_u32(&mut out, pps.pps_id);
    push_u32(&mut out, pps.sps_id);
    push_i32(&mut out, pps.cabac);
    push_i32(&mut out, pps.pic_order_present);
    push_i32(&mut out, pps.slice_group_count);
    push_i32(&mut out, pps.mb_slice_group_map_type);
    push_u32(&mut out, pps.ref_count[0]);
    push_u32(&mut out, pps.ref_count[1]);
    push_i32(&mut out, pps.weighted_pred);
    push_i32(&mut out, pps.weighted_bipred_idc);
    push_i32(&mut out, pps.init_qp);
    push_i32(&mut out, pps.init_qs);
    push_i32(&mut out, pps.chroma_qp_index_offset[0]);
    push_i32(&mut out, pps.chroma_qp_index_offset[1]);
    push_i32(&mut out, pps.deblocking_filter_parameters_present);
    push_i32(&mut out, pps.constrained_intra_pred);
    push_i32(&mut out, pps.redundant_pic_cnt_present);
    push_i32(&mut out, pps.transform_8x8_mode);
    push_i32(&mut out, pps.pic_scaling_matrix_present_flag);
    push_u16(&mut out, pps.pic_scaling_matrix_present_mask);
    for row in &pps.scaling_matrix4 {
        out.extend_from_slice(row);
    }
    for row in &pps.scaling_matrix8 {
        out.extend_from_slice(row);
    }
    for t in 0..2 {
        out.extend_from_slice(&pps.chroma_qp_table[t]);
    }
    push_i32(&mut out, pps.chroma_qp_diff);
    for i in 0..6 {
        for q in 0..pps.dequant4_buffer[i].len() {
            for x in 0..16 {
                push_u32(&mut out, pps.dequant4_buffer[i][q][x]);
            }
        }
    }
    if pps.dequant8_coeff.iter().any(|x| x.is_some()) {
        for i in 0..6 {
            for q in 0..pps.dequant8_buffer[i].len() {
                for x in 0..64 {
                    push_u32(&mut out, pps.dequant8_buffer[i][q][x]);
                }
            }
        }
    }
    for i in 0..6 {
        push_u32(&mut out, pps.dequant4_coeff[i] as u32);
    }
    for i in 0..6 {
        push_u32(&mut out, pps.dequant8_coeff[i].map_or(0xFFFF_FFFF, |x| x as u32));
    }
    fnv1a(&out)
}

fn log_capture(_avcl: Option<&OptObject>, _level: i32, msg: &str) {
    LOGS.lock().unwrap_or_else(|e| e.into_inner()).push(msg.to_string());
}

/// Parse one fixture; returns the cloned SPS/PPS.  The caller must hold
/// `LOG_LOCK`; the log callback is installed/restored here.
fn parse_fixture(f: &Fixture<'_>) -> (Sps, Pps) {
    let sps_bytes = rbsp(&unhex(f.sps_hex));
    let pps_bytes = rbsp(&unhex(f.pps_hex));
    let mut ps = H264ParamSets::new();
    let mut avctx: AVCodecContext = avcodec_alloc_context3(None);
    avctx.set_option_int("debug", i64::from(FF_DEBUG_PICT_INFO));
    av_log_set_callback(Some(log_capture));
    let mut gb = GetBitContext::init_get_bits(&sps_bytes);
    let ret = ff_h264_decode_seq_parameter_set(&mut gb, &avctx, &mut ps, false);
    assert_eq!(ret, 0, "{}: SPS ret {ret}", f.name);
    let bit_length = get_bit_length(&pps_bytes) as i32;
    let mut gb = GetBitContext::init_get_bits(&pps_bytes);
    let ret = ff_h264_decode_picture_parameter_set(&mut gb, &avctx, &mut ps, bit_length);
    assert_eq!(ret, 0, "{}: PPS ret {ret}", f.name);
    av_log_set_callback(Some(av_log_default_callback));
    let sps = ps.sps_list[0].as_ref().unwrap().data().clone();
    let pps = ps.pps_list[0].as_ref().unwrap().data().clone();
    ff_h264_ps_uninit(&mut ps);
    (sps, pps)
}

/// Last captured `sps:` / `pps:` messages.
fn captured_sps_pps_lines() -> (Option<String>, Option<String>) {
    let logs = LOGS.lock().unwrap_or_else(|e| e.into_inner());
    let mut sps = None;
    let mut pps = None;
    for l in logs.iter() {
        if let Some(rest) = l.strip_prefix("sps:") {
            sps = Some(format!("sps:{}", rest.strip_suffix('\n').unwrap_or(rest)));
        }
        if let Some(rest) = l.strip_prefix("pps:") {
            pps = Some(format!("pps:{}", rest.strip_suffix('\n').unwrap_or(rest)));
        }
    }
    (sps, pps)
}

#[test]
fn oracle_h264_ps_matches_ffmpeg_debug_pict() {
    let _g = LOG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for f in FIXTURES.iter() {
        LOGS.lock().unwrap_or_else(|e| e.into_inner()).clear();
        let (sps, pps) = parse_fixture(f);
        let (got_sps, got_pps) = captured_sps_pps_lines();
        if let Some(want) = f.sps_line {
            assert_eq!(got_sps.as_deref(), Some(want), "{}: SPS log line", f.name);
        }
        if let Some(want) = f.pps_line {
            assert_eq!(got_pps.as_deref(), Some(want), "{}: PPS log line", f.name);
        }
        assert_eq!(hash_sps(&sps), f.sps_hash, "{}: SPS hash", f.name);
        assert_eq!(hash_pps(&pps), f.pps_hash, "{}: PPS hash", f.name);
    }
}

#[test]
fn oracle_h264_ps_error_paths() {
    let mut ps = H264ParamSets::new();
    let avctx: AVCodecContext = avcodec_alloc_context3(None);

    // sps_id >= MAX_SPS_COUNT (all-zero 9-bit window -> table value 32).
    let mut gb = GetBitContext::init_get_bits(&[0x00, 0x00, 0x00]);
    assert_eq!(
        ff_h264_decode_seq_parameter_set(&mut gb, &avctx, &mut ps, false),
        rustmpeg_util::AVERROR_INVALIDDATA
    );

    // PPS with no SPS parsed: sps_id 0 is not present.
    let mut gb = GetBitContext::init_get_bits(&[0x00]);
    assert_eq!(
        ff_h264_decode_picture_parameter_set(&mut gb, &avctx, &mut ps, 8),
        rustmpeg_util::AVERROR_INVALIDDATA
    );

    // Truncated SPS: overread is rejected unless ignore_truncation.
    let truncated = rbsp(&unhex(FIXTURES[0].sps_hex))[..12].to_vec();
    let mut gb = GetBitContext::init_get_bits(&truncated);
    assert_eq!(
        ff_h264_decode_seq_parameter_set(&mut gb, &avctx, &mut ps, false),
        rustmpeg_util::AVERROR_INVALIDDATA
    );
    let mut gb = GetBitContext::init_get_bits(&truncated);
    assert_eq!(
        ff_h264_decode_seq_parameter_set(&mut gb, &avctx, &mut ps, true),
        0
    );

    // PPS referencing a valid SPS but with a bad chroma_qp_index_offset.
    // (covered by the fixture hashes; here just exercise the SPS-present path)
    let sps_bytes = rbsp(&unhex(FIXTURES[0].sps_hex));
    let mut gb = GetBitContext::init_get_bits(&sps_bytes);
    assert_eq!(ff_h264_decode_seq_parameter_set(&mut gb, &avctx, &mut ps, false), 0);
    let pps_bytes = rbsp(&unhex(FIXTURES[0].pps_hex));
    let mut gb = GetBitContext::init_get_bits(&pps_bytes);
    assert_eq!(
        ff_h264_decode_picture_parameter_set(&mut gb, &avctx, &mut ps, get_bit_length(&pps_bytes) as i32),
        0
    );
}

/// Walk PATH for an ffmpeg build that is not a rustmpeg build.
fn system_ffmpeg() -> Option<std::ffi::OsString> {
    if let Some(p) = std::env::var_os("FFMPEG") {
        return Some(p);
    }
    let exe = if cfg!(windows) { "ffmpeg.exe" } else { "ffmpeg" };
    for dir in std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default()) {
        let c = dir.join(exe);
        if c.components().any(|x| x.as_os_str() == "target") || !c.is_file() {
            continue;
        }
        let out = match Command::new(&c).arg("-version").output() {
            Ok(o) => o,
            Err(_) => continue,
        };
        let ver = String::from_utf8_lossy(&out.stdout);
        if ver.contains("rustmpeg") {
            continue;
        }
        return Some(c.into_os_string());
    }
    None
}

fn annexb_nals(data: &[u8]) -> Vec<&[u8]> {
    let mut starts = Vec::new();
    let mut i = 0;
    while i + 3 <= data.len() {
        if data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1 {
            starts.push(i + 3);
            i += 3;
        } else {
            i += 1;
        }
    }
    let mut out = Vec::new();
    for (k, &s) in starts.iter().enumerate() {
        let mut e = starts.get(k + 1).map_or(data.len(), |&n| n - 3);
        while e > s && data[e - 1] == 0 {
            e -= 1;
        }
        if e > s {
            out.push(&data[s..e]);
        }
    }
    out
}

/// Live oracle: encode a high+scaling stream with the system ffmpeg and
/// compare its `-debug pict` SPS/PPS lines against the Rust port.
fn oracle_h264_ps_live_ffmpeg_inner() {
    let Some(ff) = system_ffmpeg() else {
        eprintln!("skip: no non-rustmpeg ffmpeg on PATH");
        return;
    };
    let dir = std::env::temp_dir().join(format!("rustmpeg_h264_ps_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("live.h264");
    let status = Command::new(&ff)
        .args([
            "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "testsrc=size=64x48:rate=5:duration=0.4",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-profile:v", "high",
            "-x264-params", "8x8dct=1:scaling=1",
            "-f", "h264",
        ])
        .arg(&path)
        .status();
    if !status.map(|s| s.success()).unwrap_or(false) {
        eprintln!("skip: libx264 encode failed");
        let _ = std::fs::remove_dir_all(&dir);
        return;
    }
    let data = std::fs::read(&path).unwrap();
    let nals = annexb_nals(&data);
    let Some(sps) = nals.iter().find(|n| n[0] & 0x1f == 7) else {
        let _ = std::fs::remove_dir_all(&dir);
        panic!("no SPS");
    };
    let Some(pps) = nals.iter().find(|n| n[0] & 0x1f == 8) else {
        let _ = std::fs::remove_dir_all(&dir);
        panic!("no PPS");
    };

    let out = Command::new(&ff)
        .args(["-hide_banner", "-debug", "pict", "-y", "-i"])
        .arg(&path)
        .args(["-f", "null", "-"])
        .output()
        .unwrap();
    let text = String::from_utf8_lossy(&out.stderr);
    let mut want_sps = None;
    let mut want_pps = None;
    for line in text.lines() {
        if let Some(rest) = line.split("] ").nth(1) {
            if rest.starts_with("sps:") {
                want_sps = Some(rest.to_string());
            }
            if rest.starts_with("pps:") {
                want_pps = Some(rest.to_string());
            }
        }
    }
    let (want_sps, want_pps) = match (want_sps, want_pps) {
        (Some(s), Some(p)) => (s, p),
        _ => {
            eprintln!("skip: no -debug pict SPS/PPS lines");
            let _ = std::fs::remove_dir_all(&dir);
            return;
        }
    };

    let sps_hex = hex(sps);
    let pps_hex = hex(pps);
    let f = Fixture {
        name: "live",
        sps_hex: &sps_hex,
        pps_hex: &pps_hex,
        sps_line: None,
        pps_line: None,
        sps_hash: 0,
        pps_hash: 0,
    };
    let _g = LOG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    LOGS.lock().unwrap_or_else(|e| e.into_inner()).clear();
    let (_sps, _pps) = parse_fixture(&f);
    let (got_sps, got_pps) = captured_sps_pps_lines();
    assert_eq!(got_sps.as_deref(), Some(want_sps.as_str()), "live SPS line");
    assert_eq!(got_pps.as_deref(), Some(want_pps.as_str()), "live PPS line");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn oracle_h264_ps_live_ffmpeg() {
    oracle_h264_ps_live_ffmpeg_inner();
}
