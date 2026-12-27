//! Oracle tests for `cbs_h264` — the Rust port of `libavcodec/cbs_h264.c`
//! (FFmpeg release/9.1).
//!
//! Fixtures were produced with the system FFmpeg 9.1 (libx264 encoder) and
//! canonicalised through FFmpeg's own CBS (`-bsf:v h264_metadata`, a pure CBS
//! read/write pass).  Hand-crafted SEI NALs (pan-scan, recovery point, frame
//! packing, display orientation, film grain, decoded picture hash, mastering
//! display, content light, alternative transfer, ambient viewing, filler,
//! ITU-T T.35 user data) exercise every SEI payload type the H.264 CBS knows.
//!
//! # Start-code convention
//!
//! FFmpeg's demuxer feeds one access unit per packet, so each CBS fragment's
//! NAL 0 (and every SPS/PPS) gets a `zero_byte` (4-byte start code).  A whole
//! multi-AU stream fed as a single fragment therefore re-serialises with
//! different start codes at AU boundaries than FFmpeg's per-packet output —
//! the NAL payloads are identical.  Tests accordingly:
//!
//! * single-AU fixtures: byte-exact read→write round-trips (start codes
//!   included);
//! * multi-AU fixtures: NAL-payload comparison (every NAL byte identical);
//! * a live oracle: system `ffmpeg -bsf:v h264_metadata` output compared
//!   byte-exact (single AU) or NAL-payload-wise (multi AU).  The tool finder
//!   walks PATH and skips binaries whose `-version` mentions "rustmpeg".

use rustmpeg_codecs_video::cbs_h264::*;
use rustmpeg_util::AVERROR_INVALIDDATA;

fn hex_bytes(s: &str) -> Vec<u8> {
    let s: String = s.split_whitespace().collect();
    (0..s.len() / 2)
        .map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap())
        .collect()
}

// Single access unit (1 frame) — byte-exact round-trips.
const ONE_BASELINE: &str = include_str!("cbs_h264_one_baseline.hex");
const ONE_HIGH: &str = include_str!("cbs_h264_one_high.hex");
const ONE_HRD: &str = include_str!("cbs_h264_one_hrd.hex");
const ONE_SEI_RICH: &str = include_str!("cbs_h264_one_sei_rich.hex");
const ONE_SEI_RICH_RAW: &str = include_str!("cbs_h264_one_sei_rich_raw.hex");
// Multi access unit — NAL-payload comparison.
const BASELINE: &str = include_str!("cbs_h264_baseline.hex");
const HIGH: &str = include_str!("cbs_h264_high.hex");
const HRD: &str = include_str!("cbs_h264_hrd.hex");
const SEI_RICH: &str = include_str!("cbs_h264_sei_rich.hex");
const SEI_RICH_RAW: &str = include_str!("cbs_h264_sei_rich_raw.hex");
const TWO_IP: &str = include_str!("cbs_h264_two_ip.hex");
// Single-AU AVCC (avcC extradata + length-prefixed SEI/IDR packet).
const AVCC_EXTRADATA: &str = include_str!("cbs_h264_avcc_one_extradata.hex");
const AVCC_PKT: &str = include_str!("cbs_h264_avcc_one_pkt.hex");
const AVCC_ANNEXB_ORACLE: &str = include_str!("cbs_h264_avcc_one_oracle.hex");

/// Read an Annex B stream and re-write it as a single fragment.
fn roundtrip(data: &[u8]) -> (CodedBitstreamFragment, Vec<u8>) {
    let mut h264 = CodedBitstreamH264Context::new();
    let mut frag = CodedBitstreamFragment::default();
    h264.read(&mut frag, data, false).unwrap_or_else(|e| {
        panic!("read failed: {e} ({})", rustmpeg_util::error::av_err2str(e))
    });
    h264.write_fragment_data(&mut frag).unwrap();
    let out = frag.data.clone().unwrap();
    (frag, out)
}

/// Split an Annex B stream into NAL payloads (start codes removed, trailing
/// zero bytes trimmed — CBS trims them on read).  Robust to the 3-vs-4-byte
/// start-code ambiguity and to AU-boundary zero_byte differences.
fn nal_payloads(data: &[u8]) -> Vec<Vec<u8>> {
    let n = data.len();
    let mut out = Vec::new();
    let mut i = 0;
    while i + 3 < n {
        let sc = if data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1 {
            3
        } else if i + 4 <= n && data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 0 && data[i + 3] == 1 {
            4
        } else {
            i += 1;
            continue;
        };
        let start = i + sc;
        let mut k = start;
        while k + 3 < n {
            if data[k] == 0 && data[k + 1] == 0 && data[k + 2] == 1 {
                break;
            }
            if k + 4 <= n && data[k] == 0 && data[k + 1] == 0 && data[k + 2] == 0 && data[k + 3] == 1 {
                break;
            }
            k += 1;
        }
        let end = if k + 3 < n { k } else { n };
        let mut nal = data[start..end].to_vec();
        while nal.last() == Some(&0) {
            nal.pop();
        }
        if !nal.is_empty() {
            out.push(nal);
        }
        i = end;
    }
    out
}

fn assert_roundtrip_byte_exact(name: &str, hex: &str) {
    let data = hex_bytes(hex);
    let (frag, out) = roundtrip(&data);
    assert!(!frag.units.is_empty(), "{name}: no units");
    assert_eq!(out, data, "{name}: round-trip is not byte-exact");
}

fn assert_roundtrip_nal_payloads(name: &str, hex: &str) {
    let data = hex_bytes(hex);
    let (frag, out) = roundtrip(&data);
    assert!(!frag.units.is_empty(), "{name}: no units");
    let want = nal_payloads(&data);
    let got = nal_payloads(&out);
    assert_eq!(got.len(), want.len(), "{name}: NAL count");
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert_eq!(g, w, "{name}: NAL {i} payload mismatch");
    }
}

#[test]
fn roundtrip_one_baseline() {
    assert_roundtrip_byte_exact("one_baseline", ONE_BASELINE);
}

#[test]
fn roundtrip_one_high() {
    assert_roundtrip_byte_exact("one_high", ONE_HIGH);
}

#[test]
fn roundtrip_one_hrd() {
    assert_roundtrip_byte_exact("one_hrd", ONE_HRD);
}

#[test]
fn roundtrip_one_sei_rich() {
    assert_roundtrip_byte_exact("one_sei_rich", ONE_SEI_RICH);
}

#[test]
fn normalization_one_sei_rich() {
    let raw = hex_bytes(ONE_SEI_RICH_RAW);
    let canon = hex_bytes(ONE_SEI_RICH);
    let (_, out) = roundtrip(&raw);
    assert_eq!(out, canon, "normalisation mismatch");
}

#[test]
fn roundtrip_baseline_nal_payloads() {
    assert_roundtrip_nal_payloads("baseline", BASELINE);
}

#[test]
fn roundtrip_high_nal_payloads() {
    assert_roundtrip_nal_payloads("high", HIGH);
}

#[test]
fn roundtrip_hrd_nal_payloads() {
    assert_roundtrip_nal_payloads("hrd", HRD);
}

#[test]
fn roundtrip_sei_rich_nal_payloads() {
    assert_roundtrip_nal_payloads("sei_rich", SEI_RICH);
}

#[test]
fn normalization_sei_rich_nal_payloads() {
    let raw = hex_bytes(SEI_RICH_RAW);
    let canon = hex_bytes(SEI_RICH);
    let (_, out) = roundtrip(&raw);
    assert_eq!(nal_payloads(&out), nal_payloads(&canon), "normalisation");
}

#[test]
fn roundtrip_two_ip_nal_payloads() {
    assert_roundtrip_nal_payloads("two_ip", TWO_IP);
}

/// Split a 2-AU I+P fixture at the last NAL's start code (the P slice = the
/// second access unit) and round-trip each byte-exactly, preserving the
/// canonical start codes (matches FFmpeg's per-packet processing).
#[test]
fn two_ip_per_au_byte_exact() {
    let data = hex_bytes(TWO_IP);
    let n = data.len();
    let mut starts = Vec::new();
    let mut i = 0;
    while i + 3 < n {
        let sc = if data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1 {
            3
        } else if i + 4 <= n && data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 0 && data[i + 3] == 1 {
            4
        } else {
            i += 1;
            continue;
        };
        starts.push(i);
        i += sc;
    }
    assert_eq!(starts.len(), 5, "two_ip NAL count (SPS PPS SEI IDR P)");
    let split = starts[4]; // P NAL start code
    // AU0 = SPS PPS SEI IDR (populates the context), AU1 = P (reuses it).
    let mut h264 = CodedBitstreamH264Context::new();
    let mut f0 = CodedBitstreamFragment::default();
    h264.read(&mut f0, &data[..split], false).unwrap();
    h264.write_fragment_data(&mut f0).unwrap();
    assert_eq!(f0.data.unwrap(), &data[..split], "two_ip au0: byte-exact");
    let mut f1 = CodedBitstreamFragment::default();
    h264.read(&mut f1, &data[split..], false).unwrap();
    h264.write_fragment_data(&mut f1).unwrap();
    assert_eq!(f1.data.unwrap(), &data[split..], "two_ip au1: byte-exact");
}

#[test]
fn avcc_split_and_assemble() {
    let extradata = hex_bytes(AVCC_EXTRADATA);
    let pkt = hex_bytes(AVCC_PKT);
    let oracle = hex_bytes(AVCC_ANNEXB_ORACLE);

    let mut h264 = CodedBitstreamH264Context::new();
    // Extradata (AVCC header) → SPS + PPS units, mp4 mode, nal_length_size 4.
    let mut frag1 = CodedBitstreamFragment::default();
    h264.read(&mut frag1, &extradata, true).unwrap();
    assert_eq!(frag1.units.len(), 2, "avcc extradata units");
    assert_eq!(frag1.units[0].nal_unit_type, H264_NAL_SPS);
    assert_eq!(frag1.units[1].nal_unit_type, H264_NAL_PPS);
    assert!(h264.mp4);
    assert_eq!(h264.nal_length_size, 4);

    // Packet (length-prefixed) → SEI + IDR.
    let mut frag2 = CodedBitstreamFragment::default();
    h264.read(&mut frag2, &pkt, false).unwrap();
    assert_eq!(frag2.units.len(), 2, "avcc packet units");
    assert_eq!(frag2.units[0].nal_unit_type, H264_NAL_SEI);
    assert_eq!(frag2.units[1].nal_unit_type, H264_NAL_IDR_SLICE);

    // Combine into a single fragment (as a demuxer-fed access unit) so the
    // assembler sees SPS PPS SEI IDR at indices 0..3.
    frag1.units.extend(frag2.units.drain(..));
    h264.write_fragment_data(&mut frag1).unwrap();
    let out = frag1.data.unwrap();
    assert_eq!(out, oracle, "avcc → annexb mismatch");
}

// ---------------------------------------------------------------------------
// Live FFmpeg oracle
// ---------------------------------------------------------------------------

/// Walk PATH for `ffmpeg`/`ffprobe`, skipping binaries whose `-version`
/// mentions "rustmpeg" (our own build).
fn find_tool(name: &str) -> Option<std::path::PathBuf> {
    let path = std::env::var_os("PATH")?;
    let exe_name = if cfg!(windows) {
        format!("{name}.exe")
    } else {
        name.to_string()
    };
    for dir in std::env::split_paths(&path) {
        let exe = dir.join(&exe_name);
        if !exe.is_file() {
            continue;
        }
        if let Ok(out) = std::process::Command::new(&exe).arg("-version").output() {
            let stdout = String::from_utf8_lossy(&out.stdout);
            let stderr = String::from_utf8_lossy(&out.stderr);
            if !stdout.contains("rustmpeg") && !stderr.contains("rustmpeg") {
                return Some(exe);
            }
        }
    }
    None
}

fn ffmpeg_h264_metadata(ffmpeg: &std::path::Path, input: &[u8], tag: &str) -> Vec<u8> {
    let dir = std::env::temp_dir().join(format!("rustmpeg_cbs_h264_oracle_{tag}"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let infile = dir.join("in.h264");
    let outfile = dir.join("out.h264");
    std::fs::write(&infile, input).unwrap();
    let status = std::process::Command::new(ffmpeg)
        .args(["-y", "-hide_banner", "-loglevel", "error", "-i"])
        .arg(&infile)
        .args(["-c", "copy", "-bsf:v", "h264_metadata", "-f", "h264"])
        .arg(&outfile)
        .status()
        .expect("run ffmpeg");
    assert!(status.success(), "ffmpeg h264_metadata failed");
    let oracle = std::fs::read(&outfile).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    oracle
}

#[test]
fn oracle_ffmpeg_h264_metadata_single_au() {
    let Some(ffmpeg) = find_tool("ffmpeg") else {
        eprintln!("skip: no system ffmpeg on PATH");
        return;
    };
    for (name, hex) in [
        ("one_baseline", ONE_BASELINE),
        ("one_high", ONE_HIGH),
        ("one_hrd", ONE_HRD),
        ("one_sei_rich", ONE_SEI_RICH),
    ] {
        let data = hex_bytes(hex);
        let oracle = ffmpeg_h264_metadata(&ffmpeg, &data, name);
        let (_, ours) = roundtrip(&data);
        assert_eq!(ours, oracle, "{name}: our CBS != ffmpeg h264_metadata");
    }
}

#[test]
fn oracle_ffmpeg_h264_metadata_multi_au() {
    let Some(ffmpeg) = find_tool("ffmpeg") else {
        eprintln!("skip: no system ffmpeg on PATH");
        return;
    };
    for (name, hex) in [
        ("baseline", BASELINE),
        ("high", HIGH),
        ("hrd", HRD),
        ("sei_rich_raw", SEI_RICH_RAW),
        ("two_ip", TWO_IP),
    ] {
        let data = hex_bytes(hex);
        let oracle = ffmpeg_h264_metadata(&ffmpeg, &data, name);
        let (_, ours) = roundtrip(&data);
        assert_eq!(
            nal_payloads(&ours),
            nal_payloads(&oracle),
            "{name}: our CBS != ffmpeg h264_metadata (NAL payloads)"
        );
    }
}

// ---------------------------------------------------------------------------
// Field-level checks (values dumped from FFmpeg 9.1 CBS trace)
// ---------------------------------------------------------------------------

#[test]
fn baseline_sps_pps_fields() {
    let data = hex_bytes(ONE_BASELINE);
    let (frag, _) = roundtrip(&data);
    assert_eq!(frag.units.len(), 4, "baseline unit count");
    assert_eq!(frag.units[0].nal_unit_type, H264_NAL_SPS);
    assert_eq!(frag.units[1].nal_unit_type, H264_NAL_PPS);

    let sps = match &frag.units[0].content {
        Some(CbsUnitContent::Sps(s)) => s,
        _ => panic!("sps"),
    };
    assert_eq!(sps.nal_unit_header.nal_ref_idc, 3);
    assert_eq!(sps.nal_unit_header.nal_unit_type, 7);
    assert_eq!(sps.profile_idc, 66);
    assert_eq!(sps.constraint_set0_flag, 1);
    assert_eq!(sps.constraint_set1_flag, 1);
    assert_eq!(sps.constraint_set2_flag, 0);
    assert_eq!(sps.constraint_set3_flag, 0);
    assert_eq!(sps.level_idc, 10);
    assert_eq!(sps.seq_parameter_set_id, 0);
    assert_eq!(sps.chroma_format_idc, 1);
    assert_eq!(sps.log2_max_frame_num_minus4, 0);
    assert_eq!(sps.pic_order_cnt_type, 2);
    assert_eq!(sps.max_num_ref_frames, 3);
    assert_eq!(sps.gaps_in_frame_num_allowed_flag, 0);
    assert_eq!(sps.pic_width_in_mbs_minus1, 3); // 64 px
    assert_eq!(sps.pic_height_in_map_units_minus1, 3);
    assert_eq!(sps.frame_mbs_only_flag, 1);
    assert_eq!(sps.direct_8x8_inference_flag, 1);
    assert_eq!(sps.vui_parameters_present_flag, 1);

    let vui = &sps.vui;
    assert_eq!(vui.aspect_ratio_info_present_flag, 1);
    assert_eq!(vui.aspect_ratio_idc, 1);
    assert_eq!(vui.overscan_info_present_flag, 0);
    assert_eq!(vui.video_signal_type_present_flag, 0);
    assert_eq!(vui.chroma_loc_info_present_flag, 0);
    assert_eq!(vui.timing_info_present_flag, 1);
    assert_eq!(vui.num_units_in_tick, 1);
    assert_eq!(vui.time_scale, 2);
    assert_eq!(vui.nal_hrd_parameters_present_flag, 0);
    assert_eq!(vui.vcl_hrd_parameters_present_flag, 0);
    assert_eq!(vui.pic_struct_present_flag, 0);
    assert_eq!(vui.bitstream_restriction_flag, 1);
    assert_eq!(vui.max_num_reorder_frames, 0);
    assert_eq!(vui.max_dec_frame_buffering, 3);
    // inferred defaults
    assert_eq!(vui.video_format, 5);
    assert_eq!(vui.colour_primaries, 2);
    assert_eq!(vui.transfer_characteristics, 2);
    assert_eq!(vui.matrix_coefficients, 2);
    // bitstream_restriction_flag == 1: values read from the bitstream (x264).
    assert_eq!(vui.motion_vectors_over_pic_boundaries_flag, 1);
    assert_eq!(vui.max_bytes_per_pic_denom, 0);
    assert_eq!(vui.max_bits_per_mb_denom, 0);
    assert_eq!(vui.log2_max_mv_length_horizontal, 8);
    assert_eq!(vui.log2_max_mv_length_vertical, 8);

    let pps = match &frag.units[1].content {
        Some(CbsUnitContent::Pps(p)) => p,
        _ => panic!("pps"),
    };
    assert_eq!(pps.nal_unit_header.nal_ref_idc, 3);
    assert_eq!(pps.pic_parameter_set_id, 0);
    assert_eq!(pps.seq_parameter_set_id, 0);
    assert_eq!(pps.entropy_coding_mode_flag, 0);
    assert_eq!(pps.bottom_field_pic_order_in_frame_present_flag, 0);
    assert_eq!(pps.num_slice_groups_minus1, 0);
    assert_eq!(pps.num_ref_idx_l0_default_active_minus1, 2);
    assert_eq!(pps.num_ref_idx_l1_default_active_minus1, 0);
    assert_eq!(pps.weighted_pred_flag, 0);
    assert_eq!(pps.weighted_bipred_idc, 0);
    assert_eq!(pps.pic_init_qp_minus26, -3);
    assert_eq!(pps.pic_init_qs_minus26, 0);
    assert_eq!(pps.chroma_qp_index_offset, -2);
    assert_eq!(pps.deblocking_filter_control_present_flag, 1);
    assert_eq!(pps.constrained_intra_pred_flag, 0);
    assert_eq!(pps.redundant_pic_cnt_present_flag, 0);
    assert_eq!(pps.more_rbsp_data, 0);
    assert_eq!(pps.transform_8x8_mode_flag, 0);
    // inferred: second_chroma_qp_index_offset = chroma_qp_index_offset
    assert_eq!(pps.second_chroma_qp_index_offset, -2);

    // IDR slice header (SPS, PPS, SEI, IDR)
    let slice = match &frag.units[3].content {
        Some(CbsUnitContent::Slice(s)) => s,
        _ => panic!("slice"),
    };
    assert_eq!(slice.header.nal_unit_header.nal_unit_type, 5);
    assert_eq!(slice.header.nal_unit_header.nal_ref_idc, 3);
    assert_eq!(slice.header.first_mb_in_slice, 0);
    assert_eq!(slice.header.slice_type, 7); // I (all)
    assert_eq!(slice.header.pic_parameter_set_id, 0);
    assert_eq!(slice.header.frame_num, 0);
    assert_eq!(slice.header.slice_qp_delta, 0);
    assert_eq!(slice.header.idr_pic_id, 0);
    assert_eq!(slice.header.field_pic_flag, 0);
    assert!(slice.data.is_some());
}

#[test]
fn two_ip_slice_fields() {
    let data = hex_bytes(TWO_IP);
    let (frag, _) = roundtrip(&data);
    // SPS PPS SEI IDR P
    let idr = match &frag.units[3].content {
        Some(CbsUnitContent::Slice(s)) => s,
        _ => panic!("idr"),
    };
    assert_eq!(idr.header.slice_type, 7); // I (all)
    assert_eq!(idr.header.frame_num, 0);
    assert_eq!(idr.header.slice_qp_delta, -2);
    let p = match &frag.units[4].content {
        Some(CbsUnitContent::Slice(s)) => s,
        _ => panic!("p"),
    };
    assert_eq!(p.header.slice_type, 5); // P (all)
    assert_eq!(p.header.frame_num, 1);
    assert_eq!(p.header.slice_qp_delta, 0);
}

#[test]
fn sei_rich_contents() {
    let data = hex_bytes(ONE_SEI_RICH);
    let (frag, _) = roundtrip(&data);
    let sei_units: Vec<&CodedBitstreamUnit> = frag
        .units
        .iter()
        .filter(|u| u.nal_unit_type == H264_NAL_SEI)
        .collect();
    // one_hrd base has 3 SEI NALs (buffering period, pic timing, user data);
    // + 6 hand-crafted = 9.
    assert_eq!(sei_units.len(), 9, "sei nal count");

    // First hand-crafted SEI NAL is the 13-message bundle (index 3).
    let sei = match &sei_units[3].content {
        Some(CbsUnitContent::Sei(s)) => s,
        _ => panic!("sei"),
    };
    assert_eq!(sei.nal_unit_header.nal_ref_idc, 0);
    assert_eq!(sei.nal_unit_header.nal_unit_type, 6);
    let msgs = &sei.message_list.messages;
    assert_eq!(msgs.len(), 13, "multi-message SEI count");

    // 1. filler payload
    assert_eq!(msgs[0].payload_type, SEI_TYPE_FILLER_PAYLOAD);
    assert_eq!(msgs[0].payload_size, 4);
    match &msgs[0].payload {
        SeiPayload::Filler(f) => assert_eq!(f.payload_size, 4),
        _ => panic!("filler"),
    }
    // 2. user data registered
    assert_eq!(msgs[1].payload_type, SEI_TYPE_USER_DATA_REGISTERED_ITU_T_T35);
    match &msgs[1].payload {
        SeiPayload::UserDataRegistered(u) => {
            assert_eq!(u.itu_t_t35_country_code, 0xB5);
            assert_eq!(u.data, b"rustmpeg-cbs-test");
            assert_eq!(u.data_length, 17);
        }
        _ => panic!("udr"),
    }
    // 3. user data unregistered
    assert_eq!(msgs[2].payload_type, SEI_TYPE_USER_DATA_UNREGISTERED);
    match &msgs[2].payload {
        SeiPayload::UserDataUnregistered(u) => {
            assert_eq!(u.uuid_iso_iec_11578, std::array::from_fn(|i: usize| i as u8));
            assert_eq!(u.data, b"unregistered-payload");
            assert_eq!(u.data_length, 20);
        }
        _ => panic!("udu"),
    }
    // 4. pan scan rect
    assert_eq!(msgs[3].payload_type, SEI_TYPE_PAN_SCAN_RECT);
    match &msgs[3].payload {
        SeiPayload::PanScanRect(p) => {
            assert_eq!(p.pan_scan_rect_id, 0);
            assert_eq!(p.pan_scan_rect_cancel_flag, 0);
            assert_eq!(p.pan_scan_cnt_minus1, 0);
            assert_eq!(p.pan_scan_rect_left_offset, [0; 3]);
            assert_eq!(p.pan_scan_rect_repetition_period, 0);
        }
        _ => panic!("pan"),
    }
    // 5. recovery point
    assert_eq!(msgs[4].payload_type, SEI_TYPE_RECOVERY_POINT);
    match &msgs[4].payload {
        SeiPayload::RecoveryPoint(p) => {
            assert_eq!(p.recovery_frame_cnt, 0);
            assert_eq!(p.exact_match_flag, 1);
            assert_eq!(p.broken_link_flag, 0);
            assert_eq!(p.changing_slice_group_idc, 0);
        }
        _ => panic!("recovery"),
    }
    // 6. frame packing arrangement (H.264)
    assert_eq!(msgs[5].payload_type, SEI_TYPE_FRAME_PACKING_ARRANGEMENT);
    match &msgs[5].payload {
        SeiPayload::H264FramePackingArrangement(p) => {
            assert_eq!(p.frame_packing_arrangement_id, 0);
            assert_eq!(p.frame_packing_arrangement_cancel_flag, 0);
            assert_eq!(p.frame_packing_arrangement_type, 3);
            assert_eq!(p.quincunx_sampling_flag, 0);
            assert_eq!(p.content_interpretation_type, 0);
            assert_eq!(p.frame_packing_arrangement_repetition_period, 0);
            assert_eq!(p.frame_packing_arrangement_extension_flag, 0);
        }
        _ => panic!("fpa"),
    }
    // 7. display orientation
    assert_eq!(msgs[6].payload_type, SEI_TYPE_DISPLAY_ORIENTATION);
    match &msgs[6].payload {
        SeiPayload::DisplayOrientation(p) => {
            assert_eq!(p.display_orientation_cancel_flag, 0);
            assert_eq!(p.hor_flip, 0);
            assert_eq!(p.ver_flip, 0);
            assert_eq!(p.anticlockwise_rotation, 0);
            assert_eq!(p.display_orientation_repetition_period, 0);
            assert_eq!(p.display_orientation_extension_flag, 0);
        }
        _ => panic!("display"),
    }
    // 8. film grain characteristics (inferred colour description)
    assert_eq!(msgs[7].payload_type, SEI_TYPE_FILM_GRAIN_CHARACTERISTICS);
    match &msgs[7].payload {
        SeiPayload::FilmGrainCharacteristics(p) => {
            assert_eq!(p.film_grain_characteristics_cancel_flag, 0);
            assert_eq!(p.film_grain_model_id, 0);
            assert_eq!(p.separate_colour_description_present_flag, 0);
            assert_eq!(p.blending_mode_id, 0);
            assert_eq!(p.log2_scale_factor, 0);
            assert_eq!(p.comp_model_present_flag, [0; 3]);
            assert_eq!(p.film_grain_characteristics_repetition_period, 0);
            assert_eq!(p.film_grain_bit_depth_luma_minus8, 0);
            assert_eq!(p.film_grain_bit_depth_chroma_minus8, 0);
            assert_eq!(p.film_grain_colour_primaries, 2);
            assert_eq!(p.film_grain_transfer_characteristics, 2);
            assert_eq!(p.film_grain_matrix_coefficients, 2);
        }
        _ => panic!("film grain"),
    }
    // 9. decoded picture hash (MD5)
    assert_eq!(msgs[8].payload_type, SEI_TYPE_DECODED_PICTURE_HASH);
    match &msgs[8].payload {
        SeiPayload::DecodedPictureHash(p) => {
            assert_eq!(p.dph_sei_hash_type, 0);
            assert_eq!(p.dph_sei_single_component_flag, 0);
            assert_eq!(p.dph_sei_reserved_zero_7bits, 0);
            for c in 0..3 {
                for i in 0..16 {
                    assert_eq!(p.dph_sei_picture_md5[c][i], (c * 16 + i) as u8);
                }
            }
        }
        _ => panic!("dph"),
    }
    // 10. mastering display
    assert_eq!(msgs[9].payload_type, SEI_TYPE_MASTERING_DISPLAY_COLOUR_VOLUME);
    match &msgs[9].payload {
        SeiPayload::MasteringDisplayColourVolume(p) => {
            assert_eq!(p.display_primaries_x, [1000, 1001, 1002]);
            assert_eq!(p.display_primaries_y, [2000, 2001, 2002]);
            assert_eq!(p.white_point_x, 3000);
            assert_eq!(p.white_point_y, 4000);
            assert_eq!(p.max_display_mastering_luminance, 10_000_000);
            assert_eq!(p.min_display_mastering_luminance, 1);
        }
        _ => panic!("mastering"),
    }
    // 11. content light level
    assert_eq!(msgs[10].payload_type, SEI_TYPE_CONTENT_LIGHT_LEVEL_INFO);
    match &msgs[10].payload {
        SeiPayload::ContentLightLevelInfo(p) => {
            assert_eq!(p.max_content_light_level, 1000);
            assert_eq!(p.max_pic_average_light_level, 400);
        }
        _ => panic!("content light"),
    }
    // 12. alternative transfer characteristics
    assert_eq!(msgs[11].payload_type, SEI_TYPE_ALTERNATIVE_TRANSFER_CHARACTERISTICS);
    match &msgs[11].payload {
        SeiPayload::AlternativeTransferCharacteristics(p) => {
            assert_eq!(p.preferred_transfer_characteristics, 14);
        }
        _ => panic!("alt transfer"),
    }
    // 13. ambient viewing environment
    assert_eq!(msgs[12].payload_type, SEI_TYPE_AMBIENT_VIEWING_ENVIRONMENT);
    match &msgs[12].payload {
        SeiPayload::AmbientViewingEnvironment(p) => {
            assert_eq!(p.ambient_illuminance, 1000);
            assert_eq!(p.ambient_light_x, 0);
            assert_eq!(p.ambient_light_y, 0);
        }
        _ => panic!("ambient"),
    }

    // The single-message SEI NALs repeat pan-scan / recovery / fpa / display /
    // film grain.
    let single_types: Vec<u32> = sei_units[4..]
        .iter()
        .map(|u| match &u.content {
            Some(CbsUnitContent::Sei(s)) => s.message_list.messages[0].payload_type,
            _ => panic!("sei"),
        })
        .collect();
    assert_eq!(
        single_types,
        [
            SEI_TYPE_PAN_SCAN_RECT,
            SEI_TYPE_RECOVERY_POINT,
            SEI_TYPE_FRAME_PACKING_ARRANGEMENT,
            SEI_TYPE_DISPLAY_ORIENTATION,
            SEI_TYPE_FILM_GRAIN_CHARACTERISTICS,
        ]
    );
}

#[test]
fn hrd_buffering_period_and_pic_timing() {
    // The HRD fixture (x264 nal-hrd=vbr) carries buffering-period and
    // pic-timing SEI messages referencing SPS 0.
    let data = hex_bytes(ONE_HRD);
    let (frag, _) = roundtrip(&data);
    let sps = match &frag.units[0].content {
        Some(CbsUnitContent::Sps(s)) => s,
        _ => panic!("sps"),
    };
    assert_eq!(sps.vui.nal_hrd_parameters_present_flag, 1);
    assert_eq!(sps.vui.vcl_hrd_parameters_present_flag, 0);
    let hrd = &sps.vui.nal_hrd_parameters;
    assert!(hrd.cpb_cnt_minus1 <= 31);
    assert!(hrd.initial_cpb_removal_delay_length_minus1 <= 31);

    // Collect payload types across all SEI NALs (buffering period, pic
    // timing and user data live in separate NALs here).
    let mut types: Vec<u32> = Vec::new();
    let mut bp_sps_id = None;
    for u in frag.units.iter().filter(|u| u.nal_unit_type == H264_NAL_SEI) {
        let sei = match &u.content {
            Some(CbsUnitContent::Sei(s)) => s,
            _ => panic!("sei"),
        };
        for m in &sei.message_list.messages {
            types.push(m.payload_type);
            if m.payload_type == SEI_TYPE_BUFFERING_PERIOD {
                if let SeiPayload::BufferingPeriod(p) = &m.payload {
                    bp_sps_id = Some(p.seq_parameter_set_id);
                }
            }
        }
    }
    assert!(types.contains(&SEI_TYPE_BUFFERING_PERIOD), "types {types:?}");
    assert!(types.contains(&SEI_TYPE_PIC_TIMING), "types {types:?}");
    assert_eq!(bp_sps_id, Some(0));
}

// ---------------------------------------------------------------------------
// Error handling / edge cases
// ---------------------------------------------------------------------------

#[test]
fn avcc_bad_version_rejected() {
    let mut h264 = CodedBitstreamH264Context::new();
    let mut frag = CodedBitstreamFragment::default();
    let bad = hex_bytes("02 42 C0 0A FF E1 00 05 67 42 C0 0A D9 01 00 03 68 CB 83");
    frag.data = Some(bad);
    frag.data_size = frag.data.as_ref().unwrap().len();
    assert_eq!(
        cbs_h264_split_fragment(&mut h264, &mut frag, true),
        Err(AVERROR_INVALIDDATA)
    );
}

#[test]
fn avcc_truncated_rejected() {
    let mut h264 = CodedBitstreamH264Context::new();
    let mut frag = CodedBitstreamFragment::default();
    let bad = hex_bytes("01 42 C0 0A"); // < 6 bytes
    frag.data = Some(bad);
    frag.data_size = frag.data.as_ref().unwrap().len();
    assert_eq!(
        cbs_h264_split_fragment(&mut h264, &mut frag, true),
        Err(AVERROR_INVALIDDATA)
    );
}

#[test]
fn empty_fragment_ok() {
    let mut h264 = CodedBitstreamH264Context::new();
    let mut frag = CodedBitstreamFragment::default();
    h264.read(&mut frag, &[], false).unwrap();
    assert!(frag.units.is_empty());
    h264.write_fragment_data(&mut frag).unwrap();
    assert!(frag.data.unwrap().is_empty());
}

#[test]
fn unknown_nal_type_enosys() {
    // NAL type 2 (DPA) has no CBS descriptor → read skips it (ENOSYS).
    // write_fragment_data passes non-decomposed units through unchanged
    // (their original bitstream data is preserved), exactly like the C.
    // (No trailing zero byte: CBS trims those on read.)
    let data = hex_bytes("00000001 02 01");
    let mut h264 = CodedBitstreamH264Context::new();
    let mut frag = CodedBitstreamFragment::default();
    h264.read(&mut frag, &data, false).unwrap();
    assert_eq!(frag.units.len(), 1);
    assert!(frag.units[0].content.is_none());
    h264.write_fragment_data(&mut frag).unwrap();
    assert_eq!(frag.data.unwrap(), data);
}

#[test]
fn pps_without_sps_rejected() {
    let baseline = hex_bytes(ONE_BASELINE);
    let (mut f, _) = roundtrip(&baseline);
    let pps_unit = f.units.remove(1); // PPS (SPS is units[0])
    let pps_data = pps_unit.data.unwrap();
    let mut h2 = CodedBitstreamH264Context::new();
    let mut frag2 = CodedBitstreamFragment::default();
    assert_eq!(
        h2.read(&mut frag2, &pps_data, false),
        Err(AVERROR_INVALIDDATA)
    );
}

#[test]
fn discarded_nal_unit_full() {
    let data = hex_bytes(ONE_BASELINE);
    let mut h264 = CodedBitstreamH264Context::new();
    let mut f2 = CodedBitstreamFragment::default();
    h264.read(&mut f2, &data, false).unwrap();

    for unit in &f2.units {
        let vcl = matches!(
            unit.nal_unit_type,
            H264_NAL_SLICE | H264_NAL_IDR_SLICE | H264_NAL_AUXILIARY_SLICE
        );
        assert_eq!(cbs_h264_discarded_nal_unit(&h264, unit, AVDISCARD_DEFAULT), 0);
        assert_eq!(cbs_h264_discarded_nal_unit(&h264, unit, AVDISCARD_NONE), 0);
        if !vcl {
            assert_eq!(cbs_h264_discarded_nal_unit(&h264, unit, AVDISCARD_ALL), 0);
            continue;
        }
        assert_eq!(cbs_h264_discarded_nal_unit(&h264, unit, AVDISCARD_ALL), 1);
        let is_idr = unit.nal_unit_type == H264_NAL_IDR_SLICE;
        assert_eq!(
            cbs_h264_discarded_nal_unit(&h264, unit, AVDISCARD_NONKEY),
            if is_idr { 0 } else { 1 }
        );
        assert_eq!(cbs_h264_discarded_nal_unit(&h264, unit, AVDISCARD_NONREF), 0);
        let slice = match &unit.content {
            Some(CbsUnitContent::Slice(s)) => &s.header,
            _ => panic!("slice"),
        };
        let is_i = slice.slice_type % 5 == 2 || slice.slice_type % 5 == 4;
        assert_eq!(
            cbs_h264_discarded_nal_unit(&h264, unit, AVDISCARD_NONINTRA),
            if is_i { 0 } else { 1 }
        );
        let is_b = slice.slice_type % 5 == 1;
        assert_eq!(
            cbs_h264_discarded_nal_unit(&h264, unit, AVDISCARD_BIDIR),
            if is_b { 1 } else { 0 }
        );
    }
}

#[test]
fn flush_clears_parameter_sets() {
    let data = hex_bytes(ONE_BASELINE);
    let mut h264 = CodedBitstreamH264Context::new();
    let mut frag = CodedBitstreamFragment::default();
    h264.read(&mut frag, &data, false).unwrap();
    assert!(h264.sps.iter().any(|s| s.is_some()));
    assert!(h264.pps.iter().any(|p| p.is_some()));
    h264.flush();
    assert!(h264.sps.iter().all(|s| s.is_none()));
    assert!(h264.pps.iter().all(|p| p.is_none()));
    assert_eq!(h264.active_sps, None);
    assert_eq!(h264.active_pps, None);
    assert_eq!(h264.last_slice_nal_unit_type, 0);
}

#[test]
fn sei_message_programmatic_roundtrip() {
    let mut h264 = CodedBitstreamH264Context::new();
    let mut sei = H264RawSEI::default();
    sei.nal_unit_header.nal_ref_idc = 0;
    sei.nal_unit_header.nal_unit_type = H264_NAL_SEI as u8;

    let mut pan = H264RawSEIPanScanRect::default();
    pan.pan_scan_rect_id = 1;
    pan.pan_scan_rect_cancel_flag = 0;
    pan.pan_scan_cnt_minus1 = 0;
    pan.pan_scan_rect_left_offset = [1, 0, 0];
    pan.pan_scan_rect_repetition_period = 5;
    sei.message_list.messages.push(SEIRawMessage {
        payload_type: SEI_TYPE_PAN_SCAN_RECT,
        payload_size: 0,
        payload: SeiPayload::PanScanRect(pan),
        extension_data: None,
        extension_bit_length: 0,
    });

    let mut rec = H264RawSEIRecoveryPoint::default();
    rec.recovery_frame_cnt = 7;
    rec.exact_match_flag = 1;
    rec.broken_link_flag = 0;
    rec.changing_slice_group_idc = 2;
    sei.message_list.messages.push(SEIRawMessage {
        payload_type: SEI_TYPE_RECOVERY_POINT,
        payload_size: 0,
        payload: SeiPayload::RecoveryPoint(rec),
        extension_data: None,
        extension_bit_length: 0,
    });

    let mut unit = CodedBitstreamUnit::default();
    unit.nal_unit_type = H264_NAL_SEI;
    unit.content = Some(CbsUnitContent::Sei(Box::new(sei)));
    let mut frag = CodedBitstreamFragment::default();
    frag.units.push(unit);
    h264.write_fragment_data(&mut frag).unwrap();
    let bytes = frag.data.unwrap();

    let mut h2 = CodedBitstreamH264Context::new();
    let mut f2 = CodedBitstreamFragment::default();
    h2.read(&mut f2, &bytes, false).unwrap();
    let sei = match &f2.units[0].content {
        Some(CbsUnitContent::Sei(s)) => s,
        _ => panic!("sei"),
    };
    assert_eq!(sei.message_list.messages.len(), 2);
    match &sei.message_list.messages[0].payload {
        SeiPayload::PanScanRect(p) => {
            assert_eq!(p.pan_scan_rect_id, 1);
            assert_eq!(p.pan_scan_rect_left_offset[0], 1);
            assert_eq!(p.pan_scan_rect_repetition_period, 5);
        }
        _ => panic!("pan"),
    }
    match &sei.message_list.messages[1].payload {
        SeiPayload::RecoveryPoint(p) => {
            assert_eq!(p.recovery_frame_cnt, 7);
            assert_eq!(p.exact_match_flag, 1);
            assert_eq!(p.changing_slice_group_idc, 2);
        }
        _ => panic!("rec"),
    }
}

#[test]
fn write_infer_mismatch_rejected() {
    let data = hex_bytes(ONE_BASELINE);
    let (mut frag, _) = roundtrip(&data);
    if let Some(CbsUnitContent::Sps(sps)) = &mut frag.units[0].content {
        sps.chroma_format_idc = 3;
    }
    let mut h264 = CodedBitstreamH264Context::new();
    let err = h264.write_fragment_data(&mut frag).unwrap_err();
    assert_eq!(err, AVERROR_INVALIDDATA);
}
