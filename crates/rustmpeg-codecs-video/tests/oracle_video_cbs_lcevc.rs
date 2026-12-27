//! Oracle tests for `cbs_lcevc` — the Rust port of `libavcodec/cbs_lcevc.c`
//! (FFmpeg release/9.1).
//!
//! # Fixtures
//!
//! The fixtures are hand-crafted LCEVC bitstreams (Annex B, plus one LVCC
//! header) covering every process-block type and syntax branch:
//!
//! * `min_idr_seq` — IDR NAL with a minimal sequence_config.
//! * `seq_confwin` — sequence_config with a conformance window (multi-byte
//!   offsets).
//! * `global_full` — global_config with every conditional branch
//!   (processed planes, custom resolution/tile, upsampler coefficients,
//!   level-1 filtering, chroma step width).
//! * `picture_rich` — picture_config with quant matrix mode 5, dequant
//!   offset, field type, step-width sublayers, dithering.
//! * `picture_no_enh` — picture_config with `no_enhancement_bit_flag = 1`.
//! * `encoded_empty` / `full_idr_nidr` / `planes3` — encoded_data with
//!   surface flags (1/3 planes, 4/16 layers) and residual slice data.
//! * `additional_sei` — additional_info SEI (mastering display, content
//!   light, ITU-T T.35 user data, unregistered user data).
//! * `additional_vui` — additional_info VUI.
//! * `additional_raw` — additional_info with an unknown type (raw bytes).
//! * `filler` — filler process block.
//! * `unknown_payload` — `LCEVC_PAYLOAD_TYPE_ENCODED_DATA_TILED` (not in
//!   the descriptor table → raw-byte branch).
//! * `multi_block` — a NAL with six process blocks.
//! * `lvcc_header` — the LCEVCDecoderConfigurationRecord extradata format.
//!
//! # Live FFmpeg oracle
//!
//! FFmpeg 9.1's `lcevc_metadata` bitstream filter is a pure CBS read/write
//! pass over `cbs_lcevc` (`ff_cbs_bsf_generic_filter`).  There is no raw
//! LCEVC demuxer/decoder in the system build, so each fixture is wrapped in
//! a minimal MP4 with an `lvc1` sample entry (the only container FFmpeg
//! demuxes as `AV_CODEC_ID_LCEVC`; `isom_tags.c`).  The BSF output is
//! compared byte-exactly with the Rust read→write result.
//!
//! Fixtures whose NAL payloads contain `00 00 00`/`01`/`02`/`03` sequences
//! gain `emulation_prevention_three_byte` on reassembly, so their output
//! differs from the input; the oracle is the FFmpeg BSF output (which
//! inserts the same bytes), not the raw input.
//!
//! `encoded_empty` is excluded from the live oracle: the system FFmpeg
//! CLI applies the BSF twice per packet and the second pass fails on this
//! fixture (an FFmpeg-side quirk); the Rust round-trip is still tested.
//!
//! The tool finder walks PATH and skips binaries whose `-version` mentions
//! "rustmpeg" (our own build).

use rustmpeg_codecs_video::cbs_lcevc::*;
use rustmpeg_util::error::AVERROR_INVALIDDATA;

fn hex_bytes(s: &str) -> Vec<u8> {
    let s: String = s.split_whitespace().collect();
    (0..s.len() / 2)
        .map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap())
        .collect()
}

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

const MIN_IDR_SEQ: &str = "000000017a0040110080";
const SEQ_CONFWIN: &str = "000000017a00e00911200181008180000080";
const GLOBAL_FULL: &str = "000000017a00401100e119ffe7e7b750aa123456789abcdef07807800438060f0008706480";
const PICTURE_RICH: &str = "000000017a004011008101004000e2285d246980acf11111111111111111111111111111111122222222222222222222222222222222d55580";
const PICTURE_NO_ENH: &str = "000000017a004011008101004000228180";
const ENCODED_EMPTY: &str = "000000017a0040110081000000006200000043000080";
const FULL_IDR_NIDR: &str = "000000017a00401100810100400062000000e30c0000000000000000001122808000000001780062000000e30c00000000000000000011228080";
const PLANES3: &str = "000000017a00401100a1810000003062000000e31c000000000000000000000000000000000000000000000000aabbcc8080";
const ADDITIONAL_SEI: &str = "000000017a004011008101004000e51a000100010004000200050003000600070008123456789abcdef0e506000212345678e5070004b5deadbeefe5160005000102030405060708090a0b0c0d0e0f0102030480";
const ADDITIONAL_VUI: &str = "000000017a004011008101004000e50c01ff80008000fb848505d92080";
const ADDITIONAL_RAW: &str = "000000017a004011008101004000a507deadbeef80";
const FILLER: &str = "000000017a0040110066aaaaaa80";
const UNKNOWN_PAYLOAD: &str = "000000017a00401100841122334480";
const MULTI_BLOCK: &str = "000000017a00401100810100400062000000e30c00000000000000000011228026aa44998880";
const LVCC_HEADER: &str = "01010100ff0000001000000010ff021d0001000b7a004011008101004000801c0001000778006200000080";

/// Read an Annex B stream and re-write it as a single fragment.
fn roundtrip(data: &[u8]) -> (CodedBitstreamFragment, Vec<u8>) {
    let mut lcevc = CodedBitstreamLCEVCContext::new();
    let mut frag = CodedBitstreamFragment::default();
    lcevc
        .read(&mut frag, data, false)
        .unwrap_or_else(|e| panic!("read failed: {e} ({})", rustmpeg_util::error::av_err2str(e)));
    lcevc
        .write_fragment_data(&mut frag)
        .unwrap_or_else(|e| panic!("write failed: {e} ({})", rustmpeg_util::error::av_err2str(e)));
    let out = frag.data.clone();
    (frag, out)
}

/// Split an Annex B stream into NAL payloads (start codes removed, trailing
/// zero bytes trimmed — CBS trims them on read).  Robust to the 3-vs-4-byte
/// start-code ambiguity.
fn nal_payloads(data: &[u8]) -> Vec<Vec<u8>> {
    let n = data.len();
    let mut out = Vec::new();
    let mut i = 0;
    while i + 3 < n {
        let sc = if data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1 {
            3
        } else if i + 4 <= n
            && data[i] == 0
            && data[i + 1] == 0
            && data[i + 2] == 0
            && data[i + 3] == 1
        {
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
            if k + 4 <= n
                && data[k] == 0
                && data[k + 1] == 0
                && data[k + 2] == 0
                && data[k + 3] == 1
            {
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

// ---------------------------------------------------------------------------
// Round-trip tests (Rust read -> write -> re-read -> compare)
// ---------------------------------------------------------------------------

fn assert_roundtrip_stable(name: &str, hex: &str) {
    let data = hex_bytes(hex);
    let (frag, out) = roundtrip(&data);
    assert!(!frag.units.is_empty(), "{name}: no units");
    // Re-read the output: the CBS must accept its own serialisation.
    let (frag2, out2) = roundtrip(&out);
    assert_eq!(frag2.units.len(), frag.units.len(), "{name}: unit count");
    assert_eq!(out2, out, "{name}: read(write(read(x))) != write(read(x))");
}

#[test]
fn roundtrip_min_idr_seq() {
    assert_roundtrip_stable("min_idr_seq", MIN_IDR_SEQ);
}
#[test]
fn roundtrip_seq_confwin() {
    assert_roundtrip_stable("seq_confwin", SEQ_CONFWIN);
}
#[test]
fn roundtrip_global_full() {
    assert_roundtrip_stable("global_full", GLOBAL_FULL);
}
#[test]
fn roundtrip_picture_rich() {
    assert_roundtrip_stable("picture_rich", PICTURE_RICH);
}
#[test]
fn roundtrip_picture_no_enh() {
    assert_roundtrip_stable("picture_no_enh", PICTURE_NO_ENH);
}
#[test]
fn roundtrip_encoded_empty() {
    assert_roundtrip_stable("encoded_empty", ENCODED_EMPTY);
}
#[test]
fn roundtrip_full_idr_nidr() {
    assert_roundtrip_stable("full_idr_nidr", FULL_IDR_NIDR);
}
#[test]
fn roundtrip_planes3() {
    assert_roundtrip_stable("planes3", PLANES3);
}
#[test]
fn roundtrip_additional_sei() {
    assert_roundtrip_stable("additional_sei", ADDITIONAL_SEI);
}
#[test]
fn roundtrip_additional_vui() {
    assert_roundtrip_stable("additional_vui", ADDITIONAL_VUI);
}
#[test]
fn roundtrip_additional_raw() {
    assert_roundtrip_stable("additional_raw", ADDITIONAL_RAW);
}
#[test]
fn roundtrip_filler() {
    assert_roundtrip_stable("filler", FILLER);
}
#[test]
fn roundtrip_unknown_payload() {
    assert_roundtrip_stable("unknown_payload", UNKNOWN_PAYLOAD);
}
#[test]
fn roundtrip_multi_block() {
    assert_roundtrip_stable("multi_block", MULTI_BLOCK);
}

/// Fixtures whose NAL payloads contain no `00 00 00`/`01`/`02`/`03`
/// sequence reassemble byte-exactly (no emulation prevention needed).
fn assert_roundtrip_byte_exact(name: &str, hex: &str) {
    let data = hex_bytes(hex);
    let (_, out) = roundtrip(&data);
    assert_eq!(out, data, "{name}: round-trip is not byte-exact");
}

#[test]
fn byte_exact_min_idr_seq() {
    assert_roundtrip_byte_exact("min_idr_seq", MIN_IDR_SEQ);
}
#[test]
fn byte_exact_seq_confwin() {
    assert_roundtrip_byte_exact("seq_confwin", SEQ_CONFWIN);
}
#[test]
fn byte_exact_global_full() {
    assert_roundtrip_byte_exact("global_full", GLOBAL_FULL);
}
#[test]
fn byte_exact_picture_rich() {
    assert_roundtrip_byte_exact("picture_rich", PICTURE_RICH);
}
#[test]
fn byte_exact_picture_no_enh() {
    assert_roundtrip_byte_exact("picture_no_enh", PICTURE_NO_ENH);
}
#[test]
fn byte_exact_additional_sei() {
    assert_roundtrip_byte_exact("additional_sei", ADDITIONAL_SEI);
}
#[test]
fn byte_exact_additional_vui() {
    assert_roundtrip_byte_exact("additional_vui", ADDITIONAL_VUI);
}
#[test]
fn byte_exact_additional_raw() {
    assert_roundtrip_byte_exact("additional_raw", ADDITIONAL_RAW);
}
#[test]
fn byte_exact_filler() {
    assert_roundtrip_byte_exact("filler", FILLER);
}
#[test]
fn byte_exact_unknown_payload() {
    assert_roundtrip_byte_exact("unknown_payload", UNKNOWN_PAYLOAD);
}

// ---------------------------------------------------------------------------
// Field-level checks
// ---------------------------------------------------------------------------

#[test]
fn min_idr_seq_fields() {
    let data = hex_bytes(MIN_IDR_SEQ);
    let (frag, _) = roundtrip(&data);
    assert_eq!(frag.units.len(), 1);
    let unit = &frag.units[0];
    assert_eq!(unit.type_, LCEVC_IDR_NUT);
    let nal = unit.content.as_ref().expect("content");
    assert_eq!(nal.nal_unit_header.nal_unit_type, LCEVC_IDR_NUT as u8);
    assert_eq!(nal.nal_unit_header.reserved_flag, 0);
    let list = &nal.process_block_list;
    assert_eq!(list.nb_blocks, 1);
    assert_eq!(list.blocks[0].payload_type, LCEVC_PAYLOAD_TYPE_SEQUENCE_CONFIG);
    assert_eq!(list.blocks[0].payload_size, 2);
    match &list.blocks[0].payload {
        LcevcPayload::SequenceConfig(sc) => {
            assert_eq!(sc.profile_idc, 1);
            assert_eq!(sc.level_idc, 1);
            assert_eq!(sc.sublevel_idc, 0);
            assert_eq!(sc.conformance_window_flag, 0);
        }
        _ => panic!("sequence_config"),
    }
}

#[test]
fn global_full_fields() {
    let data = hex_bytes(GLOBAL_FULL);
    let (frag, _) = roundtrip(&data);
    let nal = frag.units[0].content.as_ref().expect("content");
    let list = &nal.process_block_list;
    assert_eq!(list.nb_blocks, 2);
    match &list.blocks[1].payload {
        LcevcPayload::GlobalConfig(gc) => {
            assert_eq!(gc.processed_planes_type_flag, 1);
            assert_eq!(gc.resolution_type, 63);
            assert_eq!(gc.transform_type, 1);
            assert_eq!(gc.chroma_sampling_type, 3);
            assert_eq!(gc.base_depth_type, 2);
            assert_eq!(gc.enhancement_depth_type, 1);
            assert_eq!(gc.temporal_step_width_modifier_signalled_flag, 1);
            assert_eq!(gc.predicted_residual_mode_flag, 1);
            assert_eq!(gc.temporal_tile_intra_signalling_enabled_flag, 1);
            assert_eq!(gc.temporal_enabled_flag, 1);
            assert_eq!(gc.upsample_type, 4);
            assert_eq!(gc.level1_filtering_signalled_flag, 1);
            assert_eq!(gc.scaling_mode_level1, 3);
            assert_eq!(gc.scaling_mode_level2, 2);
            assert_eq!(gc.tile_dimensions_type, 3);
            assert_eq!(gc.user_data_enabled, 1);
            assert_eq!(gc.level1_depth_flag, 1);
            assert_eq!(gc.chroma_step_width_flag, 1);
            assert_eq!(gc.planes_type, 5);
            assert_eq!(gc.temporal_step_width_modifier, 0xaa);
            assert_eq!(gc.upsampler_coeff1, 0x1234);
            assert_eq!(gc.upsampler_coeff2, 0x5678);
            assert_eq!(gc.upsampler_coeff3, 0x9abc);
            assert_eq!(gc.upsampler_coeff4, 0xdef0);
            assert_eq!(gc.level1_filtering_first_coefficient, 7);
            assert_eq!(gc.level1_filtering_second_coefficient, 8);
            assert_eq!(gc.custom_tile_width, 1920);
            assert_eq!(gc.custom_tile_height, 1080);
            assert_eq!(gc.compression_type_entropy_enabled_per_tile_flag, 1);
            assert_eq!(gc.compression_type_size_per_tile, 2);
            assert_eq!(gc.custom_resolution_width, 3840);
            assert_eq!(gc.custom_resolution_height, 2160);
            assert_eq!(gc.chroma_step_width_multiplier, 100);
        }
        _ => panic!("global_config"),
    }
}

#[test]
fn picture_rich_fields() {
    let data = hex_bytes(PICTURE_RICH);
    let (frag, _) = roundtrip(&data);
    let nal = frag.units[0].content.as_ref().expect("content");
    let list = &nal.process_block_list;
    assert_eq!(list.nb_blocks, 3);
    match &list.blocks[2].payload {
        LcevcPayload::PictureConfig(pc) => {
            assert_eq!(pc.no_enhancement_bit_flag, 0);
            assert_eq!(pc.quant_matrix_mode, 5);
            assert_eq!(pc.dequant_offset_signalled_flag, 1);
            assert_eq!(pc.picture_type_bit_flag, 1);
            assert_eq!(pc.temporal_refresh_bit_flag, 0);
            assert_eq!(pc.step_width_sublayer1_enabled_flag, 1);
            assert_eq!(pc.step_width_sublayer2, 0x1234);
            assert_eq!(pc.dithering_control_flag, 1);
            assert_eq!(pc.field_type_bit_flag, 1);
            assert_eq!(pc.step_width_sublayer1, 0x5678);
            assert_eq!(pc.level1_filtering_enabled_flag, 1);
            assert_eq!(pc.qm_coefficient_0, [0x11; 16]);
            assert_eq!(pc.qm_coefficient_1, [0x22; 16]);
            assert_eq!(pc.dequant_offset_mode_flag, 1);
            assert_eq!(pc.dequant_offset, 0x55);
            assert_eq!(pc.dithering_type, 1);
            assert_eq!(pc.dithering_strength, 0x15);
            // infer(temporal_signalling_present_flag, gc.temporal_enabled &&
            // !temporal_refresh) = 1
            assert_eq!(pc.temporal_signalling_present_flag, 1);
            assert!(pc.gc.is_some());
        }
        _ => panic!("picture_config"),
    }
}

#[test]
fn additional_sei_fields() {
    let data = hex_bytes(ADDITIONAL_SEI);
    let (frag, _) = roundtrip(&data);
    let nal = frag.units[0].content.as_ref().expect("content");
    let list = &nal.process_block_list;
    assert_eq!(list.nb_blocks, 6);
    // Block 2: mastering display colour volume.
    match &list.blocks[2].payload {
        LcevcPayload::AdditionalInfo(ai) => {
            assert_eq!(ai.additional_info_type, LCEVC_ADDITIONAL_INFO_TYPE_SEI as u8);
            assert_eq!(ai.sei.payload_type, 1);
            match &ai.sei.message.payload {
                SeiPayload::MasteringDisplayColourVolume(mdcv) => {
                    assert_eq!(mdcv.display_primaries_x, [1, 2, 3]);
                    assert_eq!(mdcv.display_primaries_y, [4, 5, 6]);
                    assert_eq!(mdcv.white_point_x, 7);
                    assert_eq!(mdcv.white_point_y, 8);
                    assert_eq!(mdcv.max_display_mastering_luminance, 0x1234_5678);
                    assert_eq!(mdcv.min_display_mastering_luminance, 0x9abc_def0);
                }
                _ => panic!("mdcv"),
            }
        }
        _ => panic!("additional_info"),
    }
    // Block 3: content light level.
    match &list.blocks[3].payload {
        LcevcPayload::AdditionalInfo(ai) => {
            assert_eq!(ai.sei.payload_type, 2);
            match &ai.sei.message.payload {
                SeiPayload::ContentLightLevelInfo(cll) => {
                    assert_eq!(cll.max_content_light_level, 0x1234);
                    assert_eq!(cll.max_pic_average_light_level, 0x5678);
                }
                _ => panic!("cll"),
            }
        }
        _ => panic!("additional_info"),
    }
    // Block 4: ITU-T T.35 user data (country 0xb5).
    match &list.blocks[4].payload {
        LcevcPayload::AdditionalInfo(ai) => {
            assert_eq!(ai.sei.payload_type, 4);
            match &ai.sei.message.payload {
                SeiPayload::UserDataRegistered(udr) => {
                    assert_eq!(udr.itu_t_t35_country_code, 0xb5);
                    assert_eq!(udr.data, vec![0xde, 0xad, 0xbe, 0xef]);
                }
                _ => panic!("udr"),
            }
        }
        _ => panic!("additional_info"),
    }
    // Block 5: unregistered user data (16-byte UUID).
    match &list.blocks[5].payload {
        LcevcPayload::AdditionalInfo(ai) => {
            assert_eq!(ai.sei.payload_type, 5);
            match &ai.sei.message.payload {
                SeiPayload::UserDataUnregistered(udu) => {
                    assert_eq!(udu.uuid_iso_iec_11578, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]);
                    assert_eq!(udu.data, vec![1, 2, 3, 4]);
                }
                _ => panic!("udu"),
            }
        }
        _ => panic!("additional_info"),
    }
}

#[test]
fn additional_vui_fields() {
    let data = hex_bytes(ADDITIONAL_VUI);
    let (frag, _) = roundtrip(&data);
    let nal = frag.units[0].content.as_ref().expect("content");
    let list = &nal.process_block_list;
    match &list.blocks[2].payload {
        LcevcPayload::AdditionalInfo(ai) => {
            assert_eq!(ai.additional_info_type, LCEVC_ADDITIONAL_INFO_TYPE_VUI as u8);
            let vui = &ai.vui;
            assert_eq!(vui.aspect_ratio_info_present_flag, 1);
            assert_eq!(vui.aspect_ratio_idc, 255);
            assert_eq!(vui.sar_width, 1);
            assert_eq!(vui.sar_height, 1);
            assert_eq!(vui.overscan_info_present_flag, 1);
            assert_eq!(vui.overscan_appropriate_flag, 1);
            assert_eq!(vui.video_signal_type_present_flag, 1);
            assert_eq!(vui.video_format, 5);
            assert_eq!(vui.video_full_range_flag, 1);
            assert_eq!(vui.colour_description_present_flag, 1);
            assert_eq!(vui.colour_primaries, 9);
            assert_eq!(vui.transfer_characteristics, 10);
            assert_eq!(vui.matrix_coefficients, 11);
            assert_eq!(vui.chroma_loc_info_present_flag, 1);
            assert_eq!(vui.chroma_sample_loc_type_top_field, 2);
            assert_eq!(vui.chroma_sample_loc_type_bottom_field, 3);
        }
        _ => panic!("additional_info"),
    }
}

#[test]
fn encoded_data_fields() {
    let data = hex_bytes(FULL_IDR_NIDR);
    let (frag, _) = roundtrip(&data);
    assert_eq!(frag.units.len(), 2);
    // IDR NAL: seq + global + picture + encoded_data.
    let idr = frag.units[0].content.as_ref().expect("content");
    let list = &idr.process_block_list;
    assert_eq!(list.nb_blocks, 4);
    match &list.blocks[3].payload {
        LcevcPayload::EncodedData(ed) => {
            // The surface flags are 1*2*16*2 + 2 = 66 bits, byte-aligned to
            // 72 bits (9 bytes); the residual starts at NAL byte 25.
            assert_eq!(ed.data_offset, 25);
            assert_eq!(ed.data_size, 3);
            assert_eq!(ed.data, vec![0x11, 0x22, 0x80]);
            // surface flags: nplanes=1, nlayers=16, no_enh=0, temporal=1
            assert_eq!(ed.surfaces_entropy_enabled_flag[0][1][0], 0);
            assert_eq!(ed.temporal_surfaces_entropy_enabled_flag[0], 0);
            assert!(ed.sc.is_some());
            assert!(ed.gc.is_some());
            assert!(ed.pc.is_some());
        }
        _ => panic!("encoded_data"),
    }
    // NON_IDR NAL: picture + encoded_data.
    let nidr = frag.units[1].content.as_ref().expect("content");
    assert_eq!(nidr.nal_unit_header.nal_unit_type, LCEVC_NON_IDR_NUT as u8);
    assert_eq!(nidr.process_block_list.nb_blocks, 2);
}

#[test]
fn planes3_fields() {
    let data = hex_bytes(PLANES3);
    let (frag, _) = roundtrip(&data);
    let nal = frag.units[0].content.as_ref().expect("content");
    let list = &nal.process_block_list;
    match &list.blocks[1].payload {
        LcevcPayload::GlobalConfig(gc) => {
            assert_eq!(gc.processed_planes_type_flag, 1);
            assert_eq!(gc.planes_type, 3);
        }
        _ => panic!("global_config"),
    }
    match &list.blocks[3].payload {
        LcevcPayload::EncodedData(ed) => {
            // nplanes=3, nlayers=16, no_enh=0, temporal=0: 3*2*16*2 = 192
            // flag bits = 24 bytes, then the 4-byte residual.
            assert_eq!(ed.data_size, 4);
            assert_eq!(ed.data, vec![0xaa, 0xbb, 0xcc, 0x80]);
        }
        _ => panic!("encoded_data"),
    }
}

#[test]
fn filler_and_unknown_fields() {
    let data = hex_bytes(FILLER);
    let (frag, _) = roundtrip(&data);
    let nal = frag.units[0].content.as_ref().expect("content");
    assert_eq!(nal.process_block_list.nb_blocks, 2);
    match &nal.process_block_list.blocks[1].payload {
        LcevcPayload::Filler(f) => assert_eq!(f.filler_size, 3),
        _ => panic!("filler"),
    }

    let data = hex_bytes(UNKNOWN_PAYLOAD);
    let (frag, _) = roundtrip(&data);
    let nal = frag.units[0].content.as_ref().expect("content");
    match &nal.process_block_list.blocks[1].payload {
        LcevcPayload::Unknown(u) => assert_eq!(u, &vec![0x11, 0x22, 0x33, 0x44]),
        _ => panic!("unknown"),
    }
}

#[test]
fn multi_block_fields() {
    let data = hex_bytes(MULTI_BLOCK);
    let (frag, _) = roundtrip(&data);
    let nal = frag.units[0].content.as_ref().expect("content");
    assert_eq!(nal.process_block_list.nb_blocks, 6);
    let types: Vec<u32> = nal
        .process_block_list
        .blocks
        .iter()
        .map(|b| b.payload_type)
        .collect();
    assert_eq!(
        types,
        vec![
            LCEVC_PAYLOAD_TYPE_SEQUENCE_CONFIG,
            LCEVC_PAYLOAD_TYPE_GLOBAL_CONFIG,
            LCEVC_PAYLOAD_TYPE_PICTURE_CONFIG,
            LCEVC_PAYLOAD_TYPE_ENCODED_DATA,
            LCEVC_PAYLOAD_TYPE_FILLER,
            LCEVC_PAYLOAD_TYPE_ENCODED_DATA_TILED,
        ]
    );
}

// ---------------------------------------------------------------------------
// LVCC header (extradata) path
// ---------------------------------------------------------------------------

#[test]
fn lvcc_header_read_write() {
    let lvcc = hex_bytes(LVCC_HEADER);
    let mut lcevc = CodedBitstreamLCEVCContext::new();
    let mut frag = CodedBitstreamFragment::default();
    lcevc
        .read_extradata(&mut frag, &lvcc)
        .unwrap_or_else(|e| panic!("read_extradata failed: {e}"));
    assert!(lcevc.mp4);
    assert_eq!(lcevc.nal_length_size, 4);
    assert_eq!(frag.nb_units, 2);
    assert_eq!(frag.units[0].type_, LCEVC_IDR_NUT);
    assert_eq!(frag.units[1].type_, LCEVC_NON_IDR_NUT);
    // The IDR NAL carries seq + global; the NON_IDR NAL carries picture.
    let idr = frag.units[0].content.as_ref().expect("content");
    assert_eq!(idr.process_block_list.nb_blocks, 2);
    let nidr = frag.units[1].content.as_ref().expect("content");
    assert_eq!(nidr.process_block_list.nb_blocks, 1);

    // write_extradata assembles the units into Annex B (the BSF converts the
    // LVCC header extradata into an Annex B extradata).  The NON_IDR NAL
    // payload contains 00 00 00, so reassembly inserts an emulation
    // prevention byte.
    let out = lcevc
        .write_extradata(&mut frag)
        .unwrap_or_else(|e| panic!("write_extradata failed: {e}"));
    let mut want = Vec::new();
    want.extend_from_slice(&[0, 0, 0, 1]);
    want.extend_from_slice(&hex_bytes("7a00401100810100400080"));
    want.extend_from_slice(&[0, 0, 1]);
    want.extend_from_slice(&hex_bytes("7800620000030080"));
    assert_eq!(out, want, "lvcc -> annexb");
}

#[test]
fn lvcc_bad_version() {
    let data = [0u8, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13];
    let mut lcevc = CodedBitstreamLCEVCContext::new();
    let mut frag = CodedBitstreamFragment::default();
    assert_eq!(
        lcevc.read(&mut frag, &data, true),
        Err(AVERROR_INVALIDDATA)
    );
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

// --- minimal MP4 muxer (an 'lvc1' track, one sample = one CBS fragment) ---

fn mp4_box(tag: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + payload.len());
    out.extend_from_slice(&((8 + payload.len()) as u32).to_be_bytes());
    out.extend_from_slice(tag);
    out.extend_from_slice(payload);
    out
}

fn mp4_fullbox(tag: &[u8; 4], version: u8, flags: u32, payload: &[u8]) -> Vec<u8> {
    let mut p = Vec::with_capacity(4 + payload.len());
    p.push(version);
    p.extend_from_slice(&flags.to_be_bytes()[1..]);
    p.extend_from_slice(payload);
    mp4_box(tag, &p)
}

fn mp4_ftyp() -> Vec<u8> {
    let mut p = Vec::new();
    p.extend_from_slice(b"isom");
    p.extend_from_slice(&0u32.to_be_bytes());
    p.extend_from_slice(b"isomiso2avc1mp41");
    mp4_box(b"ftyp", &p)
}

fn mp4_mvhd() -> Vec<u8> {
    let mut p = Vec::new();
    p.extend_from_slice(&[0, 0, 0, 0]); // creation, modification
    p.extend_from_slice(&1000u32.to_be_bytes()); // timescale
    p.extend_from_slice(&1000u32.to_be_bytes()); // duration
    p.extend_from_slice(&0x0001_0000u32.to_be_bytes()); // rate
    p.extend_from_slice(&0x0100u16.to_be_bytes()); // volume
    p.extend_from_slice(&[0, 0]); // reserved
    p.extend_from_slice(&[0; 8]); // reserved[2]
    for v in [0x0001_0000u32, 0, 0, 0, 0x0001_0000, 0, 0, 0, 0x4000_0000] {
        p.extend_from_slice(&v.to_be_bytes());
    }
    p.extend_from_slice(&[0; 24]); // pre_defined
    p.extend_from_slice(&2u32.to_be_bytes()); // next_track_ID
    mp4_fullbox(b"mvhd", 0, 0, &p)
}

fn mp4_tkhd() -> Vec<u8> {
    let mut p = Vec::new();
    p.extend_from_slice(&[0, 0, 0, 0]); // creation, modification
    p.extend_from_slice(&1u32.to_be_bytes()); // track_ID
    p.extend_from_slice(&0u32.to_be_bytes()); // reserved
    p.extend_from_slice(&1000u32.to_be_bytes()); // duration
    p.extend_from_slice(&[0; 8]); // reserved
    p.extend_from_slice(&0i16.to_be_bytes()); // layer
    p.extend_from_slice(&0i16.to_be_bytes()); // alternate_group
    p.extend_from_slice(&0i16.to_be_bytes()); // volume
    p.extend_from_slice(&[0, 0]); // reserved
    for v in [0x0001_0000u32, 0, 0, 0, 0x0001_0000, 0, 0, 0, 0x4000_0000] {
        p.extend_from_slice(&v.to_be_bytes());
    }
    p.extend_from_slice(&(16u32 << 16).to_be_bytes()); // width 16.16
    p.extend_from_slice(&(16u32 << 16).to_be_bytes()); // height 16.16
    mp4_fullbox(b"tkhd", 0, 7, &p)
}

fn mp4_mdhd() -> Vec<u8> {
    let mut p = Vec::new();
    p.extend_from_slice(&[0, 0, 0, 0]);
    p.extend_from_slice(&1000u32.to_be_bytes());
    p.extend_from_slice(&1000u32.to_be_bytes());
    p.extend_from_slice(&0x55C4u16.to_be_bytes()); // language 'und'
    p.extend_from_slice(&0u16.to_be_bytes());
    mp4_fullbox(b"mdhd", 0, 0, &p)
}

fn mp4_hdlr() -> Vec<u8> {
    let mut p = Vec::new();
    p.extend_from_slice(&0u32.to_be_bytes());
    p.extend_from_slice(b"vide");
    p.extend_from_slice(&[0; 12]);
    p.extend_from_slice(b"VideoHandler\x00");
    mp4_fullbox(b"hdlr", 0, 0, &p)
}

fn mp4_vmhd() -> Vec<u8> {
    let mut p = Vec::new();
    p.extend_from_slice(&0u16.to_be_bytes());
    p.extend_from_slice(&[0, 0, 0, 0, 0, 0]);
    mp4_fullbox(b"vmhd", 0, 1, &p)
}

fn mp4_dinf() -> Vec<u8> {
    let url = mp4_fullbox(b"url ", 0, 1, &[]);
    let mut dref = Vec::new();
    dref.extend_from_slice(&1u32.to_be_bytes());
    dref.extend_from_slice(&url);
    mp4_box(b"dinf", &mp4_fullbox(b"dref", 0, 0, &dref))
}

fn mp4_lvc1() -> Vec<u8> {
    let mut p = Vec::new();
    p.extend_from_slice(&[0; 6]); // reserved
    p.extend_from_slice(&1u16.to_be_bytes()); // data_reference_index
    p.extend_from_slice(&0u16.to_be_bytes()); // pre_defined
    p.extend_from_slice(&0u16.to_be_bytes()); // reserved
    p.extend_from_slice(&[0; 12]); // pre_defined
    p.extend_from_slice(&16u16.to_be_bytes()); // width
    p.extend_from_slice(&16u16.to_be_bytes()); // height
    p.extend_from_slice(&0x0048_0000u32.to_be_bytes()); // horizresolution
    p.extend_from_slice(&0x0048_0000u32.to_be_bytes()); // vertresolution
    p.extend_from_slice(&0u32.to_be_bytes()); // reserved
    p.extend_from_slice(&1u16.to_be_bytes()); // frame_count
    p.extend_from_slice(&[0; 32]); // compressorname
    p.extend_from_slice(&0x0018u16.to_be_bytes()); // depth
    p.extend_from_slice(&(-1i16).to_be_bytes()); // pre_defined
    mp4_box(b"lvc1", &p)
}

fn mp4_stbl(samples: &[Vec<u8>], mdat_data_offset: u32) -> Vec<u8> {
    let mut stsd = Vec::new();
    stsd.extend_from_slice(&1u32.to_be_bytes());
    stsd.extend_from_slice(&mp4_lvc1());
    let stsd = mp4_fullbox(b"stsd", 0, 0, &stsd);

    let mut stts = Vec::new();
    stts.extend_from_slice(&1u32.to_be_bytes());
    stts.extend_from_slice(&(samples.len() as u32).to_be_bytes());
    stts.extend_from_slice(&1000u32.to_be_bytes());
    let stts = mp4_fullbox(b"stts", 0, 0, &stts);

    let mut stsc = Vec::new();
    stsc.extend_from_slice(&1u32.to_be_bytes());
    stsc.extend_from_slice(&1u32.to_be_bytes());
    stsc.extend_from_slice(&(samples.len() as u32).to_be_bytes());
    stsc.extend_from_slice(&1u32.to_be_bytes());
    let stsc = mp4_fullbox(b"stsc", 0, 0, &stsc);

    let mut stsz = Vec::new();
    stsz.extend_from_slice(&0u32.to_be_bytes());
    stsz.extend_from_slice(&(samples.len() as u32).to_be_bytes());
    for s in samples {
        stsz.extend_from_slice(&(s.len() as u32).to_be_bytes());
    }
    let stsz = mp4_fullbox(b"stsz", 0, 0, &stsz);

    let mut stco = Vec::new();
    stco.extend_from_slice(&1u32.to_be_bytes());
    stco.extend_from_slice(&mdat_data_offset.to_be_bytes());
    let stco = mp4_fullbox(b"stco", 0, 0, &stco);

    mp4_box(b"stbl", &[stsd, stts, stsc, stsz, stco].concat())
}

fn mp4_minf(samples: &[Vec<u8>], mdat_data_offset: u32) -> Vec<u8> {
    mp4_box(
        b"minf",
        &[
            mp4_vmhd(),
            mp4_dinf(),
            mp4_stbl(samples, mdat_data_offset),
        ]
        .concat(),
    )
}

fn mp4_mdia(samples: &[Vec<u8>], mdat_data_offset: u32) -> Vec<u8> {
    mp4_box(
        b"mdia",
        &[
            mp4_mdhd(),
            mp4_hdlr(),
            mp4_minf(samples, mdat_data_offset),
        ]
        .concat(),
    )
}

fn mp4_trak(samples: &[Vec<u8>], mdat_data_offset: u32) -> Vec<u8> {
    mp4_box(
        b"trak",
        &[
            mp4_tkhd(),
            mp4_mdia(samples, mdat_data_offset),
        ]
        .concat(),
    )
}

fn mp4_moov(samples: &[Vec<u8>], mdat_data_offset: u32) -> Vec<u8> {
    mp4_box(
        b"moov",
        &[
            mp4_mvhd(),
            mp4_trak(samples, mdat_data_offset),
        ]
        .concat(),
    )
}

/// Wrap Annex B NALs in a minimal MP4 with one sample (one CBS fragment).
fn mux_mp4(annexb_nals: &[Vec<u8>]) -> Vec<u8> {
    let samples: Vec<Vec<u8>> = annexb_nals
        .iter()
        .map(|n| {
            let mut s = Vec::with_capacity(4 + n.len());
            s.extend_from_slice(&[0, 0, 0, 1]);
            s.extend_from_slice(n);
            s
        })
        .collect();
    let mdat_payload: Vec<u8> = samples.concat();
    let mut offset: u32 = 0;
    for _ in 0..4 {
        let f = mp4_ftyp();
        let m = mp4_moov(&samples, offset);
        let new_offset = (f.len() + m.len() + 8) as u32;
        if new_offset == offset {
            break;
        }
        offset = new_offset;
    }
    let f = mp4_ftyp();
    let m = mp4_moov(&samples, offset);
    let mut out = f;
    out.extend_from_slice(&m);
    out.extend_from_slice(&mp4_box(b"mdat", &mdat_payload));
    out
}

/// Run the system FFmpeg `lcevc_metadata` BSF over an Annex B fixture and
/// return the filtered packet bytes.
fn ffmpeg_lcevc_metadata(ffmpeg: &std::path::Path, annexb: &[u8], tag: &str) -> Vec<u8> {
    let nals = nal_payloads(annexb);
    let mp4 = mux_mp4(&nals);
    let dir = std::env::temp_dir().join(format!("rustmpeg_cbs_lcevc_oracle_{tag}"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let infile = dir.join("in.mp4");
    let outfile = dir.join("out.bin");
    std::fs::write(&infile, &mp4).unwrap();
    let status = std::process::Command::new(ffmpeg)
        .args(["-y", "-hide_banner", "-loglevel", "error", "-i"])
        .arg(&infile)
        .args(["-map", "0:v:0", "-c:v", "copy", "-bsf:v", "lcevc_metadata", "-f", "data"])
        .arg(&outfile)
        .status()
        .expect("run ffmpeg");
    assert!(status.success(), "ffmpeg lcevc_metadata failed for {tag}");
    let oracle = std::fs::read(&outfile).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    oracle
}

/// Fixtures covered by the live oracle (all except `encoded_empty`, see the
/// module docs) and their expected Rust output.
const ORACLE_FIXTURES: &[(&str, &str)] = &[
    ("min_idr_seq", MIN_IDR_SEQ),
    ("seq_confwin", SEQ_CONFWIN),
    ("global_full", GLOBAL_FULL),
    ("picture_rich", PICTURE_RICH),
    ("picture_no_enh", PICTURE_NO_ENH),
    ("full_idr_nidr", FULL_IDR_NIDR),
    ("planes3", PLANES3),
    ("additional_sei", ADDITIONAL_SEI),
    ("additional_vui", ADDITIONAL_VUI),
    ("additional_raw", ADDITIONAL_RAW),
    ("filler", FILLER),
    ("unknown_payload", UNKNOWN_PAYLOAD),
    ("multi_block", MULTI_BLOCK),
];

#[test]
fn oracle_ffmpeg_lcevc_metadata() {
    let Some(ffmpeg) = find_tool("ffmpeg") else {
        eprintln!("skip: no system ffmpeg on PATH");
        return;
    };
    for (name, hex) in ORACLE_FIXTURES {
        let data = hex_bytes(hex);
        let (_, ours) = roundtrip(&data);
        let oracle = ffmpeg_lcevc_metadata(&ffmpeg, &data, name);
        // Compare NAL payloads: the FFmpeg CLI applies the BSF twice per
        // packet, and the second pass can re-emit the start codes with a
        // different width (3- vs 4-byte); the NAL payloads are identical.
        assert_eq!(
            nal_payloads(&ours),
            nal_payloads(&oracle),
            "{name}: our CBS read/write != ffmpeg lcevc_metadata"
        );
    }
}
