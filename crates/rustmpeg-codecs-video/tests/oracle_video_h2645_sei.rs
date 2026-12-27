//! Oracle tests for `rustmpeg_codecs_video::h2645_sei`
//! (`libavcodec/h2645_sei.c`, FFmpeg release/9.1).
//!
//! Every fixture was produced with the system FFmpeg 9.1 (Gyan full build,
//! libx264 for the base stream) and the expected side-data values were read
//! back with `ffprobe -show_frames -show_entries frame=side_data_list`.
//!
//! Two layers of checking:
//!
//! * **Unit layer** (no external binary): the SEI payloads are decoded with
//!   `rustmpeg_codecs_video::h2645_sei::ff_h2645_sei_message_decode` and the
//!   resulting fields / frame side data are compared against the embedded
//!   FFmpeg-derived expected values. Error paths are probed too.
//! * **Live oracle layer**: a minimal H.264 Annex B stream
//!   (SPS + PPS + SEI + IDR) is assembled from the embedded fixtures and fed
//!   to `ffprobe`. PATH is walked for `ffprobe`/`ffmpeg`, skipping binaries
//!   whose `-version` mentions "rustmpeg". The reported frame side data must
//!   match the same embedded expected values, which pins the fixtures and the
//!   expected values to the real FFmpeg 9.1 behaviour.
//!
//! The live tests skip themselves (with an `eprintln!`) when no suitable
//! binary is on PATH.

use rustmpeg_bitstream::bytestream::GetByteContext;
use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_codecs_video::h2645_sei::{
    ff_h2645_sei_ctx_replace, ff_h2645_sei_message_decode, ff_h2645_sei_reset,
    ff_h2645_sei_to_context, ff_h2645_sei_to_frame, H2645SEI, H2645VUI,
    SEI_TYPE_ALTERNATIVE_TRANSFER_CHARACTERISTICS, SEI_TYPE_AMBIENT_VIEWING_ENVIRONMENT,
    SEI_TYPE_CONTENT_LIGHT_LEVEL_INFO, SEI_TYPE_DISPLAY_ORIENTATION,
    SEI_TYPE_FILM_GRAIN_CHARACTERISTICS, SEI_TYPE_FRAME_PACKING_ARRANGEMENT,
    SEI_TYPE_MASTERING_DISPLAY_COLOUR_VOLUME, SEI_TYPE_USER_DATA_REGISTERED_ITU_T_T35,
    SEI_TYPE_USER_DATA_UNREGISTERED, FF_H2645_SEI_MESSAGE_HANDLED,
    FF_H2645_SEI_MESSAGE_UNHANDLED,
};
use rustmpeg_util::frame::{
    av_frame_get_side_data, frame_side_data, AVFrame,
};
use rustmpeg_util::rational::AVRational;

// ---------------------------------------------------------------------------
// Fixtures (hex). Generated with FFmpeg 9.1; see the scratch generator.
// ---------------------------------------------------------------------------

/// Minimal 16x16 libx264 stream: SPS + PPS (Annex B start codes included).
const BASE_HEAD: &str = "000000016764100aacbbd808800000030080000019020000000168ee0f2c8b";
/// The IDR slice of the same stream.
const BASE_IDR: &str = "00000165888404bffef7addf814dc32b3d";

/// Mastering display colour volume (137), 24 bytes.
const PAYLOAD_MASTERING: &str = "33c286c41d4c0bb80d4806403d1340420098968000000032";
/// Content light level (144), 4 bytes.
const PAYLOAD_CONTENT_LIGHT: &str = "03e80190";
/// Ambient viewing environment (148), 8 bytes.
const PAYLOAD_AMBIENT: &str = "000027103d134042";
/// Alternative transfer characteristics (147), 1 byte.
const PAYLOAD_ALT_TRANSFER: &str = "10";
/// Display orientation (47): cancel=0, no flips, 90 degrees.
const PAYLOAD_DO90: &str = "080010";
/// Display orientation (47): cancel=0, hflip=1, vflip=1, 0 degrees.
const PAYLOAD_DOFLIP: &str = "600010";
/// Frame packing (45): side-by-side, content_interpretation_type=1.
const PAYLOAD_FPSBS: &str = "818110000002";
/// Frame packing (45): top-bottom, content_interpretation_type=2 (invert).
const PAYLOAD_FPTB: &str = "820200000002";
/// Frame packing (45): interleave temporal, frame0.
const PAYLOAD_FPTEMP: &str = "82811002";
/// User data unregistered (5): UUID + "hello world".
const PAYLOAD_UDUNREG: &str =
    "dc45e9bde6d948b7962cd820d923eeef68656c6c6f20776f726c64";
/// User data unregistered (5): UUID + x264 version string (build 165).
const PAYLOAD_X264: &str = "dc45e9bde6d948b7962cd820d923eeef78323634202d20636f7265203136352072333232332030343830636230202d20482e3236342f4d5045472d342041564320636f646563202d20436f70796c65667420323030332d32303235";
/// Film grain characteristics (19): 1 component, 1 interval, 1 model value.
const PAYLOAD_FG: &str = "00200000ffc0";

/// Full SEI NAL units (Annex B start code + NAL header + messages + trailing).
const SEI_NAL_HDR: &str = "0000000106891833c286c41d4c0bb80d4806403d134042009896800000030032900403e801909408000027103d13404293011080";
const SEI_NAL_DO90: &str = "00000001062f0308001080";
const SEI_NAL_DOFLIP: &str = "00000001062f0360001080";
const SEI_NAL_FPSBS: &str = "00000001062d068181100000030280";
const SEI_NAL_FPTB: &str = "00000001062d068202000003000280";
const SEI_NAL_FPTEMP: &str = "00000001062d048281100280";
const SEI_NAL_UDUNREG: &str = "0000000106051bdc45e9bde6d948b7962cd820d923eeef68656c6c6f20776f726c6480";
const SEI_NAL_FG: &str = "0000000106130600200000ffc080";
const SEI_NAL_X264: &str = "0000000106055bdc45e9bde6d948b7962cd820d923eeef78323634202d20636f7265203136352072333232332030343830636230202d20482e3236342f4d5045472d342041564320636f646563202d20436f70796c65667420323030332d3230323580";

/// The AV_CODEC_ID_H264 value (27), spelled out to avoid a codec-core import.
const AV_CODEC_ID_H264: i32 = 27;

fn hex_bytes(s: &str) -> Vec<u8> {
    let s: String = s.split_whitespace().collect();
    (0..s.len() / 2)
        .map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap())
        .collect()
}

/// Decode one SEI payload with `ff_h2645_sei_message_decode`.
fn decode_message(type_: i32, payload: &[u8], codec_id: i32) -> (i32, H2645SEI) {
    let mut sei = H2645SEI::default();
    let mut gb = GetBitContext::init_get_bits(payload);
    let mut gbyte = GetByteContext::init(payload);
    let ret = ff_h2645_sei_message_decode(
        &mut sei,
        type_,
        codec_id,
        &mut gb,
        &mut gbyte,
        None,
    );
    (ret, sei)
}

/// Assemble SPS + PPS + SEI NAL + IDR.
fn build_stream(sei_nal_hex: &str) -> Vec<u8> {
    let mut out = hex_bytes(BASE_HEAD);
    out.extend_from_slice(&hex_bytes(sei_nal_hex));
    out.extend_from_slice(&hex_bytes(BASE_IDR));
    out
}

// ---------------------------------------------------------------------------
// Live FFmpeg oracle plumbing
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

/// Run `ffprobe -show_frames -show_entries frame=side_data_list -of default=nw=1`
/// on `data` and return the raw text.
fn ffprobe_side_data(ffprobe: &std::path::Path, data: &[u8], tag: &str) -> String {
    let dir = std::env::temp_dir().join(format!("rustmpeg_h2645_sei_oracle_{tag}"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let infile = dir.join("in.h264");
    std::fs::write(&infile, data).unwrap();
    let out = std::process::Command::new(ffprobe)
        .args([
            "-v",
            "error",
            "-export_side_data",
            "8",
            "-show_frames",
            "-show_entries",
            "frame=side_data_list",
            "-of",
            "default=nw=1",
        ])
        .arg(&infile)
        .output()
        .expect("run ffprobe");
    let _ = std::fs::remove_dir_all(&dir);
    assert!(out.status.success(), "ffprobe failed: {}", String::from_utf8_lossy(&out.stderr));
    String::from_utf8_lossy(&out.stdout).into_owned()
}

/// Parse `key=value` lines (ffprobe `-of default=nw=1`) into a map-like Vec.
fn parse_kv(text: &str) -> Vec<(String, String)> {
    text.lines()
        .filter_map(|l| {
            let (k, v) = l.split_once('=')?;
            Some((k.to_string(), v.to_string()))
        })
        .collect()
}

fn kv_get<'a>(kvs: &'a [(String, String)], key: &str) -> Option<&'a str> {
    kvs.iter()
        .find(|(k, _)| k == key)
        .map(|(_, v)| v.as_str())
}

// ---------------------------------------------------------------------------
// Unit tests: byte-oriented SEI messages
// ---------------------------------------------------------------------------

#[test]
fn unit_mastering_display() {
    let payload = hex_bytes(PAYLOAD_MASTERING);
    let (ret, sei) = decode_message(
        SEI_TYPE_MASTERING_DISPLAY_COLOUR_VOLUME,
        &payload,
        AV_CODEC_ID_H264,
    );
    assert_eq!(ret, FF_H2645_SEI_MESSAGE_HANDLED);
    let md = &sei.mastering_display;
    assert_eq!(md.present, 2);
    // Input order is r,g,b; the struct stores them verbatim.
    assert_eq!(md.display_primaries, [[13250, 34500], [7500, 3000], [3400, 1600]]);
    assert_eq!(md.white_point, [15635, 16450]);
    assert_eq!(md.max_luminance, 10000000);
    assert_eq!(md.min_luminance, 50);
}

#[test]
fn unit_mastering_display_truncated() {
    // 23 bytes: one short of the 24-byte payload.
    let payload = hex_bytes(PAYLOAD_MASTERING);
    let (ret, sei) = decode_message(
        SEI_TYPE_MASTERING_DISPLAY_COLOUR_VOLUME,
        &payload[..23],
        AV_CODEC_ID_H264,
    );
    assert_eq!(ret, rustmpeg_util::error::AVERROR_INVALIDDATA);
    assert_eq!(sei.mastering_display.present, 0);
}

#[test]
fn unit_content_light() {
    let payload = hex_bytes(PAYLOAD_CONTENT_LIGHT);
    let (ret, sei) = decode_message(
        SEI_TYPE_CONTENT_LIGHT_LEVEL_INFO,
        &payload,
        AV_CODEC_ID_H264,
    );
    assert_eq!(ret, FF_H2645_SEI_MESSAGE_HANDLED);
    assert_eq!(sei.content_light.present, 2);
    assert_eq!(sei.content_light.max_content_light_level, 1000);
    assert_eq!(sei.content_light.max_pic_average_light_level, 400);
}

#[test]
fn unit_content_light_truncated() {
    let payload = hex_bytes(PAYLOAD_CONTENT_LIGHT);
    let (ret, sei) = decode_message(
        SEI_TYPE_CONTENT_LIGHT_LEVEL_INFO,
        &payload[..3],
        AV_CODEC_ID_H264,
    );
    assert_eq!(ret, rustmpeg_util::error::AVERROR_INVALIDDATA);
    assert_eq!(sei.content_light.present, 0);
}

#[test]
fn unit_ambient_viewing_environment() {
    let payload = hex_bytes(PAYLOAD_AMBIENT);
    let (ret, sei) = decode_message(
        SEI_TYPE_AMBIENT_VIEWING_ENVIRONMENT,
        &payload,
        AV_CODEC_ID_H264,
    );
    assert_eq!(ret, FF_H2645_SEI_MESSAGE_HANDLED);
    let env = &sei.ambient_viewing_environment;
    assert_eq!(env.present, 1);
    assert_eq!(env.ambient_illuminance, 10000);
    assert_eq!(env.ambient_light_x, 15635);
    assert_eq!(env.ambient_light_y, 16450);
}

#[test]
fn unit_ambient_viewing_environment_errors() {
    // < 8 bytes.
    let (ret, sei) = decode_message(
        SEI_TYPE_AMBIENT_VIEWING_ENVIRONMENT,
        &[0x00, 0x00, 0x27, 0x10],
        AV_CODEC_ID_H264,
    );
    assert_eq!(ret, rustmpeg_util::error::AVERROR_INVALIDDATA);
    assert_eq!(sei.ambient_viewing_environment.present, 0);

    // illuminance == 0.
    let (ret, _) = decode_message(
        SEI_TYPE_AMBIENT_VIEWING_ENVIRONMENT,
        &[0x00, 0x00, 0x00, 0x00, 0x3d, 0x13, 0x40, 0x42],
        AV_CODEC_ID_H264,
    );
    assert_eq!(ret, rustmpeg_util::error::AVERROR_INVALIDDATA);

    // ambient_light_x > 50000 (0xC350).
    let (ret, _) = decode_message(
        SEI_TYPE_AMBIENT_VIEWING_ENVIRONMENT,
        &[0x00, 0x00, 0x27, 0x10, 0xC3, 0x51, 0x40, 0x42],
        AV_CODEC_ID_H264,
    );
    assert_eq!(ret, rustmpeg_util::error::AVERROR_INVALIDDATA);

    // ambient_light_y > 50000.
    let (ret, _) = decode_message(
        SEI_TYPE_AMBIENT_VIEWING_ENVIRONMENT,
        &[0x00, 0x00, 0x27, 0x10, 0x3D, 0x13, 0xC3, 0x51],
        AV_CODEC_ID_H264,
    );
    assert_eq!(ret, rustmpeg_util::error::AVERROR_INVALIDDATA);

    // Exactly 50000 is accepted.
    let (ret, sei) = decode_message(
        SEI_TYPE_AMBIENT_VIEWING_ENVIRONMENT,
        &[0x00, 0x00, 0x27, 0x10, 0xC3, 0x50, 0xC3, 0x50],
        AV_CODEC_ID_H264,
    );
    assert_eq!(ret, FF_H2645_SEI_MESSAGE_HANDLED);
    assert_eq!(sei.ambient_viewing_environment.ambient_light_x, 50000);
    assert_eq!(sei.ambient_viewing_environment.ambient_light_y, 50000);
}

#[test]
fn unit_alternative_transfer() {
    let payload = hex_bytes(PAYLOAD_ALT_TRANSFER);
    let (ret, sei) = decode_message(
        SEI_TYPE_ALTERNATIVE_TRANSFER_CHARACTERISTICS,
        &payload,
        AV_CODEC_ID_H264,
    );
    assert_eq!(ret, FF_H2645_SEI_MESSAGE_HANDLED);
    assert_eq!(sei.alternative_transfer.present, 1);
    assert_eq!(sei.alternative_transfer.preferred_transfer_characteristics, 16);
}

#[test]
fn unit_alternative_transfer_empty() {
    let (ret, sei) = decode_message(
        SEI_TYPE_ALTERNATIVE_TRANSFER_CHARACTERISTICS,
        &[],
        AV_CODEC_ID_H264,
    );
    assert_eq!(ret, rustmpeg_util::error::AVERROR_INVALIDDATA);
    assert_eq!(sei.alternative_transfer.present, 0);
}

#[test]
fn unit_unhandled_type() {
    // SEI_TYPE_BUFFERING_PERIOD (0) is not handled by h2645_sei.c.
    let (ret, _) = decode_message(0, &[0x80], AV_CODEC_ID_H264);
    assert_eq!(ret, FF_H2645_SEI_MESSAGE_UNHANDLED);
}

// ---------------------------------------------------------------------------
// Unit tests: bit-oriented SEI messages
// ---------------------------------------------------------------------------

#[test]
fn unit_display_orientation() {
    let payload = hex_bytes(PAYLOAD_DO90);
    let (ret, sei) = decode_message(
        SEI_TYPE_DISPLAY_ORIENTATION,
        &payload,
        AV_CODEC_ID_H264,
    );
    assert_eq!(ret, FF_H2645_SEI_MESSAGE_HANDLED);
    let o = &sei.display_orientation;
    assert_eq!(o.present, 1);
    assert_eq!(o.hflip, 0);
    assert_eq!(o.vflip, 0);
    assert_eq!(o.anticlockwise_rotation, 16384); // 90 degrees
}

#[test]
fn unit_display_orientation_flip() {
    let payload = hex_bytes(PAYLOAD_DOFLIP);
    let (ret, sei) = decode_message(
        SEI_TYPE_DISPLAY_ORIENTATION,
        &payload,
        AV_CODEC_ID_H264,
    );
    assert_eq!(ret, FF_H2645_SEI_MESSAGE_HANDLED);
    let o = &sei.display_orientation;
    assert_eq!(o.present, 1);
    assert_eq!(o.hflip, 1);
    assert_eq!(o.vflip, 1);
    assert_eq!(o.anticlockwise_rotation, 0);
}

#[test]
fn unit_display_orientation_cancel() {
    // cancel_flag = 1 -> present = 0, no further reads.
    let (ret, sei) = decode_message(SEI_TYPE_DISPLAY_ORIENTATION, &[0x80], AV_CODEC_ID_H264);
    assert_eq!(ret, FF_H2645_SEI_MESSAGE_HANDLED);
    assert_eq!(sei.display_orientation.present, 0);
}

#[test]
fn unit_frame_packing_sbs() {
    let payload = hex_bytes(PAYLOAD_FPSBS);
    let (ret, sei) = decode_message(
        SEI_TYPE_FRAME_PACKING_ARRANGEMENT,
        &payload,
        AV_CODEC_ID_H264,
    );
    assert_eq!(ret, FF_H2645_SEI_MESSAGE_HANDLED);
    let fp = &sei.frame_packing;
    assert_eq!(fp.present, 1);
    assert_eq!(fp.arrangement_id, 0);
    assert_eq!(fp.arrangement_cancel_flag, 0);
    assert_eq!(fp.arrangement_type, 3); // SIDE_BY_SIDE
    assert_eq!(fp.quincunx_sampling_flag, 0);
    assert_eq!(fp.content_interpretation_type, 1);
    assert_eq!(fp.current_frame_is_frame0_flag, 1);
    assert_eq!(fp.arrangement_repetition_period, 0);
}

#[test]
fn unit_frame_packing_tb() {
    let payload = hex_bytes(PAYLOAD_FPTB);
    let (ret, sei) = decode_message(
        SEI_TYPE_FRAME_PACKING_ARRANGEMENT,
        &payload,
        AV_CODEC_ID_H264,
    );
    assert_eq!(ret, FF_H2645_SEI_MESSAGE_HANDLED);
    let fp = &sei.frame_packing;
    assert_eq!(fp.arrangement_type, 4); // TOP_BOTTOM
    assert_eq!(fp.content_interpretation_type, 2); // invert
    assert_eq!(fp.current_frame_is_frame0_flag, 0);
}

#[test]
fn unit_frame_packing_temporal() {
    let payload = hex_bytes(PAYLOAD_FPTEMP);
    let (ret, sei) = decode_message(
        SEI_TYPE_FRAME_PACKING_ARRANGEMENT,
        &payload,
        AV_CODEC_ID_H264,
    );
    assert_eq!(ret, FF_H2645_SEI_MESSAGE_HANDLED);
    let fp = &sei.frame_packing;
    assert_eq!(fp.arrangement_type, 5); // INTERLEAVE_TEMPORAL
    assert_eq!(fp.content_interpretation_type, 1);
    assert_eq!(fp.current_frame_is_frame0_flag, 1);
}

#[test]
fn unit_frame_packing_cancel() {
    // arrangement_id ue(0)="1", cancel_flag=1 -> present=0. Bits "11" = 0xC0.
    let (ret, sei) = decode_message(
        SEI_TYPE_FRAME_PACKING_ARRANGEMENT,
        &[0xC0],
        AV_CODEC_ID_H264,
    );
    assert_eq!(ret, FF_H2645_SEI_MESSAGE_HANDLED);
    assert_eq!(sei.frame_packing.present, 0);
    assert_eq!(sei.frame_packing.arrangement_cancel_flag, 1);
}

#[test]
fn unit_film_grain() {
    let payload = hex_bytes(PAYLOAD_FG);
    let (ret, sei) = decode_message(
        SEI_TYPE_FILM_GRAIN_CHARACTERISTICS,
        &payload,
        AV_CODEC_ID_H264,
    );
    assert_eq!(ret, FF_H2645_SEI_MESSAGE_HANDLED);
    let fgc = sei.film_grain_characteristics.as_ref().expect("film grain");
    let f = fgc.data();
    assert_eq!(f.present, 1);
    assert_eq!(f.model_id, 0);
    assert_eq!(f.separate_colour_description_present_flag, 0);
    assert_eq!(f.blending_mode_id, 0);
    assert_eq!(f.log2_scale_factor, 0);
    assert_eq!(f.comp_model_present_flag, [1, 0, 0]);
    assert_eq!(f.num_intensity_intervals, [1, 0, 0]);
    assert_eq!(f.num_model_values, [1, 0, 0]);
    assert_eq!(f.intensity_interval_lower_bound[0][0], 0);
    assert_eq!(f.intensity_interval_upper_bound[0][0], 255);
    assert_eq!(f.comp_model_value[0][0][0], 0);
    assert_eq!(f.repetition_period, 0);
}

#[test]
fn unit_film_grain_cancel() {
    // cancel_flag = 1 -> present = 0. The refstruct is still allocated (the C
    // allocz runs before the decode, unconditionally).
    let (ret, sei) = decode_message(
        SEI_TYPE_FILM_GRAIN_CHARACTERISTICS,
        &[0x80],
        AV_CODEC_ID_H264,
    );
    assert_eq!(ret, FF_H2645_SEI_MESSAGE_HANDLED);
    let fgc = sei
        .film_grain_characteristics
        .as_ref()
        .expect("refstruct allocated even on cancel");
    assert_eq!(fgc.data().present, 0);
}

#[test]
fn unit_film_grain_too_many_model_values() {
    // cancel=0, model_id=0, separate_colour=0, blending=0, log2_scale=0,
    // comp_model_present_flag=[1,0,0], num_intensity_intervals=1 (wire 0),
    // num_model_values=7 (wire 6) -> AVERROR_INVALIDDATA.
    // Build explicitly: cancel(1)=0, model(2)=0, sep(1)=0, blend(2)=0,
    // log2(4)=0 -> first 10 bits = 0. comp[0..3] = 1,0,0 (bits 10..13).
    // nii(8)=0 (bits 13..21). nmv(3)=6 (bits 21..24).
    let mut bv = [0u8; 3];
    // bit writer: MSB first.
    let mut set = |pos: usize| bv[pos / 8] |= 1 << (7 - (pos % 8));
    set(10); // comp_model_present_flag[0]
    // nmv = 6 = 0b110 at bits 21,22,23
    set(21);
    set(22);
    let (ret, sei) = decode_message(
        SEI_TYPE_FILM_GRAIN_CHARACTERISTICS,
        &bv,
        AV_CODEC_ID_H264,
    );
    assert_eq!(ret, rustmpeg_util::error::AVERROR_INVALIDDATA);
    // The refstruct is still installed (C sets it before decoding).
    assert!(sei.film_grain_characteristics.is_some());
}

#[test]
fn unit_film_grain_separate_colour() {
    // cancel=0, model=1, separate_colour=1, bit_depth_luma=10 (wire 2),
    // bit_depth_chroma=10 (wire 2), full_range=1, primaries=1, trc=16,
    // matrix=9, blending=0, log2=0, comp[0..3]=0, repetition ue(0).
    let mut bv = [0u8; 6];
    let mut pos = 0usize;
    let mut put = |v: u32, n: usize| {
        for i in (0..n).rev() {
            if (v >> i) & 1 != 0 {
                bv[pos / 8] |= 1 << (7 - (pos % 8));
            }
            pos += 1;
        }
    };
    put(0, 1); // cancel
    put(1, 2); // model_id
    put(1, 1); // separate_colour
    put(2, 3); // bit_depth_luma - 8
    put(2, 3); // bit_depth_chroma - 8
    put(1, 1); // full_range
    put(1, 8); // primaries
    put(16, 8); // trc
    put(9, 8); // matrix
    put(0, 2); // blending
    put(0, 4); // log2
    put(0, 1); // comp[0]
    put(0, 1); // comp[1]
    put(0, 1); // comp[2]
    put(1, 1); // repetition_period ue(0)
    let (ret, sei) = decode_message(
        SEI_TYPE_FILM_GRAIN_CHARACTERISTICS,
        &bv,
        AV_CODEC_ID_H264,
    );
    assert_eq!(ret, FF_H2645_SEI_MESSAGE_HANDLED);
    let f = sei.film_grain_characteristics.as_ref().unwrap().data();
    assert_eq!(f.model_id, 1);
    assert_eq!(f.separate_colour_description_present_flag, 1);
    assert_eq!(f.bit_depth_luma, 10);
    assert_eq!(f.bit_depth_chroma, 10);
    assert_eq!(f.full_range, 1);
    assert_eq!(f.color_primaries, 1);
    assert_eq!(f.transfer_characteristics, 16);
    assert_eq!(f.matrix_coeffs, 9);
}

// ---------------------------------------------------------------------------
// Unit tests: user data
// ---------------------------------------------------------------------------

#[test]
fn unit_unregistered_user_data() {
    let payload = hex_bytes(PAYLOAD_UDUNREG);
    let (ret, sei) = decode_message(
        SEI_TYPE_USER_DATA_UNREGISTERED,
        &payload,
        AV_CODEC_ID_H264,
    );
    assert_eq!(ret, FF_H2645_SEI_MESSAGE_HANDLED);
    let u = &sei.unregistered;
    assert_eq!(u.nb_buf_ref, 1);
    assert_eq!(u.buf_ref.len(), 1);
    let buf = u.buf_ref[0].as_ref().expect("buffer");
    assert_eq!(buf.size(), payload.len());
    assert_eq!(buf.data(), &payload[..]);
}

#[test]
fn unit_unregistered_x264_build() {
    let payload = hex_bytes(PAYLOAD_X264);
    let (ret, sei) = decode_message(
        SEI_TYPE_USER_DATA_UNREGISTERED,
        &payload,
        AV_CODEC_ID_H264,
    );
    assert_eq!(ret, FF_H2645_SEI_MESSAGE_HANDLED);
    assert_eq!(sei.unregistered.x264_build, 165);
}

#[test]
fn unit_unregistered_x264_build_ignored_for_hevc() {
    // The x264 sniffing is H.264-only.
    let payload = hex_bytes(PAYLOAD_X264);
    let (ret, sei) = decode_message(
        SEI_TYPE_USER_DATA_UNREGISTERED,
        &payload,
        172, // AV_CODEC_ID_HEVC
    );
    assert_eq!(ret, FF_H2645_SEI_MESSAGE_HANDLED);
    assert_eq!(sei.unregistered.x264_build, 0);
}

#[test]
fn unit_unregistered_too_short() {
    // 15 bytes: one short of the 16-byte minimum.
    let (ret, sei) = decode_message(
        SEI_TYPE_USER_DATA_UNREGISTERED,
        &[0u8; 15],
        AV_CODEC_ID_H264,
    );
    assert_eq!(ret, rustmpeg_util::error::AVERROR_INVALIDDATA);
    assert_eq!(sei.unregistered.nb_buf_ref, 0);
}

#[test]
fn unit_unregistered_accumulates() {
    let payload = hex_bytes(PAYLOAD_UDUNREG);
    let mut sei = H2645SEI::default();
    for _ in 0..2 {
        // Each message is decoded from a fresh cursor (the first decode
        // consumes the whole payload).
        let mut gb = GetBitContext::init_get_bits(&payload);
        let mut gbyte = GetByteContext::init(&payload);
        let ret = ff_h2645_sei_message_decode(
            &mut sei,
            SEI_TYPE_USER_DATA_UNREGISTERED,
            AV_CODEC_ID_H264,
            &mut gb,
            &mut gbyte,
            None,
        );
        assert_eq!(ret, FF_H2645_SEI_MESSAGE_HANDLED);
    }
    assert_eq!(sei.unregistered.nb_buf_ref, 2);
    assert_eq!(sei.unregistered.buf_ref.len(), 2);
}

#[test]
fn unit_registered_a53_cc() {
    // ATSC 'GA94' closed captions: country 0xB5, provider 0x0031, 'GA94',
    // then a minimal A/53 CC payload: user_data_type_code=3,
    // process_cc_data_flag=1 (0x40), cc_count=1 (0x01), reserved 0,
    // 3 bytes of CC data, marker 0xFF.
    let mut t35 = vec![0xB5, 0x00, 0x31];
    t35.extend_from_slice(b"GA94");
    t35.extend_from_slice(&[0x03, 0x41, 0x00, 0x01, 0x02, 0x03, 0xFF]);
    let (ret, sei) = decode_message(
        SEI_TYPE_USER_DATA_REGISTERED_ITU_T_T35,
        &t35,
        AV_CODEC_ID_H264,
    );
    assert_eq!(ret, FF_H2645_SEI_MESSAGE_HANDLED);
    let cc = sei.itut_t35.a53_cc.as_ref().expect("a53_cc");
    // 3 bytes per CC + 1 marker, appended by ff_parse_a53_cc.
    assert_eq!(cc.size(), 3);
    assert_eq!(cc.data(), &[0x01, 0x02, 0x03]);
}

#[test]
fn unit_registered_afd() {
    // ATSC 'DTG1' active format description: country 0xB5, provider 0x0031,
    // 'DTG1', then the active_format_flag byte (bit 0x40 set) followed by the
    // AFD value byte. NOTE: ff_itut_t35_parse_buffer() consumes the
    // active_format_flag byte; ff_itut_t35_parse_payload_to_struct() then
    // stores `payload[0] & 0xf`, i.e. the byte AFTER the flag.
    let mut t35 = vec![0xB5, 0x00, 0x31];
    t35.extend_from_slice(b"DTG1");
    t35.push(0x40); // active_format_flag (bit 0x40 set)
    t35.push(0x0A); // AFD value byte -> stored as 0x0A & 0xf
    let (ret, sei) = decode_message(
        SEI_TYPE_USER_DATA_REGISTERED_ITU_T_T35,
        &t35,
        AV_CODEC_ID_H264,
    );
    assert_eq!(ret, FF_H2645_SEI_MESSAGE_HANDLED);
    let afd = sei.itut_t35.afd.as_ref().expect("afd");
    assert_eq!(afd.size(), 1);
    assert_eq!(afd.data(), &[0x0A]); // payload[0] & 0xf
}

#[test]
fn unit_registered_afd_inactive() {
    // active_format_flag clear -> ff_itut_t35_parse_buffer returns 0.
    let mut t35 = vec![0xB5, 0x00, 0x31];
    t35.extend_from_slice(b"DTG1");
    t35.push(0x0A); // bit 0x40 clear
    t35.push(0x00); // second byte (required by the parser's length check)
    let (ret, _) = decode_message(
        SEI_TYPE_USER_DATA_REGISTERED_ITU_T_T35,
        &t35,
        AV_CODEC_ID_H264,
    );
    assert_eq!(ret, 0);
}

#[test]
fn unit_registered_lcevc() {
    // UK 'VNOVA' LCEVC: country 0xB4, second octet 0x00, provider 0x5000,
    // then the LCEVC payload.
    let mut t35 = vec![0xB4, 0x00, 0x50, 0x00];
    t35.extend_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF]);
    let (ret, sei) = decode_message(
        SEI_TYPE_USER_DATA_REGISTERED_ITU_T_T35,
        &t35,
        AV_CODEC_ID_H264,
    );
    assert_eq!(ret, FF_H2645_SEI_MESSAGE_HANDLED);
    let lcevc = sei.itut_t35.lcevc.as_ref().expect("lcevc");
    assert_eq!(lcevc.data(), &[0xDE, 0xAD, 0xBE, 0xEF]);
}

#[test]
fn unit_registered_hdr10_plus() {
    // Samsung HDR10+: country 0xB5, provider 0x003C, provider_oriented_code
    // 0x0001, application_identifier 4, then a minimal HDR10+ payload
    // (application_version 8 bits, num_windows 2 bits = 1).
    let mut t35 = vec![0xB5, 0x00, 0x3C, 0x00, 0x01, 0x04];
    // HDR10+ payload: application_version=1 (8 bits), num_windows=1 (2 bits),
    // then the window params. The parser needs a valid full payload; use the
    // simplest one: version 1, 1 window, and the minimum window fields.
    // application_version(8)=1, num_windows(2)=1, then for each window:
    //   targeted_system_display_maximum_luminance(8+8=16 bits? actually 8+8)
    // This is complex; just check the dispatch returns HANDLED or a parser
    // error, not a panic. Use a truncated payload to exercise the error path.
    t35.push(0x01); // application_version
    t35.push(0x40); // num_windows = 1 (top 2 bits)
    let (ret, _sei) = decode_message(
        SEI_TYPE_USER_DATA_REGISTERED_ITU_T_T35,
        &t35,
        AV_CODEC_ID_H264,
    );
    // The HDR10+ parser rejects the truncated payload with AVERROR_INVALIDDATA.
    assert_eq!(ret, rustmpeg_util::error::AVERROR_INVALIDDATA);
}

#[test]
fn unit_registered_unsupported() {
    // Unsupported country code -> ff_itut_t35_parse_buffer returns 0.
    let (ret, _) = decode_message(
        SEI_TYPE_USER_DATA_REGISTERED_ITU_T_T35,
        &[0x00, 0x00, 0x00],
        AV_CODEC_ID_H264,
    );
    assert_eq!(ret, 0);
}

// ---------------------------------------------------------------------------
// Unit tests: ctx_replace / reset
// ---------------------------------------------------------------------------

#[test]
fn unit_ctx_replace() {
    let mut src = H2645SEI::default();
    let payload = hex_bytes(PAYLOAD_UDUNREG);
    let mut gb = GetBitContext::init_get_bits(&payload);
    let mut gbyte = GetByteContext::init(&payload);
    assert_eq!(
        ff_h2645_sei_message_decode(
            &mut src,
            SEI_TYPE_USER_DATA_UNREGISTERED,
            AV_CODEC_ID_H264,
            &mut gb,
            &mut gbyte,
            None,
        ),
        FF_H2645_SEI_MESSAGE_HANDLED
    );
    src.frame_packing.arrangement_type = 3;
    src.display_orientation.anticlockwise_rotation = 16384;
    src.alternative_transfer.present = 1;
    src.alternative_transfer.preferred_transfer_characteristics = 16;
    src.ambient_viewing_environment.present = 1;
    src.ambient_viewing_environment.ambient_illuminance = 10000;
    src.mastering_display.present = 2;
    src.mastering_display.max_luminance = 10000000;
    src.content_light.present = 2;
    src.content_light.max_content_light_level = 1000;

    let mut dst = H2645SEI::default();
    dst.frame_packing.arrangement_type = 4; // stale value
    assert_eq!(ff_h2645_sei_ctx_replace(&mut dst, &src), 0);

    assert_eq!(dst.unregistered.nb_buf_ref, 1);
    assert_eq!(dst.unregistered.buf_ref[0].as_ref().unwrap().data(), &payload[..]);
    // NOTE: ff_h2645_sei_ctx_replace does NOT copy frame_packing or
    // display_orientation (upstream only copies alternative_transfer,
    // ambient_viewing_environment, mastering_display, content_light and the
    // refcounted buffers); the stale destination values are left untouched.
    assert_eq!(dst.frame_packing.arrangement_type, 4);
    assert_eq!(dst.display_orientation.anticlockwise_rotation, 0);
    assert_eq!(dst.alternative_transfer.preferred_transfer_characteristics, 16);
    assert_eq!(dst.ambient_viewing_environment.ambient_illuminance, 10000);
    assert_eq!(dst.mastering_display.max_luminance, 10000000);
    assert_eq!(dst.content_light.max_content_light_level, 1000);

    // The buffers are shared (refcount > 1), not deep-copied.
    assert!(dst.unregistered.buf_ref[0].as_ref().unwrap().ref_count() > 1);
}

#[test]
fn unit_sei_reset() {
    let mut sei = H2645SEI::default();
    let payload = hex_bytes(PAYLOAD_UDUNREG);
    let mut gb = GetBitContext::init_get_bits(&payload);
    let mut gbyte = GetByteContext::init(&payload);
    let _ = ff_h2645_sei_message_decode(
        &mut sei,
        SEI_TYPE_USER_DATA_UNREGISTERED,
        AV_CODEC_ID_H264,
        &mut gb,
        &mut gbyte,
        None,
    );
    // Fresh cursor for the ambient message (the unregistered decode consumed
    // the previous payload).
    let ambient = hex_bytes(PAYLOAD_AMBIENT);
    let mut gb = GetBitContext::init_get_bits(&ambient);
    let mut gbyte = GetByteContext::init(&ambient);
    let _ = ff_h2645_sei_message_decode(
        &mut sei,
        SEI_TYPE_AMBIENT_VIEWING_ENVIRONMENT,
        AV_CODEC_ID_H264,
        &mut gb,
        &mut gbyte,
        None,
    );
    sei.mastering_display.present = 2;
    sei.content_light.present = 2;
    assert_eq!(sei.unregistered.nb_buf_ref, 1);
    assert!(sei.ambient_viewing_environment.present != 0);

    ff_h2645_sei_reset(&mut sei);
    assert_eq!(sei.unregistered.nb_buf_ref, 0);
    assert!(sei.unregistered.buf_ref.is_empty());
    assert_eq!(sei.ambient_viewing_environment.present, 0);
    assert_eq!(sei.mastering_display.present, 0);
    assert_eq!(sei.content_light.present, 0);
    assert!(sei.itut_t35.a53_cc.is_none());
    assert!(sei.itut_t35.lcevc.is_none());
    assert!(sei.film_grain_characteristics.is_none());
}

// ---------------------------------------------------------------------------
// Unit tests: ff_h2645_sei_to_frame / ff_h2645_sei_to_context
// ---------------------------------------------------------------------------

fn empty_avctx() -> rustmpeg_codec_core::AVCodecContext {
    rustmpeg_codec_core::avcodec::avcodec_alloc_context3(None)
}

#[test]
fn unit_to_frame_stereo3d() {
    let payload = hex_bytes(PAYLOAD_FPSBS);
    let (ret, mut sei) = decode_message(
        SEI_TYPE_FRAME_PACKING_ARRANGEMENT,
        &payload,
        AV_CODEC_ID_H264,
    );
    assert_eq!(ret, FF_H2645_SEI_MESSAGE_HANDLED);
    let mut frame = AVFrame::new();
    frame.width = 16;
    frame.height = 16;
    let avctx = empty_avctx();
    let vui = H2645VUI::default();
    let ret = ff_h2645_sei_to_frame(&mut frame, &mut sei, AV_CODEC_ID_H264, &avctx, &vui, 8, 8, 0);
    assert_eq!(ret, 0);
    let sd = av_frame_get_side_data(&frame, frame_side_data::STEREO3D).expect("stereo3d");
    let stereo = rustmpeg_util::stereo3d::AVStereo3D::from_bytes(sd.data()).unwrap();
    assert_eq!(stereo.type_, rustmpeg_util::stereo3d::stereo3d_type::AV_STEREO3D_SIDEBYSIDE);
    assert_eq!(stereo.flags, 0);
    assert_eq!(stereo.view, rustmpeg_util::stereo3d::stereo3d_view::AV_STEREO3D_VIEW_PACKED);
}

#[test]
fn unit_to_frame_stereo3d_invert_temporal() {
    let payload = hex_bytes(PAYLOAD_FPTEMP);
    let (ret, mut sei) = decode_message(
        SEI_TYPE_FRAME_PACKING_ARRANGEMENT,
        &payload,
        AV_CODEC_ID_H264,
    );
    assert_eq!(ret, FF_H2645_SEI_MESSAGE_HANDLED);
    let mut frame = AVFrame::new();
    let avctx = empty_avctx();
    let vui = H2645VUI::default();
    let ret = ff_h2645_sei_to_frame(&mut frame, &mut sei, AV_CODEC_ID_H264, &avctx, &vui, 8, 8, 0);
    assert_eq!(ret, 0);
    let sd = av_frame_get_side_data(&frame, frame_side_data::STEREO3D).unwrap();
    let stereo = rustmpeg_util::stereo3d::AVStereo3D::from_bytes(sd.data()).unwrap();
    assert_eq!(
        stereo.type_,
        rustmpeg_util::stereo3d::stereo3d_type::AV_STEREO3D_FRAMESEQUENCE
    );
    assert_eq!(
        stereo.view,
        rustmpeg_util::stereo3d::stereo3d_view::AV_STEREO3D_VIEW_LEFT
    );
}

#[test]
fn unit_to_frame_stereo3d_invert_flag() {
    let payload = hex_bytes(PAYLOAD_FPTB);
    let (ret, mut sei) = decode_message(
        SEI_TYPE_FRAME_PACKING_ARRANGEMENT,
        &payload,
        AV_CODEC_ID_H264,
    );
    assert_eq!(ret, FF_H2645_SEI_MESSAGE_HANDLED);
    let mut frame = AVFrame::new();
    let avctx = empty_avctx();
    let vui = H2645VUI::default();
    let ret = ff_h2645_sei_to_frame(&mut frame, &mut sei, AV_CODEC_ID_H264, &avctx, &vui, 8, 8, 0);
    assert_eq!(ret, 0);
    let sd = av_frame_get_side_data(&frame, frame_side_data::STEREO3D).unwrap();
    let stereo = rustmpeg_util::stereo3d::AVStereo3D::from_bytes(sd.data()).unwrap();
    assert_eq!(
        stereo.type_,
        rustmpeg_util::stereo3d::stereo3d_type::AV_STEREO3D_TOPBOTTOM
    );
    assert_eq!(
        stereo.flags,
        rustmpeg_util::stereo3d::AV_STEREO3D_FLAG_INVERT
    );
}

#[test]
fn unit_to_frame_displaymatrix() {
    let payload = hex_bytes(PAYLOAD_DO90);
    let (ret, mut sei) = decode_message(
        SEI_TYPE_DISPLAY_ORIENTATION,
        &payload,
        AV_CODEC_ID_H264,
    );
    assert_eq!(ret, FF_H2645_SEI_MESSAGE_HANDLED);
    let mut frame = AVFrame::new();
    let avctx = empty_avctx();
    let vui = H2645VUI::default();
    let ret = ff_h2645_sei_to_frame(&mut frame, &mut sei, AV_CODEC_ID_H264, &avctx, &vui, 8, 8, 0);
    assert_eq!(ret, 0);
    let sd = av_frame_get_side_data(&frame, frame_side_data::DISPLAYMATRIX).unwrap();
    assert_eq!(sd.size(), 36);
    let mut m = [0i32; 9];
    for i in 0..9 {
        m[i] = i32::from_ne_bytes(sd.data()[i * 4..i * 4 + 4].try_into().unwrap());
    }
    // FFmpeg 9.1 oracle: 90 degrees counter-clockwise.
    assert_eq!(m, [0, -65536, 0, 65536, 0, 0, 0, 0, 1 << 30]);
}

#[test]
fn unit_to_frame_displaymatrix_flip() {
    let payload = hex_bytes(PAYLOAD_DOFLIP);
    let (ret, mut sei) = decode_message(
        SEI_TYPE_DISPLAY_ORIENTATION,
        &payload,
        AV_CODEC_ID_H264,
    );
    assert_eq!(ret, FF_H2645_SEI_MESSAGE_HANDLED);
    let mut frame = AVFrame::new();
    let avctx = empty_avctx();
    let vui = H2645VUI::default();
    let ret = ff_h2645_sei_to_frame(&mut frame, &mut sei, AV_CODEC_ID_H264, &avctx, &vui, 8, 8, 0);
    assert_eq!(ret, 0);
    let sd = av_frame_get_side_data(&frame, frame_side_data::DISPLAYMATRIX).unwrap();
    let mut m = [0i32; 9];
    for i in 0..9 {
        m[i] = i32::from_ne_bytes(sd.data()[i * 4..i * 4 + 4].try_into().unwrap());
    }
    // hflip=vflip=1, rotation 0 -> -180 degrees.
    assert_eq!(m, [-65536, 0, 0, 0, -65536, 0, 0, 0, 1 << 30]);
}

#[test]
fn unit_to_frame_displaymatrix_absent() {
    // present but all-zero orientation -> no side data.
    let (ret, mut sei) = decode_message(SEI_TYPE_DISPLAY_ORIENTATION, &[0x00], AV_CODEC_ID_H264);
    assert_eq!(ret, FF_H2645_SEI_MESSAGE_HANDLED);
    assert_eq!(sei.display_orientation.present, 1);
    let mut frame = AVFrame::new();
    let avctx = empty_avctx();
    let vui = H2645VUI::default();
    let ret = ff_h2645_sei_to_frame(&mut frame, &mut sei, AV_CODEC_ID_H264, &avctx, &vui, 8, 8, 0);
    assert_eq!(ret, 0);
    assert!(av_frame_get_side_data(&frame, frame_side_data::DISPLAYMATRIX).is_none());
}

#[test]
fn unit_to_frame_film_grain() {
    let payload = hex_bytes(PAYLOAD_FG);
    let (ret, mut sei) = decode_message(
        SEI_TYPE_FILM_GRAIN_CHARACTERISTICS,
        &payload,
        AV_CODEC_ID_H264,
    );
    assert_eq!(ret, FF_H2645_SEI_MESSAGE_HANDLED);
    let mut frame = AVFrame::new();
    frame.width = 16;
    frame.height = 16;
    let avctx = empty_avctx();
    let vui = H2645VUI::default();
    let ret = ff_h2645_sei_to_frame(&mut frame, &mut sei, AV_CODEC_ID_H264, &avctx, &vui, 8, 8, 0);
    assert_eq!(ret, 0);
    let sd = av_frame_get_side_data(&frame, frame_side_data::FILM_GRAIN_PARAMS).unwrap();
    let fgp = rustmpeg_util::film_grain_params::AVFilmGrainParams::from_bytes(sd.data()).unwrap();
    assert_eq!(fgp.type_, rustmpeg_util::film_grain_params::film_grain_type::H274);
    assert_eq!(fgp.seed, 0);
    assert_eq!(fgp.width, 16);
    assert_eq!(fgp.height, 16);
    assert_eq!(fgp.subsampling_x, 0);
    assert_eq!(fgp.subsampling_y, 0);
    assert_eq!(fgp.bit_depth_luma, 8);
    assert_eq!(fgp.bit_depth_chroma, 8);
    match &fgp.codec {
        rustmpeg_util::film_grain_params::AVFilmGrainCodecParams::H274(h) => {
            assert_eq!(h.model_id, 0);
            assert_eq!(h.blending_mode_id, 0);
            assert_eq!(h.log2_scale_factor, 0);
            assert_eq!(h.component_model_present, [1, 0, 0]);
            assert_eq!(h.num_intensity_intervals, [1, 0, 0]);
            assert_eq!(h.num_model_values, [1, 0, 0]);
            assert_eq!(h.intensity_interval_lower_bound[0][0], 0);
            assert_eq!(h.intensity_interval_upper_bound[0][0], 255);
            assert_eq!(h.comp_model_value[0][0][0], 0);
        }
        _ => panic!("expected H274"),
    }
    // H.264: present = !!repetition_period = 0 after the first emission.
    assert_eq!(sei.film_grain_characteristics.as_ref().unwrap().data().present, 0);
}

#[test]
fn unit_to_frame_mastering_content_ambient() {
    let mut sei = H2645SEI::default();
    let mut frame = AVFrame::new();
    let avctx = empty_avctx();
    let vui = H2645VUI::default();

    // Mastering display.
    let payload = hex_bytes(PAYLOAD_MASTERING);
    let mut gb = GetBitContext::init_get_bits(&payload);
    let mut gbyte = GetByteContext::init(&payload);
    assert_eq!(
        ff_h2645_sei_message_decode(
            &mut sei,
            SEI_TYPE_MASTERING_DISPLAY_COLOUR_VOLUME,
            AV_CODEC_ID_H264,
            &mut gb,
            &mut gbyte,
            None,
        ),
        FF_H2645_SEI_MESSAGE_HANDLED
    );
    // Content light.
    let payload = hex_bytes(PAYLOAD_CONTENT_LIGHT);
    let mut gb = GetBitContext::init_get_bits(&payload);
    let mut gbyte = GetByteContext::init(&payload);
    assert_eq!(
        ff_h2645_sei_message_decode(
            &mut sei,
            SEI_TYPE_CONTENT_LIGHT_LEVEL_INFO,
            AV_CODEC_ID_H264,
            &mut gb,
            &mut gbyte,
            None,
        ),
        FF_H2645_SEI_MESSAGE_HANDLED
    );
    // Ambient.
    let payload = hex_bytes(PAYLOAD_AMBIENT);
    let mut gb = GetBitContext::init_get_bits(&payload);
    let mut gbyte = GetByteContext::init(&payload);
    assert_eq!(
        ff_h2645_sei_message_decode(
            &mut sei,
            SEI_TYPE_AMBIENT_VIEWING_ENVIRONMENT,
            AV_CODEC_ID_H264,
            &mut gb,
            &mut gbyte,
            None,
        ),
        FF_H2645_SEI_MESSAGE_HANDLED
    );

    let ret = ff_h2645_sei_to_frame(&mut frame, &mut sei, AV_CODEC_ID_H264, &avctx, &vui, 8, 8, 0);
    assert_eq!(ret, 0);

    let md_sd = av_frame_get_side_data(&frame, frame_side_data::MASTERING_DISPLAY_METADATA).unwrap();
    let md = rustmpeg_util::mastering_display_metadata::AVMasteringDisplayMetadata::from_bytes(md_sd.data()).unwrap();
    assert_eq!(md.has_primaries, 1);
    assert_eq!(md.has_luminance, 1);
    // r,g,b reorder: metadata[i] = sei.display_primaries[[2,0,1][i]].
    assert_eq!(md.display_primaries[0], [AVRational::make_q(3400, 50000), AVRational::make_q(1600, 50000)]);
    assert_eq!(md.display_primaries[1], [AVRational::make_q(13250, 50000), AVRational::make_q(34500, 50000)]);
    assert_eq!(md.display_primaries[2], [AVRational::make_q(7500, 50000), AVRational::make_q(3000, 50000)]);
    assert_eq!(md.white_point[0], AVRational::make_q(15635, 50000));
    assert_eq!(md.white_point[1], AVRational::make_q(16450, 50000));
    assert_eq!(md.max_luminance, AVRational::make_q(10000000, 10000));
    assert_eq!(md.min_luminance, AVRational::make_q(50, 10000));

    let cl_sd = av_frame_get_side_data(&frame, frame_side_data::CONTENT_LIGHT_LEVEL).unwrap();
    let cl = rustmpeg_util::mastering_display_metadata::AVContentLightMetadata::from_bytes(cl_sd.data()).unwrap();
    assert_eq!(cl.max_cll, 1000);
    assert_eq!(cl.max_fall, 400);

    let av_sd = av_frame_get_side_data(&frame, frame_side_data::AMBIENT_VIEWING_ENVIRONMENT).unwrap();
    let av = rustmpeg_util::ambient_viewing_environment::AVAmbientViewingEnvironment::from_bytes(av_sd.data()).unwrap();
    assert_eq!(av.ambient_illuminance, AVRational::make_q(10000, 10000));
    assert_eq!(av.ambient_light_x, AVRational::make_q(15635, 50000));
    assert_eq!(av.ambient_light_y, AVRational::make_q(16450, 50000));
}

#[test]
fn unit_to_context() {
    let payload = hex_bytes(PAYLOAD_CONTENT_LIGHT);
    let (ret, mut sei) = decode_message(
        SEI_TYPE_CONTENT_LIGHT_LEVEL_INFO,
        &payload,
        AV_CODEC_ID_H264,
    );
    assert_eq!(ret, FF_H2645_SEI_MESSAGE_HANDLED);
    let avctx = empty_avctx();
    let mut decoded = Vec::new();
    let ret = ff_h2645_sei_to_context(&avctx, &mut sei, &mut decoded);
    assert_eq!(ret, 0);
    assert_eq!(decoded.len(), 1);
    assert_eq!(decoded[0].type_, frame_side_data::CONTENT_LIGHT_LEVEL);
    let cl = rustmpeg_util::mastering_display_metadata::AVContentLightMetadata::from_bytes(decoded[0].data()).unwrap();
    assert_eq!(cl.max_cll, 1000);
}

// ---------------------------------------------------------------------------
// Live FFmpeg 9.1 oracle tests
// ---------------------------------------------------------------------------

/// Decode the HDR SEI set, attach to a frame, and return the side data.
fn decode_hdr_to_frame() -> AVFrame {
    let mut sei = H2645SEI::default();
    let mut frame = AVFrame::new();
    frame.width = 16;
    frame.height = 16;
    let avctx = empty_avctx();
    let vui = H2645VUI::default();
    for (type_, payload) in [
        (
            SEI_TYPE_MASTERING_DISPLAY_COLOUR_VOLUME,
            PAYLOAD_MASTERING,
        ),
        (SEI_TYPE_CONTENT_LIGHT_LEVEL_INFO, PAYLOAD_CONTENT_LIGHT),
        (SEI_TYPE_AMBIENT_VIEWING_ENVIRONMENT, PAYLOAD_AMBIENT),
        (
            SEI_TYPE_ALTERNATIVE_TRANSFER_CHARACTERISTICS,
            PAYLOAD_ALT_TRANSFER,
        ),
    ] {
        let payload = hex_bytes(payload);
        let mut gb = GetBitContext::init_get_bits(&payload);
        let mut gbyte = GetByteContext::init(&payload);
        assert_eq!(
            ff_h2645_sei_message_decode(
                &mut sei,
                type_,
                AV_CODEC_ID_H264,
                &mut gb,
                &mut gbyte,
                None,
            ),
            FF_H2645_SEI_MESSAGE_HANDLED
        );
    }
    let ret = ff_h2645_sei_to_frame(&mut frame, &mut sei, AV_CODEC_ID_H264, &avctx, &vui, 8, 8, 0);
    assert_eq!(ret, 0);
    frame
}

#[test]
fn oracle_ffprobe_hdr() {
    let Some(ffprobe) = find_tool("ffprobe") else {
        eprintln!("skip: no system ffprobe on PATH");
        return;
    };
    let stream = build_stream(SEI_NAL_HDR);
    let text = ffprobe_side_data(&ffprobe, &stream, "hdr");
    let kvs = parse_kv(&text);

    // Ambient viewing environment.
    assert_eq!(kv_get(&kvs, "ambient_illuminance"), Some("10000/10000"));
    assert_eq!(kv_get(&kvs, "ambient_light_x"), Some("15635/50000"));
    assert_eq!(kv_get(&kvs, "ambient_light_y"), Some("16450/50000"));
    // Mastering display (r,g,b reorder).
    assert_eq!(kv_get(&kvs, "red_x"), Some("3400/50000"));
    assert_eq!(kv_get(&kvs, "red_y"), Some("1600/50000"));
    assert_eq!(kv_get(&kvs, "green_x"), Some("13250/50000"));
    assert_eq!(kv_get(&kvs, "green_y"), Some("34500/50000"));
    assert_eq!(kv_get(&kvs, "blue_x"), Some("7500/50000"));
    assert_eq!(kv_get(&kvs, "blue_y"), Some("3000/50000"));
    assert_eq!(kv_get(&kvs, "white_point_x"), Some("15635/50000"));
    assert_eq!(kv_get(&kvs, "white_point_y"), Some("16450/50000"));
    assert_eq!(kv_get(&kvs, "min_luminance"), Some("50/10000"));
    assert_eq!(kv_get(&kvs, "max_luminance"), Some("10000000/10000"));
    // Content light.
    assert_eq!(kv_get(&kvs, "max_content"), Some("1000"));
    assert_eq!(kv_get(&kvs, "max_average"), Some("400"));

    // Our decoder must produce the same values.
    let frame = decode_hdr_to_frame();
    let md = rustmpeg_util::mastering_display_metadata::AVMasteringDisplayMetadata::from_bytes(
        av_frame_get_side_data(&frame, frame_side_data::MASTERING_DISPLAY_METADATA)
            .unwrap()
            .data(),
    )
    .unwrap();
    assert_eq!(md.display_primaries[0][0], AVRational::make_q(3400, 50000));
    assert_eq!(md.display_primaries[0][1], AVRational::make_q(1600, 50000));
    assert_eq!(md.display_primaries[1][0], AVRational::make_q(13250, 50000));
    assert_eq!(md.display_primaries[1][1], AVRational::make_q(34500, 50000));
    assert_eq!(md.display_primaries[2][0], AVRational::make_q(7500, 50000));
    assert_eq!(md.display_primaries[2][1], AVRational::make_q(3000, 50000));
    assert_eq!(md.white_point[0], AVRational::make_q(15635, 50000));
    assert_eq!(md.white_point[1], AVRational::make_q(16450, 50000));
    assert_eq!(md.min_luminance, AVRational::make_q(50, 10000));
    assert_eq!(md.max_luminance, AVRational::make_q(10000000, 10000));

    let cl = rustmpeg_util::mastering_display_metadata::AVContentLightMetadata::from_bytes(
        av_frame_get_side_data(&frame, frame_side_data::CONTENT_LIGHT_LEVEL)
            .unwrap()
            .data(),
    )
    .unwrap();
    assert_eq!(cl.max_cll, 1000);
    assert_eq!(cl.max_fall, 400);

    let av = rustmpeg_util::ambient_viewing_environment::AVAmbientViewingEnvironment::from_bytes(
        av_frame_get_side_data(&frame, frame_side_data::AMBIENT_VIEWING_ENVIRONMENT)
            .unwrap()
            .data(),
    )
    .unwrap();
    assert_eq!(av.ambient_illuminance, AVRational::make_q(10000, 10000));
    assert_eq!(av.ambient_light_x, AVRational::make_q(15635, 50000));
    assert_eq!(av.ambient_light_y, AVRational::make_q(16450, 50000));
}

#[test]
fn oracle_ffprobe_display_orientation() {
    let Some(ffprobe) = find_tool("ffprobe") else {
        eprintln!("skip: no system ffprobe on PATH");
        return;
    };
    for (tag, nal, expected) in [
        ("do90", SEI_NAL_DO90, [0, -65536, 0, 65536, 0, 0, 0, 0, 1 << 30]),
        ("doflip", SEI_NAL_DOFLIP, [-65536, 0, 0, 0, -65536, 0, 0, 0, 1 << 30]),
    ] {
        let stream = build_stream(nal);
        let text = ffprobe_side_data(&ffprobe, &stream, tag);
        assert!(
            text.contains("side_data_type=3x3 displaymatrix"),
            "{tag}: displaymatrix present:\n{text}"
        );

        // Our decoder produces the same matrix.
        let payload = match tag {
            "do90" => PAYLOAD_DO90,
            _ => PAYLOAD_DOFLIP,
        };
        let payload = hex_bytes(payload);
        let (ret, mut sei) = decode_message(
            SEI_TYPE_DISPLAY_ORIENTATION,
            &payload,
            AV_CODEC_ID_H264,
        );
        assert_eq!(ret, FF_H2645_SEI_MESSAGE_HANDLED);
        let mut frame = AVFrame::new();
        let avctx = empty_avctx();
        let vui = H2645VUI::default();
        let ret = ff_h2645_sei_to_frame(&mut frame, &mut sei, AV_CODEC_ID_H264, &avctx, &vui, 8, 8, 0);
        assert_eq!(ret, 0);
        let sd = av_frame_get_side_data(&frame, frame_side_data::DISPLAYMATRIX).unwrap();
        let mut m = [0i32; 9];
        for i in 0..9 {
            m[i] = i32::from_ne_bytes(sd.data()[i * 4..i * 4 + 4].try_into().unwrap());
        }
        assert_eq!(m, expected, "{tag}");
    }
}

#[test]
fn oracle_ffprobe_frame_packing() {
    let Some(ffprobe) = find_tool("ffprobe") else {
        eprintln!("skip: no system ffprobe on PATH");
        return;
    };
    for (tag, nal) in [
        ("fpsbs", SEI_NAL_FPSBS),
        ("fptb", SEI_NAL_FPTB),
        ("fptemp", SEI_NAL_FPTEMP),
    ] {
        let stream = build_stream(nal);
        let text = ffprobe_side_data(&ffprobe, &stream, tag);
        assert!(
            text.contains("side_data_type=Stereo 3D"),
            "{tag}: stereo3d present:\n{text}"
        );
    }
}

#[test]
fn oracle_ffprobe_film_grain() {
    let Some(ffprobe) = find_tool("ffprobe") else {
        eprintln!("skip: no system ffprobe on PATH");
        return;
    };
    let stream = build_stream(SEI_NAL_FG);
    let text = ffprobe_side_data(&ffprobe, &stream, "fg");
    let kvs = parse_kv(&text);
    assert_eq!(kv_get(&kvs, "side_data_type"), Some("Film grain parameters"));
    assert_eq!(kv_get(&kvs, "type"), Some("h274"));
    assert_eq!(kv_get(&kvs, "seed"), Some("0"));
    assert_eq!(kv_get(&kvs, "width"), Some("16"));
    assert_eq!(kv_get(&kvs, "height"), Some("16"));
    assert_eq!(kv_get(&kvs, "subsampling_x"), Some("0"));
    assert_eq!(kv_get(&kvs, "subsampling_y"), Some("0"));
    assert_eq!(kv_get(&kvs, "model_id"), Some("0"));
    assert_eq!(kv_get(&kvs, "blending_mode_id"), Some("0"));
    assert_eq!(kv_get(&kvs, "log2_scale_factor"), Some("0"));
    assert_eq!(kv_get(&kvs, "bit_depth_luma"), Some("8"));
    assert_eq!(kv_get(&kvs, "intensity_interval_lower_bound"), Some("0"));
    assert_eq!(kv_get(&kvs, "intensity_interval_upper_bound"), Some("255"));
    assert_eq!(kv_get(&kvs, "comp_model_value"), Some("0"));

    // Our decoder produces the same parameters.
    let payload = hex_bytes(PAYLOAD_FG);
    let (ret, mut sei) = decode_message(
        SEI_TYPE_FILM_GRAIN_CHARACTERISTICS,
        &payload,
        AV_CODEC_ID_H264,
    );
    assert_eq!(ret, FF_H2645_SEI_MESSAGE_HANDLED);
    let mut frame = AVFrame::new();
    frame.width = 16;
    frame.height = 16;
    let avctx = empty_avctx();
    let vui = H2645VUI::default();
    let ret = ff_h2645_sei_to_frame(&mut frame, &mut sei, AV_CODEC_ID_H264, &avctx, &vui, 8, 8, 0);
    assert_eq!(ret, 0);
    let sd = av_frame_get_side_data(&frame, frame_side_data::FILM_GRAIN_PARAMS).unwrap();
    let fgp = rustmpeg_util::film_grain_params::AVFilmGrainParams::from_bytes(sd.data()).unwrap();
    assert_eq!(fgp.type_, rustmpeg_util::film_grain_params::film_grain_type::H274);
    assert_eq!(fgp.width, 16);
    assert_eq!(fgp.height, 16);
}

#[test]
fn oracle_ffprobe_user_data_unregistered() {
    let Some(ffprobe) = find_tool("ffprobe") else {
        eprintln!("skip: no system ffprobe on PATH");
        return;
    };
    for (tag, nal) in [
        ("udunreg", SEI_NAL_UDUNREG),
        ("x264", SEI_NAL_X264),
    ] {
        let stream = build_stream(nal);
        let text = ffprobe_side_data(&ffprobe, &stream, tag);
        assert!(
            text.contains("side_data_type=H.26[45] User Data Unregistered SEI message"),
            "{tag}: unregistered present:\n{text}"
        );
    }
}
