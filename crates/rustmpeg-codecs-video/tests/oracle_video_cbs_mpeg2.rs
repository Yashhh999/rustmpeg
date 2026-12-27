//! Oracle tests for `cbs_mpeg2` — the Rust port of `libavcodec/cbs_mpeg2.c`
//! + `cbs_mpeg2_syntax_template.c` + `cbs_mpeg2.h` (FFmpeg release/9.1).
//!
//! # Coverage
//!
//! * Byte-exact read -> write round-trips of whole elementary streams
//!   (single- and multi-access-unit), both the ffmpeg-generated streams and
//!   hand-crafted streams exercising every extension type (sequence display,
//!   quant matrix, picture display, picture coding, composite display),
//!   user data, picture/slice extra information, the slice extension flag,
//!   field pictures, B/P pictures, `vertical_size > 2800` and the
//!   `load_chroma_intra_quantiser_matrix` quirk.
//! * A live oracle: system `ffmpeg -bsf:v mpeg2_metadata` (a pure CBS
//!   read/write pass) output compared byte-exact against our read -> write.
//! * A live trace oracle: system `ffmpeg -bsf:v trace_headers` syntax-element
//!   traces compared line-by-line against our `ff_cbs_trace_*` output.
//! * Field-level known-answer tests on the hand-crafted fixtures.
//! * `avpriv_find_start_code` / `cbs_mpeg2_split_fragment` edge cases
//!   (trailing sequence end, padding zeroes, no start code).
//! * Error paths: unsupported extension ID (`AVERROR_PATCHWELCOME`),
//!   sequence error unit passthrough (`AVERROR_ENOSYS` -> bitstream-only),
//!   truncated / empty / no-start-code input.
//! * Packet / extradata CBS entry points (`ff_cbs_read_packet`,
//!   `ff_cbs_write_packet`, `ff_cbs_read_extradata`, `ff_cbs_write_extradata`).
//!
//! The fixtures are embedded hex (`.hex` files next to this test), so the
//! tests are standalone; the ffmpeg cross-checks skip (pass) when no real
//! ffmpeg 9.1 binary is found on `PATH` (binaries whose `-version` mentions
//! "rustmpeg" are skipped).

use std::path::PathBuf;
use std::process::Command;
use std::sync::Mutex;

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_MPEG2VIDEO;
use rustmpeg_util::error::{AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME};
use rustmpeg_util::log::{av_log_set_callback, AV_LOG_TRACE};

use rustmpeg_codecs_video::cbs::{
    CbsUnitTypeSpec, CodedBitstreamFragment, CodedBitstreamType, ff_cbs_read, ff_cbs_read_extradata,
    ff_cbs_read_packet, ff_cbs_write_extradata, ff_cbs_write_fragment_data, ff_cbs_write_packet,
    CBS_UNIT_TYPE_RANGE,
};
use rustmpeg_codecs_video::cbs_mpeg2::*;

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

fn hex_bytes(s: &str) -> Vec<u8> {
    let s: String = s.split_whitespace().collect();
    (0..s.len() / 2)
        .map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap())
        .collect()
}

/// Walk `PATH` for `ffmpeg`/`ffprobe`, skipping any binary whose `-version`
/// output mentions "rustmpeg".  Returns the first real ffmpeg.
fn find_real_ffmpeg() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("FFMPEG") {
        return Some(PathBuf::from(p));
    }
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        for name in ["ffmpeg.exe", "ffmpeg", "ffprobe.exe", "ffprobe"] {
            let cand = dir.join(name);
            if !cand.is_file() {
                continue;
            }
            let ok = Command::new(&cand)
                .arg("-version")
                .output()
                .map(|o| {
                    let text = String::from_utf8_lossy(&o.stdout);
                    let text2 = String::from_utf8_lossy(&o.stderr);
                    let all = format!("{text}{text2}");
                    !all.contains("rustmpeg") && all.contains("ffmpeg version")
                })
                .unwrap_or(false);
            if ok {
                return Some(cand);
            }
        }
    }
    None
}

fn ffmpeg_version(bin: &std::path::Path) -> Option<String> {
    let o = Command::new(bin).arg("-version").output().ok()?;
    let text = String::from_utf8_lossy(&o.stdout);
    text.lines().next().map(|l| l.to_string())
}

/// A unique temp directory for the ffmpeg oracle runs.  Each call gets a
/// distinct directory so the metadata and trace oracle tests (which run in
/// parallel) cannot clobber each other's fixture files.
fn oracle_dir() -> PathBuf {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static COUNTER: AtomicUsize = AtomicUsize::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "rustmpeg_cbs_mpeg2_oracle_{}_{}",
        std::process::id(),
        n
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

// ---------------------------------------------------------------------------
// fixtures (embedded hex)
// ---------------------------------------------------------------------------

/// ffmpeg 9.1 mpeg2video encoder, 1 I-frame, 64x48 yuv420p (1256 bytes).
const ONE_I: &str = include_str!("cbs_mpeg2_one_i.hex");
/// ffmpeg 9.1 mpeg2video encoder, 5 frames I/P/B, 64x48 yuv420p (1978 bytes).
const MULTI: &str = include_str!("cbs_mpeg2_multi.hex");
/// ffmpeg 9.1 mpeg2video encoder, 8 interlaced frames (3156 bytes).
const INTERLACED: &str = include_str!("cbs_mpeg2_interlaced.hex");
/// ffmpeg 9.1 mpeg2video encoder, 8 frames 4:2:2 (1823 bytes).
const YUV422: &str = include_str!("cbs_mpeg2_yuv422.hex");
/// Hand-crafted: every extension type + user data + extra information.
const RICH: &str = include_str!("cbs_mpeg2_rich.hex");
const RICH_PROG: &str = include_str!("cbs_mpeg2_rich_prog.hex");
const FIELD_PIC: &str = include_str!("cbs_mpeg2_field_pic.hex");
const SLICE_EXT: &str = include_str!("cbs_mpeg2_slice_ext.hex");
const COMPOSITE: &str = include_str!("cbs_mpeg2_composite.hex");
const NO_COLOUR_DESC: &str = include_str!("cbs_mpeg2_no_colour_desc.hex");
const BIG_VERTICAL: &str = include_str!("cbs_mpeg2_big_vertical.hex");
const B_PICTURE: &str = include_str!("cbs_mpeg2_b_picture.hex");
const QUANT_TRAP: &str = include_str!("cbs_mpeg2_quant_trap.hex");

fn fx(hex: &str) -> Vec<u8> {
    hex_bytes(hex)
}

/// Read a whole elementary stream as one fragment and write it back.
fn roundtrip(data: &[u8]) -> (CodedBitstreamFragment, Vec<u8>) {
    let mut ctx = ff_cbs_init_mpeg2(Some("oracle")).expect("init");
    let mut frag = CodedBitstreamFragment::default();
    let err = ff_cbs_read(&mut ctx, &mut frag, None, data);
    assert_eq!(err, 0, "read failed: {err} ({})", rustmpeg_util::error::av_err2str(err));
    let err = ff_cbs_write_fragment_data(&mut ctx, &mut frag);
    assert_eq!(err, 0, "write failed: {err} ({})", rustmpeg_util::error::av_err2str(err));
    let out = frag.data().to_vec();
    (frag, out)
}

fn assert_roundtrip(name: &str, hex: &str) {
    let data = fx(hex);
    let (frag, out) = roundtrip(&data);
    assert!(!frag.units.is_empty(), "{name}: no units");
    assert_eq!(out, data, "{name}: round-trip is not byte-exact");
}

// ---------------------------------------------------------------------------
// byte-exact round-trips
// ---------------------------------------------------------------------------

#[test]
fn roundtrip_one_i() {
    assert_roundtrip("one_i", ONE_I);
}

#[test]
fn roundtrip_multi() {
    assert_roundtrip("multi", MULTI);
}

#[test]
fn roundtrip_interlaced() {
    assert_roundtrip("interlaced", INTERLACED);
}

#[test]
fn roundtrip_yuv422() {
    assert_roundtrip("yuv422", YUV422);
}

#[test]
fn roundtrip_rich() {
    assert_roundtrip("rich", RICH);
}

#[test]
fn roundtrip_rich_prog() {
    assert_roundtrip("rich_prog", RICH_PROG);
}

#[test]
fn roundtrip_field_pic() {
    assert_roundtrip("field_pic", FIELD_PIC);
}

#[test]
fn roundtrip_slice_ext() {
    assert_roundtrip("slice_ext", SLICE_EXT);
}

#[test]
fn roundtrip_composite() {
    assert_roundtrip("composite", COMPOSITE);
}

#[test]
fn roundtrip_no_colour_desc() {
    assert_roundtrip("no_colour_desc", NO_COLOUR_DESC);
}

#[test]
fn roundtrip_big_vertical() {
    assert_roundtrip("big_vertical", BIG_VERTICAL);
}

#[test]
fn roundtrip_b_picture() {
    assert_roundtrip("b_picture", B_PICTURE);
}

#[test]
fn roundtrip_quant_trap() {
    // The load_chroma_intra_quantiser_matrix quirk overwrites the luma
    // matrix, so read -> write canonicalises (matches ffmpeg, see the
    // metadata oracle below).  The output is still a valid stream.
    let data = fx(QUANT_TRAP);
    let (frag, out) = roundtrip(&data);
    assert!(!frag.units.is_empty());
    assert_ne!(out, data, "quant_trap: expected canonicalisation");
    // The canonicalised output round-trips to itself.
    let (_, out2) = roundtrip(&out);
    assert_eq!(out2, out, "quant_trap: canonical form is not stable");
}

// ---------------------------------------------------------------------------
// field-level known answers (hand-crafted rich fixture)
// ---------------------------------------------------------------------------

#[test]
fn rich_fields() {
    let data = fx(RICH);
    let (frag, _) = roundtrip(&data);
    let units: Vec<u32> = frag.units.iter().map(|u| u.type_).collect();
    assert_eq!(
        units,
        [
            MPEG2_START_SEQUENCE_HEADER,
            MPEG2_START_USER_DATA,
            MPEG2_START_EXTENSION, // sequence extension
            MPEG2_START_EXTENSION, // sequence display
            MPEG2_START_EXTENSION, // quant matrix
            MPEG2_START_GROUP,
            MPEG2_START_PICTURE,
            MPEG2_START_EXTENSION, // picture coding
            MPEG2_START_EXTENSION, // picture display
            1,                     // slice
            2,
            3,
            MPEG2_START_SEQUENCE_END,
        ]
    );

    // Sequence header.
    let c = frag.units[0]
        .content_as::<MPEG2RawSequenceHeader>()
        .expect("seq header");
    assert_eq!(c.sequence_header_code, 0xb3);
    assert_eq!(c.horizontal_size_value, 64);
    assert_eq!(c.vertical_size_value, 48);
    assert_eq!(c.aspect_ratio_information, 2);
    assert_eq!(c.frame_rate_code, 3);
    assert_eq!(c.bit_rate_value, 0x3_ffff);
    assert_eq!(c.vbv_buffer_size_value, 0x3ff);
    assert_eq!(c.load_intra_quantiser_matrix, 1);
    assert_eq!(c.intra_quantiser_matrix[0], 1);
    assert_eq!(c.intra_quantiser_matrix[63], 64);
    assert_eq!(c.load_non_intra_quantiser_matrix, 1);
    assert_eq!(c.non_intra_quantiser_matrix[0], 65);
    assert_eq!(c.non_intra_quantiser_matrix[63], 128);

    // User data.
    let c = frag.units[1]
        .content_as::<MPEG2RawUserData>()
        .expect("user data");
    assert_eq!(c.user_data_start_code, 0xb2);
    assert_eq!(c.user_data_length, 27);
    assert_eq!(&c.user_data[..13], b"Hello, MPEG-2");
    assert_eq!(&c.user_data[24..], &[0, 1, 2]);

    // Sequence extension (unit 2).
    let c = frag.units[2]
        .content_as::<MPEG2RawExtensionData>()
        .expect("seq ext");
    assert_eq!(c.extension_start_code_identifier, MPEG2_EXTENSION_SEQUENCE as u8);
    let d = match &c.data {
        MPEG2RawExtensionDataUnion::Sequence(d) => d,
        _ => panic!("wrong variant"),
    };
    assert_eq!(d.profile_and_level_indication, 0x48);
    assert_eq!(d.progressive_sequence, 1);
    assert_eq!(d.chroma_format, 1);

    // Sequence display extension (unit 3).
    let c = frag.units[3]
        .content_as::<MPEG2RawExtensionData>()
        .expect("seq display");
    assert_eq!(c.extension_start_code_identifier, MPEG2_EXTENSION_SEQUENCE_DISPLAY as u8);
    let d = match &c.data {
        MPEG2RawExtensionDataUnion::SequenceDisplay(d) => d,
        _ => panic!("wrong variant"),
    };
    assert_eq!(d.video_format, 3);
    assert_eq!(d.colour_description, 1);
    assert_eq!(d.colour_primaries, 1);
    assert_eq!(d.transfer_characteristics, 2);
    assert_eq!(d.matrix_coefficients, 2);
    assert_eq!(d.display_horizontal_size, 64);
    assert_eq!(d.display_vertical_size, 48);

    // Quant matrix extension (unit 4).
    let c = frag.units[4]
        .content_as::<MPEG2RawExtensionData>()
        .expect("quant matrix");
    assert_eq!(c.extension_start_code_identifier, MPEG2_EXTENSION_QUANT_MATRIX as u8);
    let d = match &c.data {
        MPEG2RawExtensionDataUnion::QuantMatrix(d) => d,
        _ => panic!("wrong variant"),
    };
    assert_eq!(d.load_intra_quantiser_matrix, 1);
    assert_eq!(d.intra_quantiser_matrix[0], 1);
    assert_eq!(d.load_non_intra_quantiser_matrix, 1);
    assert_eq!(d.non_intra_quantiser_matrix[0], 2);
    assert_eq!(d.load_chroma_intra_quantiser_matrix, 0);
    assert_eq!(d.load_chroma_non_intra_quantiser_matrix, 1);
    assert_eq!(d.chroma_non_intra_quantiser_matrix[0], 4);

    // GOP header (unit 5).
    let c = frag.units[5]
        .content_as::<MPEG2RawGroupOfPicturesHeader>()
        .expect("gop");
    assert_eq!(c.group_start_code, 0xb8);
    assert_eq!(c.time_code, 0x000800);
    assert_eq!(c.closed_gop, 1);
    assert_eq!(c.broken_link, 0);

    // Picture header (unit 6) with extra information.
    let c = frag.units[6]
        .content_as::<MPEG2RawPictureHeader>()
        .expect("picture");
    assert_eq!(c.picture_start_code, 0x00);
    assert_eq!(c.temporal_reference, 0);
    assert_eq!(c.picture_coding_type, 1);
    assert_eq!(c.vbv_delay, 0xffff);
    assert_eq!(c.extra_information_picture.extra_information_length, 2);
    assert_eq!(c.extra_information_picture.extra_information, [0xde, 0xad]);

    // Picture coding extension (unit 7).
    let c = frag.units[7]
        .content_as::<MPEG2RawExtensionData>()
        .expect("pic coding");
    assert_eq!(c.extension_start_code_identifier, MPEG2_EXTENSION_PICTURE_CODING as u8);
    let d = match &c.data {
        MPEG2RawExtensionDataUnion::PictureCoding(d) => d,
        _ => panic!("wrong variant"),
    };
    assert_eq!(d.f_code, [[0xf, 0xf], [0xf, 0xf]]);
    assert_eq!(d.picture_structure, 3);
    assert_eq!(d.repeat_first_field, 1);
    assert_eq!(d.top_field_first, 1);
    assert_eq!(d.progressive_frame, 1);

    // Picture display extension (unit 8): progressive + repeat_first_field +
    // top_field_first -> 3 frame centre offsets.
    let c = frag.units[8]
        .content_as::<MPEG2RawExtensionData>()
        .expect("pic display");
    assert_eq!(c.extension_start_code_identifier, MPEG2_EXTENSION_PICTURE_DISPLAY as u8);
    let d = match &c.data {
        MPEG2RawExtensionDataUnion::PictureDisplay(d) => d,
        _ => panic!("wrong variant"),
    };
    assert_eq!(d.frame_centre_horizontal_offset, [0, -1, 2]);
    assert_eq!(d.frame_centre_vertical_offset, [0, 1, -2]);

    // Slices (units 9..11).
    let c = frag.units[9].content_as::<MPEG2RawSlice>().expect("slice 1");
    assert_eq!(c.header.slice_vertical_position, 1);
    assert_eq!(c.header.quantiser_scale_code, 5);
    assert_eq!(c.header.extra_information_slice.extra_information_length, 2);
    assert_eq!(c.header.extra_information_slice.extra_information, [0x01, 0x02]);
    assert!(c.data.is_some());
    let c = frag.units[10].content_as::<MPEG2RawSlice>().expect("slice 2");
    assert_eq!(c.header.slice_vertical_position, 2);
    assert_eq!(c.header.quantiser_scale_code, 7);
    let c = frag.units[11].content_as::<MPEG2RawSlice>().expect("slice 3");
    assert_eq!(c.header.slice_vertical_position, 3);
    assert_eq!(c.header.quantiser_scale_code, 9);

    // Sequence end (unit 12).
    let c = frag.units[12]
        .content_as::<MPEG2RawSequenceEnd>()
        .expect("seq end");
    assert_eq!(c.sequence_end_code, 0xb7);

    // Context state after reading.
    let mut ctx = ff_cbs_init_mpeg2(None).unwrap();
    let mut frag2 = CodedBitstreamFragment::default();
    assert_eq!(ff_cbs_read(&mut ctx, &mut frag2, None, &data), 0);
    let mpeg2 = ctx.priv_data_as::<CodedBitstreamMPEG2Context>().unwrap();
    assert_eq!(mpeg2.horizontal_size, 64);
    assert_eq!(mpeg2.vertical_size, 48);
    assert_eq!(mpeg2.progressive_sequence, 1);
    assert_eq!(mpeg2.number_of_frame_centre_offsets, 3);
}

#[test]
fn field_pic_offsets() {
    // progressive_sequence=0, picture_structure=1 (top field) -> 1 offset.
    // Units: seq_hdr, seq_ext, picture, pic_coding, pic_display, slice, seq_end.
    let data = fx(FIELD_PIC);
    let (frag, _) = roundtrip(&data);
    let c = frag.units[4]
        .content_as::<MPEG2RawExtensionData>()
        .expect("pic display");
    let d = match &c.data {
        MPEG2RawExtensionDataUnion::PictureDisplay(d) => d,
        _ => panic!("wrong variant"),
    };
    assert_eq!(d.frame_centre_horizontal_offset[0], 0);
    assert_eq!(d.frame_centre_vertical_offset[0], 0);
}

#[test]
fn slice_extension_fields() {
    // Units: seq_hdr, seq_ext, picture, pic_coding, slice, seq_end.
    let data = fx(SLICE_EXT);
    let (frag, _) = roundtrip(&data);
    let c = frag.units[4].content_as::<MPEG2RawSlice>().expect("slice");
    assert_eq!(c.header.slice_extension_flag, 1);
    assert_eq!(c.header.intra_slice, 1);
    assert_eq!(c.header.slice_picture_id_enable, 1);
    assert_eq!(c.header.slice_picture_id, 42);
}

#[test]
fn composite_display_fields() {
    // Units: seq_hdr, seq_ext, picture, pic_coding, slice, seq_end.
    let data = fx(COMPOSITE);
    let (frag, _) = roundtrip(&data);
    let c = frag.units[3]
        .content_as::<MPEG2RawExtensionData>()
        .expect("pic coding");
    let d = match &c.data {
        MPEG2RawExtensionDataUnion::PictureCoding(d) => d,
        _ => panic!("wrong variant"),
    };
    assert_eq!(d.composite_display_flag, 1);
    assert_eq!(d.v_axis, 1);
    assert_eq!(d.field_sequence, 3);
    assert_eq!(d.sub_carrier, 1);
    assert_eq!(d.burst_amplitude, 100);
    assert_eq!(d.sub_carrier_phase, 200);
}

#[test]
fn no_colour_desc_infers_2() {
    // Units: seq_hdr, seq_ext, seq_display, gop, picture, pic_coding, slice,
    // seq_end.
    let data = fx(NO_COLOUR_DESC);
    let (frag, _) = roundtrip(&data);
    let c = frag.units[2]
        .content_as::<MPEG2RawExtensionData>()
        .expect("seq display");
    let d = match &c.data {
        MPEG2RawExtensionDataUnion::SequenceDisplay(d) => d,
        _ => panic!("wrong variant"),
    };
    assert_eq!(d.colour_description, 0);
    assert_eq!(d.colour_primaries, 2);
    assert_eq!(d.transfer_characteristics, 2);
    assert_eq!(d.matrix_coefficients, 2);
}

#[test]
fn big_vertical_slice_extension() {
    // vertical_size = 2816 > 2800 -> slice_vertical_position_extension.
    // Units: seq_hdr, seq_ext, picture, pic_coding, slice 1, slice 175,
    // seq_end.
    let data = fx(BIG_VERTICAL);
    let (frag, _) = roundtrip(&data);
    let c = frag.units[4].content_as::<MPEG2RawSlice>().expect("slice 1");
    assert_eq!(c.header.slice_vertical_position, 1);
    assert_eq!(c.header.slice_vertical_position_extension, 0);
    let c = frag.units[5].content_as::<MPEG2RawSlice>().expect("slice 175");
    assert_eq!(c.header.slice_vertical_position, 175);
    assert_eq!(c.header.slice_vertical_position_extension, 1);
}

#[test]
fn b_picture_fields() {
    // Units: seq_hdr, seq_ext, gop, I picture, I coding, I slice, B picture,
    // B coding, B slice, P picture, P coding, P slice, seq_end.
    let data = fx(B_PICTURE);
    let (frag, _) = roundtrip(&data);
    let c = frag.units[3].content_as::<MPEG2RawPictureHeader>().expect("I");
    assert_eq!(c.picture_coding_type, 1);
    let c = frag.units[6].content_as::<MPEG2RawPictureHeader>().expect("B");
    assert_eq!(c.picture_coding_type, 3);
    assert_eq!(c.full_pel_forward_vector, 1);
    assert_eq!(c.forward_f_code, 3);
    assert_eq!(c.full_pel_backward_vector, 1);
    assert_eq!(c.backward_f_code, 3);
    let c = frag.units[9].content_as::<MPEG2RawPictureHeader>().expect("P");
    assert_eq!(c.picture_coding_type, 2);
    assert_eq!(c.full_pel_forward_vector, 0);
    assert_eq!(c.forward_f_code, 2);
}

#[test]
fn quant_trap_luma_overwrite() {
    // load_chroma_intra_quantiser_matrix=1 reads into intra_quantiser_matrix
    // (the release/9.1 quirk): the chroma-intra values land in the luma
    // matrix and chroma_intra_quantiser_matrix stays zero.
    let data = fx(QUANT_TRAP);
    let (frag, _) = roundtrip(&data);
    let c = frag.units[2]
        .content_as::<MPEG2RawExtensionData>()
        .expect("quant matrix");
    let d = match &c.data {
        MPEG2RawExtensionDataUnion::QuantMatrix(d) => d,
        _ => panic!("wrong variant"),
    };
    assert_eq!(d.load_intra_quantiser_matrix, 1);
    assert_eq!(d.load_chroma_intra_quantiser_matrix, 1);
    for i in 0..64 {
        // The chroma-intra read overwrites the luma matrix (release/9.1
        // quirk), so intra holds the chroma-intra values (i + 3).
        assert_eq!(d.intra_quantiser_matrix[i], (i + 3) as u8, "intra[{i}]");
        assert_eq!(d.chroma_intra_quantiser_matrix[i], 0, "chroma_intra[{i}]");
    }
}

// ---------------------------------------------------------------------------
// avpriv_find_start_code / split_fragment edge cases
// ---------------------------------------------------------------------------

#[test]
fn find_start_code_known_answers() {
    // Start code at 0.
    let data = hex_bytes("000001b3 0102");
    let mut state = u32::MAX;
    assert_eq!(avpriv_find_start_code(&data, 0, data.len(), &mut state), 4);
    assert_eq!(state, 0x0000_01b3);

    // Start code after a prefix.
    let data = hex_bytes("aabbcc 000001b8 0102");
    let mut state = u32::MAX;
    assert_eq!(avpriv_find_start_code(&data, 0, data.len(), &mut state), 7);
    assert_eq!(state, 0x0000_01b8);

    // No start code: returns end, state is the last 4 bytes.
    let data = hex_bytes("0102030405");
    let mut state = u32::MAX;
    assert_eq!(avpriv_find_start_code(&data, 0, data.len(), &mut state), 5);
    assert_ne!(state >> 8, 0x000001);

    // Empty input.
    let data: [u8; 0] = [];
    let mut state = u32::MAX;
    assert_eq!(avpriv_find_start_code(&data, 0, 0, &mut state), 0);

    // pos == end.
    let data = hex_bytes("000001b3");
    let mut state = u32::MAX;
    assert_eq!(avpriv_find_start_code(&data, 4, 4, &mut state), 4);
}

#[test]
fn split_trailing_sequence_end() {
    // A Sequence End at the very end of the fragment becomes a 1-byte unit
    // and the previous unit excludes the start code (the start_code reset
    // trap in cbs_mpeg2_split_fragment).
    let data = hex_bytes("000001b3 04003023ffffe018 000001b7");
    let mut ctx = ff_cbs_init_mpeg2(None).unwrap();
    let mut frag = CodedBitstreamFragment::default();
    assert_eq!(ff_cbs_read(&mut ctx, &mut frag, None, &data), 0);
    assert_eq!(frag.nb_units, 2);
    assert_eq!(frag.units[0].type_, MPEG2_START_SEQUENCE_HEADER);
    assert_eq!(frag.units[0].data(), &hex_bytes("b304003023ffffe018"));
    assert_eq!(frag.units[1].type_, MPEG2_START_SEQUENCE_END);
    assert_eq!(frag.units[1].data(), &[0xb7]);
}

#[test]
fn split_padding_zeroes() {
    // Extra zero bytes before the next start code are kept in the previous
    // unit ("including any padding zeroes").
    let data = hex_bytes("000001b3 04003023ffffe018 0000 000001b7");
    let mut ctx = ff_cbs_init_mpeg2(None).unwrap();
    let mut frag = CodedBitstreamFragment::default();
    assert_eq!(ff_cbs_read(&mut ctx, &mut frag, None, &data), 0);
    assert_eq!(frag.nb_units, 2);
    // The sequence header unit includes the two padding zero bytes.
    assert_eq!(
        frag.units[0].data(),
        &hex_bytes("b304003023ffffe0180000")
    );
    assert_eq!(frag.units[1].data(), &[0xb7]);
}

#[test]
fn split_no_start_code() {
    let data = hex_bytes("0102030405");
    let mut ctx = ff_cbs_init_mpeg2(None).unwrap();
    let mut frag = CodedBitstreamFragment::default();
    assert_eq!(
        ff_cbs_read(&mut ctx, &mut frag, None, &data),
        AVERROR_INVALIDDATA
    );
}

#[test]
fn split_empty_input() {
    let mut ctx = ff_cbs_init_mpeg2(None).unwrap();
    let mut frag = CodedBitstreamFragment::default();
    assert_eq!(
        ff_cbs_read(&mut ctx, &mut frag, None, &[]),
        AVERROR_INVALIDDATA
    );
}

// ---------------------------------------------------------------------------
// error paths
// ---------------------------------------------------------------------------

#[test]
fn unsupported_extension_id() {
    // B5 04 (copyright extension) -> AVERROR_PATCHWELCOME.
    let data = hex_bytes("000001b5 40000000");
    let mut ctx = ff_cbs_init_mpeg2(None).unwrap();
    let mut frag = CodedBitstreamFragment::default();
    assert_eq!(
        ff_cbs_read(&mut ctx, &mut frag, None, &data),
        AVERROR_PATCHWELCOME
    );
}

#[test]
fn sequence_error_unit_passthrough() {
    // 0xB4 is not in the unit type table: read_unit returns ENOSYS, the
    // framework keeps the bitstream-only unit; write passes it through.
    let data = hex_bytes("000001b4 01020304");
    let mut ctx = ff_cbs_init_mpeg2(None).unwrap();
    let mut frag = CodedBitstreamFragment::default();
    assert_eq!(ff_cbs_read(&mut ctx, &mut frag, None, &data), 0);
    assert_eq!(frag.nb_units, 1);
    assert!(frag.units[0]
        .content_as::<MPEG2RawSequenceHeader>()
        .is_none());
    assert_eq!(ff_cbs_write_fragment_data(&mut ctx, &mut frag), 0);
    assert_eq!(frag.data(), data.as_slice());
}

#[test]
fn write_unimplemented_start_code() {
    // A bitstream-only unit whose type has no writer (0xB4) is skipped by
    // ff_cbs_write_fragment_data; a decomposed unit with an unknown type
    // cannot occur through the framework.  Exercise the writer directly by
    // hand: a unit with content but type 0xb4.
    let mut ctx = ff_cbs_init_mpeg2(None).unwrap();
    let mut frag = CodedBitstreamFragment::default();
    let data = hex_bytes("000001b4 01020304");
    assert_eq!(ff_cbs_read(&mut ctx, &mut frag, None, &data), 0);
    // Force content onto the 0xB4 unit so write_unit is reached.
    frag.units[0].content = Some(Box::new(MPEG2RawSequenceEnd::default()));
    let err = ff_cbs_write_fragment_data(&mut ctx, &mut frag);
    assert_eq!(err, AVERROR_PATCHWELCOME);
}

#[test]
fn truncated_slice_header() {
    // A slice unit with no bits after the start code: the header read fails.
    let data = hex_bytes("000001 01");
    let mut ctx = ff_cbs_init_mpeg2(None).unwrap();
    let mut frag = CodedBitstreamFragment::default();
    let err = ff_cbs_read(&mut ctx, &mut frag, None, &data);
    assert_eq!(err, AVERROR_INVALIDDATA);
}

#[test]
fn slice_header_consuming_all_bits() {
    // A slice header that consumes exactly all bits is rejected
    // (if (!get_bits_left(&gbc)) return AVERROR_INVALIDDATA).
    // 8 (svp) + 5 (quant) + 1+1+1+6 (slice extension) + 9 (one extra
    // information pair) + 1 (final marker) = 32 bits = 4 bytes exactly.
    let mut pbc = rustmpeg_bitstream::PutBitContext::new();
    pbc.put_bits(8, 0x01); // slice_vertical_position
    pbc.put_bits(5, 5); // quantiser_scale_code
    pbc.put_bits(1, 1); // slice_extension_flag
    pbc.put_bits(1, 1); // intra_slice
    pbc.put_bits(1, 1); // slice_picture_id_enable
    pbc.put_bits(6, 0); // slice_picture_id
    pbc.put_bits(1, 1); // extra_bit_slice
    pbc.put_bits(8, 0x01); // extra_information_slice[0]
    pbc.put_bits(1, 0); // extra_bit_slice (final)
    pbc.flush_put_bits();
    let body = pbc.finish();
    assert_eq!(body.len(), 4);
    let mut data = hex_bytes("000001");
    data.extend_from_slice(&body);
    let mut ctx = ff_cbs_init_mpeg2(None).unwrap();
    let mut frag = CodedBitstreamFragment::default();
    let err = ff_cbs_read(&mut ctx, &mut frag, None, &data);
    assert_eq!(err, AVERROR_INVALIDDATA);
}

// ---------------------------------------------------------------------------
// packet / extradata entry points
// ---------------------------------------------------------------------------

#[test]
fn read_write_packet() {
    use rustmpeg_util::AVPacket;
    let data = fx(ONE_I);
    let mut ctx = ff_cbs_init_mpeg2(None).unwrap();
    let mut pkt = AVPacket::new(&data);
    let mut frag = CodedBitstreamFragment::default();
    assert_eq!(ff_cbs_read_packet(&mut ctx, &mut frag, &pkt), 0);
    assert_eq!(frag.nb_units, 8);
    assert_eq!(ff_cbs_write_packet(&mut ctx, &mut pkt, &mut frag), 0);
    assert_eq!(pkt.data(), data.as_slice());
}

#[test]
fn read_write_extradata() {
    use rustmpeg_codec_core::codec_par::AVCodecParameters;
    let data = fx(ONE_I);
    let mut ctx = ff_cbs_init_mpeg2(None).unwrap();
    let mut par = AVCodecParameters::new(0, 0);
    par.extradata = data.clone();
    let mut frag = CodedBitstreamFragment::default();
    assert_eq!(ff_cbs_read_extradata(&mut ctx, &mut frag, &par), 0);
    assert_eq!(frag.nb_units, 8);
    let mut out_par = AVCodecParameters::new(0, 0);
    assert_eq!(ff_cbs_write_extradata(&mut ctx, &mut out_par, &mut frag), 0);
    assert_eq!(out_par.extradata, data);
}

// ---------------------------------------------------------------------------
// live ffmpeg 9.1 oracle: mpeg2_metadata (pure CBS read/write pass)
// ---------------------------------------------------------------------------

fn run_ffmpeg(bin: &std::path::Path, args: &[String]) -> (i32, String) {
    let out = Command::new(bin).args(args).output().unwrap();
    let stderr = String::from_utf8_lossy(&out.stderr).to_string();
    (out.status.code().unwrap_or(-1), stderr)
}

#[test]
fn ffmpeg_mpeg2_metadata_oracle() {
    let Some(bin) = find_real_ffmpeg() else {
        eprintln!("ffmpeg_mpeg2_metadata_oracle: no real ffmpeg on PATH, skipping");
        return;
    };
    let ver = ffmpeg_version(&bin).unwrap_or_default();
    eprintln!("ffmpeg_mpeg2_metadata_oracle: using {bin:?} ({ver})");
    if !ver.contains("ffmpeg version 9.1") {
        eprintln!("  not ffmpeg 9.1, skipping");
        return;
    }
    let dir = oracle_dir();
    let fixtures = [
        ("one_i", ONE_I),
        ("multi", MULTI),
        ("interlaced", INTERLACED),
        ("yuv422", YUV422),
        ("rich", RICH),
        ("rich_prog", RICH_PROG),
        ("field_pic", FIELD_PIC),
        ("slice_ext", SLICE_EXT),
        ("composite", COMPOSITE),
        ("no_colour_desc", NO_COLOUR_DESC),
        ("big_vertical", BIG_VERTICAL),
        ("b_picture", B_PICTURE),
        ("quant_trap", QUANT_TRAP),
    ];
    let mut failures = Vec::new();
    for (name, hex) in fixtures {
        let data = fx(hex);
        let in_path = dir.join(format!("{name}.m2v"));
        let out_path = dir.join(format!("{name}.ffmpeg.m2v"));
        std::fs::write(&in_path, &data).unwrap();
        let _ = std::fs::remove_file(&out_path);

        // Our read -> write.
        let (_, ours) = roundtrip(&data);

        // ffmpeg mpeg2_metadata: a pure CBS read/write pass.
        let args: Vec<String> = [
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            in_path.to_str().unwrap(),
            "-c",
            "copy",
            "-bsf:v",
            "mpeg2_metadata",
            "-f",
            "mpeg2video",
            out_path.to_str().unwrap(),
        ]
        .into_iter()
        .map(str::to_string)
        .collect();
        let (rc, stderr) = run_ffmpeg(&bin, &args);
        if rc != 0 {
            failures.push(format!("{name}: ffmpeg rc={rc}: {}", stderr.trim()));
            continue;
        }
        let theirs = std::fs::read(&out_path).unwrap();
        if ours != theirs {
            let n = ours.len().min(theirs.len());
            let mut diff = None;
            for i in 0..n {
                if ours[i] != theirs[i] {
                    diff = Some(i);
                    break;
                }
            }
            failures.push(format!(
                "{name}: mismatch ours={} theirs={} first_diff={:?}",
                ours.len(),
                theirs.len(),
                diff
            ));
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
    assert!(
        failures.is_empty(),
        "mpeg2_metadata oracle mismatches:\n{}",
        failures.join("\n")
    );
}

// ---------------------------------------------------------------------------
// live ffmpeg 9.1 oracle: trace_headers (syntax-element traces)
// ---------------------------------------------------------------------------

static CAPTURE: Mutex<Vec<String>> = Mutex::new(Vec::new());
/// `av_log_set_callback` is process-global; serialize the trace tests.
static TRACE_LOCK: Mutex<()> = Mutex::new(());

fn capture_log(_avcl: Option<&rustmpeg_util::opt::OptObject>, _level: i32, msg: &str) {
    CAPTURE.lock().unwrap().push(msg.to_string());
}

fn capture_clear() {
    CAPTURE.lock().unwrap().clear();
}

fn capture_take() -> Vec<String> {
    std::mem::take(&mut *CAPTURE.lock().unwrap())
}

/// Our trace of a whole-ES read: enable tracing, read, collect the log.
fn our_trace(data: &[u8]) -> Vec<String> {
    let _guard = TRACE_LOCK.lock().unwrap();
    av_log_set_callback(Some(capture_log));
    capture_clear();
    let mut ctx = ff_cbs_init_mpeg2(Some("trace")).unwrap();
    ctx.trace_enable = true;
    ctx.trace_level = AV_LOG_TRACE;
    let mut frag = CodedBitstreamFragment::default();
    assert_eq!(ff_cbs_read(&mut ctx, &mut frag, None, data), 0);
    let msgs = capture_take();
    // Keep only the trace lines (header names / syntax elements).
    msgs.into_iter()
        .map(|m| m.trim_end_matches('\n').to_string())
        .filter(|m| !m.is_empty())
        .collect()
}

/// ffmpeg's trace_headers output, reduced to the packet traces: the
/// extradata block (before the first "Packet:") and the per-packet "Packet:"
/// marker lines are dropped.
fn ffmpeg_trace(data: &[u8], bin: &std::path::Path, dir: &std::path::Path, name: &str) -> Vec<String> {
    let in_path = dir.join(format!("{name}.m2v"));
    std::fs::write(&in_path, data).unwrap();
    let out = Command::new(bin)
        .args(["-hide_banner", "-loglevel", "trace", "-i"])
        .arg(&in_path)
        .args(["-c", "copy", "-bsf:v", "trace_headers", "-f", "null", "-"])
        .output()
        .unwrap_or_else(|e| panic!("run ffmpeg: {e}"));
    let stderr = String::from_utf8_lossy(&out.stderr);
    let mut lines: Vec<String> = Vec::new();
    for l in stderr.lines() {
        if let Some(rest) = l.strip_prefix("[trace_headers @ ")
            && let Some(msg) = rest.split_once("] ")
        {
            lines.push(msg.1.to_string());
        }
    }
    // Drop the extradata block (everything before the first "Packet:").
    if let Some(pos) = lines.iter().position(|l| l.starts_with("Packet:")) {
        lines.drain(..=pos);
    }
    // Drop any remaining per-packet marker lines.
    lines.retain(|l| !l.starts_with("Packet:"));
    lines
}

#[test]
fn ffmpeg_trace_headers_oracle() {
    let Some(bin) = find_real_ffmpeg() else {
        eprintln!("ffmpeg_trace_headers_oracle: no real ffmpeg on PATH, skipping");
        return;
    };
    let ver = ffmpeg_version(&bin).unwrap_or_default();
    eprintln!("ffmpeg_trace_headers_oracle: using {bin:?} ({ver})");
    if !ver.contains("ffmpeg version 9.1") {
        eprintln!("  not ffmpeg 9.1, skipping");
        return;
    }
    let dir = oracle_dir();
    let fixtures = [
        ("one_i", ONE_I),
        ("rich", RICH),
        ("rich_prog", RICH_PROG),
        ("field_pic", FIELD_PIC),
        ("slice_ext", SLICE_EXT),
        ("composite", COMPOSITE),
        ("no_colour_desc", NO_COLOUR_DESC),
        ("big_vertical", BIG_VERTICAL),
        ("b_picture", B_PICTURE),
        ("quant_trap", QUANT_TRAP),
        ("multi", MULTI),
        ("interlaced", INTERLACED),
        ("yuv422", YUV422),
    ];
    let mut failures = Vec::new();
    for (name, hex) in fixtures {
        let data = fx(hex);
        let theirs = ffmpeg_trace(&data, &bin, &dir, name);
        let ours = our_trace(&data);
        if ours != theirs {
            // Find the first differing line for a useful message.
            let n = ours.len().min(theirs.len());
            let mut diff = None;
            for i in 0..n {
                if ours[i] != theirs[i] {
                    diff = Some((i, ours[i].clone(), theirs[i].clone()));
                    break;
                }
            }
            failures.push(format!(
                "{name}: trace mismatch ours={} lines theirs={} lines first_diff={:?}",
                ours.len(),
                theirs.len(),
                diff
            ));
        } else {
            eprintln!(
                "ffmpeg_trace_headers_oracle: {name}: {} trace lines match",
                ours.len()
            );
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
    assert!(
        failures.is_empty(),
        "trace_headers oracle mismatches:\n{}",
        failures.join("\n")
    );
}

// ---------------------------------------------------------------------------
// registration / lifecycle
// ---------------------------------------------------------------------------

#[test]
fn register_and_init() {
    ff_cbs_mpeg2_register();
    ff_cbs_mpeg2_register(); // idempotent
    let ctx = ff_cbs_init_mpeg2(Some("test")).unwrap();
    assert_eq!(ctx.codec.unwrap().codec_id(), AV_CODEC_ID_MPEG2VIDEO);
    assert!(ctx.priv_data_as::<CodedBitstreamMPEG2Context>().is_some());
    let mpeg2 = ctx.priv_data_as::<CodedBitstreamMPEG2Context>().unwrap();
    assert_eq!(mpeg2.horizontal_size, 0);
    assert_eq!(mpeg2.vertical_size, 0);
    assert_eq!(mpeg2.progressive_sequence, 0);
    assert_eq!(mpeg2.number_of_frame_centre_offsets, 0);
}

#[test]
fn unit_type_table() {
    // The descriptor table covers picture, slices, user data, sequence
    // header, extension, sequence end and group; 0xB4 (sequence error) is
    // deliberately absent (ENOSYS passthrough).
    let types = FF_CBS_TYPE_MPEG2.unit_types().unwrap();
    assert_eq!(types.len(), 7);
    assert_eq!(types[0].nb_unit_types, 1);
    assert!(matches!(
        types[0].unit_type,
        CbsUnitTypeSpec::List([MPEG2_START_PICTURE, 0, 0])
    ));
    assert_eq!(types[1].nb_unit_types, CBS_UNIT_TYPE_RANGE);
    assert!(matches!(
        types[1].unit_type,
        CbsUnitTypeSpec::Range { start, end } if start == MPEG2_START_SLICE_MIN && end == MPEG2_START_SLICE_MAX
    ));
    assert_eq!(types[2].content_size, core::mem::size_of::<MPEG2RawUserData>());
    assert_eq!(types[3].content_size, core::mem::size_of::<MPEG2RawSequenceHeader>());
    assert_eq!(types[4].content_size, core::mem::size_of::<MPEG2RawExtensionData>());
    assert_eq!(types[5].content_size, core::mem::size_of::<MPEG2RawSequenceEnd>());
    assert_eq!(types[6].content_size, core::mem::size_of::<MPEG2RawGroupOfPicturesHeader>());
}
