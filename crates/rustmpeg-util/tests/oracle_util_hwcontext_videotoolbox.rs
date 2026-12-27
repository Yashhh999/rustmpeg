//! Oracle test for `rustmpeg_util::hwcontext_videotoolbox` — the
//! `libavutil/hwcontext_videotoolbox.c` (FFmpeg release/9.1) port.
//!
//! # Oracle sources
//!
//! * **Embedded hex fixtures** — the `cv_pix_fmts[]` and
//!   `supported_formats[]` tables transcribed from FFmpeg release/9.1
//!   `libavutil/hwcontext_videotoolbox.c`, and the CoreVideo string
//!   constants / mapping pairs transcribed from Apple's
//!   `CVPixelBuffer.h` / `CVImageBuffer.h` (fourcc values, `CFSTR`
//!   contents) and FFmpeg's `libavutil/pixdesc.c` (the color-name tables
//!   used by the warning logs).  VideoToolbox is Apple-only, so the host
//!   ffmpeg binary cannot exercise these functions; the upstream C source
//!   is the source of truth and is embedded here as hex.
//! * **Real ffmpeg 9.1** — `ffmpeg -hide_banner -pix_fmts` prints one line
//!   per `AVPixFmtDescriptor` in enum-id order (the data lines follow the
//!   `-----` header), so the line index is the `AVPixelFormat` id.  Every
//!   id used by the port is checked against both `av_pix_fmt_name` and the
//!   real binary.  The binary is walked from `PATH`; candidates whose
//!   `-version` mentions "rustmpeg" (the workspace's own build) are
//!   skipped.  `ORACLE_FFMPEG` overrides the path.  If no real ffmpeg is
//!   found the CLI-oracle test is skipped (the fixture tests still run).
//!
//! # Fixture encoding
//!
//! * `CV_PIX_FMTS_HEX` — 22 entries of `(u32 cv_fmt LE, u8 full_range,
//!   i32 pix_fmt LE)` = 198 bytes.
//! * `SUPPORTED_FORMATS_HEX` — 15 `i32 LE` = 60 bytes.
//! * `*_HEX` mapping fixtures — repeated `(i32 LE input, NUL-terminated
//!   ASCII output)`; an empty output encodes `None`.

use std::path::PathBuf;
use std::process::Command;

use rustmpeg_util::error::AVERROR_UNKNOWN;
use rustmpeg_util::frame::AVFrame;
use rustmpeg_util::hwcontext_videotoolbox::*;
use rustmpeg_util::pixfmt::{AV_PIX_FMT_NONE, AV_PIX_FMT_RGB24, AV_PIX_FMT_YUV420P};

// ======================================================================
// embedded hex fixtures (see the module docs for the derivation)
// ======================================================================

/// `cv_pix_fmts[]` — 22 * (u32 LE, u8, i32 LE) = 198 bytes.
const CV_PIX_FMTS_HEX: &str = "30323479000000000030323466010000000079757632000f00000041524742011c0000007630323400170000006630323401170000003830347900e400000036313479009b00000030323478009e00000030326678019e0000007632323400650000006632323401650000003232347800c60000003232667801c60000003232767300ca0000007634343400bc0000006634343401bc0000003434347800c80000003434667801c80000003434767300cc000000737675790001000000363170620091000000";

/// `supported_formats[]` — 15 * i32 LE = 60 bytes.
const SUPPORTED_FORMATS_HEX: &str = "17000000e40000009b000000000000000f0000009e00000065000000c6000000ca000000bc000000c8000000cc000000010000001c00000091000000";

/// Chroma location mapping: (i32 LE, NUL-terminated string) pairs.
const CHROMA_LOC_HEX: &str = "010000004c656674000200000043656e7465720004000000546f700006000000426f74746f6d0003000000546f704c6566740005000000426f74746f6d4c65667400";

/// Color matrix mapping: (i32 LE, NUL-terminated string) pairs; "" = None.
const COLOR_MATRIX_HEX: &str = "0a0000004954555f525f3230323000090000004954555f525f3230323000050000004954555f525f3630315f3400060000004954555f525f3630315f3400010000004954555f525f3730395f320007000000534d5054455f3234304d5f31393935000000000000020000000003000000001200000000ffffffff000400000059436243724d61747269782334000800000059436243724d61747269782338000b00000059436243724d6174726978233131000e00000059436243724d6174726978233134001100000059436243724d617472697823313700";

/// Color primaries mapping: (i32 LE, NUL-terminated string) pairs; "" = None.
const COLOR_PRIMARIES_HEX: &str = "090000004954555f525f3230323000010000004954555f525f3730395f320006000000534d5054455f4300050000004542555f33323133000b0000004443495f5033000c00000050335f44363500160000004542555f33323133000000000000020000000003000000001700000000ffffffff0004000000436f6c6f725072696d617269657323340007000000436f6c6f725072696d617269657323370008000000436f6c6f725072696d61726965732338000a000000436f6c6f725072696d617269657323313000";

/// Color transfer mapping: (i32 LE, NUL-terminated string) pairs; "" = None.
const COLOR_TRC_HEX: &str = "10000000534d5054455f53545f323038345f5051000e0000004954555f525f32303230000f0000004954555f525f3230323000010000004954555f525f3730395f320007000000534d5054455f3234304d5f313939350011000000534d5054455f53545f3432385f3100120000004954555f525f323130305f484c47000400000055736547616d6d61000500000055736547616d6d61000000000000020000000003000000001300000000ffffffff00060000005472616e7366657246756e6374696f6e233600080000004c696e65617200090000005472616e7366657246756e6374696f6e2339000d0000007352474200";

/// `color_space_names[]` (pixdesc.c): (i32 LE, NUL-terminated name) pairs; "" = None.
const COLOR_SPACE_NAMES_HEX: &str = "00000000676272000100000062743730390002000000756e6b6e6f776e0003000000726573657276656400040000006663630005000000627434373062670006000000736d7074653137306d0007000000736d7074653234306d0008000000796367636f00090000006274323032306e63000a00000062743230323063000b000000736d70746532303835000c0000006368726f6d612d646572697665642d6e63000d0000006368726f6d612d646572697665642d63000e0000006963746370000f0000006970742d63320010000000796367636f2d72650011000000796367636f2d726f001200000000ffffffff00";

/// `color_primaries_names[]` + ext (pixdesc.c): (i32 LE, NUL-terminated name) pairs; "" = None.
const COLOR_PRIMARIES_NAMES_HEX: &str = "000000007265736572766564000100000062743730390002000000756e6b6e6f776e00030000007265736572766564000400000062743437306d0005000000627434373062670006000000736d7074653137306d0007000000736d7074653234306d000800000066696c6d0009000000627432303230000a000000736d707465343238000b000000736d707465343331000c000000736d707465343332000d0000000015000000001600000065627533323133001700000000000100007667616d7574000101000000ffffffff00";

/// `color_transfer_names[]` + ext (pixdesc.c): (i32 LE, NUL-terminated name) pairs; "" = None.
const COLOR_TRANSFER_NAMES_HEX: &str = "000000007265736572766564000100000062743730390002000000756e6b6e6f776e00030000007265736572766564000400000062743437306d0005000000627434373062670006000000736d7074653137306d0007000000736d7074653234306d00080000006c696e65617200090000006c6f67313030000a0000006c6f67333136000b00000069656336313936362d322d34000c00000062743133363165000d00000069656336313936362d322d31000e0000006274323032302d3130000f0000006274323032302d31320010000000736d707465323038340011000000736d7074653432380012000000617269622d7374642d62363700130000000000010000766c6f67000101000000ffffffff00";

// ======================================================================
// fixture decoding
// ======================================================================

fn decode_hex(s: &str) -> Vec<u8> {
    assert_eq!(s.len() % 2, 0, "hex fixture has odd length");
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).expect("hex digit"))
        .collect()
}

/// Decode the `cv_pix_fmts[]` fixture into `(cv_fmt, full_range, pix_fmt)`.
fn decode_cv_pix_fmts() -> Vec<(u32, bool, i32)> {
    let bytes = decode_hex(CV_PIX_FMTS_HEX);
    assert_eq!(bytes.len(), 22 * 9, "cv_pix_fmts fixture size");
    let mut out = Vec::with_capacity(22);
    for chunk in bytes.chunks_exact(9) {
        let cv_fmt = u32::from_le_bytes(chunk[0..4].try_into().unwrap());
        let full_range = chunk[4] != 0;
        let pix_fmt = i32::from_le_bytes(chunk[5..9].try_into().unwrap());
        out.push((cv_fmt, full_range, pix_fmt));
    }
    out
}

/// Decode the `supported_formats[]` fixture.
fn decode_supported_formats() -> Vec<i32> {
    let bytes = decode_hex(SUPPORTED_FORMATS_HEX);
    assert_eq!(bytes.len(), 15 * 4, "supported_formats fixture size");
    bytes
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

/// Decode a `(i32 LE, NUL-terminated ASCII)` pair fixture; an empty output
/// is `None`.
fn decode_i32_str_pairs(hex: &str) -> Vec<(i32, Option<String>)> {
    let bytes = decode_hex(hex);
    let mut out = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        assert!(i + 4 <= bytes.len(), "truncated i32");
        let input = i32::from_le_bytes(bytes[i..i + 4].try_into().unwrap());
        i += 4;
        let start = i;
        while i < bytes.len() && bytes[i] != 0 {
            i += 1;
        }
        assert!(i < bytes.len(), "unterminated string");
        let s = std::str::from_utf8(&bytes[start..i]).expect("ascii").to_string();
        i += 1;
        out.push((input, if s.is_empty() { None } else { Some(s) }));
    }
    out
}

// ======================================================================
// real ffmpeg 9.1 oracle (PATH walk, skip rustmpeg binaries)
// ======================================================================

/// Locate the system ffmpeg oracle.  The workspace's own `target/debug/ffmpeg.exe`
/// can appear on the test process' PATH, so candidates are probed and the
/// first one whose `-version` does not say "rustmpeg" wins.  `ORACLE_FFMPEG`
/// overrides.  Returns `None` when no real ffmpeg is installed.
fn oracle_ffmpeg() -> Option<PathBuf> {
    use std::sync::OnceLock;
    static ORACLE: OnceLock<Option<PathBuf>> = OnceLock::new();
    ORACLE
        .get_or_init(|| {
            if let Some(p) = std::env::var_os("ORACLE_FFMPEG") {
                let p = PathBuf::from(p);
                return if p.is_file() { Some(p) } else { None };
            }
            let exe = if cfg!(windows) { "ffmpeg.exe" } else { "ffmpeg" };
            let path = std::env::var_os("PATH").unwrap_or_default();
            for dir in std::env::split_paths(&path) {
                let candidate = dir.join(exe);
                if !candidate.is_file() {
                    continue;
                }
                if let Ok(out) = Command::new(&candidate).arg("-version").output() {
                    let text = String::from_utf8_lossy(&out.stdout);
                    if text.contains("ffmpeg version") && !text.contains("rustmpeg") {
                        return Some(candidate);
                    }
                }
            }
            None
        })
        .clone()
}

/// Parse `ffmpeg -hide_banner -pix_fmts` into `(id, name)` pairs.  The data
/// lines follow the `-----` header line; the line index is the enum id
/// (one descriptor per id, in enum order).
fn ffmpeg_pix_fmts() -> Option<Vec<(i32, String)>> {
    let ffmpeg = oracle_ffmpeg()?;
    let out = Command::new(ffmpeg)
        .args(["-hide_banner", "-pix_fmts"])
        .output()
        .ok()?;
    let text = String::from_utf8_lossy(&out.stdout);
    let mut ids = Vec::new();
    let mut in_data = false;
    for line in text.lines() {
        if !in_data {
            if line.trim_start() == "-----" {
                in_data = true;
            }
            continue;
        }
        let mut it = line.split_whitespace();
        let _flags = it.next()?;
        let name = it.next()?;
        ids.push((ids.len() as i32, name.to_string()));
    }
    Some(ids)
}

// ======================================================================
// tests — embedded fixtures vs the port
// ======================================================================

#[test]
fn cv_pix_fmts_table_matches_hex_fixture() {
    let fixture = decode_cv_pix_fmts();
    assert_eq!(fixture.len(), rustmpeg_util::hwcontext_videotoolbox::CV_PIX_FMTS_LEN);
    for (i, (cv_fmt, full_range, pix_fmt)) in fixture.iter().enumerate() {
        let e = &rustmpeg_util::hwcontext_videotoolbox::CV_PIX_FMTS[i];
        assert_eq!(e.cv_fmt, *cv_fmt, "CV_PIX_FMTS[{i}].cv_fmt");
        assert_eq!(e.full_range, *full_range, "CV_PIX_FMTS[{i}].full_range");
        assert_eq!(e.pix_fmt, *pix_fmt, "CV_PIX_FMTS[{i}].pix_fmt");
    }
}

#[test]
fn supported_formats_table_matches_hex_fixture() {
    let fixture = decode_supported_formats();
    assert_eq!(
        fixture.len(),
        rustmpeg_util::hwcontext_videotoolbox::SUPPORTED_FORMATS_LEN
    );
    assert_eq!(
        &fixture[..],
        rustmpeg_util::hwcontext_videotoolbox::SUPPORTED_FORMATS
    );
}

#[test]
fn format_mapping_functions_match_fixture() {
    for (cv_fmt, full_range, pix_fmt) in decode_cv_pix_fmts() {
        assert_eq!(
            rustmpeg_util::hwcontext_videotoolbox::av_map_videotoolbox_format_to_pixfmt(cv_fmt),
            pix_fmt,
            "to_pixfmt({cv_fmt:#x})"
        );
        assert_eq!(
            rustmpeg_util::hwcontext_videotoolbox::av_map_videotoolbox_format_from_pixfmt2(
                pix_fmt, full_range
            ),
            cv_fmt,
            "from_pixfmt2({pix_fmt}, {full_range})"
        );
        assert_eq!(
            rustmpeg_util::hwcontext_videotoolbox::vt_format_from_pixfmt(
                pix_fmt,
                if full_range {
                    rustmpeg_util::hwcontext_videotoolbox::AVCOL_RANGE_JPEG
                } else {
                    rustmpeg_util::hwcontext_videotoolbox::AVCOL_RANGE_MPEG
                }
            ),
            cv_fmt
        );
        // The unspecified range picks the first entry for the format.
        assert_eq!(
            rustmpeg_util::hwcontext_videotoolbox::vt_format_from_pixfmt(
                pix_fmt,
                rustmpeg_util::hwcontext_videotoolbox::AVCOL_RANGE_UNSPECIFIED
            ),
            rustmpeg_util::hwcontext_videotoolbox::CV_PIX_FMTS
                .iter()
                .find(|e| e.pix_fmt == pix_fmt)
                .unwrap()
                .cv_fmt
        );
    }
    // Unknown formats.
    assert_eq!(
        rustmpeg_util::hwcontext_videotoolbox::av_map_videotoolbox_format_to_pixfmt(0),
        AV_PIX_FMT_NONE
    );
    assert_eq!(
        rustmpeg_util::hwcontext_videotoolbox::av_map_videotoolbox_format_to_pixfmt(u32::MAX),
        AV_PIX_FMT_NONE
    );
    assert_eq!(
        rustmpeg_util::hwcontext_videotoolbox::av_map_videotoolbox_format_from_pixfmt(
            AV_PIX_FMT_NONE
        ),
        0
    );
    assert_eq!(
        rustmpeg_util::hwcontext_videotoolbox::av_map_videotoolbox_format_from_pixfmt(
            AV_PIX_FMT_RGB24
        ),
        0
    );
}

#[test]
fn chroma_loc_mapping_matches_fixture() {
    for (input, expected) in decode_i32_str_pairs(CHROMA_LOC_HEX) {
        assert_eq!(
            rustmpeg_util::hwcontext_videotoolbox::av_map_videotoolbox_chroma_loc_from_av(input),
            expected,
            "chroma_loc({input})"
        );
    }
    // Unspecified / out of range.
    for input in [
        rustmpeg_util::hwcontext_videotoolbox::AVCHROMA_LOC_UNSPECIFIED,
        rustmpeg_util::hwcontext_videotoolbox::AVCHROMA_LOC_NB,
        -1,
    ] {
        assert_eq!(
            rustmpeg_util::hwcontext_videotoolbox::av_map_videotoolbox_chroma_loc_from_av(input),
            None,
            "chroma_loc({input})"
        );
    }
}

#[test]
fn color_matrix_mapping_matches_fixture() {
    for (input, expected) in decode_i32_str_pairs(COLOR_MATRIX_HEX) {
        assert_eq!(
            rustmpeg_util::hwcontext_videotoolbox::av_map_videotoolbox_color_matrix_from_av(input),
            expected,
            "color_matrix({input})"
        );
    }
}

#[test]
fn color_primaries_mapping_matches_fixture() {
    for (input, expected) in decode_i32_str_pairs(COLOR_PRIMARIES_HEX) {
        assert_eq!(
            rustmpeg_util::hwcontext_videotoolbox::av_map_videotoolbox_color_primaries_from_av(
                input
            ),
            expected,
            "color_primaries({input})"
        );
    }
}

#[test]
fn color_trc_mapping_matches_fixture() {
    for (input, expected) in decode_i32_str_pairs(COLOR_TRC_HEX) {
        assert_eq!(
            rustmpeg_util::hwcontext_videotoolbox::av_map_videotoolbox_color_trc_from_av(input),
            expected,
            "color_trc({input})"
        );
    }
}

#[test]
fn color_name_helpers_match_fixture() {
    for (input, expected) in decode_i32_str_pairs(COLOR_SPACE_NAMES_HEX) {
        assert_eq!(
            rustmpeg_util::hwcontext_videotoolbox::av_color_space_name(input),
            expected.as_deref(),
            "color_space_name({input})"
        );
    }
    for (input, expected) in decode_i32_str_pairs(COLOR_PRIMARIES_NAMES_HEX) {
        assert_eq!(
            rustmpeg_util::hwcontext_videotoolbox::av_color_primaries_name(input),
            expected.as_deref(),
            "color_primaries_name({input})"
        );
    }
    for (input, expected) in decode_i32_str_pairs(COLOR_TRANSFER_NAMES_HEX) {
        assert_eq!(
            rustmpeg_util::hwcontext_videotoolbox::av_color_transfer_name(input),
            expected.as_deref(),
            "color_transfer_name({input})"
        );
    }
}

// ======================================================================
// tests — real ffmpeg 9.1 oracle
// ======================================================================

/// Every `AVPixelFormat` id the port uses, with its upstream name.
const PORT_PIX_FMTS: &[(i32, &str)] = &[
    (0, "yuv420p"),    // AV_PIX_FMT_YUV420P
    (1, "yuyv422"),    // AV_PIX_FMT_YUYV422
    (15, "uyvy422"),   // AV_PIX_FMT_UYVY422
    (23, "nv12"),      // AV_PIX_FMT_NV12
    (28, "bgra"),      // AV_PIX_FMT_BGRA
    (101, "nv16"),     // AV_PIX_FMT_NV16
    (145, "bayer_rggb16le"), // AV_PIX_FMT_BAYER_RGGB16
    (155, "ayuv64le"), // AV_PIX_FMT_AYUV64
    (157, "videotoolbox_vld"), // AV_PIX_FMT_VIDEOTOOLBOX
    (158, "p010le"),   // AV_PIX_FMT_P010
    (188, "nv24"),     // AV_PIX_FMT_NV24
    (198, "p210le"),   // AV_PIX_FMT_P210
    (200, "p410le"),   // AV_PIX_FMT_P410
    (202, "p216le"),   // AV_PIX_FMT_P216
    (204, "p416le"),   // AV_PIX_FMT_P416
    (228, "ayuv"),     // AV_PIX_FMT_AYUV
];

#[test]
fn pix_fmt_ids_match_ffmpeg_9_1_oracle() {
    let Some(ids) = ffmpeg_pix_fmts() else {
        eprintln!("SKIP: no real ffmpeg 9.1 oracle found on PATH (set ORACLE_FFMPEG)");
        return;
    };
    for (id, name) in PORT_PIX_FMTS {
        // The crate's av_pix_fmt_name agrees with the upstream name.
        assert_eq!(
            rustmpeg_util::pixfmt::av_pix_fmt_name(*id),
            Some(*name),
            "av_pix_fmt_name({id})"
        );
        // The real ffmpeg 9.1 binary prints the same name at the same id.
        let oracle = ids
            .iter()
            .find(|(i, _)| i == id)
            .unwrap_or_else(|| panic!("ffmpeg -pix_fmts has no line for id {id}"));
        assert_eq!(
            oracle.1, *name,
            "ffmpeg 9.1 -pix_fmts id {id} (rustmpeg name {name})"
        );
    }
}

// ======================================================================
// tests — the public API surface (constraints / transfer / descriptor /
// device creation / a full frames-context flow)
// ======================================================================

#[test]
fn constraints_match_supported_formats_fixture() {
    let mut dev = rustmpeg_util::hwcontext_videotoolbox::AVHWDeviceContext::new(
        rustmpeg_util::hwcontext_videotoolbox::AV_HWDEVICE_TYPE_VIDEOTOOLBOX,
    );
    let mut constraints = rustmpeg_util::hwcontext_videotoolbox::AVHWFramesConstraints::default();
    assert_eq!(
        rustmpeg_util::hwcontext_videotoolbox::vt_frames_get_constraints(
            &mut dev, None, &mut constraints
        ),
        0
    );
    let mut expected = decode_supported_formats();
    expected.push(AV_PIX_FMT_NONE);
    assert_eq!(constraints.valid_sw_formats.as_deref(), Some(&expected[..]));
    assert_eq!(
        constraints.valid_hw_formats.as_deref(),
        Some(&[
            rustmpeg_util::hwcontext_videotoolbox::AV_PIX_FMT_VIDEOTOOLBOX,
            AV_PIX_FMT_NONE
        ][..])
    );
    rustmpeg_util::hwcontext_videotoolbox::av_hwframe_constraints_free(&mut Some(constraints));
}

#[test]
fn transfer_get_formats_returns_sw_format() {
    let mut ctx = frames_ctx(
        AV_PIX_FMT_YUV420P,
        64,
        64,
    );
    let mut formats = None;
    assert_eq!(
        rustmpeg_util::hwcontext_videotoolbox::vt_transfer_get_formats(
            &mut ctx,
            rustmpeg_util::hwcontext_videotoolbox::AV_HWFRAME_TRANSFER_DIRECTION_FROM,
            &mut formats
        ),
        0
    );
    assert_eq!(
        formats.as_deref(),
        Some(
            &[
                AV_PIX_FMT_YUV420P,
                AV_PIX_FMT_NONE
            ][..]
        )
    );
}

#[test]
fn descriptor_fields_match_c_source() {
    let t = &rustmpeg_util::hwcontext_videotoolbox::FF_HWCONTEXT_TYPE_VIDEOTOOLBOX;
    assert_eq!(t.type_, rustmpeg_util::hwcontext_videotoolbox::AV_HWDEVICE_TYPE_VIDEOTOOLBOX);
    assert_eq!(t.name, "videotoolbox");
    assert_eq!(
        t.pix_fmts,
        &[
            rustmpeg_util::hwcontext_videotoolbox::AV_PIX_FMT_VIDEOTOOLBOX,
            AV_PIX_FMT_NONE
        ][..]
    );
    assert_eq!(t.device_hwctx_size, 0);
    assert_eq!(t.device_hwconfig_size, 0);
    assert_eq!(
        t.frames_hwctx_size,
        std::mem::size_of::<rustmpeg_util::hwcontext_videotoolbox::VTFramesContext>()
    );
    assert!(t.device_create.is_some());
    assert!(t.device_derive.is_none());
    assert!(t.device_init.is_none());
    assert!(t.device_uninit.is_none());
    assert!(t.frames_get_constraints.is_some());
    assert!(t.frames_init.is_some());
    assert!(t.frames_uninit.is_some());
    assert!(t.frames_get_buffer.is_some());
    assert!(t.transfer_buffer_alloc.is_none());
    assert!(t.transfer_get_formats.is_some());
    assert!(t.transfer_data_to.is_some());
    assert!(t.transfer_data_from.is_some());
    assert!(t.map_to.is_none());
    assert!(t.map_from.is_some());
    assert!(t.frames_derive_to.is_none());
    assert!(t.frames_derive_from.is_none());
}

#[test]
fn device_create_rejects_selection() {
    let mut dev = rustmpeg_util::hwcontext_videotoolbox::AVHWDeviceContext::new(
        rustmpeg_util::hwcontext_videotoolbox::AV_HWDEVICE_TYPE_VIDEOTOOLBOX,
    );
    assert_eq!(
        rustmpeg_util::hwcontext_videotoolbox::vt_device_create(&mut dev, None, None, 0),
        0
    );
    assert_eq!(
        rustmpeg_util::hwcontext_videotoolbox::vt_device_create(&mut dev, Some(""), None, 0),
        0
    );
    assert_eq!(
        rustmpeg_util::hwcontext_videotoolbox::vt_device_create(&mut dev, Some("0"), None, 0),
        AVERROR_UNKNOWN
    );
}

/// A minimal VideoToolbox frames context (the C `av_hwframe_ctx_alloc` +
/// `av_hwframe_ctx_init` tail, provisional — hwcontext.c is not ported).
fn frames_ctx(sw_format: i32, width: i32, height: i32) -> AVHWFramesContext {
    AVHWFramesContext {
        hwctx: Some(Box::new(VTFramesContext::default())),
        sw_format,
        format: AV_PIX_FMT_VIDEOTOOLBOX,
        width,
        height,
        ..Default::default()
    }
}

#[test]
fn frames_init_get_buffer_map_flow() {
    // Every supported software format initializes a context and allocates
    // a frame whose data[3] handle round-trips through vt_frame_pixbuf.
    for fmt in SUPPORTED_FORMATS {
        let mut ctx = frames_ctx(*fmt, 64, 64);
        assert_eq!(vt_frames_init(&mut ctx), 0, "vt_frames_init({fmt})");
        vt_frames_ctx_adopt_pool(&mut ctx);
        let mut frame = AVFrame::new();
        assert_eq!(vt_get_buffer(&mut ctx, &mut frame), 0, "vt_get_buffer({fmt})");
        assert_eq!(frame.format, AV_PIX_FMT_VIDEOTOOLBOX);
        assert_eq!(frame.width, 64);
        assert_eq!(frame.height, 64);
        let pixbuf = vt_frame_pixbuf(&frame).expect("frame carries a pixel buffer");
        assert_eq!(frame.data_offset[3], pixbuf.id() as usize);
        assert_eq!(cv_pixel_buffer_get_pixel_format_type(&pixbuf), vt_format_from_pixfmt(*fmt, AVCOL_RANGE_UNSPECIFIED));
        // Map it back to software and check the plane geometry is sane.
        let mut mapped = AVFrame::new();
        assert_eq!(
            vt_map_from(&mut ctx, &mut mapped, &frame, AV_HWFRAME_MAP_READ),
            0,
            "vt_map_from({fmt})"
        );
        assert_eq!(mapped.format, *fmt);
        assert_eq!(mapped.width, 64);
        assert_eq!(mapped.height, 64);
        assert!(mapped.buf[0].is_some());
        assert_eq!(
            cv_pixel_buffer_get_lock_flags(&pixbuf),
            kCVPixelBufferLock_ReadOnly
        );
        drop(mapped);
        assert_eq!(cv_pixel_buffer_get_lock_flags(&pixbuf), 0);
    }
}

#[test]
fn unsupported_sw_format_is_enosys() {
    let mut ctx = frames_ctx(AV_PIX_FMT_RGB24, 64, 64);
    assert_eq!(vt_frames_init(&mut ctx), AVERROR_ENOSYS);
    assert!(ctx.pool_internal.is_none());
}
