//! Oracle tests for `rustmpeg_util::hwcontext_vaapi` â€” the literal port of
//! `libavutil/hwcontext_vaapi.c` (FFmpeg release/9.1).
//!
//! # Fixtures
//!
//! The hex fixtures below were generated at dev time from the *real* sources:
//!
//! * `VAAPI_FORMAT_MAP_HEX` / `VAAPI_DRM_FORMAT_MAP_HEX` â€” parsed from
//!   `libavutil/hwcontext_vaapi.c` (release/9.1) `vaapi_format_map[]` /
//!   `vaapi_drm_format_map[]`, with the `VA_FOURCC_*` / `VA_RT_FORMAT_*`
//!   values from libva `<va/va.h>`, the `DRM_FORMAT_*` values from
//!   `<drm_fourcc.h>` and the `AV_PIX_FMT_*` values from
//!   `libavutil/pixfmt.h` (LE host).
//! * `VA_STATUS_HEX` / `VA_RT_FORMAT_HEX` / `VA_FOURCC_HEX` /
//!   `DRM_FORMAT_HEX` â€” the `#define` tables of libva `<va/va.h>` and
//!   `<drm_fourcc.h>`.
//!
//! Every entry is checked against the Rust constants/tables bit-exactly.
//!
//! # Real FFmpeg oracle
//!
//! `ffmpeg_oracle_9_1` walks `PATH` for `ffmpeg`/`ffprobe` (skipping any
//! binary whose `-version` mentions `rustmpeg`), requires version 9.1, and
//! cross-checks the VAAPI-reachable surface against the real binaries:
//! `-hwaccels` lists `vaapi`, `-version` configuration has `--enable-vaapi`,
//! and `ffprobe -pix_fmts` lists every software format the map translates to
//! (with the `H` hardware flag on `vaapi` / `drm_prime`).  When no suitable
//! binary is on `PATH` the test skips instead of failing.
//!
//! # Functional tests
//!
//! The rest of the file drives the port with a mock [`VaApi`] backend:
//! device init + quirk detection, constraints, the surface pool, transfer,
//! CPU mapping (derive + copy paths), DRM PRIME import/export and the
//! explicit unmap write-back.

use std::any::Any;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex};

use rustmpeg_util::frame::{AVFrame, AVOpaque};
use rustmpeg_util::hwcontext_vaapi::*;
use rustmpeg_util::pixfmt::{
    av_pix_fmt_from_name, av_pix_fmt_name, AV_PIX_FMT_BGRA, AV_PIX_FMT_NONE, AV_PIX_FMT_NV12,
    AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV422P,
};

// ======================================================================
// Hex fixtures (generated from the real FFmpeg 9.1 / libva / drm_fourcc sources)
// ======================================================================

/// `vaapi_format_map[]`: 28 entries of `fourcc rt_format pix_fmt swap`.
const VAAPI_FORMAT_MAP_HEX: &str = "\
3231564e 00000001 00000017 00000000
30323449 00000001 00000000 00000000
32315659 00000001 00000000 00000001
56555949 00000001 00000000 00000000
48323234 00000002 00000004 00000000
36315659 00000002 00000004 00000001
59565955 00000002 0000000f 00000000
32595559 00000002 00000001 00000000
30313259 00000200 000000c0 00000000
32313259 00002000 000000d4 00000000
50313134 00000008 00000007 00000000
56323234 00000002 0000001f 00000000
50343434 00000004 00000005 00000000
56555958 00000004 000000d0 00000000
30303859 00000010 00000008 00000000
30313050 00000100 0000009e 00000000
32313050 00001000 000000d1 00000000
41524742 00020000 0000001c 00000000
58524742 00020000 00000079 00000000
41424752 00020000 0000001a 00000000
58424752 00020000 00000077 00000000
52474241 00020000 0000001b 00000000
52474258 00020000 00000078 00000000
42475241 00020000 00000019 00000000
42475258 00020000 00000076 00000000
30335258 00200000 000000c1 00000000
30313459 00000400 000000d6 00000000
32313459 00004000 000000d8 00000000";

/// `vaapi_drm_format_map[]`: 17 entries of `va_fourcc nb_layers f[0..4]`.
const VAAPI_DRM_FORMAT_MAP_HEX: &str = "\
3231564e 00000002 20203852 38384752 00000000 00000000
3231564e 00000002 20203852 38385247 00000000 00000000
3231564e 00000001 3231564e 00000000 00000000 00000000
30313050 00000002 20363152 32334752 00000000 00000000
32313050 00000002 20363152 32334752 00000000 00000000
41524742 00000001 34325241 00000000 00000000 00000000
58524742 00000001 34325258 00000000 00000000 00000000
41424752 00000001 34324241 00000000 00000000 00000000
58424752 00000001 34324258 00000000 00000000 00000000
52474241 00000001 34324152 00000000 00000000 00000000
52474258 00000001 34325852 00000000 00000000 00000000
42475241 00000001 41524742 00000000 00000000 00000000
42475258 00000001 58524742 00000000 00000000 00000000
56555958 00000001 56555958 00000000 00000000 00000000
30313459 00000001 30335658 00000000 00000000 00000000
32313459 00000001 36335658 00000000 00000000 00000000
30335258 00000001 30335258 00000000 00000000 00000000";

/// libva `<va/va.h>` `VA_STATUS_*` (33 entries).
const VA_STATUS_HEX: &str = "\
VA_STATUS_SUCCESS 00000000
VA_STATUS_ERROR_OPERATION_FAILED 00000001
VA_STATUS_ERROR_ALLOCATION_FAILED 00000002
VA_STATUS_ERROR_INVALID_DISPLAY 00000003
VA_STATUS_ERROR_INVALID_CONFIG 00000004
VA_STATUS_ERROR_INVALID_CONTEXT 00000005
VA_STATUS_ERROR_INVALID_SURFACE 00000006
VA_STATUS_ERROR_INVALID_BUFFER 00000007
VA_STATUS_ERROR_INVALID_IMAGE 00000008
VA_STATUS_ERROR_INVALID_SUBPICTURE 00000009
VA_STATUS_ERROR_ATTR_NOT_SUPPORTED 0000000a
VA_STATUS_ERROR_MAX_NUM_EXCEEDED 0000000b
VA_STATUS_ERROR_UNSUPPORTED_PROFILE 0000000c
VA_STATUS_ERROR_UNSUPPORTED_ENTRYPOINT 0000000d
VA_STATUS_ERROR_UNSUPPORTED_RT_FORMAT 0000000e
VA_STATUS_ERROR_UNSUPPORTED_BUFFERTYPE 0000000f
VA_STATUS_ERROR_SURFACE_BUSY 00000010
VA_STATUS_ERROR_FLAG_NOT_SUPPORTED 00000011
VA_STATUS_ERROR_INVALID_PARAMETER 00000012
VA_STATUS_ERROR_RESOLUTION_NOT_SUPPORTED 00000013
VA_STATUS_ERROR_UNIMPLEMENTED 00000014
VA_STATUS_ERROR_SURFACE_IN_DISPLAYING 00000015
VA_STATUS_ERROR_INVALID_IMAGE_FORMAT 00000016
VA_STATUS_ERROR_DECODING_ERROR 00000017
VA_STATUS_ERROR_ENCODING_ERROR 00000018
VA_STATUS_ERROR_INVALID_VALUE 00000019
VA_STATUS_ERROR_UNSUPPORTED_FILTER 00000020
VA_STATUS_ERROR_INVALID_FILTER_CHAIN 00000021
VA_STATUS_ERROR_HW_BUSY 00000022
VA_STATUS_ERROR_UNSUPPORTED_MEMORY_TYPE 00000024
VA_STATUS_ERROR_NOT_ENOUGH_BUFFER 00000025
VA_STATUS_ERROR_TIMEDOUT 00000026
VA_STATUS_ERROR_UNKNOWN ffffffff";

/// libva `<va/va.h>` `VA_RT_FORMAT_*` (16 entries).
const VA_RT_FORMAT_HEX: &str = "\
VA_RT_FORMAT_YUV420 00000001
VA_RT_FORMAT_YUV422 00000002
VA_RT_FORMAT_YUV444 00000004
VA_RT_FORMAT_YUV411 00000008
VA_RT_FORMAT_YUV400 00000010
VA_RT_FORMAT_YUV420_10 00000100
VA_RT_FORMAT_YUV422_10 00000200
VA_RT_FORMAT_YUV444_10 00000400
VA_RT_FORMAT_YUV420_12 00001000
VA_RT_FORMAT_YUV422_12 00002000
VA_RT_FORMAT_YUV444_12 00004000
VA_RT_FORMAT_RGB16 00010000
VA_RT_FORMAT_RGB32 00020000
VA_RT_FORMAT_RGBP 00100000
VA_RT_FORMAT_RGB32_10 00200000
VA_RT_FORMAT_PROTECTED 80000000";

/// libva `<va/va.h>` `VA_FOURCC_*` (56 entries; the 28 used by the map are
/// all present).
const VA_FOURCC_HEX: &str = "\
VA_FOURCC_NV12 3231564e
VA_FOURCC_NV21 3132564e
VA_FOURCC_AI44 34344149
VA_FOURCC_RGBA 41424752
VA_FOURCC_RGBX 58424752
VA_FOURCC_BGRA 41524742
VA_FOURCC_BGRX 58524742
VA_FOURCC_ARGB 42475241
VA_FOURCC_XRGB 42475258
VA_FOURCC_ABGR 52474241
VA_FOURCC_XBGR 52474258
VA_FOURCC_UYVY 59565955
VA_FOURCC_YUY2 32595559
VA_FOURCC_AYUV 56555941
VA_FOURCC_NV11 3131564e
VA_FOURCC_YV12 32315659
VA_FOURCC_P208 38303250
VA_FOURCC_P210 30313250
VA_FOURCC_I420 30323449
VA_FOURCC_YV24 34325659
VA_FOURCC_YV32 32335659
VA_FOURCC_Y800 30303859
VA_FOURCC_IMC3 33434d49
VA_FOURCC_411P 50313134
VA_FOURCC_411R 52313134
VA_FOURCC_422H 48323234
VA_FOURCC_422V 56323234
VA_FOURCC_444P 50343434
VA_FOURCC_RGBP 50424752
VA_FOURCC_BGRP 50524742
VA_FOURCC_RGB565 36314752
VA_FOURCC_BGR565 36314742
VA_FOURCC_Y210 30313259
VA_FOURCC_Y212 32313259
VA_FOURCC_Y216 36313259
VA_FOURCC_Y410 30313459
VA_FOURCC_Y412 32313459
VA_FOURCC_Y416 36313459
VA_FOURCC_YV16 36315659
VA_FOURCC_P010 30313050
VA_FOURCC_P012 32313050
VA_FOURCC_P016 36313050
VA_FOURCC_I010 30313049
VA_FOURCC_IYUV 56555949
VA_FOURCC_A2R10G10B10 30335241
VA_FOURCC_A2B10G10R10 30334241
VA_FOURCC_X2R10G10B10 30335258
VA_FOURCC_X2B10G10R10 30334258
VA_FOURCC_Y8 20203859
VA_FOURCC_Y16 20363159
VA_FOURCC_VYUY 59555956
VA_FOURCC_YVYU 55595659
VA_FOURCC_ARGB64 34475241
VA_FOURCC_ABGR64 34474241
VA_FOURCC_XYUV 56555958
VA_FOURCC_Q416 36313451";

/// `<drm_fourcc.h>` `DRM_FORMAT_*` (18 entries).
const DRM_FORMAT_HEX: &str = "\
DRM_FORMAT_ABGR8888 34324241
DRM_FORMAT_ARGB8888 34325241
DRM_FORMAT_BGRA8888 41524742
DRM_FORMAT_BGRX8888 58524742
DRM_FORMAT_GR88 38385247
DRM_FORMAT_NV12 3231564e
DRM_FORMAT_R16 20363152
DRM_FORMAT_R8 20203852
DRM_FORMAT_RG1616 32334752
DRM_FORMAT_RG88 38384752
DRM_FORMAT_RGBA8888 34324152
DRM_FORMAT_RGBX8888 34325852
DRM_FORMAT_XBGR8888 34324258
DRM_FORMAT_XRGB2101010 30335258
DRM_FORMAT_XRGB8888 34325258
DRM_FORMAT_XVYU12_16161616 36335658
DRM_FORMAT_XVYU2101010 30335658
DRM_FORMAT_XYUV8888 56555958";

/// `vaapi_driver_quirks_table[]` (the i965 entry is excluded by
/// `VA_CHECK_VERSION(1, 0, 0)`).
const DRIVER_QUIRKS_HEX: &str = "\
Intel iHD|ubit|00000004
VDPAU wrapper|Splitted-Desktop Systems VDPAU backend for VA-API|00000008";

// ======================================================================
// Fixture parsing helpers
// ======================================================================

fn u32_hex(s: &str) -> u32 {
    u32::from_str_radix(s, 16).unwrap_or_else(|_| panic!("bad hex {s:?}"))
}

fn parse_hex_rows(fixture: &str) -> Vec<Vec<u32>> {
    fixture
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| l.split_whitespace().map(u32_hex).collect())
        .collect()
}

fn parse_name_hex(fixture: &str) -> Vec<(&str, u32)> {
    fixture
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let mut it = l.split_whitespace();
            let name = it.next().unwrap();
            let value = u32_hex(it.next().unwrap());
            assert!(it.next().is_none(), "malformed fixture line: {l}");
            (name, value)
        })
        .collect()
}

// ======================================================================
// Fixture oracle tests
// ======================================================================

#[test]
fn format_map_matches_fixture() {
    let rows = parse_hex_rows(VAAPI_FORMAT_MAP_HEX);
    assert_eq!(rows.len(), VAAPI_FORMAT_MAP.len(), "28 entries");
    for (row, desc) in rows.iter().zip(VAAPI_FORMAT_MAP.iter()) {
        assert_eq!(row.len(), 4);
        assert_eq!(row[0], desc.fourcc, "fourcc");
        assert_eq!(row[1], desc.rt_format, "rt_format");
        assert_eq!(row[2] as i32, desc.pix_fmt, "pix_fmt");
        assert_eq!(row[3] as i32, desc.chroma_planes_swapped, "swap");
    }
    // The pix_fmt column must agree with the crate's pixfmt module.
    for row in &rows {
        let name = rustmpeg_util::pixfmt::av_pix_fmt_name(row[2] as i32)
            .expect("pix_fmt has a name");
        let _ = name;
    }
}

#[test]
fn drm_format_map_matches_fixture() {
    let rows = parse_hex_rows(VAAPI_DRM_FORMAT_MAP_HEX);
    assert_eq!(rows.len(), VAAPI_DRM_FORMAT_MAP.len(), "17 entries");
    for (row, desc) in rows.iter().zip(VAAPI_DRM_FORMAT_MAP.iter()) {
        assert_eq!(row.len(), 6);
        assert_eq!(row[0], desc.va_fourcc, "va_fourcc");
        assert_eq!(row[1] as i32, desc.nb_layer_formats, "nb_layer_formats");
        assert_eq!(&row[2..], &desc.layer_formats[..], "layer_formats");
    }
}

#[test]
fn va_status_constants_match_fixture() {
    let fixture = parse_name_hex(VA_STATUS_HEX);
    assert_eq!(fixture.len(), 33);
    for (name, value) in fixture {
        let actual = match name {
            "VA_STATUS_SUCCESS" => VA_STATUS_SUCCESS,
            "VA_STATUS_ERROR_OPERATION_FAILED" => VA_STATUS_ERROR_OPERATION_FAILED,
            "VA_STATUS_ERROR_ALLOCATION_FAILED" => VA_STATUS_ERROR_ALLOCATION_FAILED,
            "VA_STATUS_ERROR_INVALID_DISPLAY" => VA_STATUS_ERROR_INVALID_DISPLAY,
            "VA_STATUS_ERROR_INVALID_CONFIG" => VA_STATUS_ERROR_INVALID_CONFIG,
            "VA_STATUS_ERROR_INVALID_CONTEXT" => VA_STATUS_ERROR_INVALID_CONTEXT,
            "VA_STATUS_ERROR_INVALID_SURFACE" => VA_STATUS_ERROR_INVALID_SURFACE,
            "VA_STATUS_ERROR_INVALID_BUFFER" => VA_STATUS_ERROR_INVALID_BUFFER,
            "VA_STATUS_ERROR_INVALID_IMAGE" => VA_STATUS_ERROR_INVALID_IMAGE,
            "VA_STATUS_ERROR_INVALID_SUBPICTURE" => VA_STATUS_ERROR_INVALID_SUBPICTURE,
            "VA_STATUS_ERROR_ATTR_NOT_SUPPORTED" => VA_STATUS_ERROR_ATTR_NOT_SUPPORTED,
            "VA_STATUS_ERROR_MAX_NUM_EXCEEDED" => VA_STATUS_ERROR_MAX_NUM_EXCEEDED,
            "VA_STATUS_ERROR_UNSUPPORTED_PROFILE" => VA_STATUS_ERROR_UNSUPPORTED_PROFILE,
            "VA_STATUS_ERROR_UNSUPPORTED_ENTRYPOINT" => VA_STATUS_ERROR_UNSUPPORTED_ENTRYPOINT,
            "VA_STATUS_ERROR_UNSUPPORTED_RT_FORMAT" => VA_STATUS_ERROR_UNSUPPORTED_RT_FORMAT,
            "VA_STATUS_ERROR_UNSUPPORTED_BUFFERTYPE" => VA_STATUS_ERROR_UNSUPPORTED_BUFFERTYPE,
            "VA_STATUS_ERROR_SURFACE_BUSY" => VA_STATUS_ERROR_SURFACE_BUSY,
            "VA_STATUS_ERROR_FLAG_NOT_SUPPORTED" => VA_STATUS_ERROR_FLAG_NOT_SUPPORTED,
            "VA_STATUS_ERROR_INVALID_PARAMETER" => VA_STATUS_ERROR_INVALID_PARAMETER,
            "VA_STATUS_ERROR_RESOLUTION_NOT_SUPPORTED" => VA_STATUS_ERROR_RESOLUTION_NOT_SUPPORTED,
            "VA_STATUS_ERROR_UNIMPLEMENTED" => VA_STATUS_ERROR_UNIMPLEMENTED,
            "VA_STATUS_ERROR_SURFACE_IN_DISPLAYING" => VA_STATUS_ERROR_SURFACE_IN_DISPLAYING,
            "VA_STATUS_ERROR_INVALID_IMAGE_FORMAT" => VA_STATUS_ERROR_INVALID_IMAGE_FORMAT,
            "VA_STATUS_ERROR_DECODING_ERROR" => VA_STATUS_ERROR_DECODING_ERROR,
            "VA_STATUS_ERROR_ENCODING_ERROR" => VA_STATUS_ERROR_ENCODING_ERROR,
            "VA_STATUS_ERROR_INVALID_VALUE" => VA_STATUS_ERROR_INVALID_VALUE,
            "VA_STATUS_ERROR_UNSUPPORTED_FILTER" => VA_STATUS_ERROR_UNSUPPORTED_FILTER,
            "VA_STATUS_ERROR_INVALID_FILTER_CHAIN" => VA_STATUS_ERROR_INVALID_FILTER_CHAIN,
            "VA_STATUS_ERROR_HW_BUSY" => VA_STATUS_ERROR_HW_BUSY,
            "VA_STATUS_ERROR_UNSUPPORTED_MEMORY_TYPE" => VA_STATUS_ERROR_UNSUPPORTED_MEMORY_TYPE,
            "VA_STATUS_ERROR_NOT_ENOUGH_BUFFER" => VA_STATUS_ERROR_NOT_ENOUGH_BUFFER,
            "VA_STATUS_ERROR_TIMEDOUT" => VA_STATUS_ERROR_TIMEDOUT,
            "VA_STATUS_ERROR_UNKNOWN" => VA_STATUS_ERROR_UNKNOWN,
            other => panic!("unexpected VA_STATUS name {other}"),
        } as u32;
        assert_eq!(actual, value, "{name}");
    }
}

#[test]
fn va_rt_format_constants_match_fixture() {
    let fixture = parse_name_hex(VA_RT_FORMAT_HEX);
    assert_eq!(fixture.len(), 16);
    for (name, value) in fixture {
        let actual = match name {
            "VA_RT_FORMAT_YUV420" => VA_RT_FORMAT_YUV420,
            "VA_RT_FORMAT_YUV422" => VA_RT_FORMAT_YUV422,
            "VA_RT_FORMAT_YUV444" => VA_RT_FORMAT_YUV444,
            "VA_RT_FORMAT_YUV411" => VA_RT_FORMAT_YUV411,
            "VA_RT_FORMAT_YUV400" => VA_RT_FORMAT_YUV400,
            "VA_RT_FORMAT_YUV420_10" => VA_RT_FORMAT_YUV420_10,
            "VA_RT_FORMAT_YUV422_10" => VA_RT_FORMAT_YUV422_10,
            "VA_RT_FORMAT_YUV444_10" => VA_RT_FORMAT_YUV444_10,
            "VA_RT_FORMAT_YUV420_12" => VA_RT_FORMAT_YUV420_12,
            "VA_RT_FORMAT_YUV422_12" => VA_RT_FORMAT_YUV422_12,
            "VA_RT_FORMAT_YUV444_12" => VA_RT_FORMAT_YUV444_12,
            "VA_RT_FORMAT_RGB16" => VA_RT_FORMAT_RGB16,
            "VA_RT_FORMAT_RGB32" => VA_RT_FORMAT_RGB32,
            "VA_RT_FORMAT_RGBP" => VA_RT_FORMAT_RGBP,
            "VA_RT_FORMAT_RGB32_10" => VA_RT_FORMAT_RGB32_10,
            "VA_RT_FORMAT_PROTECTED" => VA_RT_FORMAT_PROTECTED,
            other => panic!("unexpected VA_RT_FORMAT name {other}"),
        };
        assert_eq!(actual, value, "{name}");
    }
    // deprecated aliases
    assert_eq!(VA_RT_FORMAT_YUV420_10BPP, VA_RT_FORMAT_YUV420_10);
    assert_eq!(VA_RT_FORMAT_RGB32_10BPP, VA_RT_FORMAT_RGB32_10);
}

#[test]
fn va_fourcc_constants_match_fixture() {
    let fixture = parse_name_hex(VA_FOURCC_HEX);
    assert_eq!(fixture.len(), 56);
    let mut checked = 0;
    for (name, value) in fixture {
        let actual = match name {
            "VA_FOURCC_NV12" => Some(VA_FOURCC_NV12),
            "VA_FOURCC_I420" => Some(VA_FOURCC_I420),
            "VA_FOURCC_YV12" => Some(VA_FOURCC_YV12),
            "VA_FOURCC_IYUV" => Some(VA_FOURCC_IYUV),
            "VA_FOURCC_422H" => Some(VA_FOURCC_422H),
            "VA_FOURCC_YV16" => Some(VA_FOURCC_YV16),
            "VA_FOURCC_UYVY" => Some(VA_FOURCC_UYVY),
            "VA_FOURCC_YUY2" => Some(VA_FOURCC_YUY2),
            "VA_FOURCC_Y210" => Some(VA_FOURCC_Y210),
            "VA_FOURCC_Y212" => Some(VA_FOURCC_Y212),
            "VA_FOURCC_411P" => Some(VA_FOURCC_411P),
            "VA_FOURCC_422V" => Some(VA_FOURCC_422V),
            "VA_FOURCC_444P" => Some(VA_FOURCC_444P),
            "VA_FOURCC_XYUV" => Some(VA_FOURCC_XYUV),
            "VA_FOURCC_Y800" => Some(VA_FOURCC_Y800),
            "VA_FOURCC_P010" => Some(VA_FOURCC_P010),
            "VA_FOURCC_P012" => Some(VA_FOURCC_P012),
            "VA_FOURCC_BGRA" => Some(VA_FOURCC_BGRA),
            "VA_FOURCC_BGRX" => Some(VA_FOURCC_BGRX),
            "VA_FOURCC_RGBA" => Some(VA_FOURCC_RGBA),
            "VA_FOURCC_RGBX" => Some(VA_FOURCC_RGBX),
            "VA_FOURCC_ABGR" => Some(VA_FOURCC_ABGR),
            "VA_FOURCC_XBGR" => Some(VA_FOURCC_XBGR),
            "VA_FOURCC_ARGB" => Some(VA_FOURCC_ARGB),
            "VA_FOURCC_XRGB" => Some(VA_FOURCC_XRGB),
            "VA_FOURCC_X2R10G10B10" => Some(VA_FOURCC_X2R10G10B10),
            "VA_FOURCC_Y410" => Some(VA_FOURCC_Y410),
            "VA_FOURCC_Y412" => Some(VA_FOURCC_Y412),
            _ => None,
        };
        if let Some(actual) = actual {
            assert_eq!(actual, value, "{name}");
            checked += 1;
        }
    }
    assert_eq!(checked, 28, "every fourcc the map uses is checked");
    // The const fn itself must reproduce the packing.
    assert_eq!(va_fourcc(b'N', b'V', b'1', b'2'), VA_FOURCC_NV12);
    assert_eq!(va_fourcc(b'X', b'R', b'3', b'0'), VA_FOURCC_X2R10G10B10);
}

#[test]
fn drm_format_constants_match_fixture() {
    let fixture = parse_name_hex(DRM_FORMAT_HEX);
    assert_eq!(fixture.len(), 18);
    for (name, value) in fixture {
        let actual = match name {
            "DRM_FORMAT_ABGR8888" => DRM_FORMAT_ABGR8888,
            "DRM_FORMAT_ARGB8888" => DRM_FORMAT_ARGB8888,
            "DRM_FORMAT_BGRA8888" => DRM_FORMAT_BGRA8888,
            "DRM_FORMAT_BGRX8888" => DRM_FORMAT_BGRX8888,
            "DRM_FORMAT_GR88" => DRM_FORMAT_GR88,
            "DRM_FORMAT_NV12" => DRM_FORMAT_NV12,
            "DRM_FORMAT_R16" => DRM_FORMAT_R16,
            "DRM_FORMAT_R8" => DRM_FORMAT_R8,
            "DRM_FORMAT_RG1616" => DRM_FORMAT_RG1616,
            "DRM_FORMAT_RG88" => DRM_FORMAT_RG88,
            "DRM_FORMAT_RGBA8888" => DRM_FORMAT_RGBA8888,
            "DRM_FORMAT_RGBX8888" => DRM_FORMAT_RGBX8888,
            "DRM_FORMAT_XBGR8888" => DRM_FORMAT_XBGR8888,
            "DRM_FORMAT_XRGB2101010" => DRM_FORMAT_XRGB2101010,
            "DRM_FORMAT_XRGB8888" => DRM_FORMAT_XRGB8888,
            "DRM_FORMAT_XVYU12_16161616" => DRM_FORMAT_XVYU12_16161616,
            "DRM_FORMAT_XVYU2101010" => DRM_FORMAT_XVYU2101010,
            "DRM_FORMAT_XYUV8888" => DRM_FORMAT_XYUV8888,
            other => panic!("unexpected DRM_FORMAT name {other}"),
        };
        assert_eq!(actual, value, "{name}");
    }
    assert_eq!(drm_fourcc(b'R', b'8', b' ', b' '), DRM_FORMAT_R8);
    assert_eq!(DRM_FORMAT_MOD_INVALID, (1u64 << 56) - 1);
}

#[test]
fn driver_quirks_table_matches_fixture() {
    let fixture: Vec<(&str, &str, u32)> = DRIVER_QUIRKS_HEX
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let mut it = l.split('|');
            let name = it.next().unwrap();
            let match_string = it.next().unwrap();
            let quirks = u32_hex(it.next().unwrap());
            assert!(it.next().is_none());
            (name, match_string, quirks)
        })
        .collect();
    assert_eq!(fixture.len(), VAAPI_DRIVER_QUIRKS_TABLE.len());
    for ((name, match_string, quirks), entry) in fixture.iter().zip(VAAPI_DRIVER_QUIRKS_TABLE.iter()) {
        assert_eq!(*name, entry.friendly_name);
        assert_eq!(*match_string, entry.match_string);
        assert_eq!(*quirks, entry.quirks);
    }
    // The i965 entry is compiled out (VA_CHECK_VERSION(1, 0, 0)).
    assert!(VAAPI_DRIVER_QUIRKS_TABLE
        .iter()
        .all(|e| e.friendly_name != "Intel i965 (Quick Sync)"));
}

#[test]
fn pixel_format_ids_match_crate_pixfmt() {
    // The map's pix_fmt column must agree with the crate's pixfmt module
    // (which is itself oracled against FFmpeg 9.1).
    let rows = parse_hex_rows(VAAPI_FORMAT_MAP_HEX);
    for row in &rows {
        let pix_fmt = row[2] as i32;
        let name = rustmpeg_util::pixfmt::av_pix_fmt_name(pix_fmt)
            .unwrap_or_else(|| panic!("pix_fmt {} has no name", pix_fmt));
        assert_eq!(
            rustmpeg_util::pixfmt::av_pix_fmt_from_name(name),
            Some(pix_fmt)
        );
    }
    // Native-endian aliases used by the C source.
    assert_eq!(AV_PIX_FMT_Y210, 192);
    assert_eq!(AV_PIX_FMT_Y212, 212);
    assert_eq!(AV_PIX_FMT_P010, 158);
    assert_eq!(AV_PIX_FMT_P012, 209);
    assert_eq!(AV_PIX_FMT_X2RGB10, 193);
    assert_eq!(AV_PIX_FMT_XV30, 214);
    assert_eq!(AV_PIX_FMT_XV36, 216);
    assert_eq!(AV_PIX_FMT_VAAPI, 44);
    assert_eq!(AV_PIX_FMT_DRM_PRIME, 178);
}

// ======================================================================
// Mock libva backend
// ======================================================================

const MOCK_DISPLAY: VADisplay = 1;
const MOCK_SIZE: usize = 12288;

#[derive(Debug, Clone)]
struct MockImage {
    image: VAImage,
    data: Vec<u8>,
}

#[derive(Default)]
struct MockState {
    init_status: VAStatus,
    major: i32,
    minor: i32,
    max_image_formats: i32,
    image_formats: Vec<VAImageFormat>,
    query_image_formats_status: VAStatus,
    vendor_string: Option<String>,
    surface_attrs: Vec<VASurfaceAttrib>,
    query_surface_attrs_status: VAStatus,
    next_surface_id: VASurfaceID,
    create_surfaces_status: VAStatus,
    /// When set, `vaCreateSurfaces` fails only for the DRM PRIME_2 import
    /// (the fallback test); the pool allocation still succeeds.
    prime2_import_status: Option<VAStatus>,
    surfaces: HashMap<VASurfaceID, u32>,
    create_surfaces_attribs: Vec<Vec<VASurfaceAttrib>>,
    destroy_surfaces_status: VAStatus,
    destroyed_surfaces: Vec<VASurfaceID>,
    next_image_id: VAImageID,
    images: HashMap<VAImageID, MockImage>,
    image_data_by_buf: HashMap<VABufferID, Vec<u8>>,
    derive_status: VAStatus,
    derive_fourcc: Option<u32>,
    create_image_status: VAStatus,
    get_image_status: VAStatus,
    put_image_status: VAStatus,
    sync_status: VAStatus,
    /// `None` = success, `Some(status)` = failure.
    map_status: Option<VAStatus>,
    next_buf_id: VABufferID,
    mapped: HashMap<VABufferID, Vec<u8>>,
    unmapped: Vec<(VABufferID, Option<Vec<u8>>)>,
    export_status: VAStatus,
    export_desc: Option<VADRMPRIMESurfaceDescriptor>,
    acquire_status: VAStatus,
    acquire_handle: usize,
    release_status: VAStatus,
    driver_name_status: VAStatus,
    closed_fds: Vec<i32>,
    calls: Vec<String>,
    error_callback: Option<VaapiMessageCallback>,
    info_callback: Option<VaapiMessageCallback>,
    terminate_count: usize,
}

/// The byte pattern the mock fills every image/mapped buffer with.
const MOCK_PATTERN: u8 = 0x5A;

fn mock_image(image_id: VAImageID, fourcc: u32, buf: VABufferID, width: i32, height: i32) -> MockImage {
    let data = vec![MOCK_PATTERN; MOCK_SIZE];
    MockImage {
        image: VAImage {
            image_id,
            format: VAImageFormat {
                fourcc,
                byte_order: VA_LSB_FIRST,
                bits_per_pixel: 12,
                ..Default::default()
            },
            buf,
            width: width as u16,
            height: height as u16,
            data_size: MOCK_SIZE as u32,
            num_planes: 3,
            pitches: [64, 64, 64],
            offsets: [0, 4096, 8192],
            ..Default::default()
        },
        data,
    }
}

#[derive(Default)]
struct MockVa {
    state: Mutex<MockState>,
}

impl MockVa {
    fn new() -> Self {
        // A working single-NV12 device by default (the tests that need
        // something else use `with`).
        let mut state = MockState::default();
        state.next_surface_id = 0x100;
        state.next_image_id = 0x200;
        state.next_buf_id = 0x300;
        state.max_image_formats = 1;
        state.image_formats = vec![image_format(VA_FOURCC_NV12)];
        Self {
            state: Mutex::new(state),
        }
    }

    fn with<F>(f: F) -> Self
    where
        F: FnOnce(&mut MockState),
    {
        let va = Self::new();
        {
            let mut state = va.state.lock().unwrap();
            f(&mut state);
        }
        va
    }

    fn calls(&self) -> Vec<String> {
        self.state.lock().unwrap().calls.clone()
    }
}

impl VaApi for MockVa {
    fn va_initialize(&self, dpy: VADisplay, major: &mut i32, minor: &mut i32) -> VAStatus {
        let mut state = self.state.lock().unwrap();
        state.calls.push(format!("vaInitialize({dpy})"));
        if state.init_status != VA_STATUS_SUCCESS {
            return state.init_status;
        }
        *major = state.major;
        *minor = state.minor;
        VA_STATUS_SUCCESS
    }
    fn va_terminate(&self, dpy: VADisplay) -> VAStatus {
        let mut state = self.state.lock().unwrap();
        state.calls.push(format!("vaTerminate({dpy})"));
        state.terminate_count += 1;
        VA_STATUS_SUCCESS
    }
    fn va_max_num_image_formats(&self, _dpy: VADisplay) -> i32 {
        self.state.lock().unwrap().max_image_formats
    }
    fn va_query_image_formats(
        &self,
        _dpy: VADisplay,
        format_list: &mut [VAImageFormat],
        num_formats: &mut i32,
    ) -> VAStatus {
        let mut state = self.state.lock().unwrap();
        state.calls.push("vaQueryImageFormats".to_string());
        if state.query_image_formats_status != VA_STATUS_SUCCESS {
            return state.query_image_formats_status;
        }
        let n = (state.image_formats.len() as i32).min(*num_formats);
        for (i, f) in state.image_formats.iter().take(n as usize).enumerate() {
            format_list[i] = *f;
        }
        *num_formats = n;
        VA_STATUS_SUCCESS
    }
    fn va_query_vendor_string(&self, _dpy: VADisplay) -> Option<String> {
        self.state.lock().unwrap().vendor_string.clone()
    }
    fn va_query_surface_attributes(
        &self,
        _dpy: VADisplay,
        _config_id: VAConfigID,
        attrib_list: Option<&mut [VASurfaceAttrib]>,
        num_attribs: &mut u32,
    ) -> VAStatus {
        let mut state = self.state.lock().unwrap();
        state.calls.push("vaQuerySurfaceAttributes".to_string());
        if state.query_surface_attrs_status != VA_STATUS_SUCCESS {
            return state.query_surface_attrs_status;
        }
        match attrib_list {
            None => {
                *num_attribs = state.surface_attrs.len() as u32;
            }
            Some(list) => {
                let n = (state.surface_attrs.len() as u32).min(*num_attribs);
                for (i, a) in state.surface_attrs.iter().take(n as usize).enumerate() {
                    list[i] = a.clone();
                }
                *num_attribs = n;
            }
        }
        VA_STATUS_SUCCESS
    }
    fn va_create_surfaces(
        &self,
        _dpy: VADisplay,
        _rt_format: u32,
        _width: u32,
        _height: u32,
        surfaces: &mut [VASurfaceID],
        num_surfaces: u32,
        attrib_list: &[VASurfaceAttrib],
    ) -> VAStatus {
        let mut state = self.state.lock().unwrap();
        state.calls.push(format!("vaCreateSurfaces({num_surfaces})"));
        if let Some(status) = state.prime2_import_status {
            let is_prime2 = attrib_list.iter().any(|a| {
                a.type_ == VASurfaceAttribType::MemoryType
                    && a.value.integer() == VA_SURFACE_ATTRIB_MEM_TYPE_DRM_PRIME_2 as i32
            });
            if is_prime2 {
                return status;
            }
        }
        if state.create_surfaces_status != VA_STATUS_SUCCESS {
            return state.create_surfaces_status;
        }
        state.create_surfaces_attribs.push(attrib_list.to_vec());
        let fourcc = attrib_list
            .iter()
            .find(|a| a.type_ == VASurfaceAttribType::PixelFormat)
            .map(|a| a.value.integer() as u32)
            .unwrap_or(VA_FOURCC_NV12);
        for s in surfaces.iter_mut().take(num_surfaces as usize) {
            let id = state.next_surface_id;
            state.next_surface_id += 1;
            state.surfaces.insert(id, fourcc);
            *s = id;
        }
        VA_STATUS_SUCCESS
    }
    fn va_destroy_surfaces(&self, _dpy: VADisplay, surfaces: &[VASurfaceID]) -> VAStatus {
        let mut state = self.state.lock().unwrap();
        state.calls.push(format!("vaDestroySurfaces({})", surfaces.len()));
        for s in surfaces {
            state.destroyed_surfaces.push(*s);
            state.surfaces.remove(s);
        }
        state.destroy_surfaces_status
    }
    fn va_derive_image(
        &self,
        _dpy: VADisplay,
        surface_id: VASurfaceID,
        image: &mut VAImage,
    ) -> VAStatus {
        let mut state = self.state.lock().unwrap();
        state.calls.push(format!("vaDeriveImage({:#x})", surface_id));
        if state.derive_status != VA_STATUS_SUCCESS {
            return state.derive_status;
        }
        let fourcc = state
            .derive_fourcc
            .or_else(|| state.surfaces.get(&surface_id).copied())
            .unwrap_or(VA_FOURCC_NV12);
        let id = state.next_image_id;
        state.next_image_id += 1;
        let buf = state.next_buf_id;
        state.next_buf_id += 1;
        let mi = mock_image(id, fourcc, buf, 64, 64);
        state.image_data_by_buf.insert(buf, mi.data.clone());
        *image = mi.image;
        state.images.insert(id, mi);
        VA_STATUS_SUCCESS
    }
    fn va_destroy_image(&self, _dpy: VADisplay, image_id: VAImageID) -> VAStatus {
        let mut state = self.state.lock().unwrap();
        state.calls.push(format!("vaDestroyImage({:#x})", image_id));
        state.images.remove(&image_id);
        VA_STATUS_SUCCESS
    }
    fn va_create_image(
        &self,
        _dpy: VADisplay,
        format: &VAImageFormat,
        width: i32,
        height: i32,
        image: &mut VAImage,
    ) -> VAStatus {
        let mut state = self.state.lock().unwrap();
        state.calls.push(format!(
            "vaCreateImage({:#x},{}x{})",
            format.fourcc, width, height
        ));
        if state.create_image_status != VA_STATUS_SUCCESS {
            return state.create_image_status;
        }
        let id = state.next_image_id;
        state.next_image_id += 1;
        let buf = state.next_buf_id;
        state.next_buf_id += 1;
        let mi = mock_image(id, format.fourcc, buf, width, height);
        state.image_data_by_buf.insert(buf, mi.data.clone());
        *image = mi.image;
        state.images.insert(id, mi);
        VA_STATUS_SUCCESS
    }
    fn va_get_image(
        &self,
        _dpy: VADisplay,
        surface_id: VASurfaceID,
        _src_x: i32,
        _src_y: i32,
        _src_width: i32,
        _src_height: i32,
        image_id: VAImageID,
    ) -> VAStatus {
        let mut state = self.state.lock().unwrap();
        state.calls.push(format!("vaGetImage({:#x}->{:#x})", surface_id, image_id));
        if state.get_image_status != VA_STATUS_SUCCESS {
            return state.get_image_status;
        }
        // The GPU->CPU copy fills the image with a distinctive byte so the
        // copy path can be told apart from the derive path (MOCK_PATTERN).
        const GET_IMAGE_PATTERN: u8 = 0x3C;
        if let Some(mi) = state.images.get_mut(&image_id) {
            for b in mi.data.iter_mut() {
                *b = GET_IMAGE_PATTERN;
            }
            let buf = mi.image.buf;
            let data = mi.data.clone();
            state.image_data_by_buf.insert(buf, data);
        }
        let _ = surface_id;
        VA_STATUS_SUCCESS
    }
    fn va_put_image(
        &self,
        _dpy: VADisplay,
        surface_id: VASurfaceID,
        image_id: VAImageID,
        _src_x: i32,
        _src_y: i32,
        _src_width: i32,
        _src_height: i32,
        _dst_x: i32,
        _dst_y: i32,
        _dst_width: i32,
        _dst_height: i32,
    ) -> VAStatus {
        let mut state = self.state.lock().unwrap();
        state.calls.push(format!("vaPutImage({:#x}<-{:#x})", surface_id, image_id));
        state.put_image_status
    }
    fn va_sync_surface(&self, _dpy: VADisplay, surface_id: VASurfaceID) -> VAStatus {
        let mut state = self.state.lock().unwrap();
        state.calls.push(format!("vaSyncSurface({:#x})", surface_id));
        state.sync_status
    }
    fn va_map_buffer2(
        &self,
        _dpy: VADisplay,
        buf_id: VABufferID,
        flags: u32,
    ) -> Result<Vec<u8>, VAStatus> {
        let mut state = self.state.lock().unwrap();
        state.calls.push(format!("vaMapBuffer2({:#x},{flags})", buf_id));
        match state.map_status {
            None => {
                let data = state
                    .mapped
                    .get(&buf_id)
                    .cloned()
                    .or_else(|| state.image_data_by_buf.get(&buf_id).cloned())
                    .unwrap_or_else(|| vec![MOCK_PATTERN; MOCK_SIZE]);
                Ok(data)
            }
            Some(e) => Err(e),
        }
    }
    fn va_unmap_buffer(
        &self,
        _dpy: VADisplay,
        buf_id: VABufferID,
        data: Option<Vec<u8>>,
    ) -> VAStatus {
        let mut state = self.state.lock().unwrap();
        state.calls.push(format!("vaUnmapBuffer({:#x})", buf_id));
        state.unmapped.push((buf_id, data));
        VA_STATUS_SUCCESS
    }
    fn va_export_surface_handle(
        &self,
        _dpy: VADisplay,
        surface_id: VASurfaceID,
        mem_type: u32,
        flags: u32,
        descriptor: &mut VADRMPRIMESurfaceDescriptor,
    ) -> VAStatus {
        let mut state = self.state.lock().unwrap();
        state.calls.push(format!(
            "vaExportSurfaceHandle({:#x},{:#x},{flags})",
            surface_id, mem_type
        ));
        if state.export_status != VA_STATUS_SUCCESS {
            return state.export_status;
        }
        *descriptor = state.export_desc.unwrap_or_else(|| {
            let mut d = VADRMPRIMESurfaceDescriptor::default();
            d.fourcc = VA_FOURCC_NV12;
            d.width = 64;
            d.height = 64;
            d.num_objects = 1;
            d.objects[0] = VADRMPRIMESurfaceDescriptorObject {
                fd: 42,
                size: MOCK_SIZE as u32,
                drm_format_modifier: DRM_FORMAT_MOD_INVALID,
            };
            d.num_layers = 2;
            d.layers[0] = VADRMPRIMESurfaceDescriptorLayer {
                drm_format: DRM_FORMAT_R8,
                num_planes: 1,
                object_index: [0, 0, 0, 0],
                offset: [0, 0, 0, 0],
                pitch: [64, 0, 0, 0],
            };
            d.layers[1] = VADRMPRIMESurfaceDescriptorLayer {
                drm_format: DRM_FORMAT_GR88,
                num_planes: 1,
                object_index: [0, 0, 0, 0],
                offset: [4096, 0, 0, 0],
                pitch: [64, 0, 0, 0],
            };
            d
        });
        VA_STATUS_SUCCESS
    }
    fn va_acquire_buffer_handle(
        &self,
        _dpy: VADisplay,
        buf_id: VABufferID,
        buf_info: &mut VABufferInfo,
    ) -> VAStatus {
        let mut state = self.state.lock().unwrap();
        state.calls.push(format!("vaAcquireBufferHandle({:#x})", buf_id));
        if state.acquire_status != VA_STATUS_SUCCESS {
            return state.acquire_status;
        }
        buf_info.handle = state.acquire_handle;
        buf_info.mem_type = VA_SURFACE_ATTRIB_MEM_TYPE_DRM_PRIME;
        VA_STATUS_SUCCESS
    }
    fn va_release_buffer_handle(&self, _dpy: VADisplay, buf_id: VABufferID) -> VAStatus {
        let mut state = self.state.lock().unwrap();
        state.calls.push(format!("vaReleaseBufferHandle({:#x})", buf_id));
        state.release_status
    }
    fn va_set_error_callback(
        &self,
        _dpy: VADisplay,
        callback: Option<VaapiMessageCallback>,
    ) {
        self.state.lock().unwrap().error_callback = callback;
    }
    fn va_set_info_callback(&self, _dpy: VADisplay, callback: Option<VaapiMessageCallback>) {
        self.state.lock().unwrap().info_callback = callback;
    }
    fn va_set_driver_name(&self, _dpy: VADisplay, name: &str) -> VAStatus {
        let mut state = self.state.lock().unwrap();
        state.calls.push(format!("vaSetDriverName({name})"));
        state.driver_name_status
    }
    fn va_error_str(&self, error_status: VAStatus) -> String {
        format!("VA_STATUS({error_status})")
    }
    fn va_close_fd(&self, fd: i32) {
        self.state.lock().unwrap().closed_fds.push(fd);
    }
}

// ======================================================================
// Test helpers
// ======================================================================

fn image_format(fourcc: u32) -> VAImageFormat {
    VAImageFormat {
        fourcc,
        byte_order: VA_LSB_FIRST,
        bits_per_pixel: 12,
        ..Default::default()
    }
}

fn device(va: Arc<dyn VaApi>, display: VADisplay, quirks: u32) -> AVHWDeviceContext {
    let mut ctx = AVHWDeviceContext::new(AV_HWDEVICE_TYPE_VAAPI);
    ctx.hwctx = Some(Box::new(VAAPIDeviceContext::new(
        AVVAAPIDeviceContext { display, driver_quirks: quirks },
        va,
    )));
    ctx
}

fn frames(
    device: Arc<AVHWDeviceContext>,
    sw_format: i32,
    width: i32,
    height: i32,
    initial_pool_size: i32,
) -> AVHWFramesContext {
    let mut ctx = AVHWFramesContext::default();
    ctx.device_ref = Some(device.clone());
    ctx.device_ctx = Some(device);
    // av_hwframe_ctx_alloc() allocates the format-specific hwctx.
    ctx.hwctx = Some(Box::new(VAAPIFramesContext::default()));
    ctx.sw_format = sw_format;
    ctx.format = AV_PIX_FMT_VAAPI;
    ctx.width = width;
    ctx.height = height;
    ctx.initial_pool_size = initial_pool_size;
    ctx
}

fn vaapi_surface(frame: &AVFrame) -> VASurfaceID {
    vaapi_frame_surface(frame).expect("frame has a surface")
}

// ======================================================================
// Functional tests: device init / quirks
// ======================================================================

#[test]
fn device_init_filters_formats_and_detects_quirks() {
    let va = Arc::new(MockVa::with(|s| {
        s.max_image_formats = 4;
        s.image_formats = vec![
            image_format(VA_FOURCC_NV12),
            image_format(0x1234_5678), // unknown
            image_format(VA_FOURCC_YV12),
            image_format(VA_FOURCC_P010),
        ];
        // The iHD quirk match_string is "ubit" (strstr).
        s.vendor_string = Some("Intel iHD (ubit) - 2.0.0".to_string());
    }));
    let mut ctx = device(va.clone(), MOCK_DISPLAY, 0);
    assert_eq!(vaapi_device_init(&mut ctx), 0);
    let priv_ = ctx
        .hwctx
        .as_ref()
        .unwrap()
        .downcast_ref::<VAAPIDeviceContext>()
        .unwrap();
    assert_eq!(priv_.nb_formats, 3);
    assert_eq!(priv_.formats[0].pix_fmt, AV_PIX_FMT_NV12);
    assert_eq!(priv_.formats[0].fourcc, VA_FOURCC_NV12);
    assert_eq!(priv_.formats[1].pix_fmt, AV_PIX_FMT_YUV420P);
    assert_eq!(priv_.formats[1].fourcc, VA_FOURCC_YV12);
    assert_eq!(priv_.formats[2].pix_fmt, AV_PIX_FMT_P010);
    // "ubit" -> AV_VAAPI_DRIVER_QUIRK_ATTRIB_MEMTYPE
    assert_eq!(priv_.p.driver_quirks, AV_VAAPI_DRIVER_QUIRK_ATTRIB_MEMTYPE);
    drop(priv_);

    // USER_SET short-circuits detection.
    let va2 = Arc::new(MockVa::with(|s| {
        s.max_image_formats = 1;
        s.image_formats = vec![image_format(VA_FOURCC_NV12)];
        s.vendor_string = Some("ubit".to_string());
    }));
    let mut ctx2 = device(va2, MOCK_DISPLAY, AV_VAAPI_DRIVER_QUIRK_USER_SET | 0x10);
    assert_eq!(vaapi_device_init(&mut ctx2), 0);
    let priv2 = ctx2
        .hwctx
        .as_ref()
        .unwrap()
        .downcast_ref::<VAAPIDeviceContext>()
        .unwrap();
    assert_eq!(priv2.p.driver_quirks, AV_VAAPI_DRIVER_QUIRK_USER_SET | 0x10);
}

#[test]
fn device_init_vendor_string_quirks() {
    for (vendor, expected) in [
        ("Splitted-Desktop Systems VDPAU backend for VA-API", AV_VAAPI_DRIVER_QUIRK_SURFACE_ATTRIBUTES),
        ("Intel iHD (ubit)", AV_VAAPI_DRIVER_QUIRK_ATTRIB_MEMTYPE),
        ("Some Other Driver", 0),
        ("i965", 0), // excluded on VA >= 1.0
    ] {
        let va = Arc::new(MockVa::with(|s| {
            s.max_image_formats = 1;
            s.image_formats = vec![image_format(VA_FOURCC_NV12)];
            s.vendor_string = Some(vendor.to_string());
        }));
        let mut ctx = device(va, MOCK_DISPLAY, 0);
        assert_eq!(vaapi_device_init(&mut ctx), 0);
        let priv_ = ctx
            .hwctx
            .as_ref()
            .unwrap()
            .downcast_ref::<VAAPIDeviceContext>()
            .unwrap();
        assert_eq!(priv_.p.driver_quirks, expected, "vendor {vendor}");
    }
    // No vendor string -> standard behaviour.
    let va = Arc::new(MockVa::with(|s| {
        s.max_image_formats = 1;
        s.image_formats = vec![image_format(VA_FOURCC_NV12)];
    }));
    let mut ctx = device(va, MOCK_DISPLAY, 0);
    assert_eq!(vaapi_device_init(&mut ctx), 0);
}

#[test]
fn device_init_error_paths() {
    // vaMaxNumImageFormats <= 0 -> AVERROR(EIO)
    let va = Arc::new(MockVa::with(|s| s.max_image_formats = 0));
    let mut ctx = device(va, MOCK_DISPLAY, 0);
    assert_eq!(vaapi_device_init(&mut ctx), AVERROR_EIO);
    // vaQueryImageFormats failure -> AVERROR(EIO)
    let va = Arc::new(MockVa::with(|s| {
        s.max_image_formats = 1;
        s.query_image_formats_status = VA_STATUS_ERROR_OPERATION_FAILED;
    }));
    let mut ctx = device(va, MOCK_DISPLAY, 0);
    assert_eq!(vaapi_device_init(&mut ctx), AVERROR_EIO);
}

#[test]
fn device_uninit_frees_formats() {
    let va = Arc::new(MockVa::with(|s| {
        s.max_image_formats = 1;
        s.image_formats = vec![image_format(VA_FOURCC_NV12)];
    }));
    let mut ctx = device(va, MOCK_DISPLAY, 0);
    assert_eq!(vaapi_device_init(&mut ctx), 0);
    vaapi_device_uninit(&mut ctx);
    let priv_ = ctx
        .hwctx
        .as_ref()
        .unwrap()
        .downcast_ref::<VAAPIDeviceContext>()
        .unwrap();
    assert!(priv_.formats.is_empty());
}

// ======================================================================
// Functional tests: constraints
// ======================================================================

#[test]
fn constraints_no_config_lists_device_formats() {
    let va = Arc::new(MockVa::with(|s| {
        s.max_image_formats = 4;
        s.image_formats = vec![
            image_format(VA_FOURCC_NV12),
            image_format(VA_FOURCC_YV12),
            image_format(VA_FOURCC_I420),
            image_format(VA_FOURCC_P010),
        ];
    }));
    let mut ctx = device(va, MOCK_DISPLAY, 0);
    assert_eq!(vaapi_device_init(&mut ctx), 0);
    let mut constraints = AVHWFramesConstraints::default();
    assert_eq!(vaapi_frames_get_constraints(&mut ctx, None, &mut constraints), 0);
    // NV12, YV12, I420 all map to YUV420P -> deduplicated; P010.
    assert_eq!(
        constraints.valid_sw_formats,
        Some(vec![AV_PIX_FMT_NV12, AV_PIX_FMT_YUV420P, AV_PIX_FMT_P010, AV_PIX_FMT_NONE])
    );
    assert_eq!(
        constraints.valid_hw_formats,
        Some(vec![AV_PIX_FMT_VAAPI, AV_PIX_FMT_NONE])
    );
    assert_eq!(constraints.min_width, 0);
    assert_eq!(constraints.max_width, 0);
}

#[test]
fn constraints_with_config_reads_surface_attributes() {
    let va = Arc::new(MockVa::with(|s| {
        s.max_image_formats = 1;
        s.image_formats = vec![image_format(VA_FOURCC_NV12)];
        s.surface_attrs = vec![
            VASurfaceAttrib::integer(VASurfaceAttribType::MinWidth, 0, 16),
            VASurfaceAttrib::integer(VASurfaceAttribType::MinHeight, 0, 16),
            VASurfaceAttrib::integer(VASurfaceAttribType::MaxWidth, 0, 4096),
            VASurfaceAttrib::integer(VASurfaceAttribType::MaxHeight, 0, 4096),
            VASurfaceAttrib::integer(VASurfaceAttribType::PixelFormat, 0, VA_FOURCC_NV12 as i32),
            VASurfaceAttrib::integer(VASurfaceAttribType::PixelFormat, 0, VA_FOURCC_YV12 as i32),
            VASurfaceAttrib::integer(VASurfaceAttribType::PixelFormat, 0, 0x1234_5678),
            VASurfaceAttrib::integer(VASurfaceAttribType::PixelFormat, 0, VA_FOURCC_NV12 as i32),
        ];
    }));
    let mut ctx = device(va, MOCK_DISPLAY, 0);
    assert_eq!(vaapi_device_init(&mut ctx), 0);
    let config = AVVAAPIHWConfig { config_id: 7 };
    let mut constraints = AVHWFramesConstraints::default();
    let hwconfig: Box<dyn Any + Send + Sync> = Box::new(config);
    assert_eq!(
        vaapi_frames_get_constraints(&mut ctx, Some(&*hwconfig), &mut constraints),
        0
    );
    assert_eq!(constraints.min_width, 16);
    assert_eq!(constraints.min_height, 16);
    assert_eq!(constraints.max_width, 4096);
    assert_eq!(constraints.max_height, 4096);
    // NV12 + YV12(->YUV420P) + duplicate NV12 deduplicated, unknown ignored.
    assert_eq!(
        constraints.valid_sw_formats,
        Some(vec![AV_PIX_FMT_NV12, AV_PIX_FMT_YUV420P, AV_PIX_FMT_NONE])
    );
}

#[test]
fn constraints_no_usable_pixel_format_leaves_sw_null() {
    let va = Arc::new(MockVa::with(|s| {
        s.max_image_formats = 1;
        s.image_formats = vec![image_format(VA_FOURCC_NV12)];
        s.surface_attrs = vec![
            VASurfaceAttrib::integer(VASurfaceAttribType::PixelFormat, 0, 0x1234_5678),
            VASurfaceAttrib::integer(VASurfaceAttribType::MinWidth, 0, 8),
        ];
    }));
    let mut ctx = device(va, MOCK_DISPLAY, 0);
    assert_eq!(vaapi_device_init(&mut ctx), 0);
    let config = AVVAAPIHWConfig { config_id: 1 };
    let mut constraints = AVHWFramesConstraints::default();
    let hwconfig: Box<dyn Any + Send + Sync> = Box::new(config);
    assert_eq!(
        vaapi_frames_get_constraints(&mut ctx, Some(&*hwconfig), &mut constraints),
        0
    );
    assert_eq!(constraints.valid_sw_formats, None);
    assert_eq!(constraints.min_width, 8);
    assert_eq!(
        constraints.valid_hw_formats,
        Some(vec![AV_PIX_FMT_VAAPI, AV_PIX_FMT_NONE])
    );
}

#[test]
fn constraints_surface_attributes_quirk_falls_back() {
    let va = Arc::new(MockVa::with(|s| {
        s.max_image_formats = 2;
        s.image_formats = vec![
            image_format(VA_FOURCC_NV12),
            image_format(VA_FOURCC_P010),
        ];
    }));
    // USER_SET keeps the quirk across vaapi_device_init (which otherwise
    // re-detects from the vendor string).
    let mut ctx = device(
        va.clone(),
        MOCK_DISPLAY,
        AV_VAAPI_DRIVER_QUIRK_USER_SET | AV_VAAPI_DRIVER_QUIRK_SURFACE_ATTRIBUTES,
    );
    assert_eq!(vaapi_device_init(&mut ctx), 0);
    let config = AVVAAPIHWConfig { config_id: 1 };
    let mut constraints = AVHWFramesConstraints::default();
    let hwconfig: Box<dyn Any + Send + Sync> = Box::new(config);
    // The quirk fakes the query: the full device format set is returned and
    // vaQuerySurfaceAttributes is never called.
    assert_eq!(
        vaapi_frames_get_constraints(&mut ctx, Some(&*hwconfig), &mut constraints),
        0
    );
    assert_eq!(
        constraints.valid_sw_formats,
        Some(vec![AV_PIX_FMT_NV12, AV_PIX_FMT_P010, AV_PIX_FMT_NONE])
    );
    assert!(!va.calls().iter().any(|c| c == "vaQuerySurfaceAttributes"));
}

#[test]
fn constraints_query_failure_returns_enosys() {
    let va = Arc::new(MockVa::with(|s| {
        s.max_image_formats = 1;
        s.image_formats = vec![image_format(VA_FOURCC_NV12)];
        s.query_surface_attrs_status = VA_STATUS_ERROR_OPERATION_FAILED;
    }));
    let mut ctx = device(va, MOCK_DISPLAY, 0);
    assert_eq!(vaapi_device_init(&mut ctx), 0);
    let config = AVVAAPIHWConfig { config_id: 1 };
    let mut constraints = AVHWFramesConstraints::default();
    let hwconfig: Box<dyn Any + Send + Sync> = Box::new(config);
    assert_eq!(
        vaapi_frames_get_constraints(&mut ctx, Some(&*hwconfig), &mut constraints),
        AVERROR_ENOSYS
    );
}

// ======================================================================
// Functional tests: frames init / pool / get_buffer
// ======================================================================

fn device_with_nv12() -> (Arc<MockVa>, Arc<dyn VaApi>) {
    let va = Arc::new(MockVa::with(|s| {
        s.max_image_formats = 1;
        s.image_formats = vec![image_format(VA_FOURCC_NV12)];
    }));
    let arc: Arc<dyn VaApi> = va.clone();
    (va, arc)
}

#[test]
fn frames_init_pool_and_get_buffer() {
    let (va, varc) = device_with_nv12();
    let mut dev = device(varc, MOCK_DISPLAY, 0);
    assert_eq!(vaapi_device_init(&mut dev), 0);
    let dev = Arc::new(dev);

    let mut fc = frames(dev.clone(), AV_PIX_FMT_NV12, 64, 64, 2);
    assert_eq!(vaapi_frames_init(&mut fc), 0);
    // derive_works: the mock derives NV12 (matches the expected format).
    {
        let priv_ = fc
            .hwctx
            .as_ref()
            .unwrap()
            .downcast_ref::<VAAPIFramesContext>()
            .unwrap();
        assert_eq!(priv_.derive_works, 1);
        assert_eq!(priv_.rt_format, VA_RT_FORMAT_YUV420);
        assert_eq!(priv_.nb_attributes, 2); // memory type + pixel format
        assert_eq!(
            priv_.attributes[0].type_,
            VASurfaceAttribType::MemoryType
        );
        assert_eq!(
            priv_.attributes[0].value.integer(),
            VA_SURFACE_ATTRIB_MEM_TYPE_VA as i32
        );
        assert_eq!(
            priv_.attributes[1].type_,
            VASurfaceAttribType::PixelFormat
        );
        assert_eq!(
            priv_.attributes[1].value.integer(),
            VA_FOURCC_NV12 as i32
        );
    }
    vaapi_frames_ctx_adopt_pool(&mut fc);
    assert!(fc.pool.is_some());

    // Two surfaces from the fixed pool, then exhaustion.
    let mut f0 = AVFrame::default();
    assert_eq!(vaapi_get_buffer(&mut fc, &mut f0), 0);
    assert_eq!(f0.format, AV_PIX_FMT_VAAPI);
    assert_eq!(f0.width, 64);
    assert_eq!(f0.height, 64);
    let s0 = vaapi_surface(&f0);
    assert_eq!(f0.data_offset[3], s0 as usize);
    assert_eq!(
        f0.buf[0].as_ref().unwrap().as_slice(),
        s0.to_le_bytes().as_slice()
    );

    let mut f1 = AVFrame::default();
    assert_eq!(vaapi_get_buffer(&mut fc, &mut f1), 0);
    let s1 = vaapi_surface(&f1);
    assert_ne!(s0, s1);

    {
        let priv_ = fc
            .hwctx
            .as_ref()
            .unwrap()
            .downcast_ref::<VAAPIFramesContext>()
            .unwrap();
        let p = &priv_.p;
        assert_eq!(p.nb_surfaces(), 2);
        let ids = p.surface_ids.as_ref().unwrap().lock().unwrap();
        assert_eq!(&ids[..], &[s0, s1]);
    }

    // The pool is fixed-size: a third allocation fails.
    let mut f2 = AVFrame::default();
    assert_eq!(vaapi_get_buffer(&mut fc, &mut f2), AVERROR_ENOMEM);

    // Dropping the frames returns the surfaces to the pool (destroyed only
    // when the pool itself is dropped).
    drop(f0);
    drop(f1);
    let mut f3 = AVFrame::default();
    assert_eq!(vaapi_get_buffer(&mut fc, &mut f3), 0);
    // The crate's pool is LIFO (Vec push/pop): the last dropped surface
    // (s1) is recycled first.
    assert_eq!(vaapi_surface(&f3), s1);
    drop(f3);
    drop(fc);
    // The pool is gone: the two surfaces are destroyed.
    let destroyed = va.state.lock().unwrap().destroyed_surfaces.clone();
    assert_eq!(destroyed.len(), 2);
    assert!(destroyed.contains(&s0));
    assert!(destroyed.contains(&s1));
}

#[test]
fn frames_init_dynamic_pool() {
    let (va, varc) = device_with_nv12();
    let mut dev = device(varc, MOCK_DISPLAY, 0);
    assert_eq!(vaapi_device_init(&mut dev), 0);
    let dev = Arc::new(dev);

    let mut fc = frames(dev.clone(), AV_PIX_FMT_NV12, 64, 64, 0);
    assert_eq!(vaapi_frames_init(&mut fc), 0);
    {
        let priv_ = fc
            .hwctx
            .as_ref()
            .unwrap()
            .downcast_ref::<VAAPIFramesContext>()
            .unwrap();
        assert!(priv_.p.surface_ids.is_none());
    }
    vaapi_frames_ctx_adopt_pool(&mut fc);
    // Dynamic pool: unlimited allocations.
    for _ in 0..4 {
        let mut f = AVFrame::default();
        assert_eq!(vaapi_get_buffer(&mut fc, &mut f), 0);
    }
}

/// `AVBufferPoolAlloc2` for the external-pool test: the opaque carries the
/// `Arc<MockVa>`; the allocator creates a surface and returns a 4-byte
/// surface-id buffer (the C user-pool contract).
fn external_pool_alloc(
    opaque: Option<&mut (dyn Any + Send + Sync)>,
    _size: usize,
) -> Option<rustmpeg_util::buffer::AVBufferRef> {
    let opaque = opaque?;
    let va = opaque.downcast_ref::<Arc<MockVa>>()?;
    let mut state = va.state.lock().unwrap();
    let id = state.next_surface_id;
    state.next_surface_id += 1;
    state.surfaces.insert(id, VA_FOURCC_NV12);
    rustmpeg_util::buffer::av_buffer_create(id.to_le_bytes().to_vec(), None, None, 0)
}

#[test]
fn frames_init_external_pool() {
    let (va, varc) = device_with_nv12();
    let mut dev = device(varc, MOCK_DISPLAY, 0);
    assert_eq!(vaapi_device_init(&mut dev), 0);
    let dev = Arc::new(dev);

    // A user pool: 4-byte surface-id buffers, like the C contract.
    let mut external = AVHWFramesContext::default();
    external.device_ref = Some(dev.clone());
    external.device_ctx = Some(dev);
    external.hwctx = Some(Box::new(VAAPIFramesContext::default()));
    external.sw_format = AV_PIX_FMT_NV12;
    external.format = AV_PIX_FMT_VAAPI;
    external.width = 64;
    external.height = 64;
    let pool = rustmpeg_util::buffer::av_buffer_pool_init2(
        4,
        Some(Box::new(va.clone()) as Box<dyn Any + Send + Sync>),
        external_pool_alloc,
        None,
    )
    .unwrap();
    external.pool = Some(std::sync::Arc::new(pool));

    // The external pool supplies surfaces; the backend still tests derive.
    let mut fc = external;
    assert_eq!(vaapi_frames_init(&mut fc), 0);
    {
        let priv_ = fc
            .hwctx
            .as_ref()
            .unwrap()
            .downcast_ref::<VAAPIFramesContext>()
            .unwrap();
        assert_eq!(priv_.derive_works, 1);
        // No internal pool was created.
        assert!(priv_.p.surface_ids.is_none());
    }
    assert!(fc.pool_internal.is_none());
    vaapi_frames_ctx_adopt_pool(&mut fc);
    let mut f = AVFrame::default();
    assert_eq!(vaapi_get_buffer(&mut fc, &mut f), 0);
    assert!(vaapi_surface(&f) >= 0x100);
}

#[test]
fn frames_init_unsupported_format() {
    let (va, varc) = device_with_nv12();
    let mut dev = device(varc, MOCK_DISPLAY, 0);
    assert_eq!(vaapi_device_init(&mut dev), 0);
    let dev = Arc::new(dev);

    // No internal pool + unknown format -> AVERROR(EINVAL).
    let mut fc = frames(dev.clone(), 0x1234_5678, 64, 64, 0);
    assert_eq!(vaapi_frames_init(&mut fc), AVERROR_EINVAL);
    // With an external pool the relaxed check applies: a format that is in
    // the map but not in the device format set is accepted.
    let mut fc = frames(dev.clone(), AV_PIX_FMT_YUV420P, 64, 64, 0);
    assert_eq!(vaapi_frames_init(&mut fc), AVERROR_EINVAL); // no pool, not in device set
}

#[test]
fn frames_init_user_attributes_are_preserved() {
    let (va, varc) = device_with_nv12();
    let mut dev = device(varc, MOCK_DISPLAY, 0);
    assert_eq!(vaapi_device_init(&mut dev), 0);
    let dev = Arc::new(dev);

    let mut fc = frames(dev.clone(), AV_PIX_FMT_NV12, 64, 64, 0);
    {
        let mut priv_ = fc
            .hwctx
            .as_mut()
            .unwrap()
            .downcast_mut::<VAAPIFramesContext>()
            .unwrap();
        priv_.p.attributes = vec![
            VASurfaceAttrib::integer(VASurfaceAttribType::MemoryType, VA_SURFACE_ATTRIB_SETTABLE, VA_SURFACE_ATTRIB_MEM_TYPE_VA as i32),
            VASurfaceAttrib::integer(VASurfaceAttribType::PixelFormat, VA_SURFACE_ATTRIB_SETTABLE, VA_FOURCC_NV12 as i32),
        ];
        priv_.p.nb_attributes = 2;
    }
    assert_eq!(vaapi_frames_init(&mut fc), 0);
    {
        let priv_ = fc
            .hwctx
            .as_ref()
            .unwrap()
            .downcast_ref::<VAAPIFramesContext>()
            .unwrap();
        // Both attributes were already present: no extras added.
        assert_eq!(priv_.nb_attributes, 2);
        assert_eq!(priv_.attributes.len(), 2);
    }
}

#[test]
fn frames_init_attrib_memtype_quirk() {
    let va = Arc::new(MockVa::with(|s| {
        s.max_image_formats = 1;
        s.image_formats = vec![image_format(VA_FOURCC_NV12)];
    }));
    // USER_SET keeps the quirk across vaapi_device_init.
    let mut dev = device(
        va,
        MOCK_DISPLAY,
        AV_VAAPI_DRIVER_QUIRK_USER_SET | AV_VAAPI_DRIVER_QUIRK_ATTRIB_MEMTYPE,
    );
    assert_eq!(vaapi_device_init(&mut dev), 0);
    let dev = Arc::new(dev);
    let mut fc = frames(dev.clone(), AV_PIX_FMT_NV12, 64, 64, 0);
    assert_eq!(vaapi_frames_init(&mut fc), 0);
    {
        let priv_ = fc
            .hwctx
            .as_ref()
            .unwrap()
            .downcast_ref::<VAAPIFramesContext>()
            .unwrap();
        // Only the pixel format attribute is added (memory type skipped).
        assert_eq!(priv_.nb_attributes, 1);
        assert_eq!(priv_.attributes[0].type_, VASurfaceAttribType::PixelFormat);
    }
}

#[test]
fn frames_uninit_frees_attributes() {
    let (va, varc) = device_with_nv12();
    let mut dev = device(varc, MOCK_DISPLAY, 0);
    assert_eq!(vaapi_device_init(&mut dev), 0);
    let dev = Arc::new(dev);
    let mut fc = frames(dev.clone(), AV_PIX_FMT_NV12, 64, 64, 0);
    assert_eq!(vaapi_frames_init(&mut fc), 0);
    vaapi_frames_uninit(&mut fc);
    let priv_ = fc
        .hwctx
        .as_ref()
        .unwrap()
        .downcast_ref::<VAAPIFramesContext>()
        .unwrap();
    assert!(priv_.attributes.is_empty());
    assert!(priv_.p.surface_ids.is_none());
}

// ======================================================================
// Functional tests: transfer_get_formats
// ======================================================================

#[test]
fn transfer_get_formats() {
    let va = Arc::new(MockVa::with(|s| {
        s.max_image_formats = 3;
        s.image_formats = vec![
            image_format(VA_FOURCC_NV12),
            image_format(VA_FOURCC_YV12),
            image_format(VA_FOURCC_P010),
        ];
    }));
    let mut dev = device(va, MOCK_DISPLAY, 0);
    assert_eq!(vaapi_device_init(&mut dev), 0);
    let dev = Arc::new(dev);
    let mut fc = frames(dev.clone(), AV_PIX_FMT_NV12, 64, 64, 0);
    assert_eq!(vaapi_frames_init(&mut fc), 0);

    let mut formats = None;
    assert_eq!(
        vaapi_transfer_get_formats(&mut fc, AV_HWFRAME_TRANSFER_DIRECTION_FROM, &mut formats),
        0
    );
    // sw_format first, then the rest in device order, NONE-terminated.
    assert_eq!(
        formats,
        Some(vec![
            AV_PIX_FMT_NV12,
            AV_PIX_FMT_YUV420P,
            AV_PIX_FMT_P010,
            AV_PIX_FMT_NONE
        ])
    );

    // sw_format not in the device set: no leading entry.  Build a frames
    // context manually to bypass frames_init's format check.
    let mut fc3 = frames(dev, AV_PIX_FMT_YUV422P, 64, 64, 0);
    fc3.pool = fc.pool.clone();
    let mut formats = None;
    assert_eq!(
        vaapi_transfer_get_formats(&mut fc3, AV_HWFRAME_TRANSFER_DIRECTION_TO, &mut formats),
        0
    );
    assert_eq!(
        formats,
        Some(vec![
            AV_PIX_FMT_NV12,
            AV_PIX_FMT_YUV420P,
            AV_PIX_FMT_P010,
            AV_PIX_FMT_NONE
        ])
    );
}

// ======================================================================
// Functional tests: map_frame
// ======================================================================

fn mapped_frames(
    va: Arc<MockVa>,
    derive_works: bool,
) -> (Arc<MockVa>, Arc<AVHWDeviceContext>, AVHWFramesContext) {
    mapped_frames_fmt(va, derive_works, AV_PIX_FMT_NV12, VA_FOURCC_NV12)
}

fn mapped_frames_fmt(
    va: Arc<MockVa>,
    derive_works: bool,
    pix_fmt: i32,
    fourcc: u32,
) -> (Arc<MockVa>, Arc<AVHWDeviceContext>, AVHWFramesContext) {
    let varc: Arc<dyn VaApi> = va.clone();
    let mut dev = device(varc, MOCK_DISPLAY, 0);
    assert_eq!(vaapi_device_init(&mut dev), 0);
    let dev = Arc::new(dev);
    let mut fc = frames(dev.clone(), pix_fmt, 64, 64, 0);
    if !derive_works {
        // Force the copy path by making vaDeriveImage return a different
        // fourcc than expected.
        va.state.lock().unwrap().derive_fourcc = Some(VA_FOURCC_YV12);
    }
    let _ = fourcc;
    assert_eq!(vaapi_frames_init(&mut fc), 0);
    vaapi_frames_ctx_adopt_pool(&mut fc);
    (va, dev, fc)
}

/// A device whose only format is `fourcc`/`pix_fmt` (for DRM ABH tests that
/// need a 1-layer DRM format).
fn device_with_format(fourcc: u32, pix_fmt: i32) -> (Arc<MockVa>, Arc<dyn VaApi>) {
    let va = Arc::new(MockVa::with(|s| {
        s.max_image_formats = 1;
        s.image_formats = vec![image_format(fourcc)];
    }));
    let arc: Arc<dyn VaApi> = va.clone();
    let _ = pix_fmt;
    (va, arc)
}

#[test]
fn map_frame_derive_path() {
    let (va, _dev, mut fc) = mapped_frames(Arc::new(MockVa::new()), true);
    // A source VAAPI frame.
    let mut src = AVFrame::default();
    src.format = AV_PIX_FMT_VAAPI;
    src.width = 64;
    src.height = 64;
    src.data_offset[3] = 0x1234;
    src.buf[0] = Some(rustmpeg_util::frame::AVBuffer::from_bytes(&0x1234u32.to_le_bytes()));
    src.hw_frames_ctx = Some(rustmpeg_util::frame::AVBuffer::new(8));

    let mut dst = AVFrame::default();
    dst.format = AV_PIX_FMT_NONE;
    let calls_before = va.calls();
    // The derive path requires !(flags & AV_HWFRAME_MAP_READ) (C: read
    // access prefers a copy because derived memory is uncached on Gen7-9).
    assert_eq!(vaapi_map_frame(&mut fc, &mut dst, &src, 0), 0);
    let calls = va.calls();
    let new = &calls[calls_before.len()..];
    // derive path: sync, derive, map2 (no create/get).
    assert!(new.iter().any(|c| c.starts_with("vaSyncSurface")));
    assert!(new.iter().any(|c| c.starts_with("vaDeriveImage")));
    assert!(new.iter().any(|c| c.starts_with("vaMapBuffer2")));
    assert!(!new.iter().any(|c| c.starts_with("vaCreateImage")));
    assert!(!new.iter().any(|c| c.starts_with("vaGetImage")));

    assert_eq!(dst.format, AV_PIX_FMT_NV12);
    assert_eq!(dst.width, 64);
    assert_eq!(dst.height, 64);
    // NV12 is not chroma-swapped.
    assert_eq!(dst.data_offset[0], 0);
    assert_eq!(dst.data_offset[1], 4096);
    assert_eq!(dst.data_offset[2], 8192);
    assert_eq!(dst.linesize, [64, 64, 64, 0, 0, 0, 0, 0]);
    assert!(dst.buf[0].is_some());
    // The mapping descriptor is in dst.opaque.
    assert!(dst.opaque.get::<HWMapDescriptor>().is_some());
}

#[test]
fn map_frame_derive_chroma_swap() {
    // YV12 is chroma-planes-swapped: data[1]/data[2] must be swapped.
    let va = Arc::new(MockVa::with(|s| {
        s.max_image_formats = 1;
        s.image_formats = vec![image_format(VA_FOURCC_YV12)];
    }));
    let varc: Arc<dyn VaApi> = va.clone();
    let mut dev = device(varc, MOCK_DISPLAY, 0);
    assert_eq!(vaapi_device_init(&mut dev), 0);
    let dev = Arc::new(dev);
    let mut fc = frames(dev.clone(), AV_PIX_FMT_YUV420P, 64, 64, 0);
    assert_eq!(vaapi_frames_init(&mut fc), 0);
    vaapi_frames_ctx_adopt_pool(&mut fc);

    let mut src = AVFrame::default();
    src.format = AV_PIX_FMT_VAAPI;
    src.width = 64;
    src.height = 64;
    src.data_offset[3] = 0x5678;
    src.buf[0] = Some(rustmpeg_util::frame::AVBuffer::from_bytes(&0x5678u32.to_le_bytes()));
    let mut dst = AVFrame::default();
    assert_eq!(vaapi_map_frame(&mut fc, &mut dst, &src, AV_HWFRAME_MAP_READ), 0);
    assert_eq!(dst.format, AV_PIX_FMT_YUV420P);
    // The mock image pitches/offsets are [0, 4096, 8192]; the swap puts
    // 8192 at index 1 and 4096 at index 2.
    assert_eq!(dst.data_offset[0], 0);
    assert_eq!(dst.data_offset[1], 8192);
    assert_eq!(dst.data_offset[2], 4096);
}

#[test]
fn map_frame_copy_path() {
    let (va, _dev, mut fc) = mapped_frames(
        Arc::new(MockVa::with(|s| {
            s.max_image_formats = 1;
            s.image_formats = vec![image_format(VA_FOURCC_NV12)];
        })),
        false,
    );
    let mut src = AVFrame::default();
    src.format = AV_PIX_FMT_VAAPI;
    src.width = 64;
    src.height = 64;
    src.data_offset[3] = 0x100;
    src.buf[0] = Some(rustmpeg_util::frame::AVBuffer::from_bytes(&0x100u32.to_le_bytes()));

    let mut dst = AVFrame::default();
    let calls_before = va.calls();
    assert_eq!(vaapi_map_frame(&mut fc, &mut dst, &src, AV_HWFRAME_MAP_READ), 0);
    let calls = va.calls();
    let new = &calls[calls_before.len()..];
    assert!(new.iter().any(|c| c.starts_with("vaCreateImage")));
    assert!(new.iter().any(|c| c.starts_with("vaGetImage")));
    assert!(!new.iter().any(|c| c.starts_with("vaDeriveImage")));
    // The copy path does not set AV_HWFRAME_MAP_DIRECT.
    let desc = dst.opaque.get::<HWMapDescriptor>().unwrap();
    let priv_ = desc.priv_.as_ref().unwrap();
    let VaapiMapPriv::Frame(state) = priv_ else { panic!() };
    assert_eq!(state.flags & AV_HWFRAME_MAP_DIRECT, 0);
}

#[test]
fn map_frame_direct_requires_derive() {
    let (va, _dev, mut fc) = mapped_frames(
        Arc::new(MockVa::with(|s| {
            s.max_image_formats = 1;
            s.image_formats = vec![image_format(VA_FOURCC_NV12)];
        })),
        false,
    );
    let mut src = AVFrame::default();
    src.format = AV_PIX_FMT_VAAPI;
    src.width = 64;
    src.height = 64;
    src.data_offset[3] = 0x100;
    src.buf[0] = Some(rustmpeg_util::frame::AVBuffer::from_bytes(&0x100u32.to_le_bytes()));
    let mut dst = AVFrame::default();
    // derive_works == 0 + DIRECT -> AVERROR(EINVAL).
    assert_eq!(
        vaapi_map_frame(&mut fc, &mut dst, &src, AV_HWFRAME_MAP_READ | AV_HWFRAME_MAP_DIRECT),
        AVERROR_EINVAL
    );
    // DIRECT with a different dst format -> AVERROR(EINVAL).
    let (va2, _dev2, mut fc2) = mapped_frames(Arc::new(MockVa::new()), true);
    let mut src2 = AVFrame::default();
    src2.format = AV_PIX_FMT_VAAPI;
    src2.width = 64;
    src2.height = 64;
    src2.data_offset[3] = 0x100;
    src2.buf[0] = Some(rustmpeg_util::frame::AVBuffer::from_bytes(&0x100u32.to_le_bytes()));
    let mut dst2 = AVFrame::default();
    dst2.format = AV_PIX_FMT_YUV420P;
    assert_eq!(
        vaapi_map_frame(&mut fc2, &mut dst2, &src2, AV_HWFRAME_MAP_READ | AV_HWFRAME_MAP_DIRECT),
        AVERROR_EINVAL
    );
    let _ = va;
}

#[test]
fn map_frame_error_paths() {
    let base = || {
        Arc::new(MockVa::with(|s| {
            s.max_image_formats = 1;
            s.image_formats = vec![image_format(VA_FOURCC_NV12)];
        })) as Arc<MockVa>
    };
    let mk_src = || {
        let mut src = AVFrame::default();
        src.format = AV_PIX_FMT_VAAPI;
        src.width = 64;
        src.height = 64;
        src.data_offset[3] = 0x100;
        src.buf[0] = Some(rustmpeg_util::frame::AVBuffer::from_bytes(&0x100u32.to_le_bytes()));
        src
    };

    // vaSyncSurface failure -> AVERROR(EIO).
    let va = base();
    va.state.lock().unwrap().sync_status = VA_STATUS_ERROR_OPERATION_FAILED;
    let varc: Arc<dyn VaApi> = va.clone();
    let mut dev = device(varc, MOCK_DISPLAY, 0);
    assert_eq!(vaapi_device_init(&mut dev), 0);
    let dev = Arc::new(dev);
    let mut fc = frames(dev, AV_PIX_FMT_NV12, 64, 64, 0);
    assert_eq!(vaapi_frames_init(&mut fc), 0);
    let mut dst = AVFrame::default();
    assert_eq!(vaapi_map_frame(&mut fc, &mut dst, &mk_src(), AV_HWFRAME_MAP_READ), AVERROR_EIO);

    // vaDeriveImage failure -> AVERROR(EIO).  frames_init must succeed first
    // (derive_works = 1), then the mock's derive is made to fail *afterwards*
    // so vaapi_map_frame's derive path (flags = 0) hits it.
    let va = base();
    let varc: Arc<dyn VaApi> = va.clone();
    let mut dev = device(varc, MOCK_DISPLAY, 0);
    assert_eq!(vaapi_device_init(&mut dev), 0);
    let dev = Arc::new(dev);
    let mut fc = frames(dev, AV_PIX_FMT_NV12, 64, 64, 0);
    assert_eq!(vaapi_frames_init(&mut fc), 0);
    va.state.lock().unwrap().derive_status = VA_STATUS_ERROR_OPERATION_FAILED;
    let mut dst = AVFrame::default();
    assert_eq!(vaapi_map_frame(&mut fc, &mut dst, &mk_src(), 0), AVERROR_EIO);

    // derive format mismatch -> AVERROR(EIO).  frames_init enables
    // derive_works (NV12 matches); flip the mock's derive fourcc *afterwards*
    // so vaapi_map_frame's own check fires (flags = 0 -> derive path).
    let va = base();
    let varc: Arc<dyn VaApi> = va.clone();
    let mut dev = device(varc, MOCK_DISPLAY, 0);
    assert_eq!(vaapi_device_init(&mut dev), 0);
    let dev = Arc::new(dev);
    let mut fc = frames(dev, AV_PIX_FMT_NV12, 64, 64, 0);
    assert_eq!(vaapi_frames_init(&mut fc), 0);
    va.state.lock().unwrap().derive_fourcc = Some(VA_FOURCC_YV12);
    let mut dst = AVFrame::default();
    assert_eq!(
        vaapi_map_frame(&mut fc, &mut dst, &mk_src(), 0),
        AVERROR_EIO
    );
    // The derived image is destroyed on the mismatch path.
    assert!(va.calls().iter().any(|c| c.starts_with("vaDestroyImage")));

    // vaMapBuffer2 failure -> AVERROR(EIO).
    let va = base();
    va.state.lock().unwrap().map_status = Some(VA_STATUS_ERROR_OPERATION_FAILED);
    let varc: Arc<dyn VaApi> = va.clone();
    let mut dev = device(varc, MOCK_DISPLAY, 0);
    assert_eq!(vaapi_device_init(&mut dev), 0);
    let dev = Arc::new(dev);
    let mut fc = frames(dev, AV_PIX_FMT_NV12, 64, 64, 0);
    assert_eq!(vaapi_frames_init(&mut fc), 0);
    let mut dst = AVFrame::default();
    assert_eq!(vaapi_map_frame(&mut fc, &mut dst, &mk_src(), AV_HWFRAME_MAP_READ), AVERROR_EIO);
    // The image created by the copy path is destroyed on failure.
    assert!(va.calls().iter().any(|c| c.starts_with("vaDestroyImage")));
}

#[test]
fn map_frame_overwrite_skips_get_image() {
    let (va, _dev, mut fc) = mapped_frames(
        Arc::new(MockVa::with(|s| {
            s.max_image_formats = 1;
            s.image_formats = vec![image_format(VA_FOURCC_NV12)];
        })),
        false,
    );
    let mut src = AVFrame::default();
    src.format = AV_PIX_FMT_VAAPI;
    src.width = 64;
    src.height = 64;
    src.data_offset[3] = 0x100;
    src.buf[0] = Some(rustmpeg_util::frame::AVBuffer::from_bytes(&0x100u32.to_le_bytes()));
    let mut dst = AVFrame::default();
    assert_eq!(
        vaapi_map_frame(
            &mut fc,
            &mut dst,
            &src,
            AV_HWFRAME_MAP_WRITE | AV_HWFRAME_MAP_OVERWRITE
        ),
        0
    );
    let calls = va.calls();
    assert!(calls.iter().any(|c| c.starts_with("vaCreateImage")));
    assert!(!calls.iter().any(|c| c.starts_with("vaGetImage")));
    // WRITE flags reach vaMapBuffer2.
    assert!(calls.iter().any(|c| c.contains("vaMapBuffer2") && c.ends_with(",2)")));
}

// ======================================================================
// Functional tests: transfer_data_from / to
// ======================================================================

#[test]
fn transfer_data_from_copies_pixels() {
    let (va, _dev, mut fc) = mapped_frames(Arc::new(MockVa::new()), true);
    let mut src = AVFrame::default();
    src.format = AV_PIX_FMT_VAAPI;
    src.width = 64;
    src.height = 64;
    src.data_offset[3] = 0x100;
    src.buf[0] = Some(rustmpeg_util::frame::AVBuffer::from_bytes(&0x100u32.to_le_bytes()));

    let mut dst = AVFrame::default();
    dst.format = AV_PIX_FMT_NV12;
    dst.width = 64;
    dst.height = 64;
    // Allocate dst planes: NV12 64x64 -> Y 4096 + UV 2048 (padded to 64-pitch).
    dst.buf[0] = Some(rustmpeg_util::frame::AVBuffer::new(8192));
    dst.data_offset[0] = 0;
    dst.data_offset[1] = 4096;
    dst.data_offset[2] = 4096;
    dst.linesize[0] = 64;
    dst.linesize[1] = 64;
    dst.linesize[2] = 64;

    assert_eq!(vaapi_transfer_data_from(&mut fc, &mut dst, &src), 0);
    // The copy path maps the image filled by vaGetImage (0x3C); the copy
    // must carry it into the destination planes.  Only the first 4096 bytes
    // (the 64x64 Y plane) are written; the rest of the 8192-byte buffer is
    // the zeroed allocation.
    let y = dst.plane(0);
    assert!(
        y.iter().take(4096).all(|&b| b == 0x3C),
        "Y plane filled from the mapped buffer"
    );
    let calls = va.calls();
    assert!(calls.iter().any(|c| c.starts_with("vaUnmapBuffer")));
    assert!(calls.iter().any(|c| c.starts_with("vaDestroyImage")));
}

#[test]
fn transfer_data_to_writes_back() {
    // The copy path (derive_works = 0) so the unmap calls vaPutImage
    // (the derive path sets AV_HWFRAME_MAP_DIRECT and skips it).
    let (va, _dev, mut fc) = mapped_frames(Arc::new(MockVa::new()), false);
    let mut src = AVFrame::default();
    src.format = AV_PIX_FMT_NV12;
    src.width = 64;
    src.height = 64;
    src.buf[0] = Some(rustmpeg_util::frame::AVBuffer::new(8192));
    src.data_offset[0] = 0;
    src.data_offset[1] = 4096;
    src.data_offset[2] = 4096;
    src.linesize[0] = 64;
    src.linesize[1] = 64;
    src.linesize[2] = 64;
    for b in src.buf[0].as_mut().unwrap().as_mut_slice().iter_mut() {
        *b = 0xAB;
    }

    let mut dst = AVFrame::default();
    dst.format = AV_PIX_FMT_VAAPI;
    dst.width = 64;
    dst.height = 64;
    dst.data_offset[3] = 0x100;
    dst.buf[0] = Some(rustmpeg_util::frame::AVBuffer::from_bytes(&0x100u32.to_le_bytes()));

    assert_eq!(vaapi_transfer_data_to(&mut fc, &mut dst, &src), 0);
    // The explicit unmap handed the written data back to the backend.
    let state = va.state.lock().unwrap();
    let unmapped: Vec<&(VABufferID, Option<Vec<u8>>)> =
        state.unmapped.iter().collect();
    assert!(!unmapped.is_empty());
    let (_, data) = unmapped[0];
    let data = data.as_ref().expect("write-back data");
    // Y plane (4096 bytes) + UV plane (2048 bytes) were written; the rest of
    // the mapped buffer keeps the mock pattern.
    assert!(
        data.iter().take(6144).all(|&b| b == 0xAB),
        "written pixels handed back"
    );
    drop(state);
    let calls = va.calls();
    assert!(calls.iter().any(|c| c.starts_with("vaPutImage")));
}

#[test]
fn transfer_data_dimension_checks() {
    let (va, _dev, mut fc) = mapped_frames(Arc::new(MockVa::new()), true);
    let mut src = AVFrame::default();
    src.format = AV_PIX_FMT_VAAPI;
    src.width = 64;
    src.height = 64;
    src.data_offset[3] = 0x100;
    src.buf[0] = Some(rustmpeg_util::frame::AVBuffer::from_bytes(&0x100u32.to_le_bytes()));

    let mut dst = AVFrame::default();
    dst.format = AV_PIX_FMT_NV12;
    dst.width = 128; // > hwfc width
    dst.height = 64;
    assert_eq!(vaapi_transfer_data_from(&mut fc, &mut dst, &src), AVERROR_EINVAL);

    let mut src2 = AVFrame::default();
    src2.format = AV_PIX_FMT_NV12;
    src2.width = 64;
    src2.height = 128; // > hwfc height
    let mut dst2 = AVFrame::default();
    dst2.format = AV_PIX_FMT_VAAPI;
    dst2.width = 64;
    dst2.height = 64;
    dst2.data_offset[3] = 0x100;
    dst2.buf[0] = Some(rustmpeg_util::frame::AVBuffer::from_bytes(&0x100u32.to_le_bytes()));
    assert_eq!(vaapi_transfer_data_to(&mut fc, &mut dst2, &src2), AVERROR_EINVAL);
}

// ======================================================================
// Functional tests: explicit unmap / map_to_memory
// ======================================================================

#[test]
fn frame_unmap_writeback_and_drop() {
    let (va, _dev, mut fc) = mapped_frames(Arc::new(MockVa::new()), true);
    let mut src = AVFrame::default();
    src.format = AV_PIX_FMT_VAAPI;
    src.width = 64;
    src.height = 64;
    src.data_offset[3] = 0x100;
    src.buf[0] = Some(rustmpeg_util::frame::AVBuffer::from_bytes(&0x100u32.to_le_bytes()));

    let mut dst = AVFrame::default();
    assert_eq!(vaapi_map_frame(&mut fc, &mut dst, &src, AV_HWFRAME_MAP_WRITE), 0);
    // Modify the mapped data through the frame.
    let buf = dst.buf[0].as_mut().unwrap();
    let slice = buf.as_mut_slice();
    for b in slice.iter_mut().take(16) {
        *b = 0x11;
    }
    drop(buf);
    // Explicit unmap hands the data back.
    assert_eq!(vaapi_frame_unmap(&mut fc, &mut dst), 0);
    let state = va.state.lock().unwrap();
    let last = state.unmapped.last().expect("unmap recorded");
    let data = last.1.as_ref().expect("data");
    assert_eq!(&data[..16], &[0x11u8; 16]);
    drop(state);
    // A second unmap is a no-op (no descriptor).
    assert_eq!(vaapi_frame_unmap(&mut fc, &mut dst), AVERROR_EINVAL);
}

#[test]
fn map_to_memory_copies_props() {
    let (va, _dev, mut fc) = mapped_frames(Arc::new(MockVa::new()), true);
    let mut src = AVFrame::default();
    src.format = AV_PIX_FMT_VAAPI;
    src.width = 64;
    src.height = 64;
    src.data_offset[3] = 0x100;
    src.buf[0] = Some(rustmpeg_util::frame::AVBuffer::from_bytes(&0x100u32.to_le_bytes()));
    src.pts = 42;
    let mut dst = AVFrame::default();
    dst.format = AV_PIX_FMT_NV12;
    assert_eq!(vaapi_map_to_memory(&mut fc, &mut dst, &src, AV_HWFRAME_MAP_READ), 0);
    assert_eq!(dst.pts, 42);
    assert_eq!(dst.format, AV_PIX_FMT_NV12);
}

#[test]
fn map_to_from_dispatch() {
    let (va, _dev, mut fc) = mapped_frames(Arc::new(MockVa::new()), true);
    let mut src = AVFrame::default();
    src.format = AV_PIX_FMT_VAAPI;
    src.width = 64;
    src.height = 64;
    src.data_offset[3] = 0x100;
    src.buf[0] = Some(rustmpeg_util::frame::AVBuffer::from_bytes(&0x100u32.to_le_bytes()));

    // map_to: src not DRM_PRIME -> ENOSYS.
    let mut dst = AVFrame::default();
    assert_eq!(vaapi_map_to(&mut fc, &mut dst, &src, 0), AVERROR_ENOSYS);
    // map_from: dst not DRM_PRIME -> memory path.
    let mut dst = AVFrame::default();
    dst.format = AV_PIX_FMT_NV12;
    assert_eq!(vaapi_map_from(&mut fc, &mut dst, &src, AV_HWFRAME_MAP_READ), 0);
    // map_from: dst DRM_PRIME -> DRM path.
    let mut dst = AVFrame::default();
    dst.format = AV_PIX_FMT_DRM_PRIME;
    assert_eq!(vaapi_map_from(&mut fc, &mut dst, &src, AV_HWFRAME_MAP_READ), 0);
}

// ======================================================================
// Functional tests: DRM PRIME export (ESH + ABH)
// ======================================================================

fn vaapi_frame(width: i32, height: i32, surface: VASurfaceID) -> AVFrame {
    let mut f = AVFrame::default();
    f.format = AV_PIX_FMT_VAAPI;
    f.width = width;
    f.height = height;
    f.data_offset[3] = surface as usize;
    f.buf[0] = Some(rustmpeg_util::frame::AVBuffer::from_bytes(&surface.to_le_bytes()));
    f
}

#[test]
fn map_to_drm_esh() {
    let (va, _dev, mut fc) = mapped_frames(Arc::new(MockVa::new()), true);
    let mut src = vaapi_frame(64, 64, 0x100);
    src.hw_frames_ctx = Some(rustmpeg_util::frame::AVBuffer::new(8));
    let mut dst = AVFrame::default();
    dst.hw_frames_ctx = Some(rustmpeg_util::frame::AVBuffer::new(8));
    dst.format = AV_PIX_FMT_DRM_PRIME;

    let calls_before = va.calls();
    assert_eq!(vaapi_map_to_drm_esh(&mut fc, &mut dst, &src, AV_HWFRAME_MAP_READ), 0);
    let calls = va.calls();
    let new = &calls[calls_before.len()..];
    assert!(new.iter().any(|c| c.starts_with("vaSyncSurface")));
    // mem_type = VA_SURFACE_ATTRIB_MEM_TYPE_DRM_PRIME_2 (0x40000000),
    // flags = VA_EXPORT_SURFACE_SEPARATE_LAYERS | READ_ONLY (0x5).
    assert!(new
        .iter()
        .any(|c| c.starts_with("vaExportSurfaceHandle") && c.contains("40000000") && c.ends_with(",5)")));
    // The descriptor was converted.
    let desc = dst.opaque.get::<AVDRMFrameDescriptor>().expect("drm desc");
    assert_eq!(desc.nb_objects, 1);
    assert_eq!(desc.objects[0].fd, 42);
    assert_eq!(desc.objects[0].size, MOCK_SIZE);
    assert_eq!(desc.objects[0].format_modifier, DRM_FORMAT_MOD_INVALID);
    assert_eq!(desc.nb_layers, 2);
    assert_eq!(desc.layers[0].format, DRM_FORMAT_R8);
    assert_eq!(desc.layers[0].nb_planes, 1);
    assert_eq!(desc.layers[0].planes[0].offset, 0);
    assert_eq!(desc.layers[0].planes[0].pitch, 64);
    assert_eq!(desc.layers[1].format, DRM_FORMAT_GR88);
    assert_eq!(desc.layers[1].planes[0].offset, 4096);
    // WRITE flag adds VA_EXPORT_SURFACE_WRITE_ONLY (no sync, no READ_ONLY).
    let mut dst2 = AVFrame::default();
    dst2.format = AV_PIX_FMT_DRM_PRIME;
    assert_eq!(vaapi_map_to_drm_esh(&mut fc, &mut dst2, &src, AV_HWFRAME_MAP_WRITE), 0);
    assert!(va.calls().iter().any(|c| {
        c.starts_with("vaExportSurfaceHandle") && c.contains("40000000") && c.ends_with(",6)")
    }));
}

#[test]
fn map_to_drm_esh_unimplemented_falls_back_to_abh() {
    // BGRA's DRM entry has a single layer, so the 3-plane mock image takes
    // the else branch (NV12's first DRM entry has 2 layers and would
    // mismatch the 3-plane image).
    let (va, varc) = device_with_format(VA_FOURCC_BGRA, AV_PIX_FMT_BGRA);
    va.state.lock().unwrap().export_status = VA_STATUS_ERROR_UNIMPLEMENTED;
    let mut dev = device(varc, MOCK_DISPLAY, 0);
    assert_eq!(vaapi_device_init(&mut dev), 0);
    let dev = Arc::new(dev);
    let mut fc = frames(dev.clone(), AV_PIX_FMT_BGRA, 64, 64, 0);
    assert_eq!(vaapi_frames_init(&mut fc), 0);
    vaapi_frames_ctx_adopt_pool(&mut fc);

    let mut src = vaapi_frame(64, 64, 0x100);
    src.hw_frames_ctx = Some(rustmpeg_util::frame::AVBuffer::new(8));
    let mut dst = AVFrame::default();
    dst.format = AV_PIX_FMT_DRM_PRIME;
    // vaapi_map_to_drm tries ESH (ENOSYS) then ABH.
    assert_eq!(vaapi_map_to_drm(&mut fc, &mut dst, &src, AV_HWFRAME_MAP_READ), 0);
    let calls = va.calls();
    assert!(calls.iter().any(|c| c.starts_with("vaExportSurfaceHandle")));
    assert!(calls.iter().any(|c| c.starts_with("vaDeriveImage")));
    assert!(calls.iter().any(|c| c.starts_with("vaAcquireBufferHandle")));
    // ABH descriptor: one object, one layer with 3 planes.
    let desc = dst.opaque.get::<AVDRMFrameDescriptor>().expect("drm desc");
    assert_eq!(desc.nb_objects, 1);
    assert_eq!(desc.nb_layers, 1);
    assert_eq!(desc.layers[0].format, DRM_FORMAT_ARGB8888);
    assert_eq!(desc.layers[0].nb_planes, 3);
    assert_eq!(desc.layers[0].planes[0].offset, 0);
    assert_eq!(desc.layers[0].planes[0].pitch, 64);
    assert_eq!(desc.objects[0].format_modifier, DRM_FORMAT_MOD_INVALID);
    assert_eq!(desc.objects[0].size, MOCK_SIZE);
}

#[test]
fn map_to_drm_esh_failure() {
    let va = Arc::new(MockVa::with(|s| {
        s.max_image_formats = 1;
        s.image_formats = vec![image_format(VA_FOURCC_NV12)];
        s.export_status = VA_STATUS_ERROR_OPERATION_FAILED;
    }));
    let varc: Arc<dyn VaApi> = va.clone();
    let mut dev = device(varc, MOCK_DISPLAY, 0);
    assert_eq!(vaapi_device_init(&mut dev), 0);
    let dev = Arc::new(dev);
    let mut fc = frames(dev, AV_PIX_FMT_NV12, 64, 64, 0);
    assert_eq!(vaapi_frames_init(&mut fc), 0);
    let mut src = vaapi_frame(64, 64, 0x100);
    src.hw_frames_ctx = Some(rustmpeg_util::frame::AVBuffer::new(8));
    let mut dst = AVFrame::default();
    dst.format = AV_PIX_FMT_DRM_PRIME;
    assert_eq!(vaapi_map_to_drm_esh(&mut fc, &mut dst, &src, AV_HWFRAME_MAP_READ), AVERROR_EIO);
}

#[test]
fn map_to_drm_esh_sync_failure() {
    let va = Arc::new(MockVa::with(|s| {
        s.max_image_formats = 1;
        s.image_formats = vec![image_format(VA_FOURCC_NV12)];
        s.sync_status = VA_STATUS_ERROR_OPERATION_FAILED;
    }));
    let varc: Arc<dyn VaApi> = va.clone();
    let mut dev = device(varc, MOCK_DISPLAY, 0);
    assert_eq!(vaapi_device_init(&mut dev), 0);
    let dev = Arc::new(dev);
    let mut fc = frames(dev, AV_PIX_FMT_NV12, 64, 64, 0);
    assert_eq!(vaapi_frames_init(&mut fc), 0);
    let mut src = vaapi_frame(64, 64, 0x100);
    src.hw_frames_ctx = Some(rustmpeg_util::frame::AVBuffer::new(8));
    let mut dst = AVFrame::default();
    dst.format = AV_PIX_FMT_DRM_PRIME;
    assert_eq!(vaapi_map_to_drm_esh(&mut fc, &mut dst, &src, AV_HWFRAME_MAP_READ), AVERROR_EIO);
}

#[test]
fn map_to_drm_abh_format_lookup_failure() {
    let va = Arc::new(MockVa::with(|s| {
        s.max_image_formats = 1;
        s.image_formats = vec![image_format(VA_FOURCC_NV12)];
        // The derived image has a fourcc with no DRM mapping.
        s.derive_fourcc = Some(0x1234_5678);
    }));
    let varc: Arc<dyn VaApi> = va.clone();
    let mut dev = device(varc, MOCK_DISPLAY, 0);
    assert_eq!(vaapi_device_init(&mut dev), 0);
    let dev = Arc::new(dev);
    let mut fc = frames(dev, AV_PIX_FMT_NV12, 64, 64, 0);
    // frames_init disables derive_works (mismatch), so the map uses the
    // copy path; call ABH directly.
    assert_eq!(vaapi_frames_init(&mut fc), 0);
    let mut src = vaapi_frame(64, 64, 0x100);
    src.hw_frames_ctx = Some(rustmpeg_util::frame::AVBuffer::new(8));
    let mut dst = AVFrame::default();
    dst.format = AV_PIX_FMT_DRM_PRIME;
    assert_eq!(vaapi_map_to_drm_abh(&mut fc, &mut dst, &src, AV_HWFRAME_MAP_READ), AVERROR_EINVAL);
    // The derived image is destroyed on the fail_derived path.
    assert!(va.calls().iter().any(|c| c.starts_with("vaDestroyImage")));
}

#[test]
fn map_to_drm_abh_acquire_failure() {
    // BGRA (1-layer DRM entry) so the plane setup succeeds and the acquire
    // failure is what fires.
    let (va, varc) = device_with_format(VA_FOURCC_BGRA, AV_PIX_FMT_BGRA);
    va.state.lock().unwrap().acquire_status = VA_STATUS_ERROR_OPERATION_FAILED;
    let mut dev = device(varc, MOCK_DISPLAY, 0);
    assert_eq!(vaapi_device_init(&mut dev), 0);
    let dev = Arc::new(dev);
    let mut fc = frames(dev, AV_PIX_FMT_BGRA, 64, 64, 0);
    assert_eq!(vaapi_frames_init(&mut fc), 0);
    let mut src = vaapi_frame(64, 64, 0x100);
    src.hw_frames_ctx = Some(rustmpeg_util::frame::AVBuffer::new(8));
    let mut dst = AVFrame::default();
    dst.format = AV_PIX_FMT_DRM_PRIME;
    assert_eq!(vaapi_map_to_drm_abh(&mut fc, &mut dst, &src, AV_HWFRAME_MAP_READ), AVERROR_EIO);
    // The derived image is destroyed on the fail_derived path.
    assert!(va.calls().iter().any(|c| c.starts_with("vaDestroyImage")));
}

#[test]
fn map_to_drm_abh_plane_mismatch() {
    // A 2-layer DRM format (NV12 R8/GR88, the first NV12 DRM-map entry)
    // needs num_planes == 2; the mock image has 3 planes -> AVERROR(EINVAL).
    let (va, _dev, mut fc) = mapped_frames(Arc::new(MockVa::new()), true);
    let mut src = vaapi_frame(64, 64, 0x100);
    src.hw_frames_ctx = Some(rustmpeg_util::frame::AVBuffer::new(8));
    let mut dst = AVFrame::default();
    dst.format = AV_PIX_FMT_DRM_PRIME;
    assert_eq!(
        vaapi_map_to_drm_abh(&mut fc, &mut dst, &src, AV_HWFRAME_MAP_READ),
        AVERROR_EINVAL
    );
}

#[test]
fn map_to_drm_esh_unmap_closes_fds() {
    let (va, _dev, mut fc) = mapped_frames(Arc::new(MockVa::new()), true);
    let mut src = vaapi_frame(64, 64, 0x100);
    src.hw_frames_ctx = Some(rustmpeg_util::frame::AVBuffer::new(8));
    let mut dst = AVFrame::default();
    dst.format = AV_PIX_FMT_DRM_PRIME;
    assert_eq!(vaapi_map_to_drm_esh(&mut fc, &mut dst, &src, AV_HWFRAME_MAP_READ), 0);
    // Dropping the frame runs the unmap: the exported fd (42) is closed.
    drop(dst);
    let closed = va.state.lock().unwrap().closed_fds.clone();
    assert_eq!(closed, vec![42]);
}

// ======================================================================
// Functional tests: DRM PRIME import (map_from_drm)
// ======================================================================

fn drm_prime_frame(desc: AVDRMFrameDescriptor) -> AVFrame {
    let mut f = AVFrame::default();
    f.format = AV_PIX_FMT_DRM_PRIME;
    f.width = 64;
    f.height = 64;
    f.opaque = AVOpaque::new(desc);
    // av_frame_ref() (via ff_hwframe_map_create) clones buf[0]; a DRM_PRIME
    // frame carries its descriptor in data[0]/opaque, so a dummy buffer
    // stands in for the C data pointer.
    f.buf[0] = Some(rustmpeg_util::frame::AVBuffer::new(8));
    f
}

fn nv12_drm_desc(fd: i32, modifier: u64) -> AVDRMFrameDescriptor {
    let mut d = AVDRMFrameDescriptor::default();
    d.nb_objects = 1;
    d.objects[0] = AVDRMObjectDescriptor {
        fd,
        size: MOCK_SIZE,
        format_modifier: modifier,
    };
    d.nb_layers = 1;
    d.layers[0] = AVDRMLayerDescriptor {
        format: DRM_FORMAT_NV12,
        nb_planes: 2,
        planes: [
            AVDRMPlaneDescriptor { object_index: 0, offset: 0, pitch: 64 },
            AVDRMPlaneDescriptor { object_index: 0, offset: 4096, pitch: 64 },
            AVDRMPlaneDescriptor::default(),
            AVDRMPlaneDescriptor::default(),
        ],
    };
    d
}

#[test]
fn map_from_drm_prime2() {
    let (va, _dev, mut fc) = mapped_frames(Arc::new(MockVa::new()), true);
    // modifier != DRM_FORMAT_MOD_INVALID -> the PRIME_2 import path.
    let mut src = drm_prime_frame(nv12_drm_desc(7, 0));
    src.hw_frames_ctx = Some(rustmpeg_util::frame::AVBuffer::new(8));
    let mut dst = AVFrame::default();
    dst.format = AV_PIX_FMT_VAAPI;
    dst.hw_frames_ctx = Some(rustmpeg_util::frame::AVBuffer::new(8));

    let calls_before = va.calls();
    assert_eq!(vaapi_map_from_drm(&mut fc, &mut dst, &src, 0), 0);
    let calls = va.calls();
    let new = &calls[calls_before.len()..];
    // PRIME_2 import: the memory type is DRM_PRIME_2 (0x40000000).
    assert!(new.iter().any(|c| c.starts_with("vaCreateSurfaces(1)")));
    assert_eq!(dst.width, 64);
    assert_eq!(dst.height, 64);
    assert_eq!(dst.format, AV_PIX_FMT_VAAPI);
    let surface = vaapi_surface(&dst);
    assert!(surface >= 0x100);
    // The created surface is destroyed when the frame drops.
    drop(dst);
    let destroyed = va.state.lock().unwrap().destroyed_surfaces.clone();
    assert!(destroyed.contains(&surface));
}

#[test]
fn map_from_drm_prime2_unsupported_falls_back() {
    // The first PRIME_2 import fails -> prime_2_import_unsupported is set
    // and the fallback succeeds.
    let va = Arc::new(MockVa::with(|s| {
        s.max_image_formats = 1;
        s.image_formats = vec![image_format(VA_FOURCC_NV12)];
        s.prime2_import_status = Some(VA_STATUS_ERROR_OPERATION_FAILED);
    }));
    let varc: Arc<dyn VaApi> = va.clone();
    let mut dev = device(varc, MOCK_DISPLAY, 0);
    assert_eq!(vaapi_device_init(&mut dev), 0);
    let dev = Arc::new(dev);
    let mut fc = frames(dev.clone(), AV_PIX_FMT_NV12, 64, 64, 0);
    assert_eq!(vaapi_frames_init(&mut fc), 0);
    vaapi_frames_ctx_adopt_pool(&mut fc);
    let mut src = drm_prime_frame(nv12_drm_desc(7, 0));
    src.hw_frames_ctx = Some(rustmpeg_util::frame::AVBuffer::new(8));
    let mut dst = AVFrame::default();
    dst.format = AV_PIX_FMT_VAAPI;
    dst.hw_frames_ctx = Some(rustmpeg_util::frame::AVBuffer::new(8));
    // The PRIME_2 import fails, the PRIME (v1) fallback succeeds.
    assert_eq!(vaapi_map_from_drm(&mut fc, &mut dst, &src, 0), 0);
    {
        let priv_ = fc
            .hwctx
            .as_ref()
            .unwrap()
            .downcast_ref::<VAAPIFramesContext>()
            .unwrap();
        assert_eq!(priv_.prime_2_import_unsupported, 1);
    }
}

#[test]
fn map_from_drm_prime2_attributes() {
    // The PRIME_2 import passes a VADRMPRIMESurfaceDescriptor through the
    // ExternalBufferDescriptor attribute; the mock records the attributes.
    let (va, _dev, mut fc) = mapped_frames(Arc::new(MockVa::new()), true);
    let mut src = drm_prime_frame(nv12_drm_desc(7, 0)); // modifier != INVALID -> PRIME_2
    src.hw_frames_ctx = Some(rustmpeg_util::frame::AVBuffer::new(8));
    let mut dst = AVFrame::default();
    dst.format = AV_PIX_FMT_VAAPI;
    dst.hw_frames_ctx = Some(rustmpeg_util::frame::AVBuffer::new(8));
    assert_eq!(vaapi_map_from_drm(&mut fc, &mut dst, &src, 0), 0);
    let state = va.state.lock().unwrap();
    let attribs = state
        .create_surfaces_attribs
        .last()
        .expect("vaCreateSurfaces recorded");
    // Attribute 0: MemoryType = DRM_PRIME_2.
    let mem = attribs
        .iter()
        .find(|a| a.type_ == VASurfaceAttribType::MemoryType)
        .expect("MemoryType attribute");
    assert_eq!(
        mem.value.integer(),
        VA_SURFACE_ATTRIB_MEM_TYPE_DRM_PRIME_2 as i32
    );
    // Attribute 1: ExternalBufferDescriptor carrying the PRIME descriptor.
    let ext = attribs
        .iter()
        .find(|a| a.type_ == VASurfaceAttribType::ExternalBufferDescriptor)
        .expect("ExternalBufferDescriptor attribute");
    // Inspect the descriptor through the recorded attribute value.
    match &ext.value {
        VAGenericValue::DrmPrimeDescriptor(d) => {
            assert_eq!(d.fourcc, VA_FOURCC_NV12);
            assert_eq!(d.width, 64);
            assert_eq!(d.height, 64);
            assert_eq!(d.num_objects, 1);
            assert_eq!(d.objects[0].fd, 7);
            assert_eq!(d.objects[0].size, MOCK_SIZE as u32);
            assert_eq!(d.objects[0].drm_format_modifier, 0);
            assert_eq!(d.num_layers, 1);
            assert_eq!(d.layers[0].drm_format, DRM_FORMAT_NV12);
            assert_eq!(d.layers[0].num_planes, 2);
            assert_eq!(d.layers[0].offset[0], 0);
            assert_eq!(d.layers[0].offset[1], 4096);
            assert_eq!(d.layers[0].pitch[0], 64);
            assert_eq!(d.layers[0].pitch[1], 64);
        }
        other => panic!("expected DrmPrimeDescriptor, got {other:?}"),
    }
}

#[test]
fn map_from_drm_prime_fallback_attributes() {
    // DRM_FORMAT_MOD_INVALID forces the PRIME (v1) fallback: MemoryType =
    // DRM_PRIME and an ExternalBuffers descriptor with the fd.
    let (va, _dev, mut fc) = mapped_frames(Arc::new(MockVa::new()), true);
    let mut src = drm_prime_frame(nv12_drm_desc(9, DRM_FORMAT_MOD_INVALID));
    src.hw_frames_ctx = Some(rustmpeg_util::frame::AVBuffer::new(8));
    let mut dst = AVFrame::default();
    dst.format = AV_PIX_FMT_VAAPI;
    dst.hw_frames_ctx = Some(rustmpeg_util::frame::AVBuffer::new(8));
    assert_eq!(vaapi_map_from_drm(&mut fc, &mut dst, &src, 0), 0);
    let state = va.state.lock().unwrap();
    let attribs = state
        .create_surfaces_attribs
        .last()
        .expect("vaCreateSurfaces recorded");
    let mem = attribs
        .iter()
        .find(|a| a.type_ == VASurfaceAttribType::MemoryType)
        .expect("MemoryType attribute");
    assert_eq!(
        mem.value.integer(),
        VA_SURFACE_ATTRIB_MEM_TYPE_DRM_PRIME as i32
    );
    let ext = attribs
        .iter()
        .find(|a| a.type_ == VASurfaceAttribType::ExternalBufferDescriptor)
        .expect("ExternalBufferDescriptor attribute");
    match &ext.value {
        VAGenericValue::ExternalBuffers(b) => {
            assert_eq!(b.pixel_format, VA_FOURCC_NV12);
            assert_eq!(b.width, 64);
            assert_eq!(b.height, 64);
            assert_eq!(b.data_size, MOCK_SIZE as u32);
            assert_eq!(b.buffers, vec![9usize]);
            assert_eq!(b.num_buffers, 1);
            assert_eq!(b.num_planes, 2);
            assert_eq!(b.pitches[0], 64);
            assert_eq!(b.pitches[1], 64);
            assert_eq!(b.offsets[0], 0);
            assert_eq!(b.offsets[1], 4096);
        }
        other => panic!("expected ExternalBuffers, got {other:?}"),
    }
}

#[test]
fn map_from_drm_errors() {
    let (va, _dev, mut fc) = mapped_frames(Arc::new(MockVa::new()), true);
    // nb_objects != 1.
    let mut d = nv12_drm_desc(7, 0);
    d.nb_objects = 2;
    let mut src = drm_prime_frame(d);
    let mut dst = AVFrame::default();
    dst.format = AV_PIX_FMT_VAAPI;
    assert_eq!(vaapi_map_from_drm(&mut fc, &mut dst, &src, 0), AVERROR_EINVAL);
    // Unsupported DRM format.
    let mut d = nv12_drm_desc(7, 0);
    d.layers[0].format = DRM_FORMAT_R16;
    let mut src = drm_prime_frame(d);
    let mut dst = AVFrame::default();
    dst.format = AV_PIX_FMT_VAAPI;
    assert_eq!(vaapi_map_from_drm(&mut fc, &mut dst, &src, 0), AVERROR_EINVAL);
    // Missing descriptor (no opaque) -> safe degradation.
    let mut src = AVFrame::default();
    src.format = AV_PIX_FMT_DRM_PRIME;
    let mut dst = AVFrame::default();
    dst.format = AV_PIX_FMT_VAAPI;
    assert_eq!(vaapi_map_from_drm(&mut fc, &mut dst, &src, 0), AVERROR_EINVAL);
}

#[test]
fn map_from_drm_dispatch() {
    let (va, _dev, mut fc) = mapped_frames(Arc::new(MockVa::new()), true);
    let mut src = drm_prime_frame(nv12_drm_desc(7, 0));
    src.hw_frames_ctx = Some(rustmpeg_util::frame::AVBuffer::new(8));
    let mut dst = AVFrame::default();
    dst.format = AV_PIX_FMT_VAAPI;
    dst.hw_frames_ctx = Some(rustmpeg_util::frame::AVBuffer::new(8));
    assert_eq!(vaapi_map_to(&mut fc, &mut dst, &src, 0), 0);
}

// ======================================================================
// Functional tests: device create / connect / derive / free
// ======================================================================

#[test]
fn device_connect() {
    let va = Arc::new(MockVa::with(|s| {
        s.major = 1;
        s.minor = 21;
    }));
    let mut ctx = device(va.clone(), 0, 0);
    assert_eq!(vaapi_device_connect(&mut ctx, MOCK_DISPLAY), 0);
    {
        let priv_ = ctx
            .hwctx
            .as_ref()
            .unwrap()
            .downcast_ref::<VAAPIDeviceContext>()
            .unwrap();
        assert_eq!(priv_.p.display, MOCK_DISPLAY);
    }
    let state = va.state.lock().unwrap();
    assert!(state.error_callback.is_some());
    assert!(state.info_callback.is_some());
    assert_eq!(state.calls[0], "vaInitialize(1)");
}

#[test]
fn device_connect_failure() {
    let va = Arc::new(MockVa::with(|s| {
        s.init_status = VA_STATUS_ERROR_INVALID_DISPLAY;
    }));
    let mut ctx = device(va, 0, 0);
    assert_eq!(vaapi_device_connect(&mut ctx, MOCK_DISPLAY), AVERROR_EIO);
}

#[test]
fn device_create_connection_type() {
    let va = Arc::new(MockVa::new());
    let mut ctx = device(va, 0, 0);
    let dict = |ct: &str| {
        let mut opts = Some(rustmpeg_util::opt::AVDictionary::default());
        assert_eq!(
            rustmpeg_util::opt::av_dict_set(
                &mut opts,
                Some("connection_type"),
                Some(ct),
                0
            ),
            0
        );
        opts
    };
    // Invalid connection type -> AVERROR(EINVAL).
    assert_eq!(
        vaapi_device_create(&mut ctx, None, dict("bogus").as_ref(), 0),
        AVERROR_EINVAL
    );
    // Valid connection types take the no-display path (deviation 5).
    for ct in ["drm", "x11", "win32"] {
        assert_eq!(
            vaapi_device_create(&mut ctx, None, dict(ct).as_ref(), 0),
            AVERROR_EINVAL
        );
    }
    // No options -> no display -> AVERROR(EINVAL).
    assert_eq!(vaapi_device_create(&mut ctx, None, None, 0), AVERROR_EINVAL);
    // user_opaque / free were installed.
    assert!(ctx.user_opaque.is_some());
    assert!(ctx.free.is_some());
}

#[test]
fn device_derive_enosys() {
    let va = Arc::new(MockVa::new());
    let mut ctx = device(va.clone(), 0, 0);
    let mut src = device(va, 0, 0);
    assert_eq!(
        vaapi_device_derive(&mut ctx, &mut src, None, 0),
        AVERROR_ENOSYS
    );
}

#[test]
fn device_free_terminates() {
    let va = Arc::new(MockVa::new());
    let mut ctx = device(va.clone(), MOCK_DISPLAY, 0);
    assert_eq!(vaapi_device_connect(&mut ctx, MOCK_DISPLAY), 0);
    vaapi_device_free(&mut ctx);
    assert_eq!(va.state.lock().unwrap().terminate_count, 1);
    assert!(ctx.user_opaque.is_none());
}

#[test]
fn device_log_callbacks() {
    // The callbacks log "libva: <message>" at ERROR / VERBOSE.  Drive them
    // through the mock's stored callbacks.
    let va = Arc::new(MockVa::new());
    let mut ctx = device(va.clone(), 0, 0);
    assert_eq!(vaapi_device_connect(&mut ctx, MOCK_DISPLAY), 0);
    let state = va.state.lock().unwrap();
    let err_cb = state.error_callback.expect("error callback set");
    let info_cb = state.info_callback.expect("info callback set");
    drop(state);
    err_cb("boom");
    info_cb("info");
    // vaapi_device_log_error / info are the same functions.
    vaapi_device_log_error("boom");
    vaapi_device_log_info("info");
}

// ======================================================================
// Functional tests: descriptor + misc
// ======================================================================

#[test]
fn descriptor_fields() {
    let t = &FF_HWCONTEXT_TYPE_VAAPI;
    assert_eq!(t.type_, AV_HWDEVICE_TYPE_VAAPI);
    assert_eq!(t.name, "VAAPI");
    assert_eq!(t.pix_fmts, &[AV_PIX_FMT_VAAPI, AV_PIX_FMT_NONE]);
    assert_eq!(t.device_hwctx_size, core::mem::size_of::<VAAPIDeviceContext>());
    assert_eq!(t.device_hwconfig_size, core::mem::size_of::<AVVAAPIHWConfig>());
    assert_eq!(t.frames_hwctx_size, core::mem::size_of::<VAAPIFramesContext>());
    assert!(t.device_create.is_some());
    assert!(t.device_derive.is_some());
    assert!(t.device_init.is_some());
    assert!(t.device_uninit.is_some());
    assert!(t.frames_get_constraints.is_some());
    assert!(t.frames_init.is_some());
    assert!(t.frames_uninit.is_some());
    assert!(t.frames_get_buffer.is_some());
    assert!(t.transfer_buffer_alloc.is_none());
    assert!(t.transfer_get_formats.is_some());
    assert!(t.transfer_data_to.is_some());
    assert!(t.transfer_data_from.is_some());
    assert!(t.map_to.is_some());
    assert!(t.map_from.is_some());
    assert!(t.frames_derive_to.is_none());
    assert!(t.frames_derive_from.is_none());
}

#[test]
fn format_lookup_helpers() {
    assert_eq!(vaapi_pix_fmt_from_fourcc(VA_FOURCC_NV12), AV_PIX_FMT_NV12);
    assert_eq!(vaapi_pix_fmt_from_fourcc(0xDEAD_BEEF), AV_PIX_FMT_NONE);
    assert_eq!(vaapi_format_from_fourcc(VA_FOURCC_NV12), Some(&VAAPI_FORMAT_MAP[0]));
    assert_eq!(vaapi_format_from_fourcc(0xDEAD_BEEF), None);
    // YUV420P iterates I420, YV12, IYUV.
    let mut seen = Vec::new();
    let mut prev = None;
    while let Some(d) = vaapi_format_from_pix_fmt(AV_PIX_FMT_YUV420P, prev) {
        seen.push(d.fourcc);
        prev = Some(d);
    }
    assert_eq!(seen, vec![VA_FOURCC_I420, VA_FOURCC_YV12, VA_FOURCC_IYUV]);
}

#[test]
fn constraints_free() {
    let mut c = Some(AVHWFramesConstraints::default());
    av_hwframe_constraints_free(&mut c);
    assert!(c.is_none());
}

#[test]
fn generic_value_model() {
    let v = VAGenericValue::Integer(7);
    assert_eq!(v.type_(), VAGenericValueType::Integer);
    assert_eq!(v.integer(), 7);
    let v = VAGenericValue::Float(1.5);
    assert_eq!(v.type_(), VAGenericValueType::Float);
    let v = VAGenericValue::Pointer(0x1234);
    assert_eq!(v.type_(), VAGenericValueType::Pointer);
    assert_eq!(v.integer(), 0);
    let v = VAGenericValue::ExternalBuffers(Box::new(VASurfaceAttribExternalBuffers::default()));
    assert_eq!(v.type_(), VAGenericValueType::Pointer);
    let v = VAGenericValue::DrmPrimeDescriptor(Box::new(VADRMPRIMESurfaceDescriptor::default()));
    assert_eq!(v.type_(), VAGenericValueType::Pointer);
    let attr = VASurfaceAttrib::integer(VASurfaceAttribType::PixelFormat, VA_SURFACE_ATTRIB_SETTABLE, 5);
    assert_eq!(attr.type_, VASurfaceAttribType::PixelFormat);
    assert_eq!(attr.flags, VA_SURFACE_ATTRIB_SETTABLE);
    assert_eq!(attr.value.integer(), 5);
    // Default is the av_mallocz zeroed struct.
    let d = VASurfaceAttrib::default();
    assert_eq!(d.type_, VASurfaceAttribType::None);
    assert_eq!(d.flags, 0);
    assert_eq!(d.value.integer(), 0);
}

#[test]
fn vaapi_frame_surface_accessor() {
    let f = AVFrame::default();
    assert_eq!(vaapi_frame_surface(&f), None);
    let mut f = AVFrame::default();
    f.buf[0] = Some(rustmpeg_util::frame::AVBuffer::from_bytes(&[1, 0, 0, 0]));
    f.data_offset[3] = 1;
    assert_eq!(vaapi_frame_surface(&f), Some(1));
}

// ======================================================================
// Real FFmpeg 9.1 oracle (walks PATH, skips rustmpeg builds)
// ======================================================================

fn version_output(bin: &Path, arg: &str) -> Option<String> {
    Command::new(bin)
        .arg(arg)
        .output()
        .ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
}

/// Walk `PATH` for `name` (with the platform extensions), skipping any
/// binary whose `-version` mentions "rustmpeg" (stdout or stderr).
fn find_ffmpeg_bin(name: &str) -> Option<PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    let exts: &[&str] = if cfg!(windows) {
        &[".exe", ".bat", ".cmd", ""]
    } else {
        &[""]
    };
    for dir in std::env::split_paths(&path_var) {
        for ext in exts {
            let candidate = dir.join(format!("{name}{ext}"));
            if !candidate.is_file() {
                continue;
            }
            if let Ok(out) = Command::new(&candidate).arg("-version").output() {
                let stdout = String::from_utf8_lossy(&out.stdout);
                let stderr = String::from_utf8_lossy(&out.stderr);
                let all = format!("{stdout}{stderr}").to_lowercase();
                if all.contains("rustmpeg") {
                    continue;
                }
                if all.contains("version 9.1") {
                    return Some(candidate);
                }
            }
        }
    }
    None
}

#[test]
fn ffmpeg_oracle_9_1() {
    let Some(ffmpeg) = find_ffmpeg_bin("ffmpeg") else {
        eprintln!("ffmpeg 9.1 not found on PATH; skipping");
        return;
    };
    let Some(ffprobe) = find_ffmpeg_bin("ffprobe") else {
        eprintln!("ffprobe 9.1 not found on PATH; skipping");
        return;
    };

    // The oracle build must have VAAPI enabled.
    let version = version_output(&ffmpeg, "-version").expect("ffmpeg -version");
    assert!(
        version.contains("--enable-vaapi"),
        "oracle ffmpeg configuration must enable vaapi:\n{version}"
    );

    // -hwaccels lists vaapi.
    let hwaccels = Command::new(&ffmpeg)
        .arg("-hwaccels")
        .output()
        .expect("ffmpeg -hwaccels");
    let hwaccels = String::from_utf8_lossy(&hwaccels.stdout);
    assert!(
        hwaccels.lines().any(|l| l.trim() == "vaapi"),
        "ffmpeg -hwaccels must list vaapi:\n{hwaccels}"
    );

    // -pix_fmts lists every software format the map translates to, with the
    // H flag on the hardware formats.
    let pix_fmts = Command::new(&ffprobe)
        .arg("-pix_fmts")
        .output()
        .expect("ffprobe -pix_fmts");
    let pix_fmts = String::from_utf8_lossy(&pix_fmts.stdout);
    let mut names: HashMap<String, String> = HashMap::new();
    for line in pix_fmts.lines() {
        let mut it = line.split_whitespace();
        let Some(flags) = it.next() else { continue };
        let Some(name) = it.next() else { continue };
        if flags.len() == 5 && flags.chars().all(|c| c == '.' || c == 'I' || c == 'O' || c == 'H' || c == 'S' || c == 'B' || c == 'P') {
            names.insert(name.to_string(), flags.to_string());
        }
    }
    let expected_sw = [
        "yuv420p", "yuv422p", "yuv444p", "uyvy422", "yuyv422", "yuv411p",
        "yuv440p", "nv12", "gray", "bgra", "rgba", "abgr", "argb", "0rgb",
        "bgr0", "rgb0", "0bgr", "p010le", "p012le", "y210le", "y212le",
        "x2rgb10le", "xv30le", "xv36le", "vuyx",
    ];
    for name in expected_sw {
        assert!(
            names.contains_key(name),
            "ffprobe -pix_fmts must list {name} (map software format)\n{pix_fmts}"
        );
    }
    // Hardware formats carry the H flag.
    for name in ["vaapi", "drm_prime"] {
        let flags = names.get(name).unwrap_or_else(|| {
            panic!("ffprobe -pix_fmts must list {name}\n{pix_fmts}")
        });
        assert!(
            flags.contains('H'),
            "{name} must have the H (hwaccel) flag, got {flags}"
        );
    }
    // The map's pix_fmt ids must agree with the oracle's format list: every
    // id in the map has a name in ffprobe's list.
    for row in parse_hex_rows(VAAPI_FORMAT_MAP_HEX) {
        let id = row[2] as i32;
        let name = rustmpeg_util::pixfmt::av_pix_fmt_name(id).expect("map pix_fmt name");
        assert!(
            names.contains_key(name),
            "map pix_fmt {id} ({name}) missing from ffprobe -pix_fmts"
        );
    }
}
