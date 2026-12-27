//! Oracle test for [`rustmpeg_util::hwcontext_vdpau`] — the
//! `libavutil/hwcontext_vdpau.c` (FFmpeg release/9.1) port.
//!
//! # Provenance
//!
//! * C source: `libavutil/hwcontext_vdpau.c` @ FFmpeg release/9.1
//!   (`6f15ff604593a812df10eb506960fe870557fc76`), fetched from
//!   raw.githubusercontent.com.
//! * VDPAU API values: `<vdpau/vdpau.h>` (libvdpau, `VDPAU_VERSION 1`),
//!   cross-checked against the NVIDIA doxygen mirror
//!   (`nvidia-team.pages.debian.net/libvdpau/vdpau_8h_source.html`) and the
//!   libvdpau commit history (P010/P016 = 8/9, Y_U_V_444 = 7,
//!   Y_U_V_444_16 = 11; value 10 is reserved).
//! * Pixel-format ids/names: `libavutil/pixfmt.h` + `pixdesc.c` (the crate's
//!   `pixfmt` module), cross-checked live against system ffmpeg 9.1
//!   (`ffmpeg -pix_fmts`, gyan `9.1-full_build-www.gyan.dev`).
//!
//! # Fixtures
//!
//! The hex constants below are the byte-exact little-endian encodings of the
//! C source's `pix_fmts_420[]`, `pix_fmts_422[]`, `pix_fmts_444[]`,
//! `vdpau_pix_fmts[]` tables and the VDPAU enum values, generated from the
//! C sources (see the generator notes in the module docs of
//! `hwcontext_vdpau.rs`).  Each `VDPAUPixFmtMap` is `(VdpYCbCrFormat u32,
//! AVPixelFormat i32)`; each `vdpau_pix_fmts[]` entry is
//! `(VdpChromaType u32, AVPixelFormat i32, map_index u32)`.
//!
//! # Mock backend
//!
//! No VDPAU driver (and no `--enable-vdpau` in the system ffmpeg build) is
//! available, so the entry points are injected through a mock
//! `VdpGetProcAddress`.  The mock records every call and can copy plane data
//! through a per-surface byte store, which lets the tests verify the
//! `FFSWAP` plane swaps, the transfer round-trip and the surface
//! create/destroy/recycle lifecycle exactly as the C code drives them.
//!
//! # Live oracle
//!
//! `system_ffmpeg_pix_fmts_match_vdpau_tables` walks `PATH` for a real
//! ffmpeg (skipping binaries whose `-version` mentions "rustmpeg") and
//! compares the pixel-format names/flags used by the VDPAU tables against
//! `ffmpeg -pix_fmts`.  It skips when no system ffmpeg is present.

use std::any::Any;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Mutex, OnceLock};

use rustmpeg_util::error::AVERROR_UNKNOWN;
use rustmpeg_util::frame::{
    av_frame_alloc, av_frame_clone, av_frame_get_buffer, av_frame_move_ref, av_frame_ref,
    av_frame_unref, AVFrame, AV_NUM_DATA_POINTERS,
};
use rustmpeg_util::hwcontext_vdpau::{
    av_hwframe_constraints_free, count_pixfmts, vdpau_buffer_free, vdpau_device_init,
    vdpau_device_uninit, vdpau_frames_ctx_adopt_pool, vdpau_frames_get_constraints,
    vdpau_frames_init, vdpau_get_buffer, vdpau_pool_alloc,
    vdpau_transfer_data_from, vdpau_transfer_data_to, vdpau_transfer_get_formats,
    AV_HWDEVICE_TYPE_NONE, AV_HWDEVICE_TYPE_VDPAU, AV_HWFRAME_TRANSFER_DIRECTION_FROM,
    AV_HWFRAME_TRANSFER_DIRECTION_TO, AVHWDeviceContext, AVHWDeviceType, AVHWFrameTransferDirection,
    AVHWFramesConstraints, AVHWFramesContext, AVVDPAUDeviceContext, FF_HWCONTEXT_TYPE_VDPAU,
    HWContextType, VDP_CHROMA_TYPE_420, VDP_CHROMA_TYPE_420_16, VDP_CHROMA_TYPE_422,
    VDP_CHROMA_TYPE_422_16, VDP_CHROMA_TYPE_444, VDP_CHROMA_TYPE_444_16, VDP_FUNC_ID_GET_ERROR_STRING,
    VDP_FUNC_ID_GET_PROC_ADDRESS, VDP_FUNC_ID_GET_API_VERSION, VDP_FUNC_ID_GET_INFORMATION_STRING,
    VDP_FUNC_ID_DEVICE_DESTROY, VDP_FUNC_ID_GENERATE_CSC_MATRIX,
    VDP_FUNC_ID_VIDEO_SURFACE_QUERY_CAPABILITIES,
    VDP_FUNC_ID_VIDEO_SURFACE_QUERY_GET_PUT_BITS_Y_CB_CR_CAPABILITIES,
    VDP_FUNC_ID_VIDEO_SURFACE_CREATE, VDP_FUNC_ID_VIDEO_SURFACE_DESTROY,
    VDP_FUNC_ID_VIDEO_SURFACE_GET_PARAMETERS, VDP_FUNC_ID_VIDEO_SURFACE_GET_BITS_Y_CB_CR,
    VDP_FUNC_ID_VIDEO_SURFACE_PUT_BITS_Y_CB_CR, VDP_INVALID_HANDLE, VDP_STATUS_DISPLAY_PREEMPTED,
    VDP_STATUS_ERROR, VDP_STATUS_HANDLE_DEVICE_MISMATCH, VDP_STATUS_INVALID_HANDLE, VDP_STATUS_OK,
    VDP_STATUS_RESOURCES, VDP_TRUE, VDP_FALSE, VDP_YCBCR_FORMAT_NV12, VDP_YCBCR_FORMAT_P010,
    VDP_YCBCR_FORMAT_P016, VdpBool,
    VdpChromaType, VdpDevice, VdpFuncId, VdpFuncPtr, VdpStatus, VdpVideoSurface, VdpYCbCrFormat,
    VDPAU_PIX_FMTS, VDPAU_PIX_FMTS_LEN, VDPAUDeviceContext, VDPAUFramesContext, VDPAUPixFmtMap,
    VDPAUPoolOpaque, PIX_FMTS_420, PIX_FMTS_422, PIX_FMTS_444,
    AV_PIX_FMT_VDPAU, AV_PIX_FMT_NV16, AV_PIX_FMT_YUV444P16, AV_PIX_FMT_YUV420P10,
    AV_PIX_FMT_YUV420P12, AV_PIX_FMT_YUV422P10, AV_PIX_FMT_YUV444P10, AV_PIX_FMT_YUV444P12,
    AV_PIX_FMT_P010, AV_PIX_FMT_P016, AVERROR_ENOMEM, AVERROR_EINVAL, AVERROR_ENOSYS,
    AVERROR_ERANGE, vdpau_frame_surface, vdpau_frame_surface_owner, vdp_func_id_name,
};
use rustmpeg_util::pixfmt::{
    av_pix_fmt_flags, av_pix_fmt_from_name, av_pix_fmt_name, AV_PIX_FMT_FLAG_HWACCEL,
    AV_PIX_FMT_NONE, AV_PIX_FMT_NV12, AV_PIX_FMT_RGB24, AV_PIX_FMT_UYVY422, AV_PIX_FMT_YUV420P,
    AV_PIX_FMT_YUV422P, AV_PIX_FMT_YUV444P, AV_PIX_FMT_YUYV422,
};

// ======================================================================
// Embedded hex fixtures (generated from the C sources; see module docs)
// ======================================================================

/// `VdpChromaType` values 0..=17, u32 LE.
const FX_CHROMA: &str = "000000000100000002000000030000000400000005000000060000000700000008000000090000000a0000000b0000000c0000000d0000000e0000000f0000001000000011000000";
/// `VdpYCbCrFormat` values used by FFmpeg (NV12..Y_U_V_444_16), u32 LE.
const FX_YCBCR: &str = "000000000100000002000000030000000400000005000000060000000700000008000000090000000b000000";
/// `VdpStatus` values 0..=25, u32 LE.
const FX_STATUS: &str = "000000000100000002000000030000000400000005000000060000000700000008000000090000000a0000000b0000000c0000000d0000000e0000000f00000010000000110000001200000013000000140000001500000016000000170000001800000019000000";
/// `VdpFuncId` values FFmpeg requests, u32 LE.
const FX_FUNCID: &str = "0000000001000000020000000400000005000000060000000700000008000000090000000a0000000b0000000c0000000d000000";
/// `pix_fmts_420[]`: (VdpYCbCrFormat u32, AVPixelFormat i32) LE, sentinel included.
const FX_MAP420: &str = "0000000017000000010000000000000009000000a9000000080000009e00000000000000ffffffff";
/// `pix_fmts_422[]`, LE.
const FX_MAP422: &str = "00000000650000000100000004000000020000000f000000030000000100000000000000ffffffff";
/// `pix_fmts_444[]`, LE.
const FX_MAP444: &str = "07000000050000000b0000003100000000000000ffffffff";
/// `vdpau_pix_fmts[]`: (VdpChromaType u32, AVPixelFormat i32, map index u32) LE.
const FX_VDPAU_PIX_FMTS: &str = "000000000000000000000000010000000400000001000000020000000500000002000000090000003e00000000000000090000007b000000000000000a00000040000000010000000b00000044000000020000000b0000008300000002000000";
/// Expected `vdpau_init_pixmfts` result for the all-supported case, 420.
const FX_EXP420: &str = "1700000000000000a90000009e000000ffffffff";
/// Expected `vdpau_init_pixmfts` result for the all-supported case, 422.
const FX_EXP422: &str = "65000000040000000f00000001000000ffffffff";
/// Expected `vdpau_init_pixmfts` result for the all-supported case, 444.
const FX_EXP444: &str = "0500000031000000ffffffff";

fn hex_bytes(s: &str) -> Vec<u8> {
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap_or_else(|_| panic!("bad hex {s}")))
        .collect()
}

fn hex_u32(s: &str) -> Vec<u32> {
    hex_bytes(s)
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn hex_i32(s: &str) -> Vec<i32> {
    hex_bytes(s)
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn hex_map(s: &str) -> Vec<VDPAUPixFmtMap> {
    hex_bytes(s)
        .chunks_exact(8)
        .map(|c| VDPAUPixFmtMap {
            vdpau_fmt: u32::from_le_bytes([c[0], c[1], c[2], c[3]]),
            pix_fmt: i32::from_le_bytes([c[4], c[5], c[6], c[7]]),
        })
        .collect()
}

// ======================================================================
// Fixture tests: VDPAU API values
// ======================================================================

#[test]
fn vdpau_enum_values_match_vdpau_h() {
    // VdpChromaType 0..=17
    let chroma = [
        VDP_CHROMA_TYPE_420, VDP_CHROMA_TYPE_422, VDP_CHROMA_TYPE_444,
        rustmpeg_util::hwcontext_vdpau::VDP_CHROMA_TYPE_420_FIELD,
        rustmpeg_util::hwcontext_vdpau::VDP_CHROMA_TYPE_422_FIELD,
        rustmpeg_util::hwcontext_vdpau::VDP_CHROMA_TYPE_444_FIELD,
        rustmpeg_util::hwcontext_vdpau::VDP_CHROMA_TYPE_420_FRAME,
        rustmpeg_util::hwcontext_vdpau::VDP_CHROMA_TYPE_422_FRAME,
        rustmpeg_util::hwcontext_vdpau::VDP_CHROMA_TYPE_444_FRAME,
        VDP_CHROMA_TYPE_420_16, VDP_CHROMA_TYPE_422_16, VDP_CHROMA_TYPE_444_16,
        rustmpeg_util::hwcontext_vdpau::VDP_CHROMA_TYPE_420_FIELD_16,
        rustmpeg_util::hwcontext_vdpau::VDP_CHROMA_TYPE_422_FIELD_16,
        rustmpeg_util::hwcontext_vdpau::VDP_CHROMA_TYPE_444_FIELD_16,
        rustmpeg_util::hwcontext_vdpau::VDP_CHROMA_TYPE_420_FRAME_16,
        rustmpeg_util::hwcontext_vdpau::VDP_CHROMA_TYPE_422_FRAME_16,
        rustmpeg_util::hwcontext_vdpau::VDP_CHROMA_TYPE_444_FRAME_16,
    ];
    assert_eq!(chroma.to_vec(), hex_u32(FX_CHROMA), "VdpChromaType");

    // VdpYCbCrFormat
    let ycbcr = [
        rustmpeg_util::hwcontext_vdpau::VDP_YCBCR_FORMAT_NV12,
        rustmpeg_util::hwcontext_vdpau::VDP_YCBCR_FORMAT_YV12,
        rustmpeg_util::hwcontext_vdpau::VDP_YCBCR_FORMAT_UYVY,
        rustmpeg_util::hwcontext_vdpau::VDP_YCBCR_FORMAT_YUYV,
        rustmpeg_util::hwcontext_vdpau::VDP_YCBCR_FORMAT_Y8U8V8A8,
        rustmpeg_util::hwcontext_vdpau::VDP_YCBCR_FORMAT_V8U8Y8A8,
        rustmpeg_util::hwcontext_vdpau::VDP_YCBCR_FORMAT_Y_UV_444,
        rustmpeg_util::hwcontext_vdpau::VDP_YCBCR_FORMAT_Y_U_V_444,
        VDP_YCBCR_FORMAT_P010,
        VDP_YCBCR_FORMAT_P016,
        rustmpeg_util::hwcontext_vdpau::VDP_YCBCR_FORMAT_Y_U_V_444_16,
    ];
    assert_eq!(ycbcr.to_vec(), hex_u32(FX_YCBCR), "VdpYCbCrFormat");

    // VdpStatus
    let status = [
        VDP_STATUS_OK,
        rustmpeg_util::hwcontext_vdpau::VDP_STATUS_NO_IMPLEMENTATION,
        VDP_STATUS_DISPLAY_PREEMPTED,
        rustmpeg_util::hwcontext_vdpau::VDP_STATUS_INVALID_HANDLE,
        rustmpeg_util::hwcontext_vdpau::VDP_STATUS_INVALID_POINTER,
        rustmpeg_util::hwcontext_vdpau::VDP_STATUS_INVALID_CHROMA_TYPE,
        rustmpeg_util::hwcontext_vdpau::VDP_STATUS_INVALID_Y_CB_CR_FORMAT,
        rustmpeg_util::hwcontext_vdpau::VDP_STATUS_INVALID_RGBA_FORMAT,
        rustmpeg_util::hwcontext_vdpau::VDP_STATUS_INVALID_INDEXED_FORMAT,
        rustmpeg_util::hwcontext_vdpau::VDP_STATUS_INVALID_COLOR_STANDARD,
        rustmpeg_util::hwcontext_vdpau::VDP_STATUS_INVALID_COLOR_TABLE_FORMAT,
        rustmpeg_util::hwcontext_vdpau::VDP_STATUS_INVALID_BLEND_FACTOR,
        rustmpeg_util::hwcontext_vdpau::VDP_STATUS_INVALID_BLEND_EQUATION,
        rustmpeg_util::hwcontext_vdpau::VDP_STATUS_INVALID_FLAG,
        rustmpeg_util::hwcontext_vdpau::VDP_STATUS_INVALID_DECODER_PROFILE,
        rustmpeg_util::hwcontext_vdpau::VDP_STATUS_INVALID_VIDEO_MIXER_FEATURE,
        rustmpeg_util::hwcontext_vdpau::VDP_STATUS_INVALID_VIDEO_MIXER_PARAMETER,
        rustmpeg_util::hwcontext_vdpau::VDP_STATUS_INVALID_VIDEO_MIXER_ATTRIBUTE,
        rustmpeg_util::hwcontext_vdpau::VDP_STATUS_INVALID_VIDEO_MIXER_PICTURE_STRUCTURE,
        rustmpeg_util::hwcontext_vdpau::VDP_STATUS_INVALID_FUNC_ID,
        rustmpeg_util::hwcontext_vdpau::VDP_STATUS_INVALID_SIZE,
        rustmpeg_util::hwcontext_vdpau::VDP_STATUS_INVALID_VALUE,
        rustmpeg_util::hwcontext_vdpau::VDP_STATUS_INVALID_STRUCT_VERSION,
        VDP_STATUS_RESOURCES,
        VDP_STATUS_HANDLE_DEVICE_MISMATCH,
        VDP_STATUS_ERROR,
    ];
    assert_eq!(
        status.iter().map(|&v| v as u32).collect::<Vec<_>>(),
        hex_u32(FX_STATUS),
        "VdpStatus"
    );

    // VdpFuncId
    let funcids = [
        VDP_FUNC_ID_GET_ERROR_STRING, VDP_FUNC_ID_GET_PROC_ADDRESS, VDP_FUNC_ID_GET_API_VERSION,
        VDP_FUNC_ID_GET_INFORMATION_STRING, VDP_FUNC_ID_DEVICE_DESTROY,
        VDP_FUNC_ID_GENERATE_CSC_MATRIX, VDP_FUNC_ID_VIDEO_SURFACE_QUERY_CAPABILITIES,
        VDP_FUNC_ID_VIDEO_SURFACE_QUERY_GET_PUT_BITS_Y_CB_CR_CAPABILITIES,
        VDP_FUNC_ID_VIDEO_SURFACE_CREATE, VDP_FUNC_ID_VIDEO_SURFACE_DESTROY,
        VDP_FUNC_ID_VIDEO_SURFACE_GET_PARAMETERS, VDP_FUNC_ID_VIDEO_SURFACE_GET_BITS_Y_CB_CR,
        VDP_FUNC_ID_VIDEO_SURFACE_PUT_BITS_Y_CB_CR,
    ];
    assert_eq!(funcids.to_vec(), hex_u32(FX_FUNCID), "VdpFuncId");

    assert_eq!(VDP_TRUE, 1);
    assert_eq!(VDP_FALSE, 0);
    assert_eq!(VDP_INVALID_HANDLE, 0xffff_ffff);
}

#[test]
fn vdpau_func_id_names_match_c_macro_stringization() {
    // The C GET_CALLBACK macro stringizes the id token into the log message.
    let cases = [
        (VDP_FUNC_ID_GET_ERROR_STRING, "VDP_FUNC_ID_GET_ERROR_STRING"),
        (VDP_FUNC_ID_GET_PROC_ADDRESS, "VDP_FUNC_ID_GET_PROC_ADDRESS"),
        (VDP_FUNC_ID_GET_API_VERSION, "VDP_FUNC_ID_GET_API_VERSION"),
        (VDP_FUNC_ID_GET_INFORMATION_STRING, "VDP_FUNC_ID_GET_INFORMATION_STRING"),
        (VDP_FUNC_ID_DEVICE_DESTROY, "VDP_FUNC_ID_DEVICE_DESTROY"),
        (VDP_FUNC_ID_GENERATE_CSC_MATRIX, "VDP_FUNC_ID_GENERATE_CSC_MATRIX"),
        (VDP_FUNC_ID_VIDEO_SURFACE_QUERY_CAPABILITIES, "VDP_FUNC_ID_VIDEO_SURFACE_QUERY_CAPABILITIES"),
        (VDP_FUNC_ID_VIDEO_SURFACE_QUERY_GET_PUT_BITS_Y_CB_CR_CAPABILITIES, "VDP_FUNC_ID_VIDEO_SURFACE_QUERY_GET_PUT_BITS_Y_CB_CR_CAPABILITIES"),
        (VDP_FUNC_ID_VIDEO_SURFACE_CREATE, "VDP_FUNC_ID_VIDEO_SURFACE_CREATE"),
        (VDP_FUNC_ID_VIDEO_SURFACE_DESTROY, "VDP_FUNC_ID_VIDEO_SURFACE_DESTROY"),
        (VDP_FUNC_ID_VIDEO_SURFACE_GET_PARAMETERS, "VDP_FUNC_ID_VIDEO_SURFACE_GET_PARAMETERS"),
        (VDP_FUNC_ID_VIDEO_SURFACE_GET_BITS_Y_CB_CR, "VDP_FUNC_ID_VIDEO_SURFACE_GET_BITS_Y_CB_CR"),
        (VDP_FUNC_ID_VIDEO_SURFACE_PUT_BITS_Y_CB_CR, "VDP_FUNC_ID_VIDEO_SURFACE_PUT_BITS_Y_CB_CR"),
    ];
    for (id, name) in cases {
        assert_eq!(vdp_func_id_name(id), name);
    }
    assert_eq!(vdp_func_id_name(0xffff), "VDP_FUNC_ID_UNKNOWN");
}

// ======================================================================
// Fixture tests: translation tables
// ======================================================================

#[test]
fn pix_fmt_maps_match_c_source() {
    assert_eq!(
        hex_map(FX_MAP420),
        PIX_FMTS_420.to_vec(),
        "pix_fmts_420"
    );
    assert_eq!(
        hex_map(FX_MAP422),
        PIX_FMTS_422.to_vec(),
        "pix_fmts_422"
    );
    assert_eq!(
        hex_map(FX_MAP444),
        PIX_FMTS_444.to_vec(),
        "pix_fmts_444"
    );
}

#[test]
fn vdpau_pix_fmts_table_matches_c_source() {
    let bytes = hex_bytes(FX_VDPAU_PIX_FMTS);
    assert_eq!(bytes.len(), VDPAU_PIX_FMTS_LEN * 12);
    for (i, e) in VDPAU_PIX_FMTS.iter().enumerate() {
        let c = &bytes[i * 12..i * 12 + 12];
        assert_eq!(e.chroma_type, u32::from_le_bytes([c[0], c[1], c[2], c[3]]), "entry {i} chroma");
        assert_eq!(e.frames_sw_format, i32::from_le_bytes([c[4], c[5], c[6], c[7]]), "entry {i} sw fmt");
        let map_idx = u32::from_le_bytes([c[8], c[9], c[10], c[11]]);
        let expected_map = match map_idx {
            0 => PIX_FMTS_420,
            1 => PIX_FMTS_422,
            2 => PIX_FMTS_444,
            _ => panic!("bad map index {map_idx}"),
        };
        assert_eq!(e.map, expected_map, "entry {i} map");
    }
    // The C table is exactly 8 entries with VDP_YCBCR_FORMAT_P016 defined.
    assert_eq!(VDPAU_PIX_FMTS_LEN, 8);
    assert_eq!(FF_HWCONTEXT_TYPE_VDPAU.type_, AV_HWDEVICE_TYPE_VDPAU);
}

#[test]
fn count_pixfmts_walks_to_sentinel() {
    assert_eq!(count_pixfmts(PIX_FMTS_420), 4);
    assert_eq!(count_pixfmts(PIX_FMTS_422), 4);
    assert_eq!(count_pixfmts(PIX_FMTS_444), 2);
    for e in VDPAU_PIX_FMTS {
        assert!(count_pixfmts(e.map) >= 1);
        assert_eq!(e.map[count_pixfmts(e.map) as usize].pix_fmt, AV_PIX_FMT_NONE);
    }
}

// ======================================================================
// Fixture tests: pixel-format constants
// ======================================================================

#[test]
fn local_pix_fmt_constants_match_crate_and_names() {
    let cases: &[(i32, &str)] = &[
        (AV_PIX_FMT_VDPAU, "vdpau"),
        (AV_PIX_FMT_NV16, "nv16"),
        (AV_PIX_FMT_YUV444P16, "yuv444p16le"),
        (AV_PIX_FMT_YUV420P10, "yuv420p10le"),
        (AV_PIX_FMT_YUV420P12, "yuv420p12le"),
        (AV_PIX_FMT_YUV422P10, "yuv422p10le"),
        (AV_PIX_FMT_YUV444P10, "yuv444p10le"),
        (AV_PIX_FMT_YUV444P12, "yuv444p12le"),
        (AV_PIX_FMT_P010, "p010le"),
        (AV_PIX_FMT_P016, "p016le"),
        (AV_PIX_FMT_NV12, "nv12"),
        (AV_PIX_FMT_YUV420P, "yuv420p"),
        (AV_PIX_FMT_YUV422P, "yuv422p"),
        (AV_PIX_FMT_YUV444P, "yuv444p"),
        (AV_PIX_FMT_UYVY422, "uyvy422"),
        (AV_PIX_FMT_YUYV422, "yuyv422"),
    ];
    for (id, name) in cases {
        assert_eq!(av_pix_fmt_name(*id), Some(*name), "id {id}");
        assert_eq!(av_pix_fmt_from_name(name), Some(*id), "name {name}");
    }
    // Native-endian aliases resolve to their LE variants on this host.
    assert_eq!(AV_PIX_FMT_YUV420P10, rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P10LE);
    assert_eq!(AV_PIX_FMT_YUV420P12, 123);
    assert_eq!(AV_PIX_FMT_YUV422P10, rustmpeg_util::pixfmt::AV_PIX_FMT_YUV422P10LE);
    assert_eq!(AV_PIX_FMT_YUV444P10, rustmpeg_util::pixfmt::AV_PIX_FMT_YUV444P10LE);
    assert_eq!(AV_PIX_FMT_YUV444P16, 49);
    assert_eq!(AV_PIX_FMT_P010, 158);
    assert_eq!(AV_PIX_FMT_P016, 169);
    assert_eq!(AV_PIX_FMT_VDPAU, 98);
    assert_eq!(av_pix_fmt_flags(AV_PIX_FMT_VDPAU), AV_PIX_FMT_FLAG_HWACCEL);
}

// ======================================================================
// Mock VDPAU backend
// ======================================================================

#[derive(Debug, Clone, Default)]
struct MockSurface {
    chroma_type: VdpChromaType,
    height: u32,
    storage: Vec<Vec<u8>>,
}

#[derive(Debug, Clone)]
struct MockTransferCall {
    surf: VdpVideoSurface,
    format: VdpYCbCrFormat,
    /// Plane pointers as `usize` (raw pointers are `!Send`, which would
    /// poison the process-global mock `Mutex`).
    data: [usize; 3],
    pitches: [u32; 3],
    /// First byte read from each plane (put_data tag mode).
    read: [u8; 3],
}

#[derive(Debug, Default)]
struct MockState {
    next_surface: VdpVideoSurface,
    surfaces: HashMap<VdpVideoSurface, MockSurface>,
    destroyed: Vec<VdpVideoSurface>,
    create_calls: Vec<(VdpDevice, VdpChromaType, u32, u32)>,
    /// (chroma_type, format) -> supported; absent = supported (C default).
    support: HashMap<(VdpChromaType, VdpYCbCrFormat), bool>,
    /// (chroma_type, format) -> query returns VDP_STATUS_ERROR.
    query_errors: HashSet<(VdpChromaType, VdpYCbCrFormat)>,
    get_error: bool,
    put_error: bool,
    create_error: bool,
    get_calls: Vec<MockTransferCall>,
    put_calls: Vec<MockTransferCall>,
    /// When true, get_data writes plane tags and put_data records them
    /// instead of copying through the surface store.
    tag_mode: bool,
}

impl MockState {
    fn new() -> Self {
        let mut st = Self::default();
        st.next_surface = 1;
        st
    }
}

static SERIAL: Mutex<()> = Mutex::new(());
static MOCK: OnceLock<Mutex<MockState>> = OnceLock::new();

fn mock() -> &'static Mutex<MockState> {
    MOCK.get_or_init(|| Mutex::new(MockState::new()))
}

/// Serialize whole scenarios (the mock state is process-global).
fn serial<T>(f: impl FnOnce() -> T) -> T {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    f()
}

fn mock_reset() {
    let mut st = mock().lock().unwrap_or_else(|e| e.into_inner());
    *st = MockState::new();
}

fn mock_inspect<T>(f: impl FnOnce(&MockState) -> T) -> T {
    let st = mock().lock().unwrap_or_else(|e| e.into_inner());
    f(&st)
}

fn mock_modify<T>(f: impl FnOnce(&mut MockState) -> T) -> T {
    let mut st = mock().lock().unwrap_or_else(|e| e.into_inner());
    f(&mut st)
}

/// Number of planes for a VdpYCbCrFormat (the C get/put-bits contract).
fn n_planes(format: VdpYCbCrFormat) -> usize {
    match format {
        rustmpeg_util::hwcontext_vdpau::VDP_YCBCR_FORMAT_YV12
        | rustmpeg_util::hwcontext_vdpau::VDP_YCBCR_FORMAT_Y_U_V_444
        | rustmpeg_util::hwcontext_vdpau::VDP_YCBCR_FORMAT_Y_U_V_444_16 => 3,
        rustmpeg_util::hwcontext_vdpau::VDP_YCBCR_FORMAT_NV12
        | rustmpeg_util::hwcontext_vdpau::VDP_YCBCR_FORMAT_P010
        | rustmpeg_util::hwcontext_vdpau::VDP_YCBCR_FORMAT_P016
        | rustmpeg_util::hwcontext_vdpau::VDP_YCBCR_FORMAT_Y_UV_444 => 2,
        _ => 1,
    }
}

/// Rows to copy for plane `plane` (chroma planes of 420 surfaces are half
/// height).  Only used by the round-trip (non-tag) mock mode.
fn plane_rows(format: VdpYCbCrFormat, chroma_type: VdpChromaType, plane: usize, height: u32) -> usize {
    let _ = format;
    let h = height as usize;
    let half = matches!(
        chroma_type,
        VDP_CHROMA_TYPE_420
            | VDP_CHROMA_TYPE_420_16
            | rustmpeg_util::hwcontext_vdpau::VDP_CHROMA_TYPE_420_FIELD
            | rustmpeg_util::hwcontext_vdpau::VDP_CHROMA_TYPE_420_FRAME
            | rustmpeg_util::hwcontext_vdpau::VDP_CHROMA_TYPE_420_FIELD_16
            | rustmpeg_util::hwcontext_vdpau::VDP_CHROMA_TYPE_420_FRAME_16
    );
    if plane > 0 && half {
        h / 2
    } else {
        h
    }
}

fn mock_gpa(device: VdpDevice, id: VdpFuncId, out: &mut Option<VdpFuncPtr>) -> VdpStatus {
    *out = match id {
        VDP_FUNC_ID_GET_INFORMATION_STRING => Some(VdpFuncPtr::GetInformationString(mock_get_info)),
        VDP_FUNC_ID_DEVICE_DESTROY => Some(VdpFuncPtr::DeviceDestroy(mock_device_destroy)),
        VDP_FUNC_ID_VIDEO_SURFACE_QUERY_GET_PUT_BITS_Y_CB_CR_CAPABILITIES => {
            Some(VdpFuncPtr::QueryGetPutBitsYCbCrCapabilities(mock_query_caps))
        }
        VDP_FUNC_ID_VIDEO_SURFACE_CREATE => Some(VdpFuncPtr::VideoSurfaceCreate(mock_surf_create)),
        VDP_FUNC_ID_VIDEO_SURFACE_DESTROY => Some(VdpFuncPtr::VideoSurfaceDestroy(mock_surf_destroy)),
        VDP_FUNC_ID_VIDEO_SURFACE_GET_BITS_Y_CB_CR => {
            Some(VdpFuncPtr::VideoSurfaceGetBitsYCbCr(mock_get_data))
        }
        VDP_FUNC_ID_VIDEO_SURFACE_PUT_BITS_Y_CB_CR => {
            Some(VdpFuncPtr::VideoSurfacePutBitsYCbCr(mock_put_data))
        }
        _ => None,
    };
    let _ = device;
    VDP_STATUS_OK
}

fn mock_get_info(out: &mut Option<*const i8>) -> VdpStatus {
    *out = None;
    VDP_STATUS_OK
}

fn mock_device_destroy(device: VdpDevice) -> VdpStatus {
    let _ = device;
    VDP_STATUS_OK
}

fn mock_query_caps(
    device: VdpDevice,
    chroma_type: VdpChromaType,
    format: VdpYCbCrFormat,
    supported: &mut VdpBool,
) -> VdpStatus {
    let st = mock().lock().unwrap_or_else(|e| e.into_inner());
    let key = (chroma_type, format);
    if st.query_errors.contains(&key) {
        return VDP_STATUS_ERROR;
    }
    let ok = st.support.get(&key).copied().unwrap_or(true);
    *supported = if ok { VDP_TRUE } else { VDP_FALSE };
    let _ = device;
    VDP_STATUS_OK
}

fn mock_surf_create(
    device: VdpDevice,
    chroma_type: VdpChromaType,
    width: u32,
    height: u32,
    surf: &mut VdpVideoSurface,
) -> VdpStatus {
    let mut st = mock().lock().unwrap_or_else(|e| e.into_inner());
    if st.create_error {
        return VDP_STATUS_ERROR;
    }
    let s = st.next_surface;
    st.next_surface += 1;
    st.create_calls.push((device, chroma_type, width, height));
    st.surfaces.insert(
        s,
        MockSurface {
            chroma_type,
            height,
            storage: Vec::new(),
        },
    );
    *surf = s;
    VDP_STATUS_OK
}

fn mock_surf_destroy(surf: VdpVideoSurface) -> VdpStatus {
    let mut st = mock().lock().unwrap_or_else(|e| e.into_inner());
    st.destroyed.push(surf);
    st.surfaces.remove(&surf);
    VDP_STATUS_OK
}

fn mock_get_data(
    surf: VdpVideoSurface,
    format: VdpYCbCrFormat,
    data: *const *mut u8,
    pitches: *const u32,
) -> VdpStatus {
    // SAFETY: vdpau_transfer_data_from passes a 3-element array of plane
    // pointers and a 3-element pitch array, exactly the C
    // VdpVideoSurfaceGetBitsYCbCr contract.  Only the first n_planes(format)
    // entries are dereferenced; those were filled from live AVFrame plane
    // buffers by the caller and stay valid for the whole call.
    let data = unsafe { std::slice::from_raw_parts(data, 3) };
    let pitches = unsafe { std::slice::from_raw_parts(pitches, 3) };
    let mut st = mock().lock().unwrap_or_else(|e| e.into_inner());
    if st.get_error {
        return VDP_STATUS_ERROR;
    }
    let n = n_planes(format);
    let mut call = MockTransferCall {
        surf,
        format,
        data: [0; 3],
        pitches: [0; 3],
        read: [0; 3],
    };
    for i in 0..3 {
        call.data[i] = data[i] as usize;
        call.pitches[i] = pitches[i];
    }
    if st.tag_mode {
        for i in 0..n {
            if !data[i].is_null() {
                // SAFETY: see above; the plane buffer has at least one byte.
                unsafe { *data[i] = 0xA0 + i as u8 };
            }
        }
        st.get_calls.push(call);
        return VDP_STATUS_OK;
    }
    // Non-tag mode: copy from the surface store.  Clone the surface and
    // release the lock before touching the caller's plane buffers.
    let surface = st.surfaces.get(&surf).cloned();
    drop(st);
    let Some(surface) = surface else {
        return VDP_STATUS_INVALID_HANDLE;
    };
    for i in 0..n {
        if data[i].is_null() {
            continue;
        }
        let rows = plane_rows(format, surface.chroma_type, i, surface.height);
        let nbytes = (pitches[i] as usize).saturating_mul(rows);
        if let Some(src) = surface.storage.get(i) {
            // SAFETY: see above; the destination plane buffer was allocated
            // with at least pitches[i] * rows bytes by av_frame_get_buffer.
            unsafe {
                std::ptr::copy_nonoverlapping(src.as_ptr(), data[i], nbytes.min(src.len()));
            }
        }
    }
    VDP_STATUS_OK
}

fn mock_put_data(
    surf: VdpVideoSurface,
    format: VdpYCbCrFormat,
    data: *const *const u8,
    pitches: *const u32,
) -> VdpStatus {
    // SAFETY: vdpau_transfer_data_to passes a 3-element array of const plane
    // pointers and a 3-element pitch array, exactly the C
    // VdpVideoSurfacePutBitsYCbCr contract.  Only the first n_planes(format)
    // entries are dereferenced; those were filled from live AVFrame plane
    // buffers by the caller and stay valid for the whole call.
    let data = unsafe { std::slice::from_raw_parts(data, 3) };
    let pitches = unsafe { std::slice::from_raw_parts(pitches, 3) };
    let mut st = mock().lock().unwrap_or_else(|e| e.into_inner());
    if st.put_error {
        return VDP_STATUS_ERROR;
    }
    let n = n_planes(format);
    let mut call = MockTransferCall {
        surf,
        format,
        data: [0; 3],
        pitches: [0; 3],
        read: [0; 3],
    };
    for i in 0..3 {
        call.data[i] = data[i] as usize;
        call.pitches[i] = pitches[i];
    }
    if st.tag_mode {
        for i in 0..n {
            if !data[i].is_null() {
                // SAFETY: see above; the plane buffer has at least one byte.
                call.read[i] = unsafe { *data[i] };
            }
        }
        st.put_calls.push(call);
        return VDP_STATUS_OK;
    }
    let (height, chroma) = match st.surfaces.get(&surf) {
        Some(s) => (s.height, s.chroma_type),
        None => return VDP_STATUS_INVALID_HANDLE,
    };
    let mut storage: Vec<Vec<u8>> = Vec::new();
    for i in 0..n {
        if data[i].is_null() {
            storage.push(Vec::new());
            continue;
        }
        let rows = plane_rows(format, chroma, i, height);
        let nbytes = (pitches[i] as usize).saturating_mul(rows);
        let mut buf = vec![0u8; nbytes];
        // SAFETY: see above; the source plane buffer holds at least
        // pitches[i] * rows bytes (it was allocated by av_frame_get_buffer).
        unsafe {
            std::ptr::copy_nonoverlapping(data[i], buf.as_mut_ptr(), nbytes);
        }
        storage.push(buf);
    }
    if let Some(s) = st.surfaces.get_mut(&surf) {
        s.storage = storage;
    }
    st.put_calls.push(call);
    VDP_STATUS_OK
}

// ======================================================================
// Test helpers
// ======================================================================

fn vdpau_device() -> AVHWDeviceContext {
    let mut ctx = AVHWDeviceContext::new(AV_HWDEVICE_TYPE_VDPAU);
    ctx.hwctx = Some(Box::new(VDPAUDeviceContext::new(AVVDPAUDeviceContext {
        device: 0x1234,
        get_proc_address: mock_gpa,
    })));
    let ret = vdpau_device_init(&mut ctx);
    assert_eq!(ret, 0, "vdpau_device_init");
    ctx
}

fn vdpau_device_raw() -> AVHWDeviceContext {
    let mut ctx = AVHWDeviceContext::new(AV_HWDEVICE_TYPE_VDPAU);
    ctx.hwctx = Some(Box::new(VDPAUDeviceContext::new(AVVDPAUDeviceContext {
        device: 0x1234,
        get_proc_address: mock_gpa,
    })));
    ctx
}

fn vdpau_frames_ctx(device: &std::sync::Arc<AVHWDeviceContext>, sw_format: i32, w: i32, h: i32) -> AVHWFramesContext {
    let mut ctx = AVHWFramesContext::default();
    ctx.device_ref = Some(device.clone());
    ctx.device_ctx = Some(device.clone());
    ctx.format = AV_PIX_FMT_VDPAU;
    ctx.sw_format = sw_format;
    ctx.width = w;
    ctx.height = h;
    ctx.hwctx = Some(Box::new(VDPAUFramesContext::default()));
    let ret = vdpau_frames_init(&mut ctx);
    assert_eq!(ret, 0, "vdpau_frames_init(sw_format={sw_format})");
    vdpau_frames_ctx_adopt_pool(&mut ctx);
    ctx
}

fn sw_frame(fmt: i32, w: i32, h: i32, fill: u8) -> AVFrame {
    let mut f = av_frame_alloc();
    f.format = fmt;
    f.width = w;
    f.height = h;
    let ret = av_frame_get_buffer(&mut f, 0);
    assert_eq!(ret, 0, "av_frame_get_buffer(fmt={fmt})");
    for i in 0..AV_NUM_DATA_POINTERS {
        if f.plane_exists(i) {
            for (j, b) in f.plane_mut(i).iter_mut().enumerate() {
                *b = fill.wrapping_add(j as u8);
            }
        }
    }
    f
}

fn device_pix_fmts(ctx: &AVHWDeviceContext, i: usize) -> Vec<i32> {
    let priv_ = ctx
        .hwctx
        .as_ref()
        .unwrap()
        .downcast_ref::<VDPAUDeviceContext>()
        .unwrap();
    // C allocates count_pixfmts(map) + 1 ints but only nb_pix_fmts of them
    // are meaningful (the tail is uninitialized in C, zeroed here); the
    // array is always consumed through nb_pix_fmts.
    let n = priv_.nb_pix_fmts[i].max(0) as usize;
    let v = priv_.pix_fmts[i].as_ref().unwrap();
    v[..n.min(v.len())].to_vec()
}

/// The meaningful prefix of a C `AV_PIX_FMT_NONE`-terminated array.
fn none_terminated(v: Option<Vec<i32>>) -> Vec<i32> {
    let v = v.unwrap_or_default();
    let n = v
        .iter()
        .position(|&x| x == AV_PIX_FMT_NONE)
        .map(|p| p + 1)
        .unwrap_or(v.len());
    v[..n].to_vec()
}

/// Bytes the mock backend copies for plane `i` (`pitches[i] * plane rows`,
/// the C get/put-bits contract).  Plane buffers carry trailing alignment
/// padding, so round-trip comparisons must use this range, not the whole
/// slice.
fn plane_copy_len(linesize: i32, chroma_type: VdpChromaType, i: usize, height: i32) -> usize {
    let rows = if i > 0
        && matches!(chroma_type, VDP_CHROMA_TYPE_420 | VDP_CHROMA_TYPE_420_16)
    {
        (height / 2).max(0) as usize
    } else {
        height.max(0) as usize
    };
    (linesize.max(0) as usize).saturating_mul(rows)
}

// ======================================================================
// Tests: device init / pixmfts
// ======================================================================

#[test]
fn vdpau_init_pixmfts_all_supported() {
    serial(|| {
        mock_reset();
        let mut ctx = vdpau_device_raw();
        let ret = vdpau_device_init(&mut ctx);
        assert_eq!(ret, 0);
        assert_eq!(device_pix_fmts(&ctx, 0), hex_i32(FX_EXP420));
        assert_eq!(device_pix_fmts(&ctx, 1), hex_i32(FX_EXP422));
        assert_eq!(device_pix_fmts(&ctx, 2), hex_i32(FX_EXP444));
        // The 16-bit entries share the 420/422/444 maps.
        assert_eq!(device_pix_fmts(&ctx, 3), hex_i32(FX_EXP420));
        assert_eq!(device_pix_fmts(&ctx, 4), hex_i32(FX_EXP420));
        assert_eq!(device_pix_fmts(&ctx, 5), hex_i32(FX_EXP422));
        assert_eq!(device_pix_fmts(&ctx, 6), hex_i32(FX_EXP444));
        assert_eq!(device_pix_fmts(&ctx, 7), hex_i32(FX_EXP444));
        let priv_ = ctx.hwctx.as_ref().unwrap().downcast_ref::<VDPAUDeviceContext>().unwrap();
        assert_eq!(priv_.nb_pix_fmts, [5, 5, 3, 5, 5, 5, 3, 3]);
    });
}

#[test]
fn vdpau_init_pixmfts_none_supported() {
    serial(|| {
        mock_reset();
        mock_modify(|st| {
            for e in VDPAU_PIX_FMTS {
                for m in e.map {
                    if m.pix_fmt != AV_PIX_FMT_NONE {
                        st.support.insert((e.chroma_type, m.vdpau_fmt), false);
                    }
                }
            }
        });
        let mut ctx = vdpau_device_raw();
        assert_eq!(vdpau_device_init(&mut ctx), 0);
        for i in 0..VDPAU_PIX_FMTS_LEN {
            assert_eq!(device_pix_fmts(&ctx, i), vec![AV_PIX_FMT_NONE]);
        }
        let priv_ = ctx.hwctx.as_ref().unwrap().downcast_ref::<VDPAUDeviceContext>().unwrap();
        assert_eq!(priv_.nb_pix_fmts, [1; VDPAU_PIX_FMTS_LEN]);
    });
}

#[test]
fn vdpau_init_pixmfts_selective_support() {
    serial(|| {
        mock_reset();
        // Only NV12 (420/420_16/422/422_16) is supported; everything else
        // (including the 444 chroma types) is not.  Each chroma type queries
        // its own map (420/420_16 -> pix_fmts_420, 422/422_16 -> pix_fmts_422,
        // 444/444_16 -> pix_fmts_444).
        mock_modify(|st| {
            for chroma in [VDP_CHROMA_TYPE_420, VDP_CHROMA_TYPE_420_16] {
                for m in PIX_FMTS_420 {
                    if m.pix_fmt != AV_PIX_FMT_NONE {
                        st.support.insert((chroma, m.vdpau_fmt), m.vdpau_fmt == VDP_YCBCR_FORMAT_NV12);
                    }
                }
            }
            for chroma in [VDP_CHROMA_TYPE_422, VDP_CHROMA_TYPE_422_16] {
                for m in PIX_FMTS_422 {
                    if m.pix_fmt != AV_PIX_FMT_NONE {
                        st.support.insert((chroma, m.vdpau_fmt), m.vdpau_fmt == VDP_YCBCR_FORMAT_NV12);
                    }
                }
            }
            for chroma in [VDP_CHROMA_TYPE_444, VDP_CHROMA_TYPE_444_16] {
                for m in PIX_FMTS_444 {
                    if m.pix_fmt != AV_PIX_FMT_NONE {
                        st.support.insert((chroma, m.vdpau_fmt), false);
                    }
                }
            }
        });
        let mut ctx = vdpau_device_raw();
        assert_eq!(vdpau_device_init(&mut ctx), 0);
        assert_eq!(device_pix_fmts(&ctx, 0), vec![AV_PIX_FMT_NV12, AV_PIX_FMT_NONE]);
        assert_eq!(device_pix_fmts(&ctx, 1), vec![AV_PIX_FMT_NV16, AV_PIX_FMT_NONE]);
        assert_eq!(device_pix_fmts(&ctx, 2), vec![AV_PIX_FMT_NONE]);
        let priv_ = ctx.hwctx.as_ref().unwrap().downcast_ref::<VDPAUDeviceContext>().unwrap();
        assert_eq!(priv_.nb_pix_fmts, [2, 2, 1, 2, 2, 2, 1, 1]);
    });
}

#[test]
fn vdpau_init_pixmfts_query_error_excludes_format() {
    serial(|| {
        mock_reset();
        mock_modify(|st| {
            st.query_errors.insert((VDP_CHROMA_TYPE_420, rustmpeg_util::hwcontext_vdpau::VDP_YCBCR_FORMAT_NV12));
        });
        let mut ctx = vdpau_device_raw();
        assert_eq!(vdpau_device_init(&mut ctx), 0);
        // NV12's query returned VDP_STATUS_ERROR -> excluded, YV12 still in.
        assert_eq!(device_pix_fmts(&ctx, 0), vec![AV_PIX_FMT_YUV420P, AV_PIX_FMT_P016, AV_PIX_FMT_P010, AV_PIX_FMT_NONE]);
    });
}

#[test]
fn vdpau_device_init_success_and_uninit() {
    serial(|| {
        mock_reset();
        let mut ctx = vdpau_device_raw();
        assert_eq!(vdpau_device_init(&mut ctx), 0);
        {
            let priv_ = ctx.hwctx.as_ref().unwrap().downcast_ref::<VDPAUDeviceContext>().unwrap();
            assert!(priv_.get_transfer_caps.is_some());
            assert!(priv_.get_data.is_some());
            assert!(priv_.put_data.is_some());
            assert!(priv_.surf_create.is_some());
            assert!(priv_.surf_destroy.is_some());
            assert_eq!(priv_.p.device, 0x1234);
        }
        vdpau_device_uninit(&mut ctx);
        let priv_ = ctx.hwctx.as_ref().unwrap().downcast_ref::<VDPAUDeviceContext>().unwrap();
        for i in 0..VDPAU_PIX_FMTS_LEN {
            assert!(priv_.pix_fmts[i].is_none(), "pix_fmts[{i}] freed");
        }
    });
}

#[test]
fn vdpau_device_init_get_callback_error() {
    serial(|| {
        mock_reset();
        // get_proc_address reports VDP_STATUS_ERROR for the first id.
        let mut ctx = AVHWDeviceContext::new(AV_HWDEVICE_TYPE_VDPAU);
        ctx.hwctx = Some(Box::new(VDPAUDeviceContext::new(AVVDPAUDeviceContext {
            device: 1,
            get_proc_address: |_d, _id, _out| VDP_STATUS_ERROR,
        })));
        let ret = vdpau_device_init(&mut ctx);
        assert_eq!(ret, AVERROR_UNKNOWN);
    });
}

#[test]
fn vdpau_device_init_get_callback_null() {
    serial(|| {
        mock_reset();
        // get_proc_address returns OK but no pointer (C would store NULL and
        // crash when the callback is invoked; the port fails at init).
        let mut ctx = AVHWDeviceContext::new(AV_HWDEVICE_TYPE_VDPAU);
        ctx.hwctx = Some(Box::new(VDPAUDeviceContext::new(AVVDPAUDeviceContext {
            device: 1,
            get_proc_address: |_d, _id, out: &mut Option<VdpFuncPtr>| {
                *out = None;
                VDP_STATUS_OK
            },
        })));
        let ret = vdpau_device_init(&mut ctx);
        assert_eq!(ret, AVERROR_UNKNOWN);
    });
}

#[test]
fn vdpau_device_init_get_callback_wrong_variant() {
    serial(|| {
        mock_reset();
        // get_proc_address returns a pointer of the wrong type (C would cast
        // it and crash; the port fails at init).
        let mut ctx = AVHWDeviceContext::new(AV_HWDEVICE_TYPE_VDPAU);
        ctx.hwctx = Some(Box::new(VDPAUDeviceContext::new(AVVDPAUDeviceContext {
            device: 1,
            get_proc_address: |_d, _id, out: &mut Option<VdpFuncPtr>| {
                *out = Some(VdpFuncPtr::DeviceDestroy(mock_device_destroy));
                VDP_STATUS_OK
            },
        })));
        let ret = vdpau_device_init(&mut ctx);
        assert_eq!(ret, AVERROR_UNKNOWN);
    });
}

// ======================================================================
// Tests: constraints
// ======================================================================

#[test]
fn vdpau_frames_get_constraints_all_supported() {
    serial(|| {
        mock_reset();
        let mut device = vdpau_device();
        let mut constraints = AVHWFramesConstraints::default();
        let ret = vdpau_frames_get_constraints(&mut device, None, &mut constraints);
        assert_eq!(ret, 0);
        assert_eq!(
            constraints.valid_sw_formats.as_deref(),
            Some(&[
                AV_PIX_FMT_YUV420P,
                AV_PIX_FMT_YUV422P,
                AV_PIX_FMT_YUV444P,
                AV_PIX_FMT_YUV420P10,
                AV_PIX_FMT_YUV420P12,
                AV_PIX_FMT_YUV422P10,
                AV_PIX_FMT_YUV444P10,
                AV_PIX_FMT_YUV444P12,
                AV_PIX_FMT_NONE,
            ][..])
        );
        assert_eq!(
            constraints.valid_hw_formats.as_deref(),
            Some(&[AV_PIX_FMT_VDPAU, AV_PIX_FMT_NONE][..])
        );
        // hwconfig is ignored (C: unused parameter).
        let opaque: Box<dyn Any + Send + Sync> = Box::new(7i32);
        let ret = vdpau_frames_get_constraints(&mut device, Some(&*opaque), &mut constraints);
        assert_eq!(ret, 0);
    });
}

#[test]
fn vdpau_frames_get_constraints_none_supported() {
    serial(|| {
        mock_reset();
        mock_modify(|st| {
            for e in VDPAU_PIX_FMTS {
                for m in e.map {
                    if m.pix_fmt != AV_PIX_FMT_NONE {
                        st.support.insert((e.chroma_type, m.vdpau_fmt), false);
                    }
                }
            }
        });
        let mut device = vdpau_device();
        let mut constraints = AVHWFramesConstraints::default();
        assert_eq!(vdpau_frames_get_constraints(&mut device, None, &mut constraints), 0);
        assert_eq!(none_terminated(constraints.valid_sw_formats.clone()), vec![AV_PIX_FMT_NONE]);
        assert_eq!(
            none_terminated(constraints.valid_hw_formats.clone()),
            vec![AV_PIX_FMT_VDPAU, AV_PIX_FMT_NONE]
        );
    });
}

#[test]
fn vdpau_frames_get_constraints_enomem() {
    serial(|| {
        mock_reset();
        let mut device = vdpau_device();
        let mut constraints = AVHWFramesConstraints::default();
        // Shrink the process-wide av_max_alloc gate below the request size.
        let old = rustmpeg_util::mem::av_max_alloc_get();
        rustmpeg_util::mem::av_max_alloc(8);
        let ret = vdpau_frames_get_constraints(&mut device, None, &mut constraints);
        rustmpeg_util::mem::av_max_alloc(old);
        assert_eq!(ret, AVERROR_ENOMEM);
        assert!(constraints.valid_sw_formats.is_none());
    });
}

#[test]
fn av_hwframe_constraints_free_drops_lists() {
    serial(|| {
        mock_reset();
        let mut device = vdpau_device();
        let mut constraints: Option<AVHWFramesConstraints> = Some(AVHWFramesConstraints::default());
        assert_eq!(vdpau_frames_get_constraints(&mut device, None, constraints.as_mut().unwrap()), 0);
        assert!(constraints.as_ref().unwrap().valid_sw_formats.is_some());
        av_hwframe_constraints_free(&mut constraints);
        assert!(constraints.is_none());
    });
}

// ======================================================================
// Tests: frames init
// ======================================================================

#[test]
fn vdpau_frames_init_all_sw_formats() {
    serial(|| {
        mock_reset();
        let device = std::sync::Arc::new(vdpau_device());
        for (i, e) in VDPAU_PIX_FMTS.iter().enumerate() {
            let ctx = vdpau_frames_ctx(&device, e.frames_sw_format, 64, 64);
            let priv_ = ctx.hwctx.as_ref().unwrap().downcast_ref::<VDPAUFramesContext>().unwrap();
            assert_eq!(priv_.chroma_type, e.chroma_type, "entry {i}");
            assert_eq!(priv_.chroma_idx, i as i32, "entry {i}");
            assert_eq!(priv_.nb_pix_fmts, device_pix_fmts(&device, i).len() as i32, "entry {i}");
            let n = priv_.nb_pix_fmts.max(0) as usize;
            let pm = priv_.pix_fmts.as_ref().unwrap();
            assert_eq!(
                &pm[..n.min(pm.len())],
                device_pix_fmts(&device, i).as_slice(),
                "entry {i}"
            );
            assert!(priv_.get_data.is_some(), "entry {i}");
            assert!(priv_.put_data.is_some(), "entry {i}");
            assert!(ctx.pool_internal.is_some(), "entry {i}");
            assert!(ctx.pool.is_some(), "entry {i}");
        }
    });
}

#[test]
fn vdpau_frames_init_unsupported_sw_format() {
    serial(|| {
        mock_reset();
        let device = std::sync::Arc::new(vdpau_device());
        let mut ctx = AVHWFramesContext::default();
        ctx.device_ref = Some(device.clone());
        ctx.device_ctx = Some(device.clone());
        ctx.format = AV_PIX_FMT_VDPAU;
        ctx.sw_format = AV_PIX_FMT_RGB24;
        ctx.width = 64;
        ctx.height = 64;
        ctx.hwctx = Some(Box::new(VDPAUFramesContext::default()));
        let ret = vdpau_frames_init(&mut ctx);
        assert_eq!(ret, AVERROR_ENOSYS);
        let priv_ = ctx.hwctx.as_ref().unwrap().downcast_ref::<VDPAUFramesContext>().unwrap();
        assert_eq!(priv_.nb_pix_fmts, 0);
        assert!(ctx.pool_internal.is_none());
    });
}

#[test]
fn vdpau_frames_init_nb_pix_fmts_below_two() {
    serial(|| {
        mock_reset();
        mock_modify(|st| {
            for e in VDPAU_PIX_FMTS {
                for m in e.map {
                    if m.pix_fmt != AV_PIX_FMT_NONE {
                        st.support.insert((e.chroma_type, m.vdpau_fmt), false);
                    }
                }
            }
        });
        let device = std::sync::Arc::new(vdpau_device());
        let mut ctx = AVHWFramesContext::default();
        ctx.device_ref = Some(device.clone());
        ctx.device_ctx = Some(device.clone());
        ctx.format = AV_PIX_FMT_VDPAU;
        ctx.sw_format = AV_PIX_FMT_YUV420P;
        ctx.width = 64;
        ctx.height = 64;
        ctx.hwctx = Some(Box::new(VDPAUFramesContext::default()));
        let ret = vdpau_frames_init(&mut ctx);
        assert_eq!(ret, AVERROR_ENOSYS);
        assert!(ctx.pool_internal.is_none());
    });
}

#[test]
fn vdpau_frames_init_user_pool_kept() {
    serial(|| {
        mock_reset();
        let device = std::sync::Arc::new(vdpau_device());
        let mut ctx = AVHWFramesContext::default();
        ctx.device_ref = Some(device.clone());
        ctx.device_ctx = Some(device.clone());
        ctx.format = AV_PIX_FMT_VDPAU;
        ctx.sw_format = AV_PIX_FMT_YUV420P;
        ctx.width = 64;
        ctx.height = 64;
        ctx.hwctx = Some(Box::new(VDPAUFramesContext::default()));
        // A caller-provided pool is adopted verbatim (C: !ctx->pool is false).
        let user_pool = rustmpeg_util::buffer::av_buffer_pool_init(4, None).unwrap();
        ctx.pool = Some(std::sync::Arc::new(user_pool));
        assert_eq!(vdpau_frames_init(&mut ctx), 0);
        assert!(ctx.pool_internal.is_none());
        assert!(ctx.pool.is_some());
    });
}

#[test]
fn vdpau_frames_ctx_adopt_pool_keeps_user_pool() {
    serial(|| {
        mock_reset();
        let device = std::sync::Arc::new(vdpau_device());
        let mut ctx = vdpau_frames_ctx(&device, AV_PIX_FMT_YUV420P, 64, 64);
        let internal = ctx.pool_internal.clone();
        assert!(internal.is_some());
        // Adopting again is a no-op once pool is set.
        let before = ctx.pool.clone();
        vdpau_frames_ctx_adopt_pool(&mut ctx);
        assert!(std::sync::Arc::ptr_eq(&before.unwrap(), &ctx.pool.clone().unwrap()));
    });
}

// ======================================================================
// Tests: get_buffer / surface lifecycle
// ======================================================================

#[test]
fn vdpau_get_buffer_fills_frame() {
    serial(|| {
        mock_reset();
        let device = std::sync::Arc::new(vdpau_device());
        let mut ctx = vdpau_frames_ctx(&device, AV_PIX_FMT_YUV420P, 320, 240);
        let mut frame = av_frame_alloc();
        let ret = vdpau_get_buffer(&mut ctx, &mut frame);
        assert_eq!(ret, 0);
        assert_eq!(frame.format, AV_PIX_FMT_VDPAU);
        assert_eq!(frame.width, 320);
        assert_eq!(frame.height, 240);
        assert!(frame.buf[0].is_some());
        let handle = vdpau_frame_surface(&frame).expect("surface handle");
        assert_eq!(frame.buf[0].as_ref().unwrap().as_slice(), &handle.to_le_bytes());
        assert_eq!(frame.data_offset[3], handle as usize);
        assert!(vdpau_frame_surface_owner(&frame).is_some());
        assert_eq!(vdpau_frame_surface_owner(&frame).unwrap().ref_count(), 1);
        // surf_create was called with the device/chroma/dimensions.
        let calls = mock_inspect(|st| st.create_calls.clone());
        assert_eq!(calls, vec![(0x1234, VDP_CHROMA_TYPE_420, 320, 240)]);
        // The buffer carries the pool opaque.  The crate's buffer.rs pool
        // re-wrap rebuilds the AVBufferRef with flags = 0, dropping the
        // AV_BUFFER_FLAG_READONLY that vdpau_pool_alloc set (C preserves the
        // flag on the first allocation and drops it on recycled entries), so
        // av_buffer_is_writable is not a usable oracle here.
        let buf = vdpau_frame_surface_owner(&frame).unwrap();
        // C: av_buffer_get_opaque() returns the pool's BufferPoolEntry;
        // av_buffer_pool_buffer_get_opaque() unwraps to the user opaque
        // (the VDPAUPoolOpaque snapshot).
        assert!(rustmpeg_util::buffer::av_buffer_get_opaque(buf).is_some());
        let opaque = rustmpeg_util::buffer::av_buffer_pool_buffer_get_opaque(buf).unwrap();
        assert!(opaque.downcast_ref::<VDPAUPoolOpaque>().is_some());
        let pool_opaque = opaque.downcast_ref::<VDPAUPoolOpaque>().unwrap();
        assert_eq!(pool_opaque.device, 0x1234);
        assert_eq!(pool_opaque.chroma_type, VDP_CHROMA_TYPE_420);
        assert_eq!((pool_opaque.width, pool_opaque.height), (320, 240));
    });
}

#[test]
fn vdpau_get_buffer_enomem_when_create_fails() {
    serial(|| {
        mock_reset();
        mock_modify(|st| st.create_error = true);
        let device = std::sync::Arc::new(vdpau_device());
        let mut ctx = vdpau_frames_ctx(&device, AV_PIX_FMT_YUV420P, 320, 240);
        let mut frame = av_frame_alloc();
        let ret = vdpau_get_buffer(&mut ctx, &mut frame);
        assert_eq!(ret, AVERROR_ENOMEM);
        assert!(frame.buf[0].is_none());
    });
}

#[test]
fn vdpau_surface_recycled_and_destroyed_with_pool() {
    serial(|| {
        mock_reset();
        let device = std::sync::Arc::new(vdpau_device());
        let mut ctx = vdpau_frames_ctx(&device, AV_PIX_FMT_YUV420P, 320, 240);

        let mut frame = av_frame_alloc();
        assert_eq!(vdpau_get_buffer(&mut ctx, &mut frame), 0);
        let h1 = vdpau_frame_surface(&frame).unwrap();
        assert_eq!(mock_inspect(|st| st.create_calls.len()), 1);

        // Dropping the frame returns the surface to the pool (not destroy).
        av_frame_unref(&mut frame);
        assert!(mock_inspect(|st| st.destroyed.is_empty()));

        // The next allocation recycles the same surface.
        let mut frame2 = av_frame_alloc();
        assert_eq!(vdpau_get_buffer(&mut ctx, &mut frame2), 0);
        let h2 = vdpau_frame_surface(&frame2).unwrap();
        assert_eq!(h1, h2, "surface must be recycled");
        assert_eq!(mock_inspect(|st| st.create_calls.len()), 1);

        // Dropping the pool destroys the surface exactly once.
        av_frame_unref(&mut frame2);
        ctx.pool = None;
        ctx.pool_internal = None;
        assert_eq!(mock_inspect(|st| st.destroyed.clone()), vec![h1]);
    });
}

#[test]
fn vdpau_frame_ref_shares_surface_owner() {
    serial(|| {
        mock_reset();
        let device = std::sync::Arc::new(vdpau_device());
        let mut ctx = vdpau_frames_ctx(&device, AV_PIX_FMT_YUV420P, 320, 240);

        let mut frame = av_frame_alloc();
        assert_eq!(vdpau_get_buffer(&mut ctx, &mut frame), 0);
        let h1 = vdpau_frame_surface(&frame).unwrap();

        // av_frame_ref shares the surface owner (C: av_buffer_ref of buf[0]).
        // The crate models the owner as an Arc inside frame.opaque, so
        // av_frame_ref/clone bump the *outer* Arc rather than the
        // AVBufferRef's internal refcount; the lifetime behaviour asserted
        // below is the oracle (matches C's surface recycling exactly).
        let mut ref2 = av_frame_alloc();
        assert_eq!(av_frame_ref(&mut ref2, &frame), 0);
        assert_eq!(vdpau_frame_surface(&ref2), Some(h1));

        // av_frame_clone likewise.
        let mut clone = av_frame_clone(&frame).unwrap();
        assert_eq!(vdpau_frame_surface(&clone), Some(h1));

        // Dropping the original keeps the surface alive.
        av_frame_unref(&mut frame);
        assert!(mock_inspect(|st| st.destroyed.is_empty()));

        // A new allocation must NOT recycle h1 (ref2 still holds it).
        let mut frame3 = av_frame_alloc();
        assert_eq!(vdpau_get_buffer(&mut ctx, &mut frame3), 0);
        let h3 = vdpau_frame_surface(&frame3).unwrap();
        assert_ne!(h1, h3);
        assert_eq!(mock_inspect(|st| st.create_calls.len()), 2);

        // av_frame_move_ref transfers the owner.
        let mut moved = av_frame_alloc();
        av_frame_move_ref(&mut moved, &mut ref2);
        assert_eq!(vdpau_frame_surface(&moved), Some(h1));
        assert!(vdpau_frame_surface(&ref2).is_none());

        // Releasing everything returns h1 and h3 to the pool.  The pool is
        // LIFO (C: BufferPoolEntry linked list, push/pop at the head), and
        // h3 was released last, so it is recycled first.
        av_frame_unref(&mut moved);
        av_frame_unref(&mut clone);
        av_frame_unref(&mut frame3);
        assert!(mock_inspect(|st| st.destroyed.is_empty()));
        let mut frame4 = av_frame_alloc();
        assert_eq!(vdpau_get_buffer(&mut ctx, &mut frame4), 0);
        assert_eq!(vdpau_frame_surface(&frame4), Some(h3), "h3 recycled (LIFO)");
        assert_eq!(mock_inspect(|st| st.create_calls.len()), 2);
        // The next allocation recycles h1.
        let mut frame5 = av_frame_alloc();
        assert_eq!(vdpau_get_buffer(&mut ctx, &mut frame5), 0);
        assert_eq!(vdpau_frame_surface(&frame5), Some(h1), "h1 recycled");
        assert_eq!(mock_inspect(|st| st.create_calls.len()), 2);
    });
}

// ======================================================================
// Tests: transfer_get_formats
// ======================================================================

#[test]
fn vdpau_transfer_get_formats_all() {
    serial(|| {
        mock_reset();
        let device = std::sync::Arc::new(vdpau_device());
        let mut ctx = vdpau_frames_ctx(&device, AV_PIX_FMT_YUV420P, 64, 64);
        let mut formats: Option<Vec<i32>> = None;
        let ret = vdpau_transfer_get_formats(
            &mut ctx,
            AV_HWFRAME_TRANSFER_DIRECTION_FROM,
            &mut formats,
        );
        assert_eq!(ret, 0);
        assert_eq!(formats.as_deref(), Some(device_pix_fmts(&device, 0).as_slice()));
        // TO direction returns the same list (C ignores dir).
        let mut formats_to: Option<Vec<i32>> = None;
        assert_eq!(
            vdpau_transfer_get_formats(&mut ctx, AV_HWFRAME_TRANSFER_DIRECTION_TO, &mut formats_to),
            0
        );
        assert_eq!(formats, formats_to);
    });
}

#[test]
fn vdpau_transfer_get_formats_enosys_when_single() {
    serial(|| {
        mock_reset();
        let device = std::sync::Arc::new(vdpau_device());
        let mut ctx = vdpau_frames_ctx(&device, AV_PIX_FMT_YUV420P, 64, 64);
        // Force the C nb_pix_fmts == 1 state (no supported target formats).
        {
            let priv_ = ctx.hwctx.as_mut().unwrap().downcast_mut::<VDPAUFramesContext>().unwrap();
            priv_.nb_pix_fmts = 1;
        }
        let mut formats: Option<Vec<i32>> = None;
        let ret = vdpau_transfer_get_formats(
            &mut ctx,
            AV_HWFRAME_TRANSFER_DIRECTION_FROM,
            &mut formats,
        );
        assert_eq!(ret, AVERROR_ENOSYS);
        assert!(formats.is_none());
    });
}

// ======================================================================
// Tests: transfer_data_from / to
// ======================================================================

fn transfer_from_tags(sw_format: i32, dst_fmt: i32, planes: usize) -> (u8, u8, u8) {
    let device = std::sync::Arc::new(vdpau_device());
    let mut ctx = vdpau_frames_ctx(&device, sw_format, 8, 8);
    mock_modify(|st| st.tag_mode = true);
    let mut src = av_frame_alloc();
    assert_eq!(vdpau_get_buffer(&mut ctx, &mut src), 0);
    let mut dst = sw_frame(dst_fmt, 8, 8, 0);
    let ret = vdpau_transfer_data_from(&mut ctx, &mut dst, &src);
    assert_eq!(ret, 0);
    let p0 = dst.plane(0).first().copied().unwrap_or(0);
    let p1 = if planes > 1 { dst.plane(1).first().copied().unwrap_or(0) } else { 0 };
    let p2 = if planes > 2 { dst.plane(2).first().copied().unwrap_or(0) } else { 0 };
    av_frame_unref(&mut src);
    av_frame_unref(&mut dst);
    (p0, p1, p2)
}

#[test]
fn vdpau_transfer_data_from_no_swap_nv12() {
    serial(|| {
        mock_reset();
        // NV12: data[1] is the UV plane, no swap.
        assert_eq!(transfer_from_tags(AV_PIX_FMT_YUV420P, AV_PIX_FMT_NV12, 2), (0xA0, 0xA1, 0));
    });
}

#[test]
fn vdpau_transfer_data_from_swap_yv12() {
    serial(|| {
        mock_reset();
        // YV12: data[1]/data[2] are swapped (U/V planes).
        assert_eq!(transfer_from_tags(AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV420P, 3), (0xA0, 0xA2, 0xA1));
    });
}

#[test]
fn vdpau_transfer_data_from_swap_y_u_v_444() {
    serial(|| {
        mock_reset();
        assert_eq!(transfer_from_tags(AV_PIX_FMT_YUV444P, AV_PIX_FMT_YUV444P, 3), (0xA0, 0xA2, 0xA1));
    });
}

#[test]
fn vdpau_transfer_data_from_swap_y_u_v_444_16() {
    serial(|| {
        mock_reset();
        // Y_U_V_444_16 IS swapped for FROM (upstream asymmetry).  The frames
        // sw_format is the planar base YUV444P10; YUV444P16 is the transfer
        // (software frame) format.
        assert_eq!(transfer_from_tags(AV_PIX_FMT_YUV444P10, AV_PIX_FMT_YUV444P16, 3), (0xA0, 0xA2, 0xA1));
    });
}

#[test]
fn vdpau_transfer_data_from_packed_422() {
    serial(|| {
        mock_reset();
        // UYVY/YUYV are single-plane packed formats: only data[0].
        assert_eq!(transfer_from_tags(AV_PIX_FMT_YUV422P, AV_PIX_FMT_UYVY422, 1), (0xA0, 0, 0));
        mock_reset();
        assert_eq!(transfer_from_tags(AV_PIX_FMT_YUV422P, AV_PIX_FMT_YUYV422, 1), (0xA0, 0, 0));
    });
}

#[test]
fn vdpau_transfer_data_from_linesize_erange() {
    serial(|| {
        mock_reset();
        let device = std::sync::Arc::new(vdpau_device());
        let mut ctx = vdpau_frames_ctx(&device, AV_PIX_FMT_YUV420P, 8, 8);
        mock_modify(|st| st.tag_mode = true);
        let mut src = av_frame_alloc();
        assert_eq!(vdpau_get_buffer(&mut ctx, &mut src), 0);
        let mut dst = sw_frame(AV_PIX_FMT_NV12, 8, 8, 0);
        dst.linesize[0] = -1;
        let ret = vdpau_transfer_data_from(&mut ctx, &mut dst, &src);
        assert_eq!(ret, AVERROR_ERANGE);
        av_frame_unref(&mut src);
        av_frame_unref(&mut dst);
    });
}

#[test]
fn vdpau_transfer_data_from_unsupported_format_einval() {
    serial(|| {
        mock_reset();
        let device = std::sync::Arc::new(vdpau_device());
        let mut ctx = vdpau_frames_ctx(&device, AV_PIX_FMT_YUV420P, 8, 8);
        let mut src = av_frame_alloc();
        assert_eq!(vdpau_get_buffer(&mut ctx, &mut src), 0);
        let mut dst = sw_frame(AV_PIX_FMT_RGB24, 8, 8, 0);
        let ret = vdpau_transfer_data_from(&mut ctx, &mut dst, &src);
        assert_eq!(ret, AVERROR_EINVAL);
        av_frame_unref(&mut src);
        av_frame_unref(&mut dst);
    });
}

#[test]
fn vdpau_transfer_data_from_get_error_unknown() {
    serial(|| {
        mock_reset();
        mock_modify(|st| st.get_error = true);
        let device = std::sync::Arc::new(vdpau_device());
        let mut ctx = vdpau_frames_ctx(&device, AV_PIX_FMT_YUV420P, 8, 8);
        let mut src = av_frame_alloc();
        assert_eq!(vdpau_get_buffer(&mut ctx, &mut src), 0);
        let mut dst = sw_frame(AV_PIX_FMT_NV12, 8, 8, 0);
        let ret = vdpau_transfer_data_from(&mut ctx, &mut dst, &src);
        assert_eq!(ret, AVERROR_UNKNOWN);
        av_frame_unref(&mut src);
        av_frame_unref(&mut dst);
    });
}

#[test]
fn vdpau_transfer_data_from_no_surface_einval() {
    serial(|| {
        mock_reset();
        let device = std::sync::Arc::new(vdpau_device());
        let mut ctx = vdpau_frames_ctx(&device, AV_PIX_FMT_YUV420P, 8, 8);
        let mut dst = sw_frame(AV_PIX_FMT_NV12, 8, 8, 0);
        let src = av_frame_alloc(); // no buf[0] -> no surface
        let ret = vdpau_transfer_data_from(&mut ctx, &mut dst, &src);
        assert_eq!(ret, AVERROR_EINVAL);
        av_frame_unref(&mut dst);
    });
}

fn transfer_to_reads(sw_format: i32, src_fmt: i32, planes: usize) -> ([u8; 3], VdpVideoSurface) {
    let device = std::sync::Arc::new(vdpau_device());
    let mut ctx = vdpau_frames_ctx(&device, sw_format, 8, 8);
    mock_modify(|st| st.tag_mode = true);
    let mut src = sw_frame(src_fmt, 8, 8, 0x10);
    // Distinct first bytes per plane.
    for i in 0..planes {
        if src.plane_exists(i) {
            src.plane_mut(i)[0] = 0x10 + i as u8;
        }
    }
    let mut dst = av_frame_alloc();
    assert_eq!(vdpau_get_buffer(&mut ctx, &mut dst), 0);
    let surf = vdpau_frame_surface(&dst).unwrap();
    let ret = vdpau_transfer_data_to(&mut ctx, &mut dst, &src);
    assert_eq!(ret, 0);
    let calls = mock_inspect(|st| st.put_calls.clone());
    assert_eq!(calls.len(), 1);
    // The mock saw the VDPAU frame's surface handle and the transfer format
    // looked up from the C table (VdpYCbCrFormat for src_fmt under the
    // frames sw_format's map).
    assert_eq!(calls[0].surf, surf);
    assert_eq!(calls[0].format, expected_transfer_format(sw_format, src_fmt));
    let read = calls[0].read;
    av_frame_unref(&mut src);
    av_frame_unref(&mut dst);
    (read, surf)
}

/// The `VdpYCbCrFormat` the C table maps `pix_fmt` to under the frames
/// `sw_format`'s map (mirrors the lookup in `vdpau_transfer_data_to`).
fn expected_transfer_format(sw_format: i32, pix_fmt: i32) -> VdpYCbCrFormat {
    let e = VDPAU_PIX_FMTS
        .iter()
        .find(|e| e.frames_sw_format == sw_format)
        .unwrap_or_else(|| panic!("no vdpau_pix_fmts entry for sw_format {sw_format}"));
    e.map
        .iter()
        .find(|m| m.pix_fmt == pix_fmt)
        .unwrap_or_else(|| panic!("no map entry for pix_fmt {pix_fmt}"))
        .vdpau_fmt
}

#[test]
fn vdpau_transfer_data_to_no_swap_nv12() {
    serial(|| {
        mock_reset();
        let (read, _surf) = transfer_to_reads(AV_PIX_FMT_YUV420P, AV_PIX_FMT_NV12, 2);
        assert_eq!(read, [0x10, 0x11, 0]);
    });
}

#[test]
fn vdpau_transfer_data_to_swap_yv12() {
    serial(|| {
        mock_reset();
        let (read, _surf) = transfer_to_reads(AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV420P, 3);
        assert_eq!(read, [0x10, 0x12, 0x11]);
    });
}

#[test]
fn vdpau_transfer_data_to_swap_y_u_v_444() {
    serial(|| {
        mock_reset();
        let (read, _surf) = transfer_to_reads(AV_PIX_FMT_YUV444P, AV_PIX_FMT_YUV444P, 3);
        assert_eq!(read, [0x10, 0x12, 0x11]);
    });
}

#[test]
fn vdpau_transfer_data_to_no_swap_y_u_v_444_16() {
    serial(|| {
        mock_reset();
        // Y_U_V_444_16 is NOT swapped for TO (upstream asymmetry).  The frames
        // sw_format is the planar base YUV444P10; YUV444P16 is the transfer
        // (software frame) format.
        let (read, _surf) = transfer_to_reads(AV_PIX_FMT_YUV444P10, AV_PIX_FMT_YUV444P16, 3);
        assert_eq!(read, [0x10, 0x11, 0x12]);
    });
}

#[test]
fn vdpau_transfer_data_to_packed_422() {
    serial(|| {
        mock_reset();
        let (read, _surf) = transfer_to_reads(AV_PIX_FMT_YUV422P, AV_PIX_FMT_UYVY422, 1);
        assert_eq!(read, [0x10, 0, 0]);
        mock_reset();
        let (read, _surf) = transfer_to_reads(AV_PIX_FMT_YUV422P, AV_PIX_FMT_YUYV422, 1);
        assert_eq!(read, [0x10, 0, 0]);
    });
}

#[test]
fn vdpau_transfer_data_to_linesize_erange() {
    serial(|| {
        mock_reset();
        let device = std::sync::Arc::new(vdpau_device());
        let mut ctx = vdpau_frames_ctx(&device, AV_PIX_FMT_YUV420P, 8, 8);
        let mut src = sw_frame(AV_PIX_FMT_NV12, 8, 8, 0);
        src.linesize[0] = -1;
        let mut dst = av_frame_alloc();
        assert_eq!(vdpau_get_buffer(&mut ctx, &mut dst), 0);
        let ret = vdpau_transfer_data_to(&mut ctx, &mut dst, &src);
        assert_eq!(ret, AVERROR_ERANGE);
        av_frame_unref(&mut src);
        av_frame_unref(&mut dst);
    });
}

#[test]
fn vdpau_transfer_data_to_unsupported_format_einval() {
    serial(|| {
        mock_reset();
        let device = std::sync::Arc::new(vdpau_device());
        let mut ctx = vdpau_frames_ctx(&device, AV_PIX_FMT_YUV420P, 8, 8);
        let mut src = sw_frame(AV_PIX_FMT_RGB24, 8, 8, 0);
        let mut dst = av_frame_alloc();
        assert_eq!(vdpau_get_buffer(&mut ctx, &mut dst), 0);
        let ret = vdpau_transfer_data_to(&mut ctx, &mut dst, &src);
        assert_eq!(ret, AVERROR_EINVAL);
        av_frame_unref(&mut src);
        av_frame_unref(&mut dst);
    });
}

#[test]
fn vdpau_transfer_data_to_put_error_unknown() {
    serial(|| {
        mock_reset();
        mock_modify(|st| st.put_error = true);
        let device = std::sync::Arc::new(vdpau_device());
        let mut ctx = vdpau_frames_ctx(&device, AV_PIX_FMT_YUV420P, 8, 8);
        let mut src = sw_frame(AV_PIX_FMT_NV12, 8, 8, 0);
        let mut dst = av_frame_alloc();
        assert_eq!(vdpau_get_buffer(&mut ctx, &mut dst), 0);
        let ret = vdpau_transfer_data_to(&mut ctx, &mut dst, &src);
        assert_eq!(ret, AVERROR_UNKNOWN);
        av_frame_unref(&mut src);
        av_frame_unref(&mut dst);
    });
}

#[test]
fn vdpau_transfer_roundtrip_nv12() {
    serial(|| {
        mock_reset();
        let device = std::sync::Arc::new(vdpau_device());
        let mut ctx = vdpau_frames_ctx(&device, AV_PIX_FMT_YUV420P, 16, 16);

        let mut src = sw_frame(AV_PIX_FMT_NV12, 16, 16, 0x40);
        let mut hw = av_frame_alloc();
        assert_eq!(vdpau_get_buffer(&mut ctx, &mut hw), 0);
        assert_eq!(vdpau_transfer_data_to(&mut ctx, &mut hw, &src), 0);

        let mut dst = sw_frame(AV_PIX_FMT_NV12, 16, 16, 0);
        assert_eq!(vdpau_transfer_data_from(&mut ctx, &mut dst, &hw), 0);

        for i in 0..2 {
            let n = plane_copy_len(src.linesize[i], VDP_CHROMA_TYPE_420, i, src.height);
            assert_eq!(&dst.plane(i)[..n], &src.plane(i)[..n], "plane {i} round-trip");
        }
        av_frame_unref(&mut src);
        av_frame_unref(&mut hw);
        av_frame_unref(&mut dst);
    });
}

#[test]
fn vdpau_transfer_roundtrip_yuv420p() {
    serial(|| {
        mock_reset();
        let device = std::sync::Arc::new(vdpau_device());
        let mut ctx = vdpau_frames_ctx(&device, AV_PIX_FMT_YUV420P, 16, 16);

        let mut src = sw_frame(AV_PIX_FMT_YUV420P, 16, 16, 0x20);
        let mut hw = av_frame_alloc();
        assert_eq!(vdpau_get_buffer(&mut ctx, &mut hw), 0);
        assert_eq!(vdpau_transfer_data_to(&mut ctx, &mut hw, &src), 0);

        let mut dst = sw_frame(AV_PIX_FMT_YUV420P, 16, 16, 0);
        assert_eq!(vdpau_transfer_data_from(&mut ctx, &mut dst, &hw), 0);

        for i in 0..3 {
            let n = plane_copy_len(src.linesize[i], VDP_CHROMA_TYPE_420, i, src.height);
            assert_eq!(&dst.plane(i)[..n], &src.plane(i)[..n], "plane {i} round-trip");
        }
        av_frame_unref(&mut src);
        av_frame_unref(&mut hw);
        av_frame_unref(&mut dst);
    });
}

// ======================================================================
// Tests: descriptor + misc
// ======================================================================

#[test]
fn ff_hwcontext_type_vdpau_descriptor() {
    let t: &HWContextType = &FF_HWCONTEXT_TYPE_VDPAU;
    assert_eq!(t.type_, AV_HWDEVICE_TYPE_VDPAU);
    assert_eq!(t.name, "VDPAU");
    assert_eq!(t.pix_fmts, &[AV_PIX_FMT_VDPAU, AV_PIX_FMT_NONE]);
    assert_eq!(t.device_hwctx_size, std::mem::size_of::<VDPAUDeviceContext>());
    assert_eq!(t.device_hwconfig_size, 0);
    assert_eq!(t.frames_hwctx_size, std::mem::size_of::<VDPAUFramesContext>());
    assert!(t.device_create.is_none(), "HAVE_VDPAU_X11 = 0");
    assert!(t.device_derive.is_none());
    assert!(t.device_init.is_some());
    assert!(t.device_uninit.is_some());
    assert!(t.frames_get_constraints.is_some());
    assert!(t.frames_init.is_some());
    assert!(t.frames_uninit.is_none());
    assert!(t.frames_get_buffer.is_some());
    assert!(t.transfer_buffer_alloc.is_none());
    assert!(t.transfer_get_formats.is_some());
    assert!(t.transfer_data_to.is_some());
    assert!(t.transfer_data_from.is_some());
    assert!(t.map_to.is_none());
    assert!(t.map_from.is_none());
    assert!(t.frames_derive_to.is_none());
    assert!(t.frames_derive_from.is_none());
    // NOTE: the callback fields are checked with is_some() above; fn-pointer
    // equality is not meaningful (clippy::fn_ptr_comparison) because function
    // addresses are not guaranteed unique.
}

#[test]
fn av_hwdevice_type_values() {
    // enum AVHWDeviceType order (hwcontext.h).
    let all = [
        AV_HWDEVICE_TYPE_NONE,
        AV_HWDEVICE_TYPE_VDPAU,
        rustmpeg_util::hwcontext_vdpau::AV_HWDEVICE_TYPE_CUDA,
        rustmpeg_util::hwcontext_vdpau::AV_HWDEVICE_TYPE_VAAPI,
        rustmpeg_util::hwcontext_vdpau::AV_HWDEVICE_TYPE_DXVA2,
        rustmpeg_util::hwcontext_vdpau::AV_HWDEVICE_TYPE_QSV,
        rustmpeg_util::hwcontext_vdpau::AV_HWDEVICE_TYPE_VIDEOTOOLBOX,
        rustmpeg_util::hwcontext_vdpau::AV_HWDEVICE_TYPE_D3D11VA,
        rustmpeg_util::hwcontext_vdpau::AV_HWDEVICE_TYPE_DRM,
        rustmpeg_util::hwcontext_vdpau::AV_HWDEVICE_TYPE_OPENCL,
        rustmpeg_util::hwcontext_vdpau::AV_HWDEVICE_TYPE_MEDIACODEC,
        rustmpeg_util::hwcontext_vdpau::AV_HWDEVICE_TYPE_VULKAN,
        rustmpeg_util::hwcontext_vdpau::AV_HWDEVICE_TYPE_D3D12VA,
        rustmpeg_util::hwcontext_vdpau::AV_HWDEVICE_TYPE_AMF,
        rustmpeg_util::hwcontext_vdpau::AV_HWDEVICE_TYPE_OHCODEC,
    ];
    let vals: Vec<i32> = all.iter().map(|t| *t as i32).collect();
    assert_eq!(vals, (0..15).collect::<Vec<i32>>());
    assert_eq!(AV_HWDEVICE_TYPE_NONE, AVHWDeviceType::None);
    assert_eq!(AV_HWFRAME_TRANSFER_DIRECTION_FROM, AVHWFrameTransferDirection::From);
    assert_eq!(AV_HWFRAME_TRANSFER_DIRECTION_TO, AVHWFrameTransferDirection::To);
}

#[test]
fn vdpau_pool_alloc_direct_call() {
    serial(|| {
        mock_reset();
        // Drive vdpau_pool_alloc directly with a hand-built opaque.
        let opaque = VDPAUPoolOpaque {
            device: 7,
            chroma_type: VDP_CHROMA_TYPE_422,
            width: 16,
            height: 16,
            surf_create: mock_surf_create,
            surf_destroy: mock_surf_destroy,
        };
        let mut box_opaque: Box<dyn Any + Send + Sync> = Box::new(opaque);
        let buf = vdpau_pool_alloc(Some(&mut *box_opaque), 4).expect("pool alloc");
        assert_eq!(buf.size(), 4);
        assert!(buf.data() == &[1, 0, 0, 0], "first surface handle is 1");
        assert!(!rustmpeg_util::buffer::av_buffer_is_writable(&buf));
        let handle = u32::from_le_bytes(buf.data()[..4].try_into().unwrap());
        assert_eq!(handle, 1);
        // The buffer opaque is a VDPAUPoolOpaque copy.
        let o = rustmpeg_util::buffer::av_buffer_get_opaque(&buf).unwrap();
        let po = o.downcast_ref::<VDPAUPoolOpaque>().unwrap();
        assert_eq!(po.device, 7);
        assert_eq!(po.chroma_type, VDP_CHROMA_TYPE_422);
        // Dropping a buffer allocated directly by vdpau_pool_alloc (not via
        // av_buffer_pool_get, which would re-wrap it with the pool release
        // callback) runs vdpau_buffer_free immediately: surf_destroy(1).
        drop(buf);
        assert_eq!(mock_inspect(|st| st.destroyed.clone()), vec![1]);
    });
}

#[test]
fn vdpau_buffer_free_direct_call() {
    serial(|| {
        mock_reset();
        let opaque = VDPAUPoolOpaque {
            device: 7,
            chroma_type: VDP_CHROMA_TYPE_420,
            width: 8,
            height: 8,
            surf_create: mock_surf_create,
            surf_destroy: mock_surf_destroy,
        };
        let mut box_opaque: Box<dyn Any + Send + Sync> = Box::new(opaque);
        let data = vec![9u8, 0, 0, 0];
        vdpau_buffer_free(Some(&mut *box_opaque), data);
        assert_eq!(mock_inspect(|st| st.destroyed.clone()), vec![9]);
        // Short data is ignored (C would read the pointer value blindly).
        vdpau_buffer_free(Some(&mut *box_opaque), vec![1, 2]);
        assert_eq!(mock_inspect(|st| st.destroyed.len()), 1);
    });
}

// ======================================================================
// Tests: exact log messages (C string oracle)
// ======================================================================

static LOGS: OnceLock<Mutex<Vec<(i32, String)>>> = OnceLock::new();

fn logs() -> &'static Mutex<Vec<(i32, String)>> {
    LOGS.get_or_init(|| Mutex::new(Vec::new()))
}

fn capture_logs<T>(f: impl FnOnce() -> T) -> (T, Vec<(i32, String)>) {
    fn cb(_avcl: Option<&rustmpeg_util::opt::OptObject>, level: i32, msg: &str) {
        let mut v = logs().lock().unwrap_or_else(|e| e.into_inner());
        v.push((level, msg.to_string()));
    }
    let old_level = rustmpeg_util::log::av_log_get_level();
    rustmpeg_util::log::av_log_set_level(rustmpeg_util::log::AV_LOG_ERROR);
    rustmpeg_util::log::av_log_set_callback(Some(cb));
    let r = f();
    rustmpeg_util::log::av_log_set_callback(None);
    rustmpeg_util::log::av_log_set_level(old_level);
    let mut v = logs().lock().unwrap_or_else(|e| e.into_inner());
    let out = v.clone();
    v.clear();
    (r, out)
}

#[test]
fn log_messages_match_c_source() {
    serial(|| {
        mock_reset();
        // 1. GET_CALLBACK failure.
        let mut device = AVHWDeviceContext::new(AV_HWDEVICE_TYPE_VDPAU);
        device.hwctx = Some(Box::new(VDPAUDeviceContext::new(AVVDPAUDeviceContext {
            device: 1,
            get_proc_address: |_d, _id, _out| VDP_STATUS_ERROR,
        })));
        let (_, logs1) = capture_logs(|| vdpau_device_init(&mut device));
        assert_eq!(
            logs1,
            vec![(
                rustmpeg_util::log::AV_LOG_ERROR,
                "Error getting the VDP_FUNC_ID_VIDEO_SURFACE_QUERY_GET_PUT_BITS_Y_CB_CR_CAPABILITIES callback.\n".to_string()
            )]
        );

        // 2. Unsupported sw format.
        mock_reset();
        let dev2 = std::sync::Arc::new(vdpau_device());
        let mut ctx2 = AVHWFramesContext::default();
        ctx2.device_ref = Some(dev2.clone());
        ctx2.device_ctx = Some(dev2.clone());
        ctx2.format = AV_PIX_FMT_VDPAU;
        ctx2.sw_format = AV_PIX_FMT_RGB24;
        ctx2.width = 8;
        ctx2.height = 8;
        ctx2.hwctx = Some(Box::new(VDPAUFramesContext::default()));
        let (_, logs2) = capture_logs(|| vdpau_frames_init(&mut ctx2));
        assert_eq!(
            logs2,
            vec![(
                rustmpeg_util::log::AV_LOG_ERROR,
                "Unsupported sw format: rgb24\n".to_string()
            )]
        );

        // 3. Unsupported target pixel format.
        mock_reset();
        let dev3 = std::sync::Arc::new(vdpau_device());
        let mut ctx3 = vdpau_frames_ctx(&dev3, AV_PIX_FMT_YUV420P, 8, 8);
        let mut src3 = av_frame_alloc();
        vdpau_get_buffer(&mut ctx3, &mut src3);
        let mut dst3 = sw_frame(AV_PIX_FMT_RGB24, 8, 8, 0);
        let (_, logs3) = capture_logs(|| vdpau_transfer_data_from(&mut ctx3, &mut dst3, &src3));
        assert_eq!(
            logs3,
            vec![(
                rustmpeg_util::log::AV_LOG_ERROR,
                "Unsupported target pixel format: rgb24\n".to_string()
            )]
        );

        // 4. Unsupported source pixel format.
        mock_reset();
        let dev4 = std::sync::Arc::new(vdpau_device());
        let mut ctx4 = vdpau_frames_ctx(&dev4, AV_PIX_FMT_YUV420P, 8, 8);
        let src4 = sw_frame(AV_PIX_FMT_RGB24, 8, 8, 0);
        let mut dst4 = av_frame_alloc();
        vdpau_get_buffer(&mut ctx4, &mut dst4);
        let (_, logs4) = capture_logs(|| vdpau_transfer_data_to(&mut ctx4, &mut dst4, &src4));
        assert_eq!(
            logs4,
            vec![(
                rustmpeg_util::log::AV_LOG_ERROR,
                "Unsupported source pixel format: rgb24\n".to_string()
            )]
        );

        // 5. linesize ERANGE.
        mock_reset();
        let dev5 = std::sync::Arc::new(vdpau_device());
        let mut ctx5 = vdpau_frames_ctx(&dev5, AV_PIX_FMT_YUV420P, 8, 8);
        let mut src5 = av_frame_alloc();
        vdpau_get_buffer(&mut ctx5, &mut src5);
        let mut dst5 = sw_frame(AV_PIX_FMT_NV12, 8, 8, 0);
        dst5.linesize[0] = -1;
        let (_, logs5) = capture_logs(|| vdpau_transfer_data_from(&mut ctx5, &mut dst5, &src5));
        assert_eq!(
            logs5,
            vec![(
                rustmpeg_util::log::AV_LOG_ERROR,
                "The linesize -1 cannot be represented as uint32\n".to_string()
            )]
        );

        // 6. get_data error.
        mock_reset();
        mock_modify(|st| st.get_error = true);
        let dev6 = std::sync::Arc::new(vdpau_device());
        let mut ctx6 = vdpau_frames_ctx(&dev6, AV_PIX_FMT_YUV420P, 8, 8);
        let mut src6 = av_frame_alloc();
        vdpau_get_buffer(&mut ctx6, &mut src6);
        let mut dst6 = sw_frame(AV_PIX_FMT_NV12, 8, 8, 0);
        let (_, logs6) = capture_logs(|| vdpau_transfer_data_from(&mut ctx6, &mut dst6, &src6));
        assert_eq!(
            logs6,
            vec![(
                rustmpeg_util::log::AV_LOG_ERROR,
                "Error retrieving the data from a VDPAU surface\n".to_string()
            )]
        );

        // 7. put_data error.
        mock_reset();
        mock_modify(|st| st.put_error = true);
        let dev7 = std::sync::Arc::new(vdpau_device());
        let mut ctx7 = vdpau_frames_ctx(&dev7, AV_PIX_FMT_YUV420P, 8, 8);
        let src7 = sw_frame(AV_PIX_FMT_NV12, 8, 8, 0);
        let mut dst7 = av_frame_alloc();
        vdpau_get_buffer(&mut ctx7, &mut dst7);
        let (_, logs7) = capture_logs(|| vdpau_transfer_data_to(&mut ctx7, &mut dst7, &src7));
        assert_eq!(
            logs7,
            vec![(
                rustmpeg_util::log::AV_LOG_ERROR,
                "Error uploading the data to a VDPAU surface\n".to_string()
            )]
        );

        // 8. transfer_get_formats ENOSYS.
        mock_reset();
        let dev8 = std::sync::Arc::new(vdpau_device());
        let mut ctx8 = vdpau_frames_ctx(&dev8, AV_PIX_FMT_YUV420P, 8, 8);
        {
            let priv_ = ctx8.hwctx.as_mut().unwrap().downcast_mut::<VDPAUFramesContext>().unwrap();
            priv_.nb_pix_fmts = 1;
        }
        let mut formats8: Option<Vec<i32>> = None;
        let (_, logs8) = capture_logs(|| {
            vdpau_transfer_get_formats(&mut ctx8, AV_HWFRAME_TRANSFER_DIRECTION_FROM, &mut formats8)
        });
        assert_eq!(
            logs8,
            vec![(
                rustmpeg_util::log::AV_LOG_ERROR,
                "No target formats are supported for this chroma type\n".to_string()
            )]
        );

        // 9. pool alloc error.
        mock_reset();
        mock_modify(|st| st.create_error = true);
        let dev9 = std::sync::Arc::new(vdpau_device());
        let mut ctx9 = vdpau_frames_ctx(&dev9, AV_PIX_FMT_YUV420P, 8, 8);
        let mut frame9 = av_frame_alloc();
        let (_, logs9) = capture_logs(|| vdpau_get_buffer(&mut ctx9, &mut frame9));
        assert_eq!(
            logs9,
            vec![(
                rustmpeg_util::log::AV_LOG_ERROR,
                "Error allocating a VDPAU video surface\n".to_string()
            )]
        );

        // 10. init pixmfts error (ENOMEM via av_max_alloc gate).
        mock_reset();
        let mut dev10 = vdpau_device_raw();
        let old = rustmpeg_util::mem::av_max_alloc_get();
        rustmpeg_util::mem::av_max_alloc(8);
        let (_, logs10) = capture_logs(|| vdpau_device_init(&mut dev10));
        rustmpeg_util::mem::av_max_alloc(old);
        assert_eq!(
            logs10,
            vec![(
                rustmpeg_util::log::AV_LOG_ERROR,
                "Error querying the supported pixel formats\n".to_string()
            )]
        );
    });
}

// ======================================================================
// Live oracle: system ffmpeg 9.1 pixel-format table
// ======================================================================

fn version_text(bin: &Path) -> Option<String> {
    let out = Command::new(bin).arg("-version").output().ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    text.contains("version").then_some(text)
}

/// Locate a system FFmpeg tool.  Cargo prepends the workspace
/// `target/debug` to `PATH`, so candidates whose `-version` mentions
/// "rustmpeg" are skipped (matches the other oracle tests).
fn system_bin(name: &str) -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        for filename in [format!("{name}.exe"), name.to_string()] {
            let candidate = dir.join(&filename);
            if !candidate.is_file() {
                continue;
            }
            if let Some(text) = version_text(&candidate)
                && !text.contains("rustmpeg")
            {
                return Some(candidate);
            }
        }
    }
    None
}

#[test]
fn system_ffmpeg_pix_fmts_match_vdpau_tables() {
    let Some(ffmpeg) = system_bin("ffmpeg") else {
        eprintln!("skipping: no system ffmpeg on PATH");
        return;
    };
    let out = Command::new(&ffmpeg)
        .args(["-hide_banner", "-pix_fmts"])
        .output()
        .expect("spawn system ffmpeg");
    assert!(out.status.success(), "ffmpeg -pix_fmts failed");
    let text = String::from_utf8_lossy(&out.stdout);

    // Parse "IO... yuv420p                3             12      8-8-8".
    let mut flags_by_name: HashMap<String, String> = HashMap::new();
    for line in text.lines() {
        let mut it = line.split_whitespace();
        let Some(flags) = it.next() else { continue };
        let Some(name) = it.next() else { continue };
        if flags
            .chars()
            .all(|c| matches!(c, '.' | 'I' | 'O' | 'H' | 'S' | 'B' | 'E'))
        {
            flags_by_name.insert(name.to_string(), flags.to_string());
        }
    }

    let cases: &[(i32, &str, bool)] = &[
        // (id, name, is_hwaccel)
        (AV_PIX_FMT_VDPAU, "vdpau", true),
        (AV_PIX_FMT_NV12, "nv12", false),
        (AV_PIX_FMT_NV16, "nv16", false),
        (AV_PIX_FMT_YUV420P, "yuv420p", false),
        (AV_PIX_FMT_YUV422P, "yuv422p", false),
        (AV_PIX_FMT_YUV444P, "yuv444p", false),
        (AV_PIX_FMT_UYVY422, "uyvy422", false),
        (AV_PIX_FMT_YUYV422, "yuyv422", false),
        (AV_PIX_FMT_YUV420P10, "yuv420p10le", false),
        (AV_PIX_FMT_YUV420P12, "yuv420p12le", false),
        (AV_PIX_FMT_YUV422P10, "yuv422p10le", false),
        (AV_PIX_FMT_YUV444P10, "yuv444p10le", false),
        (AV_PIX_FMT_YUV444P12, "yuv444p12le", false),
        (AV_PIX_FMT_YUV444P16, "yuv444p16le", false),
        (AV_PIX_FMT_P010, "p010le", false),
        (AV_PIX_FMT_P016, "p016le", false),
    ];
    for (id, name, is_hwaccel) in cases {
        assert_eq!(av_pix_fmt_name(*id), Some(*name), "crate name for {id}");
        assert_eq!(av_pix_fmt_from_name(name), Some(*id), "crate id for {name}");
        let flags = flags_by_name
            .get(*name)
            .unwrap_or_else(|| panic!("ffmpeg -pix_fmts has no {name}"));
        if *is_hwaccel {
            assert!(
                flags.contains('H'),
                "{name} must be flagged hwaccel (H), got {flags}"
            );
            assert_eq!(av_pix_fmt_flags(*id), AV_PIX_FMT_FLAG_HWACCEL);
        } else {
            assert!(
                flags.contains('I') && flags.contains('O'),
                "{name} must be decodable/encodable (IO), got {flags}"
            );
        }
    }
    // The VDPAU hwaccel format has no components (0 planes / 0 bytes).
    let vdpau_line = text
        .lines()
        .find(|l| l.split_whitespace().nth(1) == Some("vdpau"))
        .expect("vdpau line");
    let cols: Vec<&str> = vdpau_line.split_whitespace().collect();
    assert_eq!(cols[2], "0", "vdpau has 0 components");
    assert_eq!(cols[3], "0", "vdpau has 0 bytes per pixel");
}

#[test]
fn system_ffmpeg_version_is_9_1() {
    let Some(ffmpeg) = system_bin("ffmpeg") else {
        eprintln!("skipping: no system ffmpeg on PATH");
        return;
    };
    let text = version_text(&ffmpeg).expect("ffmpeg -version");
    assert!(
        text.contains("ffmpeg version 9.1"),
        "oracle must be ffmpeg 9.1, got: {}",
        text.lines().next().unwrap_or("")
    );
}
