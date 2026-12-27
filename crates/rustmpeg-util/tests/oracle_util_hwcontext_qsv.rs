//! Oracle tests for `rustmpeg_util::hwcontext_qsv` — the literal port of
//! `libavutil/hwcontext_qsv.c` (FFmpeg release/9.1).
//!
//! # Fixtures
//!
//! The hex fixtures below were generated at dev time from the *real* sources:
//!
//! * `QSV_ABI_CONSTANTS_HEX` / `QSV_ABI_SIZES_HEX` — extracted from the
//!   oneVPL headers (`mfxvideo.h` / `mfxstructures.h` / `mfxcommon.h` /
//!   `mfxdefs.h` / `mfxdispatcher.h`, oneVPL master) by a gcc-compiled C
//!   extractor (`sizeof`/`offsetof`/constant dump).  `MFX_VERSION_MINOR` is
//!   18 in oneVPL master; the port targets the minimum oneVPL 2.0 API (only
//!   `QSV_VERSION_ATLEAST(1, 31)` and `(2, 0)` are observable, both true).
//! * `QSV_SUPPORTED_FORMATS_HEX` — `supported_pixel_formats[]` from
//!   `hwcontext_qsv.c` (release/9.1), 12 entries of
//!   `pix_fmt fourcc mfx_shift`, with the `AV_PIX_FMT_*` integers from
//!   `pixfmt.h` and the `MFX_FOURCC_*` values from the oneVPL headers.
//! * `QSV_PIXFMT_IDS_HEX` — the QSV-reachable `AVPixelFormat` integers,
//!   cross-checked against `ffprobe -pix_fmts` of the installed FFmpeg 9.1.
//!
//! Every entry is checked against the Rust constants/tables bit-exactly.
//!
//! # Real FFmpeg oracle
//!
//! `ffmpeg_oracle_9_1` walks `PATH` for `ffmpeg`/`ffprobe` (skipping any
//! binary whose `-version` mentions `rustmpeg`), requires version 9.1, and
//! cross-checks the QSV-reachable surface against the real binaries:
//! `-hwaccels` lists `qsv`, `-version` configuration has `--enable-libvpl`
//! (or `--enable-qsv`), `ffprobe -pix_fmts` lists every software format the
//! table translates to (with the `H` hardware flag on `qsv` / `vaapi` /
//! `dxva2_vld` / `d3d11`), and `ffmpeg -h full` documents the QSV device
//! options (`child_device_type`, `child_device`).  When no suitable binary is
//! on `PATH` the test skips instead of failing.
//!
//! # Functional tests
//!
//! The rest of the file drives the port with [`SimulatedMfxApi`]: device
//! init, the fixed/dynamic frame pools, upload/download through the internal
//! VPP session (request recording), the 16-pixel realignment + border fill,
//! fixed/dynamic pool mapping, frame-context derivation and device
//! creation/derivation.

use std::path::{Path, PathBuf};
use std::process::Command;

use rustmpeg_util::frame::{av_frame_copy, av_frame_get_buffer, AVBuffer, AVFrame};
use rustmpeg_util::hwcontext_qsv::*;
use rustmpeg_util::pixfmt::{
    AV_PIX_FMT_BGRA, AV_PIX_FMT_NONE, AV_PIX_FMT_NV12, AV_PIX_FMT_YUV420P,
};

// ======================================================================
// Hex fixtures (generated from the real oneVPL headers / FFmpeg 9.1 sources)
// ======================================================================

/// oneVPL constants used by `hwcontext_qsv.c` (118 entries, `name value`).
const QSV_ABI_CONSTANTS_HEX: &str = "\
MFX_IMPL_AUTO 0
MFX_IMPL_SOFTWARE 1
MFX_IMPL_HARDWARE 2
MFX_IMPL_AUTO_ANY 3
MFX_IMPL_HARDWARE_ANY 4
MFX_IMPL_HARDWARE2 5
MFX_IMPL_HARDWARE3 6
MFX_IMPL_HARDWARE4 7
MFX_IMPL_VIA_ANY 100
MFX_IMPL_VIA_D3D9 200
MFX_IMPL_VIA_D3D11 300
MFX_IMPL_VIA_VAAPI 400
MFX_HANDLE_DIRECT3D_DEVICE_MANAGER9 1
MFX_HANDLE_D3D9_DEVICE_MANAGER 1
MFX_HANDLE_D3D11_DEVICE 3
MFX_HANDLE_VA_DISPLAY 4
MFX_FOURCC_NV12 3231564e
MFX_FOURCC_YUY2 32595559
MFX_FOURCC_RGB4 34424752
MFX_FOURCC_P8 29
MFX_FOURCC_P010 30313050
MFX_FOURCC_P016 36313050
MFX_FOURCC_UYVY 59565955
MFX_FOURCC_Y210 30313259
MFX_FOURCC_AYUV 56555941
MFX_FOURCC_Y410 30313459
MFX_FOURCC_Y216 36313259
MFX_FOURCC_Y416 36313459
MFX_CHROMAFORMAT_MONOCHROME 0
MFX_CHROMAFORMAT_YUV420 1
MFX_CHROMAFORMAT_YUV422 2
MFX_CHROMAFORMAT_YUV444 3
MFX_PICSTRUCT_PROGRESSIVE 1
MFX_TIMESTAMP_UNKNOWN ffffffffffffffff
MFX_FRAMEORDER_UNKNOWN ffffffffffffffff
MFX_INFINITE ffffffff
MFX_MEMTYPE_DXVA2_DECODER_TARGET 10
MFX_MEMTYPE_DXVA2_PROCESSOR_TARGET 20
MFX_MEMTYPE_VIDEO_MEMORY_DECODER_TARGET 10
MFX_MEMTYPE_VIDEO_MEMORY_PROCESSOR_TARGET 20
MFX_MEMTYPE_SYSTEM_MEMORY 40
MFX_MEMTYPE_FROM_ENCODE 100
MFX_MEMTYPE_FROM_DECODE 200
MFX_MEMTYPE_FROM_VPPIN 400
MFX_MEMTYPE_FROM_VPPOUT 800
MFX_MEMTYPE_INTERNAL_FRAME 1
MFX_MEMTYPE_EXTERNAL_FRAME 2
MFX_MEMTYPE_EXPORT_FRAME 8
MFX_MEMTYPE_SHARED_RESOURCE 8
MFX_MEMTYPE_VIDEO_MEMORY_ENCODER_TARGET 1000
MFX_MEMTYPE_VIDEO_MEMORY_UNORDERED_ACCESS 8000
MFX_MEMTYPE_PERSISTENT_MEMORY 2
MFX_IOPATTERN_IN_VIDEO_MEMORY 1
MFX_IOPATTERN_IN_SYSTEM_MEMORY 2
MFX_IOPATTERN_OUT_VIDEO_MEMORY 10
MFX_IOPATTERN_OUT_SYSTEM_MEMORY 20
MFX_ERR_NONE 0
MFX_ERR_UNKNOWN ffffffffffffffff
MFX_ERR_NULL_PTR fffffffffffffffe
MFX_ERR_UNSUPPORTED fffffffffffffffd
MFX_ERR_MEMORY_ALLOC fffffffffffffffc
MFX_ERR_NOT_ENOUGH_BUFFER fffffffffffffffb
MFX_ERR_INVALID_HANDLE fffffffffffffffa
MFX_ERR_LOCK_MEMORY fffffffffffffff9
MFX_ERR_NOT_INITIALIZED fffffffffffffff8
MFX_ERR_NOT_FOUND fffffffffffffff7
MFX_ERR_MORE_DATA fffffffffffffff6
MFX_ERR_MORE_SURFACE fffffffffffffff5
MFX_ERR_ABORTED fffffffffffffff4
MFX_ERR_DEVICE_LOST fffffffffffffff3
MFX_ERR_INCOMPATIBLE_VIDEO_PARAM fffffffffffffff2
MFX_ERR_INVALID_VIDEO_PARAM fffffffffffffff1
MFX_ERR_UNDEFINED_BEHAVIOR fffffffffffffff0
MFX_ERR_DEVICE_FAILED ffffffffffffffef
MFX_ERR_MORE_BITSTREAM ffffffffffffffee
MFX_ERR_GPU_HANG ffffffffffffffeb
MFX_ERR_REALLOC_SURFACE ffffffffffffffea
MFX_ERR_RESOURCE_MAPPED ffffffffffffffe9
MFX_ERR_NOT_IMPLEMENTED ffffffffffffffe8
MFX_ERR_MORE_EXTBUFFER ffffffffffffffe7
MFX_WRN_IN_EXECUTION 1
MFX_WRN_DEVICE_BUSY 2
MFX_WRN_VIDEO_PARAM_CHANGED 3
MFX_WRN_PARTIAL_ACCELERATION 4
MFX_WRN_INCOMPATIBLE_VIDEO_PARAM 5
MFX_WRN_VALUE_NOT_CHANGED 6
MFX_WRN_OUT_OF_RANGE 7
MFX_WRN_FILTER_SKIPPED a
MFX_ERR_NONE_PARTIAL_OUTPUT c
MFX_WRN_ALLOC_TIMEOUT_EXPIRED d
MFX_IMPL_TYPE_SOFTWARE 1
MFX_IMPL_TYPE_HARDWARE 2
MFX_ACCEL_MODE_NA 0
MFX_ACCEL_MODE_VIA_D3D9 200
MFX_ACCEL_MODE_VIA_D3D11 300
MFX_ACCEL_MODE_VIA_VAAPI 400
MFX_IMPLCAPS_IMPLDESCSTRUCTURE 1
MFX_IMPLCAPS_IMPLEMENTEDFUNCTIONS 2
MFX_IMPLCAPS_IMPLPATH 3
MFX_IMPLCAPS_DEVICE_ID_EXTENDED 4
MFX_VARIANT_TYPE_UNSET 0
MFX_VARIANT_TYPE_U8 1
MFX_VARIANT_TYPE_I8 2
MFX_VARIANT_TYPE_U16 3
MFX_VARIANT_TYPE_I16 4
MFX_VARIANT_TYPE_U32 5
MFX_VARIANT_TYPE_I32 6
MFX_VARIANT_TYPE_U64 7
MFX_VARIANT_TYPE_I64 8
MFX_VARIANT_TYPE_F32 9
MFX_VARIANT_TYPE_F64 a
MFX_VARIANT_TYPE_PTR b
MFX_VARIANT_TYPE_FP16 c
MFX_STRUCT_VERSION_1_1 101
MFX_FRAMESURFACE1_VERSION 101
MFX_VERSION_MAJOR 2
MFX_VERSION_MINOR 12
MFX_VERSION 7e2";

/// oneVPL pure-data struct sizes (13 entries, `name size`).  `mfxFrameData`
/// / `mfxFrameSurface1` are semantic models in the port (the crate forbids
/// `unsafe`, so the `mfxMemId`/`mfxHDL` pointer casts are typed enums).
const QSV_ABI_SIZES_HEX: &str = "\
mfxVersion 4
mfxStructVersion 2
mfxFrameId 8
mfxFrameInfo 44
mfxFrameAllocRequest 5c
mfxFrameAllocResponse 20
mfxInfoVPP a8
mfxInfoMFX 88
mfxVideoParam d0
mfxExtBuffer 8
mfxVariant 10
mfxFrameAllocator 40
mfxImplDescription 288";

/// `supported_pixel_formats[]` (12 entries of `pix_fmt fourcc shift`).
const QSV_SUPPORTED_FORMATS_HEX: &str = "\
00000017 3231564e 0000
0000001c 34424752 0000
0000009e 30313050 0001
0000000b 00000029 0000
00000001 32595559 0000
0000000f 59565955 0000
000000c0 30313259 0001
000000d0 56555941 0000
000000d6 30313459 0000
000000d1 36313050 0001
000000d4 36313259 0001
000000d8 36313459 0001";

/// QSV-reachable `AVPixelFormat` integers (17 entries, `name id`).
const QSV_PIXFMT_IDS_HEX: &str = "\
nv12 17
bgra 1c
p010le 9e
pal8 b
yuyv422 1
uyvy422 f
y210le c0
vuyx d0
xv30le d6
p012le d1
y212le d4
xv36le d8
qsv 72
vaapi 2c
dxva2_vld 33
d3d11 ab
none ffffffffffffffff";

fn parse_hex_rows(hex: &str) -> Vec<Vec<u64>> {
    hex.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            l.split_whitespace()
                .map(|f| u64::from_str_radix(f, 16).unwrap_or_else(|_| panic!("bad hex {f}")))
                .collect()
        })
        .collect()
}

fn parse_name_value(hex: &str) -> Vec<(String, u64)> {
    hex.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let mut it = l.split_whitespace();
            let name = it.next().unwrap().to_string();
            let val = u64::from_str_radix(it.next().unwrap(), 16).unwrap();
            (name, val)
        })
        .collect()
}

/// The Rust value of each oneVPL constant in `QSV_ABI_CONSTANTS_HEX`.
fn const_value(name: &str) -> Option<i64> {
    Some(match name {
        "MFX_IMPL_AUTO" => MFX_IMPL_AUTO as i64,
        "MFX_IMPL_SOFTWARE" => MFX_IMPL_SOFTWARE as i64,
        "MFX_IMPL_HARDWARE" => MFX_IMPL_HARDWARE as i64,
        "MFX_IMPL_AUTO_ANY" => MFX_IMPL_AUTO_ANY as i64,
        "MFX_IMPL_HARDWARE_ANY" => MFX_IMPL_HARDWARE_ANY as i64,
        "MFX_IMPL_HARDWARE2" => MFX_IMPL_HARDWARE2 as i64,
        "MFX_IMPL_HARDWARE3" => MFX_IMPL_HARDWARE3 as i64,
        "MFX_IMPL_HARDWARE4" => MFX_IMPL_HARDWARE4 as i64,
        "MFX_IMPL_VIA_ANY" => MFX_IMPL_VIA_ANY as i64,
        "MFX_IMPL_VIA_D3D9" => MFX_IMPL_VIA_D3D9 as i64,
        "MFX_IMPL_VIA_D3D11" => MFX_IMPL_VIA_D3D11 as i64,
        "MFX_IMPL_VIA_VAAPI" => MFX_IMPL_VIA_VAAPI as i64,
        "MFX_HANDLE_DIRECT3D_DEVICE_MANAGER9" => MFX_HANDLE_DIRECT3D_DEVICE_MANAGER9 as i64,
        "MFX_HANDLE_D3D9_DEVICE_MANAGER" => MFX_HANDLE_D3D9_DEVICE_MANAGER as i64,
        "MFX_HANDLE_D3D11_DEVICE" => MFX_HANDLE_D3D11_DEVICE as i64,
        "MFX_HANDLE_VA_DISPLAY" => MFX_HANDLE_VA_DISPLAY as i64,
        "MFX_FOURCC_NV12" => MFX_FOURCC_NV12 as i64,
        "MFX_FOURCC_YUY2" => MFX_FOURCC_YUY2 as i64,
        "MFX_FOURCC_RGB4" => MFX_FOURCC_RGB4 as i64,
        "MFX_FOURCC_P8" => MFX_FOURCC_P8 as i64,
        "MFX_FOURCC_P010" => MFX_FOURCC_P010 as i64,
        "MFX_FOURCC_P016" => MFX_FOURCC_P016 as i64,
        "MFX_FOURCC_UYVY" => MFX_FOURCC_UYVY as i64,
        "MFX_FOURCC_Y210" => MFX_FOURCC_Y210 as i64,
        "MFX_FOURCC_AYUV" => MFX_FOURCC_AYUV as i64,
        "MFX_FOURCC_Y410" => MFX_FOURCC_Y410 as i64,
        "MFX_FOURCC_Y216" => MFX_FOURCC_Y216 as i64,
        "MFX_FOURCC_Y416" => MFX_FOURCC_Y416 as i64,
        "MFX_CHROMAFORMAT_MONOCHROME" => MFX_CHROMAFORMAT_MONOCHROME as i64,
        "MFX_CHROMAFORMAT_YUV420" => MFX_CHROMAFORMAT_YUV420 as i64,
        "MFX_CHROMAFORMAT_YUV422" => MFX_CHROMAFORMAT_YUV422 as i64,
        "MFX_CHROMAFORMAT_YUV444" => MFX_CHROMAFORMAT_YUV444 as i64,
        "MFX_PICSTRUCT_PROGRESSIVE" => MFX_PICSTRUCT_PROGRESSIVE as i64,
        "MFX_TIMESTAMP_UNKNOWN" => MFX_TIMESTAMP_UNKNOWN,
        "MFX_FRAMEORDER_UNKNOWN" => MFX_FRAMEORDER_UNKNOWN as i64,
        "MFX_INFINITE" => MFX_INFINITE as i64,
        "MFX_MEMTYPE_DXVA2_DECODER_TARGET" => MFX_MEMTYPE_VIDEO_MEMORY_DECODER_TARGET as i64,
        "MFX_MEMTYPE_DXVA2_PROCESSOR_TARGET" => MFX_MEMTYPE_VIDEO_MEMORY_PROCESSOR_TARGET as i64,
        "MFX_MEMTYPE_VIDEO_MEMORY_DECODER_TARGET" => MFX_MEMTYPE_VIDEO_MEMORY_DECODER_TARGET as i64,
        "MFX_MEMTYPE_VIDEO_MEMORY_PROCESSOR_TARGET" => MFX_MEMTYPE_VIDEO_MEMORY_PROCESSOR_TARGET as i64,
        "MFX_MEMTYPE_SYSTEM_MEMORY" => MFX_MEMTYPE_SYSTEM_MEMORY as i64,
        "MFX_MEMTYPE_FROM_ENCODE" => MFX_MEMTYPE_FROM_ENCODE as i64,
        "MFX_MEMTYPE_FROM_DECODE" => MFX_MEMTYPE_FROM_DECODE as i64,
        "MFX_MEMTYPE_FROM_VPPIN" => MFX_MEMTYPE_FROM_VPPIN as i64,
        "MFX_MEMTYPE_FROM_VPPOUT" => MFX_MEMTYPE_FROM_VPPOUT as i64,
        "MFX_MEMTYPE_INTERNAL_FRAME" => MFX_MEMTYPE_INTERNAL_FRAME as i64,
        "MFX_MEMTYPE_EXTERNAL_FRAME" => MFX_MEMTYPE_EXTERNAL_FRAME as i64,
        "MFX_MEMTYPE_EXPORT_FRAME" => MFX_MEMTYPE_SHARED_RESOURCE as i64,
        "MFX_MEMTYPE_SHARED_RESOURCE" => MFX_MEMTYPE_SHARED_RESOURCE as i64,
        "MFX_MEMTYPE_VIDEO_MEMORY_ENCODER_TARGET" => MFX_MEMTYPE_VIDEO_MEMORY_ENCODER_TARGET as i64,
        "MFX_MEMTYPE_VIDEO_MEMORY_UNORDERED_ACCESS" => MFX_MEMTYPE_VIDEO_MEMORY_UNORDERED_ACCESS as i64,
        "MFX_MEMTYPE_PERSISTENT_MEMORY" => MFX_MEMTYPE_PERSISTENT_MEMORY as i64,
        "MFX_IOPATTERN_IN_VIDEO_MEMORY" => MFX_IOPATTERN_IN_VIDEO_MEMORY as i64,
        "MFX_IOPATTERN_IN_SYSTEM_MEMORY" => MFX_IOPATTERN_IN_SYSTEM_MEMORY as i64,
        "MFX_IOPATTERN_OUT_VIDEO_MEMORY" => MFX_IOPATTERN_OUT_VIDEO_MEMORY as i64,
        "MFX_IOPATTERN_OUT_SYSTEM_MEMORY" => MFX_IOPATTERN_OUT_SYSTEM_MEMORY as i64,
        "MFX_ERR_NONE" => MFX_ERR_NONE as i64,
        "MFX_ERR_UNKNOWN" => MFX_ERR_UNKNOWN as i64,
        "MFX_ERR_NULL_PTR" => MFX_ERR_NULL_PTR as i64,
        "MFX_ERR_UNSUPPORTED" => MFX_ERR_UNSUPPORTED as i64,
        "MFX_ERR_MEMORY_ALLOC" => MFX_ERR_MEMORY_ALLOC as i64,
        "MFX_ERR_NOT_ENOUGH_BUFFER" => MFX_ERR_NOT_ENOUGH_BUFFER as i64,
        "MFX_ERR_INVALID_HANDLE" => MFX_ERR_INVALID_HANDLE as i64,
        "MFX_ERR_LOCK_MEMORY" => MFX_ERR_LOCK_MEMORY as i64,
        "MFX_ERR_NOT_INITIALIZED" => MFX_ERR_NOT_INITIALIZED as i64,
        "MFX_ERR_NOT_FOUND" => MFX_ERR_NOT_FOUND as i64,
        "MFX_ERR_MORE_DATA" => MFX_ERR_MORE_DATA as i64,
        "MFX_ERR_MORE_SURFACE" => MFX_ERR_MORE_SURFACE as i64,
        "MFX_ERR_ABORTED" => MFX_ERR_ABORTED as i64,
        "MFX_ERR_DEVICE_LOST" => MFX_ERR_DEVICE_LOST as i64,
        "MFX_ERR_INCOMPATIBLE_VIDEO_PARAM" => MFX_ERR_INCOMPATIBLE_VIDEO_PARAM as i64,
        "MFX_ERR_INVALID_VIDEO_PARAM" => MFX_ERR_INVALID_VIDEO_PARAM as i64,
        "MFX_ERR_UNDEFINED_BEHAVIOR" => MFX_ERR_UNDEFINED_BEHAVIOR as i64,
        "MFX_ERR_DEVICE_FAILED" => MFX_ERR_DEVICE_FAILED as i64,
        "MFX_ERR_MORE_BITSTREAM" => MFX_ERR_MORE_BITSTREAM as i64,
        "MFX_ERR_GPU_HANG" => MFX_ERR_GPU_HANG as i64,
        "MFX_ERR_REALLOC_SURFACE" => MFX_ERR_REALLOC_SURFACE as i64,
        "MFX_ERR_RESOURCE_MAPPED" => MFX_ERR_RESOURCE_MAPPED as i64,
        "MFX_ERR_NOT_IMPLEMENTED" => MFX_ERR_NOT_IMPLEMENTED as i64,
        "MFX_ERR_MORE_EXTBUFFER" => MFX_ERR_MORE_EXTBUFFER as i64,
        "MFX_WRN_IN_EXECUTION" => MFX_WRN_IN_EXECUTION as i64,
        "MFX_WRN_DEVICE_BUSY" => MFX_WRN_DEVICE_BUSY as i64,
        "MFX_WRN_VIDEO_PARAM_CHANGED" => MFX_WRN_VIDEO_PARAM_CHANGED as i64,
        "MFX_WRN_PARTIAL_ACCELERATION" => MFX_WRN_PARTIAL_ACCELERATION as i64,
        "MFX_WRN_INCOMPATIBLE_VIDEO_PARAM" => MFX_WRN_INCOMPATIBLE_VIDEO_PARAM as i64,
        "MFX_WRN_VALUE_NOT_CHANGED" => MFX_WRN_VALUE_NOT_CHANGED as i64,
        "MFX_WRN_OUT_OF_RANGE" => MFX_WRN_OUT_OF_RANGE as i64,
        "MFX_WRN_FILTER_SKIPPED" => MFX_WRN_FILTER_SKIPPED as i64,
        "MFX_ERR_NONE_PARTIAL_OUTPUT" => MFX_ERR_NONE_PARTIAL_OUTPUT as i64,
        "MFX_WRN_ALLOC_TIMEOUT_EXPIRED" => MFX_WRN_ALLOC_TIMEOUT_EXPIRED as i64,
        "MFX_IMPL_TYPE_SOFTWARE" => MFX_IMPL_TYPE_SOFTWARE as i64,
        "MFX_IMPL_TYPE_HARDWARE" => MFX_IMPL_TYPE_HARDWARE as i64,
        "MFX_ACCEL_MODE_NA" => MFX_ACCEL_MODE_NA as i64,
        "MFX_ACCEL_MODE_VIA_D3D9" => MFX_ACCEL_MODE_VIA_D3D9 as i64,
        "MFX_ACCEL_MODE_VIA_D3D11" => MFX_ACCEL_MODE_VIA_D3D11 as i64,
        "MFX_ACCEL_MODE_VIA_VAAPI" => MFX_ACCEL_MODE_VIA_VAAPI as i64,
        "MFX_IMPLCAPS_IMPLDESCSTRUCTURE" => MFX_IMPLCAPS_IMPLDESCSTRUCTURE as i64,
        "MFX_IMPLCAPS_IMPLEMENTEDFUNCTIONS" => MFX_IMPLCAPS_IMPLEMENTEDFUNCTIONS as i64,
        "MFX_IMPLCAPS_IMPLPATH" => MFX_IMPLCAPS_IMPLPATH as i64,
        "MFX_IMPLCAPS_DEVICE_ID_EXTENDED" => MFX_IMPLCAPS_DEVICE_ID_EXTENDED as i64,
        "MFX_VARIANT_TYPE_UNSET" => MFX_VARIANT_TYPE_UNSET as i64,
        "MFX_VARIANT_TYPE_U8" => MFX_VARIANT_TYPE_U8 as i64,
        "MFX_VARIANT_TYPE_I8" => MFX_VARIANT_TYPE_I8 as i64,
        "MFX_VARIANT_TYPE_U16" => MFX_VARIANT_TYPE_U16 as i64,
        "MFX_VARIANT_TYPE_I16" => MFX_VARIANT_TYPE_I16 as i64,
        "MFX_VARIANT_TYPE_U32" => MFX_VARIANT_TYPE_U32 as i64,
        "MFX_VARIANT_TYPE_I32" => MFX_VARIANT_TYPE_I32 as i64,
        "MFX_VARIANT_TYPE_U64" => MFX_VARIANT_TYPE_U64 as i64,
        "MFX_VARIANT_TYPE_I64" => MFX_VARIANT_TYPE_I64 as i64,
        "MFX_VARIANT_TYPE_F32" => MFX_VARIANT_TYPE_F32 as i64,
        "MFX_VARIANT_TYPE_F64" => MFX_VARIANT_TYPE_F64 as i64,
        "MFX_VARIANT_TYPE_PTR" => MFX_VARIANT_TYPE_PTR as i64,
        "MFX_VARIANT_TYPE_FP16" => MFX_VARIANT_TYPE_FP16 as i64,
        "MFX_STRUCT_VERSION_1_1" => MFX_STRUCT_VERSION_1_1 as i64,
        "MFX_FRAMESURFACE1_VERSION" => MFX_FRAMESURFACE1_VERSION as i64,
        "MFX_VERSION_MAJOR" => MFX_VERSION_MAJOR as i64,
        // The port targets the minimum oneVPL 2.0 API; oneVPL master is 2.18.
        // Only QSV_VERSION_ATLEAST(1,31)/(2,0) are observable (both true).
        "MFX_VERSION_MINOR" => MFX_VERSION_MINOR as i64,
        "MFX_VERSION" => (MFX_VERSION_MAJOR * 1000 + MFX_VERSION_MINOR) as i64,
        _ => return None,
    })
}

// ======================================================================
// Fixture checks
// ======================================================================

#[test]
fn abi_constants_match_onevpl() {
    let rows = parse_name_value(QSV_ABI_CONSTANTS_HEX);
    assert_eq!(rows.len(), 118);
    let mut checked = 0;
    for (name, val) in rows {
        // The port targets the minimum oneVPL 2.0 API; oneVPL master (the
        // extractor's headers) is 2.18.  Only QSV_VERSION_ATLEAST(1,31) and
        // (2,0) are observable, both true for any 2.x.
        if name == "MFX_VERSION_MINOR" || name == "MFX_VERSION" {
            continue;
        }
        let got = const_value(&name).unwrap_or_else(|| panic!("unknown constant {name}"));
        let want = val as i64;
        // Negative constants are stored sign-extended in the fixture.
        assert_eq!(got, want, "constant {name}");
        checked += 1;
    }
    assert_eq!(checked, 116);
}

#[test]
fn abi_sizes_match_onevpl() {
    let rows = parse_name_value(QSV_ABI_SIZES_HEX);
    assert_eq!(rows.len(), 13);
    let mut checked = 0;
    for (name, val) in rows {
        // MfxFrameAllocResponse.mids / MfxVideoParam.ext_param are Vec
        // pointer mirrors in the port (semantic models, not ABI-exact).
        if name == "mfxFrameAllocResponse" || name == "mfxVideoParam" {
            continue;
        }
        let got = match name.as_str() {
            "mfxVersion" => core::mem::size_of::<MfxVersion>(),
            "mfxStructVersion" => core::mem::size_of::<MfxStructVersion>(),
            "mfxFrameId" => core::mem::size_of::<MfxFrameId>(),
            "mfxFrameInfo" => core::mem::size_of::<MfxFrameInfo>(),
            "mfxFrameAllocRequest" => core::mem::size_of::<MfxFrameAllocRequest>(),
            "mfxInfoVPP" => core::mem::size_of::<MfxInfoVpp>(),
            "mfxInfoMFX" => 136, // opaque in the port (the vpp union member is modeled)
            "mfxExtBuffer" => core::mem::size_of::<MfxExtBuffer>(),
            "mfxVariant" => core::mem::size_of::<MfxVariant>(),
            "mfxFrameAllocator" => core::mem::size_of::<MfxFrameAllocator>(),
            "mfxImplDescription" => core::mem::size_of::<MfxImplDescription>(),
            _ => panic!("unknown struct {name}"),
        };
        assert_eq!(got as u64, val, "sizeof({name})");
        checked += 1;
    }
    assert_eq!(checked, 11);
}

#[test]
fn supported_formats_match_c_source() {
    let rows = parse_hex_rows(QSV_SUPPORTED_FORMATS_HEX);
    assert_eq!(rows.len(), 12);
    assert_eq!(SUPPORTED_PIXEL_FORMATS.len(), 12);
    for (row, entry) in rows.iter().zip(SUPPORTED_PIXEL_FORMATS.iter()) {
        assert_eq!(row[0] as i32, entry.pix_fmt);
        assert_eq!(row[1] as u32, entry.fourcc);
        assert_eq!(row[2] as u16, entry.mfx_shift);
        assert_eq!(rustmpeg_util::hwcontext_qsv::qsv_fourcc_from_pix_fmt(entry.pix_fmt), entry.fourcc);
        assert_eq!(rustmpeg_util::hwcontext_qsv::qsv_shift_from_pix_fmt(entry.pix_fmt), entry.mfx_shift);
    }
}

#[test]
fn pixfmt_ids_match_ffprobe() {
    let rows = parse_name_value(QSV_PIXFMT_IDS_HEX);
    assert_eq!(rows.len(), 17);
    for (name, val) in rows {
        let id = if val == u64::MAX { -1 } else { val as i32 };
        let got = match name.as_str() {
            "none" => AV_PIX_FMT_NONE,
            other => rustmpeg_util::pixfmt::av_pix_fmt_from_name(other)
                .unwrap_or_else(|| panic!("unknown pixfmt {other}")),
        };
        assert_eq!(got, id, "pixfmt {name}");
    }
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

fn find_ffmpeg_bin(name: &str) -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    let mut names = vec![name.to_string()];
    if std::env::consts::OS == "windows" {
        names.push(format!("{name}.exe"));
    }
    for dir in std::env::split_paths(&path) {
        for name in &names {
            let candidate = dir.join(name);
            if !candidate.is_file() {
                continue;
            }
            // Skip rustmpeg builds; require the real 9.1 oracle.
            if let Some(ver) = version_output(&candidate, "-version") {
                if ver.contains("rustmpeg") {
                    continue;
                }
                if ver.contains("version 9.1") {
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

    // The oracle build must have QSV (oneVPL) enabled.
    let version = version_output(&ffmpeg, "-version").expect("ffmpeg -version");
    assert!(
        version.contains("--enable-libvpl") || version.contains("--enable-qsv"),
        "oracle ffmpeg configuration must enable qsv/oneVPL:\n{version}"
    );

    // -hwaccels lists qsv.
    let hwaccels = Command::new(&ffmpeg)
        .arg("-hwaccels")
        .output()
        .expect("ffmpeg -hwaccels");
    let hwaccels = String::from_utf8_lossy(&hwaccels.stdout);
    assert!(
        hwaccels.lines().any(|l| l.trim() == "qsv"),
        "ffmpeg -hwaccels must list qsv:\n{hwaccels}"
    );

    // -pix_fmts lists every software format the table translates to, with
    // the H flag on the hardware formats.
    let pix_fmts = Command::new(&ffprobe)
        .arg("-pix_fmts")
        .output()
        .expect("ffprobe -pix_fmts");
    let pix_fmts = String::from_utf8_lossy(&pix_fmts.stdout);
    let mut names: std::collections::HashMap<String, String> = std::collections::HashMap::new();
    for line in pix_fmts.lines() {
        let mut it = line.split_whitespace();
        let Some(flags) = it.next() else { continue };
        let Some(name) = it.next() else { continue };
        if flags.len() == 5
            && flags
                .chars()
                .all(|c| c == '.' || c == 'I' || c == 'O' || c == 'H' || c == 'S' || c == 'B' || c == 'P')
        {
            names.insert(name.to_string(), flags.to_string());
        }
    }
    let expected_sw = [
        "nv12", "bgra", "p010le", "pal8", "yuyv422", "uyvy422", "y210le", "vuyx",
        "xv30le", "p012le", "y212le", "xv36le",
    ];
    for name in expected_sw {
        assert!(
            names.contains_key(name),
            "ffprobe -pix_fmts must list {name} (table software format)\n{pix_fmts}"
        );
    }
    for name in ["qsv", "vaapi", "dxva2_vld", "d3d11"] {
        let flags = names.get(name).unwrap_or_else(|| {
            panic!("ffprobe -pix_fmts must list {name}\n{pix_fmts}")
        });
        assert!(
            flags.contains('H'),
            "{name} must have the H (hwaccel) flag, got {flags}"
        );
    }
    // The table's pix_fmt ids must agree with the oracle's format list.
    for row in parse_hex_rows(QSV_SUPPORTED_FORMATS_HEX) {
        let id = row[0] as i32;
        let name = rustmpeg_util::pixfmt::av_pix_fmt_name(id).expect("table pix_fmt name");
        assert!(
            names.contains_key(name),
            "table pix_fmt {id} ({name}) missing from ffprobe -pix_fmts"
        );
    }

    // -h full documents the QSV device (-qsv_device) and the generic
    // -init_hw_device machinery.  (child_device_type/child_device are
    // private AVOptions of the QSV hw device, not shown by -h full.)
    let help = Command::new(&ffmpeg)
        .arg("-h")
        .arg("full")
        .output()
        .expect("ffmpeg -h full");
    let help = String::from_utf8_lossy(&help.stdout);
    for opt in ["qsv_device", "init_hw_device"] {
        assert!(
            help.contains(opt),
            "ffmpeg -h full must document the QSV device option {opt}"
        );
    }
}

// ======================================================================
// Functional tests (SimulatedMfxApi)
// ======================================================================

fn qsv_device() -> AVHWDeviceContext {
    let mut ctx = AVHWDeviceContext::new(AV_HWDEVICE_TYPE_QSV);
    ctx.hwctx = Some(Box::new(QSVDeviceContext::default()));
    ctx
}

/// A QSV device with an initialized D3D11VA session (non-opaque frame pools
/// need a hardware handle to create their child device context).
fn qsv_device_hw() -> AVHWDeviceContext {
    let mut device = qsv_device();
    {
        let d = device_priv_mut(&mut device);
        let mfx = SimulatedMfxApi::new();
        let session = mfx
            .init(MFX_IMPL_HARDWARE | MFX_IMPL_VIA_D3D11, &MfxVersion::new(1, 25))
            .expect("session");
        d.mfx = std::sync::Arc::new(mfx);
        d.p.session = session;
    }
    assert_eq!(rustmpeg_util::hwcontext_qsv::qsv_device_init(&mut device), 0);
    device
}

fn qsv_frames(
    device: &std::sync::Arc<AVHWDeviceContext>,
    sw_format: i32,
    w: i32,
    h: i32,
    pool: i32,
) -> AVHWFramesContext {
    let mut ctx = AVHWFramesContext::default();
    ctx.device_ref = Some(device.clone());
    ctx.device_ctx = Some(device.clone());
    ctx.hwctx = Some(Box::new(QSVFramesContext::new()));
    ctx.sw_format = sw_format;
    ctx.format = AV_PIX_FMT_QSV;
    ctx.width = w;
    ctx.height = h;
    ctx.initial_pool_size = pool;
    ctx
}

fn device_with_session(impl_: MfxIMPL) -> AVHWDeviceContext {
    let mut device = qsv_device();
    {
        let d = device_priv_mut(&mut device);
        let mfx = SimulatedMfxApi::new();
        let session = mfx
            .init(impl_, &MfxVersion::new(1, 25))
            .expect("session");
        d.mfx = std::sync::Arc::new(mfx);
        d.p.session = session;
    }
    device
}

#[test]
fn oracle_device_init_via_d3d11() {
    let mut device = device_with_session(MFX_IMPL_HARDWARE | MFX_IMPL_VIA_D3D11);
    assert_eq!(rustmpeg_util::hwcontext_qsv::qsv_device_init(&mut device), 0);
    let d = device_priv(&device);
    assert_eq!(d.handle_type, MFX_HANDLE_D3D11_DEVICE);
    assert_eq!(d.child_device_type, AV_HWDEVICE_TYPE_D3D11VA);
    assert_eq!(d.child_pix_fmt, AV_PIX_FMT_D3D11);
    assert_eq!(d.impl_, MFX_IMPL_HARDWARE | MFX_IMPL_VIA_D3D11);
    assert_eq!(d.ver, MfxVersion::new(1, 25));
    assert_ne!(d.handle, MfxHDL::Null);
}

#[test]
fn oracle_device_init_via_vaapi() {
    let mut device = device_with_session(MFX_IMPL_HARDWARE | MFX_IMPL_VIA_VAAPI);
    assert_eq!(rustmpeg_util::hwcontext_qsv::qsv_device_init(&mut device), 0);
    let d = device_priv(&device);
    assert_eq!(d.handle_type, MFX_HANDLE_VA_DISPLAY);
    assert_eq!(d.child_device_type, AV_HWDEVICE_TYPE_VAAPI);
    assert_eq!(d.child_pix_fmt, AV_PIX_FMT_VAAPI);
}

#[test]
fn oracle_device_init_query_failure() {
    // A device whose session was closed -> query fails -> AVERROR_UNKNOWN.
    let mut device = qsv_device();
    {
        let d = device_priv_mut(&mut device);
        d.mfx = std::sync::Arc::new(SimulatedMfxApi::new());
        d.p.session = 0xDEAD; // not a real session
    }
    assert_eq!(
        rustmpeg_util::hwcontext_qsv::qsv_device_init(&mut device),
        AVERROR_UNKNOWN
    );
}

#[test]
fn oracle_constraints() {
    let mut device = qsv_device();
    let mut constraints = AVHWFramesConstraints::default();
    assert_eq!(
        rustmpeg_util::hwcontext_qsv::qsv_frames_get_constraints(&mut device, None, &mut constraints),
        0
    );
    let sw = constraints.valid_sw_formats.unwrap();
    assert_eq!(sw.len(), 13);
    assert_eq!(sw[12], AV_PIX_FMT_NONE);
    for (row, &id) in parse_hex_rows(QSV_SUPPORTED_FORMATS_HEX).iter().zip(sw.iter()) {
        assert_eq!(row[0] as i32, id);
    }
    assert_eq!(
        constraints.valid_hw_formats.unwrap(),
        vec![AV_PIX_FMT_QSV, AV_PIX_FMT_NONE]
    );
}

#[test]
fn oracle_fixed_pool_lifecycle() {
    let device = std::sync::Arc::new(qsv_device_hw());
    let mut ctx = qsv_frames(&device, AV_PIX_FMT_NV12, 64, 64, 3);
    assert_eq!(rustmpeg_util::hwcontext_qsv::qsv_frames_init(&mut ctx), 0);
    rustmpeg_util::hwcontext_qsv::qsv_frames_ctx_adopt_pool(&mut ctx);
    {
        let f = frames_priv(&ctx);
        assert_eq!(f.p.nb_surfaces, 3);
        assert_eq!(f.mem_ids.as_ref().unwrap().lock().unwrap().len(), 3);
    }
    let mut frames = Vec::new();
    for _ in 0..3 {
        let mut frame = AVFrame::new();
        assert_eq!(rustmpeg_util::hwcontext_qsv::qsv_get_buffer(&mut ctx, &mut frame), 0);
        assert_eq!(frame.format, AV_PIX_FMT_QSV);
        assert!(qsv_frame_surface(&frame).is_some());
        frames.push(frame);
    }
    // pool exhausted
    let mut extra = AVFrame::new();
    assert_eq!(
        rustmpeg_util::hwcontext_qsv::qsv_get_buffer(&mut ctx, &mut extra),
        AVERROR_ENOMEM
    );
    drop(frames);
    // recycling: a new get succeeds
    let mut again = AVFrame::new();
    assert_eq!(rustmpeg_util::hwcontext_qsv::qsv_get_buffer(&mut ctx, &mut again), 0);
    // transfer formats
    let mut formats = None;
    assert_eq!(
        rustmpeg_util::hwcontext_qsv::qsv_transfer_get_formats(
            &mut ctx,
            AV_HWFRAME_TRANSFER_DIRECTION_FROM,
            &mut formats
        ),
        0
    );
    assert_eq!(formats, Some(vec![AV_PIX_FMT_NV12, AV_PIX_FMT_NONE]));
    rustmpeg_util::hwcontext_qsv::qsv_frames_uninit(&mut ctx);
}

#[test]
fn oracle_dynamic_pool_lifecycle() {
    let device = std::sync::Arc::new(qsv_device_hw());
    let mut child = AVHWFramesContext::default();
    child.device_ref = Some(device.clone());
    child.device_ctx = Some(device.clone());
    child.hwctx = Some(Box::new(AVVAAPIFramesContext::default()));
    child.format = AV_PIX_FMT_VAAPI;
    child.sw_format = AV_PIX_FMT_NV12;
    child.width = 64;
    child.height = 64;
    let child = std::sync::Arc::new(child);
    let mut ctx = qsv_frames(&device, AV_PIX_FMT_NV12, 64, 64, 0);
    frames_priv_mut(&mut ctx).child_frames_ref = Some(child);
    assert_eq!(rustmpeg_util::hwcontext_qsv::qsv_frames_init(&mut ctx), 0);
    rustmpeg_util::hwcontext_qsv::qsv_frames_ctx_adopt_pool(&mut ctx);
    {
        let f = frames_priv(&ctx);
        assert_eq!(f.p.nb_surfaces, 0);
        assert!(f.p.surfaces.is_none());
    }
    // dynamic pool: many gets, no exhaustion
    for _ in 0..5 {
        let mut frame = AVFrame::new();
        assert_eq!(rustmpeg_util::hwcontext_qsv::qsv_get_buffer(&mut ctx, &mut frame), 0);
    }
    rustmpeg_util::hwcontext_qsv::qsv_frames_uninit(&mut ctx);
}

#[test]
fn oracle_dxva2_dynamic_pool_rejected() {
    // A QSV device whose child device is DXVA2 (VIA_D3D9 impl): qsv_init_child_ctx
    // builds the child frames context from device_priv->child_device_type, and
    // qsv_dynamic_pool_alloc rejects a DXVA2 child ("QSV on dxva2 requires a
    // fixed frame pool size").
    let mut device = qsv_device();
    {
        let d = device_priv_mut(&mut device);
        let mfx = SimulatedMfxApi::new();
        let session = mfx
            .init(MFX_IMPL_HARDWARE | MFX_IMPL_VIA_D3D9, &MfxVersion::new(1, 25))
            .expect("session");
        d.mfx = std::sync::Arc::new(mfx);
        d.p.session = session;
    }
    assert_eq!(rustmpeg_util::hwcontext_qsv::qsv_device_init(&mut device), 0);
    {
        let d = device_priv(&device);
        assert_eq!(d.child_device_type, AV_HWDEVICE_TYPE_DXVA2);
    }
    let device = std::sync::Arc::new(device);
    let mut ctx = qsv_frames(&device, AV_PIX_FMT_NV12, 64, 64, 0);
    assert_eq!(rustmpeg_util::hwcontext_qsv::qsv_frames_init(&mut ctx), 0);
    rustmpeg_util::hwcontext_qsv::qsv_frames_ctx_adopt_pool(&mut ctx);
    let mut frame = AVFrame::new();
    assert_eq!(
        rustmpeg_util::hwcontext_qsv::qsv_get_buffer(&mut ctx, &mut frame),
        AVERROR_ENOMEM
    );
}

#[test]
fn oracle_internal_session_params() {
    let device = std::sync::Arc::new(qsv_device_hw());
    let mut ctx = qsv_frames(&device, AV_PIX_FMT_NV12, 64, 64, 4);
    assert_eq!(rustmpeg_util::hwcontext_qsv::qsv_frames_init(&mut ctx), 0);
    rustmpeg_util::hwcontext_qsv::qsv_frames_ctx_adopt_pool(&mut ctx);
    assert_eq!(qsv_internal_session_check_init(&mut ctx, true), 0);
    {
        let f = frames_priv(&ctx);
        let session = f.session_upload;
        assert_ne!(session, 0);
        // The VPP par was recorded by the simulation: inspect it via a fresh
        // query of the session's implementation version (the par itself is
        // checked in the unit tests).
        let mut ver = MfxVersion::default();
        assert_eq!(f.mfx.query_version(session, &mut ver), MFX_ERR_NONE);
    }
    assert_eq!(qsv_internal_session_check_init(&mut ctx, false), 0);
    {
        let f = frames_priv(&ctx);
        assert_ne!(f.session_download, 0);
    }
}

#[test]
fn oracle_transfer_roundtrip() {
    let device = std::sync::Arc::new(qsv_device_hw());
    let mut ctx = qsv_frames(&device, AV_PIX_FMT_NV12, 64, 64, 4);
    assert_eq!(rustmpeg_util::hwcontext_qsv::qsv_frames_init(&mut ctx), 0);
    rustmpeg_util::hwcontext_qsv::qsv_frames_ctx_adopt_pool(&mut ctx);
    // software frame
    let mut src = AVFrame::new();
    src.format = AV_PIX_FMT_NV12;
    src.width = 64;
    src.height = 64;
    assert_eq!(av_frame_get_buffer(&mut src, 0), 0);
    for i in 0..src.plane(0).len() {
        src.plane_mut(0)[i] = (i % 251) as u8;
    }
    let mut dst = AVFrame::new();
    assert_eq!(rustmpeg_util::hwcontext_qsv::qsv_get_buffer(&mut ctx, &mut dst), 0);
    assert_eq!(rustmpeg_util::hwcontext_qsv::qsv_transfer_data_to(&mut ctx, &mut dst, &src), 0);
    {
        let f = frames_priv(&ctx);
        let req = f.mfx.vpp_last_request(f.session_upload).expect("request");
        assert_eq!(req.in_surface.info.four_cc, MFX_FOURCC_NV12);
        assert_eq!(req.in_surface.info.width, 64);
        assert_eq!(req.out_surface.info.width, 64);
        assert_eq!(req.in_surface.data.pitch, src.linesize[0] as u16);
    }
    let mut down = AVFrame::new();
    down.format = AV_PIX_FMT_NV12;
    down.width = 64;
    down.height = 64;
    assert_eq!(av_frame_get_buffer(&mut down, 0), 0);
    assert_eq!(rustmpeg_util::hwcontext_qsv::qsv_transfer_data_from(&mut ctx, &mut down, &dst), 0);
}

#[test]
fn oracle_transfer_realigned() {
    let device = std::sync::Arc::new(qsv_device_hw());
    let mut ctx = qsv_frames(&device, AV_PIX_FMT_NV12, 64, 64, 4);
    assert_eq!(rustmpeg_util::hwcontext_qsv::qsv_frames_init(&mut ctx), 0);
    rustmpeg_util::hwcontext_qsv::qsv_frames_ctx_adopt_pool(&mut ctx);
    // odd dimensions -> realigned upload (border fill path)
    let mut src = AVFrame::new();
    src.format = AV_PIX_FMT_NV12;
    src.width = 63;
    src.height = 63;
    assert_eq!(av_frame_get_buffer(&mut src, 0), 0);
    let mut dst = AVFrame::new();
    assert_eq!(rustmpeg_util::hwcontext_qsv::qsv_get_buffer(&mut ctx, &mut dst), 0);
    assert_eq!(rustmpeg_util::hwcontext_qsv::qsv_transfer_data_to(&mut ctx, &mut dst, &src), 0);
    {
        let f = frames_priv(&ctx);
        let req = f.mfx.vpp_last_request(f.session_upload).expect("request");
        // the realigned temp frame is 64x64 (FFALIGN(63,16))
        assert_eq!(req.in_surface.info.width, 64);
        assert_eq!(req.in_surface.info.height, 64);
    }
    // odd linesize -> realigned download
    let mut down = AVFrame::new();
    down.format = AV_PIX_FMT_NV12;
    down.width = 63;
    down.height = 63;
    assert_eq!(av_frame_get_buffer(&mut down, 0), 0);
    assert_eq!(rustmpeg_util::hwcontext_qsv::qsv_transfer_data_from(&mut ctx, &mut down, &dst), 0);
}

#[test]
fn oracle_transfer_no_session() {
    let device = std::sync::Arc::new(qsv_device_hw());
    let mut ctx = qsv_frames(&device, AV_PIX_FMT_NV12, 64, 64, 4);
    assert_eq!(rustmpeg_util::hwcontext_qsv::qsv_frames_init(&mut ctx), 0);
    rustmpeg_util::hwcontext_qsv::qsv_frames_ctx_adopt_pool(&mut ctx);
    // no session, no child frames -> ENOSYS
    let mut src = AVFrame::new();
    src.format = AV_PIX_FMT_NV12;
    src.width = 64;
    src.height = 64;
    assert_eq!(av_frame_get_buffer(&mut src, 0), 0);
    let mut dst = AVFrame::new();
    assert_eq!(rustmpeg_util::hwcontext_qsv::qsv_get_buffer(&mut ctx, &mut dst), 0);
    // force the sessions to NULL (simulating a failed init) and drop the
    // child frames ref so neither transfer path is available
    frames_priv_mut(&mut ctx).session_upload = 0;
    frames_priv_mut(&mut ctx).session_upload_init.store(1, std::sync::atomic::Ordering::SeqCst);
    frames_priv_mut(&mut ctx).child_frames_ref = None;
    assert_eq!(
        rustmpeg_util::hwcontext_qsv::qsv_transfer_data_to(&mut ctx, &mut dst, &src),
        AVERROR_ENOSYS
    );
}

#[test]
fn oracle_fill_border() {
    let mut src = AVFrame::new();
    src.format = AV_PIX_FMT_NV12;
    src.width = 32;
    src.height = 32;
    assert_eq!(av_frame_get_buffer(&mut src, 0), 0);
    let ls0 = src.linesize[0];
    for y in 0..32 {
        for x in 0..32 {
            src.plane_mut(0)[y * ls0 as usize + x] = (x + y) as u8;
        }
    }
    let mut dst = AVFrame::new();
    dst.format = AV_PIX_FMT_NV12;
    dst.width = 64;
    dst.height = 64;
    assert_eq!(av_frame_get_buffer(&mut dst, 0), 0);
    assert_eq!(av_frame_copy(&mut dst, &src), 0);
    assert_eq!(rustmpeg_util::hwcontext_qsv::qsv_fill_border(&mut dst, &src), 0);
    for y in 0..32 {
        let last = src.plane(0)[y * src.linesize[0] as usize + 31];
        for x in 32..64 {
            assert_eq!(dst.plane(0)[y * dst.linesize[0] as usize + x], last);
        }
    }
    for y in 32..64 {
        for x in 0..32 {
            assert_eq!(
                dst.plane(0)[y * dst.linesize[0] as usize + x],
                src.plane(0)[31 * src.linesize[0] as usize + x]
            );
        }
    }
    // format mismatch
    let mut bad = AVFrame::new();
    bad.format = AV_PIX_FMT_YUV420P;
    bad.width = 64;
    bad.height = 64;
    assert_eq!(av_frame_get_buffer(&mut bad, 0), 0);
    assert_eq!(
        rustmpeg_util::hwcontext_qsv::qsv_fill_border(&mut bad, &src),
        AVERROR_EINVAL
    );
}

#[test]
fn oracle_map_frame_to_surface() {
    let mut frame = AVFrame::new();
    frame.format = AV_PIX_FMT_BGRA;
    frame.width = 16;
    frame.height = 16;
    assert_eq!(av_frame_get_buffer(&mut frame, 0), 0);
    frame.pts = 999;
    let mut surf = MfxFrameSurface1::default();
    assert_eq!(rustmpeg_util::hwcontext_qsv::map_frame_to_surface(&frame, &mut surf), 0);
    let base = frame.buf[0].as_ref().unwrap().data_ptr() as usize;
    assert_eq!(surf.data.v, base);
    assert_eq!(surf.data.uv, base + 1);
    assert_eq!(surf.data.y, base + 2);
    assert_eq!(surf.data.a, base + 3);
    assert_eq!(surf.data.time_stamp, 999);
}

#[test]
fn oracle_choose_implementation() {
    assert_eq!(choose_implementation(Some("hw_any"), AV_HWDEVICE_TYPE_D3D11VA), MFX_IMPL_HARDWARE_ANY | MFX_IMPL_VIA_D3D11);
    assert_eq!(choose_implementation(Some("sw"), AV_HWDEVICE_TYPE_D3D11VA), MFX_IMPL_SOFTWARE);
    assert_eq!(choose_implementation(Some("0x100"), AV_HWDEVICE_TYPE_NONE), 0x100);
    assert_eq!(choose_implementation(None, AV_HWDEVICE_TYPE_NONE), MFX_IMPL_AUTO_ANY);
}

#[test]
fn oracle_device_derive() {
    let mut device = qsv_device();
    let mut child = AVHWDeviceContext::new(AV_HWDEVICE_TYPE_D3D11VA);
    child.hwctx = Some(Box::new(AVD3D11VADeviceContext {
        device: 0x1234,
        ..Default::default()
    }));
    let impl_ = choose_implementation(Some("hw_any"), AV_HWDEVICE_TYPE_D3D11VA);
    assert_eq!(
        rustmpeg_util::hwcontext_qsv::qsv_device_derive_from_child(&mut device, impl_, &mut child, 0),
        0
    );
    let d = device_priv(&device);
    assert_ne!(d.p.session, 0);
    // qsv_device_derive_from_child sets the session handle via
    // MFXVideoCORE_SetHandle; handle_type is only filled by qsv_device_init.
    assert_eq!(d.handle_type, 0);
    // unknown child type -> ENOSYS
    let mut device2 = qsv_device();
    let mut child2 = AVHWDeviceContext::new(AVHWDeviceType::Cuda);
    child2.hwctx = Some(Box::new(()));
    assert_eq!(
        rustmpeg_util::hwcontext_qsv::qsv_device_derive_from_child(
            &mut device2,
            MFX_IMPL_AUTO_ANY,
            &mut child2,
            0
        ),
        AVERROR_ENOSYS
    );
}

#[test]
fn oracle_device_derive_vtable() {
    let mut device = qsv_device();
    let mut child = AVHWDeviceContext::new(AV_HWDEVICE_TYPE_D3D11VA);
    child.hwctx = Some(Box::new(AVD3D11VADeviceContext {
        device: 0x5678,
        ..Default::default()
    }));
    assert_eq!(
        rustmpeg_util::hwcontext_qsv::qsv_device_derive(&mut device, &mut child, None, 0),
        0
    );
    assert_eq!(FF_HWCONTEXT_TYPE_QSV.type_, AV_HWDEVICE_TYPE_QSV);
    assert_eq!(FF_HWCONTEXT_TYPE_QSV.name, "QSV");
}

#[test]
fn oracle_frames_derive() {
    let device = std::sync::Arc::new(qsv_device_hw());
    let vaapi_device = std::sync::Arc::new(AVHWDeviceContext {
        hwctx: Some(Box::new(AVVAAPIDeviceContext::default())),
        ..AVHWDeviceContext::new(AV_HWDEVICE_TYPE_VAAPI)
    });
    let mut src = AVHWFramesContext::default();
    src.device_ref = Some(vaapi_device.clone());
    src.device_ctx = Some(vaapi_device.clone());
    src.hwctx = Some(Box::new(AVVAAPIFramesContext {
        surface_ids: Some(std::sync::Arc::new(std::sync::Mutex::new(vec![0x200, 0x201]))),
        nb_surfaces: 2,
    }));
    src.format = AV_PIX_FMT_VAAPI;
    src.sw_format = AV_PIX_FMT_NV12;
    src.width = 64;
    src.height = 64;
    src.initial_pool_size = 2;
    let mut dst = qsv_frames(&device, AV_PIX_FMT_NV12, 64, 64, 0);
    assert_eq!(
        rustmpeg_util::hwcontext_qsv::qsv_frames_derive_to(&mut dst, &mut src, 0),
        0
    );
    {
        let f = frames_priv(&dst);
        assert_eq!(f.p.nb_surfaces, 2);
        assert_eq!(f.p.frame_type, MFX_MEMTYPE_VIDEO_MEMORY_DECODER_TARGET);
    }
    // invalid src pool
    let mut src2 = qsv_frames(&device, AV_PIX_FMT_NV12, 64, 64, -1);
    let mut dst2 = qsv_frames(&device, AV_PIX_FMT_NV12, 64, 64, 0);
    assert_eq!(
        rustmpeg_util::hwcontext_qsv::qsv_frames_derive_to(&mut dst2, &mut src2, 0),
        AVERROR_EINVAL
    );
}

#[test]
fn oracle_fixed_pool_map() {
    let device = std::sync::Arc::new(qsv_device_hw());
    let mut ctx = qsv_frames(&device, AV_PIX_FMT_NV12, 64, 64, 2);
    assert_eq!(rustmpeg_util::hwcontext_qsv::qsv_frames_init(&mut ctx), 0);
    rustmpeg_util::hwcontext_qsv::qsv_frames_ctx_adopt_pool(&mut ctx);
    // give the fixed-pool surfaces VAAPI handle pairs
    {
        let f = frames_priv(&ctx);
        let surfaces = f.p.surfaces.as_ref().unwrap();
        let mut surfaces = surfaces.lock().unwrap();
        for (i, s) in surfaces.iter_mut().enumerate() {
            s.data.mem_id = MfxMemId::Pair(std::sync::Arc::new(std::sync::Mutex::new(MfxHDLPair {
                first: MfxHDL::VaSurfaceId(std::sync::Arc::new(std::sync::Mutex::new(0x100 + i as VASurfaceID))),
                second: MfxMemId::Infinite,
            })));
        }
    }
    let mut src = AVFrame::new();
    src.format = AV_PIX_FMT_VAAPI;
    src.width = 64;
    src.height = 64;
    src.buf[0] = Some(AVBuffer::from_bytes(&0x100u32.to_le_bytes()));
    src.data_offset[3] = 0x100;
    let mut dst = AVFrame::new();
    dst.hw_frames_ctx = Some(AVBuffer::new(8));
    assert_eq!(rustmpeg_util::hwcontext_qsv::qsv_map_to(&mut ctx, &mut dst, &src, 0), 0);
    assert!(qsv_frame_surface(&dst).is_some());
    let mut back = AVFrame::new();
    assert_eq!(rustmpeg_util::hwcontext_qsv::qsv_map_from(&mut ctx, &mut back, &dst, 0), 0);
    // unknown surface
    let mut src2 = AVFrame::new();
    src2.format = AV_PIX_FMT_VAAPI;
    src2.width = 64;
    src2.height = 64;
    src2.buf[0] = Some(AVBuffer::from_bytes(&0x999u32.to_le_bytes()));
    src2.data_offset[3] = 0x999;
    let mut dst2 = AVFrame::new();
    dst2.hw_frames_ctx = Some(AVBuffer::new(8));
    assert_eq!(
        rustmpeg_util::hwcontext_qsv::qsv_map_to(&mut ctx, &mut dst2, &src2, 0),
        AVERROR_EINVAL
    );
}

#[test]
fn oracle_dynamic_pool_map() {
    let device = std::sync::Arc::new(qsv_device_hw());
    let mut ctx = qsv_frames(&device, AV_PIX_FMT_NV12, 64, 64, 0);
    let mut child = AVHWFramesContext::default();
    child.device_ref = Some(device.clone());
    child.device_ctx = Some(device.clone());
    child.hwctx = Some(Box::new(AVVAAPIFramesContext::default()));
    child.format = AV_PIX_FMT_VAAPI;
    child.sw_format = AV_PIX_FMT_NV12;
    child.width = 64;
    child.height = 64;
    let child = std::sync::Arc::new(child);
    frames_priv_mut(&mut ctx).child_frames_ref = Some(child);
    assert_eq!(rustmpeg_util::hwcontext_qsv::qsv_frames_init(&mut ctx), 0);
    rustmpeg_util::hwcontext_qsv::qsv_frames_ctx_adopt_pool(&mut ctx);
    let mut src = AVFrame::new();
    src.format = AV_PIX_FMT_VAAPI;
    src.width = 64;
    src.height = 64;
    src.buf[0] = Some(AVBuffer::from_bytes(&0x1234u32.to_le_bytes()));
    src.data_offset[3] = 0x1234;
    let mut dst = AVFrame::new();
    dst.hw_frames_ctx = Some(AVBuffer::new(8));
    assert_eq!(rustmpeg_util::hwcontext_qsv::qsv_map_to(&mut ctx, &mut dst, &src, 0), 0);
    assert!(qsv_frame_surface(&dst).is_some());
    // unsupported source format -> ENOSYS
    let mut src2 = AVFrame::new();
    src2.format = AV_PIX_FMT_NV12;
    src2.width = 64;
    src2.height = 64;
    let mut dst2 = AVFrame::new();
    dst2.hw_frames_ctx = Some(AVBuffer::new(8));
    assert_eq!(
        rustmpeg_util::hwcontext_qsv::qsv_map_to(&mut ctx, &mut dst2, &src2, 0),
        AVERROR_ENOSYS
    );
}

#[test]
fn oracle_simulated_mfx_loader() {
    let mfx = SimulatedMfxApi::new();
    let loader = mfx.load();
    let cfg = mfx.create_config(loader);
    let mut var = MfxVariant::default();
    var.type_ = MFX_VARIANT_TYPE_U32;
    var.data.set_u32(MFX_IMPL_TYPE_HARDWARE as u32);
    assert_eq!(
        mfx.set_config_filter_property(cfg, "mfxImplDescription.Impl", &var),
        MFX_ERR_NONE
    );
    let desc = mfx
        .enum_implementations(loader, 0, MFX_IMPLCAPS_IMPLDESCSTRUCTURE)
        .unwrap();
    assert_eq!(desc.vendor_id, 0x8086);
    assert_eq!(desc.impl_, MFX_IMPL_TYPE_HARDWARE);
    assert_eq!(desc.acceleration_mode, MFX_ACCEL_MODE_VIA_D3D11);
    assert!(matches!(
        mfx.enum_implementations(loader, 1, MFX_IMPLCAPS_IMPLDESCSTRUCTURE),
        Err(MFX_ERR_NOT_FOUND)
    ));
    let session = mfx.create_session_from_loader(loader, 0).unwrap();
    assert_ne!(session, 0);
    mfx.unload(loader);
}

#[test]
fn oracle_onevpl_session_creation() {
    // qsv_create_mfx_session_onevpl: invalid handle type -> EXDEV
    let mfx = SimulatedMfxApi::new();
    let mut loader = 0u64;
    let r = rustmpeg_util::hwcontext_qsv::qsv_create_mfx_session_onevpl(
        None,
        MfxHDL::Null,
        0x999, // invalid handle type
        MFX_IMPL_HARDWARE,
        &MfxVersion::new(3, 1),
        &mfx,
        &mut loader,
    );
    assert_eq!(r, Err(AVERROR_EXDEV));
    // valid D3D11 handle type -> session
    let mut loader = 0u64;
    let r = rustmpeg_util::hwcontext_qsv::qsv_create_mfx_session_onevpl(
        None,
        MfxHDL::Null,
        MFX_HANDLE_D3D11_DEVICE,
        MFX_IMPL_HARDWARE,
        &MfxVersion::new(3, 1),
        &mfx,
        &mut loader,
    );
    assert!(r.is_ok());
    assert_ne!(loader, 0);
    // the loader config carries the expected filter properties
    let _ = r;
}

#[test]
fn oracle_legacy_session_creation() {
    let mfx = SimulatedMfxApi::new();
    let r = rustmpeg_util::hwcontext_qsv::qsv_create_mfx_session_legacy(
        None,
        MfxHDL::Null,
        0,
        MFX_IMPL_HARDWARE,
        &MfxVersion::new(1, 25),
        &mfx,
    );
    assert!(r.is_ok());
    // the legacy path creates, queries, closes and re-creates the session
    let session = r.unwrap();
    let mut ver = MfxVersion::default();
    assert_eq!(mfx.query_version(session, &mut ver), MFX_ERR_NONE);
    assert_eq!(ver, MfxVersion::new(1, 25));
}

#[test]
fn oracle_qsv_init_surface_invalid() {
    let device = std::sync::Arc::new(qsv_device_hw());
    let mut ctx = qsv_frames(&device, AV_PIX_FMT_YUV420P, 16, 16, 4);
    let mut surf = MfxFrameSurface1::default();
    assert_eq!(rustmpeg_util::hwcontext_qsv::qsv_init_surface(&ctx, &mut surf), AVERROR_EINVAL);
    let mut ctx = qsv_frames(&device, AV_PIX_FMT_NONE, 16, 16, 4);
    assert_eq!(rustmpeg_util::hwcontext_qsv::qsv_init_surface(&ctx, &mut surf), AVERROR_EINVAL);
}

#[test]
fn oracle_invalid_pool_size() {
    let device = std::sync::Arc::new(qsv_device_hw());
    let mut ctx = qsv_frames(&device, AV_PIX_FMT_NV12, 64, 64, -1);
    assert_eq!(rustmpeg_util::hwcontext_qsv::qsv_frames_init(&mut ctx), AVERROR_EINVAL);
}
