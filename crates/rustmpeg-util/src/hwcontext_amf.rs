//! `libavutil/hwcontext_amf.c` + `hwcontext_amf.h` +
//! `hwcontext_amf_internal.h` (FFmpeg release/9.1, upstream
//! `6f15ff604593a812df10eb506960fe870557fc76`): the AMD Advanced Media
//! Framework (AMF) hardware device backend.
//!
//! # What is ported
//!
//! Every function of the C translation unit, in source order, with the same
//! control flow, error codes and log messages:
//!
//! | C | Rust |
//! |---|------|
//! | `amf_lock_default()` / `amf_unlock_default()` | [`amf_lock_default`] / [`amf_unlock_default`] |
//! | `AMFTraceWriter_Write()` / `AMFTraceWriter_Flush()` | [`AmfTraceWriterImpl`] |
//! | `amf_writer_alloc()` / `amf_writer_free()` | [`amf_writer_alloc`] / [`amf_writer_free`] |
//! | `av_av_to_amf_format()` | [`av_av_to_amf_format`] |
//! | `av_amf_to_av_format()` | [`av_amf_to_av_format`] |
//! | `av_amf_get_color_profile()` | [`av_amf_get_color_profile`] |
//! | `av_amf_display_mastering_meta_to_hdrmeta()` | [`av_amf_display_mastering_meta_to_hdrmeta`] |
//! | `av_amf_light_metadata_to_hdrmeta()` | [`av_amf_light_metadata_to_hdrmeta`] |
//! | `av_amf_extract_hdr_metadata()` | [`av_amf_extract_hdr_metadata`] |
//! | `av_amf_attach_hdr_metadata()` | [`av_amf_attach_hdr_metadata`] |
//! | `amf_frames_get_constraints()` | [`amf_frames_get_constraints`] |
//! | `amf_dummy_free()` | [`amf_dummy_free`] |
//! | `amf_pool_alloc()` | [`amf_pool_alloc`] |
//! | `amf_frames_init()` | [`amf_frames_init`] |
//! | `amf_get_buffer()` | [`amf_get_buffer`] |
//! | `amf_transfer_get_formats()` | [`amf_transfer_get_formats`] |
//! | `amf_free_amfsurface()` | [`AmfSurfaceOwner`] (`Drop`) |
//! | `amf_transfer_data_to()` | [`amf_transfer_data_to`] |
//! | `amf_transfer_data_from()` | [`amf_transfer_data_from`] |
//! | `amf_device_uninit()` | [`amf_device_uninit`] |
//! | `av_amf_get_memory_type()` | [`av_amf_get_memory_type`] |
//! | `amf_device_init()` | [`amf_device_init`] |
//! | `amf_load_library()` | [`amf_load_library`] |
//! | `amf_device_create()` | [`amf_device_create`] |
//! | `amf_init_from_dxva2_device()` | [`amf_init_from_dxva2_device`] |
//! | `amf_init_from_d3d11_device()` | [`amf_init_from_d3d11_device`] |
//! | `amf_init_from_d3d12_device()` | [`amf_init_from_d3d12_device`] |
//! | `amf_device_derive()` | [`amf_device_derive`] |
//! | `amf_unmap_frame()` | [`amf_unmap_frame`] |
//! | `amf_map_frame()` | [`amf_map_frame`] |
//! | `ff_hwcontext_type_amf` | [`ff_hwcontext_type_amf`] |
//!
//! # AMF SDK provenance
//!
//! The AMF API types and constants come from the AMF SDK v1.5.3 headers
//! (`GPUOpen-LibrariesAndSDKs/AMF` tag `v1.5.3`, the version FFmpeg 9.1
//! requires): `amf/public/include/core/{Platform,Result,Data,Plane,Surface,
//! Context,Factory,Trace,Debug,PropertyStorage,Version}.h` and
//! `amf/public/include/components/ColorSpace.h`.  The enum values are
//! reproduced exactly (see the constant tables below); the oracle tests pin
//! them as hex fixtures.
//!
//! # Safe-Rust model (`#![forbid(unsafe_code)]`)
//!
//! The C file talks to the AMF runtime through COM-like vtables
//! (`AMF_IFACE_CALL(obj, Func, ...)` = `obj->pVtbl->Func(obj, ...)`) and
//! `dlopen`/`dlsym`.  Safe Rust models both:
//!
//! 1. **Interfaces are traits.**  Every AMF interface FFmpeg calls is a Rust
//!    trait with `Send + Sync` supertraits, held as `Arc<dyn Trait>`
//!    (the same seam the `hwcontext_dxva2` / `hwcontext_d3d11va` ports use
//!    for Direct3D).  Out-parameters are `&mut`; interface double-pointers
//!    are `&mut Option<Arc<dyn …>>`.  The embedding application (or the
//!    oracle tests) provides the implementation; no real `amfrt64.dll` is
//!    linked.
//! 2. **`QueryInterface`.**  C writes the derived interface through a
//!    `void **`; the port uses the [`AmfInterfaceRef`] enum out-parameter
//!    (`Context1` / `Context2` / `Surface1`).  A successful
//!    `QueryInterface` returning the wrong variant is a C type-confusion UB;
//!    the port panics (documented).
//! 3. **Plane data.**  C `AMFPlane::GetNative()` returns a `void *` into the
//!    surface memory.  The port exposes each plane as
//!    `Arc<Mutex<Vec<u8>>>` (the same model as the dxva2 backend's
//!    `D3DLOCKED_RECT.pBits`); the transfer functions lock the plane and
//!    copy rows through [`image_copy_plane`].
//! 4. **Surface ownership.**  C `amf_transfer_data_to()` stores the surface
//!    pointer in `dst->data[0]` and an owning `AVBufferRef` (free callback
//!    `amf_free_amfsurface` → `Release`) in `dst->buf[1]`.  The port carries
//!    the owning [`AmfSurfaceOwner`] (an `Arc<dyn AmfSurface>` whose `Drop`
//!    calls `Release`) in `AVFrame.opaque`; `data[0]`/`buf[1]` are not
//!    representable.  **Limit:** AMF frames must not use `opaque` for user
//!    data (the vdpau backend's deviation 3).
//! 5. **`hw_frames_ctx` identity.**  C compares
//!    `dst->hw_frames_ctx->data != (uint8_t *)ctx` (pointer identity).  The
//!    port compares the process-unique `u64` id stored in the frame's
//!    `hw_frames_ctx` buffer (the `hwcontext_d3d11va` convention):
//!    [`amf_frame_matches_ctx`].
//! 6. **Dynamic loading.**  `dlopen(AMF_DLL_NAMEA)` +
//!    `dlsym(..., "AMFInit")` + `dlsym(..., "AMFQueryVersion")` are modelled
//!    by a process-wide hook ([`set_amf_loader`], default: a failed
//!    `dlopen`); `dlclose` by the symmetric [`set_amf_unloader`].  The
//!    `version_fun` / `init_fun` calls stay in the port, so the C failure
//!    paths and log messages are bit-exact.
//! 7. **`AMF_ASSIGN_PROPERTY_INT64`.**  The C macro builds an
//!    `AMFVariantStruct` and calls `SetProperty`; the port exposes
//!    [`AmfContext::set_property_int64`] (the property name is a Rust
//!    `&str`; C uses a `wchar_t` literal).
//! 8. **Log context.**  `av_log(ctx, ...)` is emitted as `av_log(None, ...)`:
//!    the hwdevice/hwframe AVClasses are not wired into the log system (the
//!    vdpau/drm convention).  Message text, level and order are preserved.
//! 9. **`av_image_copy2` / `av_image_copy`** are private helpers ported from
//!    `imgutils.c` / `imgutils.h` (the crate's `imgutils` module does not
//!    export them): [`image_copy_plane`] + [`image_copy_planes`].
//! 10. **`av_hwdevice_get_type_name`** is ported locally (the generic
//!     `hwcontext.c` is not a dependency of this self-contained backend).
//!
//! # Documented deviations / limits
//!
//! * **`amf_device_uninit` lock cleanup is dead code upstream.**  C compares
//!   `amf_ctx->lock_ctx` (a data pointer) with `amf_lock_default` (a
//!   *function* pointer) — never true in practice, so the mutex is never
//!   destroyed and `lock`/`unlock` are never cleared.  The port reproduces
//!   the raw-address comparison literally (see [`amf_device_uninit`]).
//! * **`av_amf_attach_hdr_metadata` min_luminance quirk.**  C sets
//!   `mastering->min_luminance = av_make_q(hdrmeta->maxMasteringLuminance,
//!   luma_den)` — it uses *max*MasteringLuminance for both fields (upstream
//!   bug, preserved).
//! * **`amf_transfer_data_from` log quirk.**  C logs
//!   `"Convert(amf::AMF_MEMORY_HOST) failed with error %d\n"` with
//!   `AVERROR_UNKNOWN` (not the AMF result) — preserved.
//! * **`av_amf_extract_hdr_metadata` short side data.**  C casts
//!   `sidedata->data` to the metadata struct without a size check (UB on a
//!   short buffer); the port's `from_bytes` returns `None` and treats the
//!   entry as absent.
//! * **Double→integer casts.**  C `(amf_uint16)(double)` / `(amf_uint32)
//!   (double)` out-of-range/NaN behaviour is UB; the port reproduces the
//!   x86-64 `cvttsd2si` + truncation sequence ([`c_cast_f64_u16`] /
//!   [`c_cast_f64_u32`]), which is what the C build emits.
//! * **Mapping is a snapshot.**  C `amf_map_frame` points the destination
//!   planes into the surface memory (zero-copy).  The port materialises a
//!   concatenated image in `dst.buf[0]` (the crate's single-allocation video
//!   model) and keeps the live plane handles in the mapping descriptor;
//!   [`amf_mapping_write_back`] copies a writable mapping back (the DRM
//!   backend's model).  Raw `amf_map_frame` users must call it themselves.
//! * **`av_assert0`** aborts upstream; the port panics (the C contract
//!   violations it guards are unreachable with a well-formed AMF runtime).
//! * **`sizeof(AMFSurface)`** is one vtable pointer; the pool size is
//!   [`AMF_SURFACE_SIZE`] (`size_of::<usize>()`).
//! * **`HWContextType` sizes** are `size_of` of the Rust structs (they hold
//!   `Arc`/`Option` fields), not the C ABI sizes.
//! * **`CONFIG_D3D11VA` / `CONFIG_D3D12VA` / `CONFIG_DXVA2`** are `true`
//!   (the Windows oracle build enables all three; the `supported_formats`
//!   table and the derive switch include the D3D entries).
//! * **Child-device derive.**  The C `amf_device_derive` casts
//!   `child_device_ctx->hwctx` to the DXVA2/D3D11VA/D3D12VA backend's
//!   context.  The port cannot depend on those translation units, so the
//!   child context is an [`AmfChildDevice`] trait object wrapped in
//!   [`AmfChildDeviceBox`] (stored in the child's `hwctx`); the
//!   `device_derive` vtable signature is the port-specific
//!   `fn(&mut AVHWDeviceContext, &mut AVHWDeviceContext, …)` and the child
//!   downcast is checked (C would type-confuse).

#![allow(non_upper_case_globals)] // the C symbol names are part of the API

use std::any::Any;
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicU64, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

use crate::buffer::{
    av_buffer_create, av_buffer_pool_get, av_buffer_pool_init2, AVBufferPool, AVBufferPoolAlloc2,
    AVBufferRef, AV_BUFFER_FLAG_READONLY,
};
use crate::error::{averror, AVERROR_UNKNOWN};
use crate::frame::{
    av_frame_alloc, av_frame_copy_props, av_frame_get_side_data, av_frame_ref, frame_side_data,
    AVBuffer, AVFrame, AVOpaque, AV_NUM_DATA_POINTERS,
};
use crate::imgutils::{av_image_get_linesize, ceil_rshift};
use crate::log::{
    av_log, av_log_get_level, AV_LOG_DEBUG, AV_LOG_ERROR, AV_LOG_FATAL, AV_LOG_INFO, AV_LOG_PANIC,
    AV_LOG_QUIET, AV_LOG_TRACE, AV_LOG_VERBOSE, AV_LOG_WARNING,
};
use crate::mastering_display_metadata::{
    av_content_light_metadata_create_side_data, av_mastering_display_metadata_create_side_data,
    AVContentLightMetadata, AVMasteringDisplayMetadata,
};
use crate::mem::{av_mallocz, av_max_alloc_get, av_size_mult};
use crate::opt::{AVClass, AVDictionary};
use crate::pixfmt::{av_pix_fmt_name, AV_PIX_FMT_NONE};
use crate::rational::AVRational;

// ======================================================================
// Error codes (AVERROR(errno); POSIX values, see ctx_core_abi.md)
// ======================================================================

/// `AVERROR(ENOMEM)`.
pub const AVERROR_ENOMEM: i32 = averror(12);
/// `AVERROR(EINVAL)`.
pub const AVERROR_EINVAL: i32 = averror(22);
/// `AVERROR(ENODEV)`.
pub const AVERROR_ENODEV: i32 = averror(19);
/// `AVERROR(ENOSYS)`.
pub const AVERROR_ENOSYS: i32 = averror(38);
/// `AVERROR(ENODATA)` (Linux/MSYS2 errno 61; the C build's value).
pub const AVERROR_ENODATA: i32 = averror(61);
/// `AVERROR_EXTERNAL` = `FFERRTAG('E','X','T','E')`.
pub const AVERROR_EXTERNAL: i32 = crate::error::fferrtag(b'E', b'X', b'T', b'E');

// ======================================================================
// config.h — the Windows oracle build (Gyan 9.1 full) enables all three
// D3D backends, so the #if CONFIG_* blocks are compiled in.
// ======================================================================

/// `CONFIG_D3D11VA` (oracle build: enabled).
pub const CONFIG_D3D11VA: bool = true;
/// `CONFIG_D3D12VA` (oracle build: enabled).
pub const CONFIG_D3D12VA: bool = true;
/// `CONFIG_DXVA2` (oracle build: enabled).
pub const CONFIG_DXVA2: bool = true;

// ======================================================================
// pixfmt.h — the pixel formats this backend references.  The crate's
// pixfmt module exports only a subset as named constants; these are the
// exact upstream enum values (cross-checked by the oracle tests against
// av_pix_fmt_from_name / ffmpeg -pix_fmts).
// ======================================================================

/// `AV_PIX_FMT_AMF_SURFACE` (249): AMF hardware surface.
pub const AV_PIX_FMT_AMF_SURFACE: i32 = 249;
/// `AV_PIX_FMT_D3D11` (171).
pub const AV_PIX_FMT_D3D11: i32 = 171;
/// `AV_PIX_FMT_D3D12` (227).
pub const AV_PIX_FMT_D3D12: i32 = 227;
/// `AV_PIX_FMT_DXVA2_VLD` (51).
pub const AV_PIX_FMT_DXVA2_VLD: i32 = 51;
/// `AV_PIX_FMT_BGR0` (121).
pub const AV_PIX_FMT_BGR0: i32 = 121;
/// `AV_PIX_FMT_RGB0` (119).
pub const AV_PIX_FMT_RGB0: i32 = 119;
/// `AV_PIX_FMT_BGRA` (28).
pub const AV_PIX_FMT_BGRA: i32 = 28;
/// `AV_PIX_FMT_ARGB` (25).
pub const AV_PIX_FMT_ARGB: i32 = 25;
/// `AV_PIX_FMT_RGBA` (26).
pub const AV_PIX_FMT_RGBA: i32 = 26;
/// `AV_PIX_FMT_GRAY8` (8).
pub const AV_PIX_FMT_GRAY8: i32 = 8;
/// `AV_PIX_FMT_YUV420P` (0).
pub const AV_PIX_FMT_YUV420P: i32 = 0;
/// `AV_PIX_FMT_YUYV422` (1).
pub const AV_PIX_FMT_YUYV422: i32 = 1;
/// `AV_PIX_FMT_NV12` (23).
pub const AV_PIX_FMT_NV12: i32 = 23;
/// `AV_PIX_FMT_P010` = `AV_PIX_FMT_P010LE` (158).
pub const AV_PIX_FMT_P010: i32 = 158;
/// `AV_PIX_FMT_X2BGR10` = `AV_PIX_FMT_X2BGR10LE` (195).
pub const AV_PIX_FMT_X2BGR10: i32 = 195;
/// `AV_PIX_FMT_RGBAF16` = `AV_PIX_FMT_RGBAF16LE` (207).
pub const AV_PIX_FMT_RGBAF16: i32 = 207;

// ======================================================================
// pixfmt.h — colour range / colour space enum values used by
// av_amf_get_color_profile (AVColorRange / AVColorSpace).
// ======================================================================

/// `AVCOL_RANGE_JPEG` (2): full range.
pub const AVCOL_RANGE_JPEG: i32 = 2;
/// `AVCOL_SPC_BT709` (1).
pub const AVCOL_SPC_BT709: i32 = 1;
/// `AVCOL_SPC_SMPTE170M` (6).
pub const AVCOL_SPC_SMPTE170M: i32 = 6;
/// `AVCOL_SPC_BT2020_NCL` (9).
pub const AVCOL_SPC_BT2020_NCL: i32 = 9;
/// `AVCOL_SPC_BT2020_CL` (10).
pub const AVCOL_SPC_BT2020_CL: i32 = 10;

// ======================================================================
// AMF SDK basic types (amf/public/include/core/Platform.h)
// ======================================================================

/// `typedef enum AMF_RESULT AMF_RESULT` (C enum, used as `int`).
pub type AmfResult = i32;
/// `typedef int64_t amf_int64`.
pub type AmfInt64 = i64;
/// `typedef uint64_t amf_uint64`.
pub type AmfUint64 = u64;
/// `typedef uint32_t amf_uint32`.
pub type AmfUint32 = u32;
/// `typedef uint16_t amf_uint16`.
pub type AmfUint16 = u16;
/// `typedef uint8_t amf_uint8` / `amf_bool` (C).
pub type AmfBool = u8;
/// `typedef size_t amf_size`.
pub type AmfSize = usize;
/// `typedef long amf_long` (32-bit on Windows/LLP64, 64-bit on LP64).
pub type AmfLong = core::ffi::c_long;
/// `typedef amf_uint32 amf_flags`.
pub type AmfFlags = u32;

/// `true` (C `amf_bool`).
pub const AMF_TRUE: AmfBool = 1;
/// `false` (C `amf_bool`).
pub const AMF_FALSE: AmfBool = 0;

/// `AMF_SECOND` (10000000L, 1 second in 100 nanoseconds).
pub const AMF_SECOND: i64 = 10000000;
/// `AMF_SURFACE_MAX_PLANES` (4).
pub const AMF_SURFACE_MAX_PLANES: usize = 4;

// ----------------------------------------------------------------------
// AMF/core/Result.h — AMF_RESULT (sequential from 0)
// ----------------------------------------------------------------------

/// `AMF_OK` (0).
pub const AMF_OK: AmfResult = 0;
/// `AMF_FAIL` (1).
pub const AMF_FAIL: AmfResult = 1;
/// `AMF_UNEXPECTED` (2).
pub const AMF_UNEXPECTED: AmfResult = 2;
/// `AMF_ACCESS_DENIED` (3).
pub const AMF_ACCESS_DENIED: AmfResult = 3;
/// `AMF_INVALID_ARG` (4).
pub const AMF_INVALID_ARG: AmfResult = 4;
/// `AMF_OUT_OF_RANGE` (5).
pub const AMF_OUT_OF_RANGE: AmfResult = 5;
/// `AMF_OUT_OF_MEMORY` (6).
pub const AMF_OUT_OF_MEMORY: AmfResult = 6;
/// `AMF_INVALID_POINTER` (7).
pub const AMF_INVALID_POINTER: AmfResult = 7;
/// `AMF_NO_INTERFACE` (8).
pub const AMF_NO_INTERFACE: AmfResult = 8;
/// `AMF_NOT_IMPLEMENTED` (9).
pub const AMF_NOT_IMPLEMENTED: AmfResult = 9;
/// `AMF_NOT_SUPPORTED` (10).
pub const AMF_NOT_SUPPORTED: AmfResult = 10;
/// `AMF_NOT_FOUND` (11).
pub const AMF_NOT_FOUND: AmfResult = 11;
/// `AMF_ALREADY_INITIALIZED` (12).
pub const AMF_ALREADY_INITIALIZED: AmfResult = 12;
/// `AMF_NOT_INITIALIZED` (13).
pub const AMF_NOT_INITIALIZED: AmfResult = 13;
/// `AMF_INVALID_FORMAT` (14).
pub const AMF_INVALID_FORMAT: AmfResult = 14;
/// `AMF_WRONG_STATE` (15).
pub const AMF_WRONG_STATE: AmfResult = 15;
/// `AMF_FILE_NOT_OPEN` (16).
pub const AMF_FILE_NOT_OPEN: AmfResult = 16;
/// `AMF_NO_DEVICE` (17).
pub const AMF_NO_DEVICE: AmfResult = 17;
/// `AMF_DIRECTX_FAILED` (18).
pub const AMF_DIRECTX_FAILED: AmfResult = 18;
/// `AMF_OPENCL_FAILED` (19).
pub const AMF_OPENCL_FAILED: AmfResult = 19;
/// `AMF_GLX_FAILED` (20).
pub const AMF_GLX_FAILED: AmfResult = 20;
/// `AMF_XV_FAILED` (21).
pub const AMF_XV_FAILED: AmfResult = 21;
/// `AMF_ALSA_FAILED` (22).
pub const AMF_ALSA_FAILED: AmfResult = 22;
/// `AMF_EOF` (23).
pub const AMF_EOF: AmfResult = 23;
/// `AMF_REPEAT` (24).
pub const AMF_REPEAT: AmfResult = 24;
/// `AMF_INPUT_FULL` (25).
pub const AMF_INPUT_FULL: AmfResult = 25;
/// `AMF_RESOLUTION_CHANGED` (26).
pub const AMF_RESOLUTION_CHANGED: AmfResult = 26;
/// `AMF_RESOLUTION_UPDATED` (27).
pub const AMF_RESOLUTION_UPDATED: AmfResult = 27;
/// `AMF_INVALID_DATA_TYPE` (28).
pub const AMF_INVALID_DATA_TYPE: AmfResult = 28;
/// `AMF_INVALID_RESOLUTION` (29).
pub const AMF_INVALID_RESOLUTION: AmfResult = 29;
/// `AMF_CODEC_NOT_SUPPORTED` (30).
pub const AMF_CODEC_NOT_SUPPORTED: AmfResult = 30;
/// `AMF_SURFACE_FORMAT_NOT_SUPPORTED` (31).
pub const AMF_SURFACE_FORMAT_NOT_SUPPORTED: AmfResult = 31;
/// `AMF_SURFACE_MUST_BE_SHARED` (32).
pub const AMF_SURFACE_MUST_BE_SHARED: AmfResult = 32;
/// `AMF_DECODER_NOT_PRESENT` (33).
pub const AMF_DECODER_NOT_PRESENT: AmfResult = 33;
/// `AMF_DECODER_SURFACE_ALLOCATION_FAILED` (34).
pub const AMF_DECODER_SURFACE_ALLOCATION_FAILED: AmfResult = 34;
/// `AMF_DECODER_NO_FREE_SURFACES` (35).
pub const AMF_DECODER_NO_FREE_SURFACES: AmfResult = 35;
/// `AMF_ENCODER_NOT_PRESENT` (36).
pub const AMF_ENCODER_NOT_PRESENT: AmfResult = 36;
/// `AMF_DEM_ERROR` (37).
pub const AMF_DEM_ERROR: AmfResult = 37;
/// `AMF_DEM_PROPERTY_READONLY` (38).
pub const AMF_DEM_PROPERTY_READONLY: AmfResult = 38;
/// `AMF_DEM_REMOTE_DISPLAY_CREATE_FAILED` (39).
pub const AMF_DEM_REMOTE_DISPLAY_CREATE_FAILED: AmfResult = 39;
/// `AMF_DEM_START_ENCODING_FAILED` (40).
pub const AMF_DEM_START_ENCODING_FAILED: AmfResult = 40;
/// `AMF_DEM_QUERY_OUTPUT_FAILED` (41).
pub const AMF_DEM_QUERY_OUTPUT_FAILED: AmfResult = 41;
/// `AMF_TAN_CLIPPING_WAS_REQUIRED` (42).
pub const AMF_TAN_CLIPPING_WAS_REQUIRED: AmfResult = 42;
/// `AMF_TAN_UNSUPPORTED_VERSION` (43).
pub const AMF_TAN_UNSUPPORTED_VERSION: AmfResult = 43;
/// `AMF_NEED_MORE_INPUT` (44).
pub const AMF_NEED_MORE_INPUT: AmfResult = 44;
/// `AMF_VULKAN_FAILED` (45).
pub const AMF_VULKAN_FAILED: AmfResult = 45;

// ----------------------------------------------------------------------
// AMF/core/Data.h — AMF_MEMORY_TYPE / AMF_DX_VERSION / AMF_MEMORY_CPU_ACCESS
// ----------------------------------------------------------------------

/// `enum AMF_MEMORY_TYPE` (C enum, used as `int`).
pub type AmfMemoryType = i32;
/// `AMF_MEMORY_UNKNOWN` (0).
pub const AMF_MEMORY_UNKNOWN: AmfMemoryType = 0;
/// `AMF_MEMORY_HOST` (1).
pub const AMF_MEMORY_HOST: AmfMemoryType = 1;
/// `AMF_MEMORY_DX9` (2).
pub const AMF_MEMORY_DX9: AmfMemoryType = 2;
/// `AMF_MEMORY_DX11` (3).
pub const AMF_MEMORY_DX11: AmfMemoryType = 3;
/// `AMF_MEMORY_OPENCL` (4).
pub const AMF_MEMORY_OPENCL: AmfMemoryType = 4;
/// `AMF_MEMORY_OPENGL` (5).
pub const AMF_MEMORY_OPENGL: AmfMemoryType = 5;
/// `AMF_MEMORY_XV` (6).
pub const AMF_MEMORY_XV: AmfMemoryType = 6;
/// `AMF_MEMORY_GRALLOC` (7).
pub const AMF_MEMORY_GRALLOC: AmfMemoryType = 7;
/// `AMF_MEMORY_COMPUTE_FOR_DX9` (8).
pub const AMF_MEMORY_COMPUTE_FOR_DX9: AmfMemoryType = 8;
/// `AMF_MEMORY_COMPUTE_FOR_DX11` (9).
pub const AMF_MEMORY_COMPUTE_FOR_DX11: AmfMemoryType = 9;
/// `AMF_MEMORY_VULKAN` (10).
pub const AMF_MEMORY_VULKAN: AmfMemoryType = 10;
/// `AMF_MEMORY_DX12` (11).
pub const AMF_MEMORY_DX12: AmfMemoryType = 11;
/// `AMF_MEMORY_LAST` (12).
pub const AMF_MEMORY_LAST: AmfMemoryType = 12;

/// `enum AMF_DX_VERSION` (C enum, used as `int`).
pub type AmfDxVersion = i32;
/// `AMF_DX9` (90).
pub const AMF_DX9: AmfDxVersion = 90;
/// `AMF_DX9_EX` (91).
pub const AMF_DX9_EX: AmfDxVersion = 91;
/// `AMF_DX11_0` (110).
pub const AMF_DX11_0: AmfDxVersion = 110;
/// `AMF_DX11_1` (111).
pub const AMF_DX11_1: AmfDxVersion = 111;
/// `AMF_DX12` (120).
pub const AMF_DX12: AmfDxVersion = 120;

/// `typedef amf_flags AMF_MEMORY_CPU_ACCESS` (u32 bitmask).
pub type AmfMemoryCpuAccess = AmfFlags;
/// `AMF_MEMORY_CPU_DEFAULT` (0x80000000).
pub const AMF_MEMORY_CPU_DEFAULT: AmfMemoryCpuAccess = 0x8000_0000;
/// `AMF_MEMORY_CPU_NONE` (0).
pub const AMF_MEMORY_CPU_NONE: AmfMemoryCpuAccess = 0;
/// `AMF_MEMORY_CPU_READ` (1).
pub const AMF_MEMORY_CPU_READ: AmfMemoryCpuAccess = 1;
/// `AMF_MEMORY_CPU_WRITE` (2).
pub const AMF_MEMORY_CPU_WRITE: AmfMemoryCpuAccess = 2;
/// `AMF_MEMORY_CPU_LOCAL` (4).
pub const AMF_MEMORY_CPU_LOCAL: AmfMemoryCpuAccess = 4;
/// `AMF_MEMORY_CPU_PINNED` (8).
pub const AMF_MEMORY_CPU_PINNED: AmfMemoryCpuAccess = 8;

// ----------------------------------------------------------------------
// AMF/core/Surface.h — AMF_SURFACE_FORMAT (sequential from 0)
// ----------------------------------------------------------------------

/// `enum AMF_SURFACE_FORMAT` (C enum, used as `int`).
pub type AmfSurfaceFormat = i32;
/// `AMF_SURFACE_UNKNOWN` (0).
pub const AMF_SURFACE_UNKNOWN: AmfSurfaceFormat = 0;
/// `AMF_SURFACE_NV12` (1).
pub const AMF_SURFACE_NV12: AmfSurfaceFormat = 1;
/// `AMF_SURFACE_YV12` (2).
pub const AMF_SURFACE_YV12: AmfSurfaceFormat = 2;
/// `AMF_SURFACE_BGRA` (3).
pub const AMF_SURFACE_BGRA: AmfSurfaceFormat = 3;
/// `AMF_SURFACE_ARGB` (4).
pub const AMF_SURFACE_ARGB: AmfSurfaceFormat = 4;
/// `AMF_SURFACE_RGBA` (5).
pub const AMF_SURFACE_RGBA: AmfSurfaceFormat = 5;
/// `AMF_SURFACE_GRAY8` (6).
pub const AMF_SURFACE_GRAY8: AmfSurfaceFormat = 6;
/// `AMF_SURFACE_YUV420P` (7).
pub const AMF_SURFACE_YUV420P: AmfSurfaceFormat = 7;
/// `AMF_SURFACE_U8V8` (8).
pub const AMF_SURFACE_U8V8: AmfSurfaceFormat = 8;
/// `AMF_SURFACE_YUY2` (9).
pub const AMF_SURFACE_YUY2: AmfSurfaceFormat = 9;
/// `AMF_SURFACE_P010` (10).
pub const AMF_SURFACE_P010: AmfSurfaceFormat = 10;
/// `AMF_SURFACE_RGBA_F16` (11).
pub const AMF_SURFACE_RGBA_F16: AmfSurfaceFormat = 11;
/// `AMF_SURFACE_UYVY` (12).
pub const AMF_SURFACE_UYVY: AmfSurfaceFormat = 12;
/// `AMF_SURFACE_R10G10B10A2` (13).
pub const AMF_SURFACE_R10G10B10A2: AmfSurfaceFormat = 13;
/// `AMF_SURFACE_Y210` (14).
pub const AMF_SURFACE_Y210: AmfSurfaceFormat = 14;
/// `AMF_SURFACE_AYUV` (15).
pub const AMF_SURFACE_AYUV: AmfSurfaceFormat = 15;
/// `AMF_SURFACE_Y410` (16).
pub const AMF_SURFACE_Y410: AmfSurfaceFormat = 16;
/// `AMF_SURFACE_Y416` (17).
pub const AMF_SURFACE_Y416: AmfSurfaceFormat = 17;
/// `AMF_SURFACE_GRAY32` (18).
pub const AMF_SURFACE_GRAY32: AmfSurfaceFormat = 18;
/// `AMF_SURFACE_P012` (19).
pub const AMF_SURFACE_P012: AmfSurfaceFormat = 19;
/// `AMF_SURFACE_P016` (20).
pub const AMF_SURFACE_P016: AmfSurfaceFormat = 20;
/// `AMF_SURFACE_Y216` (21).
pub const AMF_SURFACE_Y216: AmfSurfaceFormat = 21;
/// `AMF_SURFACE_R16G16` (22).
pub const AMF_SURFACE_R16G16: AmfSurfaceFormat = 22;
/// `AMF_SURFACE_R24G8` (23).
pub const AMF_SURFACE_R24G8: AmfSurfaceFormat = 23;
/// `AMF_SURFACE_R32` (24).
pub const AMF_SURFACE_R32: AmfSurfaceFormat = 24;
/// `AMF_SURFACE_R16` (25).
pub const AMF_SURFACE_R16: AmfSurfaceFormat = 25;
/// `AMF_SURFACE_R32G8X24` (26).
pub const AMF_SURFACE_R32G8X24: AmfSurfaceFormat = 26;
/// `AMF_SURFACE_FIRST` (= `AMF_SURFACE_NV12`).
pub const AMF_SURFACE_FIRST: AmfSurfaceFormat = AMF_SURFACE_NV12;
/// `AMF_SURFACE_LAST` (= `AMF_SURFACE_R32G8X24`).
pub const AMF_SURFACE_LAST: AmfSurfaceFormat = AMF_SURFACE_R32G8X24;

// ----------------------------------------------------------------------
// AMF/core/Plane.h — AMF_PLANE_TYPE
// ----------------------------------------------------------------------

/// `enum AMF_PLANE_TYPE` (C enum, used as `int`).
pub type AmfPlaneType = i32;
/// `AMF_PLANE_UNKNOWN` (0).
pub const AMF_PLANE_UNKNOWN: AmfPlaneType = 0;
/// `AMF_PLANE_PACKED` (1).
pub const AMF_PLANE_PACKED: AmfPlaneType = 1;
/// `AMF_PLANE_Y` (2).
pub const AMF_PLANE_Y: AmfPlaneType = 2;
/// `AMF_PLANE_UV` (3).
pub const AMF_PLANE_UV: AmfPlaneType = 3;
/// `AMF_PLANE_U` (4).
pub const AMF_PLANE_U: AmfPlaneType = 4;
/// `AMF_PLANE_V` (5).
pub const AMF_PLANE_V: AmfPlaneType = 5;

// ----------------------------------------------------------------------
// AMF/components/ColorSpace.h — AMF_VIDEO_CONVERTER_COLOR_PROFILE_ENUM
// ----------------------------------------------------------------------

/// `enum AMF_VIDEO_CONVERTER_COLOR_PROFILE_ENUM` (C enum, used as `int`).
pub type AmfColorProfile = i32;
/// `AMF_VIDEO_CONVERTER_COLOR_PROFILE_UNKNOWN` (-1).
pub const AMF_VIDEO_CONVERTER_COLOR_PROFILE_UNKNOWN: AmfColorProfile = -1;
/// `AMF_VIDEO_CONVERTER_COLOR_PROFILE_601` (0).
pub const AMF_VIDEO_CONVERTER_COLOR_PROFILE_601: AmfColorProfile = 0;
/// `AMF_VIDEO_CONVERTER_COLOR_PROFILE_709` (1).
pub const AMF_VIDEO_CONVERTER_COLOR_PROFILE_709: AmfColorProfile = 1;
/// `AMF_VIDEO_CONVERTER_COLOR_PROFILE_2020` (2).
pub const AMF_VIDEO_CONVERTER_COLOR_PROFILE_2020: AmfColorProfile = 2;
/// `AMF_VIDEO_CONVERTER_COLOR_PROFILE_JPEG` (3).
pub const AMF_VIDEO_CONVERTER_COLOR_PROFILE_JPEG: AmfColorProfile = 3;
/// `AMF_VIDEO_CONVERTER_COLOR_PROFILE_FULL_601` (= JPEG, 3).
pub const AMF_VIDEO_CONVERTER_COLOR_PROFILE_FULL_601: AmfColorProfile =
    AMF_VIDEO_CONVERTER_COLOR_PROFILE_JPEG;
/// `AMF_VIDEO_CONVERTER_COLOR_PROFILE_FULL_709` (7).
pub const AMF_VIDEO_CONVERTER_COLOR_PROFILE_FULL_709: AmfColorProfile = 7;
/// `AMF_VIDEO_CONVERTER_COLOR_PROFILE_FULL_2020` (8).
pub const AMF_VIDEO_CONVERTER_COLOR_PROFILE_FULL_2020: AmfColorProfile = 8;
/// `AMF_VIDEO_CONVERTER_COLOR_PROFILE_COUNT` (9).
pub const AMF_VIDEO_CONVERTER_COLOR_PROFILE_COUNT: AmfColorProfile = 9;

// ----------------------------------------------------------------------
// AMF/core/Trace.h — trace levels / writer ids
// ----------------------------------------------------------------------

/// `AMF_TRACE_ERROR` (0).
pub const AMF_TRACE_ERROR: i32 = 0;
/// `AMF_TRACE_WARNING` (1).
pub const AMF_TRACE_WARNING: i32 = 1;
/// `AMF_TRACE_INFO` (2).
pub const AMF_TRACE_INFO: i32 = 2;
/// `AMF_TRACE_DEBUG` (3).
pub const AMF_TRACE_DEBUG: i32 = 3;
/// `AMF_TRACE_TRACE` (4).
pub const AMF_TRACE_TRACE: i32 = 4;
/// `AMF_TRACE_TEST` (5).
pub const AMF_TRACE_TEST: i32 = 5;
/// `AMF_TRACE_NOLOG` (100).
pub const AMF_TRACE_NOLOG: i32 = 100;

/// `AMF_TRACE_WRITER_CONSOLE` (`L"Console"`).
pub const AMF_TRACE_WRITER_CONSOLE: &str = "Console";
/// `AMF_TRACE_WRITER_DEBUG_OUTPUT` (`L"DebugOutput"`).
pub const AMF_TRACE_WRITER_DEBUG_OUTPUT: &str = "DebugOutput";
/// `AMF_TRACE_WRITER_FILE` (`L"File"`).
pub const AMF_TRACE_WRITER_FILE: &str = "File";

// ----------------------------------------------------------------------
// AMF/core/Factory.h + Version.h — DLL names, entry points, versions
// ----------------------------------------------------------------------

/// `AMF_DLL_NAMEA` — the port targets 64-bit Windows (the clean-room
/// target), where the C macro is `"amfrt64.dll"` (`_WIN32 && _M_AMD64`).
pub const AMF_DLL_NAMEA: &str = "amfrt64.dll";
/// `AMF_INIT_FUNCTION_NAME` (`"AMFInit"`).
pub const AMF_INIT_FUNCTION_NAME: &str = "AMFInit";
/// `AMF_QUERY_VERSION_FUNCTION_NAME` (`"AMFQueryVersion"`).
pub const AMF_QUERY_VERSION_FUNCTION_NAME: &str = "AMFQueryVersion";
/// `FFMPEG_AMF_WRITER_ID` (`L"ffmpeg_amf"`).
pub const FFMPEG_AMF_WRITER_ID: &str = "ffmpeg_amf";

/// `AMF_MAKE_FULL_VERSION(major, minor, release, build)`.
#[must_use]
pub const fn amf_make_full_version(major: u64, minor: u64, release: u64, build: u64) -> u64 {
    (major << 48) | (minor << 32) | (release << 16) | build
}

/// `AMF_VERSION_MAJOR` (1).
pub const AMF_VERSION_MAJOR: u64 = 1;
/// `AMF_VERSION_MINOR` (5).
pub const AMF_VERSION_MINOR: u64 = 5;
/// `AMF_VERSION_RELEASE` (3).
pub const AMF_VERSION_RELEASE: u64 = 3;
/// `AMF_VERSION_BUILD_NUM` (0).
pub const AMF_VERSION_BUILD_NUM: u64 = 0;
/// `AMF_FULL_VERSION` = `AMF_MAKE_FULL_VERSION(1, 5, 3, 0)`.
pub const AMF_FULL_VERSION: u64 =
    amf_make_full_version(AMF_VERSION_MAJOR, AMF_VERSION_MINOR, AMF_VERSION_RELEASE, AMF_VERSION_BUILD_NUM);
/// The trace-workaround version `AMF_MAKE_FULL_VERSION(1, 4, 35, 0)`
/// (AMF runtime driver 24.20 bug, see `amf_device_create`).
pub const AMF_FULL_VERSION_1_4_35: u64 = amf_make_full_version(1, 4, 35, 0);

// ----------------------------------------------------------------------
// AMF/core/Platform.h — AMFGuid + the interface IDs (Interface.h)
// ----------------------------------------------------------------------

/// `typedef struct AMFGuid` (16 bytes, the Windows GUID layout).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(C)]
pub struct AMFGuid {
    /// `amf_uint32 data1`.
    pub data1: u32,
    /// `amf_uint16 data2`.
    pub data2: u16,
    /// `amf_uint16 data3`.
    pub data3: u16,
    /// `amf_uint8 data41`.
    pub data41: u8,
    /// `amf_uint8 data42`.
    pub data42: u8,
    /// `amf_uint8 data43`.
    pub data43: u8,
    /// `amf_uint8 data44`.
    pub data44: u8,
    /// `amf_uint8 data45`.
    pub data45: u8,
    /// `amf_uint8 data46`.
    pub data46: u8,
    /// `amf_uint8 data47`.
    pub data47: u8,
    /// `amf_uint8 data48`.
    pub data48: u8,
}

/// `IID_AMFContext1` (`AMF_DECLARE_IID(AMFContext1, 0xd9e9f868, …)`).
pub const IID_AMFContext1: AMFGuid = AMFGuid {
    data1: 0xd9e9_f868,
    data2: 0x6220,
    data3: 0x44c6,
    data41: 0xa2,
    data42: 0x2f,
    data43: 0x7c,
    data44: 0xd6,
    data45: 0xda,
    data46: 0xc6,
    data47: 0x86,
    data48: 0x46,
};
/// `IID_AMFContext2` (`AMF_DECLARE_IID(AMFContext2, 0x726241d3, …)`).
///
/// The C file works around the incorrect AMF 1.5.2 header with a static
/// `guid2` initialiser with the same value (the C++ `IID_AMFContext2()`
/// macro); the port uses the canonical constant.
pub const IID_AMFContext2: AMFGuid = AMFGuid {
    data1: 0x7262_41d3,
    data2: 0xbd46,
    data3: 0x4e90,
    data41: 0x99,
    data42: 0x68,
    data43: 0x93,
    data44: 0xe0,
    data45: 0x7e,
    data46: 0xa2,
    data47: 0x98,
    data48: 0x4d,
};
/// `IID_AMFSurface1` (`AMF_DECLARE_IID(AMFSurface1, 0xd236db3e, …)`).
pub const IID_AMFSurface1: AMFGuid = AMFGuid {
    data1: 0xd236_db3e,
    data2: 0x6945,
    data3: 0x4158,
    data41: 0xad,
    data42: 0x29,
    data43: 0x4a,
    data44: 0x8a,
    data45: 0x38,
    data46: 0x6b,
    data47: 0xfc,
    data48: 0x61,
};

// ----------------------------------------------------------------------
// AMF/components/ColorSpace.h — AMFHDRMetadata
// ----------------------------------------------------------------------

/// `typedef struct AMFHDRMetadata` (28 bytes, `#[repr(C)]` field order).
///
/// Primaries/white point are normalised to 50000, luminance to 10000.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct AMFHDRMetadata {
    /// `amf_uint16 redPrimary[2]`.
    pub red_primary: [u16; 2],
    /// `amf_uint16 greenPrimary[2]`.
    pub green_primary: [u16; 2],
    /// `amf_uint16 bluePrimary[2]`.
    pub blue_primary: [u16; 2],
    /// `amf_uint16 whitePoint[2]`.
    pub white_point: [u16; 2],
    /// `amf_uint32 maxMasteringLuminance`.
    pub max_mastering_luminance: u32,
    /// `amf_uint32 minMasteringLuminance`.
    pub min_mastering_luminance: u32,
    /// `amf_uint16 maxContentLightLevel`.
    pub max_content_light_level: u16,
    /// `amf_uint16 maxFrameAverageLightLevel`.
    pub max_frame_average_light_level: u16,
}

impl AMFHDRMetadata {
    /// `sizeof(AMFHDRMetadata)` (28 on every host: 4×4 u16 arrays + 2 u32
    /// + 2 u16, 4-aligned).
    pub const SIZE: usize = 28;
}

// ======================================================================
// The AMF interface subset FFmpeg calls (safe-Rust trait model, see the
// module docs).  Every trait carries `Send + Sync` (objects are
// `Arc<dyn Trait>`).
// ======================================================================

/// The interface returned through a `QueryInterface` out-parameter (C:
/// `void **ppInterface`).
#[derive(Clone)]
pub enum AmfInterfaceRef {
    /// `IID_AMFContext1`.
    Context1(Arc<dyn AmfContext1>),
    /// `IID_AMFContext2`.
    Context2(Arc<dyn AmfContext2>),
    /// `IID_AMFSurface1`.
    Surface1(Arc<dyn AmfSurface1>),
}

impl std::fmt::Debug for AmfInterfaceRef {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            AmfInterfaceRef::Context1(_) => f.write_str("AmfInterfaceRef::Context1(..)"),
            AmfInterfaceRef::Context2(_) => f.write_str("AmfInterfaceRef::Context2(..)"),
            AmfInterfaceRef::Surface1(_) => f.write_str("AmfInterfaceRef::Surface1(..)"),
        }
    }
}

/// `AMFInterface` (AMF/core/Interface.h) — the base interface.  The C
/// `Acquire`/`Release`/`QueryInterface` are pure virtual; the port provides
/// defaults for `Acquire`/`Release` so mocks only implement what they need
/// (the defaults match a mock that does not model refcounts).  `QueryInterface`
/// is declared on the traits that actually call it (`AmfContext`,
/// `AmfSurface`) — declaring it here too would make call-site resolution
/// ambiguous.
pub trait AmfInterface: Send + Sync {
    /// `amf_long Acquire()`.
    fn acquire(&self) -> AmfLong {
        1
    }
    /// `amf_long Release()`.
    fn release(&self) -> AmfLong {
        1
    }
}

/// `AMFContext` (AMF/core/Context.h) — the subset the backend calls.
pub trait AmfContext: AmfInterface {
    /// `AMF_RESULT Terminate()`.
    fn terminate(&self) -> AmfResult;
    /// `AMF_RESULT InitDX9(void *pDX9Device)`.
    fn init_dx9(&self, device: *mut c_void) -> AmfResult;
    /// `void *GetDX9Device(AMF_DX_VERSION)`.
    fn get_dx9_device(&self, dx_version: AmfDxVersion) -> *mut c_void;
    /// `AMF_RESULT InitDX11(void *pDX11Device, AMF_DX_VERSION)`.
    fn init_dx11(&self, device: *mut c_void, dx_version: AmfDxVersion) -> AmfResult;
    /// `void *GetDX11Device(AMF_DX_VERSION)`.
    fn get_dx11_device(&self, dx_version: AmfDxVersion) -> *mut c_void;
    /// `AMF_RESULT QueryInterface(const AMFGuid *, void **ppInterface)`.
    fn query_interface(
        &self,
        iid: &AMFGuid,
        out: &mut Option<AmfInterfaceRef>,
    ) -> AmfResult;
    /// `AMF_RESULT AllocSurface(AMF_MEMORY_TYPE, AMF_SURFACE_FORMAT, amf_int32, amf_int32, AMFSurface **)`.
    fn alloc_surface(
        &self,
        memory_type: AmfMemoryType,
        format: AmfSurfaceFormat,
        width: i32,
        height: i32,
        surface: &mut Option<Arc<dyn AmfSurface>>,
    ) -> AmfResult;
    /// `AMF_ASSIGN_PROPERTY_INT64(ret, ctx, L"DeviceSurfaceCacheSize", 50)` —
    /// the `SetProperty(name, AMFVariantStruct{Int64})` call.
    fn set_property_int64(&self, name: &str, value: i64) -> AmfResult;
}

/// `AMFContext1` (AMF/core/Context.h): inherits `AMFContext`.
pub trait AmfContext1: AmfContext {
    /// `AMF_RESULT InitVulkan(void *pVulkanDevice)`.
    fn init_vulkan(&self, device: *mut c_void) -> AmfResult;
    /// `void *GetVulkanDevice()`.
    fn get_vulkan_device(&self) -> *mut c_void;
}

/// `AMFContext2` (AMF/core/Context.h): inherits `AMFContext1`.
pub trait AmfContext2: AmfContext1 {
    /// `AMF_RESULT InitDX12(void *pDX11Device, AMF_DX_VERSION)`.
    fn init_dx12(&self, device: *mut c_void, dx_version: AmfDxVersion) -> AmfResult;
    /// `void *GetDX12Device(AMF_DX_VERSION)`.
    fn get_dx12_device(&self, dx_version: AmfDxVersion) -> *mut c_void;
}

/// `AMFSurface` (AMF/core/Surface.h) — the subset the backend calls.
pub trait AmfSurface: AmfInterface {
    /// `AMF_SURFACE_FORMAT GetFormat()`.
    fn get_format(&self) -> AmfSurfaceFormat;
    /// `amf_size GetPlanesCount()`.
    fn get_planes_count(&self) -> AmfSize;
    /// `AMFPlane *GetPlaneAt(amf_size index)` (the plane is owned by the
    /// surface; the port shares the `Arc`).
    fn get_plane_at(&self, index: AmfSize) -> Option<Arc<dyn AmfPlane>>;
    /// `AMF_RESULT Convert(AMF_MEMORY_TYPE type)`.
    fn convert(&self, memory_type: AmfMemoryType) -> AmfResult;
    /// `AMF_RESULT QueryInterface(const AMFGuid *, void **ppInterface)`.
    fn query_interface(
        &self,
        iid: &AMFGuid,
        out: &mut Option<AmfInterfaceRef>,
    ) -> AmfResult;
}

/// The port's model of a mapped AMF plane (C: the `void *` written through
/// `AMFSurface1::Map`'s `ppData`).  See deviation 3 in the module docs.
pub type AmfMappedPlane = Arc<Mutex<Vec<u8>>>;

/// `AMFSurface1` (AMF/core/Surface.h): inherits `AMFSurface`.
pub trait AmfSurface1: AmfSurface {
    /// `AMF_RESULT Map(AMF_MEMORY_CPU_ACCESS flags, amf_size planeCount, amf_size *pRowPitches, void **ppData)`.
    ///
    /// The C `void **ppData` is the port's [`AmfMappedPlane`] handles.
    fn map(
        &self,
        flags: AmfMemoryCpuAccess,
        plane_count: AmfSize,
        row_pitches: &mut [AmfSize],
        pp_data: &mut [Option<AmfMappedPlane>],
    ) -> AmfResult;
    /// `AMF_RESULT Unmap()`.
    fn unmap(&self) -> AmfResult;
}

/// `AMFPlane` (AMF/core/Plane.h) — only `GetNative`/`GetHPitch` are called
/// by the backend (the full C vtable also has `GetType`,
/// `GetPixelSizeInBytes`, `GetOffsetX/Y`, `GetWidth/Height`, `GetVPitch`,
/// `IsTiled`, `Acquire`, `Release`, `QueryInterface`).
pub trait AmfPlane: AmfInterface {
    /// `void *GetNative()` — the plane bytes (see deviation 3).
    fn get_native(&self) -> AmfMappedPlane;
    /// `amf_int32 GetHPitch()`.
    fn get_h_pitch(&self) -> i32;
}

/// `AMFFactory` (AMF/core/Factory.h) — the singleton (no base interface).
pub trait AmfFactory: Send + Sync {
    /// `AMF_RESULT CreateContext(AMFContext **ppContext)`.
    fn create_context(&self, context: &mut Option<Arc<dyn AmfContext>>) -> AmfResult;
    /// `AMF_RESULT GetTrace(AMFTrace **ppTrace)`.
    fn get_trace(&self, trace: &mut Option<Arc<dyn AmfTrace>>) -> AmfResult;
}

/// `AMFTrace` (AMF/core/Trace.h) — the subset the backend calls.
pub trait AmfTrace: Send + Sync {
    /// `amf_bool EnableWriter(const wchar_t *writerID, amf_bool enable)`.
    fn enable_writer(&self, writer_id: &str, enable: AmfBool) -> AmfBool;
    /// `amf_int32 SetGlobalLevel(amf_int32 level)`.
    fn set_global_level(&self, level: i32) -> i32;
    /// `void RegisterWriter(const wchar_t *writerID, AMFTraceWriter *pWriter, amf_bool enable)`.
    fn register_writer(
        &self,
        writer_id: &str,
        writer: Option<Arc<dyn AmfTraceWriter>>,
        enable: AmfBool,
    );
    /// `amf_int32 SetWriterLevel(const wchar_t *writerID, amf_int32 level)`.
    fn set_writer_level(&self, writer_id: &str, level: i32) -> i32;
    /// `void UnregisterWriter(const wchar_t *writerID)`.
    fn unregister_writer(&self, writer_id: &str);
}

/// `AMFTraceWriter` (AMF/core/Trace.h) — the callback interface.  The C
/// `Write` receives `wchar_t *` (UTF-16 on Windows); the port passes
/// UTF-16 code-unit slices.
pub trait AmfTraceWriter: Send + Sync {
    /// `void Write(const wchar_t *scope, const wchar_t *message)`.
    fn write(&self, scope: &[u16], message: &[u16]);
    /// `void Flush()`.
    fn flush(&self);
}

// ----------------------------------------------------------------------
// The child-device seam for amf_device_derive (see the module docs).
// ----------------------------------------------------------------------

/// `HRESULT` (Windows).
pub type Hresult = i32;
/// `FAILED(hr)`.
#[must_use]
pub fn failed(hr: Hresult) -> bool {
    hr < 0
}
/// `SUCCEEDED(hr)`.
#[must_use]
pub fn succeeded(hr: Hresult) -> bool {
    hr >= 0
}

/// The subset of `AVDXVA2DeviceContext` / `AVD3D11VADeviceContext` /
/// `AVD3D12VADeviceContext` the AMF derive path consumes (C casts
/// `child_device_ctx->hwctx` to those types).  Only the entries for the
/// matching backend are queried.
pub trait AmfChildDevice: Send + Sync {
    /// `enum AVHWDeviceType type` (the child device type).
    fn type_(&self) -> AVHWDeviceType;
    /// DXVA2: `((AVDXVA2DeviceContext *)hwctx)->devmgr`.
    fn dxva2_devmgr(&self) -> Option<Arc<dyn AmfDeviceManager9>> {
        None
    }
    /// D3D11VA: `((AVD3D11VADeviceContext *)hwctx)->device`.
    fn d3d11_device(&self) -> *mut c_void {
        ptr::null_mut()
    }
    /// D3D11VA: `((AVD3D11VADeviceContext *)hwctx)->BindFlags` (the C
    /// `|= D3D11_BIND_SHADER_RESOURCE` update).
    fn d3d11_bind_flags(&self) -> Option<Arc<AtomicU32>> {
        None
    }
    /// D3D12VA: `((AVD3D12VADeviceContext *)hwctx)->device`.
    fn d3d12_device(&self) -> *mut c_void {
        ptr::null_mut()
    }
}

/// `IDirect3DDeviceManager9` (dxva2api.h) — the subset the DXVA2 derive
/// path calls.
pub trait AmfDeviceManager9: Send + Sync {
    /// `HRESULT OpenDeviceHandle(HANDLE *)`.
    fn open_device_handle(&self, handle: &mut usize) -> Hresult;
    /// `HRESULT LockDevice(HANDLE, IDirect3DDevice9 **, BOOL)`.
    fn lock_device(
        &self,
        handle: usize,
        device: &mut Option<Arc<dyn AmfD3D9Device>>,
        reset: bool,
    ) -> Hresult;
    /// `void UnlockDevice(HANDLE, BOOL)`.
    fn unlock_device(&self, handle: usize, discard: bool);
    /// `void CloseDeviceHandle(HANDLE)`.
    fn close_device_handle(&self, handle: usize);
}

/// `IDirect3DDevice9` (d3d9.h) — only `Release` is called.
pub trait AmfD3D9Device: Send + Sync {
    /// `ULONG Release()`.
    fn release(&self) -> u32;
}

/// The concrete wrapper stored in a child device's `hwctx` so
/// [`amf_device_derive`] can downcast it (C casts the sibling backend's
/// context; the port cannot name those types).
pub struct AmfChildDeviceBox(pub Box<dyn AmfChildDevice>);

impl std::fmt::Debug for AmfChildDeviceBox {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AmfChildDeviceBox")
            .field("type", &self.0.type_())
            .finish_non_exhaustive()
    }
}

impl AmfChildDevice for AmfChildDeviceBox {
    fn type_(&self) -> AVHWDeviceType {
        self.0.type_()
    }
    fn dxva2_devmgr(&self) -> Option<Arc<dyn AmfDeviceManager9>> {
        self.0.dxva2_devmgr()
    }
    fn d3d11_device(&self) -> *mut c_void {
        self.0.d3d11_device()
    }
    fn d3d11_bind_flags(&self) -> Option<Arc<AtomicU32>> {
        self.0.d3d11_bind_flags()
    }
    fn d3d12_device(&self) -> *mut c_void {
        self.0.d3d12_device()
    }
}

// ======================================================================
// hwcontext.h — core type shells (self-contained backend shells, the
// hwcontext_vdpau / hwcontext_mediacodec convention; the core hwcontext.rs
// port uses a different design and is not a dependency).
// ======================================================================

/// `enum AVHWDeviceType` (hwcontext.h).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum AVHWDeviceType {
    /// `AV_HWDEVICE_TYPE_NONE`.
    None = 0,
    /// `AV_HWDEVICE_TYPE_VDPAU`.
    Vdpau = 1,
    /// `AV_HWDEVICE_TYPE_CUDA`.
    Cuda = 2,
    /// `AV_HWDEVICE_TYPE_VAAPI`.
    Vaapi = 3,
    /// `AV_HWDEVICE_TYPE_DXVA2`.
    Dxva2 = 4,
    /// `AV_HWDEVICE_TYPE_QSV`.
    Qsv = 5,
    /// `AV_HWDEVICE_TYPE_VIDEOTOOLBOX`.
    Videotoolbox = 6,
    /// `AV_HWDEVICE_TYPE_D3D11VA`.
    D3d11va = 7,
    /// `AV_HWDEVICE_TYPE_DRM`.
    Drm = 8,
    /// `AV_HWDEVICE_TYPE_OPENCL`.
    Opencl = 9,
    /// `AV_HWDEVICE_TYPE_MEDIACODEC`.
    Mediacodec = 10,
    /// `AV_HWDEVICE_TYPE_VULKAN`.
    Vulkan = 11,
    /// `AV_HWDEVICE_TYPE_D3D12VA`.
    D3d12va = 12,
    /// `AV_HWDEVICE_TYPE_AMF`.
    Amf = 13,
    /// `AV_HWDEVICE_TYPE_OHCODEC`.
    Ohcodec = 14,
}

/// `AV_HWDEVICE_TYPE_NONE`.
pub const AV_HWDEVICE_TYPE_NONE: AVHWDeviceType = AVHWDeviceType::None;
/// `AV_HWDEVICE_TYPE_VDPAU`.
pub const AV_HWDEVICE_TYPE_VDPAU: AVHWDeviceType = AVHWDeviceType::Vdpau;
/// `AV_HWDEVICE_TYPE_CUDA`.
pub const AV_HWDEVICE_TYPE_CUDA: AVHWDeviceType = AVHWDeviceType::Cuda;
/// `AV_HWDEVICE_TYPE_VAAPI`.
pub const AV_HWDEVICE_TYPE_VAAPI: AVHWDeviceType = AVHWDeviceType::Vaapi;
/// `AV_HWDEVICE_TYPE_DXVA2`.
pub const AV_HWDEVICE_TYPE_DXVA2: AVHWDeviceType = AVHWDeviceType::Dxva2;
/// `AV_HWDEVICE_TYPE_QSV`.
pub const AV_HWDEVICE_TYPE_QSV: AVHWDeviceType = AVHWDeviceType::Qsv;
/// `AV_HWDEVICE_TYPE_VIDEOTOOLBOX`.
pub const AV_HWDEVICE_TYPE_VIDEOTOOLBOX: AVHWDeviceType = AVHWDeviceType::Videotoolbox;
/// `AV_HWDEVICE_TYPE_D3D11VA`.
pub const AV_HWDEVICE_TYPE_D3D11VA: AVHWDeviceType = AVHWDeviceType::D3d11va;
/// `AV_HWDEVICE_TYPE_DRM`.
pub const AV_HWDEVICE_TYPE_DRM: AVHWDeviceType = AVHWDeviceType::Drm;
/// `AV_HWDEVICE_TYPE_OPENCL`.
pub const AV_HWDEVICE_TYPE_OPENCL: AVHWDeviceType = AVHWDeviceType::Opencl;
/// `AV_HWDEVICE_TYPE_MEDIACODEC`.
pub const AV_HWDEVICE_TYPE_MEDIACODEC: AVHWDeviceType = AVHWDeviceType::Mediacodec;
/// `AV_HWDEVICE_TYPE_VULKAN`.
pub const AV_HWDEVICE_TYPE_VULKAN: AVHWDeviceType = AVHWDeviceType::Vulkan;
/// `AV_HWDEVICE_TYPE_D3D12VA`.
pub const AV_HWDEVICE_TYPE_D3D12VA: AVHWDeviceType = AVHWDeviceType::D3d12va;
/// `AV_HWDEVICE_TYPE_AMF`.
pub const AV_HWDEVICE_TYPE_AMF: AVHWDeviceType = AVHWDeviceType::Amf;
/// `AV_HWDEVICE_TYPE_OHCODEC`.
pub const AV_HWDEVICE_TYPE_OHCODEC: AVHWDeviceType = AVHWDeviceType::Ohcodec;

/// `enum AVHWFrameTransferDirection` (hwcontext.h).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum AVHWFrameTransferDirection {
    /// `AV_HWFRAME_TRANSFER_DIRECTION_FROM` (hardware -> software).
    From = 0,
    /// `AV_HWFRAME_TRANSFER_DIRECTION_TO` (software -> hardware).
    To = 1,
}

/// `AV_HWFRAME_TRANSFER_DIRECTION_FROM`.
pub const AV_HWFRAME_TRANSFER_DIRECTION_FROM: AVHWFrameTransferDirection =
    AVHWFrameTransferDirection::From;
/// `AV_HWFRAME_TRANSFER_DIRECTION_TO`.
pub const AV_HWFRAME_TRANSFER_DIRECTION_TO: AVHWFrameTransferDirection =
    AVHWFrameTransferDirection::To;

/// `AV_HWFRAME_MAP_READ` (hwcontext.h): the mapping must be readable.
pub const AV_HWFRAME_MAP_READ: i32 = 1 << 0;
/// `AV_HWFRAME_MAP_WRITE`: the mapping must be writeable.
pub const AV_HWFRAME_MAP_WRITE: i32 = 1 << 1;
/// `AV_HWFRAME_MAP_OVERWRITE`: the mapped frame will be overwritten.
pub const AV_HWFRAME_MAP_OVERWRITE: i32 = 1 << 2;
/// `AV_HWFRAME_MAP_DIRECT`: the mapping must be direct (no copy).
pub const AV_HWFRAME_MAP_DIRECT: i32 = 1 << 3;

/// `AVHWDeviceContext` (hwcontext.h).
///
/// `hwctx` is `Option<Box<dyn Any + Send + Sync>>` holding the
/// [`AVAMFDeviceContext`] (the vdpau convention): the same shell also
/// represents the *child* device of [`amf_device_derive`], whose `hwctx`
/// holds an [`AmfChildDeviceBox`].  `id` is a Rust-only process-unique id
/// modelling C pointer identity (see deviation 5).
pub struct AVHWDeviceContext {
    /// `const AVClass *av_class`.
    pub av_class: Option<Arc<AVClass>>,
    /// `enum AVHWDeviceType type`.
    pub type_: AVHWDeviceType,
    /// `void *hwctx` — the format-specific context.
    pub hwctx: Option<Box<dyn Any + Send + Sync>>,
    /// `void (*free)(struct AVHWDeviceContext *ctx)`.
    pub free: Option<fn(&mut AVHWDeviceContext)>,
    /// `void *user_opaque`.
    pub user_opaque: Option<Box<dyn Any + Send + Sync>>,
    /// Rust-only unique id (models C pointer identity).
    pub id: u64,
}

impl std::fmt::Debug for AVHWDeviceContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AVHWDeviceContext")
            .field("type", &self.type_)
            .field("hwctx", &self.hwctx.is_some())
            .field("id", &self.id)
            .finish_non_exhaustive()
    }
}

impl Default for AVHWDeviceContext {
    fn default() -> Self {
        Self::new(AV_HWDEVICE_TYPE_NONE)
    }
}

impl AVHWDeviceContext {
    /// `av_hwdevice_ctx_alloc(type)` shell: a zeroed context of the given
    /// type with a zeroed [`AVAMFDeviceContext`] in `hwctx` (C:
    /// `av_mallocz(device_hwctx_size)`).
    #[must_use]
    pub fn new(type_: AVHWDeviceType) -> Self {
        Self {
            av_class: None,
            type_,
            hwctx: Some(Box::new(AVAMFDeviceContext::default())),
            free: None,
            user_opaque: None,
            id: next_id(),
        }
    }
}

/// `AVHWFramesContext` (hwcontext.h) plus the `FFHWFramesContext`
/// `pool_internal` field (flattened, the vdpau/d3d11va convention).
///
/// `hwctx` is the embedded [`AMFFramesContext`] (the C
/// `av_hwframe_ctx_alloc()` always allocates `frames_hwctx_size != 0`).
pub struct AVHWFramesContext {
    /// `const AVClass *av_class`.
    pub av_class: Option<Arc<AVClass>>,
    /// `AVBufferRef *device_ref` (C reference to the device context).
    pub device_ref: Option<Arc<AVHWDeviceContext>>,
    /// `AVHWDeviceContext *device_ctx`.
    pub device_ctx: Option<Arc<AVHWDeviceContext>>,
    /// `void *hwctx` — the format-specific context ([`AMFFramesContext`]).
    pub hwctx: AMFFramesContext,
    /// `void (*free)(struct AVHWFramesContext *ctx)`.
    pub free: Option<fn(&mut AVHWFramesContext)>,
    /// `void *user_opaque`.
    pub user_opaque: Option<Box<dyn Any + Send + Sync>>,
    /// `AVBufferPool *pool` (user-provided or adopted from `pool_internal`).
    pub pool: Option<Arc<AVBufferPool>>,
    /// `FFHWFramesContext::pool_internal` (backend-created pool).
    pub pool_internal: Option<Arc<AVBufferPool>>,
    /// `int initial_pool_size`.
    pub initial_pool_size: i32,
    /// `enum AVPixelFormat format`.
    pub format: i32,
    /// `enum AVPixelFormat sw_format`.
    pub sw_format: i32,
    /// `int width`.
    pub width: i32,
    /// `int height`.
    pub height: i32,
    /// Rust-only unique id (models C pointer identity).
    pub id: u64,
}

impl std::fmt::Debug for AVHWFramesContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AVHWFramesContext")
            .field("format", &self.format)
            .field("sw_format", &self.sw_format)
            .field("width", &self.width)
            .field("height", &self.height)
            .field("pool", &self.pool.is_some())
            .field("pool_internal", &self.pool_internal.is_some())
            .field("id", &self.id)
            .finish_non_exhaustive()
    }
}

impl Default for AVHWFramesContext {
    fn default() -> Self {
        // C av_hwframe_ctx_alloc(): ctx->format = ctx->sw_format = AV_PIX_FMT_NONE.
        Self {
            av_class: None,
            device_ref: None,
            device_ctx: None,
            hwctx: AMFFramesContext::default(),
            free: None,
            user_opaque: None,
            pool: None,
            pool_internal: None,
            initial_pool_size: 0,
            format: AV_PIX_FMT_NONE,
            sw_format: AV_PIX_FMT_NONE,
            width: 0,
            height: 0,
            id: next_id(),
        }
    }
}

/// `AVHWFramesConstraints` (hwcontext.h).  The format lists are
/// `AV_PIX_FMT_NONE`-terminated `Vec<i32>`s (C: heap arrays owned by the
/// caller, released with `av_hwframe_constraints_free`).
#[derive(Debug, Default)]
pub struct AVHWFramesConstraints {
    /// `enum AVPixelFormat *valid_hw_formats`.
    pub valid_hw_formats: Option<Vec<i32>>,
    /// `enum AVPixelFormat *valid_sw_formats`.
    pub valid_sw_formats: Option<Vec<i32>>,
    /// `int min_width`.
    pub min_width: i32,
    /// `int min_height`.
    pub min_height: i32,
    /// `int max_width`.
    pub max_width: i32,
    /// `int max_height`.
    pub max_height: i32,
}

/// Monotonic id counter (starts at 1 so 0 can mean NULL).
static NEXT_ID: AtomicU64 = AtomicU64::new(1);

/// The next process-unique context id (models C pointer identity).
fn next_id() -> u64 {
    NEXT_ID.fetch_add(1, Ordering::Relaxed)
}

// ======================================================================
// hwcontext_internal.h — HWContextType + HWMapDescriptor
// ======================================================================

/// C `void (*unmap)(AVHWFramesContext *ctx, HWMapDescriptor *hwmap)`.
pub type UnmapFn = fn(&mut AVHWFramesContext, &mut HWMapDescriptor);

/// `HWContextType` (hwcontext_internal.h): the backend descriptor.
///
/// `device_derive` is the port-specific signature (the C child device is a
/// different backend's context; see the module docs).  `PartialEq` is
/// intentionally not derived (fn-pointer comparison is meaningless).
#[derive(Debug, Clone, Copy)]
pub struct HWContextType {
    /// `enum AVHWDeviceType type`.
    pub type_: AVHWDeviceType,
    /// `const char *name`.
    pub name: &'static str,
    /// `const enum AVPixelFormat *pix_fmts` (NONE-terminated).
    pub pix_fmts: &'static [i32],
    /// `size_t device_hwctx_size`.
    pub device_hwctx_size: usize,
    /// `size_t device_hwconfig_size`.
    pub device_hwconfig_size: usize,
    /// `size_t frames_hwctx_size`.
    pub frames_hwctx_size: usize,
    /// `int (*device_create)(AVHWDeviceContext *, const char *, AVDictionary *, int)`.
    pub device_create: Option<fn(&mut AVHWDeviceContext, Option<&str>, Option<&AVDictionary>, i32) -> i32>,
    /// `int (*device_derive)(AVHWDeviceContext *, AVHWDeviceContext *, AVDictionary *, int)`
    /// (port-specific child-device type, see the module docs).
    pub device_derive: Option<fn(&mut AVHWDeviceContext, &mut AVHWDeviceContext, Option<&AVDictionary>, i32) -> i32>,
    /// `int (*device_init)(AVHWDeviceContext *)`.
    pub device_init: Option<fn(&mut AVHWDeviceContext) -> i32>,
    /// `void (*device_uninit)(AVHWDeviceContext *)`.
    pub device_uninit: Option<fn(&mut AVHWDeviceContext)>,
    /// `int (*frames_get_constraints)(AVHWDeviceContext *, const void *, AVHWFramesConstraints *)`.
    pub frames_get_constraints: Option<
        fn(&mut AVHWDeviceContext, Option<&(dyn Any + Send + Sync)>, &mut AVHWFramesConstraints) -> i32,
    >,
    /// `int (*frames_init)(AVHWFramesContext *)`.
    pub frames_init: Option<fn(&mut AVHWFramesContext) -> i32>,
    /// `void (*frames_uninit)(AVHWFramesContext *)`.
    pub frames_uninit: Option<fn(&mut AVHWFramesContext)>,
    /// `int (*frames_get_buffer)(AVHWFramesContext *, AVFrame *)`.
    pub frames_get_buffer: Option<fn(&mut AVHWFramesContext, &mut AVFrame) -> i32>,
    /// `AVBufferRef *(*transfer_buffer_alloc)(void *device_ref, size_t size)`.
    pub transfer_buffer_alloc: Option<fn(Option<&mut (dyn Any + Send + Sync)>, usize) -> Option<AVBufferRef>>,
    /// `int (*transfer_get_formats)(AVHWFramesContext *, enum AVHWFrameTransferDirection, enum AVPixelFormat **)`.
    pub transfer_get_formats: Option<fn(&mut AVHWFramesContext, AVHWFrameTransferDirection, &mut Option<Vec<i32>>) -> i32>,
    /// `int (*transfer_data_to)(AVHWFramesContext *, AVFrame *dst, const AVFrame *src)`.
    pub transfer_data_to: Option<fn(&mut AVHWFramesContext, &mut AVFrame, &AVFrame) -> i32>,
    /// `int (*transfer_data_from)(AVHWFramesContext *, AVFrame *dst, const AVFrame *src)`.
    pub transfer_data_from: Option<fn(&mut AVHWFramesContext, &mut AVFrame, &AVFrame) -> i32>,
    /// `int (*map_to)(AVHWFramesContext *, AVFrame *, const AVFrame *, int)`.
    pub map_to: Option<fn(&mut AVHWFramesContext, &mut AVFrame, &AVFrame, i32) -> i32>,
    /// `int (*map_from)(AVHWFramesContext *, AVFrame *, const AVFrame *, int)`.
    pub map_from: Option<fn(&mut AVHWFramesContext, &mut AVFrame, &AVFrame, i32) -> i32>,
    /// `int (*frames_derive_to)(AVHWFramesContext *, AVHWFramesContext *, int)`.
    pub frames_derive_to: Option<fn(&mut AVHWFramesContext, &mut AVHWFramesContext, i32) -> i32>,
    /// `int (*frames_derive_from)(AVHWFramesContext *, AVHWFramesContext *, int)`.
    pub frames_derive_from: Option<fn(&mut AVHWFramesContext, &mut AVHWFramesContext, i32) -> i32>,
}

/// `HWMapDescriptor` (hwcontext_internal.h): the mapping descriptor C
/// stores as the data of `dst->buf[0]` (free callback `ff_hwframe_unmap`).
/// The port stores it in `AVFrame.opaque` (the pixel image occupies
/// `buf[0]`); its [`Drop`] runs [`amf_unmap_frame`] when the last frame
/// reference releases it, mirroring `ff_hwframe_unmap`.
pub struct HWMapDescriptor {
    /// `AVFrame *source` — a full reference to the mapped source.
    pub source: AVFrame,
    /// `AVBufferRef *hw_frames_ctx` — C keeps the frames context alive
    /// through this reference (the port clones the frame's
    /// `hw_frames_ctx` buffer).
    pub hw_frames_ctx: Option<AVBuffer>,
    /// `void *priv` — the [`AmfMapping`].
    pub priv_: Option<Box<dyn Any + Send + Sync>>,
}

impl std::fmt::Debug for HWMapDescriptor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HWMapDescriptor")
            .field("source_format", &self.source.format)
            .field("hw_frames_ctx", &self.hw_frames_ctx.is_some())
            .field("priv", &self.priv_.is_some())
            .finish_non_exhaustive()
    }
}

impl Drop for HWMapDescriptor {
    /// `ff_hwframe_unmap()` (hwcontext.c): the unmap callback first, then
    /// the fields drop (releasing the source frame and the priv).
    fn drop(&mut self) {
        if self.priv_.is_some() {
            let mut ctx = AVHWFramesContext::default();
            amf_unmap_frame(&mut ctx, self);
        }
    }
}

/// The `ff_hwframe_map_create` private data (C: `surface1`, the
/// `AMFSurface1 *`).  The port additionally keeps the live mapped-plane
/// handles and the writable flag for [`amf_mapping_write_back`] (see the
/// module docs).
pub struct AmfMapping {
    /// `AMFSurface1 *surface1` (the C priv).
    pub surface1: Arc<dyn AmfSurface1>,
    /// The live mapped-plane handles (C: the `map[]` pointers).
    pub planes: Vec<Option<AmfMappedPlane>>,
    /// The length of each plane's data in the snapshot image.
    pub plane_len: Vec<usize>,
    /// Whether the mapping was created with `AV_HWFRAME_MAP_WRITE`.
    pub writable: bool,
}

impl std::fmt::Debug for AmfMapping {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AmfMapping")
            .field("planes", &self.planes.len())
            .field("writable", &self.writable)
            .finish_non_exhaustive()
    }
}

// ======================================================================
// libavutil/hwcontext_amf.h — public device context
// ======================================================================

/// `AVAMFDeviceContext` (hwcontext_amf.h): allocated as
/// `AVHWDeviceContext.hwctx`.  Field order matches the C struct.
///
/// `library` is the `dlopen` handle (the port's opaque
/// `Box<dyn Any + Send + Sync>`), `factory`/`context`/`trace_writer` are
/// the trait objects (see the module docs), `lock`/`unlock` are the
/// default mutex hooks.
#[derive(Default)]
pub struct AVAMFDeviceContext {
    /// `void *library`.
    pub library: Option<Box<dyn Any + Send + Sync>>,
    /// `AMFFactory *factory`.
    pub factory: Option<Arc<dyn AmfFactory>>,
    /// `void *trace_writer` (C: the `AmfTraceWriter *`).
    pub trace_writer: Option<Arc<dyn AmfTraceWriter>>,
    /// `int64_t version` — version of the AMF runtime.
    pub version: i64,
    /// `AMFContext *context`.
    pub context: Option<Arc<dyn AmfContext>>,
    /// `AMF_MEMORY_TYPE memory_type`.
    pub memory_type: AmfMemoryType,
    /// `void (*lock)(void *lock_ctx)`.
    pub lock: Option<AmfLockFn>,
    /// `void (*unlock)(void *lock_ctx)`.
    pub unlock: Option<AmfLockFn>,
    /// `void *lock_ctx`.
    pub lock_ctx: Option<Box<dyn Any + Send + Sync>>,
}

impl std::fmt::Debug for AVAMFDeviceContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AVAMFDeviceContext")
            .field("library", &self.library.is_some())
            .field("factory", &self.factory.is_some())
            .field("trace_writer", &self.trace_writer.is_some())
            .field("version", &self.version)
            .field("context", &self.context.is_some())
            .field("memory_type", &self.memory_type)
            .field("lock", &self.lock.is_some())
            .field("unlock", &self.unlock.is_some())
            .field("lock_ctx", &self.lock_ctx.is_some())
            .finish_non_exhaustive()
    }
}

/// `void (*lock)(void *lock_ctx)` / `void (*unlock)(void *lock_ctx)`.
pub type AmfLockFn = fn(Option<&mut (dyn Any + Send + Sync)>);

/// The default `AVMutex` (C: `av_mallocz(sizeof(AVMutex))` +
/// `ff_mutex_init`).  The port's `Mutex<()>` is the equivalent.
pub struct AmfLock {
    inner: Mutex<()>,
}

impl AmfLock {
    /// `ff_mutex_init(NULL)`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: Mutex::new(()),
        }
    }
}

impl Default for AmfLock {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for AmfLock {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AmfLock").finish_non_exhaustive()
    }
}

/// `typedef struct { void *dummy; } AMFFramesContext` (hwcontext_amf.c):
/// the private frames context (a dummy pointer so `frames_hwctx_size != 0`).
#[derive(Debug, Default)]
pub struct AMFFramesContext {
    /// `void *dummy`.
    pub dummy: Option<Box<dyn Any + Send + Sync>>,
}

/// `sizeof(AMFSurface)` — the C struct is a single vtable pointer.
pub const AMF_SURFACE_SIZE: usize = core::mem::size_of::<usize>();

/// The pool opaque snapshot (C: the `AVHWFramesContext *` itself, passed to
/// `av_buffer_pool_init2`).  The port stores the context id (the C pointer
/// identity is not observable in safe Rust; the allocator ignores it).
#[derive(Debug, Clone, Copy)]
pub struct AmfPoolOpaque {
    /// The creating frames context's id.
    pub ctx_id: u64,
}

/// The owning surface handle carried in `AVFrame.opaque` (C: `data[0]` +
/// the `buf[1]` owning buffer with `amf_free_amfsurface`).  `Drop` runs
/// `AMFSurface::Release`, exactly like the C free callback.
pub struct AmfSurfaceOwner(pub Arc<dyn AmfSurface>);

impl std::fmt::Debug for AmfSurfaceOwner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AmfSurfaceOwner")
            .field("format", &self.0.get_format())
            .finish_non_exhaustive()
    }
}

impl Drop for AmfSurfaceOwner {
    /// `amf_free_amfsurface()`: `surface->pVtbl->Release(surface)`.
    fn drop(&mut self) {
        self.0.release();
    }
}

// ======================================================================
// libavutil/hwcontext_amf.c — the format map
// ======================================================================

/// `typedef struct AVAMFFormatMap { enum AVPixelFormat av_format; enum AMF_SURFACE_FORMAT amf_format; } FormatMap`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AmfFormatMap {
    /// `enum AVPixelFormat av_format`.
    pub av_format: i32,
    /// `enum AMF_SURFACE_FORMAT amf_format`.
    pub amf_format: AmfSurfaceFormat,
}

/// `const FormatMap format_map[]` (13 entries, including the
/// `{ AV_PIX_FMT_NONE, AMF_SURFACE_UNKNOWN }` first entry).
pub const FORMAT_MAP: &[AmfFormatMap] = &[
    AmfFormatMap {
        av_format: AV_PIX_FMT_NONE,
        amf_format: AMF_SURFACE_UNKNOWN,
    },
    AmfFormatMap {
        av_format: AV_PIX_FMT_NV12,
        amf_format: AMF_SURFACE_NV12,
    },
    AmfFormatMap {
        av_format: AV_PIX_FMT_BGR0,
        amf_format: AMF_SURFACE_BGRA,
    },
    AmfFormatMap {
        av_format: AV_PIX_FMT_RGB0,
        amf_format: AMF_SURFACE_RGBA,
    },
    AmfFormatMap {
        av_format: AV_PIX_FMT_BGRA,
        amf_format: AMF_SURFACE_BGRA,
    },
    AmfFormatMap {
        av_format: AV_PIX_FMT_ARGB,
        amf_format: AMF_SURFACE_ARGB,
    },
    AmfFormatMap {
        av_format: AV_PIX_FMT_RGBA,
        amf_format: AMF_SURFACE_RGBA,
    },
    AmfFormatMap {
        av_format: AV_PIX_FMT_GRAY8,
        amf_format: AMF_SURFACE_GRAY8,
    },
    AmfFormatMap {
        av_format: AV_PIX_FMT_YUV420P,
        amf_format: AMF_SURFACE_YUV420P,
    },
    AmfFormatMap {
        av_format: AV_PIX_FMT_YUYV422,
        amf_format: AMF_SURFACE_YUY2,
    },
    AmfFormatMap {
        av_format: AV_PIX_FMT_P010,
        amf_format: AMF_SURFACE_P010,
    },
    AmfFormatMap {
        av_format: AV_PIX_FMT_X2BGR10,
        amf_format: AMF_SURFACE_R10G10B10A2,
    },
    AmfFormatMap {
        av_format: AV_PIX_FMT_RGBAF16,
        amf_format: AMF_SURFACE_RGBA_F16,
    },
];

/// `amf_countof(format_map)` (13).
pub const FORMAT_MAP_LEN: usize = FORMAT_MAP.len();

/// `static const enum AVPixelFormat supported_formats[]` — the three
/// `#if CONFIG_*` entries are compiled in (CONFIG_D3D11VA =
/// CONFIG_D3D12VA = CONFIG_DXVA2 = 1, the Windows oracle build).
pub const SUPPORTED_FORMATS: &[i32] = &[
    AV_PIX_FMT_NV12,
    AV_PIX_FMT_YUV420P,
    AV_PIX_FMT_BGRA,
    AV_PIX_FMT_RGBA,
    AV_PIX_FMT_BGR0,
    AV_PIX_FMT_P010,
    AV_PIX_FMT_X2BGR10,
    AV_PIX_FMT_RGBAF16,
    // #if CONFIG_D3D11VA
    AV_PIX_FMT_D3D11,
    // #if CONFIG_D3D12VA
    AV_PIX_FMT_D3D12,
    // #if CONFIG_DXVA2
    AV_PIX_FMT_DXVA2_VLD,
];

/// `static const enum AVPixelFormat supported_transfer_formats[]` — the
/// `AV_PIX_FMT_NONE` terminator IS part of the C array (the copy loop in
/// `amf_transfer_get_formats` copies it too).
pub const SUPPORTED_TRANSFER_FORMATS: &[i32] = &[
    AV_PIX_FMT_NV12,
    AV_PIX_FMT_YUV420P,
    AV_PIX_FMT_BGRA,
    AV_PIX_FMT_RGBA,
    AV_PIX_FMT_P010,
    AV_PIX_FMT_X2BGR10,
    AV_PIX_FMT_RGBAF16,
    AV_PIX_FMT_NONE,
];

// ======================================================================
// Private helpers
// ======================================================================

/// `av_malloc_array(nmemb, sizeof(enum AVPixelFormat))` for a typed
/// `Vec<i32>`: the `av_size_mult` overflow check, the process-wide
/// `av_max_alloc` gate and OOM -> `None` are reproduced exactly.  C leaves
/// the block uninitialized; this port zeroes it (the crate-wide `av_malloc`
/// convention) and every caller overwrites all elements.
fn av_malloc_array_i32(nmemb: usize) -> Option<Vec<i32>> {
    let mut size = 0usize;
    if av_size_mult(nmemb, core::mem::size_of::<i32>(), &mut size) < 0 {
        return None;
    }
    if size > av_max_alloc_get() {
        return None;
    }
    let mut v: Vec<i32> = Vec::new();
    v.try_reserve_exact(nmemb).ok()?;
    v.resize(nmemb, 0);
    Some(v)
}

/// `av_malloc_array(nmemb, sizeof(size_t))` for a typed `Vec<usize>`.
fn av_malloc_array_usize(nmemb: usize) -> Option<Vec<usize>> {
    let mut size = 0usize;
    if av_size_mult(nmemb, core::mem::size_of::<usize>(), &mut size) < 0 {
        return None;
    }
    if size > av_max_alloc_get() {
        return None;
    }
    let mut v: Vec<usize> = Vec::new();
    v.try_reserve_exact(nmemb).ok()?;
    v.resize(nmemb, 0);
    Some(v)
}

/// `av_malloc_array(nmemb, sizeof(uint8_t *))` for a typed
/// `Vec<Option<AmfMappedPlane>>` (the C array is zero-initialised by the
/// callers' `av_malloc_array` + immediate fill; the port zeroes it).
fn av_malloc_array_mapped_plane(nmemb: usize) -> Option<Vec<Option<AmfMappedPlane>>> {
    let mut size = 0usize;
    if av_size_mult(nmemb, core::mem::size_of::<Option<AmfMappedPlane>>(), &mut size) < 0 {
        return None;
    }
    if size > av_max_alloc_get() {
        return None;
    }
    let mut v: Vec<Option<AmfMappedPlane>> = Vec::new();
    v.try_reserve_exact(nmemb).ok()?;
    v.resize(nmemb, None);
    Some(v)
}

/// `av_get_pix_fmt_name()` returning NULL for unknown formats; C's
/// `printf("%s", NULL)` prints `(null)` (glibc and MSVC), reproduced here.
fn pix_fmt_name_or_null(fmt: i32) -> &'static str {
    av_pix_fmt_name(fmt).unwrap_or("(null)")
}

/// Downcast helpers for the `void *hwctx` fields (C casts without checking;
/// a mismatch is UB there and a panic here).
///
/// # Panics
///
/// Panics when `hwctx` is `None` or holds a context of the wrong type — the
/// C contract guarantees the format-specific context is present and of the
/// expected type (the core allocates it from `device_hwctx_size` before
/// calling the backend).
fn device_priv(ctx: &AVHWDeviceContext) -> &AVAMFDeviceContext {
    ctx.hwctx
        .as_ref()
        .expect("AVHWDeviceContext.hwctx must be set")
        .downcast_ref::<AVAMFDeviceContext>()
        .expect("hwctx must be an AVAMFDeviceContext")
}

fn device_priv_mut(ctx: &mut AVHWDeviceContext) -> &mut AVAMFDeviceContext {
    ctx.hwctx
        .as_mut()
        .expect("AVHWDeviceContext.hwctx must be set")
        .downcast_mut::<AVAMFDeviceContext>()
        .expect("hwctx must be an AVAMFDeviceContext")
}

/// `frame->hw_frames_ctx->data != (uint8_t *)ctx` (C pointer comparison,
/// modelled by the context id stored in the frame's `hw_frames_ctx` buffer,
/// the `hwcontext_d3d11va` convention).
fn amf_frame_matches_ctx(frame: &AVFrame, ctx_id: u64) -> bool {
    match &frame.hw_frames_ctx {
        Some(b) => {
            let bytes = b.as_slice();
            if bytes.len() < 8 {
                return false;
            }
            let mut a = [0u8; 8];
            a.copy_from_slice(&bytes[..8]);
            u64::from_le_bytes(a) == ctx_id
        }
        None => false,
    }
}

/// C `(amf_uint16)(double)` on x86-64: `cvttsd2si` (out-of-range/NaN ->
/// `i64::MIN`) then truncation to the low 16 bits.  The C standard leaves
/// out-of-range double→unsigned conversions UB; this is what the C build
/// emits, reproduced bit-exactly.
fn c_cast_f64_u16(v: f64) -> u16 {
    let i = if v.is_nan() || v >= 9_223_372_036_854_775_808.0 || v < -9_223_372_036_854_775_808.0 {
        i64::MIN
    } else {
        v as i64
    };
    i as u16
}

/// C `(amf_uint32)(double)` on x86-64 (see [`c_cast_f64_u16`]).
fn c_cast_f64_u32(v: f64) -> u32 {
    let i = if v.is_nan() || v >= 9_223_372_036_854_775_808.0 || v < -9_223_372_036_854_775_808.0 {
        i64::MIN
    } else {
        v as i64
    };
    i as u32
}

/// `image_copy_plane()` (imgutils.c) — the slice-based row copy (the C
/// `memcpy` loop with signed linesizes; the x86-asm path is not ported).
fn image_copy_plane(
    dst: &mut [u8],
    dst_linesize: isize,
    src: &[u8],
    src_linesize: isize,
    bytewidth: usize,
    height: i32,
) {
    if dst.is_empty() || src.is_empty() {
        return;
    }
    debug_assert!(src_linesize.unsigned_abs() >= bytewidth);
    debug_assert!(dst_linesize.unsigned_abs() >= bytewidth);
    for y in 0..height.max(0) {
        let d = y as isize * dst_linesize;
        let s = y as isize * src_linesize;
        if d < 0 || s < 0 {
            continue;
        }
        let (d, s) = (d as usize, s as usize);
        if d + bytewidth <= dst.len() && s + bytewidth <= src.len() {
            dst[d..d + bytewidth].copy_from_slice(&src[s..s + bytewidth]);
        }
    }
}

/// The plane loop of `image_copy()` (imgutils.c), shared by
/// `av_image_copy()` / `av_image_copy2()`.  Returns the
/// `(plane, height, bytewidth)` triples the C loop visits, or `None` for
/// the palette branch / HWACCEL / invalid formats (the caller handles those
/// separately, exactly like C).
fn image_copy_planes(pix_fmt: i32, width: i32, height: i32) -> Option<Vec<(usize, i32, usize)>> {
    let desc = crate::pixdesc_data::av_pix_fmt_desc_get(pix_fmt)?;
    if desc.flags & crate::pixfmt::AV_PIX_FMT_FLAG_HWACCEL != 0 {
        return None;
    }
    if desc.flags & crate::pixfmt::AV_PIX_FMT_FLAG_PALETTE != 0 {
        return None;
    }
    let mut planes_nb = 0i32;
    for comp in desc.comp.iter().take(desc.nb_components.max(0) as usize) {
        planes_nb = planes_nb.max(comp.plane + 1);
    }
    let mut out = Vec::new();
    for i in 0..planes_nb.max(0) as usize {
        let bwidth = match av_image_get_linesize(pix_fmt, width, i) {
            Ok(b) => b,
            Err(_) => {
                av_log(None, AV_LOG_ERROR, "av_image_get_linesize failed\n");
                return None;
            }
        };
        if bwidth < 0 {
            av_log(None, AV_LOG_ERROR, "av_image_get_linesize failed\n");
            return None;
        }
        let h = if i == 1 || i == 2 {
            ceil_rshift(height as i64, desc.log2_chroma_h) as i32
        } else {
            height
        };
        out.push((i, h, bwidth as usize));
    }
    Some(out)
}

/// `av_hwdevice_get_type_name()` (hwcontext.c) — the local port (the
/// generic hwcontext module is not a dependency of this backend).
#[must_use]
pub fn av_hwdevice_get_type_name(type_: i32) -> Option<&'static str> {
    match type_ {
        0 => Some("none"),
        1 => Some("vdpau"),
        2 => Some("cuda"),
        3 => Some("vaapi"),
        4 => Some("dxva2"),
        5 => Some("qsv"),
        6 => Some("videotoolbox"),
        7 => Some("d3d11va"),
        8 => Some("drm"),
        9 => Some("opencl"),
        10 => Some("mediacodec"),
        11 => Some("vulkan"),
        12 => Some("d3d12va"),
        13 => Some("amf"),
        14 => Some("ohcodec"),
        _ => None,
    }
}

// ======================================================================
// libavutil/hwcontext_amf.c — functions
// ======================================================================

/// `static void amf_lock_default(void *opaque)`.
pub fn amf_lock_default(opaque: Option<&mut (dyn Any + Send + Sync)>) {
    if let Some(o) = opaque {
        if let Some(lock) = o.downcast_mut::<AmfLock>() {
            // The guard is held for the scope of the call (C: ff_mutex_lock).
            let guard = lock
                .inner
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            drop(guard);
        }
    }
}

/// `static void amf_unlock_default(void *opaque)`.
pub fn amf_unlock_default(opaque: Option<&mut (dyn Any + Send + Sync)>) {
    if let Some(o) = opaque {
        if let Some(lock) = o.downcast_mut::<AmfLock>() {
            drop(lock.inner.lock().unwrap_or_else(|poisoned| poisoned.into_inner()));
        }
    }
}

/// `AmfTraceWriter` (hwcontext_amf.c): the `av_log`-bridging trace writer.
/// The C struct is `{ vtblp, avctx, vtbl }`; the port keeps the log context
/// (C `avctx`, the `AVHWDeviceContext *` — the port logs with `None`, see
/// deviation 8) and implements [`AmfTraceWriter`].
pub struct AmfTraceWriterImpl {
    /// C `void *avctx` (the log context; `None` models the C pointer).
    pub avctx: Option<Box<dyn Any + Send + Sync>>,
}

impl std::fmt::Debug for AmfTraceWriterImpl {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AmfTraceWriterImpl")
            .field("avctx", &self.avctx.is_some())
            .finish_non_exhaustive()
    }
}

/// UTF-16 code units (C `wchar_t *` on Windows) to a lossy Rust string.
fn wide_to_string(w: &[u16]) -> String {
    String::from_utf16_lossy(w)
}

impl AmfTraceWriter for AmfTraceWriterImpl {
    /// `AMFTraceWriter_Write()`: `av_log(avctx, AV_LOG_DEBUG, "%ls: %ls", scope, message)`.
    fn write(&self, scope: &[u16], message: &[u16]) {
        av_log(
            None,
            AV_LOG_DEBUG,
            &format!("{}: {}", wide_to_string(scope), wide_to_string(message)),
        );
    }

    /// `AMFTraceWriter_Flush()`: empty.
    fn flush(&self) {}
}

/// `static AmfTraceWriter *amf_writer_alloc(void *avctx)`.
///
/// C returns NULL on `av_mallocz` failure; the crate's allocation is
/// infallible, so the port always returns `Some` (documented limit).
#[must_use]
pub fn amf_writer_alloc(avctx: Option<Box<dyn Any + Send + Sync>>) -> Option<Arc<dyn AmfTraceWriter>> {
    Some(Arc::new(AmfTraceWriterImpl { avctx }))
}

/// `static void amf_writer_free(void *opaque)`.
pub fn amf_writer_free(writer: Option<Arc<dyn AmfTraceWriter>>) {
    drop(writer);
}

/// `enum AMF_SURFACE_FORMAT av_av_to_amf_format(enum AVPixelFormat fmt)`.
#[must_use]
pub fn av_av_to_amf_format(fmt: i32) -> AmfSurfaceFormat {
    for entry in FORMAT_MAP {
        if entry.av_format == fmt {
            return entry.amf_format;
        }
    }
    AMF_SURFACE_UNKNOWN
}

/// `enum AVPixelFormat av_amf_to_av_format(enum AMF_SURFACE_FORMAT fmt)`.
#[must_use]
pub fn av_amf_to_av_format(fmt: AmfSurfaceFormat) -> i32 {
    for entry in FORMAT_MAP {
        if entry.amf_format == fmt {
            return entry.av_format;
        }
    }
    AV_PIX_FMT_NONE
}

/// `enum AMF_VIDEO_CONVERTER_COLOR_PROFILE_ENUM av_amf_get_color_profile(enum AVColorRange color_range, enum AVColorSpace color_space)`.
#[must_use]
pub fn av_amf_get_color_profile(color_range: i32, color_space: i32) -> AmfColorProfile {
    match color_space {
        AVCOL_SPC_SMPTE170M => {
            if color_range == AVCOL_RANGE_JPEG {
                AMF_VIDEO_CONVERTER_COLOR_PROFILE_FULL_601
            } else {
                AMF_VIDEO_CONVERTER_COLOR_PROFILE_601
            }
        }
        AVCOL_SPC_BT709 => {
            if color_range == AVCOL_RANGE_JPEG {
                AMF_VIDEO_CONVERTER_COLOR_PROFILE_FULL_709
            } else {
                AMF_VIDEO_CONVERTER_COLOR_PROFILE_709
            }
        }
        AVCOL_SPC_BT2020_NCL | AVCOL_SPC_BT2020_CL => {
            if color_range == AVCOL_RANGE_JPEG {
                AMF_VIDEO_CONVERTER_COLOR_PROFILE_FULL_2020
            } else {
                AMF_VIDEO_CONVERTER_COLOR_PROFILE_2020
            }
        }
        _ => AMF_VIDEO_CONVERTER_COLOR_PROFILE_UNKNOWN,
    }
}

/// `int av_amf_display_mastering_meta_to_hdrmeta(const AVMasteringDisplayMetadata *display_meta, AMFHDRMetadata *hdrmeta)`.
///
/// Both pointer parameters are `Option` (C checks both for NULL).
/// The C double→`amf_uint16`/`amf_uint32` casts are UB out of range; the
/// port reproduces the x86-64 `cvttsd2si` + truncation sequence
/// ([`c_cast_f64_u16`] / [`c_cast_f64_u32`]).
pub fn av_amf_display_mastering_meta_to_hdrmeta(
    display_meta: Option<&AVMasteringDisplayMetadata>,
    hdrmeta: Option<&mut AMFHDRMetadata>,
) -> i32 {
    // C: if (!display_meta || !hdrmeta) return AVERROR(EINVAL);
    let Some(display_meta) = display_meta else {
        return AVERROR_EINVAL;
    };
    let Some(hdrmeta) = hdrmeta else {
        return AVERROR_EINVAL;
    };

    if display_meta.has_luminance != 0 {
        const LUMA_DEN: u32 = 10000;
        // C: hdrmeta->maxMasteringLuminance = (amf_uint32)(luma_den * av_q2d(display_meta->max_luminance));
        hdrmeta.max_mastering_luminance =
            c_cast_f64_u32(LUMA_DEN as f64 * display_meta.max_luminance.q2d());
        // C: hdrmeta->minMasteringLuminance = FFMIN((amf_uint32)(luma_den * av_q2d(display_meta->min_luminance)), hdrmeta->maxMasteringLuminance);
        hdrmeta.min_mastering_luminance = c_cast_f64_u32(
            LUMA_DEN as f64 * display_meta.min_luminance.q2d(),
        )
        .min(hdrmeta.max_mastering_luminance);
    }

    if display_meta.has_primaries != 0 {
        const CHROMA_DEN: u32 = 50000;
        // C: FFMIN((amf_uint16)(chroma_den * av_q2d(...)), chroma_den)
        hdrmeta.red_primary[0] =
            c_cast_f64_u16(CHROMA_DEN as f64 * display_meta.display_primaries[0][0].q2d())
                .min(CHROMA_DEN as u16);
        hdrmeta.red_primary[1] =
            c_cast_f64_u16(CHROMA_DEN as f64 * display_meta.display_primaries[0][1].q2d())
                .min(CHROMA_DEN as u16);
        hdrmeta.green_primary[0] =
            c_cast_f64_u16(CHROMA_DEN as f64 * display_meta.display_primaries[1][0].q2d())
                .min(CHROMA_DEN as u16);
        hdrmeta.green_primary[1] =
            c_cast_f64_u16(CHROMA_DEN as f64 * display_meta.display_primaries[1][1].q2d())
                .min(CHROMA_DEN as u16);
        hdrmeta.blue_primary[0] =
            c_cast_f64_u16(CHROMA_DEN as f64 * display_meta.display_primaries[2][0].q2d())
                .min(CHROMA_DEN as u16);
        hdrmeta.blue_primary[1] =
            c_cast_f64_u16(CHROMA_DEN as f64 * display_meta.display_primaries[2][1].q2d())
                .min(CHROMA_DEN as u16);
        hdrmeta.white_point[0] =
            c_cast_f64_u16(CHROMA_DEN as f64 * display_meta.white_point[0].q2d())
                .min(CHROMA_DEN as u16);
        hdrmeta.white_point[1] =
            c_cast_f64_u16(CHROMA_DEN as f64 * display_meta.white_point[1].q2d())
                .min(CHROMA_DEN as u16);
    }

    0
}

/// `int av_amf_light_metadata_to_hdrmeta(const AVContentLightMetadata *light_meta, AMFHDRMetadata *hdrmeta)`.
///
/// Both pointer parameters are `Option` (C checks both for NULL).
pub fn av_amf_light_metadata_to_hdrmeta(
    light_meta: Option<&AVContentLightMetadata>,
    hdrmeta: Option<&mut AMFHDRMetadata>,
) -> i32 {
    // C: if (!light_meta || !hdrmeta) return AVERROR(EINVAL);
    let Some(light_meta) = light_meta else {
        return AVERROR_EINVAL;
    };
    let Some(hdrmeta) = hdrmeta else {
        return AVERROR_EINVAL;
    };

    // C: (amf_uint16)light_meta->MaxCLL — u32 -> u16 truncation (well-defined).
    hdrmeta.max_content_light_level = light_meta.max_cll as u16;
    hdrmeta.max_frame_average_light_level = light_meta.max_fall as u16;

    0
}

/// `int av_amf_extract_hdr_metadata(const AVFrame *frame, AMFHDRMetadata *hdrmeta)`.
///
/// Both pointer parameters are `Option` (C checks both for NULL).
pub fn av_amf_extract_hdr_metadata(
    frame: Option<&AVFrame>,
    hdrmeta: Option<&mut AMFHDRMetadata>,
) -> i32 {
    // C: if (!frame || !hdrmeta) return AVERROR(EINVAL);
    let Some(frame) = frame else {
        return AVERROR_EINVAL;
    };
    let Some(hdrmeta) = hdrmeta else {
        return AVERROR_EINVAL;
    };

    // C: AVContentLightMetadata *content_light = NULL;
    // C: AVMasteringDisplayMetadata *mastering_display = NULL;
    let mut mastering_display = false;
    let mut content_light = false;

    // C: sidedata = av_frame_get_side_data(frame, AV_FRAME_DATA_MASTERING_DISPLAY_METADATA);
    if let Some(sidedata) = av_frame_get_side_data(frame, frame_side_data::MASTERING_DISPLAY_METADATA) {
        // C: mastering_display = (AVMasteringDisplayMetadata *)sidedata->data;
        // (C casts without a size check; the port's from_bytes returns None
        // on a short buffer — documented deviation.)
        if let Some(meta) = AVMasteringDisplayMetadata::from_bytes(sidedata.data()) {
            // C: if (av_amf_display_mastering_meta_to_hdrmeta(mastering_display, hdrmeta) != 0)
            // C:     mastering_display = NULL;
            if av_amf_display_mastering_meta_to_hdrmeta(Some(&meta), Some(&mut *hdrmeta)) == 0 {
                mastering_display = true;
            }
        }
    }

    // C: sidedata = av_frame_get_side_data(frame, AV_FRAME_DATA_CONTENT_LIGHT_LEVEL);
    if let Some(sidedata) = av_frame_get_side_data(frame, frame_side_data::CONTENT_LIGHT_LEVEL) {
        if let Some(meta) = AVContentLightMetadata::from_bytes(sidedata.data()) {
            if av_amf_light_metadata_to_hdrmeta(Some(&meta), Some(&mut *hdrmeta)) == 0 {
                content_light = true;
            }
        }
    }

    // C: if (!mastering_display && !content_light) return AVERROR(ENODATA);
    if !mastering_display && !content_light {
        return AVERROR_ENODATA;
    }

    0
}

/// `int av_amf_attach_hdr_metadata(AVFrame *frame, const AMFHDRMetadata *hdrmeta)`.
///
/// Both pointer parameters are `Option` (C checks both for NULL).
///
/// **Upstream quirk preserved:** C sets `min_luminance` from
/// `hdrmeta->maxMasteringLuminance` (not `minMasteringLuminance`).
pub fn av_amf_attach_hdr_metadata(
    frame: Option<&mut AVFrame>,
    hdrmeta: Option<&AMFHDRMetadata>,
) -> i32 {
    // C: if (!hdrmeta || !frame) return AVERROR(EINVAL);
    let Some(frame) = frame else {
        return AVERROR_EINVAL;
    };
    let Some(hdrmeta) = hdrmeta else {
        return AVERROR_EINVAL;
    };

    const CHROMA_DEN: i32 = 50000;
    const LUMA_DEN: i32 = 10000;

    // C: AVMasteringDisplayMetadata *mastering = av_mastering_display_metadata_create_side_data(frame);
    // C: if (!mastering) return AVERROR(ENOMEM);
    {
        let mastering = match av_mastering_display_metadata_create_side_data(frame) {
            Some(m) => m,
            None => return AVERROR_ENOMEM,
        };
        // C writes the fields through the payload pointer; the port builds
        // the struct and encodes it into the side-data buffer (the C
        // payload is exactly the #[repr(C)] struct, see
        // mastering_display_metadata.rs).
        let mut meta = AVMasteringDisplayMetadata::default();
        meta.display_primaries[0][0] = AVRational::make_q(hdrmeta.red_primary[0] as i32, CHROMA_DEN);
        meta.display_primaries[0][1] = AVRational::make_q(hdrmeta.red_primary[1] as i32, CHROMA_DEN);
        meta.display_primaries[1][0] = AVRational::make_q(hdrmeta.green_primary[0] as i32, CHROMA_DEN);
        meta.display_primaries[1][1] = AVRational::make_q(hdrmeta.green_primary[1] as i32, CHROMA_DEN);
        meta.display_primaries[2][0] = AVRational::make_q(hdrmeta.blue_primary[0] as i32, CHROMA_DEN);
        meta.display_primaries[2][1] = AVRational::make_q(hdrmeta.blue_primary[1] as i32, CHROMA_DEN);
        meta.white_point[0] = AVRational::make_q(hdrmeta.white_point[0] as i32, CHROMA_DEN);
        meta.white_point[1] = AVRational::make_q(hdrmeta.white_point[1] as i32, CHROMA_DEN);
        // C: mastering->max_luminance = av_make_q(hdrmeta->maxMasteringLuminance, luma_den);
        meta.max_luminance = AVRational::make_q(hdrmeta.max_mastering_luminance as i32, LUMA_DEN);
        // C: mastering->min_luminance = av_make_q(hdrmeta->maxMasteringLuminance, luma_den);
        // (upstream bug: maxMasteringLuminance for BOTH fields — preserved)
        meta.min_luminance = AVRational::make_q(hdrmeta.max_mastering_luminance as i32, LUMA_DEN);
        meta.has_luminance = 1;
        meta.has_primaries = 1;
        // The create_side_data helper already zeroed + defaulted the
        // payload; overwrite it with the full struct (all C fields are set).
        meta.write_to(mastering.buf.make_mut());
    }

    // C: if (hdrmeta->maxContentLightLevel) { ... }
    if hdrmeta.max_content_light_level != 0 {
        // C: AVContentLightMetadata *light = av_content_light_metadata_create_side_data(frame);
        // C: if (!light) return AVERROR(ENOMEM);
        let light = match av_content_light_metadata_create_side_data(frame) {
            Some(l) => l,
            None => return AVERROR_ENOMEM,
        };
        // C: light->MaxCLL = hdrmeta->maxContentLightLevel;  (u16 -> u32)
        // C: light->MaxFALL = hdrmeta->maxFrameAverageLightLevel;
        let buf = light.buf.make_mut();
        buf[0..4].copy_from_slice(&(hdrmeta.max_content_light_level as u32).to_ne_bytes());
        buf[4..8].copy_from_slice(&(hdrmeta.max_frame_average_light_level as u32).to_ne_bytes());
    }

    0
}

/// `static int amf_frames_get_constraints(AVHWDeviceContext *ctx, const void *hwconfig, AVHWFramesConstraints *constraints)`.
pub fn amf_frames_get_constraints(
    _ctx: &mut AVHWDeviceContext,
    _hwconfig: Option<&(dyn Any + Send + Sync)>,
    constraints: &mut AVHWFramesConstraints,
) -> i32 {
    // C: constraints->valid_sw_formats = av_malloc_array(FF_ARRAY_ELEMS(supported_formats) + 1, ...);
    let mut valid_sw_formats = match av_malloc_array_i32(SUPPORTED_FORMATS.len() + 1) {
        Some(v) => v,
        None => return AVERROR_ENOMEM,
    };
    for (i, &fmt) in SUPPORTED_FORMATS.iter().enumerate() {
        valid_sw_formats[i] = fmt;
    }
    valid_sw_formats[SUPPORTED_FORMATS.len()] = AV_PIX_FMT_NONE;
    constraints.valid_sw_formats = Some(valid_sw_formats);

    // C: constraints->valid_hw_formats = av_malloc_array(2, ...);
    // (C leaks valid_sw_formats on this failure; the port leaves the
    // already-assigned field in place — same observable state.)
    let mut valid_hw_formats = match av_malloc_array_i32(2) {
        Some(v) => v,
        None => return AVERROR_ENOMEM,
    };
    valid_hw_formats[0] = AV_PIX_FMT_AMF_SURFACE;
    valid_hw_formats[1] = AV_PIX_FMT_NONE;
    constraints.valid_hw_formats = Some(valid_hw_formats);

    0
}

/// `static void amf_dummy_free(void *opaque, uint8_t *data)`.
pub fn amf_dummy_free(_opaque: Option<&mut (dyn Any + Send + Sync)>, _data: Vec<u8>) {}

/// `static AVBufferRef *amf_pool_alloc(void *opaque, size_t size)`.
///
/// C: `av_buffer_create(NULL, 0, amf_dummy_free, hwfc, AV_BUFFER_FLAG_READONLY)`
/// — an empty READONLY buffer whose opaque is the `AVHWFramesContext *`.
/// The port stores an [`AmfPoolOpaque`] snapshot (the C pointer identity is
/// not observable in safe Rust).
pub fn amf_pool_alloc(
    opaque: Option<&mut (dyn Any + Send + Sync)>,
    _size: usize,
) -> Option<AVBufferRef> {
    let _ = opaque; // C only uses hwfc for the error log.
    let buf_opaque: Box<dyn Any + Send + Sync> = Box::new(AmfPoolOpaque { ctx_id: 0 });
    match av_buffer_create(
        Vec::new(),
        Some(amf_dummy_free),
        Some(buf_opaque),
        AV_BUFFER_FLAG_READONLY,
    ) {
        Some(buf) => Some(buf),
        None => {
            // C: av_log(hwfc, AV_LOG_ERROR, "Failed to create buffer for AMF context.\n");
            av_log(
                None,
                AV_LOG_ERROR,
                "Failed to create buffer for AMF context.\n",
            );
            None
        }
    }
}

/// `static int amf_frames_init(AVHWFramesContext *ctx)`.
///
/// Note: C does NOT check the `av_buffer_pool_init2` result — a failed pool
/// leaves `pool_internal` NULL and still returns 0 (preserved).
pub fn amf_frames_init(ctx: &mut AVHWFramesContext) -> i32 {
    // C: for (i = 0; i < FF_ARRAY_ELEMS(supported_formats); i++)
    // C:     if (ctx->sw_format == supported_formats[i]) break;
    let supported = SUPPORTED_FORMATS.contains(&ctx.sw_format);
    if !supported {
        // C: av_log(ctx, AV_LOG_ERROR, "Pixel format '%s' is not supported\n", av_get_pix_fmt_name(ctx->sw_format));
        av_log(
            None,
            AV_LOG_ERROR,
            &format!(
                "Pixel format '{}' is not supported\n",
                pix_fmt_name_or_null(ctx.sw_format)
            ),
        );
        return AVERROR_ENOSYS;
    }

    // C: ffhwframesctx(ctx)->pool_internal =
    // C:     av_buffer_pool_init2(sizeof(AMFSurface), ctx, &amf_pool_alloc, NULL);
    let pool_opaque: Option<Box<dyn Any + Send + Sync>> = Some(Box::new(AmfPoolOpaque { ctx_id: ctx.id }));
    let alloc: AVBufferPoolAlloc2 = amf_pool_alloc;
    ctx.pool_internal = av_buffer_pool_init2(AMF_SURFACE_SIZE, pool_opaque, alloc, None).map(Arc::new);

    0
}

/// Core glue (hwcontext.c `av_hwframe_ctx_init()` tail, provisional):
/// `if (ctxi->pool_internal && !ctx->pool) ctx->pool = ctxi->pool_internal;`.
///
/// The AMF backend's [`amf_frames_init`] only fills `pool_internal`
/// (exactly like C); the core adopts it as the public `pool`.  Callers drive
/// the two-step flow explicitly: `amf_frames_init(ctx)` then
/// `amf_frames_ctx_adopt_pool(ctx)`.
pub fn amf_frames_ctx_adopt_pool(ctx: &mut AVHWFramesContext) {
    if ctx.pool.is_none() {
        ctx.pool = ctx.pool_internal.clone();
    }
}

/// `static int amf_get_buffer(AVHWFramesContext *ctx, AVFrame *frame)`.
///
/// The C `frame->data[0] = frame->buf[0]->data` is the empty pool buffer's
/// NULL data pointer; the port leaves `data_offset[0] = 0` (the surface is
/// attached later by [`amf_transfer_data_to`] / a decoder, in
/// `frame.opaque`, see deviation 4).
pub fn amf_get_buffer(ctx: &mut AVHWFramesContext, frame: &mut AVFrame) -> i32 {
    // C: frame->buf[0] = av_buffer_pool_get(ctx->pool);
    let pool = match ctx.pool.as_ref() {
        Some(p) => p,
        // C: av_buffer_pool_get(NULL) returns NULL.
        None => return AVERROR_ENOMEM,
    };
    let Some(buf) = av_buffer_pool_get(pool) else {
        // C: if (!frame->buf[0]) return AVERROR(ENOMEM);
        return AVERROR_ENOMEM;
    };
    // C: frame->data[0] = frame->buf[0]->data;
    // (the pool buffer is empty; the port copies its bytes into the frame
    // crate's AVBuffer — pool recycling is not modelled, see the drm port)
    frame.buf[0] = Some(AVBuffer::from_bytes(buf.data()));
    frame.data_offset[0] = 0;
    // C: frame->format  = AV_PIX_FMT_AMF_SURFACE;
    frame.format = AV_PIX_FMT_AMF_SURFACE;
    // C: frame->width   = ctx->width;
    frame.width = ctx.width;
    // C: frame->height  = ctx->height;
    frame.height = ctx.height;
    0
}

/// `static int amf_transfer_get_formats(AVHWFramesContext *ctx, enum AVHWFrameTransferDirection dir, enum AVPixelFormat **formats)`.
pub fn amf_transfer_get_formats(
    _ctx: &mut AVHWFramesContext,
    _dir: AVHWFrameTransferDirection,
    formats: &mut Option<Vec<i32>>,
) -> i32 {
    // C: fmts = av_malloc_array(FF_ARRAY_ELEMS(supported_transfer_formats), sizeof(*fmts));
    let mut fmts = match av_malloc_array_i32(SUPPORTED_TRANSFER_FORMATS.len()) {
        Some(v) => v,
        None => return AVERROR_ENOMEM,
    };
    // C: for (i = 0; i < FF_ARRAY_ELEMS(supported_transfer_formats); i++)
    // C:     fmts[i] = supported_transfer_formats[i];
    fmts.copy_from_slice(SUPPORTED_TRANSFER_FORMATS);
    // C: *formats = fmts;
    *formats = Some(fmts);
    0
}

/// `static void amf_free_amfsurface(void *opaque, uint8_t *data)` — modelled
/// by [`AmfSurfaceOwner::drop`] (the C free callback runs `Release`).
///
/// `static int amf_transfer_data_to(AVHWFramesContext *ctx, AVFrame *dst, const AVFrame *src)`.
pub fn amf_transfer_data_to(
    ctx: &mut AVHWFramesContext,
    dst: &mut AVFrame,
    src: &AVFrame,
) -> i32 {
    // C: AMFSurface* surface = (AMFSurface*)dst->data[0];
    let surface = dst
        .opaque
        .get::<AmfSurfaceOwner>()
        .map(|owner| owner.0.clone());
    // C: int w = FFMIN(dst->width,  src->width);
    let w = dst.width.min(src.width);
    // C: int h = FFMIN(dst->height, src->height);
    let h = dst.height.min(src.height);

    // C: if (dst->hw_frames_ctx->data != (uint8_t *)ctx || src->format != ctx->sw_format)
    // C:     return AVERROR(EINVAL);
    if !amf_frame_matches_ctx(dst, ctx.id) || src.format != ctx.sw_format {
        return AVERROR_EINVAL;
    }

    let surface = match surface {
        Some(surface) => surface,
        None => {
            // C: AVHWDeviceContext *hwdev_ctx = ctx->device_ctx;
            // C: AVAMFDeviceContext *amf_device_ctx = (AVAMFDeviceContext *)hwdev_ctx->hwctx;
            let device = ctx
                .device_ctx
                .clone()
                .expect("device_ctx must be set (C would NULL-deref)");
            let amf_device_ctx = device_priv(&device);
            // C: AMF_SURFACE_FORMAT format = av_av_to_amf_format(ctx->sw_format);
            let format = av_av_to_amf_format(ctx.sw_format);
            let context = amf_device_ctx
                .context
                .clone()
                .expect("context must be set (C would NULL-deref)");
            // C: res = amf_device_ctx->context->pVtbl->AllocSurface(amf_device_ctx->context, AMF_MEMORY_HOST, format, dst->width, dst->height, &surface);
            let mut new_surface: Option<Arc<dyn AmfSurface>> = None;
            let res = context.alloc_surface(
                AMF_MEMORY_HOST,
                format,
                dst.width,
                dst.height,
                &mut new_surface,
            );
            // C: AMF_RETURN_IF_FALSE(ctx, res == AMF_OK, AVERROR(ENOMEM), "AllocSurface() failed  with error %d\n", res);
            if res != AMF_OK {
                av_log(
                    None,
                    AV_LOG_ERROR,
                    &format!("AllocSurface() failed  with error {}\n", res),
                );
                return AVERROR_ENOMEM;
            }
            let surface = new_surface.expect("AllocSurface(AMF_OK) must set the surface");
            // C: dst->data[0] = (uint8_t *)surface;
            // C: dst->buf[1] = av_buffer_create((uint8_t *)surface, sizeof(surface), amf_free_amfsurface, NULL, AV_BUFFER_FLAG_READONLY);
            // Port: the owning Arc (Release-on-drop) lives in dst.opaque.
            dst.opaque = AVOpaque::new(AmfSurfaceOwner(surface.clone()));
            // C: AMF_RETURN_IF_FALSE(ctx, !!dst->buf[1], AVERROR(ENOMEM), "av_buffer_create for amf surface failed.");
            // (the crate's AVBuffer is infallible; the C path is unreachable)
            surface
        }
    };

    // C: planes = (int)surface->pVtbl->GetPlanesCount(surface);
    let planes = surface.get_planes_count();
    // C: av_assert0(planes < FF_ARRAY_ELEMS(dst_data));  (4)
    assert!(
        planes < 4,
        "av_assert0: planes < FF_ARRAY_ELEMS(dst_data) (AMF surface has >= 4 planes)"
    );

    // C: for (i = 0; i < planes; i++) { plane = GetPlaneAt(i); dst_data[i] = GetNative(plane); dst_linesize[i] = GetHPitch(plane); }
    // C: av_image_copy2(dst_data, dst_linesize, src->data, src->linesize, src->format, w, h);
    amf_copy_to_surface(&surface, src, w, h);

    0
}

/// The `av_image_copy2(dst_data, dst_linesize, src->data, src->linesize, src->format, w, h)`
/// of `amf_transfer_data_to` — the plane loop applied to the surface's
/// planes (each plane is locked while its rows are copied).
fn amf_copy_to_surface(surface: &Arc<dyn AmfSurface>, src: &AVFrame, w: i32, h: i32) {
    let Some(plane_info) = image_copy_planes(src.format, w, h) else {
        return;
    };
    let planes = surface.get_planes_count();
    for (i, plane_h, bytewidth) in plane_info {
        if i >= planes {
            // C: dst_data[i] is uninitialized for i >= GetPlanesCount()
            // (upstream UB); the port stops at the surface's plane count.
            break;
        }
        let Some(plane) = surface.get_plane_at(i as AmfSize) else {
            break;
        };
        let data = plane.get_native();
        let linesize = plane.get_h_pitch();
        let src_plane = src.plane(i);
        let src_linesize = src.linesize[i];
        let mut guard = data.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        image_copy_plane(
            guard.as_mut_slice(),
            linesize as isize,
            src_plane,
            src_linesize as isize,
            bytewidth,
            plane_h,
        );
    }
}

/// `static int amf_transfer_data_from(AVHWFramesContext *ctx, AVFrame *dst, const AVFrame *src)`.
pub fn amf_transfer_data_from(
    ctx: &mut AVHWFramesContext,
    dst: &mut AVFrame,
    src: &AVFrame,
) -> i32 {
    // C: AMFSurface* surface = (AMFSurface*)src->data[0];
    let surface = src
        .opaque
        .get::<AmfSurfaceOwner>()
        .map(|owner| owner.0.clone());
    // C: int w = FFMIN(dst->width,  src->width);
    let w = dst.width.min(src.width);
    // C: int h = FFMIN(dst->height, src->height);
    let h = dst.height.min(src.height);

    // C: if (src->hw_frames_ctx->data != (uint8_t *)ctx || dst->format != ctx->sw_format)
    // C:     return AVERROR(EINVAL);
    if !amf_frame_matches_ctx(src, ctx.id) || dst.format != ctx.sw_format {
        return AVERROR_EINVAL;
    }

    // C dereferences surface unconditionally (NULL-deref UB); the port
    // returns EINVAL instead (documented).
    let Some(surface) = surface else {
        return AVERROR_EINVAL;
    };

    // C: ret = surface->pVtbl->Convert(surface, AMF_MEMORY_HOST);
    let ret = surface.convert(AMF_MEMORY_HOST);
    // C: AMF_RETURN_IF_FALSE(ctx, ret == AMF_OK, AVERROR_UNKNOWN, "Convert(amf::AMF_MEMORY_HOST) failed with error %d\n", AVERROR_UNKNOWN);
    // (upstream quirk: the log prints AVERROR_UNKNOWN, not the AMF result —
    // preserved)
    if ret != AMF_OK {
        av_log(
            None,
            AV_LOG_ERROR,
            &format!(
                "Convert(amf::AMF_MEMORY_HOST) failed with error {}\n",
                AVERROR_UNKNOWN
            ),
        );
        return AVERROR_UNKNOWN;
    }

    // C: planes = (int)surface->pVtbl->GetPlanesCount(surface);
    let planes = surface.get_planes_count();
    // C: av_assert0(planes < FF_ARRAY_ELEMS(src_data));  (4)
    assert!(
        planes < 4,
        "av_assert0: planes < FF_ARRAY_ELEMS(src_data) (AMF surface has >= 4 planes)"
    );

    // C: for (i = 0; i < planes; i++) { plane = GetPlaneAt(i); src_data[i] = GetNative(plane); src_linesize[i] = GetHPitch(plane); }
    // C: av_image_copy2(dst->data, dst->linesize, src_data, src_linesize, dst->format, w, h);
    amf_copy_from_surface(dst, &surface, w, h);

    0
}

/// The `av_image_copy2(dst->data, dst->linesize, src_data, src_linesize, dst->format, w, h)`
/// of `amf_transfer_data_from`.
fn amf_copy_from_surface(dst: &mut AVFrame, surface: &Arc<dyn AmfSurface>, w: i32, h: i32) {
    let Some(plane_info) = image_copy_planes(dst.format, w, h) else {
        return;
    };
    let planes = surface.get_planes_count();
    for (i, plane_h, bytewidth) in plane_info {
        if i >= planes {
            break;
        }
        let Some(plane) = surface.get_plane_at(i as AmfSize) else {
            break;
        };
        let data = plane.get_native();
        let linesize = plane.get_h_pitch();
        let guard = data.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        let dst_linesize = dst.linesize[i];
        let dst_plane = dst.plane_mut(i);
        image_copy_plane(
            dst_plane,
            dst_linesize as isize,
            guard.as_slice(),
            linesize as isize,
            bytewidth,
            plane_h,
        );
    }
}

/// `static void amf_device_uninit(AVHWDeviceContext *device_ctx)`.
pub fn amf_device_uninit(device_ctx: &mut AVHWDeviceContext) {
    let amf_ctx = device_priv_mut(device_ctx);
    // C: AMF_RESULT res = AMF_NOT_INITIALIZED;
    // C: AMFTrace *trace;
    let mut res = AMF_NOT_INITIALIZED;
    let mut trace: Option<Arc<dyn AmfTrace>> = None;

    // C: if (amf_ctx->context) { Terminate(context); Release(context); amf_ctx->context = NULL; }
    if let Some(context) = amf_ctx.context.take() {
        // C: amf_ctx->context->pVtbl->Terminate(amf_ctx->context);
        let _ = context.terminate();
        // C: amf_ctx->context->pVtbl->Release(amf_ctx->context);
        let _ = context.release();
    }

    // C: if (amf_ctx->factory) res = amf_ctx->factory->pVtbl->GetTrace(amf_ctx->factory, &trace);
    if let Some(factory) = amf_ctx.factory.as_ref() {
        res = factory.get_trace(&mut trace);
    }

    // C: if (res == AMF_OK) trace->pVtbl->UnregisterWriter(trace, FFMPEG_AMF_WRITER_ID);
    if res == AMF_OK {
        // C: trace is used unconditionally (NULL-deref UB if GetTrace
        // returned AMF_OK without setting it); the port skips.
        if let Some(trace) = trace {
            trace.unregister_writer(FFMPEG_AMF_WRITER_ID);
        }
    }

    // C: if (amf_ctx->library) { dlclose(amf_ctx->library); amf_ctx->library = NULL; }
    if amf_ctx.library.is_some() {
        let library = amf_ctx.library.take();
        if let Some(unload) = amf_dlclose() {
            unload(library);
        }
    }

    // C: if (amf_ctx->trace_writer) amf_writer_free(amf_ctx->trace_writer);
    if let Some(writer) = amf_ctx.trace_writer.take() {
        amf_writer_free(Some(writer));
    }

    // C: if (amf_ctx->lock_ctx == amf_lock_default) { ... }
    //
    // **Upstream quirk (preserved):** C compares the DATA pointer
    // `lock_ctx` with the FUNCTION pointer `amf_lock_default` — never true
    // in practice (code vs heap address), so the mutex is never destroyed
    // and `lock`/`unlock` are never cleared.  The port reproduces the
    // raw-address comparison literally; the cleanup branch is dead code.
    let lock_ctx_addr = amf_ctx.lock_ctx.as_ref().map(|b| {
        let p: &dyn Any = &**b;
        p as *const dyn Any as *const u8 as usize
    });
    if lock_ctx_addr == Some(amf_lock_default as *const () as usize) {
        // C: ff_mutex_destroy((AVMutex*)amf_ctx->lock_ctx);
        // C: av_freep(&amf_ctx->lock_ctx);
        amf_ctx.lock_ctx = None;
        // C: amf_ctx->lock = NULL;
        amf_ctx.lock = None;
        // C: amf_ctx->unlock = NULL;
        amf_ctx.unlock = None;
    }

    // C: amf_ctx->version = 0;
    amf_ctx.version = 0;
}

/// `enum AMF_MEMORY_TYPE av_amf_get_memory_type(AVAMFDeviceContext *amf_ctx)`.
///
/// C reads `amf_ctx->context` *before* the `!amf_ctx` check (NULL-deref
/// UB); the port checks first (documented deviation).
pub fn av_amf_get_memory_type(amf_ctx: Option<&AVAMFDeviceContext>) -> AmfMemoryType {
    // C: if (!amf_ctx) return AMF_MEMORY_UNKNOWN;
    let Some(amf_ctx) = amf_ctx else {
        return AMF_MEMORY_UNKNOWN;
    };
    let context = amf_ctx
        .context
        .clone()
        .expect("context must be set (C would NULL-deref)");

    // #ifdef _WIN32
    // C: if (AMF_IFACE_CALL(context, QueryInterface, &guid2, (void**)&context2) == AMF_OK)
    let mut context2: Option<AmfInterfaceRef> = None;
    if context.query_interface(&IID_AMFContext2, &mut context2) == AMF_OK {
        let Some(AmfInterfaceRef::Context2(context2)) = context2 else {
            panic!("QueryInterface(IID_AMFContext2) returned the wrong variant (C type-confusion UB)");
        };
        // C: device = AMF_IFACE_CALL(context2, GetDX12Device, AMF_DX12);
        let device = context2.get_dx12_device(AMF_DX12);
        // C: AMF_IFACE_CALL(context2, Release);
        let _ = context2.release();
        // C: if (device) return AMF_MEMORY_DX12;
        if !device.is_null() {
            return AMF_MEMORY_DX12;
        }
    }

    // C: if (AMF_IFACE_CALL(context, GetDX11Device, AMF_DX11_1)) return AMF_MEMORY_DX11;
    if !context.get_dx11_device(AMF_DX11_1).is_null() {
        return AMF_MEMORY_DX11;
    }

    // C: if (AMF_IFACE_CALL(context, GetDX9Device, AMF_DX9)) return AMF_MEMORY_DX9;
    if !context.get_dx9_device(AMF_DX9).is_null() {
        return AMF_MEMORY_DX9;
    }
    // #endif

    // C: if (AMF_IFACE_CALL(context, QueryInterface, &guid1, (void**)&context1) != AMF_OK)
    // C:     return AMF_MEMORY_UNKNOWN;
    let mut context1: Option<AmfInterfaceRef> = None;
    if context.query_interface(&IID_AMFContext1, &mut context1) != AMF_OK {
        return AMF_MEMORY_UNKNOWN;
    }
    let Some(AmfInterfaceRef::Context1(context1)) = context1 else {
        panic!("QueryInterface(IID_AMFContext1) returned the wrong variant (C type-confusion UB)");
    };

    // C: device = AMF_IFACE_CALL(context1, GetVulkanDevice);
    let device = context1.get_vulkan_device();
    // C: AMF_IFACE_CALL(context1, Release);
    let _ = context1.release();
    // C: if (device) return AMF_MEMORY_VULKAN;
    if !device.is_null() {
        return AMF_MEMORY_VULKAN;
    }

    AMF_MEMORY_UNKNOWN
}

/// `static int amf_device_init(AVHWDeviceContext *ctx)`.
pub fn amf_device_init(ctx: &mut AVHWDeviceContext) -> i32 {
    let amf_ctx = device_priv_mut(ctx);

    // C: if (!amf_ctx->lock) {
    if amf_ctx.lock.is_none() {
        // C: amf_ctx->lock_ctx = av_mallocz(sizeof(AVMutex));
        // C: if (!amf_ctx->lock_ctx) return AVERROR(ENOMEM);
        // (the crate's allocation is infallible; the C NULL path is
        // unreachable — documented)
        amf_ctx.lock_ctx = Some(Box::new(AmfLock::new()));
        // C: ff_mutex_init((AVMutex*)amf_ctx->lock_ctx, NULL);
        // (AmfLock::new initialises the mutex)
        // C: amf_ctx->lock   = amf_lock_default;
        amf_ctx.lock = Some(amf_lock_default);
        // C: amf_ctx->unlock = amf_unlock_default;
        amf_ctx.unlock = Some(amf_unlock_default);
    }

    // C: if (av_amf_get_memory_type(amf_ctx) != AMF_MEMORY_UNKNOWN) {
    // C:     av_log(ctx, AV_LOG_VERBOSE, "AMF is already initialized, skipping init.\n");
    // C:     return 0;
    // C: }
    if av_amf_get_memory_type(Some(amf_ctx)) != AMF_MEMORY_UNKNOWN {
        av_log(
            None,
            AV_LOG_VERBOSE,
            "AMF is already initialized, skipping init.\n",
        );
        return 0;
    }

    // C: AMFContext *context = amf_ctx->context;  (read at the top of the C
    // function; the port reads it here — same observable behaviour)
    let context = amf_ctx
        .context
        .clone()
        .expect("context must be set (C would NULL-deref)");

    // #ifdef _WIN32
    // C: res = AMF_IFACE_CALL(context, InitDX11, NULL, AMF_DX11_1);
    let mut res = context.init_dx11(ptr::null_mut(), AMF_DX11_1);
    if res == AMF_OK {
        // C: av_log(ctx, AV_LOG_VERBOSE, "Successfully initialized AMF via D3D11.\n");
        av_log(None, AV_LOG_VERBOSE, "Successfully initialized AMF via D3D11.\n");
        return 0;
    }

    // C: res = AMF_IFACE_CALL(context, QueryInterface, &guid2, (void**)&context2);
    let mut context2: Option<AmfInterfaceRef> = None;
    res = context.query_interface(&IID_AMFContext2, &mut context2);
    if res == AMF_OK {
        let Some(AmfInterfaceRef::Context2(context2)) = context2 else {
            panic!("QueryInterface(IID_AMFContext2) returned the wrong variant (C type-confusion UB)");
        };
        // C: res = AMF_IFACE_CALL(context2, InitDX12, NULL, AMF_DX12);
        res = context2.init_dx12(ptr::null_mut(), AMF_DX12);
        // C: AMF_IFACE_CALL(context2, Release);
        let _ = context2.release();
        if res == AMF_OK {
            // C: av_log(ctx, AV_LOG_VERBOSE, "Successfully initialized AMF via D3D12.\n");
            av_log(None, AV_LOG_VERBOSE, "Successfully initialized AMF via D3D12.\n");
            return 0;
        }
    } else {
        // C: av_log(ctx, AV_LOG_VERBOSE, "QueryInterface(AMFContext2) failed with error %d, trying older D3D APIs...\n", res);
        av_log(
            None,
            AV_LOG_VERBOSE,
            &format!(
                "QueryInterface(AMFContext2) failed with error {}, trying older D3D APIs...\n",
                res
            ),
        );
    }

    // C: res = AMF_IFACE_CALL(context, InitDX9, NULL);
    res = context.init_dx9(ptr::null_mut());
    if res == AMF_OK {
        // C: av_log(ctx, AV_LOG_VERBOSE, "Successfully initialized AMF via D3D9.\n");
        av_log(None, AV_LOG_VERBOSE, "Successfully initialized AMF via D3D9.\n");
        return 0;
    }

    // C: av_log(ctx, AV_LOG_WARNING, "AMF failed to initialize with any of supported versions of DirectX, trying Vulkan instead...\n");
    av_log(
        None,
        AV_LOG_WARNING,
        "AMF failed to initialize with any of supported versions of DirectX, trying Vulkan instead...\n",
    );
    // #endif

    // C: res = AMF_IFACE_CALL(context, QueryInterface, &guid1, (void**)&context1);
    let mut context1: Option<AmfInterfaceRef> = None;
    res = context.query_interface(&IID_AMFContext1, &mut context1);
    if res != AMF_OK {
        // C: av_log(ctx, AV_LOG_ERROR, "QueryInterface(AMFContext1) failed with error %d\n", res);
        av_log(
            None,
            AV_LOG_ERROR,
            &format!("QueryInterface(AMFContext1) failed with error {}\n", res),
        );
        return AVERROR_UNKNOWN;
    }
    let Some(AmfInterfaceRef::Context1(context1)) = context1 else {
        panic!("QueryInterface(IID_AMFContext1) returned the wrong variant (C type-confusion UB)");
    };

    // C: res = AMF_IFACE_CALL(context1, InitVulkan, NULL);
    res = context1.init_vulkan(ptr::null_mut());
    // C: AMF_IFACE_CALL(context1, Release);
    let _ = context1.release();

    if res == AMF_OK {
        // C: av_log(ctx, AV_LOG_VERBOSE, "Successfully initialized AMF via Vulkan.\n");
        av_log(None, AV_LOG_VERBOSE, "Successfully initialized AMF via Vulkan.\n");
    } else {
        if res == AMF_NOT_SUPPORTED {
            // C: av_log(ctx, AV_LOG_ERROR, "AMF via Vulkan is not supported on the given device.\n");
            av_log(
                None,
                AV_LOG_ERROR,
                "AMF via Vulkan is not supported on the given device.\n",
            );
        } else {
            // C: av_log(ctx, AV_LOG_ERROR, "Failed to initialize AMF via Vulkan, error %d\n", res);
            av_log(
                None,
                AV_LOG_ERROR,
                &format!("Failed to initialize AMF via Vulkan, error {}\n", res),
            );
        }
        return AVERROR_ENOSYS;
    }

    0
}

// ----------------------------------------------------------------------
// Dynamic loading model (dlopen / dlsym / dlclose) — see the module docs.
// ----------------------------------------------------------------------

/// `AMFInit_Fn`: `AMF_RESULT AMF_CDECL_CALL (*)(amf_uint64 version, AMFFactory **ppFactory)`.
pub type AmfInitFn = extern "C" fn(AmfUint64, &mut Option<Arc<dyn AmfFactory>>) -> AmfResult;
/// `AMFQueryVersion_Fn`: `AMF_RESULT AMF_CDECL_CALL (*)(amf_uint64 *pVersion)`.
pub type AmfQueryVersionFn = extern "C" fn(&mut AmfUint64) -> AmfResult;

/// The two stages of [`amf_load_library`]'s dynamic load, exactly as the C
/// code performs them:
/// * `library: None` — `dlopen(AMF_DLL_NAMEA)` returned NULL.
/// * `init_fun: None` — `dlsym(handle, "AMFInit")` returned NULL.
/// * `version_fun: None` — `dlsym(handle, "AMFQueryVersion")` returned NULL.
/// * both `Some` — success (the port then calls them itself).
#[derive(Debug, Default)]
pub struct AmfLibraryLoad {
    /// `dlopen` result: the opaque library handle (`None` on failure).
    pub library: Option<Box<dyn Any + Send + Sync>>,
    /// `dlsym(handle, "AMFInit")` result.
    pub init_fun: Option<AmfInitFn>,
    /// `dlsym(handle, "AMFQueryVersion")` result.
    pub version_fun: Option<AmfQueryVersionFn>,
}

/// The `dlopen(AMF_DLL_NAMEA, RTLD_NOW | RTLD_LOCAL)` + two `dlsym` calls
/// of [`amf_load_library`], modeled as a safe hook.  With no loader
/// installed the load fails like a host without `amfrt64.dll`.
pub type AmfLoader = fn() -> AmfLibraryLoad;
/// The `dlclose(amf_ctx->library)` of [`amf_device_uninit`], modeled as a
/// safe hook (symmetric with [`AmfLoader`]).
pub type AmfUnloader = fn(Option<Box<dyn Any + Send + Sync>>);

static AMF_LOADER: Mutex<Option<AmfLoader>> = Mutex::new(None);
static AMF_UNLOADER: Mutex<Option<AmfUnloader>> = Mutex::new(None);

/// Install the process-wide AMF dynamic loader (C: the real `dlopen` /
/// `dlsym`).  `None` restores the default (a failed `dlopen`).
pub fn set_amf_loader(loader: Option<AmfLoader>) {
    *AMF_LOADER
        .lock()
        .expect("amf loader lock") = loader;
}

/// Install the process-wide AMF `dlclose` hook.  `None` restores the
/// default (the handle is dropped without an unload side effect).
pub fn set_amf_unloader(unloader: Option<AmfUnloader>) {
    *AMF_UNLOADER
        .lock()
        .expect("amf unloader lock") = unloader;
}

/// The installed loader, or the default failed `dlopen`.
fn amf_dlopen_dlsym() -> AmfLibraryLoad {
    // Copy the fn pointer out before calling: a loader that (re-)installs
    // itself must not deadlock on the non-reentrant mutex.
    let loader = *AMF_LOADER
        .lock()
        .expect("amf loader lock");
    match loader {
        Some(f) => f(),
        None => AmfLibraryLoad::default(),
    }
}

/// The installed unloader, if any.
fn amf_dlclose() -> Option<AmfUnloader> {
    *AMF_UNLOADER
        .lock()
        .expect("amf unloader lock")
}

/// `static int amf_load_library(AVAMFDeviceContext *amf_ctx, void *avcl)`.
///
/// The port takes the whole `AVHWDeviceContext` (C passes the hwctx and the
/// device context separately; `avcl` is only the log context, which the
/// port emits as `None`).
fn amf_load_library(device_ctx: &mut AVHWDeviceContext) -> i32 {
    let amf_ctx = device_priv_mut(device_ctx);

    // C: amf_ctx->library = dlopen(AMF_DLL_NAMEA, RTLD_NOW | RTLD_LOCAL);
    let load = amf_dlopen_dlsym();
    amf_ctx.library = load.library;
    // C: AMF_RETURN_IF_FALSE(avcl, amf_ctx->library != NULL, AVERROR_UNKNOWN, "DLL %s failed to open\n", AMF_DLL_NAMEA);
    if amf_ctx.library.is_none() {
        av_log(
            None,
            AV_LOG_ERROR,
            &format!("DLL {} failed to open\n", AMF_DLL_NAMEA),
        );
        return AVERROR_UNKNOWN;
    }

    // C: init_fun = (AMFInit_Fn)dlsym(amf_ctx->library, AMF_INIT_FUNCTION_NAME);
    let init_fun = load.init_fun;
    // C: AMF_RETURN_IF_FALSE(avcl, init_fun != NULL, AVERROR_UNKNOWN, "DLL %s failed to find function %s\n", AMF_DLL_NAMEA, AMF_INIT_FUNCTION_NAME);
    if init_fun.is_none() {
        av_log(
            None,
            AV_LOG_ERROR,
            &format!(
                "DLL {} failed to find function {}\n",
                AMF_DLL_NAMEA, AMF_INIT_FUNCTION_NAME
            ),
        );
        return AVERROR_UNKNOWN;
    }

    // C: version_fun = (AMFQueryVersion_Fn)dlsym(amf_ctx->library, AMF_QUERY_VERSION_FUNCTION_NAME);
    let version_fun = load.version_fun;
    // C: AMF_RETURN_IF_FALSE(avcl, version_fun != NULL, AVERROR_UNKNOWN, "DLL %s failed to find function %s\n", AMF_DLL_NAMEA, AMF_QUERY_VERSION_FUNCTION_NAME);
    if version_fun.is_none() {
        av_log(
            None,
            AV_LOG_ERROR,
            &format!(
                "DLL {} failed to find function {}\n",
                AMF_DLL_NAMEA, AMF_QUERY_VERSION_FUNCTION_NAME
            ),
        );
        return AVERROR_UNKNOWN;
    }

    // C: amf_uint64 version; res = version_fun(&version);
    let mut version: AmfUint64 = 0;
    let res = version_fun.unwrap()(&mut version);
    // C: AMF_RETURN_IF_FALSE(avcl, res == AMF_OK, AVERROR_UNKNOWN, "%s failed with error %d\n", AMF_QUERY_VERSION_FUNCTION_NAME, res);
    if res != AMF_OK {
        av_log(
            None,
            AV_LOG_ERROR,
            &format!(
                "{} failed with error {}\n",
                AMF_QUERY_VERSION_FUNCTION_NAME, res
            ),
        );
        return AVERROR_UNKNOWN;
    }
    // C: amf_ctx->version = version;  (u64 -> i64 wrap, implementation-defined in C)
    amf_ctx.version = version as i64;

    // C: res = init_fun(AMF_FULL_VERSION, &amf_ctx->factory);
    let mut factory: Option<Arc<dyn AmfFactory>> = None;
    let res = init_fun.unwrap()(AMF_FULL_VERSION, &mut factory);
    // C: AMF_RETURN_IF_FALSE(avcl, res == AMF_OK, AVERROR_UNKNOWN, "%s failed with error %d\n", AMF_INIT_FUNCTION_NAME, res);
    if res != AMF_OK {
        av_log(
            None,
            AV_LOG_ERROR,
            &format!("{} failed with error {}\n", AMF_INIT_FUNCTION_NAME, res),
        );
        return AVERROR_UNKNOWN;
    }
    amf_ctx.factory = factory;
    0
}

/// `static int amf_device_create(AVHWDeviceContext *device_ctx, const char *device, AVDictionary *opts, int flags)`.
///
/// `device` / `opts` / `flags` are unused by the C function (preserved).
pub fn amf_device_create(
    device_ctx: &mut AVHWDeviceContext,
    _device: Option<&str>,
    _opts: Option<&AVDictionary>,
    _flags: i32,
) -> i32 {
    // C: AVAMFDeviceContext *ctx = device_ctx->hwctx;
    // C: AMFTrace *trace;
    // C: int ret;
    // C: if ((ret = amf_load_library(ctx, device_ctx)) == 0) {
    let mut ret = amf_load_library(device_ctx);
    if ret == 0 {
        let ctx = device_priv_mut(device_ctx);
        // C: ret = ctx->factory->pVtbl->GetTrace(ctx->factory, &trace);
        let factory = ctx
            .factory
            .clone()
            .expect("factory must be set (amf_load_library succeeded)");
        let mut trace: Option<Arc<dyn AmfTrace>> = None;
        ret = factory.get_trace(&mut trace);
        if ret == AMF_OK {
            // C: int level_ff = av_log_get_level();
            let level_ff = av_log_get_level();
            // C: int level_amf = AMF_TRACE_TRACE;
            let mut level_amf = AMF_TRACE_TRACE;
            // C: amf_bool enable_log = true;
            let mut enable_log = AMF_TRUE;
            // C: switch(level_ff) { ... }
            match level_ff {
                AV_LOG_QUIET => {
                    level_amf = AMF_TRACE_ERROR;
                    enable_log = AMF_FALSE;
                }
                AV_LOG_PANIC | AV_LOG_FATAL | AV_LOG_ERROR => {
                    level_amf = AMF_TRACE_ERROR;
                }
                AV_LOG_WARNING | AV_LOG_INFO => {
                    level_amf = AMF_TRACE_WARNING;
                }
                AV_LOG_VERBOSE => {
                    level_amf = AMF_TRACE_INFO;
                }
                AV_LOG_DEBUG => {
                    level_amf = AMF_TRACE_DEBUG;
                }
                AV_LOG_TRACE => {
                    level_amf = AMF_TRACE_TRACE;
                }
                _ => {}
            }
            // C: if(ctx->version == AMF_MAKE_FULL_VERSION(1, 4, 35, 0)){// get around a bug in trace in AMF runtime driver 24.20
            // C:     level_amf = AMF_TRACE_WARNING;
            // C: }
            // (C compares int64_t with the unsigned macro — the signed value
            // is converted to unsigned; reproduced with the u64 cast)
            if ctx.version as u64 == AMF_FULL_VERSION_1_4_35 {
                level_amf = AMF_TRACE_WARNING;
            }

            let trace = trace.expect("GetTrace(AMF_OK) must set the trace");
            // C: trace->pVtbl->EnableWriter(trace, AMF_TRACE_WRITER_CONSOLE, 0);
            let _ = trace.enable_writer(AMF_TRACE_WRITER_CONSOLE, AMF_FALSE);
            // C: trace->pVtbl->SetGlobalLevel(trace, level_amf);
            let _ = trace.set_global_level(level_amf);

            // C: ctx->trace_writer = amf_writer_alloc(device_ctx);
            // (the C avctx is the device-context pointer; the port logs with
            // None — see deviation 8)
            ctx.trace_writer = amf_writer_alloc(None);
            // C: trace->pVtbl->RegisterWriter(trace, FFMPEG_AMF_WRITER_ID, (AMFTraceWriter*)ctx->trace_writer, 1);
            trace.register_writer(FFMPEG_AMF_WRITER_ID, ctx.trace_writer.clone(), AMF_TRUE);
            // C: trace->pVtbl->SetWriterLevel(trace, FFMPEG_AMF_WRITER_ID, level_amf);
            let _ = trace.set_writer_level(FFMPEG_AMF_WRITER_ID, level_amf);
            // C: trace->pVtbl->EnableWriter(trace, FFMPEG_AMF_WRITER_ID, enable_log);
            let _ = trace.enable_writer(FFMPEG_AMF_WRITER_ID, enable_log);
            // C: trace->pVtbl->SetWriterLevel(trace, AMF_TRACE_WRITER_DEBUG_OUTPUT, level_amf);
            let _ = trace.set_writer_level(AMF_TRACE_WRITER_DEBUG_OUTPUT, level_amf);
            // C: trace->pVtbl->EnableWriter(trace, AMF_TRACE_WRITER_DEBUG_OUTPUT, enable_log);
            let _ = trace.enable_writer(AMF_TRACE_WRITER_DEBUG_OUTPUT, enable_log);
        }

        // C: ret = ctx->factory->pVtbl->CreateContext(ctx->factory, &ctx->context);
        let factory = ctx
            .factory
            .clone()
            .expect("factory must be set (amf_load_library succeeded)");
        ret = factory.create_context(&mut ctx.context);
        if ret == AMF_OK {
            // C: AMF_ASSIGN_PROPERTY_INT64(ret, ctx->context, L"DeviceSurfaceCacheSize", 50 );
            // C: return 0;   (the property result is discarded — preserved)
            if let Some(context) = ctx.context.as_ref() {
                let _ = context.set_property_int64("DeviceSurfaceCacheSize", 50);
            }
            return 0;
        }
        // C: av_log(device_ctx, AV_LOG_ERROR, "CreateContext() failed with error %d.\n", ret);
        av_log(
            None,
            AV_LOG_ERROR,
            &format!("CreateContext() failed with error {}.\n", ret),
        );
    }
    // C: amf_device_uninit(device_ctx);
    amf_device_uninit(device_ctx);
    ret
}

// ----------------------------------------------------------------------
// The D3D child-device derive paths (#if CONFIG_DXVA2 / D3D11VA / D3D12VA)
// ----------------------------------------------------------------------

/// `static int amf_init_from_dxva2_device(AVAMFDeviceContext *amf_ctx, AVHWDeviceContext *child_device_ctx)`.
fn amf_init_from_dxva2_device(
    amf_ctx: &AVAMFDeviceContext,
    child_device_ctx: &mut dyn AmfChildDevice,
) -> i32 {
    // C: AVDXVA2DeviceContext *hwctx = child_device_ctx->hwctx;
    let devmgr = child_device_ctx
        .dxva2_devmgr()
        .expect("dxva2 child device must have a devmgr (C would NULL-deref)");
    // C: HANDLE device_handle;
    let mut device_handle: usize = 0;

    // C: hr = IDirect3DDeviceManager9_OpenDeviceHandle(hwctx->devmgr, &device_handle);
    let hr = devmgr.open_device_handle(&mut device_handle);
    // C: if (FAILED(hr)) { av_log(..., "Failed to open device handle for Direct3D9 device: %lx.\n", (unsigned long)hr); return AVERROR_EXTERNAL; }
    if failed(hr) {
        av_log(
            None,
            AV_LOG_ERROR,
            &format!(
                "Failed to open device handle for Direct3D9 device: {:x}.\n",
                hr as u32
            ),
        );
        return AVERROR_EXTERNAL;
    }

    // C: hr = IDirect3DDeviceManager9_LockDevice(hwctx->devmgr, device_handle, &device, FALSE);
    let mut device: Option<Arc<dyn AmfD3D9Device>> = None;
    let hr = devmgr.lock_device(device_handle, &mut device, false);
    // C: if (SUCCEEDED(hr)) { UnlockDevice(..., FALSE); ret = 0; }
    // C: else { av_log(..., "Failed to lock device handle for Direct3D9 device: %lx.\n", ...); ret = AVERROR_EXTERNAL; }
    let ret = if succeeded(hr) {
        // C: IDirect3DDeviceManager9_UnlockDevice(hwctx->devmgr, device_handle, FALSE);
        devmgr.unlock_device(device_handle, false);
        0
    } else {
        av_log(
            None,
            AV_LOG_ERROR,
            &format!(
                "Failed to lock device handle for Direct3D9 device: {:x}.\n",
                hr as u32
            ),
        );
        AVERROR_EXTERNAL
    };

    // C: IDirect3DDeviceManager9_CloseDeviceHandle(hwctx->devmgr, device_handle);
    devmgr.close_device_handle(device_handle);

    // C: if (ret < 0) return ret;
    if ret < 0 {
        return ret;
    }

    // C: res = amf_ctx->context->pVtbl->InitDX9(amf_ctx->context, device);
    let context = amf_ctx
        .context
        .clone()
        .expect("context must be set (C would NULL-deref)");
    let device_ptr = device
        .as_ref()
        .expect("LockDevice(SUCCEEDED) must set the device")
        .as_ref() as *const dyn AmfD3D9Device as *mut c_void;
    let res = context.init_dx9(device_ptr);

    // C: IDirect3DDevice9_Release(device);
    if let Some(device) = device {
        let _ = device.release();
    }

    // C: if (res != AMF_OK && res != AMF_ALREADY_INITIALIZED) { ... return AVERROR(ENODEV); }
    if res != AMF_OK && res != AMF_ALREADY_INITIALIZED {
        if res == AMF_NOT_SUPPORTED {
            // C: av_log(..., "AMF via D3D9 is not supported on the given device.\n");
            av_log(
                None,
                AV_LOG_ERROR,
                "AMF via D3D9 is not supported on the given device.\n",
            );
        } else {
            // C: av_log(..., "AMF failed to initialise on given D3D9 device: %d.\n", res);
            av_log(
                None,
                AV_LOG_ERROR,
                &format!("AMF failed to initialise on given D3D9 device: {}.\n", res),
            );
        }
        return AVERROR_ENODEV;
    }
    // C: av_log(child_device_ctx, AV_LOG_INFO, "AMF via DXVA2.\n");
    av_log(None, AV_LOG_INFO, "AMF via DXVA2.\n");
    0
}

/// `static int amf_init_from_d3d11_device(AVAMFDeviceContext *amf_ctx, AVHWDeviceContext *child_device_ctx)`.
fn amf_init_from_d3d11_device(
    amf_ctx: &AVAMFDeviceContext,
    child_device_ctx: &mut dyn AmfChildDevice,
) -> i32 {
    // C: AVD3D11VADeviceContext *hwctx = child_device_ctx->hwctx;
    // C: res = amf_ctx->context->pVtbl->InitDX11(amf_ctx->context, hwctx->device, AMF_DX11_1);
    let context = amf_ctx
        .context
        .clone()
        .expect("context must be set (C would NULL-deref)");
    let res = context.init_dx11(child_device_ctx.d3d11_device(), AMF_DX11_1);
    // C: if (res != AMF_OK && res != AMF_ALREADY_INITIALIZED) { ... return AVERROR(ENODEV); }
    if res != AMF_OK && res != AMF_ALREADY_INITIALIZED {
        if res == AMF_NOT_SUPPORTED {
            // C: av_log(..., "AMF via D3D11 is not supported on the given device.\n");
            av_log(
                None,
                AV_LOG_ERROR,
                "AMF via D3D11 is not supported on the given device.\n",
            );
        } else {
            // C: av_log(..., "AMF failed to initialise on the given D3D11 device: %d.\n", res);
            av_log(
                None,
                AV_LOG_ERROR,
                &format!(
                    "AMF failed to initialise on the given D3D11 device: {}.\n",
                    res
                ),
            );
        }
        return AVERROR_ENODEV;
    }
    // C: av_log(child_device_ctx, AV_LOG_INFO, "AMF via D3D11.\n");
    av_log(None, AV_LOG_INFO, "AMF via D3D11.\n");
    // C: hwctx->BindFlags |= D3D11_BIND_SHADER_RESOURCE;
    if let Some(bind_flags) = child_device_ctx.d3d11_bind_flags() {
        bind_flags.fetch_or(0x8, Ordering::SeqCst);
    }
    0
}

/// `static int amf_init_from_d3d12_device(AVAMFDeviceContext *amf_ctx, AVHWDeviceContext *child_device_ctx)`.
fn amf_init_from_d3d12_device(
    amf_ctx: &AVAMFDeviceContext,
    child_device_ctx: &mut dyn AmfChildDevice,
) -> i32 {
    // C: AVD3D12VADeviceContext *hwctx = child_device_ctx->hwctx;
    // C: AMFContext2 *context2 = NULL;
    // C: AMFGuid guid = IID_AMFContext2();
    // C: res = amf_ctx->context->pVtbl->QueryInterface(amf_ctx->context, &guid, (void**)&context2);
    let context = amf_ctx
        .context
        .clone()
        .expect("context must be set (C would NULL-deref)");
    let mut context2: Option<AmfInterfaceRef> = None;
    let res = context.query_interface(&IID_AMFContext2, &mut context2);
    // C: AMF_RETURN_IF_FALSE(child_device_ctx, res == AMF_OK, AVERROR_UNKNOWN, "CreateContext2() failed with error %d\n", res);
    if res != AMF_OK {
        av_log(
            None,
            AV_LOG_ERROR,
            &format!("CreateContext2() failed with error {}\n", res),
        );
        return AVERROR_UNKNOWN;
    }
    let Some(AmfInterfaceRef::Context2(context2)) = context2 else {
        panic!("QueryInterface(IID_AMFContext2) returned the wrong variant (C type-confusion UB)");
    };
    // C: res = context2->pVtbl->InitDX12(context2, hwctx->device, AMF_DX12);
    let res = context2.init_dx12(child_device_ctx.d3d12_device(), AMF_DX12);
    // C: context2->pVtbl->Release(context2);
    let _ = context2.release();
    // C: if (res != AMF_OK && res != AMF_ALREADY_INITIALIZED) { ... return AVERROR(ENODEV); }
    if res != AMF_OK && res != AMF_ALREADY_INITIALIZED {
        if res == AMF_NOT_SUPPORTED {
            // C: av_log(..., "AMF via D3D12 is not supported on the given device.\n");
            av_log(
                None,
                AV_LOG_ERROR,
                "AMF via D3D12 is not supported on the given device.\n",
            );
        } else {
            // C: av_log(..., "AMF failed to initialise on the given D3D12 device: %d.\n", res);
            av_log(
                None,
                AV_LOG_ERROR,
                &format!(
                    "AMF failed to initialise on the given D3D12 device: {}.\n",
                    res
                ),
            );
        }
        return AVERROR_ENODEV;
    }
    // C: av_log(child_device_ctx, AV_LOG_INFO, "AMF via D3D12.\n");
    av_log(None, AV_LOG_INFO, "AMF via D3D12.\n");
    0
}

/// `static int amf_device_derive(AVHWDeviceContext *device_ctx, AVHWDeviceContext *child_device_ctx, AVDictionary *opts, int flags)`.
///
/// The child device's `hwctx` must hold an [`AmfChildDeviceBox`] (C casts
/// it to the DXVA2/D3D11VA/D3D12VA backend's context; see the module docs).
pub fn amf_device_derive(
    device_ctx: &mut AVHWDeviceContext,
    child_device_ctx: &mut AVHWDeviceContext,
    opts: Option<&AVDictionary>,
    flags: i32,
) -> i32 {
    // C: int ret;
    // C: ret = amf_device_create(device_ctx, "", opts, flags);
    let ret = amf_device_create(device_ctx, Some(""), opts, flags);
    // C: if(ret < 0) return ret;
    if ret < 0 {
        return ret;
    }

    // C: switch (child_device_ctx->type) {
    let child = child_device_ctx
        .hwctx
        .as_mut()
        .and_then(|h| h.downcast_mut::<AmfChildDeviceBox>())
        .expect("child device hwctx must be an AmfChildDeviceBox (C would type-confuse)");
    let amf_ctx = device_priv(device_ctx);
    match child.type_() {
        // #if CONFIG_DXVA2
        AVHWDeviceType::Dxva2 if CONFIG_DXVA2 => amf_init_from_dxva2_device(amf_ctx, child),
        // #if CONFIG_D3D11VA
        AVHWDeviceType::D3d11va if CONFIG_D3D11VA => amf_init_from_d3d11_device(amf_ctx, child),
        // #if CONFIG_D3D12VA
        AVHWDeviceType::D3d12va if CONFIG_D3D12VA => amf_init_from_d3d12_device(amf_ctx, child),
        _ => {
            // C: av_log(child_device_ctx, AV_LOG_ERROR, "AMF initialisation from a %s device is not supported.\n", av_hwdevice_get_type_name(child_device_ctx->type));
            // C: return AVERROR(ENOSYS);
            av_log(
                None,
                AV_LOG_ERROR,
                &format!(
                    "AMF initialisation from a {} device is not supported.\n",
                    av_hwdevice_get_type_name(child.type_() as i32).unwrap_or("(null)")
                ),
            );
            AVERROR_ENOSYS
        }
    }
}

/// `static void amf_unmap_frame(AVHWFramesContext *unused, HWMapDescriptor *hwmap)`.
///
/// The port takes the priv out (idempotent with an explicit call — the
/// descriptor's [`Drop`] also runs it).  The C priv is the `AMFSurface1 *`;
/// the port's priv is the [`AmfMapping`] (which carries the surface).
pub fn amf_unmap_frame(_unused: &mut AVHWFramesContext, hwmap: &mut HWMapDescriptor) {
    // C: AMFSurface1 *surface1 = hwmap->priv;
    let Some(priv_) = hwmap.priv_.take() else {
        return;
    };
    // C: AMF_IFACE_CALL(surface1, Unmap);
    // C: AMF_IFACE_CALL(surface1, Release);
    if let Some(map) = priv_.downcast_ref::<AmfMapping>() {
        let _ = map.surface1.unmap();
        let _ = map.surface1.release();
    }
}

/// `static int amf_map_frame(AVHWFramesContext *device_ctx, AVFrame *dst, const AVFrame *src, int flags)`.
///
/// The C mapping is zero-copy (the destination planes alias the surface
/// memory); the port materialises a snapshot image in `dst.buf[0]` and
/// keeps the live plane handles in the mapping descriptor (see the module
/// docs).  [`amf_mapping_write_back`] propagates a writable mapping's
/// changes back to the surface.
pub fn amf_map_frame(
    _device_ctx: &mut AVHWFramesContext,
    dst: &mut AVFrame,
    src: &AVFrame,
    flags: i32,
) -> i32 {
    // C: AMFSurface *surface = (AMFSurface *)src->data[0];
    let surface = src
        .opaque
        .get::<AmfSurfaceOwner>()
        .map(|owner| owner.0.clone());
    // C: AMFSurface1 *surface1 = NULL;
    // C: size_t *linesizes = NULL;
    // C: uint8_t **map = NULL;
    // C: int amf_mem_flags = AMF_MEMORY_CPU_NONE;
    let mut amf_mem_flags = AMF_MEMORY_CPU_NONE;
    // C: const AMFGuid guid = IID_AMFSurface1();
    // C: AMF_RESULT res = AMF_FAIL;
    // C: size_t plane_count = 0;
    // C: int ret = -1;  (the initial value is dead: every path to `fail:`
    // sets ret first — the port drops the dead store)

    // C: AMF_RETURN_IF_FALSE(device_ctx, surface != NULL, AVERROR(EINVAL) , "Source surface is null");
    let Some(surface) = surface else {
        av_log(None, AV_LOG_ERROR, "Source surface is null");
        return AVERROR_EINVAL;
    };

    // C: res = AMF_IFACE_CALL(surface, QueryInterface, &guid, (void**)&surface1);
    let mut surface1_ref: Option<AmfInterfaceRef> = None;
    let res = surface.query_interface(&IID_AMFSurface1, &mut surface1_ref);
    // C: AMF_RETURN_IF_FALSE(device_ctx, res == AMF_OK, AVERROR_UNKNOWN, "QueryInterface(AMFSurface1) failed with error %d\n", res);
    if res != AMF_OK {
        av_log(
            None,
            AV_LOG_ERROR,
            &format!(
                "QueryInterface(AMFSurface1) failed with error {}\n",
                res
            ),
        );
        return AVERROR_UNKNOWN;
    }
    let surface1 = match surface1_ref {
        Some(AmfInterfaceRef::Surface1(surface1)) => surface1,
        // C type-confusion UB; the port panics (documented).
        _ => panic!("QueryInterface(IID_AMFSurface1) returned the wrong variant (C type-confusion UB)"),
    };

    // C: if (flags & AV_HWFRAME_MAP_READ) amf_mem_flags |= AMF_MEMORY_CPU_READ;
    if flags & AV_HWFRAME_MAP_READ != 0 {
        amf_mem_flags |= AMF_MEMORY_CPU_READ;
    }
    // C: if (flags & AV_HWFRAME_MAP_WRITE) amf_mem_flags |= AMF_MEMORY_CPU_WRITE;
    if flags & AV_HWFRAME_MAP_WRITE != 0 {
        amf_mem_flags |= AMF_MEMORY_CPU_WRITE;
    }

    // C: plane_count = AMF_IFACE_CALL(surface, GetPlanesCount);
    let plane_count = surface.get_planes_count();
    // C: linesizes = av_malloc_array(sizeof(size_t), plane_count);
    let mut linesizes = match av_malloc_array_usize(plane_count) {
        Some(v) => v,
        // C: AMF_GOTO_FAIL_IF_FALSE(device_ctx, linesizes, AVERROR(ENOMEM), "Unable to allocate line sizes array\n");
        None => {
            av_log(None, AV_LOG_ERROR, "Unable to allocate line sizes array\n");
            return amf_map_frame_fail(AVERROR_ENOMEM, &surface1);
        }
    };
    // C: map = av_malloc_array(sizeof(uint8_t *), plane_count);
    let mut map = match av_malloc_array_mapped_plane(plane_count) {
        Some(v) => v,
        // C: AMF_GOTO_FAIL_IF_FALSE(device_ctx, map, AVERROR(ENOMEM), "Unable to allocate mapping buffer\n");
        None => {
            av_log(None, AV_LOG_ERROR, "Unable to allocate mapping buffer\n");
            return amf_map_frame_fail(AVERROR_ENOMEM, &surface1);
        }
    };

    // C: dst->format = av_amf_to_av_format(AMF_IFACE_CALL(surface, GetFormat));
    dst.format = av_amf_to_av_format(surface.get_format());

    // C: res = AMF_IFACE_CALL(surface1, Map, amf_mem_flags, plane_count, linesizes, (void**)map);
    let res = surface1.map(amf_mem_flags, plane_count, &mut linesizes, &mut map);
    // C: AMF_GOTO_FAIL_IF_FALSE(device_ctx, res == AMF_OK, AVERROR_UNKNOWN, "AMFSurface1->Map() failed with error %d\n", res);
    if res != AMF_OK {
        av_log(
            None,
            AV_LOG_ERROR,
            &format!("AMFSurface1->Map() failed with error {}\n", res),
        );
        return amf_map_frame_fail(AVERROR_UNKNOWN, &surface1);
    }

    // C: ret = ff_hwframe_map_create(src->hw_frames_ctx, dst, src, &amf_unmap_frame, surface1);
    let writable = flags & AV_HWFRAME_MAP_WRITE != 0;
    let mapping = AmfMapping {
        surface1: surface1.clone(),
        planes: map.clone(),
        plane_len: map
            .iter()
            .map(|p| p.as_ref().map_or(0, |h| h.lock().unwrap_or_else(|e| e.into_inner()).len()))
            .collect(),
        writable,
    };
    let ret = ff_hwframe_map_create(src.hw_frames_ctx.as_ref(), dst, src, mapping);
    // C: AMF_GOTO_FAIL_IF_FALSE(device_ctx, ret >= 0, ret, "ff_hwframe_map_create failed with error %d\n", ret);
    if ret < 0 {
        av_log(
            None,
            AV_LOG_ERROR,
            &format!("ff_hwframe_map_create failed with error {}\n", ret),
        );
        return amf_map_frame_fail(ret, &surface1);
    }

    // C: dst->width  = src->width;
    dst.width = src.width;
    // C: dst->height = src->height;
    dst.height = src.height;
    // C: av_frame_copy_props(dst, src);
    //
    // The port keeps the mapping descriptor in dst.opaque (C: dst->buf[0]);
    // av_frame_copy_props would clobber it with src.opaque.  Save/restore
    // (the dxva2/drm convention).  The C return value is ignored.
    let hwmap = dst.opaque.clone();
    let _ = av_frame_copy_props(dst, src);
    dst.opaque = hwmap;

    // C: av_buffer_unref(&dst->hw_frames_ctx);
    dst.hw_frames_ctx = None;

    // C: for (int plane = 0; plane < plane_count; ++plane)
    // C: {
    // C:     dst->data[plane] = map[plane];
    // C:     dst->linesize[plane] = linesizes[plane];
    // C: }
    //
    // The port snapshots the mapped planes into dst.buf[0] (the crate's
    // single-allocation video model); data_offset[plane] / linesize[plane]
    // are the C data pointer / linesize analogues.
    let mut image: Vec<u8> = Vec::new();
    let mut offsets = [0usize; AV_NUM_DATA_POINTERS];
    for plane in 0..plane_count.min(AV_NUM_DATA_POINTERS as AmfSize) {
        offsets[plane] = image.len();
        if let Some(handle) = &map[plane] {
            let guard = handle.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
            image.extend_from_slice(guard.as_slice());
        }
    }
    for plane in 0..plane_count.min(AV_NUM_DATA_POINTERS as AmfSize) {
        dst.data_offset[plane] = offsets[plane];
        // C: dst->linesize[plane] = linesizes[plane];  (size_t -> int truncation)
        dst.linesize[plane] = linesizes[plane] as i32;
    }
    dst.buf[0] = Some(AVBuffer::from_bytes(&image));

    // C: fail: ... (the port's Vecs drop here; the C arrays are freed)
    // C: if (ret < 0 && surface1 != NULL) AMF_IFACE_CALL(surface1, Release);
    // (ret >= 0: the descriptor owns the surface1 reference, released by
    // amf_unmap_frame)
    ret
}

/// The `fail:` label of [`amf_map_frame`]: the C arrays are freed (the
/// port's `Vec`s drop at the call site) and a failed `surface1` reference
/// is released.
fn amf_map_frame_fail(ret: i32, surface1: &Arc<dyn AmfSurface1>) -> i32 {
    // C: if (map) av_free(map);
    // C: if (linesizes) av_free(linesizes);
    // C: if (ret < 0 && surface1 != NULL) AMF_IFACE_CALL(surface1, Release);
    if ret < 0 {
        let _ = surface1.release();
    }
    ret
}

/// `ff_hwframe_map_create()` (hwcontext.c) — the AMF-specialized port.
///
/// C allocates the `HWMapDescriptor`, refs the source frame and the frames
/// context and stores the descriptor in `dst->buf[0]` with
/// `ff_hwframe_unmap` as its free callback.  The Rust port stores the
/// descriptor in `dst->opaque` (the snapshot image is `dst->buf[0]`, see
/// the module docs).
fn ff_hwframe_map_create(
    hwframe_ref: Option<&AVBuffer>,
    dst: &mut AVFrame,
    src: &AVFrame,
    mapping: AmfMapping,
) -> i32 {
    // C: hwmap = av_mallocz(sizeof(*hwmap));
    if av_mallocz(core::mem::size_of::<HWMapDescriptor>()).is_none() {
        return AVERROR_ENOMEM;
    }
    // C: hwmap->source = av_frame_alloc(); ret = av_frame_ref(hwmap->source, src);
    let mut hwmap = HWMapDescriptor {
        source: av_frame_alloc(),
        hw_frames_ctx: None,
        priv_: Some(Box::new(mapping)),
    };
    let ret = av_frame_ref(&mut hwmap.source, src);
    if ret < 0 {
        // C: goto fail; (frees hwmap)
        return ret;
    }
    // C: hwmap->hw_frames_ctx = av_buffer_ref(hwframe_ref);
    hwmap.hw_frames_ctx = hwframe_ref.cloned();
    // C: dst->buf[0] = av_buffer_create((uint8_t*)hwmap, sizeof(*hwmap), &ff_hwframe_unmap, ctx, 0);
    // — the descriptor rides in dst->opaque (its Drop is ff_hwframe_unmap).
    dst.opaque = AVOpaque::new(hwmap);
    0
}

/// Copy a writable mapping's snapshot image regions back into the live
/// surface planes (the port's substitute for the C zero-copy mapping's
/// write visibility, the DRM backend's model).  [`amf_map_frame`] users
/// must call this before dropping the mapped frame when they wrote through
/// the destination planes.  Returns 0 on success, `AVERROR(EINVAL)` when
/// `frame` is not an AMF mapping.
pub fn amf_mapping_write_back(frame: &AVFrame) -> i32 {
    let Some(hwmap) = frame.opaque.get::<HWMapDescriptor>() else {
        return AVERROR_EINVAL;
    };
    let Some(map) = hwmap
        .priv_
        .as_ref()
        .and_then(|p| p.downcast_ref::<AmfMapping>())
    else {
        return AVERROR_EINVAL;
    };
    if !map.writable {
        return 0;
    }
    let Some(image) = frame.buf[0].as_ref() else {
        return AVERROR_EINVAL;
    };
    let bytes = image.as_slice();
    let mut off = 0usize;
    for (plane, handle) in map.planes.iter().enumerate() {
        let len = map.plane_len.get(plane).copied().unwrap_or(0);
        if let Some(handle) = handle {
            if off.saturating_add(len) > bytes.len() {
                return AVERROR_EINVAL;
            }
            let mut guard = handle.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
            if guard.len() < len {
                return AVERROR_EINVAL;
            }
            guard[..len].copy_from_slice(&bytes[off..off + len]);
        }
        off = off.saturating_add(len);
    }
    0
}

// ======================================================================
// libavutil/hwcontext_amf.c — the backend descriptor
// ======================================================================

/// `const HWContextType ff_hwcontext_type_amf` (hwcontext_amf.c).
///
/// Field-for-field the C designated initializer: `type =
/// AV_HWDEVICE_TYPE_AMF`, `name = "AMF"`, `device_hwctx_size =
/// sizeof(AVAMFDeviceContext)`, `frames_hwctx_size = sizeof(AMFFramesContext)`,
/// `device_create = amf_device_create`, `device_derive = amf_device_derive`,
/// `device_init = amf_device_init`, `device_uninit = amf_device_uninit`,
/// `frames_get_constraints = amf_frames_get_constraints`, `frames_init =
/// amf_frames_init`, `frames_get_buffer = amf_get_buffer`,
/// `transfer_get_formats = amf_transfer_get_formats`, `transfer_data_to =
/// amf_transfer_data_to`, `transfer_data_from = amf_transfer_data_from`,
/// `map_from = amf_map_frame`, `pix_fmts = { AV_PIX_FMT_AMF_SURFACE,
/// AV_PIX_FMT_NONE }`.  Everything else is NULL/0.
#[allow(non_upper_case_globals)] // the C symbol is the API
pub const ff_hwcontext_type_amf: HWContextType = HWContextType {
    type_: AV_HWDEVICE_TYPE_AMF,
    name: "AMF",
    pix_fmts: &[AV_PIX_FMT_AMF_SURFACE, AV_PIX_FMT_NONE],
    device_hwctx_size: core::mem::size_of::<AVAMFDeviceContext>(),
    device_hwconfig_size: 0,
    frames_hwctx_size: core::mem::size_of::<AMFFramesContext>(),
    device_create: Some(amf_device_create),
    device_derive: Some(amf_device_derive),
    device_init: Some(amf_device_init),
    device_uninit: Some(amf_device_uninit),
    frames_get_constraints: Some(amf_frames_get_constraints),
    frames_init: Some(amf_frames_init),
    frames_uninit: None,
    frames_get_buffer: Some(amf_get_buffer),
    transfer_buffer_alloc: None,
    transfer_get_formats: Some(amf_transfer_get_formats),
    transfer_data_to: Some(amf_transfer_data_to),
    transfer_data_from: Some(amf_transfer_data_from),
    map_to: None,
    map_from: Some(amf_map_frame),
    frames_derive_to: None,
    frames_derive_from: None,
};

// ======================================================================
// Unit tests (the full mock-runtime oracle suite lives in
// tests/oracle_util_hwcontext_amf.rs)
// ======================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn descriptor_matches_c_initializer() {
        let t = &ff_hwcontext_type_amf;
        assert_eq!(t.type_, AVHWDeviceType::Amf);
        assert_eq!(t.name, "AMF");
        assert_eq!(
            t.device_hwctx_size,
            core::mem::size_of::<AVAMFDeviceContext>()
        );
        assert_eq!(t.device_hwconfig_size, 0);
        assert_eq!(
            t.frames_hwctx_size,
            core::mem::size_of::<AMFFramesContext>()
        );
        assert_eq!(t.pix_fmts, &[AV_PIX_FMT_AMF_SURFACE, AV_PIX_FMT_NONE]);
        let expected: fn(&mut AVHWDeviceContext, Option<&str>, Option<&AVDictionary>, i32) -> i32 =
            amf_device_create;
        assert!(t.device_create.is_some());
        assert!(std::ptr::fn_addr_eq(t.device_create.unwrap(), expected));
        let expected: fn(&mut AVHWDeviceContext, &mut AVHWDeviceContext, Option<&AVDictionary>, i32) -> i32 =
            amf_device_derive;
        assert!(t.device_derive.is_some());
        assert!(std::ptr::fn_addr_eq(t.device_derive.unwrap(), expected));
        let expected: fn(&mut AVHWDeviceContext) -> i32 = amf_device_init;
        assert!(std::ptr::fn_addr_eq(t.device_init.unwrap(), expected));
        let expected: fn(&mut AVHWDeviceContext) = amf_device_uninit;
        assert!(std::ptr::fn_addr_eq(t.device_uninit.unwrap(), expected));
        assert!(t.frames_get_constraints.is_some());
        assert!(t.frames_init.is_some());
        assert!(t.frames_uninit.is_none());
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
    fn amf_result_enum_values() {
        let cases: &[(AmfResult, &str)] = &[
            (AMF_OK, "AMF_OK"),
            (AMF_FAIL, "AMF_FAIL"),
            (AMF_UNEXPECTED, "AMF_UNEXPECTED"),
            (AMF_ACCESS_DENIED, "AMF_ACCESS_DENIED"),
            (AMF_INVALID_ARG, "AMF_INVALID_ARG"),
            (AMF_OUT_OF_RANGE, "AMF_OUT_OF_RANGE"),
            (AMF_OUT_OF_MEMORY, "AMF_OUT_OF_MEMORY"),
            (AMF_INVALID_POINTER, "AMF_INVALID_POINTER"),
            (AMF_NO_INTERFACE, "AMF_NO_INTERFACE"),
            (AMF_NOT_IMPLEMENTED, "AMF_NOT_IMPLEMENTED"),
            (AMF_NOT_SUPPORTED, "AMF_NOT_SUPPORTED"),
            (AMF_NOT_FOUND, "AMF_NOT_FOUND"),
            (AMF_ALREADY_INITIALIZED, "AMF_ALREADY_INITIALIZED"),
            (AMF_NOT_INITIALIZED, "AMF_NOT_INITIALIZED"),
            (AMF_INVALID_FORMAT, "AMF_INVALID_FORMAT"),
            (AMF_WRONG_STATE, "AMF_WRONG_STATE"),
            (AMF_FILE_NOT_OPEN, "AMF_FILE_NOT_OPEN"),
            (AMF_NO_DEVICE, "AMF_NO_DEVICE"),
            (AMF_DIRECTX_FAILED, "AMF_DIRECTX_FAILED"),
            (AMF_OPENCL_FAILED, "AMF_OPENCL_FAILED"),
            (AMF_GLX_FAILED, "AMF_GLX_FAILED"),
            (AMF_XV_FAILED, "AMF_XV_FAILED"),
            (AMF_ALSA_FAILED, "AMF_ALSA_FAILED"),
            (AMF_EOF, "AMF_EOF"),
            (AMF_REPEAT, "AMF_REPEAT"),
            (AMF_INPUT_FULL, "AMF_INPUT_FULL"),
            (AMF_RESOLUTION_CHANGED, "AMF_RESOLUTION_CHANGED"),
            (AMF_RESOLUTION_UPDATED, "AMF_RESOLUTION_UPDATED"),
            (AMF_INVALID_DATA_TYPE, "AMF_INVALID_DATA_TYPE"),
            (AMF_INVALID_RESOLUTION, "AMF_INVALID_RESOLUTION"),
            (AMF_CODEC_NOT_SUPPORTED, "AMF_CODEC_NOT_SUPPORTED"),
            (AMF_SURFACE_FORMAT_NOT_SUPPORTED, "AMF_SURFACE_FORMAT_NOT_SUPPORTED"),
            (AMF_SURFACE_MUST_BE_SHARED, "AMF_SURFACE_MUST_BE_SHARED"),
            (AMF_DECODER_NOT_PRESENT, "AMF_DECODER_NOT_PRESENT"),
            (AMF_DECODER_SURFACE_ALLOCATION_FAILED, "AMF_DECODER_SURFACE_ALLOCATION_FAILED"),
            (AMF_DECODER_NO_FREE_SURFACES, "AMF_DECODER_NO_FREE_SURFACES"),
            (AMF_ENCODER_NOT_PRESENT, "AMF_ENCODER_NOT_PRESENT"),
            (AMF_DEM_ERROR, "AMF_DEM_ERROR"),
            (AMF_DEM_PROPERTY_READONLY, "AMF_DEM_PROPERTY_READONLY"),
            (AMF_DEM_REMOTE_DISPLAY_CREATE_FAILED, "AMF_DEM_REMOTE_DISPLAY_CREATE_FAILED"),
            (AMF_DEM_START_ENCODING_FAILED, "AMF_DEM_START_ENCODING_FAILED"),
            (AMF_DEM_QUERY_OUTPUT_FAILED, "AMF_DEM_QUERY_OUTPUT_FAILED"),
            (AMF_TAN_CLIPPING_WAS_REQUIRED, "AMF_TAN_CLIPPING_WAS_REQUIRED"),
            (AMF_TAN_UNSUPPORTED_VERSION, "AMF_TAN_UNSUPPORTED_VERSION"),
            (AMF_NEED_MORE_INPUT, "AMF_NEED_MORE_INPUT"),
            (AMF_VULKAN_FAILED, "AMF_VULKAN_FAILED"),
        ];
        for (i, (v, name)) in cases.iter().enumerate() {
            assert_eq!(*v, i as i32, "{name}");
        }
    }

    #[test]
    fn amf_memory_and_surface_enums() {
        assert_eq!(AMF_MEMORY_UNKNOWN, 0);
        assert_eq!(AMF_MEMORY_HOST, 1);
        assert_eq!(AMF_MEMORY_DX9, 2);
        assert_eq!(AMF_MEMORY_DX11, 3);
        assert_eq!(AMF_MEMORY_OPENCL, 4);
        assert_eq!(AMF_MEMORY_OPENGL, 5);
        assert_eq!(AMF_MEMORY_XV, 6);
        assert_eq!(AMF_MEMORY_GRALLOC, 7);
        assert_eq!(AMF_MEMORY_COMPUTE_FOR_DX9, 8);
        assert_eq!(AMF_MEMORY_COMPUTE_FOR_DX11, 9);
        assert_eq!(AMF_MEMORY_VULKAN, 10);
        assert_eq!(AMF_MEMORY_DX12, 11);
        assert_eq!(AMF_MEMORY_LAST, 12);

        assert_eq!(AMF_DX9, 90);
        assert_eq!(AMF_DX9_EX, 91);
        assert_eq!(AMF_DX11_0, 110);
        assert_eq!(AMF_DX11_1, 111);
        assert_eq!(AMF_DX12, 120);

        assert_eq!(AMF_MEMORY_CPU_DEFAULT, 0x8000_0000);
        assert_eq!(AMF_MEMORY_CPU_NONE, 0);
        assert_eq!(AMF_MEMORY_CPU_READ, 1);
        assert_eq!(AMF_MEMORY_CPU_WRITE, 2);
        assert_eq!(AMF_MEMORY_CPU_LOCAL, 4);
        assert_eq!(AMF_MEMORY_CPU_PINNED, 8);

        let surfaces: &[(AmfSurfaceFormat, &str)] = &[
            (AMF_SURFACE_UNKNOWN, "UNKNOWN"),
            (AMF_SURFACE_NV12, "NV12"),
            (AMF_SURFACE_YV12, "YV12"),
            (AMF_SURFACE_BGRA, "BGRA"),
            (AMF_SURFACE_ARGB, "ARGB"),
            (AMF_SURFACE_RGBA, "RGBA"),
            (AMF_SURFACE_GRAY8, "GRAY8"),
            (AMF_SURFACE_YUV420P, "YUV420P"),
            (AMF_SURFACE_U8V8, "U8V8"),
            (AMF_SURFACE_YUY2, "YUY2"),
            (AMF_SURFACE_P010, "P010"),
            (AMF_SURFACE_RGBA_F16, "RGBA_F16"),
            (AMF_SURFACE_UYVY, "UYVY"),
            (AMF_SURFACE_R10G10B10A2, "R10G10B10A2"),
            (AMF_SURFACE_Y210, "Y210"),
            (AMF_SURFACE_AYUV, "AYUV"),
            (AMF_SURFACE_Y410, "Y410"),
            (AMF_SURFACE_Y416, "Y416"),
            (AMF_SURFACE_GRAY32, "GRAY32"),
            (AMF_SURFACE_P012, "P012"),
            (AMF_SURFACE_P016, "P016"),
            (AMF_SURFACE_Y216, "Y216"),
            (AMF_SURFACE_R16G16, "R16G16"),
            (AMF_SURFACE_R24G8, "R24G8"),
            (AMF_SURFACE_R32, "R32"),
            (AMF_SURFACE_R16, "R16"),
            (AMF_SURFACE_R32G8X24, "R32G8X24"),
        ];
        for (i, (v, name)) in surfaces.iter().enumerate() {
            assert_eq!(*v, i as i32, "{name}");
        }
        assert_eq!(AMF_SURFACE_FIRST, AMF_SURFACE_NV12);
        assert_eq!(AMF_SURFACE_LAST, AMF_SURFACE_R32G8X24);
    }

    #[test]
    fn color_profile_and_trace_enums() {
        assert_eq!(AMF_VIDEO_CONVERTER_COLOR_PROFILE_UNKNOWN, -1);
        assert_eq!(AMF_VIDEO_CONVERTER_COLOR_PROFILE_601, 0);
        assert_eq!(AMF_VIDEO_CONVERTER_COLOR_PROFILE_709, 1);
        assert_eq!(AMF_VIDEO_CONVERTER_COLOR_PROFILE_2020, 2);
        assert_eq!(AMF_VIDEO_CONVERTER_COLOR_PROFILE_JPEG, 3);
        assert_eq!(AMF_VIDEO_CONVERTER_COLOR_PROFILE_FULL_601, 3);
        assert_eq!(AMF_VIDEO_CONVERTER_COLOR_PROFILE_FULL_709, 7);
        assert_eq!(AMF_VIDEO_CONVERTER_COLOR_PROFILE_FULL_2020, 8);
        assert_eq!(AMF_VIDEO_CONVERTER_COLOR_PROFILE_COUNT, 9);

        assert_eq!(AMF_TRACE_ERROR, 0);
        assert_eq!(AMF_TRACE_WARNING, 1);
        assert_eq!(AMF_TRACE_INFO, 2);
        assert_eq!(AMF_TRACE_DEBUG, 3);
        assert_eq!(AMF_TRACE_TRACE, 4);
        assert_eq!(AMF_TRACE_TEST, 5);
        assert_eq!(AMF_TRACE_NOLOG, 100);
        assert_eq!(AMF_TRACE_WRITER_CONSOLE, "Console");
        assert_eq!(AMF_TRACE_WRITER_DEBUG_OUTPUT, "DebugOutput");
        assert_eq!(AMF_TRACE_WRITER_FILE, "File");
    }

    #[test]
    fn version_macros() {
        assert_eq!(AMF_FULL_VERSION, 0x0001_0005_0003_0000);
        assert_eq!(AMF_FULL_VERSION_1_4_35, 0x0001_0004_0023_0000);
        assert_eq!(amf_make_full_version(1, 4, 35, 0), AMF_FULL_VERSION_1_4_35);
        assert_eq!(AMF_VERSION_MAJOR, 1);
        assert_eq!(AMF_VERSION_MINOR, 5);
        assert_eq!(AMF_VERSION_RELEASE, 3);
        assert_eq!(AMF_VERSION_BUILD_NUM, 0);
        assert_eq!(AMF_SECOND, 10000000);
        assert_eq!(AMF_SURFACE_MAX_PLANES, 4);
        assert_eq!(AMF_DLL_NAMEA, "amfrt64.dll");
        assert_eq!(AMF_INIT_FUNCTION_NAME, "AMFInit");
        assert_eq!(AMF_QUERY_VERSION_FUNCTION_NAME, "AMFQueryVersion");
        assert_eq!(FFMPEG_AMF_WRITER_ID, "ffmpeg_amf");
    }

    #[test]
    fn guid_layout() {
        assert_eq!(core::mem::size_of::<AMFGuid>(), 16);
        assert_eq!(core::mem::align_of::<AMFGuid>(), 4);
        let g = IID_AMFContext1;
        let mut bytes = [0u8; 16];
        bytes[0..4].copy_from_slice(&g.data1.to_le_bytes());
        bytes[4..6].copy_from_slice(&g.data2.to_le_bytes());
        bytes[6..8].copy_from_slice(&g.data3.to_le_bytes());
        bytes[8] = g.data41;
        bytes[9] = g.data42;
        bytes[10] = g.data43;
        bytes[11] = g.data44;
        bytes[12] = g.data45;
        bytes[13] = g.data46;
        bytes[14] = g.data47;
        bytes[15] = g.data48;
        assert_eq!(
            bytes,
            [0x68, 0xf8, 0xe9, 0xd9, 0x20, 0x62, 0xc6, 0x44, 0xa2, 0x2f, 0x7c, 0xd6, 0xda, 0xc6, 0x86, 0x46]
        );
        assert_eq!(
            IID_AMFContext2,
            AMFGuid {
                data1: 0x7262_41d3,
                data2: 0xbd46,
                data3: 0x4e90,
                data41: 0x99,
                data42: 0x68,
                data43: 0x93,
                data44: 0xe0,
                data45: 0x7e,
                data46: 0xa2,
                data47: 0x98,
                data48: 0x4d,
            }
        );
        assert_eq!(
            IID_AMFSurface1,
            AMFGuid {
                data1: 0xd236_db3e,
                data2: 0x6945,
                data3: 0x4158,
                data41: 0xad,
                data42: 0x29,
                data43: 0x4a,
                data44: 0x8a,
                data45: 0x38,
                data46: 0x6b,
                data47: 0xfc,
                data48: 0x61,
            }
        );
    }

    #[test]
    fn hdr_metadata_layout() {
        assert_eq!(core::mem::size_of::<AMFHDRMetadata>(), 28);
        assert_eq!(core::mem::align_of::<AMFHDRMetadata>(), 4);
        assert_eq!(AMFHDRMetadata::SIZE, 28);
        let zero = AMFHDRMetadata::default();
        assert_eq!(zero.red_primary, [0, 0]);
        assert_eq!(zero.max_mastering_luminance, 0);
        assert_eq!(zero.max_content_light_level, 0);
    }

    #[test]
    fn format_map_roundtrip() {
        assert_eq!(FORMAT_MAP_LEN, 13);
        // Every entry maps av -> amf -> av (the map is not injective on the
        // amf side: BGRA/BGR0 and RGBA/RGB0 share AMF formats; the reverse
        // map returns the FIRST match, exactly like C).
        for entry in FORMAT_MAP {
            assert_eq!(
                av_amf_to_av_format(entry.amf_format),
                FORMAT_MAP
                    .iter()
                    .find(|e| e.amf_format == entry.amf_format)
                    .unwrap()
                    .av_format
            );
        }
        assert_eq!(av_av_to_amf_format(AV_PIX_FMT_NONE), AMF_SURFACE_UNKNOWN);
        assert_eq!(av_av_to_amf_format(AV_PIX_FMT_NV12), AMF_SURFACE_NV12);
        assert_eq!(av_av_to_amf_format(AV_PIX_FMT_BGR0), AMF_SURFACE_BGRA);
        assert_eq!(av_av_to_amf_format(AV_PIX_FMT_RGB0), AMF_SURFACE_RGBA);
        assert_eq!(av_av_to_amf_format(AV_PIX_FMT_BGRA), AMF_SURFACE_BGRA);
        assert_eq!(av_av_to_amf_format(AV_PIX_FMT_ARGB), AMF_SURFACE_ARGB);
        assert_eq!(av_av_to_amf_format(AV_PIX_FMT_RGBA), AMF_SURFACE_RGBA);
        assert_eq!(av_av_to_amf_format(AV_PIX_FMT_GRAY8), AMF_SURFACE_GRAY8);
        assert_eq!(av_av_to_amf_format(AV_PIX_FMT_YUV420P), AMF_SURFACE_YUV420P);
        assert_eq!(av_av_to_amf_format(AV_PIX_FMT_YUYV422), AMF_SURFACE_YUY2);
        assert_eq!(av_av_to_amf_format(AV_PIX_FMT_P010), AMF_SURFACE_P010);
        assert_eq!(av_av_to_amf_format(AV_PIX_FMT_X2BGR10), AMF_SURFACE_R10G10B10A2);
        assert_eq!(av_av_to_amf_format(AV_PIX_FMT_RGBAF16), AMF_SURFACE_RGBA_F16);
        assert_eq!(av_av_to_amf_format(0x7fff), AMF_SURFACE_UNKNOWN);
        // Reverse: the first match wins (C loop order).
        assert_eq!(av_amf_to_av_format(AMF_SURFACE_BGRA), AV_PIX_FMT_BGR0);
        assert_eq!(av_amf_to_av_format(AMF_SURFACE_RGBA), AV_PIX_FMT_RGB0);
        assert_eq!(av_amf_to_av_format(AMF_SURFACE_UNKNOWN), AV_PIX_FMT_NONE);
        assert_eq!(av_amf_to_av_format(999), AV_PIX_FMT_NONE);
    }

    #[test]
    fn color_profile_table() {
        // C: switch (color_space) { SMPTE170M / BT709 / BT2020_NCL|CL / default }
        let spaces = [
            AVCOL_SPC_SMPTE170M,
            AVCOL_SPC_BT709,
            AVCOL_SPC_BT2020_NCL,
            AVCOL_SPC_BT2020_CL,
            0,
            2,
            3,
            4,
            5,
            7,
            8,
            11,
            255,
        ];
        for &space in &spaces {
            for range in 0..4i32 {
                let want = match space {
                    AVCOL_SPC_SMPTE170M => {
                        if range == AVCOL_RANGE_JPEG {
                            AMF_VIDEO_CONVERTER_COLOR_PROFILE_FULL_601
                        } else {
                            AMF_VIDEO_CONVERTER_COLOR_PROFILE_601
                        }
                    }
                    AVCOL_SPC_BT709 => {
                        if range == AVCOL_RANGE_JPEG {
                            AMF_VIDEO_CONVERTER_COLOR_PROFILE_FULL_709
                        } else {
                            AMF_VIDEO_CONVERTER_COLOR_PROFILE_709
                        }
                    }
                    AVCOL_SPC_BT2020_NCL | AVCOL_SPC_BT2020_CL => {
                        if range == AVCOL_RANGE_JPEG {
                            AMF_VIDEO_CONVERTER_COLOR_PROFILE_FULL_2020
                        } else {
                            AMF_VIDEO_CONVERTER_COLOR_PROFILE_2020
                        }
                    }
                    _ => AMF_VIDEO_CONVERTER_COLOR_PROFILE_UNKNOWN,
                };
                assert_eq!(av_amf_get_color_profile(range, space), want, "space={space} range={range}");
            }
        }
    }

    #[test]
    fn hdr_metadata_conversions() {
        // A typical BT.2020 mastering display: primaries 0.265/0.675 etc.
        let mut meta = AVMasteringDisplayMetadata::default();
        meta.display_primaries[0][0] = AVRational::make_q(13250, 50000); // 0.265
        meta.display_primaries[0][1] = AVRational::make_q(33750, 50000); // 0.675
        meta.display_primaries[1][0] = AVRational::make_q(7500, 50000);
        meta.display_primaries[1][1] = AVRational::make_q(3750, 50000);
        meta.display_primaries[2][0] = AVRational::make_q(7500, 50000);
        meta.display_primaries[2][1] = AVRational::make_q(3750, 50000);
        meta.white_point[0] = AVRational::make_q(15635, 50000);
        meta.white_point[1] = AVRational::make_q(16450, 50000);
        meta.min_luminance = AVRational::make_q(1, 10000);
        meta.max_luminance = AVRational::make_q(1000, 1);
        meta.has_primaries = 1;
        meta.has_luminance = 1;

        let mut hdrmeta = AMFHDRMetadata::default();
        assert_eq!(
            av_amf_display_mastering_meta_to_hdrmeta(Some(&meta), Some(&mut hdrmeta)),
            0
        );
        assert_eq!(hdrmeta.red_primary, [13250, 33750]);
        assert_eq!(hdrmeta.green_primary, [7500, 3750]);
        assert_eq!(hdrmeta.blue_primary, [7500, 3750]);
        // 50000.0 * (15635.0 / 50000.0) is 15634.999... in f64 (the C
        // double math truncates to 15634 — bit-exact, not a rounding bug).
        assert_eq!(hdrmeta.white_point, [15634, 16450]);
        assert_eq!(hdrmeta.max_mastering_luminance, 1000 * 10000);
        assert_eq!(hdrmeta.min_mastering_luminance, 1);

        // FFMIN clamp: a primary > 1.0.  The C casts to amf_uint16 FIRST
        // (100000.0 -> 34464 by u16 wrap) and only then FFMINs with 50000,
        // so the clamp does NOT catch values above 65535 (upstream quirk,
        // bit-exact).
        let mut big = AVMasteringDisplayMetadata::default();
        big.display_primaries[0][0] = AVRational::make_q(2, 1);
        big.has_primaries = 1;
        let mut hdrmeta2 = AMFHDRMetadata::default();
        assert_eq!(
            av_amf_display_mastering_meta_to_hdrmeta(Some(&big), Some(&mut hdrmeta2)),
            0
        );
        assert_eq!(hdrmeta2.red_primary[0], 34464);

        // NULL display_meta -> EINVAL.
        let mut hdrmeta3 = AMFHDRMetadata::default();
        assert_eq!(
            av_amf_display_mastering_meta_to_hdrmeta(None, Some(&mut hdrmeta3)),
            AVERROR_EINVAL
        );

        // Light metadata: u32 -> u16 truncation.
        let light = AVContentLightMetadata {
            max_cll: 0x1_2345,
            max_fall: 0x1_ABCD,
        };
        let mut hdrmeta4 = AMFHDRMetadata::default();
        assert_eq!(av_amf_light_metadata_to_hdrmeta(Some(&light), Some(&mut hdrmeta4)), 0);
        assert_eq!(hdrmeta4.max_content_light_level, 0x2345);
        assert_eq!(hdrmeta4.max_frame_average_light_level, 0xABCD);
        assert_eq!(
            av_amf_light_metadata_to_hdrmeta(None, Some(&mut hdrmeta4)),
            AVERROR_EINVAL
        );
    }

    #[test]
    fn hdr_metadata_extract_attach_roundtrip() {
        let mut frame = AVFrame::new();
        // No side data -> ENODATA.
        let mut hdrmeta = AMFHDRMetadata::default();
        assert_eq!(av_amf_extract_hdr_metadata(Some(&frame), Some(&mut hdrmeta)), AVERROR_ENODATA);
        assert_eq!(av_amf_extract_hdr_metadata(None, Some(&mut hdrmeta)), AVERROR_EINVAL);

        // Attach a full set, then extract it back.
        let mut attached = AMFHDRMetadata {
            red_primary: [13250, 33750],
            green_primary: [7500, 3750],
            blue_primary: [7500, 3750],
            white_point: [15635, 16450],
            max_mastering_luminance: 10_000_000,
            min_mastering_luminance: 1,
            max_content_light_level: 1000,
            max_frame_average_light_level: 400,
        };
        assert_eq!(
            av_amf_attach_hdr_metadata(Some(&mut frame), Some(&attached)),
            0
        );
        assert_eq!(
            av_amf_attach_hdr_metadata(Some(&mut frame), None),
            AVERROR_EINVAL
        );

        let mut extracted = AMFHDRMetadata::default();
        assert_eq!(
            av_amf_extract_hdr_metadata(Some(&frame), Some(&mut extracted)),
            0
        );
        // Primaries / white point / luminance round-trip exactly.
        assert_eq!(extracted.red_primary, attached.red_primary);
        assert_eq!(extracted.green_primary, attached.green_primary);
        assert_eq!(extracted.blue_primary, attached.blue_primary);
        // The white point goes through f64: 50000 * (15635/50000) truncates
        // to 15634 (the C double math, bit-exact).
        assert_eq!(extracted.white_point, [15634, 16450]);
        assert_eq!(extracted.max_mastering_luminance, attached.max_mastering_luminance);
        // The C min_luminance quirk: attach wrote maxMasteringLuminance into
        // BOTH fields, so extract reads min back as 10000000 (not 1).
        assert_eq!(extracted.min_mastering_luminance, 10_000_000);
        assert_eq!(extracted.max_content_light_level, attached.max_content_light_level);
        assert_eq!(extracted.max_frame_average_light_level, attached.max_frame_average_light_level);

        // The C min_luminance quirk: attach writes maxMasteringLuminance
        // into BOTH fields; extract reads min back as the same value.
        let side = av_frame_get_side_data(&frame, frame_side_data::MASTERING_DISPLAY_METADATA)
            .expect("mastering side data");
        let meta = AVMasteringDisplayMetadata::from_bytes(side.data()).expect("payload");
        assert_eq!(meta.min_luminance, meta.max_luminance);
        assert_eq!(meta.has_luminance, 1);
        assert_eq!(meta.has_primaries, 1);

        // Content light side data.
        let side = av_frame_get_side_data(&frame, frame_side_data::CONTENT_LIGHT_LEVEL)
            .expect("content light side data");
        let light = AVContentLightMetadata::from_bytes(side.data()).expect("payload");
        assert_eq!(light.max_cll, 1000);
        assert_eq!(light.max_fall, 400);

        // maxContentLightLevel == 0 -> no content-light side data is created.
        let mut frame2 = AVFrame::new();
        attached.max_content_light_level = 0;
        assert_eq!(
            av_amf_attach_hdr_metadata(Some(&mut frame2), Some(&attached)),
            0
        );
        assert!(av_frame_get_side_data(&frame2, frame_side_data::CONTENT_LIGHT_LEVEL).is_none());
        let mut extracted2 = AMFHDRMetadata::default();
        assert_eq!(
            av_amf_extract_hdr_metadata(Some(&frame2), Some(&mut extracted2)),
            0
        );
        assert_eq!(extracted2.max_content_light_level, 0);
    }

    #[test]
    fn frames_get_constraints_table() {
        let mut dev = AVHWDeviceContext::new(AV_HWDEVICE_TYPE_AMF);
        let mut constraints = AVHWFramesConstraints::default();
        assert_eq!(
            amf_frames_get_constraints(&mut dev, None, &mut constraints),
            0
        );
        let sw = constraints.valid_sw_formats.expect("sw formats");
        let mut want: Vec<i32> = SUPPORTED_FORMATS.to_vec();
        want.push(AV_PIX_FMT_NONE);
        assert_eq!(sw, want);
        let hw = constraints.valid_hw_formats.expect("hw formats");
        assert_eq!(hw, vec![AV_PIX_FMT_AMF_SURFACE, AV_PIX_FMT_NONE]);
        assert_eq!(constraints.min_width, 0);
        assert_eq!(constraints.max_width, 0);
    }

    #[test]
    fn transfer_formats_table() {
        let mut ctx = AVHWFramesContext::default();
        let mut formats: Option<Vec<i32>> = None;
        assert_eq!(
            amf_transfer_get_formats(
                &mut ctx,
                AV_HWFRAME_TRANSFER_DIRECTION_FROM,
                &mut formats
            ),
            0
        );
        assert_eq!(formats, Some(SUPPORTED_TRANSFER_FORMATS.to_vec()));
    }

    #[test]
    fn device_type_names() {
        for (i, name) in [
            "none", "vdpau", "cuda", "vaapi", "dxva2", "qsv", "videotoolbox", "d3d11va",
            "drm", "opencl", "mediacodec", "vulkan", "d3d12va", "amf", "ohcodec",
        ]
        .iter()
        .enumerate()
        {
            assert_eq!(av_hwdevice_get_type_name(i as i32), Some(*name));
        }
        assert_eq!(av_hwdevice_get_type_name(-1), None);
        assert_eq!(av_hwdevice_get_type_name(15), None);
    }

    #[test]
    fn supported_formats_tables() {
        assert_eq!(SUPPORTED_FORMATS.len(), 11);
        assert_eq!(
            SUPPORTED_FORMATS,
            &[
                AV_PIX_FMT_NV12,
                AV_PIX_FMT_YUV420P,
                AV_PIX_FMT_BGRA,
                AV_PIX_FMT_RGBA,
                AV_PIX_FMT_BGR0,
                AV_PIX_FMT_P010,
                AV_PIX_FMT_X2BGR10,
                AV_PIX_FMT_RGBAF16,
                AV_PIX_FMT_D3D11,
                AV_PIX_FMT_D3D12,
                AV_PIX_FMT_DXVA2_VLD,
            ]
        );
        assert_eq!(SUPPORTED_TRANSFER_FORMATS.len(), 8);
        assert_eq!(SUPPORTED_TRANSFER_FORMATS[7], AV_PIX_FMT_NONE);
        assert!(CONFIG_D3D11VA && CONFIG_D3D12VA && CONFIG_DXVA2);
    }

    #[test]
    fn c_cast_helpers_match_x86_cvttsd2si() {
        // In-range: truncation toward zero.
        assert_eq!(c_cast_f64_u16(30000.7), 30000);
        assert_eq!(c_cast_f64_u16(0.0), 0);
        assert_eq!(c_cast_f64_u32(10000.9), 10000);
        // Negative: two's-complement truncation (x86 cvttsd2si + movzx).
        assert_eq!(c_cast_f64_u16(-1.0), 0xFFFF);
        assert_eq!(c_cast_f64_u16(-5.0), 0xFFFB);
        assert_eq!(c_cast_f64_u32(-1.0), 0xFFFF_FFFF);
        // > 65535 / > u32::MAX: low bits.
        assert_eq!(c_cast_f64_u16(65536.0), 0);
        assert_eq!(c_cast_f64_u16(70000.0), (70000u32 - 65536) as u16);
        assert_eq!(c_cast_f64_u32(4_294_967_296.0), 0);
        // NaN / out of i64 range: cvttsd2si -> i64::MIN -> low bits 0.
        assert_eq!(c_cast_f64_u16(f64::NAN), 0);
        assert_eq!(c_cast_f64_u32(f64::NAN), 0);
        assert_eq!(c_cast_f64_u16(f64::INFINITY), 0);
        assert_eq!(c_cast_f64_u32(f64::NEG_INFINITY), 0);
        assert_eq!(c_cast_f64_u16(1e30), 0);
        assert_eq!(c_cast_f64_u32(1e30), 0);
    }

    #[test]
    fn pixel_format_constants_match_crate() {
        // Cross-check the locally-defined constants against the crate's
        // pixfmt tables (av_pix_fmt_from_name).
        let cases: &[(i32, &str)] = &[
            (AV_PIX_FMT_AMF_SURFACE, "amf"),
            (AV_PIX_FMT_D3D11, "d3d11"),
            (AV_PIX_FMT_D3D12, "d3d12"),
            (AV_PIX_FMT_DXVA2_VLD, "dxva2_vld"),
            (AV_PIX_FMT_BGR0, "bgr0"),
            (AV_PIX_FMT_RGB0, "rgb0"),
            (AV_PIX_FMT_BGRA, "bgra"),
            (AV_PIX_FMT_ARGB, "argb"),
            (AV_PIX_FMT_RGBA, "rgba"),
            (AV_PIX_FMT_GRAY8, "gray"),
            (AV_PIX_FMT_YUV420P, "yuv420p"),
            (AV_PIX_FMT_YUYV422, "yuyv422"),
            (AV_PIX_FMT_NV12, "nv12"),
            (AV_PIX_FMT_P010, "p010le"),
            (AV_PIX_FMT_X2BGR10, "x2bgr10le"),
            (AV_PIX_FMT_RGBAF16, "rgbaf16le"),
        ];
        for &(v, name) in cases {
            assert_eq!(crate::pixfmt::av_pix_fmt_from_name(name), Some(v), "{name}");
        }
    }

    #[test]
    fn hwdevice_type_discriminants() {
        let cases: &[(AVHWDeviceType, i32)] = &[
            (AVHWDeviceType::None, 0),
            (AVHWDeviceType::Vdpau, 1),
            (AVHWDeviceType::Cuda, 2),
            (AVHWDeviceType::Vaapi, 3),
            (AVHWDeviceType::Dxva2, 4),
            (AVHWDeviceType::Qsv, 5),
            (AVHWDeviceType::Videotoolbox, 6),
            (AVHWDeviceType::D3d11va, 7),
            (AVHWDeviceType::Drm, 8),
            (AVHWDeviceType::Opencl, 9),
            (AVHWDeviceType::Mediacodec, 10),
            (AVHWDeviceType::Vulkan, 11),
            (AVHWDeviceType::D3d12va, 12),
            (AVHWDeviceType::Amf, 13),
            (AVHWDeviceType::Ohcodec, 14),
        ];
        for &(v, n) in cases {
            assert_eq!(v as i32, n, "{v:?}");
        }
        assert_eq!(AV_HWFRAME_TRANSFER_DIRECTION_FROM as i32, 0);
        assert_eq!(AV_HWFRAME_TRANSFER_DIRECTION_TO as i32, 1);
    }

    #[test]
    fn error_codes() {
        assert_eq!(AVERROR_ENOMEM, -12);
        assert_eq!(AVERROR_EINVAL, -22);
        assert_eq!(AVERROR_ENODEV, -19);
        assert_eq!(AVERROR_ENOSYS, -38);
        assert_eq!(AVERROR_ENODATA, -61);
        assert_eq!(AVERROR_EXTERNAL, -0x4554_5845);
        assert_eq!(AVERROR_UNKNOWN, -0x4E4B_4E55);
    }

    #[test]
    fn lock_hooks() {
        let mut lock = Box::new(AmfLock::new()) as Box<dyn Any + Send + Sync>;
        amf_lock_default(Some(lock.as_mut()));
        amf_unlock_default(Some(lock.as_mut()));
        // Unknown opaque: the C would crash; the port ignores it.
        let mut unknown = Box::new(0u8) as Box<dyn Any + Send + Sync>;
        amf_lock_default(Some(unknown.as_mut()));
        amf_unlock_default(Some(unknown.as_mut()));
        // A fresh device context has no lock installed yet (amf_device_init
        // installs the default hooks; see the oracle suite for the full
        // mock-context flow).
        let dev = AVHWDeviceContext::new(AV_HWDEVICE_TYPE_AMF);
        let ctx = device_priv(&dev);
        assert!(ctx.lock.is_none());
        assert!(ctx.unlock.is_none());
        assert!(ctx.lock_ctx.is_none());
    }
}
