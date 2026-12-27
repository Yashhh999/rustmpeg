//! `libavutil/hwcontext_vdpau.c` (FFmpeg release/9.1) — VDPAU hardware
//! context: the device/frames contexts, the VDPAU<->AVPixelFormat translation
//! tables, the surface pool and the software<->hardware transfer callbacks.
//!
//! # Source fidelity
//!
//! Every function is a literal port of the corresponding `static` function in
//! `libavutil/hwcontext_vdpau.c` (release/9.1, commit
//! `6f15ff604593a812df10eb506960fe870557fc76`), including the
//! `GET_CALLBACK` macro expansion, the `FFSWAP` plane swaps (with their
//! deliberate `from`/`to` asymmetry) and the exact `AVERROR`/`VdpStatus`
//! return values.  The VDPAU API types and constants come from
//! `<vdpau/vdpau.h>` (libvdpau, `VDPAU_VERSION 1`); the public
//! `AVVDPAUDeviceContext` comes from `libavutil/hwcontext_vdpau.h`; the
//! `AVHWDeviceContext` / `AVHWFramesContext` / `AVHWFramesConstraints` /
//! `HWContextType` shells come from `libavutil/hwcontext.h` +
//! `hwcontext_internal.h`.
//!
//! | C                                                        | Rust |
//! |----------------------------------------------------------|------|
//! | `VdpDevice`, `VdpVideoSurface`, `VdpChromaType`, `VdpYCbCrFormat`, `VdpFuncId` | `u32` (the C typedefs are `uint32_t`) |
//! | `VdpStatus`, `VdpBool`                                   | `i32` (C `enum` / `int`; constants keep the upstream values) |
//! | `VdpGetProcAddress(device, id, void **func)`             | [`VdpGetProcAddress`] with a typed [`VdpFuncPtr`] out-param (see below) |
//! | `VdpVideoSurfaceGetBitsYCbCr(surf, fmt, void *const *data, const uint32_t *pitches)` | [`VdpVideoSurfaceGetBitsYCbCr`] (`*const *mut u8`, `*const u32`) |
//! | `enum AVPixelFormat`                                     | `i32` (crate convention, `pixfmt.rs`) |
//! | `VDPAUDeviceContext.pix_fmts[i]` (`enum AVPixelFormat *`) | `Option<Arc<Vec<i32>>>` (C pointer into the device array; `Arc` models the shared ownership) |
//! | `av_buffer_pool_init2(sizeof(VdpVideoSurface), ctx, vdpau_pool_alloc, NULL)` | [`crate::buffer::av_buffer_pool_init2`] with a snapshotted [`VDPAUPoolOpaque`] |
//! | surface handle carried as the buffer *data pointer*      | 4-byte little-endian handle *content* + `data_offset[3]` mirror (see below) |
//! | `ffhwframesctx(ctx)->pool_internal`                      | [`AVHWFramesContext::pool_internal`] |
//!
//! # Safe-Rust adaptations (documented deviations)
//!
//! The crate is `#![forbid(unsafe_code)]`, so a few C idioms that are
//! undefined-behaviour-free in C but require `unsafe` in Rust are modelled
//! differently.  Observable behaviour is unchanged:
//!
//! 1. **`VdpGetProcAddress` out-parameter.**  C retrieves entry points as
//!    `void *` and casts them to the typed function pointer.  Rust has no
//!    safe `*mut c_void -> fn(..)` cast (it is `transmute`), so the out
//!    parameter is `&mut Option<VdpFuncPtr>`, a typed enum carrying the
//!    seven entry points FFmpeg ever requests.  A `VDP_STATUS_OK` response
//!    with a NULL/wrong-typed pointer is `AVERROR_UNKNOWN` here (C stores
//!    NULL/a mismatched pointer and crashes when the callback is invoked).
//! 2. **Surface handle encoding.**  C stores the `VdpVideoSurface` handle
//!    *as the buffer data pointer* (`av_buffer_create((uint8_t*)(uintptr_t)surf,
//!    sizeof(surf), ...)`) and reads it back as
//!    `(VdpVideoSurface)(uintptr_t)frame->data[3]`.  Safe Rust cannot
//!    manufacture a `Vec<u8>` whose data pointer is an arbitrary integer, so
//!    the handle is carried two ways, both written by [`vdpau_get_buffer`]:
//!    the 4-byte little-endian handle is the *content* of `frame.buf[0]`
//!    (this is what [`vdpau_buffer_free`] decodes when the surface is
//!    destroyed), and `frame.data_offset[3]` holds the handle value itself
//!    (the numeric mirror of C's `data[3]` pointer, which is what
//!    [`vdpau_frame_surface`] and the transfer functions read).  The
//!    `buf[0]` content is never read as pixels by any VDPAU code, exactly
//!    as in C.
//! 3. **Surface lifetime.**  C's frame `buf[0]` is the pool `AVBufferRef`
//!    itself, so dropping the last frame reference returns the surface to
//!    the pool.  The crate's `AVFrame.buf[0]` is the simplified
//!    `frame::AVBuffer` (an `Arc<Vec<u8>>` with no free callback), so the
//!    owning [`crate::buffer::AVBufferRef`] is moved into `frame.opaque`
//!    (`AVOpaque::new(buf)`).  `frame.rs` propagates `opaque` through
//!    `av_frame_ref`/`av_frame_replace`/`av_frame_clone`/`av_frame_move_ref`
//!    and drops it in `av_frame_unref`, so the surface lifetime matches C.
//!    **Limit:** VDPAU frames must not have their `opaque` field
//!    overwritten by user code (in C, `opaque` is a free user field).
//! 4. **Pool opaque snapshot.**  C passes the `AVHWFramesContext *` itself as
//!    the pool opaque and re-derives `surf_create`/`surf_destroy`/`device`/
//!    `chroma_type`/`width`/`height` from it in the alloc/free callbacks.
//!    Rust cannot store a non-owning reference to the context inside the
//!    pool (self-referential cycle), so [`vdpau_frames_init`] snapshots those
//!    five fields into [`VDPAUPoolOpaque`].  The C contract forbids
//!    mutating the frames context after init, so the snapshot is
//!    behaviourally identical — and strictly safer (a C buffer outliving
//!    its frames context would read freed memory).
//! 5. **`HAVE_VDPAU_X11` device creation.**  The `#if HAVE_VDPAU_X11` block
//!    (`vdpau_device_create`/`vdpau_device_free`, XOpenDisplay +
//!    `vdp_device_create_x11`) is **not ported**: this build has no X11
//!    VDPAU support (the Windows clean-room target has `HAVE_VDPAU_X11 0`).
//!    Callers fill [`AVVDPAUDeviceContext`] (`device` +
//!    `get_proc_address`) themselves and call [`vdpau_device_init`], which
//!    is exactly the non-X11 C flow.
//! 6. **Log context.**  `av_log(ctx, ...)` is emitted as
//!    `av_log(None, ...)`: the `AVClass`-based item name / log-level offset
//!    of the hwdevice/hwframe contexts is not modelled.  The message text,
//!    level and order are preserved.
//! 7. **Core lifecycle.**  `libavutil/hwcontext.c` is not part of this file.
//!    The backend callbacks are exposed with their C names and take the
//!    context explicitly; [`vdpau_frames_ctx_adopt_pool`] is the one line of
//!    `av_hwframe_ctx_init` tail needed to adopt `pool_internal` as the
//!    public `pool`.  Note: `hwcontext.rs` (the core port) landed in the
//!    workspace with a *different* core design (`hwctx: Option<Vec<u8>>`,
//!    `device_ctx: u64`, i32 device-type constants, an `AVBufferRef`+registry
//!    lifecycle).  This backend is **self-contained** with its own
//!    `AVHWDeviceContext` / `AVHWFramesContext` / `HWContextType` shells —
//!    the same pattern the sibling backend ports use (`hwcontext_vaapi.rs`
//!    and `hwcontext_vulkan.rs` each define their own shells and do not
//!    import `crate::hwcontext`).  Reconciling the two designs is a
//!    cross-cutting decision for the crate owner.
//!
//! # Limits
//!
//! * No real VDPAU driver is linked: all entry points are caller-supplied
//!   function pointers (the C API is already indirect).  The oracle tests
//!   drive the code with a mock backend.
//! * `av_frame_is_writable` / `av_buffer_is_writable` on a VDPAU frame report
//!   writable: `vdpau_pool_alloc` sets `AV_BUFFER_FLAG_READONLY` on the inner
//!   buffer, but the crate's `buffer.rs` pool re-wrap (`pool_alloc_buffer`)
//!   rebuilds the `AVBufferRef` with `flags = 0`.  C preserves the flag on
//!   the first allocation and drops it on recycled entries (an upstream
//!   quirk), so writability is not a usable cross-check here.
//! * `av_frame_get_plane_buffer(frame, 3)` returns `buf[0]` (the crate's
//!   `plane_exists(3)` sees the non-zero `data_offset[3]`), matching C.
//! * `sizeof(VDPAUDeviceContext)` / `sizeof(VDPAUFramesContext)` in the
//!   descriptor are the Rust struct sizes, not the C ABI sizes.

use std::any::Any;
use std::sync::Arc;

use crate::buffer::{
    av_buffer_create, av_buffer_pool_get, av_buffer_pool_init2, AVBufferPool, AVBufferRef,
    AV_BUFFER_FLAG_READONLY,
};
use crate::error::{averror, AVERROR_UNKNOWN};
use crate::frame::{AVBuffer, AVFrame, AVOpaque};
use crate::log::{av_log, AV_LOG_ERROR};
use crate::opt::{AVClass, AVDictionary};
use crate::pixfmt::{
    av_pix_fmt_name, AV_PIX_FMT_NONE, AV_PIX_FMT_NV12, AV_PIX_FMT_UYVY422, AV_PIX_FMT_YUV420P,
    AV_PIX_FMT_YUV422P, AV_PIX_FMT_YUV444P, AV_PIX_FMT_YUYV422,
};

// POSIX errno via AVERROR(e) = -(e) (errno.h).  Kept local: error.rs only
// carries the FFERRTAG family.
/// `AVERROR(ENOMEM)`.
pub const AVERROR_ENOMEM: i32 = averror(12);
/// `AVERROR(EINVAL)`.
pub const AVERROR_EINVAL: i32 = averror(22);
/// `AVERROR(ENOSYS)`.
pub const AVERROR_ENOSYS: i32 = averror(38);
/// `AVERROR(ERANGE)`.
pub const AVERROR_ERANGE: i32 = averror(34);

// ======================================================================
// <vdpau/vdpau.h> — basic types
// ======================================================================

/// `typedef uint32_t VdpDevice`.
pub type VdpDevice = u32;
/// `typedef uint32_t VdpVideoSurface`.
pub type VdpVideoSurface = u32;
/// `typedef uint32_t VdpChromaType`.
pub type VdpChromaType = u32;
/// `typedef uint32_t VdpYCbCrFormat`.
pub type VdpYCbCrFormat = u32;
/// `typedef int VdpBool`.
pub type VdpBool = i32;
/// `typedef uint32_t VdpFuncId`.
pub type VdpFuncId = u32;
/// `typedef enum { ... } VdpStatus` (C enum, used as `int`).
pub type VdpStatus = i32;

/// `VDP_TRUE`.
pub const VDP_TRUE: VdpBool = 1;
/// `VDP_FALSE`.
pub const VDP_FALSE: VdpBool = 0;
/// `VDP_INVALID_HANDLE`.
pub const VDP_INVALID_HANDLE: u32 = 0xffff_ffff;

// ----------------------------------------------------------------------
// VdpStatus
// ----------------------------------------------------------------------

/// `VDP_STATUS_OK`.
pub const VDP_STATUS_OK: VdpStatus = 0;
/// `VDP_STATUS_NO_IMPLEMENTATION`.
pub const VDP_STATUS_NO_IMPLEMENTATION: VdpStatus = 1;
/// `VDP_STATUS_DISPLAY_PREEMPTED`.
pub const VDP_STATUS_DISPLAY_PREEMPTED: VdpStatus = 2;
/// `VDP_STATUS_INVALID_HANDLE`.
pub const VDP_STATUS_INVALID_HANDLE: VdpStatus = 3;
/// `VDP_STATUS_INVALID_POINTER`.
pub const VDP_STATUS_INVALID_POINTER: VdpStatus = 4;
/// `VDP_STATUS_INVALID_CHROMA_TYPE`.
pub const VDP_STATUS_INVALID_CHROMA_TYPE: VdpStatus = 5;
/// `VDP_STATUS_INVALID_Y_CB_CR_FORMAT`.
pub const VDP_STATUS_INVALID_Y_CB_CR_FORMAT: VdpStatus = 6;
/// `VDP_STATUS_INVALID_RGBA_FORMAT`.
pub const VDP_STATUS_INVALID_RGBA_FORMAT: VdpStatus = 7;
/// `VDP_STATUS_INVALID_INDEXED_FORMAT`.
pub const VDP_STATUS_INVALID_INDEXED_FORMAT: VdpStatus = 8;
/// `VDP_STATUS_INVALID_COLOR_STANDARD`.
pub const VDP_STATUS_INVALID_COLOR_STANDARD: VdpStatus = 9;
/// `VDP_STATUS_INVALID_COLOR_TABLE_FORMAT`.
pub const VDP_STATUS_INVALID_COLOR_TABLE_FORMAT: VdpStatus = 10;
/// `VDP_STATUS_INVALID_BLEND_FACTOR`.
pub const VDP_STATUS_INVALID_BLEND_FACTOR: VdpStatus = 11;
/// `VDP_STATUS_INVALID_BLEND_EQUATION`.
pub const VDP_STATUS_INVALID_BLEND_EQUATION: VdpStatus = 12;
/// `VDP_STATUS_INVALID_FLAG`.
pub const VDP_STATUS_INVALID_FLAG: VdpStatus = 13;
/// `VDP_STATUS_INVALID_DECODER_PROFILE`.
pub const VDP_STATUS_INVALID_DECODER_PROFILE: VdpStatus = 14;
/// `VDP_STATUS_INVALID_VIDEO_MIXER_FEATURE`.
pub const VDP_STATUS_INVALID_VIDEO_MIXER_FEATURE: VdpStatus = 15;
/// `VDP_STATUS_INVALID_VIDEO_MIXER_PARAMETER`.
pub const VDP_STATUS_INVALID_VIDEO_MIXER_PARAMETER: VdpStatus = 16;
/// `VDP_STATUS_INVALID_VIDEO_MIXER_ATTRIBUTE`.
pub const VDP_STATUS_INVALID_VIDEO_MIXER_ATTRIBUTE: VdpStatus = 17;
/// `VDP_STATUS_INVALID_VIDEO_MIXER_PICTURE_STRUCTURE`.
pub const VDP_STATUS_INVALID_VIDEO_MIXER_PICTURE_STRUCTURE: VdpStatus = 18;
/// `VDP_STATUS_INVALID_FUNC_ID`.
pub const VDP_STATUS_INVALID_FUNC_ID: VdpStatus = 19;
/// `VDP_STATUS_INVALID_SIZE`.
pub const VDP_STATUS_INVALID_SIZE: VdpStatus = 20;
/// `VDP_STATUS_INVALID_VALUE`.
pub const VDP_STATUS_INVALID_VALUE: VdpStatus = 21;
/// `VDP_STATUS_INVALID_STRUCT_VERSION`.
pub const VDP_STATUS_INVALID_STRUCT_VERSION: VdpStatus = 22;
/// `VDP_STATUS_RESOURCES`.
pub const VDP_STATUS_RESOURCES: VdpStatus = 23;
/// `VDP_STATUS_HANDLE_DEVICE_MISMATCH`.
pub const VDP_STATUS_HANDLE_DEVICE_MISMATCH: VdpStatus = 24;
/// `VDP_STATUS_ERROR`.
pub const VDP_STATUS_ERROR: VdpStatus = 25;

// ----------------------------------------------------------------------
// VdpChromaType
// ----------------------------------------------------------------------

/// `VDP_CHROMA_TYPE_420`.
pub const VDP_CHROMA_TYPE_420: VdpChromaType = 0;
/// `VDP_CHROMA_TYPE_422`.
pub const VDP_CHROMA_TYPE_422: VdpChromaType = 1;
/// `VDP_CHROMA_TYPE_444`.
pub const VDP_CHROMA_TYPE_444: VdpChromaType = 2;
/// `VDP_CHROMA_TYPE_420_FIELD`.
pub const VDP_CHROMA_TYPE_420_FIELD: VdpChromaType = 3;
/// `VDP_CHROMA_TYPE_422_FIELD`.
pub const VDP_CHROMA_TYPE_422_FIELD: VdpChromaType = 4;
/// `VDP_CHROMA_TYPE_444_FIELD`.
pub const VDP_CHROMA_TYPE_444_FIELD: VdpChromaType = 5;
/// `VDP_CHROMA_TYPE_420_FRAME`.
pub const VDP_CHROMA_TYPE_420_FRAME: VdpChromaType = 6;
/// `VDP_CHROMA_TYPE_422_FRAME`.
pub const VDP_CHROMA_TYPE_422_FRAME: VdpChromaType = 7;
/// `VDP_CHROMA_TYPE_444_FRAME`.
pub const VDP_CHROMA_TYPE_444_FRAME: VdpChromaType = 8;
/// `VDP_CHROMA_TYPE_420_16`.
pub const VDP_CHROMA_TYPE_420_16: VdpChromaType = 9;
/// `VDP_CHROMA_TYPE_422_16`.
pub const VDP_CHROMA_TYPE_422_16: VdpChromaType = 10;
/// `VDP_CHROMA_TYPE_444_16`.
pub const VDP_CHROMA_TYPE_444_16: VdpChromaType = 11;
/// `VDP_CHROMA_TYPE_420_FIELD_16`.
pub const VDP_CHROMA_TYPE_420_FIELD_16: VdpChromaType = 12;
/// `VDP_CHROMA_TYPE_422_FIELD_16`.
pub const VDP_CHROMA_TYPE_422_FIELD_16: VdpChromaType = 13;
/// `VDP_CHROMA_TYPE_444_FIELD_16`.
pub const VDP_CHROMA_TYPE_444_FIELD_16: VdpChromaType = 14;
/// `VDP_CHROMA_TYPE_420_FRAME_16`.
pub const VDP_CHROMA_TYPE_420_FRAME_16: VdpChromaType = 15;
/// `VDP_CHROMA_TYPE_422_FRAME_16`.
pub const VDP_CHROMA_TYPE_422_FRAME_16: VdpChromaType = 16;
/// `VDP_CHROMA_TYPE_444_FRAME_16`.
pub const VDP_CHROMA_TYPE_444_FRAME_16: VdpChromaType = 17;

// ----------------------------------------------------------------------
// VdpYCbCrFormat
// ----------------------------------------------------------------------

/// `VDP_YCBCR_FORMAT_NV12`.
pub const VDP_YCBCR_FORMAT_NV12: VdpYCbCrFormat = 0;
/// `VDP_YCBCR_FORMAT_YV12`.
pub const VDP_YCBCR_FORMAT_YV12: VdpYCbCrFormat = 1;
/// `VDP_YCBCR_FORMAT_UYVY`.
pub const VDP_YCBCR_FORMAT_UYVY: VdpYCbCrFormat = 2;
/// `VDP_YCBCR_FORMAT_YUYV`.
pub const VDP_YCBCR_FORMAT_YUYV: VdpYCbCrFormat = 3;
/// `VDP_YCBCR_FORMAT_Y8U8V8A8`.
pub const VDP_YCBCR_FORMAT_Y8U8V8A8: VdpYCbCrFormat = 4;
/// `VDP_YCBCR_FORMAT_V8U8Y8A8`.
pub const VDP_YCBCR_FORMAT_V8U8Y8A8: VdpYCbCrFormat = 5;
/// `VDP_YCBCR_FORMAT_Y_UV_444`.
pub const VDP_YCBCR_FORMAT_Y_UV_444: VdpYCbCrFormat = 6;
/// `VDP_YCBCR_FORMAT_Y_U_V_444`.
pub const VDP_YCBCR_FORMAT_Y_U_V_444: VdpYCbCrFormat = 7;
/// `VDP_YCBCR_FORMAT_P010`.
pub const VDP_YCBCR_FORMAT_P010: VdpYCbCrFormat = 8;
/// `VDP_YCBCR_FORMAT_P016`.
pub const VDP_YCBCR_FORMAT_P016: VdpYCbCrFormat = 9;
/// `VDP_YCBCR_FORMAT_Y_U_V_444_16` (value 10 is reserved/skipped upstream).
pub const VDP_YCBCR_FORMAT_Y_U_V_444_16: VdpYCbCrFormat = 11;

// ----------------------------------------------------------------------
// VdpFuncId
// ----------------------------------------------------------------------

/// `VDP_FUNC_ID_GET_ERROR_STRING`.
pub const VDP_FUNC_ID_GET_ERROR_STRING: VdpFuncId = 0;
/// `VDP_FUNC_ID_GET_PROC_ADDRESS`.
pub const VDP_FUNC_ID_GET_PROC_ADDRESS: VdpFuncId = 1;
/// `VDP_FUNC_ID_GET_API_VERSION`.
pub const VDP_FUNC_ID_GET_API_VERSION: VdpFuncId = 2;
/// `VDP_FUNC_ID_GET_INFORMATION_STRING`.
pub const VDP_FUNC_ID_GET_INFORMATION_STRING: VdpFuncId = 4;
/// `VDP_FUNC_ID_DEVICE_DESTROY`.
pub const VDP_FUNC_ID_DEVICE_DESTROY: VdpFuncId = 5;
/// `VDP_FUNC_ID_GENERATE_CSC_MATRIX`.
pub const VDP_FUNC_ID_GENERATE_CSC_MATRIX: VdpFuncId = 6;
/// `VDP_FUNC_ID_VIDEO_SURFACE_QUERY_CAPABILITIES`.
pub const VDP_FUNC_ID_VIDEO_SURFACE_QUERY_CAPABILITIES: VdpFuncId = 7;
/// `VDP_FUNC_ID_VIDEO_SURFACE_QUERY_GET_PUT_BITS_Y_CB_CR_CAPABILITIES`.
pub const VDP_FUNC_ID_VIDEO_SURFACE_QUERY_GET_PUT_BITS_Y_CB_CR_CAPABILITIES: VdpFuncId = 8;
/// `VDP_FUNC_ID_VIDEO_SURFACE_CREATE`.
pub const VDP_FUNC_ID_VIDEO_SURFACE_CREATE: VdpFuncId = 9;
/// `VDP_FUNC_ID_VIDEO_SURFACE_DESTROY`.
pub const VDP_FUNC_ID_VIDEO_SURFACE_DESTROY: VdpFuncId = 10;
/// `VDP_FUNC_ID_VIDEO_SURFACE_GET_PARAMETERS`.
pub const VDP_FUNC_ID_VIDEO_SURFACE_GET_PARAMETERS: VdpFuncId = 11;
/// `VDP_FUNC_ID_VIDEO_SURFACE_GET_BITS_Y_CB_CR`.
pub const VDP_FUNC_ID_VIDEO_SURFACE_GET_BITS_Y_CB_CR: VdpFuncId = 12;
/// `VDP_FUNC_ID_VIDEO_SURFACE_PUT_BITS_Y_CB_CR`.
pub const VDP_FUNC_ID_VIDEO_SURFACE_PUT_BITS_Y_CB_CR: VdpFuncId = 13;
/// `VDP_FUNC_ID_BASE_WINSYS`.
pub const VDP_FUNC_ID_BASE_WINSYS: VdpFuncId = 0x1000;

// ----------------------------------------------------------------------
// Entry point typedefs
// ----------------------------------------------------------------------

/// `typedef VdpStatus VdpVideoSurfaceQueryGetPutBitsYCbCrCapabilities(VdpDevice, VdpChromaType, VdpYCbCrFormat, VdpBool *)`.
pub type VdpVideoSurfaceQueryGetPutBitsYCbCrCapabilities =
    fn(VdpDevice, VdpChromaType, VdpYCbCrFormat, &mut VdpBool) -> VdpStatus;
/// `typedef VdpStatus VdpVideoSurfaceGetBitsYCbCr(VdpVideoSurface, VdpYCbCrFormat, void *const *, uint32_t const *)`.
pub type VdpVideoSurfaceGetBitsYCbCr =
    fn(VdpVideoSurface, VdpYCbCrFormat, *const *mut u8, *const u32) -> VdpStatus;
/// `typedef VdpStatus VdpVideoSurfacePutBitsYCbCr(VdpVideoSurface, VdpYCbCrFormat, void const *const *, uint32_t const *)`.
pub type VdpVideoSurfacePutBitsYCbCr =
    fn(VdpVideoSurface, VdpYCbCrFormat, *const *const u8, *const u32) -> VdpStatus;
/// `typedef VdpStatus VdpVideoSurfaceCreate(VdpDevice, VdpChromaType, uint32_t, uint32_t, VdpVideoSurface *)`.
pub type VdpVideoSurfaceCreate =
    fn(VdpDevice, VdpChromaType, u32, u32, &mut VdpVideoSurface) -> VdpStatus;
/// `typedef VdpStatus VdpVideoSurfaceDestroy(VdpVideoSurface)`.
pub type VdpVideoSurfaceDestroy = fn(VdpVideoSurface) -> VdpStatus;
/// `typedef VdpStatus VdpGetInformationString(char const **)`.
pub type VdpGetInformationString = fn(&mut Option<*const i8>) -> VdpStatus;
/// `typedef VdpStatus VdpDeviceDestroy(VdpDevice)`.
pub type VdpDeviceDestroy = fn(VdpDevice) -> VdpStatus;

/// A retrieved VDPAU entry point (see deviation 1 in the module docs).
///
/// C's `VdpGetProcAddress` writes a `void *` that the caller casts to the
/// concrete typedef.  Safe Rust cannot perform that cast, so the pointer is
/// carried as this typed enum.  The variants cover every function id FFmpeg
/// requests (`GET_INFORMATION_STRING` and `DEVICE_DESTROY` are only used by
/// the unported `HAVE_VDPAU_X11` device creation path).
#[derive(Debug, Clone, Copy)]
pub enum VdpFuncPtr {
    /// `VDP_FUNC_ID_GET_INFORMATION_STRING`.
    GetInformationString(VdpGetInformationString),
    /// `VDP_FUNC_ID_DEVICE_DESTROY`.
    DeviceDestroy(VdpDeviceDestroy),
    /// `VDP_FUNC_ID_VIDEO_SURFACE_QUERY_GET_PUT_BITS_Y_CB_CR_CAPABILITIES`.
    QueryGetPutBitsYCbCrCapabilities(VdpVideoSurfaceQueryGetPutBitsYCbCrCapabilities),
    /// `VDP_FUNC_ID_VIDEO_SURFACE_CREATE`.
    VideoSurfaceCreate(VdpVideoSurfaceCreate),
    /// `VDP_FUNC_ID_VIDEO_SURFACE_DESTROY`.
    VideoSurfaceDestroy(VdpVideoSurfaceDestroy),
    /// `VDP_FUNC_ID_VIDEO_SURFACE_GET_BITS_Y_CB_CR`.
    VideoSurfaceGetBitsYCbCr(VdpVideoSurfaceGetBitsYCbCr),
    /// `VDP_FUNC_ID_VIDEO_SURFACE_PUT_BITS_Y_CB_CR`.
    VideoSurfacePutBitsYCbCr(VdpVideoSurfacePutBitsYCbCr),
}

/// `typedef VdpStatus VdpGetProcAddress(VdpDevice, VdpFuncId, void **)`.
///
/// The `void **` out-parameter is `&mut Option<VdpFuncPtr>` (deviation 1).
pub type VdpGetProcAddress =
    fn(VdpDevice, VdpFuncId, &mut Option<VdpFuncPtr>) -> VdpStatus;

/// `VdpFuncId` spelled out, for the `GET_CALLBACK` log messages.
#[must_use]
pub fn vdp_func_id_name(id: VdpFuncId) -> &'static str {
    match id {
        VDP_FUNC_ID_GET_ERROR_STRING => "VDP_FUNC_ID_GET_ERROR_STRING",
        VDP_FUNC_ID_GET_PROC_ADDRESS => "VDP_FUNC_ID_GET_PROC_ADDRESS",
        VDP_FUNC_ID_GET_API_VERSION => "VDP_FUNC_ID_GET_API_VERSION",
        VDP_FUNC_ID_GET_INFORMATION_STRING => "VDP_FUNC_ID_GET_INFORMATION_STRING",
        VDP_FUNC_ID_DEVICE_DESTROY => "VDP_FUNC_ID_DEVICE_DESTROY",
        VDP_FUNC_ID_GENERATE_CSC_MATRIX => "VDP_FUNC_ID_GENERATE_CSC_MATRIX",
        VDP_FUNC_ID_VIDEO_SURFACE_QUERY_CAPABILITIES => "VDP_FUNC_ID_VIDEO_SURFACE_QUERY_CAPABILITIES",
        VDP_FUNC_ID_VIDEO_SURFACE_QUERY_GET_PUT_BITS_Y_CB_CR_CAPABILITIES => {
            "VDP_FUNC_ID_VIDEO_SURFACE_QUERY_GET_PUT_BITS_Y_CB_CR_CAPABILITIES"
        }
        VDP_FUNC_ID_VIDEO_SURFACE_CREATE => "VDP_FUNC_ID_VIDEO_SURFACE_CREATE",
        VDP_FUNC_ID_VIDEO_SURFACE_DESTROY => "VDP_FUNC_ID_VIDEO_SURFACE_DESTROY",
        VDP_FUNC_ID_VIDEO_SURFACE_GET_PARAMETERS => "VDP_FUNC_ID_VIDEO_SURFACE_GET_PARAMETERS",
        VDP_FUNC_ID_VIDEO_SURFACE_GET_BITS_Y_CB_CR => "VDP_FUNC_ID_VIDEO_SURFACE_GET_BITS_Y_CB_CR",
        VDP_FUNC_ID_VIDEO_SURFACE_PUT_BITS_Y_CB_CR => "VDP_FUNC_ID_VIDEO_SURFACE_PUT_BITS_Y_CB_CR",
        _ => "VDP_FUNC_ID_UNKNOWN",
    }
}

// ======================================================================
// libavutil/hwcontext.h — core type shells (self-contained backend shells,
// matching the hwcontext_vaapi.rs / hwcontext_vulkan.rs convention; the
// core hwcontext.rs port uses a different design — see module docs)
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

/// `AVHWDeviceContext` (hwcontext.h).
///
/// The C struct is reference-counted through an `AVBufferRef`; this port
/// hands out the plain struct and the caller shares it with
/// `Arc<AVHWDeviceContext>` (the device is immutable after
/// `vdpau_device_init`, matching the C contract).  `av_class` is set by
/// `av_hwdevice_ctx_alloc` in C (the `hwdevice_ctx_class` of hwcontext.c);
/// it is `None` here (deviation 6).
pub struct AVHWDeviceContext {
    /// `const AVClass *av_class`.
    pub av_class: Option<Arc<AVClass>>,
    /// `enum AVHWDeviceType type`.
    pub type_: AVHWDeviceType,
    /// `void *hwctx` — the format-specific context (`VDPAUDeviceContext`).
    pub hwctx: Option<Box<dyn Any + Send + Sync>>,
    /// `void (*free)(struct AVHWDeviceContext *ctx)`.
    pub free: Option<fn(&mut AVHWDeviceContext)>,
    /// `void *user_opaque`.
    pub user_opaque: Option<Box<dyn Any + Send + Sync>>,
}

impl std::fmt::Debug for AVHWDeviceContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AVHWDeviceContext")
            .field("type", &self.type_)
            .field("hwctx", &self.hwctx.is_some())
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
    /// type (C also allocates the format-specific `hwctx`, which the caller
    /// fills before `av_hwdevice_ctx_init`).
    #[must_use]
    pub fn new(type_: AVHWDeviceType) -> Self {
        Self {
            av_class: None,
            type_,
            hwctx: None,
            free: None,
            user_opaque: None,
        }
    }
}

/// `AVHWFramesContext` (hwcontext.h) plus the `FFHWFramesContext` fields
/// that the C core keeps in the prefixed struct (`pool_internal`), exposed
/// here because the core lifecycle is not part of this backend.
///
/// `device_ref`/`device_ctx` are the same shared device (C:
/// `device_ctx = &device_ref->data`); both are `Arc` clones of one
/// `AVHWDeviceContext`.  `pool`/`pool_internal` are `Arc<AVBufferPool>`
/// because the crate's `AVBufferPool` is not `Clone` and C aliases one pool
/// through both fields.
pub struct AVHWFramesContext {
    /// `const AVClass *av_class`.
    pub av_class: Option<Arc<AVClass>>,
    /// `AVBufferRef *device_ref` (C reference to the device context).
    pub device_ref: Option<Arc<AVHWDeviceContext>>,
    /// `AVHWDeviceContext *device_ctx`.
    pub device_ctx: Option<Arc<AVHWDeviceContext>>,
    /// `void *hwctx` — the format-specific context (`VDPAUFramesContext`).
    pub hwctx: Option<Box<dyn Any + Send + Sync>>,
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
            hwctx: None,
            free: None,
            user_opaque: None,
            pool: None,
            pool_internal: None,
            initial_pool_size: 0,
            format: AV_PIX_FMT_NONE,
            sw_format: AV_PIX_FMT_NONE,
            width: 0,
            height: 0,
        }
    }
}

/// `AVHWFramesConstraints` (hwcontext.h).  The format lists are
/// `AV_PIX_FMT_NONE`-terminated `Vec<i32>`s (C: heap arrays owned by the
/// caller, released with [`av_hwframe_constraints_free`]).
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

/// C `int (*device_create)(AVHWDeviceContext *, const char *, AVDictionary *, int)`.
pub type HwDeviceCreate =
    fn(&mut AVHWDeviceContext, Option<&str>, Option<&AVDictionary>, i32) -> i32;
/// C `int (*device_derive)(AVHWDeviceContext *, AVHWDeviceContext *, AVDictionary *, int)`.
pub type HwDeviceDerive =
    fn(&mut AVHWDeviceContext, &mut AVHWDeviceContext, Option<&AVDictionary>, i32) -> i32;
/// C `int (*device_init)(AVHWDeviceContext *)`.
pub type HwDeviceInit = fn(&mut AVHWDeviceContext) -> i32;
/// C `void (*device_uninit)(AVHWDeviceContext *)`.
pub type HwDeviceUninit = fn(&mut AVHWDeviceContext);
/// C `int (*frames_get_constraints)(AVHWDeviceContext *, const void *, AVHWFramesConstraints *)`.
pub type HwFramesGetConstraints = fn(
    &mut AVHWDeviceContext,
    Option<&(dyn Any + Send + Sync)>,
    &mut AVHWFramesConstraints,
) -> i32;
/// C `int (*frames_init)(AVHWFramesContext *)`.
pub type HwFramesInit = fn(&mut AVHWFramesContext) -> i32;
/// C `void (*frames_uninit)(AVHWFramesContext *)`.
pub type HwFramesUninit = fn(&mut AVHWFramesContext);
/// C `int (*frames_get_buffer)(AVHWFramesContext *, AVFrame *)`.
pub type HwFramesGetBuffer = fn(&mut AVHWFramesContext, &mut AVFrame) -> i32;
/// C `AVBufferRef *(*transfer_buffer_alloc)(void *device_ref, size_t size)`.
pub type HwTransferBufferAlloc =
    fn(Option<&mut (dyn Any + Send + Sync)>, usize) -> Option<AVBufferRef>;
/// C `int (*transfer_get_formats)(AVHWFramesContext *, enum AVHWFrameTransferDirection, enum AVPixelFormat **)`.
pub type HwTransferGetFormats =
    fn(&mut AVHWFramesContext, AVHWFrameTransferDirection, &mut Option<Vec<i32>>) -> i32;
/// C `int (*transfer_data_to)(AVHWFramesContext *, AVFrame *dst, const AVFrame *src)`.
pub type HwTransferDataTo = fn(&mut AVHWFramesContext, &mut AVFrame, &AVFrame) -> i32;
/// C `int (*transfer_data_from)(AVHWFramesContext *, AVFrame *dst, const AVFrame *src)`.
pub type HwTransferDataFrom = fn(&mut AVHWFramesContext, &mut AVFrame, &AVFrame) -> i32;
/// C `int (*map_to)(AVHWFramesContext *, AVFrame *, const AVFrame *, int)`.
pub type HwMapTo = fn(&mut AVHWFramesContext, &mut AVFrame, &AVFrame, i32) -> i32;
/// C `int (*map_from)(AVHWFramesContext *, AVFrame *, const AVFrame *, int)`.
pub type HwMapFrom = fn(&mut AVHWFramesContext, &mut AVFrame, &AVFrame, i32) -> i32;
/// C `int (*frames_derive_to)(AVHWFramesContext *, AVHWFramesContext *, int)`.
pub type HwFramesDeriveTo = fn(&mut AVHWFramesContext, &mut AVHWFramesContext, i32) -> i32;
/// C `int (*frames_derive_from)(AVHWFramesContext *, AVHWFramesContext *, int)`.
pub type HwFramesDeriveFrom = fn(&mut AVHWFramesContext, &mut AVHWFramesContext, i32) -> i32;

/// `HWContextType` (hwcontext_internal.h) — the backend descriptor.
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
    pub device_create: Option<HwDeviceCreate>,
    /// `int (*device_derive)(AVHWDeviceContext *, AVHWDeviceContext *, AVDictionary *, int)`.
    pub device_derive: Option<HwDeviceDerive>,
    /// `int (*device_init)(AVHWDeviceContext *)`.
    pub device_init: Option<HwDeviceInit>,
    /// `void (*device_uninit)(AVHWDeviceContext *)`.
    pub device_uninit: Option<HwDeviceUninit>,
    /// `int (*frames_get_constraints)(AVHWDeviceContext *, const void *, AVHWFramesConstraints *)`.
    pub frames_get_constraints: Option<HwFramesGetConstraints>,
    /// `int (*frames_init)(AVHWFramesContext *)`.
    pub frames_init: Option<HwFramesInit>,
    /// `void (*frames_uninit)(AVHWFramesContext *)`.
    pub frames_uninit: Option<HwFramesUninit>,
    /// `int (*frames_get_buffer)(AVHWFramesContext *, AVFrame *)`.
    pub frames_get_buffer: Option<HwFramesGetBuffer>,
    /// `AVBufferRef *(*transfer_buffer_alloc)(void *device_ref, size_t size)`.
    pub transfer_buffer_alloc: Option<HwTransferBufferAlloc>,
    /// `int (*transfer_get_formats)(AVHWFramesContext *, enum AVHWFrameTransferDirection, enum AVPixelFormat **)`.
    pub transfer_get_formats: Option<HwTransferGetFormats>,
    /// `int (*transfer_data_to)(AVHWFramesContext *, AVFrame *dst, const AVFrame *src)`.
    pub transfer_data_to: Option<HwTransferDataTo>,
    /// `int (*transfer_data_from)(AVHWFramesContext *, AVFrame *dst, const AVFrame *src)`.
    pub transfer_data_from: Option<HwTransferDataFrom>,
    /// `int (*map_to)(AVHWFramesContext *, AVFrame *, const AVFrame *, int)`.
    pub map_to: Option<HwMapTo>,
    /// `int (*map_from)(AVHWFramesContext *, AVFrame *, const AVFrame *, int)`.
    pub map_from: Option<HwMapFrom>,
    /// `int (*frames_derive_to)(AVHWFramesContext *, AVHWFramesContext *, int)`.
    pub frames_derive_to: Option<HwFramesDeriveTo>,
    /// `int (*frames_derive_from)(AVHWFramesContext *, AVHWFramesContext *, int)`.
    pub frames_derive_from: Option<HwFramesDeriveFrom>,
}

// ======================================================================
// libavutil/hwcontext_vdpau.h — public device context
// ======================================================================

/// `AVVDPAUDeviceContext` (hwcontext_vdpau.h): the public, user-filled
/// device context.  `AVHWDeviceContext.hwctx` points at a
/// [`VDPAUDeviceContext`] whose first member is this struct.
#[derive(Debug, Clone, Copy)]
pub struct AVVDPAUDeviceContext {
    /// `VdpDevice device`.
    pub device: VdpDevice,
    /// `VdpGetProcAddress *get_proc_address`.
    pub get_proc_address: VdpGetProcAddress,
}

// ======================================================================
// libavutil/hwcontext_vdpau.c — private types (exposed for the oracle tests)
// ======================================================================

/// Native-endian `AVPixelFormat` aliases (pixfmt.h `AV_PIX_FMT_NE`) resolved
/// on this little-endian host.  The crate's `pixfmt` module exports the
/// `...LE` constants; the native aliases used by the C source are defined
/// here with their exact upstream values (cross-checked against
/// `av_pix_fmt_from_name` by the oracle test):
///
/// | constant | value | upstream alias |
/// |----------|-------|----------------|
/// | `AV_PIX_FMT_VDPAU` | 98 | — |
/// | `AV_PIX_FMT_NV16` | 101 | — |
/// | `AV_PIX_FMT_YUV444P16` | 49 | `AV_PIX_FMT_YUV444P16LE` |
/// | `AV_PIX_FMT_YUV420P10` | 62 | `AV_PIX_FMT_YUV420P10LE` |
/// | `AV_PIX_FMT_YUV420P12` | 123 | `AV_PIX_FMT_YUV420P12LE` |
/// | `AV_PIX_FMT_YUV422P10` | 64 | `AV_PIX_FMT_YUV422P10LE` |
/// | `AV_PIX_FMT_YUV444P10` | 68 | `AV_PIX_FMT_YUV444P10LE` |
/// | `AV_PIX_FMT_YUV444P12` | 131 | `AV_PIX_FMT_YUV444P12LE` |
/// | `AV_PIX_FMT_P010` | 158 | `AV_PIX_FMT_P010LE` |
/// | `AV_PIX_FMT_P016` | 169 | `AV_PIX_FMT_P016LE` |
pub const AV_PIX_FMT_VDPAU: i32 = 98;
/// `AV_PIX_FMT_NV16` (101).
pub const AV_PIX_FMT_NV16: i32 = 101;
/// `AV_PIX_FMT_YUV444P16` = `AV_PIX_FMT_YUV444P16LE` (49).
pub const AV_PIX_FMT_YUV444P16: i32 = 49;
/// `AV_PIX_FMT_YUV420P10` = `AV_PIX_FMT_YUV420P10LE` (62).
pub const AV_PIX_FMT_YUV420P10: i32 = 62;
/// `AV_PIX_FMT_YUV420P12` = `AV_PIX_FMT_YUV420P12LE` (123).
pub const AV_PIX_FMT_YUV420P12: i32 = 123;
/// `AV_PIX_FMT_YUV422P10` = `AV_PIX_FMT_YUV422P10LE` (64).
pub const AV_PIX_FMT_YUV422P10: i32 = 64;
/// `AV_PIX_FMT_YUV444P10` = `AV_PIX_FMT_YUV444P10LE` (68).
pub const AV_PIX_FMT_YUV444P10: i32 = 68;
/// `AV_PIX_FMT_YUV444P12` = `AV_PIX_FMT_YUV444P12LE` (131).
pub const AV_PIX_FMT_YUV444P12: i32 = 131;
/// `AV_PIX_FMT_P010` = `AV_PIX_FMT_P010LE` (158).
pub const AV_PIX_FMT_P010: i32 = 158;
/// `AV_PIX_FMT_P016` = `AV_PIX_FMT_P016LE` (169).
pub const AV_PIX_FMT_P016: i32 = 169;

/// `typedef struct VDPAUPixFmtMap { VdpYCbCrFormat vdpau_fmt; enum AVPixelFormat pix_fmt; }`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VDPAUPixFmtMap {
    /// `VdpYCbCrFormat vdpau_fmt`.
    pub vdpau_fmt: VdpYCbCrFormat,
    /// `enum AVPixelFormat pix_fmt`.
    pub pix_fmt: i32,
}

/// `static const VDPAUPixFmtMap pix_fmts_420[]` (including the
/// `{ 0, AV_PIX_FMT_NONE }` sentinel).  The `#ifdef VDP_YCBCR_FORMAT_P016`
/// entries are compiled in: every vdpau.h since libvdpau 1.2 defines
/// `VDP_YCBCR_FORMAT_P016`.
pub const PIX_FMTS_420: &[VDPAUPixFmtMap] = &[
    VDPAUPixFmtMap {
        vdpau_fmt: VDP_YCBCR_FORMAT_NV12,
        pix_fmt: AV_PIX_FMT_NV12,
    },
    VDPAUPixFmtMap {
        vdpau_fmt: VDP_YCBCR_FORMAT_YV12,
        pix_fmt: AV_PIX_FMT_YUV420P,
    },
    VDPAUPixFmtMap {
        vdpau_fmt: VDP_YCBCR_FORMAT_P016,
        pix_fmt: AV_PIX_FMT_P016,
    },
    VDPAUPixFmtMap {
        vdpau_fmt: VDP_YCBCR_FORMAT_P010,
        pix_fmt: AV_PIX_FMT_P010,
    },
    VDPAUPixFmtMap {
        vdpau_fmt: 0,
        pix_fmt: AV_PIX_FMT_NONE,
    },
];

/// `static const VDPAUPixFmtMap pix_fmts_422[]` (including the sentinel).
pub const PIX_FMTS_422: &[VDPAUPixFmtMap] = &[
    VDPAUPixFmtMap {
        vdpau_fmt: VDP_YCBCR_FORMAT_NV12,
        pix_fmt: AV_PIX_FMT_NV16,
    },
    VDPAUPixFmtMap {
        vdpau_fmt: VDP_YCBCR_FORMAT_YV12,
        pix_fmt: AV_PIX_FMT_YUV422P,
    },
    VDPAUPixFmtMap {
        vdpau_fmt: VDP_YCBCR_FORMAT_UYVY,
        pix_fmt: AV_PIX_FMT_UYVY422,
    },
    VDPAUPixFmtMap {
        vdpau_fmt: VDP_YCBCR_FORMAT_YUYV,
        pix_fmt: AV_PIX_FMT_YUYV422,
    },
    VDPAUPixFmtMap {
        vdpau_fmt: 0,
        pix_fmt: AV_PIX_FMT_NONE,
    },
];

/// `static const VDPAUPixFmtMap pix_fmts_444[]` (including the sentinel).
/// Both `#ifdef` blocks (`VDP_YCBCR_FORMAT_Y_U_V_444`,
/// `VDP_YCBCR_FORMAT_P016`) are compiled in.
pub const PIX_FMTS_444: &[VDPAUPixFmtMap] = &[
    VDPAUPixFmtMap {
        vdpau_fmt: VDP_YCBCR_FORMAT_Y_U_V_444,
        pix_fmt: AV_PIX_FMT_YUV444P,
    },
    VDPAUPixFmtMap {
        vdpau_fmt: VDP_YCBCR_FORMAT_Y_U_V_444_16,
        pix_fmt: AV_PIX_FMT_YUV444P16,
    },
    VDPAUPixFmtMap {
        vdpau_fmt: 0,
        pix_fmt: AV_PIX_FMT_NONE,
    },
];

/// The anonymous `struct { VdpChromaType chroma_type; enum AVPixelFormat frames_sw_format; const VDPAUPixFmtMap *map; }`
/// element type of `vdpau_pix_fmts[]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VDPAUPixFmtsEntry {
    /// `VdpChromaType chroma_type`.
    pub chroma_type: VdpChromaType,
    /// `enum AVPixelFormat frames_sw_format`.
    pub frames_sw_format: i32,
    /// `const VDPAUPixFmtMap *map`.
    pub map: &'static [VDPAUPixFmtMap],
}

/// `static const struct { ... } vdpau_pix_fmts[]`.  The five
/// `#ifdef VDP_YCBCR_FORMAT_P016` 16-bit entries are compiled in, so
/// `FF_ARRAY_ELEMS(vdpau_pix_fmts) == 8`.
pub const VDPAU_PIX_FMTS: &[VDPAUPixFmtsEntry] = &[
    VDPAUPixFmtsEntry {
        chroma_type: VDP_CHROMA_TYPE_420,
        frames_sw_format: AV_PIX_FMT_YUV420P,
        map: PIX_FMTS_420,
    },
    VDPAUPixFmtsEntry {
        chroma_type: VDP_CHROMA_TYPE_422,
        frames_sw_format: AV_PIX_FMT_YUV422P,
        map: PIX_FMTS_422,
    },
    VDPAUPixFmtsEntry {
        chroma_type: VDP_CHROMA_TYPE_444,
        frames_sw_format: AV_PIX_FMT_YUV444P,
        map: PIX_FMTS_444,
    },
    VDPAUPixFmtsEntry {
        chroma_type: VDP_CHROMA_TYPE_420_16,
        frames_sw_format: AV_PIX_FMT_YUV420P10,
        map: PIX_FMTS_420,
    },
    VDPAUPixFmtsEntry {
        chroma_type: VDP_CHROMA_TYPE_420_16,
        frames_sw_format: AV_PIX_FMT_YUV420P12,
        map: PIX_FMTS_420,
    },
    VDPAUPixFmtsEntry {
        chroma_type: VDP_CHROMA_TYPE_422_16,
        frames_sw_format: AV_PIX_FMT_YUV422P10,
        map: PIX_FMTS_422,
    },
    VDPAUPixFmtsEntry {
        chroma_type: VDP_CHROMA_TYPE_444_16,
        frames_sw_format: AV_PIX_FMT_YUV444P10,
        map: PIX_FMTS_444,
    },
    VDPAUPixFmtsEntry {
        chroma_type: VDP_CHROMA_TYPE_444_16,
        frames_sw_format: AV_PIX_FMT_YUV444P12,
        map: PIX_FMTS_444,
    },
];

/// `FF_ARRAY_ELEMS(vdpau_pix_fmts)` (8 with the P016 entries compiled in).
pub const VDPAU_PIX_FMTS_LEN: usize = VDPAU_PIX_FMTS.len();

/// `typedef struct VDPAUDeviceContext` (hwcontext_vdpau.c).
///
/// The callback fields are `Option<fn>` because C `av_mallocz`s the struct
/// (NULL callbacks) and [`vdpau_device_init`] fills them through
/// `GET_CALLBACK`; calling before init is UB in C (NULL call) and panics
/// here.
#[derive(Debug)]
pub struct VDPAUDeviceContext {
    /// `AVVDPAUDeviceContext p` (public part, first member in C).
    pub p: AVVDPAUDeviceContext,
    /// `VdpVideoSurfaceQueryGetPutBitsYCbCrCapabilities *get_transfer_caps`.
    pub get_transfer_caps: Option<VdpVideoSurfaceQueryGetPutBitsYCbCrCapabilities>,
    /// `VdpVideoSurfaceGetBitsYCbCr *get_data`.
    pub get_data: Option<VdpVideoSurfaceGetBitsYCbCr>,
    /// `VdpVideoSurfacePutBitsYCbCr *put_data`.
    pub put_data: Option<VdpVideoSurfacePutBitsYCbCr>,
    /// `VdpVideoSurfaceCreate *surf_create`.
    pub surf_create: Option<VdpVideoSurfaceCreate>,
    /// `VdpVideoSurfaceDestroy *surf_destroy`.
    pub surf_destroy: Option<VdpVideoSurfaceDestroy>,
    /// `enum AVPixelFormat *pix_fmts[FF_ARRAY_ELEMS(vdpau_pix_fmts)]`.
    pub pix_fmts: [Option<Arc<Vec<i32>>>; VDPAU_PIX_FMTS_LEN],
    /// `int nb_pix_fmts[FF_ARRAY_ELEMS(vdpau_pix_fmts)]`.
    pub nb_pix_fmts: [i32; VDPAU_PIX_FMTS_LEN],
}

impl VDPAUDeviceContext {
    /// `av_mallocz(sizeof(VDPAUDeviceContext))` with the public part filled.
    #[must_use]
    pub fn new(p: AVVDPAUDeviceContext) -> Self {
        Self {
            p,
            get_transfer_caps: None,
            get_data: None,
            put_data: None,
            surf_create: None,
            surf_destroy: None,
            pix_fmts: [const { None }; VDPAU_PIX_FMTS_LEN],
            nb_pix_fmts: [0; VDPAU_PIX_FMTS_LEN],
        }
    }
}

/// `typedef struct VDPAUFramesContext` (hwcontext_vdpau.c).
#[derive(Debug, Default)]
pub struct VDPAUFramesContext {
    /// `VdpVideoSurfaceGetBitsYCbCr *get_data`.
    pub get_data: Option<VdpVideoSurfaceGetBitsYCbCr>,
    /// `VdpVideoSurfacePutBitsYCbCr *put_data`.
    pub put_data: Option<VdpVideoSurfacePutBitsYCbCr>,
    /// `VdpChromaType chroma_type`.
    pub chroma_type: VdpChromaType,
    /// `int chroma_idx`.
    pub chroma_idx: i32,
    /// `const enum AVPixelFormat *pix_fmts` (C pointer into the device array;
    /// `Arc` clone of the device's `Vec`).
    pub pix_fmts: Option<Arc<Vec<i32>>>,
    /// `int nb_pix_fmts`.
    pub nb_pix_fmts: i32,
}

/// Pool opaque snapshot (deviation 4): the five fields
/// [`vdpau_pool_alloc`]/[`vdpau_buffer_free`] read from the C
/// `AVHWFramesContext *` opaque, copied at [`vdpau_frames_init`] time.
#[derive(Debug, Clone, Copy)]
pub struct VDPAUPoolOpaque {
    /// `device_priv->p.device`.
    pub device: VdpDevice,
    /// `priv->chroma_type`.
    pub chroma_type: VdpChromaType,
    /// `ctx->width`.
    pub width: i32,
    /// `ctx->height`.
    pub height: i32,
    /// `device_priv->surf_create`.
    pub surf_create: VdpVideoSurfaceCreate,
    /// `device_priv->surf_destroy`.
    pub surf_destroy: VdpVideoSurfaceDestroy,
}

// ======================================================================
// libavutil/hwcontext_vdpau.c — functions
// ======================================================================

/// `av_malloc_array(nmemb, sizeof(enum AVPixelFormat))` for a typed
/// `Vec<i32>`: the `av_size_mult` overflow check, the process-wide
/// `av_max_alloc` gate and OOM -> `None` are reproduced exactly.  C leaves
/// the block uninitialized; this port zeroes it (the crate-wide `av_malloc`
/// convention) and every caller overwrites all elements.
fn av_malloc_array_i32(nmemb: usize) -> Option<Vec<i32>> {
    let mut size = 0usize;
    if crate::mem::av_size_mult(nmemb, core::mem::size_of::<i32>(), &mut size) < 0 {
        return None;
    }
    if size > crate::mem::av_max_alloc_get() {
        return None;
    }
    let mut v: Vec<i32> = Vec::new();
    v.try_reserve_exact(nmemb).ok()?;
    v.resize(nmemb, 0);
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
/// expected type (the core allocates it from `device_hwctx_size` /
/// `frames_hwctx_size` before calling the backend).
fn device_priv(ctx: &AVHWDeviceContext) -> &VDPAUDeviceContext {
    ctx.hwctx
        .as_ref()
        .expect("AVHWDeviceContext.hwctx must be set")
        .downcast_ref::<VDPAUDeviceContext>()
        .expect("hwctx must be a VDPAUDeviceContext")
}

fn device_priv_mut(ctx: &mut AVHWDeviceContext) -> &mut VDPAUDeviceContext {
    ctx.hwctx
        .as_mut()
        .expect("AVHWDeviceContext.hwctx must be set")
        .downcast_mut::<VDPAUDeviceContext>()
        .expect("hwctx must be a VDPAUDeviceContext")
}

fn frames_priv(ctx: &AVHWFramesContext) -> &VDPAUFramesContext {
    ctx.hwctx
        .as_ref()
        .expect("AVHWFramesContext.hwctx must be set")
        .downcast_ref::<VDPAUFramesContext>()
        .expect("hwctx must be a VDPAUFramesContext")
}

fn frames_priv_mut(ctx: &mut AVHWFramesContext) -> &mut VDPAUFramesContext {
    ctx.hwctx
        .as_mut()
        .expect("AVHWFramesContext.hwctx must be set")
        .downcast_mut::<VDPAUFramesContext>()
        .expect("hwctx must be a VDPAUFramesContext")
}

/// Decode the surface handle from a pool buffer's 4-byte content
/// (deviation 2: C reads the handle from the data *pointer value*).
fn decode_surface_handle(data: &[u8]) -> Option<VdpVideoSurface> {
    let bytes: &[u8; 4] = data.get(..4)?.try_into().ok()?;
    Some(u32::from_le_bytes(*bytes))
}

/// `static int count_pixfmts(const VDPAUPixFmtMap *map)`.
pub fn count_pixfmts(map: &[VDPAUPixFmtMap]) -> i32 {
    let mut count = 0;
    let mut i = 0;
    while map[i].pix_fmt != AV_PIX_FMT_NONE {
        i += 1;
        count += 1;
    }
    count
}

/// `static int vdpau_init_pixmfts(AVHWDeviceContext *ctx)`.
pub fn vdpau_init_pixmfts(ctx: &mut AVHWDeviceContext) -> i32 {
    let priv_ = device_priv_mut(ctx);
    let device = priv_.p.device;
    let get_transfer_caps = priv_.get_transfer_caps;
    let mut i = 0;
    while i < VDPAU_PIX_FMTS_LEN {
        let map = VDPAU_PIX_FMTS[i].map;
        let nb_pix_fmts = count_pixfmts(map);

        // priv->pix_fmts[i] = av_malloc_array(nb_pix_fmts + 1, sizeof(*priv->pix_fmts[i]));
        let mut pix_fmts = match av_malloc_array_i32(nb_pix_fmts as usize + 1) {
            Some(v) => v,
            None => return AVERROR_ENOMEM,
        };

        let mut n = 0usize;
        let mut j = 0usize;
        while map[j].pix_fmt != AV_PIX_FMT_NONE {
            let mut supported: VdpBool = VDP_FALSE;
            let err = match get_transfer_caps {
                Some(f) => f(
                    device,
                    VDPAU_PIX_FMTS[i].chroma_type,
                    map[j].vdpau_fmt,
                    &mut supported,
                ),
                // C calls a NULL pointer here (device_init not run).
                None => return AVERROR_UNKNOWN,
            };
            if err == VDP_STATUS_OK && supported != 0 {
                pix_fmts[n] = map[j].pix_fmt;
                n += 1;
            }
            j += 1;
        }
        pix_fmts[n] = AV_PIX_FMT_NONE;
        n += 1;
        priv_.pix_fmts[i] = Some(Arc::new(pix_fmts));
        priv_.nb_pix_fmts[i] = n as i32;
        i += 1;
    }
    0
}

/// `GET_CALLBACK(id, result)`: fetch one entry point through
/// `VdpGetProcAddress`.  The C macro stringizes `id` into the log message;
/// `stringify!` reproduces that exactly.
macro_rules! get_callback {
    ($gpa:expr, $device:expr, $id:ident, $field:expr, $variant:ident) => {{
        let mut tmp: Option<VdpFuncPtr> = None;
        let err = ($gpa)($device, $id, &mut tmp);
        if err != VDP_STATUS_OK {
            av_log(
                None,
                AV_LOG_ERROR,
                &format!("Error getting the {} callback.\n", stringify!($id)),
            );
            return AVERROR_UNKNOWN;
        }
        // C stores the raw pointer (possibly NULL) and calls it later; a Rust
        // fn pointer cannot be NULL and a wrong-variant pointer would be UB
        // in C, so both fail here instead.
        match tmp {
            Some(VdpFuncPtr::$variant(f)) => $field = Some(f),
            _ => return AVERROR_UNKNOWN,
        }
    }};
}

/// `static int vdpau_device_init(AVHWDeviceContext *ctx)`.
pub fn vdpau_device_init(ctx: &mut AVHWDeviceContext) -> i32 {
    let priv_ = device_priv_mut(ctx);
    let device = priv_.p.device;
    let gpa = priv_.p.get_proc_address;

    get_callback!(
        gpa,
        device,
        VDP_FUNC_ID_VIDEO_SURFACE_QUERY_GET_PUT_BITS_Y_CB_CR_CAPABILITIES,
        priv_.get_transfer_caps,
        QueryGetPutBitsYCbCrCapabilities
    );
    get_callback!(
        gpa,
        device,
        VDP_FUNC_ID_VIDEO_SURFACE_GET_BITS_Y_CB_CR,
        priv_.get_data,
        VideoSurfaceGetBitsYCbCr
    );
    get_callback!(
        gpa,
        device,
        VDP_FUNC_ID_VIDEO_SURFACE_PUT_BITS_Y_CB_CR,
        priv_.put_data,
        VideoSurfacePutBitsYCbCr
    );
    get_callback!(
        gpa,
        device,
        VDP_FUNC_ID_VIDEO_SURFACE_CREATE,
        priv_.surf_create,
        VideoSurfaceCreate
    );
    get_callback!(
        gpa,
        device,
        VDP_FUNC_ID_VIDEO_SURFACE_DESTROY,
        priv_.surf_destroy,
        VideoSurfaceDestroy
    );

    let ret = vdpau_init_pixmfts(ctx);
    if ret < 0 {
        av_log(
            None,
            AV_LOG_ERROR,
            "Error querying the supported pixel formats\n",
        );
        return ret;
    }
    0
}

/// `static void vdpau_device_uninit(AVHWDeviceContext *ctx)`.
pub fn vdpau_device_uninit(ctx: &mut AVHWDeviceContext) {
    let priv_ = device_priv_mut(ctx);
    // for (i = 0; i < FF_ARRAY_ELEMS(priv->pix_fmts); i++) av_freep(&priv->pix_fmts[i]);
    for slot in priv_.pix_fmts.iter_mut() {
        *slot = None;
    }
}

/// `static int vdpau_frames_get_constraints(AVHWDeviceContext *ctx, const void *hwconfig, AVHWFramesConstraints *constraints)`.
pub fn vdpau_frames_get_constraints(
    ctx: &mut AVHWDeviceContext,
    _hwconfig: Option<&(dyn Any + Send + Sync)>,
    constraints: &mut AVHWFramesConstraints,
) -> i32 {
    let priv_ = device_priv(ctx);

    // constraints->valid_sw_formats = av_malloc_array(FF_ARRAY_ELEMS(vdpau_pix_fmts) + 1, ...);
    let mut valid_sw_formats = match av_malloc_array_i32(VDPAU_PIX_FMTS_LEN + 1) {
        Some(v) => v,
        None => {
            constraints.valid_sw_formats = None;
            return AVERROR_ENOMEM;
        }
    };

    let mut nb_sw_formats = 0usize;
    for i in 0..VDPAU_PIX_FMTS_LEN {
        if priv_.nb_pix_fmts[i] > 1 {
            valid_sw_formats[nb_sw_formats] = VDPAU_PIX_FMTS[i].frames_sw_format;
            nb_sw_formats += 1;
        }
    }
    valid_sw_formats[nb_sw_formats] = AV_PIX_FMT_NONE;
    constraints.valid_sw_formats = Some(valid_sw_formats);

    // constraints->valid_hw_formats = av_malloc_array(2, ...);
    let mut valid_hw_formats = match av_malloc_array_i32(2) {
        Some(v) => v,
        None => {
            constraints.valid_hw_formats = None;
            return AVERROR_ENOMEM;
        }
    };
    valid_hw_formats[0] = AV_PIX_FMT_VDPAU;
    valid_hw_formats[1] = AV_PIX_FMT_NONE;
    constraints.valid_hw_formats = Some(valid_hw_formats);

    0
}

/// `static void vdpau_buffer_free(void *opaque, uint8_t *data)`.
///
/// C casts the data *pointer* back to `VdpVideoSurface`; this port decodes
/// the 4-byte little-endian handle from the buffer content (deviation 2).
pub fn vdpau_buffer_free(opaque: Option<&mut (dyn Any + Send + Sync)>, data: Vec<u8>) {
    let Some(opaque) = opaque else {
        return;
    };
    let Some(o) = opaque.downcast_ref::<VDPAUPoolOpaque>() else {
        return;
    };
    let Some(surf) = decode_surface_handle(&data) else {
        // C would read the pointer value unconditionally; the pool only ever
        // stores 4-byte handle buffers, so this is unreachable.
        return;
    };
    // C ignores the VdpStatus return of surf_destroy.
    let _ = (o.surf_destroy)(surf);
}

/// `static AVBufferRef *vdpau_pool_alloc(void *opaque, size_t size)`.
pub fn vdpau_pool_alloc(
    opaque: Option<&mut (dyn Any + Send + Sync)>,
    _size: usize,
) -> Option<AVBufferRef> {
    let opaque = opaque?;
    let o = *opaque.downcast_ref::<VDPAUPoolOpaque>()?;

    let mut surf: VdpVideoSurface = 0;
    let err = (o.surf_create)(o.device, o.chroma_type, o.width as u32, o.height as u32, &mut surf);
    if err != VDP_STATUS_OK {
        av_log(
            None,
            AV_LOG_ERROR,
            "Error allocating a VDPAU video surface\n",
        );
        return None;
    }

    // C: av_buffer_create((uint8_t*)(uintptr_t)surf, sizeof(surf), vdpau_buffer_free, ctx, AV_BUFFER_FLAG_READONLY)
    let data = surf.to_le_bytes().to_vec();
    let buf_opaque: Box<dyn Any + Send + Sync> = Box::new(o);
    match av_buffer_create(
        data,
        Some(vdpau_buffer_free),
        Some(buf_opaque),
        AV_BUFFER_FLAG_READONLY,
    ) {
        Some(ret) => Some(ret),
        None => {
            // C: device_priv->surf_destroy(surf); return NULL;
            let _ = (o.surf_destroy)(surf);
            None
        }
    }
}

/// `static int vdpau_frames_init(AVHWFramesContext *ctx)`.
///
/// # Panics
///
/// Panics when `device_ctx`/`hwctx` are unset or the device was not
/// initialised (`surf_create`/`surf_destroy` still NULL) — C would call a
/// NULL function pointer in those cases.
pub fn vdpau_frames_init(ctx: &mut AVHWFramesContext) -> i32 {
    // Copy the fields the C code reads through ctx before borrowing hwctx.
    let sw_format = ctx.sw_format;
    let width = ctx.width;
    let height = ctx.height;
    let pool_present = ctx.pool.is_some();
    let device = ctx.device_ctx.clone().expect("device_ctx must be set");
    let device_priv = device
        .hwctx
        .as_ref()
        .expect("device hwctx must be set")
        .downcast_ref::<VDPAUDeviceContext>()
        .expect("device hwctx must be a VDPAUDeviceContext");

    let chroma_type;
    let nb_pix_fmts;
    {
        let priv_ = frames_priv_mut(ctx);
        let mut i = 0;
        while i < VDPAU_PIX_FMTS_LEN {
            if VDPAU_PIX_FMTS[i].frames_sw_format == sw_format {
                priv_.chroma_type = VDPAU_PIX_FMTS[i].chroma_type;
                priv_.chroma_idx = i as i32;
                priv_.pix_fmts = device_priv.pix_fmts[i].clone();
                priv_.nb_pix_fmts = device_priv.nb_pix_fmts[i];
                break;
            }
            i += 1;
        }
        // C reads priv->nb_pix_fmts after the loop even when no entry
        // matched (zero-initialized struct -> 0 -> ENOSYS).
        chroma_type = priv_.chroma_type;
        nb_pix_fmts = priv_.nb_pix_fmts;
    }
    if nb_pix_fmts < 2 {
        av_log(
            None,
            AV_LOG_ERROR,
            &format!(
                "Unsupported sw format: {}\n",
                pix_fmt_name_or_null(sw_format)
            ),
        );
        return AVERROR_ENOSYS;
    }

    if !pool_present {
        // ffhwframesctx(ctx)->pool_internal =
        //     av_buffer_pool_init2(sizeof(VdpVideoSurface), ctx, vdpau_pool_alloc, NULL);
        let opaque = VDPAUPoolOpaque {
            device: device_priv.p.device,
            chroma_type,
            width,
            height,
            surf_create: device_priv.surf_create.expect("surf_create (device_init not run)"),
            surf_destroy: device_priv.surf_destroy.expect("surf_destroy (device_init not run)"),
        };
        let pool = match av_buffer_pool_init2(
            core::mem::size_of::<VdpVideoSurface>(),
            Some(Box::new(opaque)),
            vdpau_pool_alloc,
            None,
        ) {
            Some(p) => p,
            None => return AVERROR_ENOMEM,
        };
        ctx.pool_internal = Some(Arc::new(pool));
    }

    {
        let priv_ = frames_priv_mut(ctx);
        priv_.get_data = device_priv.get_data;
        priv_.put_data = device_priv.put_data;
    }

    0
}

/// Core glue (hwcontext.c `av_hwframe_ctx_init()` tail, provisional):
/// `if (ctxi->pool_internal && !ctx->pool) ctx->pool = ctxi->pool_internal;`.
///
/// The VDPAU backend's [`vdpau_frames_init`] only fills `pool_internal`
/// (exactly like C); the core adopts it as the public `pool`.  Callers drive
/// the two-step flow explicitly: `vdpau_frames_init(ctx)` then
/// `vdpau_frames_ctx_adopt_pool(ctx)`.
pub fn vdpau_frames_ctx_adopt_pool(ctx: &mut AVHWFramesContext) {
    if ctx.pool.is_none() {
        ctx.pool = ctx.pool_internal.clone();
    }
}

/// `static int vdpau_get_buffer(AVHWFramesContext *ctx, AVFrame *frame)`.
///
/// # Panics
///
/// Panics when `ctx->pool` is unset (run [`vdpau_frames_ctx_adopt_pool`]
/// after [`vdpau_frames_init`]) or a pool buffer does not carry a 4-byte
/// handle — C would dereference NULL / read a garbage handle.
pub fn vdpau_get_buffer(ctx: &mut AVHWFramesContext, frame: &mut AVFrame) -> i32 {
    let pool = ctx
        .pool
        .as_ref()
        .expect("ctx->pool must be set (run vdpau_frames_ctx_adopt_pool)");
    let Some(buf) = av_buffer_pool_get(pool) else {
        return AVERROR_ENOMEM;
    };

    // C: frame->data[3] = frame->buf[0]->data — the handle IS the data pointer.
    let handle = decode_surface_handle(buf.data())
        .expect("pool buffer must carry a 4-byte VdpVideoSurface handle");
    frame.buf[0] = Some(AVBuffer::from_bytes(&handle.to_le_bytes()));
    frame.data_offset[3] = handle as usize;
    // Deviation 3: the owning AVBufferRef rides in frame.opaque so the
    // surface is returned to the pool when the last frame reference drops.
    frame.opaque = AVOpaque::new(buf);
    frame.format = AV_PIX_FMT_VDPAU;
    frame.width = ctx.width;
    frame.height = ctx.height;
    0
}

/// `static int vdpau_transfer_get_formats(AVHWFramesContext *ctx, enum AVHWFrameTransferDirection dir, enum AVPixelFormat **formats)`.
pub fn vdpau_transfer_get_formats(
    ctx: &mut AVHWFramesContext,
    _dir: AVHWFrameTransferDirection,
    formats: &mut Option<Vec<i32>>,
) -> i32 {
    let priv_ = frames_priv(ctx);

    if priv_.nb_pix_fmts == 1 {
        av_log(
            None,
            AV_LOG_ERROR,
            "No target formats are supported for this chroma type\n",
        );
        return AVERROR_ENOSYS;
    }

    // fmts = av_malloc_array(priv->nb_pix_fmts, sizeof(*fmts));
    let nb = priv_.nb_pix_fmts.max(0) as usize;
    let mut fmts = match av_malloc_array_i32(nb) {
        Some(v) => v,
        None => return AVERROR_ENOMEM,
    };
    // memcpy(fmts, priv->pix_fmts, sizeof(*fmts) * priv->nb_pix_fmts);
    if let Some(v) = &priv_.pix_fmts {
        let n = nb.min(v.len());
        fmts[..n].copy_from_slice(&v[..n]);
    }
    *formats = Some(fmts);
    0
}

/// Read the surface handle from a VDPAU frame (deviation 2).
///
/// C: `VdpVideoSurface surf = (VdpVideoSurface)(uintptr_t)src->data[3];`.
/// Returns `None` when `buf[0]` is absent (C would read a garbage handle).
#[must_use]
pub fn vdpau_frame_surface(frame: &AVFrame) -> Option<VdpVideoSurface> {
    frame.buf[0].as_ref()?;
    Some(frame.data_offset[3] as VdpVideoSurface)
}

/// The pool buffer reference owning a VDPAU frame's surface (deviation 3).
#[must_use]
pub fn vdpau_frame_surface_owner(frame: &AVFrame) -> Option<&AVBufferRef> {
    frame.opaque.get::<AVBufferRef>()
}

/// `static int vdpau_transfer_data_from(AVHWFramesContext *ctx, AVFrame *dst, const AVFrame *src)`.
pub fn vdpau_transfer_data_from(ctx: &mut AVHWFramesContext, dst: &mut AVFrame, src: &AVFrame) -> i32 {
    let priv_ = frames_priv(ctx);
    let surf = match vdpau_frame_surface(src) {
        Some(s) => s,
        None => return AVERROR_EINVAL,
    };

    let mut data: [*mut u8; 3] = [std::ptr::null_mut(); 3];
    let mut linesize: [u32; 3] = [0; 3];
    let mut i = 0usize;
    // for (i = 0; i < FF_ARRAY_ELEMS(data) && dst->data[i]; i++)
    while i < 3 && dst.plane_exists(i) {
        let ls = dst.linesize[i];
        if ls < 0 || i64::from(ls) > i64::from(u32::MAX) {
            av_log(
                None,
                AV_LOG_ERROR,
                &format!(
                    "The linesize {} cannot be represented as uint32\n",
                    ls
                ),
            );
            return AVERROR_ERANGE;
        }
        data[i] = dst.plane_mut(i).as_mut_ptr();
        linesize[i] = ls as u32;
        i += 1;
    }

    let map = VDPAU_PIX_FMTS[priv_.chroma_idx as usize].map;
    let mut vdpau_format: VdpYCbCrFormat = 0;
    let mut j = 0usize;
    while map[j].pix_fmt != AV_PIX_FMT_NONE {
        if map[j].pix_fmt == dst.format {
            vdpau_format = map[j].vdpau_fmt;
            break;
        }
        j += 1;
    }
    if map[j].pix_fmt == AV_PIX_FMT_NONE {
        av_log(
            None,
            AV_LOG_ERROR,
            &format!(
                "Unsupported target pixel format: {}\n",
                pix_fmt_name_or_null(dst.format)
            ),
        );
        return AVERROR_EINVAL;
    }

    // FFSWAP(void*, data[1], data[2]) — note: the _16 444 format is swapped
    // for FROM but not for TO (upstream asymmetry, preserved).
    if vdpau_format == VDP_YCBCR_FORMAT_YV12
        || vdpau_format == VDP_YCBCR_FORMAT_Y_U_V_444
        || vdpau_format == VDP_YCBCR_FORMAT_Y_U_V_444_16
    {
        data.swap(1, 2);
    }

    let err = match priv_.get_data {
        Some(f) => f(surf, vdpau_format, data.as_ptr(), linesize.as_ptr()),
        None => return AVERROR_UNKNOWN,
    };
    if err != VDP_STATUS_OK {
        av_log(
            None,
            AV_LOG_ERROR,
            "Error retrieving the data from a VDPAU surface\n",
        );
        return AVERROR_UNKNOWN;
    }
    0
}

/// `static int vdpau_transfer_data_to(AVHWFramesContext *ctx, AVFrame *dst, const AVFrame *src)`.
pub fn vdpau_transfer_data_to(ctx: &mut AVHWFramesContext, dst: &mut AVFrame, src: &AVFrame) -> i32 {
    let priv_ = frames_priv(ctx);
    let surf = match vdpau_frame_surface(dst) {
        Some(s) => s,
        None => return AVERROR_EINVAL,
    };

    let mut data: [*const u8; 3] = [std::ptr::null(); 3];
    let mut linesize: [u32; 3] = [0; 3];
    let mut i = 0usize;
    // for (i = 0; i < FF_ARRAY_ELEMS(data) && src->data[i]; i++)
    while i < 3 && src.plane_exists(i) {
        let ls = src.linesize[i];
        if ls < 0 || i64::from(ls) > i64::from(u32::MAX) {
            av_log(
                None,
                AV_LOG_ERROR,
                &format!(
                    "The linesize {} cannot be represented as uint32\n",
                    ls
                ),
            );
            return AVERROR_ERANGE;
        }
        data[i] = src.plane(i).as_ptr();
        linesize[i] = ls as u32;
        i += 1;
    }

    let map = VDPAU_PIX_FMTS[priv_.chroma_idx as usize].map;
    let mut vdpau_format: VdpYCbCrFormat = 0;
    let mut j = 0usize;
    while map[j].pix_fmt != AV_PIX_FMT_NONE {
        if map[j].pix_fmt == src.format {
            vdpau_format = map[j].vdpau_fmt;
            break;
        }
        j += 1;
    }
    if map[j].pix_fmt == AV_PIX_FMT_NONE {
        av_log(
            None,
            AV_LOG_ERROR,
            &format!(
                "Unsupported source pixel format: {}\n",
                pix_fmt_name_or_null(src.format)
            ),
        );
        return AVERROR_EINVAL;
    }

    // FFSWAP(const void*, data[1], data[2]) — only YV12 and Y_U_V_444 here
    // (Y_U_V_444_16 is NOT swapped for TO; upstream asymmetry, preserved).
    if vdpau_format == VDP_YCBCR_FORMAT_YV12 || vdpau_format == VDP_YCBCR_FORMAT_Y_U_V_444 {
        data.swap(1, 2);
    }

    let err = match priv_.put_data {
        Some(f) => f(surf, vdpau_format, data.as_ptr(), linesize.as_ptr()),
        None => return AVERROR_UNKNOWN,
    };
    if err != VDP_STATUS_OK {
        av_log(
            None,
            AV_LOG_ERROR,
            "Error uploading the data to a VDPAU surface\n",
        );
        return AVERROR_UNKNOWN;
    }
    0
}

/// `void av_hwframe_constraints_free(AVHWFramesConstraints **constraints)`
/// (hwcontext.c; the `Vec` fields free themselves when the struct is
/// dropped, so this just releases the caller's handle).
pub fn av_hwframe_constraints_free(constraints: &mut Option<AVHWFramesConstraints>) {
    *constraints = None;
}

/// `const HWContextType ff_hwcontext_type_vdpau` (hwcontext_vdpau.c).
///
/// `.device_create` is NULL: the `#if HAVE_VDPAU_X11` block is not compiled
/// (deviation 5).  `.pix_fmts` is the C compound literal
/// `(const enum AVPixelFormat[]){ AV_PIX_FMT_VDPAU, AV_PIX_FMT_NONE }`.
pub const FF_HWCONTEXT_TYPE_VDPAU: HWContextType = HWContextType {
    type_: AV_HWDEVICE_TYPE_VDPAU,
    name: "VDPAU",
    pix_fmts: &[AV_PIX_FMT_VDPAU, AV_PIX_FMT_NONE],
    device_hwctx_size: core::mem::size_of::<VDPAUDeviceContext>(),
    device_hwconfig_size: 0,
    frames_hwctx_size: core::mem::size_of::<VDPAUFramesContext>(),
    device_create: None,
    device_derive: None,
    device_init: Some(vdpau_device_init),
    device_uninit: Some(vdpau_device_uninit),
    frames_get_constraints: Some(vdpau_frames_get_constraints),
    frames_init: Some(vdpau_frames_init),
    frames_uninit: None,
    frames_get_buffer: Some(vdpau_get_buffer),
    transfer_buffer_alloc: None,
    transfer_get_formats: Some(vdpau_transfer_get_formats),
    transfer_data_to: Some(vdpau_transfer_data_to),
    transfer_data_from: Some(vdpau_transfer_data_from),
    map_to: None,
    map_from: None,
    frames_derive_to: None,
    frames_derive_from: None,
};

#[cfg(test)]
mod tests {
    use super::*;

    fn vdpau_device(gpa: VdpGetProcAddress) -> AVHWDeviceContext {
        let mut ctx = AVHWDeviceContext::new(AV_HWDEVICE_TYPE_VDPAU);
        ctx.hwctx = Some(Box::new(VDPAUDeviceContext::new(AVVDPAUDeviceContext {
            device: 1,
            get_proc_address: gpa,
        })));
        ctx
    }

    #[test]
    fn descriptor_fields() {
        let t = &FF_HWCONTEXT_TYPE_VDPAU;
        assert_eq!(t.type_, AV_HWDEVICE_TYPE_VDPAU);
        assert_eq!(t.name, "VDPAU");
        assert_eq!(t.pix_fmts, &[AV_PIX_FMT_VDPAU, AV_PIX_FMT_NONE]);
        assert_eq!(t.device_hwctx_size, core::mem::size_of::<VDPAUDeviceContext>());
        assert_eq!(t.frames_hwctx_size, core::mem::size_of::<VDPAUFramesContext>());
        assert!(t.device_create.is_none());
        assert!(t.device_init.is_some());
        assert!(t.device_uninit.is_some());
        assert!(t.frames_get_constraints.is_some());
        assert!(t.frames_init.is_some());
        assert!(t.frames_get_buffer.is_some());
        assert!(t.transfer_get_formats.is_some());
        assert!(t.transfer_data_to.is_some());
        assert!(t.transfer_data_from.is_some());
        assert!(t.map_to.is_none());
        assert!(t.map_from.is_none());
    }

    #[test]
    fn tables_are_none_terminated() {
        for map in [PIX_FMTS_420, PIX_FMTS_422, PIX_FMTS_444] {
            assert_eq!(count_pixfmts(map), map.len() as i32 - 1);
            assert_eq!(map[map.len() - 1].pix_fmt, AV_PIX_FMT_NONE);
        }
        assert_eq!(VDPAU_PIX_FMTS_LEN, 8);
        for e in VDPAU_PIX_FMTS {
            assert!(count_pixfmts(e.map) >= 1);
        }
    }

    #[test]
    fn frame_surface_accessor_roundtrip() {
        let mut frame = AVFrame::default();
        assert_eq!(vdpau_frame_surface(&frame), None);
        frame.buf[0] = Some(AVBuffer::from_bytes(&[7u8, 0, 0, 0]));
        frame.data_offset[3] = 7;
        assert_eq!(vdpau_frame_surface(&frame), Some(7));
    }
}
