//! `libavutil/hwcontext_vaapi.c` (FFmpeg release/9.1) — VAAPI hardware
//! context: the device/frames contexts, the VA-API <-> AVPixelFormat
//! translation tables, the surface pool, the software <-> hardware transfer
//! callbacks, the frame mapping (CPU memory + DRM PRIME) and the driver
//! quirk detection.
//!
//! # Source fidelity
//!
//! Every function is a literal port of the corresponding `static` function in
//! `libavutil/hwcontext_vaapi.c` (release/9.1), including the exact
//! `AVERROR`/`VAStatus` return values, the log messages, the `goto fail`
//! cleanup order and the upstream quirks (the `VA_FOURCC_Y412` guard on the
//! `Y410` DRM-map entry, the `from`/`to` chroma-swap asymmetry, the
//! `vaMapBuffer2` flag derivation).  The VA API types and constants come from
//! `<va/va.h>` + `<va/va_drmcommon.h>` + `<va/va_drm.h>` (libva); the DRM
//! fourccs from `<drm_fourcc.h>`; the public `AVVAAPIDeviceContext` /
//! `AVVAAPIFramesContext` / `AVVAAPIHWConfig` from
//! `libavutil/hwcontext_vaapi.h`; the `AVHWDeviceContext` /
//! `AVHWFramesContext` / `AVHWFramesConstraints` / `HWContextType` /
//! `HWMapDescriptor` shells from `libavutil/hwcontext.h` +
//! `hwcontext_internal.h`; the DRM descriptors from `libavutil/hwcontext_drm.h`.
//!
//! | C                                                        | Rust |
//! |----------------------------------------------------------|------|
//! | `VADisplay` (`void *`)                                   | `usize` (0 = NULL) |
//! | `VAConfigID`, `VASurfaceID`, `VABufferID`, `VAImageID`   | `u32` (C `unsigned int`) |
//! | `VAStatus`                                               | `i32` (C `int`) |
//! | `VAGenericValue` (tagged union with `void *` payloads)   | [`VAGenericValue`] enum carrying the two typed pointer payloads by value |
//! | `VASurfaceAttribExternalBuffers.buffers` (`uintptr_t *`) | `Vec<usize>` |
//! | `enum AVPixelFormat`                                     | `i32` (crate convention, `pixfmt.rs`) |
//! | surface handle carried as the buffer *data pointer*      | 4-byte little-endian handle *content* + `data_offset[3]` mirror (see below) |
//! | `av_buffer_pool_init2(sizeof(VASurfaceID), ctx, vaapi_pool_alloc, NULL)` | [`crate::buffer::av_buffer_pool_init2`] with a snapshotted [`VAAPIPoolOpaque`] |
//! | `ffhwframesctx(ctx)->pool_internal`                      | [`AVHWFramesContext::pool_internal`] |
//! | `AVVAAPIFramesContext.surface_ids` / `.nb_surfaces`      | shared `Arc<Mutex<Vec<VASurfaceID>>>` + [`AVVAAPIFramesContext::nb_surfaces`] |
//! | `ff_hwframe_map_create(...)`                             | local [`ff_hwframe_map_create`] (hwcontext.c is not part of this module) |
//!
//! # Safe-Rust adaptations (documented deviations)
//!
//! The crate is `#![forbid(unsafe_code)]`, so a few C idioms that are
//! undefined-behaviour-free in C but require `unsafe` in Rust are modelled
//! differently.  Observable behaviour is unchanged:
//!
//! 1. **libva boundary.**  The C file calls libva (`vaInitialize`,
//!    `vaCreateSurfaces`, ...) directly.  Rust cannot link libva without FFI,
//!    so every entry point is a method of the [`VaApi`] trait.  A future FFI
//!    layer implements [`VaApi`] by forwarding to libva; the oracle tests
//!    drive the code with a mock backend.  The device context owns an
//!    `Arc<dyn VaApi>` (the C `VADisplay` handle alone is meaningless without
//!    it).  `vaErrorStr` is a trait method returning an owned `String`
//!    (C returns `const char *`).
//! 2. **Surface handle encoding.**  C stores the `VASurfaceID` *as the buffer
//!    data pointer* (`av_buffer_create((uint8_t*)(uintptr_t)surf,
//!    sizeof(surf), ...)`) and reads it back as
//!    `(VASurfaceID)(uintptr_t)frame->data[3]`.  Safe Rust cannot manufacture
//!    a `Vec<u8>` whose data pointer is an arbitrary integer, so the handle is
//!    carried two ways, both written by [`vaapi_get_buffer`]: the 4-byte
//!    little-endian handle is the *content* of `frame.buf[0]` (this is what
//!    [`vaapi_buffer_free`] decodes when the surface is destroyed), and
//!    `frame.data_offset[3]` holds the handle value itself (the numeric mirror
//!    of C's `data[3]` pointer, which is what the transfer/map functions and
//!    [`vaapi_frame_surface`] read).  The `buf[0]` content is never read as
//!    pixels by any VAAPI code, exactly as in C.
//! 3. **Surface lifetime.**  C's frame `buf[0]` is the pool `AVBufferRef`
//!    itself, so dropping the last frame reference returns the surface to the
//!    pool.  The crate's `AVFrame.buf[0]` is the simplified `frame::AVBuffer`
//!    (an `Arc<Vec<u8>>` with no free callback), so the owning
//!    [`crate::buffer::AVBufferRef`] is moved into `frame.opaque`
//!    (`AVOpaque::new(buf)`).  `frame.rs` propagates `opaque` through
//!    `av_frame_ref`/`av_frame_replace`/`av_frame_clone`/`av_frame_move_ref`
//!    and drops it in `av_frame_unref`, so the surface lifetime matches C.
//!    **Limit:** VAAPI frames must not have their `opaque` field overwritten
//!    by user code (in C, `opaque` is a free user field).
//! 4. **Pool opaque snapshot.**  C passes the `AVHWFramesContext *` itself as
//!    the pool opaque and re-derives `display`/`rt_format`/`attributes`/
//!    `width`/`height`/`initial_pool_size` from it in the alloc/free
//!    callbacks.  Rust cannot store a non-owning reference to the context
//!    inside the pool (self-referential cycle), so [`vaapi_frames_init`]
//!    snapshots those fields into [`VAAPIPoolOpaque`].  The C contract
//!    forbids mutating the frames context after init, so the snapshot is
//!    behaviourally identical — and strictly safer (a C buffer outliving its
//!    frames context would read freed memory).  The fixed-pool surface-ID
//!    list is the one piece of mutable state shared with the pool: it is an
//!    `Arc<Mutex<Vec<VASurfaceID>>>` also stored in
//!    `AVVAAPIFramesContext.surface_ids`.
//! 5. **Platform display acquisition.**  The `#if HAVE_VAAPI_DRM` /
//!    `#if HAVE_VAAPI_X11` / `#if HAVE_VAAPI_WIN32` blocks of
//!    `vaapi_device_create` (DRM render-node scanning, XOpenDisplay, DXGI
//!    COM) and the `#if HAVE_VAAPI_DRM` block of `vaapi_device_derive`
//!    (drmGetNodeTypeFromFd / drmGetRenderDeviceNameFromFd) are **not
//!    ported**: this clean-room build has no VA display backend
//!    ([`HAVE_VAAPI_DRM`], [`HAVE_VAAPI_X11`], [`HAVE_VAAPI_WIN32`] are all
//!    `false`, matching the Windows target; the VDPAU port made the same
//!    choice for X11).  [`vaapi_device_create`] ports the `connection_type`
//!    option parsing, the `driver` option, the no-display error path and the
//!    `vaapi_device_connect` tail; [`vaapi_device_derive`] returns
//!    `AVERROR(ENOSYS)` exactly like the C `#else` path.  Callers obtain a
//!    `VADisplay` from their own libva shim and call [`vaapi_device_connect`].
//! 6. **Log context.**  `av_log(ctx, ...)` is emitted as `av_log(None, ...)`:
//!    the `AVClass`-based item name / log-level offset of the
//!    hwdevice/hwframe contexts (defined in `hwcontext.c`, not ported) is not
//!    modelled.  The message text, level and order are preserved.
//! 7. **Core lifecycle.**  `libavutil/hwcontext.c` (PENDING upstream, marked
//!    not-feasible for the safe-Rust clean room) is not part of this file.
//!    The backend callbacks are exposed with their C names and take the
//!    context explicitly; [`vaapi_frames_ctx_adopt_pool`] is the one line of
//!    `av_hwframe_ctx_init` tail needed to adopt `pool_internal` as the
//!    public `pool`.
//! 8. **Mapped-buffer data.**  C's `vaMapBuffer2` returns a pointer into
//!    driver-owned memory; the frame's `data[i]` point into it and writes go
//!    straight to the GPU.  Safe Rust cannot share driver memory, so
//!    [`VaApi::va_map_buffer2`] returns an owned `Vec<u8>` copy which becomes
//!    the frame's `buf[0]` (planes at `data_offset[i]`), and
//!    [`VaApi::va_unmap_buffer`] receives the (possibly modified) bytes back
//!    so a backend can observe writes.  [`vaapi_frame_unmap`] is the explicit
//!    unmap-with-write-back (used by [`vaapi_transfer_data_to`]); dropping a
//!    mapped frame runs the same VA cleanup through the descriptor's `Drop`
//!    but hands back no data (read-only path).  **Limit:** writes through
//!    `AVFrame::plane_mut` copy-on-write detach the buffer, so the backend
//!    observes the pre-write snapshot unless [`vaapi_frame_unmap`] is called
//!    while the frame is still uniquely owned.
//! 9. **Mapping descriptor storage.**  C's `ff_hwframe_map_create` stores the
//!    `HWMapDescriptor` in `dst->buf[0]` with a free callback that runs the
//!    unmap.  The local [`ff_hwframe_map_create`] stores it in `dst.opaque`
//!    (the crate's `AVBuffer` has no drop callback); the descriptor's
//!    `VaapiMapPriv::Drop` runs the unmap when the last frame reference is
//!    dropped, matching C's lifetime.  DRM PRIME frames keep their
//!    `AVDRMFrameDescriptor` in `dst.opaque` too (`data_offset[0] = 0`
//!    marks them; C stores the descriptor pointer in `data[0]`).
//! 10. **`vaapi_map_from_drm` destination context.**  C reads
//!     `dst_fc = (AVHWFramesContext*)dst->hw_frames_ctx->data`; the crate's
//!     `AVFrame.hw_frames_ctx` is an opaque byte buffer, so the destination
//!     frames context cannot be recovered from the frame.  `av_hwframe_map`
//!     dispatches `map_to` on the *destination* frames context, so the `hwfc`
//!     argument IS `dst_fc`; the port uses it directly (documented, not a
//!     behaviour change).
//! 11. **`AVVAAPIFramesContext.nb_surfaces`.**  C's pool allocator writes
//!     `avfc->nb_surfaces` through the frames-context pointer.  The shared
//!     `Arc<Mutex<Vec<VASurfaceID>>>` is the authoritative state; the live
//!     count is [`AVVAAPIFramesContext::nb_surfaces`] (a method, not a
//!     field).
//! 12. **Allocation failure.**  `av_malloc`/`av_malloc_array` of struct
//!     arrays become `Vec::try_reserve_exact` (OOM -> `AVERROR(ENOMEM)`);
//!     the `av_size_mult` + `av_max_alloc` gate is reproduced for the
//!     `i32` format lists by [`av_malloc_array_i32`].  `av_mallocz` of the
//!     DRM descriptors becomes `Box::new(..::default())`.
//! 13. **Build-time configuration.**  `CONFIG_LIBDRM` is assumed `true` and
//!     `VA_CHECK_VERSION(1, 1, 0)` / `(0, 36, 0)` / `(0, 38, 0)` /
//!     `(1, 0, 0)` are assumed `true` (any libva a modern FFmpeg links
//!     against satisfies them), so the DRM PRIME import/export paths and the
//!     `vaSetDriverName` path are compiled in.  The `i965` driver-quirk
//!     entry is guarded by `#if !VA_CHECK_VERSION(1, 0, 0)` and is therefore
//!     excluded, exactly as upstream builds it.
//! 14. **`vaQueryVendorString` / `vaErrorStr`** return owned `String`s (C
//!     returns libva-owned `const char *`).  `close()` on exported DRM fds
//!     is abstracted as [`VaApi::va_close_fd`] (POSIX FFI is out of scope).
//!
//! # Limits
//!
//! * No real VA driver is linked: all entry points go through [`VaApi`].
//!   The oracle tests drive the code with a mock backend.
//! * No platform display creation (deviation 5); no X11/DRM/Win32 device
//!   nodes are opened.
//! * `av_frame_is_writable` on a VAAPI frame reports the `buf[0]` Arc count;
//!   the C `AV_BUFFER_FLAG_READONLY` flag lives on the hidden `AVBufferRef`
//!   in `opaque`, so the C `false` result is not reproduced.
//! * `av_frame_get_plane_buffer(frame, 3)` returns `buf[0]` (the crate's
//!   `plane_exists(3)` sees the non-zero `data_offset[3]`), matching C.
//! * `sizeof(VAAPIDeviceContext)` / `sizeof(VAAPIFramesContext)` in the
//!   descriptor are the Rust struct sizes, not the C ABI sizes.
//! * The mapped-buffer write-back limitation of deviation 8.

use std::any::Any;
use std::sync::{Arc, Mutex};

use crate::buffer::{
    av_buffer_create, av_buffer_pool_get, av_buffer_pool_init2, AVBufferPool, AVBufferRef,
    AV_BUFFER_FLAG_READONLY,
};
use crate::error::averror;
use crate::frame::{
    av_frame_alloc, av_frame_copy, av_frame_copy_props, av_frame_ref, AVBuffer, AVFrame, AVOpaque,
};
use crate::log::{av_log, AV_LOG_DEBUG, AV_LOG_ERROR, AV_LOG_VERBOSE};
use crate::opt::{av_dict_get, AVClass, AVDictionary};
use crate::pixfmt::{
    av_pix_fmt_name, AV_PIX_FMT_0RGB, AV_PIX_FMT_ABGR, AV_PIX_FMT_ARGB, AV_PIX_FMT_BGRA,
    AV_PIX_FMT_GRAY8, AV_PIX_FMT_NONE, AV_PIX_FMT_NV12, AV_PIX_FMT_RGBA, AV_PIX_FMT_UYVY422,
    AV_PIX_FMT_YUV411P, AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV422P, AV_PIX_FMT_YUV440P,
    AV_PIX_FMT_YUV444P, AV_PIX_FMT_YUYV422,
};

// POSIX errno via AVERROR(e) = -(e) (errno.h).  Kept local: error.rs only
// carries the FFERRTAG family.
/// `AVERROR(ENOMEM)`.
pub const AVERROR_ENOMEM: i32 = averror(12);
/// `AVERROR(EINVAL)`.
pub const AVERROR_EINVAL: i32 = averror(22);
/// `AVERROR(ENOSYS)`.
pub const AVERROR_ENOSYS: i32 = averror(38);
/// `AVERROR(EIO)`.
pub const AVERROR_EIO: i32 = averror(5);

// ======================================================================
// <va/va.h> — basic types
// ======================================================================

/// `typedef int VAStatus` (C `int`; constants keep the upstream values).
pub type VAStatus = i32;
/// `typedef void *VADisplay` — opaque window-system handle.  `0` is NULL
/// (the C code tests `if (hwctx->display)`).
pub type VADisplay = usize;
/// `typedef VAGenericID VAConfigID` (`unsigned int`).
pub type VAConfigID = u32;
/// `typedef VAGenericID VASurfaceID` (`unsigned int`).
pub type VASurfaceID = u32;
/// `typedef VAGenericID VABufferID` (`unsigned int`).
pub type VABufferID = u32;
/// `typedef VAGenericID VAImageID` (`unsigned int`).
pub type VAImageID = u32;

/// `VA_INVALID_ID` (`0xffffffff`).
pub const VA_INVALID_ID: u32 = 0xffff_ffff;
/// `VA_INVALID_SURFACE` (alias of [`VA_INVALID_ID`]).
pub const VA_INVALID_SURFACE: u32 = VA_INVALID_ID;

// ----------------------------------------------------------------------
// VAStatus
// ----------------------------------------------------------------------

/// `VA_STATUS_SUCCESS`.
pub const VA_STATUS_SUCCESS: VAStatus = 0x0000_0000;
/// `VA_STATUS_ERROR_OPERATION_FAILED`.
pub const VA_STATUS_ERROR_OPERATION_FAILED: VAStatus = 0x0000_0001;
/// `VA_STATUS_ERROR_ALLOCATION_FAILED`.
pub const VA_STATUS_ERROR_ALLOCATION_FAILED: VAStatus = 0x0000_0002;
/// `VA_STATUS_ERROR_INVALID_DISPLAY`.
pub const VA_STATUS_ERROR_INVALID_DISPLAY: VAStatus = 0x0000_0003;
/// `VA_STATUS_ERROR_INVALID_CONFIG`.
pub const VA_STATUS_ERROR_INVALID_CONFIG: VAStatus = 0x0000_0004;
/// `VA_STATUS_ERROR_INVALID_CONTEXT`.
pub const VA_STATUS_ERROR_INVALID_CONTEXT: VAStatus = 0x0000_0005;
/// `VA_STATUS_ERROR_INVALID_SURFACE`.
pub const VA_STATUS_ERROR_INVALID_SURFACE: VAStatus = 0x0000_0006;
/// `VA_STATUS_ERROR_INVALID_BUFFER`.
pub const VA_STATUS_ERROR_INVALID_BUFFER: VAStatus = 0x0000_0007;
/// `VA_STATUS_ERROR_INVALID_IMAGE`.
pub const VA_STATUS_ERROR_INVALID_IMAGE: VAStatus = 0x0000_0008;
/// `VA_STATUS_ERROR_INVALID_SUBPICTURE`.
pub const VA_STATUS_ERROR_INVALID_SUBPICTURE: VAStatus = 0x0000_0009;
/// `VA_STATUS_ERROR_ATTR_NOT_SUPPORTED`.
pub const VA_STATUS_ERROR_ATTR_NOT_SUPPORTED: VAStatus = 0x0000_000a;
/// `VA_STATUS_ERROR_MAX_NUM_EXCEEDED`.
pub const VA_STATUS_ERROR_MAX_NUM_EXCEEDED: VAStatus = 0x0000_000b;
/// `VA_STATUS_ERROR_UNSUPPORTED_PROFILE`.
pub const VA_STATUS_ERROR_UNSUPPORTED_PROFILE: VAStatus = 0x0000_000c;
/// `VA_STATUS_ERROR_UNSUPPORTED_ENTRYPOINT`.
pub const VA_STATUS_ERROR_UNSUPPORTED_ENTRYPOINT: VAStatus = 0x0000_000d;
/// `VA_STATUS_ERROR_UNSUPPORTED_RT_FORMAT`.
pub const VA_STATUS_ERROR_UNSUPPORTED_RT_FORMAT: VAStatus = 0x0000_000e;
/// `VA_STATUS_ERROR_UNSUPPORTED_BUFFERTYPE`.
pub const VA_STATUS_ERROR_UNSUPPORTED_BUFFERTYPE: VAStatus = 0x0000_000f;
/// `VA_STATUS_ERROR_SURFACE_BUSY`.
pub const VA_STATUS_ERROR_SURFACE_BUSY: VAStatus = 0x0000_0010;
/// `VA_STATUS_ERROR_FLAG_NOT_SUPPORTED`.
pub const VA_STATUS_ERROR_FLAG_NOT_SUPPORTED: VAStatus = 0x0000_0011;
/// `VA_STATUS_ERROR_INVALID_PARAMETER`.
pub const VA_STATUS_ERROR_INVALID_PARAMETER: VAStatus = 0x0000_0012;
/// `VA_STATUS_ERROR_RESOLUTION_NOT_SUPPORTED`.
pub const VA_STATUS_ERROR_RESOLUTION_NOT_SUPPORTED: VAStatus = 0x0000_0013;
/// `VA_STATUS_ERROR_UNIMPLEMENTED`.
pub const VA_STATUS_ERROR_UNIMPLEMENTED: VAStatus = 0x0000_0014;
/// `VA_STATUS_ERROR_SURFACE_IN_DISPLAYING`.
pub const VA_STATUS_ERROR_SURFACE_IN_DISPLAYING: VAStatus = 0x0000_0015;
/// `VA_STATUS_ERROR_INVALID_IMAGE_FORMAT`.
pub const VA_STATUS_ERROR_INVALID_IMAGE_FORMAT: VAStatus = 0x0000_0016;
/// `VA_STATUS_ERROR_DECODING_ERROR`.
pub const VA_STATUS_ERROR_DECODING_ERROR: VAStatus = 0x0000_0017;
/// `VA_STATUS_ERROR_ENCODING_ERROR`.
pub const VA_STATUS_ERROR_ENCODING_ERROR: VAStatus = 0x0000_0018;
/// `VA_STATUS_ERROR_INVALID_VALUE`.
pub const VA_STATUS_ERROR_INVALID_VALUE: VAStatus = 0x0000_0019;
/// `VA_STATUS_ERROR_UNSUPPORTED_FILTER`.
pub const VA_STATUS_ERROR_UNSUPPORTED_FILTER: VAStatus = 0x0000_0020;
/// `VA_STATUS_ERROR_INVALID_FILTER_CHAIN`.
pub const VA_STATUS_ERROR_INVALID_FILTER_CHAIN: VAStatus = 0x0000_0021;
/// `VA_STATUS_ERROR_HW_BUSY`.
pub const VA_STATUS_ERROR_HW_BUSY: VAStatus = 0x0000_0022;
/// `VA_STATUS_ERROR_UNSUPPORTED_MEMORY_TYPE`.
pub const VA_STATUS_ERROR_UNSUPPORTED_MEMORY_TYPE: VAStatus = 0x0000_0024;
/// `VA_STATUS_ERROR_NOT_ENOUGH_BUFFER`.
pub const VA_STATUS_ERROR_NOT_ENOUGH_BUFFER: VAStatus = 0x0000_0025;
/// `VA_STATUS_ERROR_TIMEDOUT`.
pub const VA_STATUS_ERROR_TIMEDOUT: VAStatus = 0x0000_0026;
/// `VA_STATUS_ERROR_UNKNOWN` (`0xFFFFFFFF` in va.h; as the C `int`
/// `VAStatus` this is the bit pattern `-1`).
pub const VA_STATUS_ERROR_UNKNOWN: VAStatus = -1;

// ----------------------------------------------------------------------
// VA_RT_FORMAT_*
// ----------------------------------------------------------------------

/// `VA_RT_FORMAT_YUV420`.
pub const VA_RT_FORMAT_YUV420: u32 = 0x0000_0001;
/// `VA_RT_FORMAT_YUV422`.
pub const VA_RT_FORMAT_YUV422: u32 = 0x0000_0002;
/// `VA_RT_FORMAT_YUV444`.
pub const VA_RT_FORMAT_YUV444: u32 = 0x0000_0004;
/// `VA_RT_FORMAT_YUV411`.
pub const VA_RT_FORMAT_YUV411: u32 = 0x0000_0008;
/// `VA_RT_FORMAT_YUV400`.
pub const VA_RT_FORMAT_YUV400: u32 = 0x0000_0010;
/// `VA_RT_FORMAT_YUV420_10`.
pub const VA_RT_FORMAT_YUV420_10: u32 = 0x0000_0100;
/// `VA_RT_FORMAT_YUV422_10`.
pub const VA_RT_FORMAT_YUV422_10: u32 = 0x0000_0200;
/// `VA_RT_FORMAT_YUV444_10`.
pub const VA_RT_FORMAT_YUV444_10: u32 = 0x0000_0400;
/// `VA_RT_FORMAT_YUV420_12`.
pub const VA_RT_FORMAT_YUV420_12: u32 = 0x0000_1000;
/// `VA_RT_FORMAT_YUV422_12`.
pub const VA_RT_FORMAT_YUV422_12: u32 = 0x0000_2000;
/// `VA_RT_FORMAT_YUV444_12`.
pub const VA_RT_FORMAT_YUV444_12: u32 = 0x0000_4000;
/// `VA_RT_FORMAT_RGB16`.
pub const VA_RT_FORMAT_RGB16: u32 = 0x0001_0000;
/// `VA_RT_FORMAT_RGB32`.
pub const VA_RT_FORMAT_RGB32: u32 = 0x0002_0000;
/// `VA_RT_FORMAT_RGBP`.
pub const VA_RT_FORMAT_RGBP: u32 = 0x0010_0000;
/// `VA_RT_FORMAT_RGB32_10`.
pub const VA_RT_FORMAT_RGB32_10: u32 = 0x0020_0000;
/// `VA_RT_FORMAT_PROTECTED`.
pub const VA_RT_FORMAT_PROTECTED: u32 = 0x8000_0000;
/// `VA_RT_FORMAT_RGB32_10BPP` (deprecated alias of [`VA_RT_FORMAT_RGB32_10`]).
pub const VA_RT_FORMAT_RGB32_10BPP: u32 = VA_RT_FORMAT_RGB32_10;
/// `VA_RT_FORMAT_YUV420_10BPP` (deprecated alias of [`VA_RT_FORMAT_YUV420_10`]).
pub const VA_RT_FORMAT_YUV420_10BPP: u32 = VA_RT_FORMAT_YUV420_10;

// ----------------------------------------------------------------------
// VA_FOURCC
// ----------------------------------------------------------------------

/// `VA_FOURCC(ch0, ch1, ch2, ch3)` — little-endian fourcc packing.
/// `as` casts are used because `From<u8>` is not const-stable.
#[must_use]
pub const fn va_fourcc(ch0: u8, ch1: u8, ch2: u8, ch3: u8) -> u32 {
    ch0 as u32 | (ch1 as u32) << 8 | (ch2 as u32) << 16 | (ch3 as u32) << 24
}

/// `VA_FOURCC_NV12`.
pub const VA_FOURCC_NV12: u32 = va_fourcc(b'N', b'V', b'1', b'2');
/// `VA_FOURCC_I420`.
pub const VA_FOURCC_I420: u32 = va_fourcc(b'I', b'4', b'2', b'0');
/// `VA_FOURCC_YV12`.
pub const VA_FOURCC_YV12: u32 = va_fourcc(b'Y', b'V', b'1', b'2');
/// `VA_FOURCC_IYUV`.
pub const VA_FOURCC_IYUV: u32 = va_fourcc(b'I', b'Y', b'U', b'V');
/// `VA_FOURCC_422H`.
pub const VA_FOURCC_422H: u32 = va_fourcc(b'4', b'2', b'2', b'H');
/// `VA_FOURCC_YV16`.
pub const VA_FOURCC_YV16: u32 = va_fourcc(b'Y', b'V', b'1', b'6');
/// `VA_FOURCC_UYVY`.
pub const VA_FOURCC_UYVY: u32 = va_fourcc(b'U', b'Y', b'V', b'Y');
/// `VA_FOURCC_YUY2`.
pub const VA_FOURCC_YUY2: u32 = va_fourcc(b'Y', b'U', b'Y', b'2');
/// `VA_FOURCC_Y210`.
pub const VA_FOURCC_Y210: u32 = va_fourcc(b'Y', b'2', b'1', b'0');
/// `VA_FOURCC_Y212`.
pub const VA_FOURCC_Y212: u32 = va_fourcc(b'Y', b'2', b'1', b'2');
/// `VA_FOURCC_411P`.
pub const VA_FOURCC_411P: u32 = va_fourcc(b'4', b'1', b'1', b'P');
/// `VA_FOURCC_422V`.
pub const VA_FOURCC_422V: u32 = va_fourcc(b'4', b'2', b'2', b'V');
/// `VA_FOURCC_444P`.
pub const VA_FOURCC_444P: u32 = va_fourcc(b'4', b'4', b'4', b'P');
/// `VA_FOURCC_XYUV`.
pub const VA_FOURCC_XYUV: u32 = va_fourcc(b'X', b'Y', b'U', b'V');
/// `VA_FOURCC_Y800`.
pub const VA_FOURCC_Y800: u32 = va_fourcc(b'Y', b'8', b'0', b'0');
/// `VA_FOURCC_P010`.
pub const VA_FOURCC_P010: u32 = va_fourcc(b'P', b'0', b'1', b'0');
/// `VA_FOURCC_P012`.
pub const VA_FOURCC_P012: u32 = va_fourcc(b'P', b'0', b'1', b'2');
/// `VA_FOURCC_BGRA`.
pub const VA_FOURCC_BGRA: u32 = va_fourcc(b'B', b'G', b'R', b'A');
/// `VA_FOURCC_BGRX`.
pub const VA_FOURCC_BGRX: u32 = va_fourcc(b'B', b'G', b'R', b'X');
/// `VA_FOURCC_RGBA`.
pub const VA_FOURCC_RGBA: u32 = va_fourcc(b'R', b'G', b'B', b'A');
/// `VA_FOURCC_RGBX`.
pub const VA_FOURCC_RGBX: u32 = va_fourcc(b'R', b'G', b'B', b'X');
/// `VA_FOURCC_ABGR`.
pub const VA_FOURCC_ABGR: u32 = va_fourcc(b'A', b'B', b'G', b'R');
/// `VA_FOURCC_XBGR`.
pub const VA_FOURCC_XBGR: u32 = va_fourcc(b'X', b'B', b'G', b'R');
/// `VA_FOURCC_ARGB`.
pub const VA_FOURCC_ARGB: u32 = va_fourcc(b'A', b'R', b'G', b'B');
/// `VA_FOURCC_XRGB`.
pub const VA_FOURCC_XRGB: u32 = va_fourcc(b'X', b'R', b'G', b'B');
/// `VA_FOURCC_X2R10G10B10` (va.h: `VA_FOURCC('X','R','3','0')` — the name
/// is historical, the fourcc is "XR30").
pub const VA_FOURCC_X2R10G10B10: u32 = va_fourcc(b'X', b'R', b'3', b'0');
/// `VA_FOURCC_Y410`.
pub const VA_FOURCC_Y410: u32 = va_fourcc(b'Y', b'4', b'1', b'0');
/// `VA_FOURCC_Y412`.
pub const VA_FOURCC_Y412: u32 = va_fourcc(b'Y', b'4', b'1', b'2');

// ----------------------------------------------------------------------
// VAGenericValue / VASurfaceAttrib
// ----------------------------------------------------------------------

/// `typedef enum { VAGenericValueTypeInteger = 1, ... } VAGenericValueType`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum VAGenericValueType {
    /// `VAGenericValueTypeInteger` (32-bit signed integer).
    Integer = 1,
    /// `VAGenericValueTypeFloat` (32-bit floating-point value).
    Float = 2,
    /// `VAGenericValueTypePointer` (generic pointer).
    Pointer = 3,
    /// `VAGenericValueTypeFunc` (pointer to function).
    Func = 4,
}

/// `typedef struct _VAGenericValue { VAGenericValueType type; union {...} value; }`.
///
/// C is a tagged union whose `Pointer` member is dereferenced by the driver.
/// Safe Rust cannot hand out a dereferenceable `void *`, so the two pointer
/// payloads this file passes are carried as typed variants (see the variant
/// docs); the numeric members keep their C names.
#[derive(Debug, Clone, PartialEq)]
pub enum VAGenericValue {
    /// C `value.i` with `type == VAGenericValueTypeInteger`.
    Integer(i32),
    /// C `value.f` with `type == VAGenericValueTypeFloat`.
    Float(f32),
    /// C `value.p` with `type == VAGenericValueTypePointer` (opaque address,
    /// never dereferenced by this module).
    Pointer(usize),
    /// C `value.p` pointing at a `VASurfaceAttribExternalBuffers`, used for
    /// `VASurfaceAttribExternalBufferDescriptor`.  The payload travels by
    /// value instead of behind a raw pointer.
    ExternalBuffers(Box<VASurfaceAttribExternalBuffers>),
    /// C `value.p` pointing at a `VADRMPRIMESurfaceDescriptor`, used for
    /// `VASurfaceAttribExternalBufferDescriptor` with
    /// `VA_SURFACE_ATTRIB_MEM_TYPE_DRM_PRIME_2`.
    DrmPrimeDescriptor(Box<VADRMPRIMESurfaceDescriptor>),
}

impl VAGenericValue {
    /// The C `value.type` tag implied by the variant.
    #[must_use]
    pub fn type_(&self) -> VAGenericValueType {
        match self {
            VAGenericValue::Integer(_) => VAGenericValueType::Integer,
            VAGenericValue::Float(_) => VAGenericValueType::Float,
            VAGenericValue::Pointer(_)
            | VAGenericValue::ExternalBuffers(_)
            | VAGenericValue::DrmPrimeDescriptor(_) => VAGenericValueType::Pointer,
        }
    }

    /// Read the C `value.i` member (0 for non-integer variants; C would read
    /// the union member regardless of the tag).
    #[must_use]
    pub fn integer(&self) -> i32 {
        match self {
            VAGenericValue::Integer(v) => *v,
            _ => 0,
        }
    }
}

/// `typedef enum { VASurfaceAttribNone = 0, ... } VASurfaceAttribType`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum VASurfaceAttribType {
    /// `VASurfaceAttribNone`.
    None = 0,
    /// `VASurfaceAttribPixelFormat` (FOURCC, int, read/write).
    PixelFormat = 1,
    /// `VASurfaceAttribMinWidth` (int, read-only).
    MinWidth = 2,
    /// `VASurfaceAttribMaxWidth` (int, read-only).
    MaxWidth = 3,
    /// `VASurfaceAttribMinHeight` (int, read-only).
    MinHeight = 4,
    /// `VASurfaceAttribMaxHeight` (int, read-only).
    MaxHeight = 5,
    /// `VASurfaceAttribMemoryType` (int, read/write).
    MemoryType = 6,
    /// `VASurfaceAttribExternalBufferDescriptor` (pointer, write).
    ExternalBufferDescriptor = 7,
    /// `VASurfaceAttribUsageHint` (int, read/write).
    UsageHint = 8,
    /// `VASurfaceAttribDRMFormatModifiers` (pointer, write).
    DrmFormatModifiers = 9,
    /// `VASurfaceAttribAlignmentSize` (int, read-only).
    AlignmentSize = 10,
    /// `VASurfaceAttribAllocationPolicy` (int, read/write).
    AllocationPolicy = 11,
    /// `VASurfaceAttribCount`.
    Count = 12,
}

/// `VA_SURFACE_ATTRIB_NOT_SUPPORTED`.
pub const VA_SURFACE_ATTRIB_NOT_SUPPORTED: u32 = 0x0000_0000;
/// `VA_SURFACE_ATTRIB_GETTABLE`.
pub const VA_SURFACE_ATTRIB_GETTABLE: u32 = 0x0000_0001;
/// `VA_SURFACE_ATTRIB_SETTABLE`.
pub const VA_SURFACE_ATTRIB_SETTABLE: u32 = 0x0000_0002;

/// `typedef struct _VASurfaceAttrib { VASurfaceAttribType type; uint32_t flags; VAGenericValue value; }`.
#[derive(Debug, Clone, PartialEq)]
pub struct VASurfaceAttrib {
    /// `type`.
    pub type_: VASurfaceAttribType,
    /// `flags` (see the `VA_SURFACE_ATTRIB_*` flags).
    pub flags: u32,
    /// `value`.
    pub value: VAGenericValue,
}

impl VASurfaceAttrib {
    /// Build an integer-valued attribute (the common case).
    #[must_use]
    pub fn integer(type_: VASurfaceAttribType, flags: u32, value: i32) -> Self {
        Self {
            type_,
            flags,
            value: VAGenericValue::Integer(value),
        }
    }
}

impl Default for VASurfaceAttrib {
    /// `av_mallocz` zeroed memory: `type = 0` (`VASurfaceAttribNone`),
    /// `flags = 0`, `value.i = 0`.
    fn default() -> Self {
        Self {
            type_: VASurfaceAttribType::None,
            flags: 0,
            value: VAGenericValue::Integer(0),
        }
    }
}

// ----------------------------------------------------------------------
// VASurfaceAttribMemoryType
// ----------------------------------------------------------------------

/// `VA_SURFACE_ATTRIB_MEM_TYPE_VA`.
pub const VA_SURFACE_ATTRIB_MEM_TYPE_VA: u32 = 0x0000_0001;
/// `VA_SURFACE_ATTRIB_MEM_TYPE_V4L2`.
pub const VA_SURFACE_ATTRIB_MEM_TYPE_V4L2: u32 = 0x0000_0002;
/// `VA_SURFACE_ATTRIB_MEM_TYPE_USER_PTR`.
pub const VA_SURFACE_ATTRIB_MEM_TYPE_USER_PTR: u32 = 0x0000_0004;
/// `VA_SURFACE_ATTRIB_MEM_TYPE_KERNEL_DRM` (va_drmcommon.h).
pub const VA_SURFACE_ATTRIB_MEM_TYPE_KERNEL_DRM: u32 = 0x1000_0000;
/// `VA_SURFACE_ATTRIB_MEM_TYPE_DRM_PRIME` (va_drmcommon.h, old single-object import).
pub const VA_SURFACE_ATTRIB_MEM_TYPE_DRM_PRIME: u32 = 0x2000_0000;
/// `VA_SURFACE_ATTRIB_MEM_TYPE_DRM_PRIME_2` (va_drmcommon.h).
pub const VA_SURFACE_ATTRIB_MEM_TYPE_DRM_PRIME_2: u32 = 0x4000_0000;
/// `VA_SURFACE_ATTRIB_MEM_TYPE_DRM_PRIME_3` (va_drmcommon.h).
pub const VA_SURFACE_ATTRIB_MEM_TYPE_DRM_PRIME_3: u32 = 0x0800_0000;

// ----------------------------------------------------------------------
// VAImageFormat / VAImage
// ----------------------------------------------------------------------

/// `VA_LSB_FIRST` (byte order).
pub const VA_LSB_FIRST: u32 = 1;
/// `VA_MSB_FIRST` (byte order).
pub const VA_MSB_FIRST: u32 = 2;
/// `VA_PADDING_LOW` (reserved array length).
pub const VA_PADDING_LOW: usize = 4;

/// `typedef struct _VAImageFormat { ... } VAImageFormat`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VAImageFormat {
    /// `fourcc`.
    pub fourcc: u32,
    /// `byte_order` (`VA_LSB_FIRST` / `VA_MSB_FIRST`).
    pub byte_order: u32,
    /// `bits_per_pixel`.
    pub bits_per_pixel: u32,
    /// `depth` (significant bits per pixel, RGB).
    pub depth: u32,
    /// `red_mask`.
    pub red_mask: u32,
    /// `green_mask`.
    pub green_mask: u32,
    /// `blue_mask`.
    pub blue_mask: u32,
    /// `alpha_mask`.
    pub alpha_mask: u32,
    /// `va_reserved[VA_PADDING_LOW]`.
    pub va_reserved: [u32; VA_PADDING_LOW],
}

/// `typedef struct _VAImage { ... } VAImage`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VAImage {
    /// `image_id`.
    pub image_id: VAImageID,
    /// `format`.
    pub format: VAImageFormat,
    /// `buf` (image data buffer).
    pub buf: VABufferID,
    /// `width`.
    pub width: u16,
    /// `height`.
    pub height: u16,
    /// `data_size`.
    pub data_size: u32,
    /// `num_planes` (cannot be greater than 3).
    pub num_planes: u32,
    /// `pitches[3]`.
    pub pitches: [u32; 3],
    /// `offsets[3]`.
    pub offsets: [u32; 3],
    /// `num_palette_entries` (0 for non-palette images).
    pub num_palette_entries: i32,
    /// `entry_bytes` (0 for non-palette images).
    pub entry_bytes: i32,
    /// `component_order[4]`.
    pub component_order: [i8; 4],
    /// `va_reserved[VA_PADDING_LOW]`.
    pub va_reserved: [u32; VA_PADDING_LOW],
}

// ----------------------------------------------------------------------
// VA_MAPBUFFER_FLAG / VA_EXPORT_SURFACE
// ----------------------------------------------------------------------

/// `VA_MAPBUFFER_FLAG_DEFAULT`.
pub const VA_MAPBUFFER_FLAG_DEFAULT: u32 = 0;
/// `VA_MAPBUFFER_FLAG_READ`.
pub const VA_MAPBUFFER_FLAG_READ: u32 = 1;
/// `VA_MAPBUFFER_FLAG_WRITE`.
pub const VA_MAPBUFFER_FLAG_WRITE: u32 = 2;

/// `VA_EXPORT_SURFACE_READ_ONLY`.
pub const VA_EXPORT_SURFACE_READ_ONLY: u32 = 0x0001;
/// `VA_EXPORT_SURFACE_WRITE_ONLY`.
pub const VA_EXPORT_SURFACE_WRITE_ONLY: u32 = 0x0002;
/// `VA_EXPORT_SURFACE_READ_WRITE`.
pub const VA_EXPORT_SURFACE_READ_WRITE: u32 = 0x0003;
/// `VA_EXPORT_SURFACE_SEPARATE_LAYERS`.
pub const VA_EXPORT_SURFACE_SEPARATE_LAYERS: u32 = 0x0004;
/// `VA_EXPORT_SURFACE_COMPOSED_LAYERS`.
pub const VA_EXPORT_SURFACE_COMPOSED_LAYERS: u32 = 0x0008;

// ----------------------------------------------------------------------
// VABufferInfo / VASurfaceAttribExternalBuffers
// ----------------------------------------------------------------------

/// `typedef struct { uintptr_t handle; uint32_t type; uint32_t mem_type; size_t mem_size; uint32_t va_reserved[VA_PADDING_LOW]; } VABufferInfo`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VABufferInfo {
    /// `handle`.
    pub handle: usize,
    /// `type` (see `VABufferType`).
    pub type_: u32,
    /// `mem_type` (see `VASurfaceAttribMemoryType`).
    pub mem_type: u32,
    /// `mem_size`.
    pub mem_size: usize,
    /// `va_reserved[VA_PADDING_LOW]`.
    pub va_reserved: [u32; VA_PADDING_LOW],
}

/// `typedef struct _VASurfaceAttribExternalBuffers { ... }`.
///
/// C carries the plane pitches/offsets in fixed `[4]` arrays and the buffer
/// handles behind a `uintptr_t *buffers` pointer; this port keeps the arrays
/// and stores the handles in a `Vec<usize>` (the C code only ever sets
/// `buffers = &buffer_handle; num_buffers = 1`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VASurfaceAttribExternalBuffers {
    /// `pixel_format` (fourcc).
    pub pixel_format: u32,
    /// `width`.
    pub width: u32,
    /// `height`.
    pub height: u32,
    /// `data_size`.
    pub data_size: u32,
    /// `num_planes`.
    pub num_planes: u32,
    /// `pitches[4]`.
    pub pitches: [u32; 4],
    /// `offsets[4]`.
    pub offsets: [u32; 4],
    /// `buffers` (C: `uintptr_t *buffers`).
    pub buffers: Vec<usize>,
    /// `num_buffers`.
    pub num_buffers: u32,
    /// `flags`.
    pub flags: u32,
    /// `private_data` (C: `void *`, 0 = NULL).
    pub private_data: usize,
}

// ----------------------------------------------------------------------
// <va/va_drmcommon.h> — VADRMPRIMESurfaceDescriptor
// ----------------------------------------------------------------------

/// `VADRMPRIMESurfaceDescriptor.objects[i]` (va_drmcommon.h).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VADRMPRIMESurfaceDescriptorObject {
    /// DRM PRIME file descriptor for this object.
    pub fd: i32,
    /// Total size of this object.
    pub size: u32,
    /// Format modifier applied to this object.
    pub drm_format_modifier: u64,
}

/// `VADRMPRIMESurfaceDescriptor.layers[i]` (va_drmcommon.h).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VADRMPRIMESurfaceDescriptorLayer {
    /// DRM format fourcc of this layer.
    pub drm_format: u32,
    /// Number of planes in this layer.
    pub num_planes: u32,
    /// `object_index[4]`.
    pub object_index: [u32; 4],
    /// `offset[4]`.
    pub offset: [u32; 4],
    /// `pitch[4]`.
    pub pitch: [u32; 4],
}

/// `typedef struct _VADRMPRIMESurfaceDescriptor { ... }` (va_drmcommon.h).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VADRMPRIMESurfaceDescriptor {
    /// Pixel format fourcc of the whole surface.
    pub fourcc: u32,
    /// Width of the surface in pixels.
    pub width: u32,
    /// Height of the surface in pixels.
    pub height: u32,
    /// Number of distinct DRM objects making up the surface.
    pub num_objects: u32,
    /// `objects[4]`.
    pub objects: [VADRMPRIMESurfaceDescriptorObject; 4],
    /// Number of layers making up the surface.
    pub num_layers: u32,
    /// `layers[4]`.
    pub layers: [VADRMPRIMESurfaceDescriptorLayer; 4],
}

// ----------------------------------------------------------------------
// VA_CHECK_VERSION (va_version.h) — build-time assumptions
// ----------------------------------------------------------------------

/// `VA_CHECK_VERSION(1, 0, 0)` — assumed true (see deviation 13).
pub const VA_CHECK_VERSION_1_0_0: bool = true;
/// `VA_CHECK_VERSION(1, 1, 0)` — assumed true (DRM PRIME_2 import/export).
pub const VA_CHECK_VERSION_1_1_0: bool = true;
/// `VA_CHECK_VERSION(0, 36, 0)` — assumed true (DRM PRIME import fallback).
pub const VA_CHECK_VERSION_0_36_0: bool = true;
/// `VA_CHECK_VERSION(0, 38, 0)` — assumed true (`vaSetDriverName`).
pub const VA_CHECK_VERSION_0_38_0: bool = true;

// ======================================================================
// libavutil/hwcontext.h — core type shells (provisional; hwcontext.c is
// PENDING upstream and not part of this port)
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

/// `AV_HWFRAME_MAP_READ`.
pub const AV_HWFRAME_MAP_READ: i32 = 1 << 0;
/// `AV_HWFRAME_MAP_WRITE`.
pub const AV_HWFRAME_MAP_WRITE: i32 = 1 << 1;
/// `AV_HWFRAME_MAP_OVERWRITE`.
pub const AV_HWFRAME_MAP_OVERWRITE: i32 = 1 << 2;
/// `AV_HWFRAME_MAP_DIRECT`.
pub const AV_HWFRAME_MAP_DIRECT: i32 = 1 << 3;

/// `AVHWDeviceContext` (hwcontext.h).
///
/// The C struct is reference-counted through an `AVBufferRef`; this port
/// hands out the plain struct and the caller shares it with
/// `Arc<AVHWDeviceContext>` (the device is immutable after
/// `vaapi_device_init`, matching the C contract).  `av_class` is set by
/// `av_hwdevice_ctx_alloc` in C (the `hwdevice_ctx_class` of hwcontext.c);
/// it is `None` here (deviation 6).
pub struct AVHWDeviceContext {
    /// `const AVClass *av_class`.
    pub av_class: Option<Arc<AVClass>>,
    /// `enum AVHWDeviceType type`.
    pub type_: AVHWDeviceType,
    /// `void *hwctx` — the format-specific context ([`VAAPIDeviceContext`]).
    pub hwctx: Option<Box<dyn Any + Send + Sync>>,
    /// `void (*free)(struct AVHWDeviceContext *ctx)`.
    pub free: Option<fn(&mut AVHWDeviceContext)>,
    /// `void *user_opaque` — a [`VAAPIDevicePriv`].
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

/// `AVHWFramesContext` (hwcontext.h) plus the `FFHWFramesContext` field
/// that the C core keeps in the prefixed struct (`pool_internal`), exposed
/// here because hwcontext.c is not ported.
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
    /// `void *hwctx` — the format-specific context ([`VAAPIFramesContext`]).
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

// ======================================================================
// libavutil/hwcontext_internal.h — HWContextType / HWMapDescriptor
// ======================================================================

/// C `int (*device_create)(AVHWDeviceContext *, const char *, AVDictionary *, int)`.
pub type DeviceCreateFn =
    fn(&mut AVHWDeviceContext, Option<&str>, Option<&AVDictionary>, i32) -> i32;
/// C `int (*device_derive)(AVHWDeviceContext *, AVHWDeviceContext *, AVDictionary *, int)`.
pub type DeviceDeriveFn =
    fn(&mut AVHWDeviceContext, &mut AVHWDeviceContext, Option<&AVDictionary>, i32) -> i32;
/// C `int (*device_init)(AVHWDeviceContext *)`.
pub type DeviceInitFn = fn(&mut AVHWDeviceContext) -> i32;
/// C `void (*device_uninit)(AVHWDeviceContext *)`.
pub type DeviceUninitFn = fn(&mut AVHWDeviceContext);
/// C `int (*frames_get_constraints)(AVHWDeviceContext *, const void *, AVHWFramesConstraints *)`.
pub type FramesGetConstraintsFn =
    fn(&mut AVHWDeviceContext, Option<&(dyn Any + Send + Sync)>, &mut AVHWFramesConstraints) -> i32;
/// C `int (*frames_init)(AVHWFramesContext *)`.
pub type FramesInitFn = fn(&mut AVHWFramesContext) -> i32;
/// C `void (*frames_uninit)(AVHWFramesContext *)`.
pub type FramesUninitFn = fn(&mut AVHWFramesContext);
/// C `int (*frames_get_buffer)(AVHWFramesContext *, AVFrame *)`.
pub type FramesGetBufferFn = fn(&mut AVHWFramesContext, &mut AVFrame) -> i32;
/// C `AVBufferRef *(*transfer_buffer_alloc)(void *device_ref, size_t size)`.
pub type TransferBufferAllocFn =
    fn(Option<&mut (dyn Any + Send + Sync)>, usize) -> Option<AVBufferRef>;
/// C `int (*transfer_get_formats)(AVHWFramesContext *, enum AVHWFrameTransferDirection, enum AVPixelFormat **)`.
pub type TransferGetFormatsFn =
    fn(&mut AVHWFramesContext, AVHWFrameTransferDirection, &mut Option<Vec<i32>>) -> i32;
/// C `int (*transfer_data_to)(AVHWFramesContext *, AVFrame *dst, const AVFrame *src)`.
pub type TransferDataToFn = fn(&mut AVHWFramesContext, &mut AVFrame, &AVFrame) -> i32;
/// C `int (*transfer_data_from)(AVHWFramesContext *, AVFrame *dst, const AVFrame *src)`.
pub type TransferDataFromFn = fn(&mut AVHWFramesContext, &mut AVFrame, &AVFrame) -> i32;
/// C `int (*map_to)(AVHWFramesContext *, AVFrame *, const AVFrame *, int)`.
pub type MapToFn = fn(&mut AVHWFramesContext, &mut AVFrame, &AVFrame, i32) -> i32;
/// C `int (*map_from)(AVHWFramesContext *, AVFrame *, const AVFrame *, int)`.
pub type MapFromFn = fn(&mut AVHWFramesContext, &mut AVFrame, &AVFrame, i32) -> i32;
/// C `int (*frames_derive_to)(AVHWFramesContext *, AVHWFramesContext *, int)`.
pub type FramesDeriveToFn = fn(&mut AVHWFramesContext, &mut AVHWFramesContext, i32) -> i32;
/// C `int (*frames_derive_from)(AVHWFramesContext *, AVHWFramesContext *, int)`.
pub type FramesDeriveFromFn = fn(&mut AVHWFramesContext, &mut AVHWFramesContext, i32) -> i32;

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
    /// `int (*device_create)(...)`.
    pub device_create: Option<DeviceCreateFn>,
    /// `int (*device_derive)(...)`.
    pub device_derive: Option<DeviceDeriveFn>,
    /// `int (*device_init)(AVHWDeviceContext *)`.
    pub device_init: Option<DeviceInitFn>,
    /// `void (*device_uninit)(AVHWDeviceContext *)`.
    pub device_uninit: Option<DeviceUninitFn>,
    /// `int (*frames_get_constraints)(...)`.
    pub frames_get_constraints: Option<FramesGetConstraintsFn>,
    /// `int (*frames_init)(AVHWFramesContext *)`.
    pub frames_init: Option<FramesInitFn>,
    /// `void (*frames_uninit)(AVHWFramesContext *)`.
    pub frames_uninit: Option<FramesUninitFn>,
    /// `int (*frames_get_buffer)(...)`.
    pub frames_get_buffer: Option<FramesGetBufferFn>,
    /// `AVBufferRef *(*transfer_buffer_alloc)(...)`.
    pub transfer_buffer_alloc: Option<TransferBufferAllocFn>,
    /// `int (*transfer_get_formats)(...)`.
    pub transfer_get_formats: Option<TransferGetFormatsFn>,
    /// `int (*transfer_data_to)(...)`.
    pub transfer_data_to: Option<TransferDataToFn>,
    /// `int (*transfer_data_from)(...)`.
    pub transfer_data_from: Option<TransferDataFromFn>,
    /// `int (*map_to)(...)`.
    pub map_to: Option<MapToFn>,
    /// `int (*map_from)(...)`.
    pub map_from: Option<MapFromFn>,
    /// `int (*frames_derive_to)(...)`.
    pub frames_derive_to: Option<FramesDeriveToFn>,
    /// `int (*frames_derive_from)(...)`.
    pub frames_derive_from: Option<FramesDeriveFromFn>,
}

/// C `void (*unmap)(AVHWFramesContext *ctx, HWMapDescriptor *hwmap)`.
pub type HwMapUnmapFn = fn(&mut AVHWFramesContext, &mut HWMapDescriptor);

/// `HWMapDescriptor` (hwcontext_internal.h).
///
/// C holds `source` as a non-owning `AVFrame *` and `priv` as a `void *`
/// cast to the backend mapping type; this port owns a full `AVFrame` clone
/// (only `data[3]` is read back) and carries the VAAPI mapping as the typed
/// [`VaapiMapPriv`] enum.
pub struct HWMapDescriptor {
    /// `AVFrame *source` — the frame the mapping was made from.
    pub source: AVFrame,
    /// `AVBufferRef *hw_frames_ctx`.
    pub hw_frames_ctx: Option<AVBuffer>,
    /// `void (*unmap)(AVHWFramesContext *, HWMapDescriptor *)`.
    pub unmap: Option<HwMapUnmapFn>,
    /// `void *priv` — the backend-specific mapping.
    pub priv_: Option<VaapiMapPriv>,
}

// ======================================================================
// libavutil/hwcontext_drm.h — DRM descriptors
// ======================================================================

/// `AV_DRM_MAX_PLANES` (hwcontext_drm.h).
pub const AV_DRM_MAX_PLANES: usize = 4;

/// `AVDRMObjectDescriptor` (hwcontext_drm.h).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AVDRMObjectDescriptor {
    /// DRM PRIME fd for the object.
    pub fd: i32,
    /// Total size of the object.
    pub size: usize,
    /// Format modifier (`DRM_FORMAT_MOD_*`).
    pub format_modifier: u64,
}

/// `AVDRMPlaneDescriptor` (hwcontext_drm.h).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AVDRMPlaneDescriptor {
    /// Index of the object containing this plane.
    pub object_index: i32,
    /// Offset within that object of this plane (`ptrdiff_t`).
    pub offset: isize,
    /// Pitch (linesize) of this plane (`ptrdiff_t`).
    pub pitch: isize,
}

/// `AVDRMLayerDescriptor` (hwcontext_drm.h).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AVDRMLayerDescriptor {
    /// Format of the layer (`DRM_FORMAT_*`).
    pub format: u32,
    /// Number of planes in the layer.
    pub nb_planes: i32,
    /// `planes[AV_DRM_MAX_PLANES]`.
    pub planes: [AVDRMPlaneDescriptor; AV_DRM_MAX_PLANES],
}

/// `AVDRMFrameDescriptor` (hwcontext_drm.h).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AVDRMFrameDescriptor {
    /// Number of DRM objects making up this frame.
    pub nb_objects: i32,
    /// `objects[AV_DRM_MAX_PLANES]`.
    pub objects: [AVDRMObjectDescriptor; AV_DRM_MAX_PLANES],
    /// Number of layers in the frame.
    pub nb_layers: i32,
    /// `layers[AV_DRM_MAX_PLANES]`.
    pub layers: [AVDRMLayerDescriptor; AV_DRM_MAX_PLANES],
}

/// `AVDRMDeviceContext` (hwcontext_drm.h).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AVDRMDeviceContext {
    /// File descriptor of the DRM device (-1 when none).
    pub fd: i32,
}

// ----------------------------------------------------------------------
// <drm_fourcc.h> — DRM format fourccs
// ----------------------------------------------------------------------

/// `fourcc_code(a, b, c, d)` (drm_fourcc.h) — little-endian packing.
#[must_use]
pub const fn drm_fourcc(a: u8, b: u8, c: u8, d: u8) -> u32 {
    a as u32 | (b as u32) << 8 | (c as u32) << 16 | (d as u32) << 24
}

/// `DRM_FORMAT_R8`.
pub const DRM_FORMAT_R8: u32 = drm_fourcc(b'R', b'8', b' ', b' ');
/// `DRM_FORMAT_RG88`.
pub const DRM_FORMAT_RG88: u32 = drm_fourcc(b'R', b'G', b'8', b'8');
/// `DRM_FORMAT_GR88`.
pub const DRM_FORMAT_GR88: u32 = drm_fourcc(b'G', b'R', b'8', b'8');
/// `DRM_FORMAT_NV12`.
pub const DRM_FORMAT_NV12: u32 = drm_fourcc(b'N', b'V', b'1', b'2');
/// `DRM_FORMAT_R16`.
pub const DRM_FORMAT_R16: u32 = drm_fourcc(b'R', b'1', b'6', b' ');
/// `DRM_FORMAT_RG1616`.
pub const DRM_FORMAT_RG1616: u32 = drm_fourcc(b'R', b'G', b'3', b'2');
/// `DRM_FORMAT_ARGB8888`.
pub const DRM_FORMAT_ARGB8888: u32 = drm_fourcc(b'A', b'R', b'2', b'4');
/// `DRM_FORMAT_XRGB8888`.
pub const DRM_FORMAT_XRGB8888: u32 = drm_fourcc(b'X', b'R', b'2', b'4');
/// `DRM_FORMAT_ABGR8888`.
pub const DRM_FORMAT_ABGR8888: u32 = drm_fourcc(b'A', b'B', b'2', b'4');
/// `DRM_FORMAT_XBGR8888`.
pub const DRM_FORMAT_XBGR8888: u32 = drm_fourcc(b'X', b'B', b'2', b'4');
/// `DRM_FORMAT_RGBA8888`.
pub const DRM_FORMAT_RGBA8888: u32 = drm_fourcc(b'R', b'A', b'2', b'4');
/// `DRM_FORMAT_RGBX8888`.
pub const DRM_FORMAT_RGBX8888: u32 = drm_fourcc(b'R', b'X', b'2', b'4');
/// `DRM_FORMAT_BGRA8888`.
pub const DRM_FORMAT_BGRA8888: u32 = drm_fourcc(b'B', b'G', b'R', b'A');
/// `DRM_FORMAT_BGRX8888`.
pub const DRM_FORMAT_BGRX8888: u32 = drm_fourcc(b'B', b'G', b'R', b'X');
/// `DRM_FORMAT_XYUV8888`.
pub const DRM_FORMAT_XYUV8888: u32 = drm_fourcc(b'X', b'Y', b'U', b'V');
/// `DRM_FORMAT_XVYU2101010`.
pub const DRM_FORMAT_XVYU2101010: u32 = drm_fourcc(b'X', b'V', b'3', b'0');
/// `DRM_FORMAT_XVYU12_16161616`.
pub const DRM_FORMAT_XVYU12_16161616: u32 = drm_fourcc(b'X', b'V', b'3', b'6');
/// `DRM_FORMAT_XRGB2101010`.
pub const DRM_FORMAT_XRGB2101010: u32 = drm_fourcc(b'X', b'R', b'3', b'0');

/// `DRM_FORMAT_MOD_INVALID` (the FFmpeg fallback when drm_fourcc.h does not
/// define it: `((1ULL << 56) - 1)`).
pub const DRM_FORMAT_MOD_INVALID: u64 = (1u64 << 56) - 1;

// ======================================================================
// libavutil/hwcontext_vaapi.h — public contexts
// ======================================================================

/// `AV_VAAPI_DRIVER_QUIRK_USER_SET`.
pub const AV_VAAPI_DRIVER_QUIRK_USER_SET: u32 = 1 << 0;
/// `AV_VAAPI_DRIVER_QUIRK_RENDER_PARAM_BUFFERS`.
pub const AV_VAAPI_DRIVER_QUIRK_RENDER_PARAM_BUFFERS: u32 = 1 << 1;
/// `AV_VAAPI_DRIVER_QUIRK_ATTRIB_MEMTYPE`.
pub const AV_VAAPI_DRIVER_QUIRK_ATTRIB_MEMTYPE: u32 = 1 << 2;
/// `AV_VAAPI_DRIVER_QUIRK_SURFACE_ATTRIBUTES`.
pub const AV_VAAPI_DRIVER_QUIRK_SURFACE_ATTRIBUTES: u32 = 1 << 3;

/// `AVVAAPIDeviceContext` (hwcontext_vaapi.h): the public, user-filled
/// device context.  `AVHWDeviceContext.hwctx` points at a
/// [`VAAPIDeviceContext`] whose first member is this struct.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AVVAAPIDeviceContext {
    /// `VADisplay display` — to be filled by the user.
    pub display: VADisplay,
    /// `unsigned int driver_quirks` — filled by `av_hwdevice_ctx_init()`.
    pub driver_quirks: u32,
}

/// `AVVAAPIFramesContext` (hwcontext_vaapi.h): VAAPI-specific data
/// associated with a frame pool.
///
/// C's `VASurfaceID *surface_ids` / `int nb_surfaces` are the IDs of the
/// surfaces allocated from a fixed-size pool; C's pool allocator writes them
/// through the `AVHWFramesContext *` opaque.  Safe Rust cannot hold that
/// back-reference, so the list is shared with the pool opaque as an
/// `Arc<Mutex<Vec<VASurfaceID>>>` (deviation 11) and the live count is
/// [`AVVAAPIFramesContext::nb_surfaces`].
#[derive(Debug, Default)]
pub struct AVVAAPIFramesContext {
    /// `VASurfaceAttrib *attributes` — user attributes applied to every
    /// surface (empty = C NULL / default settings).
    pub attributes: Vec<VASurfaceAttrib>,
    /// `int nb_attributes`.
    pub nb_attributes: i32,
    /// `VASurfaceID *surface_ids` (C NULL when the pool is dynamic).
    pub surface_ids: Option<Arc<Mutex<Vec<VASurfaceID>>>>,
}

impl AVVAAPIFramesContext {
    /// C `avfc->nb_surfaces` — the live number of surface IDs in
    /// [`AVVAAPIFramesContext::surface_ids`].
    #[must_use]
    pub fn nb_surfaces(&self) -> i32 {
        self.surface_ids
            .as_ref()
            .map(|m| m.lock().expect("vaapi surface_ids mutex").len() as i32)
            .unwrap_or(0)
    }
}

/// `AVVAAPIHWConfig` (hwcontext_vaapi.h): a VAAPI pipeline configuration.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AVVAAPIHWConfig {
    /// `VAConfigID config_id`.
    pub config_id: VAConfigID,
}

// ======================================================================
// libavutil/hwcontext_vaapi.c — private types (exposed for the oracle tests)
// ======================================================================

/// `typedef struct VAAPIDevicePriv { Display *x11_display; int drm_fd; }`
/// (the `x11_display` member is `#if HAVE_VAAPI_X11`, compiled out here).
#[derive(Debug, Default)]
pub struct VAAPIDevicePriv {
    /// `int drm_fd` (-1 when the fd is inherited from a source context).
    pub drm_fd: i32,
}

/// `typedef struct VAAPISurfaceFormat { enum AVPixelFormat pix_fmt; VAImageFormat image_format; unsigned int fourcc; }`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VAAPISurfaceFormat {
    /// `pix_fmt`.
    pub pix_fmt: i32,
    /// `image_format`.
    pub image_format: VAImageFormat,
    /// `fourcc`.
    pub fourcc: u32,
}

/// `typedef struct VAAPIDeviceContext { AVVAAPIDeviceContext p; VAAPISurfaceFormat *formats; int nb_formats; }`.
///
/// The `va` field is the libva boundary (deviation 1): the C code reaches
/// libva through the global symbols, the port through the device-owned
/// backend object.
pub struct VAAPIDeviceContext {
    /// `AVVAAPIDeviceContext p` (public part, first member in C).
    pub p: AVVAAPIDeviceContext,
    /// Surface formats which can be used with this device (C NULL until
    /// `vaapi_device_init`).
    pub formats: Vec<VAAPISurfaceFormat>,
    /// `int nb_formats`.
    pub nb_formats: i32,
    /// libva backend (deviation 1).
    pub va: Arc<dyn VaApi>,
}

impl VAAPIDeviceContext {
    /// `av_mallocz(sizeof(VAAPIDeviceContext))` with the public part filled.
    #[must_use]
    pub fn new(p: AVVAAPIDeviceContext, va: Arc<dyn VaApi>) -> Self {
        Self {
            p,
            formats: Vec::new(),
            nb_formats: 0,
            va,
        }
    }
}

impl std::fmt::Debug for VAAPIDeviceContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VAAPIDeviceContext")
            .field("display", &self.p.display)
            .field("driver_quirks", &self.p.driver_quirks)
            .field("nb_formats", &self.nb_formats)
            .finish_non_exhaustive()
    }
}

/// `typedef struct VAAPIFramesContext { AVVAAPIFramesContext p; VASurfaceAttrib *attributes; int nb_attributes; unsigned int rt_format; int derive_works; int prime_2_import_unsupported; }`.
#[derive(Debug, Default)]
pub struct VAAPIFramesContext {
    /// `AVVAAPIFramesContext p` (public part, first member in C).
    pub p: AVVAAPIFramesContext,
    /// Surface attributes set at create time (the expanded list: user
    /// attributes + memory type + pixel format; empty = C NULL).
    pub attributes: Vec<VASurfaceAttrib>,
    /// `int nb_attributes`.
    pub nb_attributes: i32,
    /// `unsigned int rt_format` (Intel driver ignores this anyway).
    pub rt_format: u32,
    /// `int derive_works` — whether `vaDeriveImage` works.
    pub derive_works: i32,
    /// `int prime_2_import_unsupported`.
    pub prime_2_import_unsupported: i32,
}

/// `typedef struct VAAPIMapping { VAImage image; int flags; }`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VAAPIMapping {
    /// Handle to the derived or copied image which is mapped.
    pub image: VAImage,
    /// The mapping flags actually used.
    pub flags: i32,
}

/// `typedef struct VAAPIFormat { unsigned int fourcc; unsigned int rt_format; enum AVPixelFormat pix_fmt; int chroma_planes_swapped; }`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VAAPIFormatDescriptor {
    /// `fourcc`.
    pub fourcc: u32,
    /// `rt_format`.
    pub rt_format: u32,
    /// `pix_fmt`.
    pub pix_fmt: i32,
    /// `chroma_planes_swapped`.
    pub chroma_planes_swapped: i32,
}

/// Native-endian `AVPixelFormat` aliases (pixfmt.h `AV_PIX_FMT_NE`) resolved
/// on this little-endian host.  The crate's `pixfmt` module exports the
/// `...LE` constants; the native aliases used by the C source are defined
/// here with their exact upstream values (cross-checked against
/// `av_pix_fmt_from_name` by the oracle test):
///
/// | constant | value | upstream alias |
/// |----------|-------|----------------|
/// | `AV_PIX_FMT_VAAPI` | 44 | — |
/// | `AV_PIX_FMT_DRM_PRIME` | 178 | — |
/// | `AV_PIX_FMT_Y210` | 192 | `AV_PIX_FMT_Y210LE` |
/// | `AV_PIX_FMT_Y212` | 212 | `AV_PIX_FMT_Y212LE` |
/// | `AV_PIX_FMT_P010` | 158 | `AV_PIX_FMT_P010LE` |
/// | `AV_PIX_FMT_P012` | 209 | `AV_PIX_FMT_P012LE` |
/// | `AV_PIX_FMT_BGR0` | 121 | — |
/// | `AV_PIX_FMT_RGB0` | 119 | — |
/// | `AV_PIX_FMT_0BGR` | 120 | — |
/// | `AV_PIX_FMT_VUYX` | 208 | — |
/// | `AV_PIX_FMT_X2RGB10` | 193 | `AV_PIX_FMT_X2RGB10LE` |
/// | `AV_PIX_FMT_XV30` | 214 | `AV_PIX_FMT_XV30LE` |
/// | `AV_PIX_FMT_XV36` | 216 | `AV_PIX_FMT_XV36LE` |
pub const AV_PIX_FMT_VAAPI: i32 = 44;
/// `AV_PIX_FMT_DRM_PRIME` (178).
pub const AV_PIX_FMT_DRM_PRIME: i32 = 178;
/// `AV_PIX_FMT_Y210` = `AV_PIX_FMT_Y210LE` (192).
pub const AV_PIX_FMT_Y210: i32 = 192;
/// `AV_PIX_FMT_Y212` = `AV_PIX_FMT_Y212LE` (212).
pub const AV_PIX_FMT_Y212: i32 = 212;
/// `AV_PIX_FMT_P010` = `AV_PIX_FMT_P010LE` (158).
pub const AV_PIX_FMT_P010: i32 = 158;
/// `AV_PIX_FMT_P012` = `AV_PIX_FMT_P012LE` (209).
pub const AV_PIX_FMT_P012: i32 = 209;
/// `AV_PIX_FMT_BGR0` (121).
pub const AV_PIX_FMT_BGR0: i32 = 121;
/// `AV_PIX_FMT_RGB0` (119).
pub const AV_PIX_FMT_RGB0: i32 = 119;
/// `AV_PIX_FMT_0BGR` (120).
pub const AV_PIX_FMT_0BGR: i32 = 120;
/// `AV_PIX_FMT_VUYX` (208).
pub const AV_PIX_FMT_VUYX: i32 = 208;
/// `AV_PIX_FMT_X2RGB10` = `AV_PIX_FMT_X2RGB10LE` (193).
pub const AV_PIX_FMT_X2RGB10: i32 = 193;
/// `AV_PIX_FMT_XV30` = `AV_PIX_FMT_XV30LE` (214).
pub const AV_PIX_FMT_XV30: i32 = 214;
/// `AV_PIX_FMT_XV36` = `AV_PIX_FMT_XV36LE` (216).
pub const AV_PIX_FMT_XV36: i32 = 216;

/// The `vaapi_format_map[]` table (hwcontext_vaapi.c).  Every `#ifdef`
/// guard is satisfied by a modern libva (all `VA_FOURCC_*` below are
/// defined), so all 28 entries are compiled in, in source order.
///
/// The map fourcc <-> pix_fmt isn't bijective because of the U/V plane swap
/// cases; the frame handling below tries to hide these.
pub const VAAPI_FORMAT_MAP: &[VAAPIFormatDescriptor] = &[
    VAAPIFormatDescriptor { fourcc: VA_FOURCC_NV12, rt_format: VA_RT_FORMAT_YUV420, pix_fmt: AV_PIX_FMT_NV12, chroma_planes_swapped: 0 },
    VAAPIFormatDescriptor { fourcc: VA_FOURCC_I420, rt_format: VA_RT_FORMAT_YUV420, pix_fmt: AV_PIX_FMT_YUV420P, chroma_planes_swapped: 0 },
    VAAPIFormatDescriptor { fourcc: VA_FOURCC_YV12, rt_format: VA_RT_FORMAT_YUV420, pix_fmt: AV_PIX_FMT_YUV420P, chroma_planes_swapped: 1 },
    VAAPIFormatDescriptor { fourcc: VA_FOURCC_IYUV, rt_format: VA_RT_FORMAT_YUV420, pix_fmt: AV_PIX_FMT_YUV420P, chroma_planes_swapped: 0 },
    VAAPIFormatDescriptor { fourcc: VA_FOURCC_422H, rt_format: VA_RT_FORMAT_YUV422, pix_fmt: AV_PIX_FMT_YUV422P, chroma_planes_swapped: 0 },
    VAAPIFormatDescriptor { fourcc: VA_FOURCC_YV16, rt_format: VA_RT_FORMAT_YUV422, pix_fmt: AV_PIX_FMT_YUV422P, chroma_planes_swapped: 1 },
    VAAPIFormatDescriptor { fourcc: VA_FOURCC_UYVY, rt_format: VA_RT_FORMAT_YUV422, pix_fmt: AV_PIX_FMT_UYVY422, chroma_planes_swapped: 0 },
    VAAPIFormatDescriptor { fourcc: VA_FOURCC_YUY2, rt_format: VA_RT_FORMAT_YUV422, pix_fmt: AV_PIX_FMT_YUYV422, chroma_planes_swapped: 0 },
    VAAPIFormatDescriptor { fourcc: VA_FOURCC_Y210, rt_format: VA_RT_FORMAT_YUV422_10, pix_fmt: AV_PIX_FMT_Y210, chroma_planes_swapped: 0 },
    VAAPIFormatDescriptor { fourcc: VA_FOURCC_Y212, rt_format: VA_RT_FORMAT_YUV422_12, pix_fmt: AV_PIX_FMT_Y212, chroma_planes_swapped: 0 },
    VAAPIFormatDescriptor { fourcc: VA_FOURCC_411P, rt_format: VA_RT_FORMAT_YUV411, pix_fmt: AV_PIX_FMT_YUV411P, chroma_planes_swapped: 0 },
    VAAPIFormatDescriptor { fourcc: VA_FOURCC_422V, rt_format: VA_RT_FORMAT_YUV422, pix_fmt: AV_PIX_FMT_YUV440P, chroma_planes_swapped: 0 },
    VAAPIFormatDescriptor { fourcc: VA_FOURCC_444P, rt_format: VA_RT_FORMAT_YUV444, pix_fmt: AV_PIX_FMT_YUV444P, chroma_planes_swapped: 0 },
    VAAPIFormatDescriptor { fourcc: VA_FOURCC_XYUV, rt_format: VA_RT_FORMAT_YUV444, pix_fmt: AV_PIX_FMT_VUYX, chroma_planes_swapped: 0 },
    VAAPIFormatDescriptor { fourcc: VA_FOURCC_Y800, rt_format: VA_RT_FORMAT_YUV400, pix_fmt: AV_PIX_FMT_GRAY8, chroma_planes_swapped: 0 },
    VAAPIFormatDescriptor { fourcc: VA_FOURCC_P010, rt_format: VA_RT_FORMAT_YUV420_10BPP, pix_fmt: AV_PIX_FMT_P010, chroma_planes_swapped: 0 },
    VAAPIFormatDescriptor { fourcc: VA_FOURCC_P012, rt_format: VA_RT_FORMAT_YUV420_12, pix_fmt: AV_PIX_FMT_P012, chroma_planes_swapped: 0 },
    VAAPIFormatDescriptor { fourcc: VA_FOURCC_BGRA, rt_format: VA_RT_FORMAT_RGB32, pix_fmt: AV_PIX_FMT_BGRA, chroma_planes_swapped: 0 },
    VAAPIFormatDescriptor { fourcc: VA_FOURCC_BGRX, rt_format: VA_RT_FORMAT_RGB32, pix_fmt: AV_PIX_FMT_BGR0, chroma_planes_swapped: 0 },
    VAAPIFormatDescriptor { fourcc: VA_FOURCC_RGBA, rt_format: VA_RT_FORMAT_RGB32, pix_fmt: AV_PIX_FMT_RGBA, chroma_planes_swapped: 0 },
    VAAPIFormatDescriptor { fourcc: VA_FOURCC_RGBX, rt_format: VA_RT_FORMAT_RGB32, pix_fmt: AV_PIX_FMT_RGB0, chroma_planes_swapped: 0 },
    VAAPIFormatDescriptor { fourcc: VA_FOURCC_ABGR, rt_format: VA_RT_FORMAT_RGB32, pix_fmt: AV_PIX_FMT_ABGR, chroma_planes_swapped: 0 },
    VAAPIFormatDescriptor { fourcc: VA_FOURCC_XBGR, rt_format: VA_RT_FORMAT_RGB32, pix_fmt: AV_PIX_FMT_0BGR, chroma_planes_swapped: 0 },
    VAAPIFormatDescriptor { fourcc: VA_FOURCC_ARGB, rt_format: VA_RT_FORMAT_RGB32, pix_fmt: AV_PIX_FMT_ARGB, chroma_planes_swapped: 0 },
    VAAPIFormatDescriptor { fourcc: VA_FOURCC_XRGB, rt_format: VA_RT_FORMAT_RGB32, pix_fmt: AV_PIX_FMT_0RGB, chroma_planes_swapped: 0 },
    VAAPIFormatDescriptor { fourcc: VA_FOURCC_X2R10G10B10, rt_format: VA_RT_FORMAT_RGB32_10, pix_fmt: AV_PIX_FMT_X2RGB10, chroma_planes_swapped: 0 },
    // libva doesn't include a fourcc for XV30 and the driver only declares
    // support for Y410, so we must fudge the mapping here.
    VAAPIFormatDescriptor { fourcc: VA_FOURCC_Y410, rt_format: VA_RT_FORMAT_YUV444_10, pix_fmt: AV_PIX_FMT_XV30, chroma_planes_swapped: 0 },
    // libva doesn't include a fourcc for XV36 and the driver only declares
    // support for Y412, so we must fudge the mapping here.
    VAAPIFormatDescriptor { fourcc: VA_FOURCC_Y412, rt_format: VA_RT_FORMAT_YUV444_12, pix_fmt: AV_PIX_FMT_XV36, chroma_planes_swapped: 0 },
];

/// The `vaapi_drm_format_map[]` table (hwcontext_vaapi.c, `CONFIG_LIBDRM`).
///
/// **Upstream quirk preserved:** the `Y410` entry is guarded by
/// `#if defined(VA_FOURCC_Y412) && defined(DRM_FORMAT_XVYU2101010)` (a
/// copy-paste bug in FFmpeg); both guards are true here so the entry is
/// present, exactly as upstream builds it.  All 17 entries are compiled in.
pub const VAAPI_DRM_FORMAT_MAP: &[VAAPIDrmFormatDescriptor] = &[
    VAAPIDrmFormatDescriptor { va_fourcc: VA_FOURCC_NV12, nb_layer_formats: 2, layer_formats: [DRM_FORMAT_R8, DRM_FORMAT_RG88, 0, 0] },
    VAAPIDrmFormatDescriptor { va_fourcc: VA_FOURCC_NV12, nb_layer_formats: 2, layer_formats: [DRM_FORMAT_R8, DRM_FORMAT_GR88, 0, 0] },
    VAAPIDrmFormatDescriptor { va_fourcc: VA_FOURCC_NV12, nb_layer_formats: 1, layer_formats: [DRM_FORMAT_NV12, 0, 0, 0] },
    VAAPIDrmFormatDescriptor { va_fourcc: VA_FOURCC_P010, nb_layer_formats: 2, layer_formats: [DRM_FORMAT_R16, DRM_FORMAT_RG1616, 0, 0] },
    VAAPIDrmFormatDescriptor { va_fourcc: VA_FOURCC_P012, nb_layer_formats: 2, layer_formats: [DRM_FORMAT_R16, DRM_FORMAT_RG1616, 0, 0] },
    VAAPIDrmFormatDescriptor { va_fourcc: VA_FOURCC_BGRA, nb_layer_formats: 1, layer_formats: [DRM_FORMAT_ARGB8888, 0, 0, 0] },
    VAAPIDrmFormatDescriptor { va_fourcc: VA_FOURCC_BGRX, nb_layer_formats: 1, layer_formats: [DRM_FORMAT_XRGB8888, 0, 0, 0] },
    VAAPIDrmFormatDescriptor { va_fourcc: VA_FOURCC_RGBA, nb_layer_formats: 1, layer_formats: [DRM_FORMAT_ABGR8888, 0, 0, 0] },
    VAAPIDrmFormatDescriptor { va_fourcc: VA_FOURCC_RGBX, nb_layer_formats: 1, layer_formats: [DRM_FORMAT_XBGR8888, 0, 0, 0] },
    VAAPIDrmFormatDescriptor { va_fourcc: VA_FOURCC_ABGR, nb_layer_formats: 1, layer_formats: [DRM_FORMAT_RGBA8888, 0, 0, 0] },
    VAAPIDrmFormatDescriptor { va_fourcc: VA_FOURCC_XBGR, nb_layer_formats: 1, layer_formats: [DRM_FORMAT_RGBX8888, 0, 0, 0] },
    VAAPIDrmFormatDescriptor { va_fourcc: VA_FOURCC_ARGB, nb_layer_formats: 1, layer_formats: [DRM_FORMAT_BGRA8888, 0, 0, 0] },
    VAAPIDrmFormatDescriptor { va_fourcc: VA_FOURCC_XRGB, nb_layer_formats: 1, layer_formats: [DRM_FORMAT_BGRX8888, 0, 0, 0] },
    VAAPIDrmFormatDescriptor { va_fourcc: VA_FOURCC_XYUV, nb_layer_formats: 1, layer_formats: [DRM_FORMAT_XYUV8888, 0, 0, 0] },
    VAAPIDrmFormatDescriptor { va_fourcc: VA_FOURCC_Y410, nb_layer_formats: 1, layer_formats: [DRM_FORMAT_XVYU2101010, 0, 0, 0] },
    VAAPIDrmFormatDescriptor { va_fourcc: VA_FOURCC_Y412, nb_layer_formats: 1, layer_formats: [DRM_FORMAT_XVYU12_16161616, 0, 0, 0] },
    VAAPIDrmFormatDescriptor { va_fourcc: VA_FOURCC_X2R10G10B10, nb_layer_formats: 1, layer_formats: [DRM_FORMAT_XRGB2101010, 0, 0, 0] },
];

/// The anonymous `struct { uint32_t va_fourcc; int nb_layer_formats; uint32_t layer_formats[AV_DRM_MAX_PLANES]; }`
/// element type of `vaapi_drm_format_map[]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VAAPIDrmFormatDescriptor {
    /// `va_fourcc`.
    pub va_fourcc: u32,
    /// `nb_layer_formats`.
    pub nb_layer_formats: i32,
    /// `layer_formats[AV_DRM_MAX_PLANES]` (unused entries are 0).
    pub layer_formats: [u32; AV_DRM_MAX_PLANES],
}

/// The `vaapi_driver_quirks_table[]` table (hwcontext_vaapi.c).
///
/// The `i965` entry is guarded by `#if !VA_CHECK_VERSION(1, 0, 0)` and is
/// therefore excluded (deviation 13); the remaining two entries are present.
pub const VAAPI_DRIVER_QUIRKS_TABLE: &[VaapiDriverQuirks] = &[
    VaapiDriverQuirks {
        friendly_name: "Intel iHD",
        match_string: "ubit",
        quirks: AV_VAAPI_DRIVER_QUIRK_ATTRIB_MEMTYPE,
    },
    VaapiDriverQuirks {
        friendly_name: "VDPAU wrapper",
        match_string: "Splitted-Desktop Systems VDPAU backend for VA-API",
        quirks: AV_VAAPI_DRIVER_QUIRK_SURFACE_ATTRIBUTES,
    },
];

/// Element type of [`VAAPI_DRIVER_QUIRKS_TABLE`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VaapiDriverQuirks {
    /// `friendly_name`.
    pub friendly_name: &'static str,
    /// `match_string` (matched with C `strstr`).
    pub match_string: &'static str,
    /// `quirks`.
    pub quirks: u32,
}

// ======================================================================
// The libva boundary (deviation 1)
// ======================================================================

/// A libva message callback (`VAMessageCallback`, va.h).  C's signature is
/// `void (*)(void *context, const char *message)`; the context (the device
/// for `av_log` item naming) is dropped per deviation 6.
pub type VaapiMessageCallback = fn(&str);

/// The libva entry points used by `hwcontext_vaapi.c`, as safe-Rust methods.
///
/// A future FFI layer implements this trait by forwarding to libva; the
/// oracle tests implement it with a mock.  Every method is object-safe so
/// the device context can own an `Arc<dyn VaApi>`.  Parameter types follow
/// the libva prototypes (`unsigned int` where libva declares it); FFmpeg's
/// C code passes `int` expressions (a benign implicit conversion) which the
/// port spells out with `as`.
pub trait VaApi: Send + Sync {
    /// `vaInitialize`.
    fn va_initialize(&self, dpy: VADisplay, major_version: &mut i32, minor_version: &mut i32) -> VAStatus;
    /// `vaTerminate`.
    fn va_terminate(&self, dpy: VADisplay) -> VAStatus;
    /// `vaMaxNumImageFormats`.
    fn va_max_num_image_formats(&self, dpy: VADisplay) -> i32;
    /// `vaQueryImageFormats` (`num_formats` is in/out).
    fn va_query_image_formats(&self, dpy: VADisplay, format_list: &mut [VAImageFormat], num_formats: &mut i32) -> VAStatus;
    /// `vaQueryVendorString` (C returns a libva-owned `const char *`; the
    /// port returns an owned copy, deviation 14).
    fn va_query_vendor_string(&self, dpy: VADisplay) -> Option<String>;
    /// `vaQuerySurfaceAttributes` (`num_attribs` is in/out; libva declares
    /// `unsigned int *`, FFmpeg passes `int *`).
    fn va_query_surface_attributes(&self, dpy: VADisplay, config_id: VAConfigID, attrib_list: Option<&mut [VASurfaceAttrib]>, num_attribs: &mut u32) -> VAStatus;
    /// `vaCreateSurfaces`.
    #[allow(clippy::too_many_arguments)]
    fn va_create_surfaces(&self, dpy: VADisplay, rt_format: u32, width: u32, height: u32, surfaces: &mut [VASurfaceID], num_surfaces: u32, attrib_list: &[VASurfaceAttrib]) -> VAStatus;
    /// `vaDestroySurfaces`.
    fn va_destroy_surfaces(&self, dpy: VADisplay, surfaces: &[VASurfaceID]) -> VAStatus;
    /// `vaDeriveImage`.
    fn va_derive_image(&self, dpy: VADisplay, surface_id: VASurfaceID, image: &mut VAImage) -> VAStatus;
    /// `vaDestroyImage`.
    fn va_destroy_image(&self, dpy: VADisplay, image_id: VAImageID) -> VAStatus;
    /// `vaCreateImage`.
    fn va_create_image(&self, dpy: VADisplay, format: &VAImageFormat, width: i32, height: i32, image: &mut VAImage) -> VAStatus;
    /// `vaGetImage`.
    #[allow(clippy::too_many_arguments)]
    fn va_get_image(&self, dpy: VADisplay, surface_id: VASurfaceID, src_x: i32, src_y: i32, src_width: i32, src_height: i32, image_id: VAImageID) -> VAStatus;
    /// `vaPutImage`.
    #[allow(clippy::too_many_arguments)]
    fn va_put_image(&self, dpy: VADisplay, surface_id: VASurfaceID, image_id: VAImageID, src_x: i32, src_y: i32, src_width: i32, src_height: i32, dst_x: i32, dst_y: i32, dst_width: i32, dst_height: i32) -> VAStatus;
    /// `vaSyncSurface`.
    fn va_sync_surface(&self, dpy: VADisplay, surface_id: VASurfaceID) -> VAStatus;
    /// `vaMapBuffer2` (VA >= 1.21; the C code's `#else` `vaMapBuffer` path
    /// is not compiled).  Returns the mapped bytes (deviation 8).
    fn va_map_buffer2(&self, dpy: VADisplay, buf_id: VABufferID, flags: u32) -> Result<Vec<u8>, VAStatus>;
    /// `vaUnmapBuffer` — `data` is the (possibly modified) mapped bytes
    /// handed back by the port (C shares driver memory and passes nothing).
    fn va_unmap_buffer(&self, dpy: VADisplay, buf_id: VABufferID, data: Option<Vec<u8>>) -> VAStatus;
    /// `vaExportSurfaceHandle` (DRM PRIME_2).
    fn va_export_surface_handle(&self, dpy: VADisplay, surface_id: VASurfaceID, mem_type: u32, flags: u32, descriptor: &mut VADRMPRIMESurfaceDescriptor) -> VAStatus;
    /// `vaAcquireBufferHandle`.
    fn va_acquire_buffer_handle(&self, dpy: VADisplay, buf_id: VABufferID, buf_info: &mut VABufferInfo) -> VAStatus;
    /// `vaReleaseBufferHandle`.
    fn va_release_buffer_handle(&self, dpy: VADisplay, buf_id: VABufferID) -> VAStatus;
    /// `vaSetErrorCallback` (CONFIG_VAAPI_1).
    fn va_set_error_callback(&self, dpy: VADisplay, callback: Option<VaapiMessageCallback>);
    /// `vaSetInfoCallback` (CONFIG_VAAPI_1).
    fn va_set_info_callback(&self, dpy: VADisplay, callback: Option<VaapiMessageCallback>);
    /// `vaSetDriverName` (VA >= 0.38).
    fn va_set_driver_name(&self, dpy: VADisplay, driver_name: &str) -> VAStatus;
    /// `vaErrorStr` (C returns `const char *`).
    fn va_error_str(&self, error_status: VAStatus) -> String;
    /// POSIX `close()` on an exported DRM fd (deviation 14).
    fn va_close_fd(&self, fd: i32);
}

// ======================================================================
// libavutil/hwcontext_vaapi.c — functions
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
fn device_priv(ctx: &AVHWDeviceContext) -> &VAAPIDeviceContext {
    ctx.hwctx
        .as_ref()
        .expect("AVHWDeviceContext.hwctx must be set")
        .downcast_ref::<VAAPIDeviceContext>()
        .expect("hwctx must be a VAAPIDeviceContext")
}

fn device_priv_mut(ctx: &mut AVHWDeviceContext) -> &mut VAAPIDeviceContext {
    ctx.hwctx
        .as_mut()
        .expect("AVHWDeviceContext.hwctx must be set")
        .downcast_mut::<VAAPIDeviceContext>()
        .expect("hwctx must be a VAAPIDeviceContext")
}

fn frames_priv(ctx: &AVHWFramesContext) -> &VAAPIFramesContext {
    ctx.hwctx
        .as_ref()
        .expect("AVHWFramesContext.hwctx must be set")
        .downcast_ref::<VAAPIFramesContext>()
        .expect("hwctx must be a VAAPIFramesContext")
}

fn frames_priv_mut(ctx: &mut AVHWFramesContext) -> &mut VAAPIFramesContext {
    ctx.hwctx
        .as_mut()
        .expect("AVHWFramesContext.hwctx must be set")
        .downcast_mut::<VAAPIFramesContext>()
        .expect("hwctx must be a VAAPIFramesContext")
}

/// Decode the surface handle from a pool buffer's 4-byte content
/// (deviation 2: C reads the handle from the data *pointer value*).
fn decode_surface_id(data: &[u8]) -> Option<VASurfaceID> {
    let bytes: &[u8; 4] = data.get(..4)?.try_into().ok()?;
    Some(u32::from_le_bytes(*bytes))
}

/// `static const VAAPIFormatDescriptor *vaapi_format_from_fourcc(unsigned int fourcc)`.
#[must_use]
pub fn vaapi_format_from_fourcc(fourcc: u32) -> Option<&'static VAAPIFormatDescriptor> {
    VAAPI_FORMAT_MAP
        .iter()
        .find(|d| d.fourcc == fourcc)
}

/// `static const VAAPIFormatDescriptor *vaapi_format_from_pix_fmt(enum AVPixelFormat pix_fmt, const VAAPIFormatDescriptor *prev)`.
///
/// `prev` is the previous result (C pointer iteration); `None` starts from
/// the first entry.
#[must_use]
pub fn vaapi_format_from_pix_fmt(
    pix_fmt: i32,
    prev: Option<&'static VAAPIFormatDescriptor>,
) -> Option<&'static VAAPIFormatDescriptor> {
    let start = match prev {
        None => 0,
        Some(p) => match VAAPI_FORMAT_MAP.iter().position(|d| std::ptr::eq(d, p)) {
            Some(i) => i + 1,
            None => VAAPI_FORMAT_MAP.len(),
        },
    };
    VAAPI_FORMAT_MAP[start..]
        .iter()
        .find(|d| d.pix_fmt == pix_fmt)
}

/// `static enum AVPixelFormat vaapi_pix_fmt_from_fourcc(unsigned int fourcc)`.
#[must_use]
pub fn vaapi_pix_fmt_from_fourcc(fourcc: u32) -> i32 {
    match vaapi_format_from_fourcc(fourcc) {
        Some(desc) => desc.pix_fmt,
        None => AV_PIX_FMT_NONE,
    }
}

/// `static int vaapi_get_img_desc_and_format(AVHWDeviceContext *hwdev, enum AVPixelFormat pix_fmt, const VAAPIFormatDescriptor **_desc, VAImageFormat **image_format)`.
///
/// The C out-parameters are pointers into the device's format array; the
/// port clones the [`VAImageFormat`] (a plain data struct) and hands back the
/// `&'static` table descriptor (deviation: no borrow of `hwdev` escapes).
fn vaapi_get_img_desc_and_format(
    hwdev: &AVHWDeviceContext,
    pix_fmt: i32,
    desc: &mut Option<&'static VAAPIFormatDescriptor>,
    image_format: &mut Option<VAImageFormat>,
) -> i32 {
    let ctx = device_priv(hwdev);
    let mut cur: Option<&'static VAAPIFormatDescriptor> = None;
    while let Some(d) = vaapi_format_from_pix_fmt(pix_fmt, cur) {
        for i in 0..ctx.nb_formats.max(0) as usize {
            if ctx.formats.get(i).map(|f| f.fourcc) == Some(d.fourcc) {
                *desc = Some(d);
                *image_format = ctx.formats.get(i).map(|f| f.image_format);
                return 0;
            }
        }
        cur = Some(d);
    }
    AVERROR_ENOSYS
}

/// `static int vaapi_get_image_format(AVHWDeviceContext *hwdev, enum AVPixelFormat pix_fmt, VAImageFormat **image_format)`.
fn vaapi_get_image_format(
    hwdev: &AVHWDeviceContext,
    pix_fmt: i32,
    image_format: &mut Option<VAImageFormat>,
) -> i32 {
    // C also rejects a NULL image_format out-parameter with AVERROR(EINVAL);
    // the Rust signature always carries a valid out-parameter.
    let mut desc: Option<&'static VAAPIFormatDescriptor> = None;
    vaapi_get_img_desc_and_format(hwdev, pix_fmt, &mut desc, image_format)
}

/// `static int vaapi_frames_get_constraints(AVHWDeviceContext *hwdev, const void *hwconfig, AVHWFramesConstraints *constraints)`.
pub fn vaapi_frames_get_constraints(
    hwdev: &mut AVHWDeviceContext,
    hwconfig: Option<&(dyn Any + Send + Sync)>,
    constraints: &mut AVHWFramesConstraints,
) -> i32 {
    let ctx = device_priv(hwdev);
    let hwctx = &ctx.p;
    let config = hwconfig.and_then(|c| c.downcast_ref::<AVVAAPIHWConfig>());

    if let Some(config) = config {
        if hwctx.driver_quirks & AV_VAAPI_DRIVER_QUIRK_SURFACE_ATTRIBUTES == 0 {
            // attr_list = NULL; (av_freep on every fail path below)
            let mut attr_list: Option<Vec<VASurfaceAttrib>>;
            let va = &ctx.va;
            let display = hwctx.display;
            let config_id = config.config_id;

            // attr_count = 0;
            // vas = vaQuerySurfaceAttributes(hwctx->display, config->config_id, 0, &attr_count);
            let mut attr_count: u32 = 0;
            let vas = va.va_query_surface_attributes(display, config_id, None, &mut attr_count);
            if vas != VA_STATUS_SUCCESS {
                av_log(
                    None,
                    AV_LOG_ERROR,
                    &format!(
                        "Failed to query surface attributes: {} ({}).\n",
                        vas,
                        va.va_error_str(vas)
                    ),
                );
                // fail: av_freep(&attr_list) (NULL here)
                return AVERROR_ENOSYS;
            }

            // attr_list = av_malloc(attr_count * sizeof(*attr_list));
            let mut list: Vec<VASurfaceAttrib> = Vec::new();
            if list.try_reserve_exact(attr_count as usize).is_err() {
                // fail: av_freep(&attr_list)
                return AVERROR_ENOMEM;
            }
            list.resize_with(attr_count as usize, VASurfaceAttrib::default);
            attr_list = Some(list);

            // vas = vaQuerySurfaceAttributes(..., attr_list, &attr_count);
            let vas = va.va_query_surface_attributes(
                display,
                config_id,
                attr_list.as_mut().map(|v| v.as_mut_slice()),
                &mut attr_count,
            );
            if vas != VA_STATUS_SUCCESS {
                av_log(
                    None,
                    AV_LOG_ERROR,
                    &format!(
                        "Failed to query surface attributes: {} ({}).\n",
                        vas,
                        va.va_error_str(vas)
                    ),
                );
                // fail: av_freep(&attr_list)
                return AVERROR_ENOSYS;
            }

            {
                let list = attr_list.as_ref().expect("attr_list is set");
                let mut pix_fmt_count = 0i32;
                for i in 0..attr_count as usize {
                    let attr = list
                        .get(i)
                        .expect("vaQuerySurfaceAttributes filled attr_count entries");
                    match attr.type_ {
                        VASurfaceAttribType::PixelFormat => {
                            let fourcc = attr.value.integer() as u32;
                            let pix_fmt = vaapi_pix_fmt_from_fourcc(fourcc);
                            if pix_fmt != AV_PIX_FMT_NONE {
                                pix_fmt_count += 1;
                            }
                            // Something unsupported - ignore.
                        }
                        VASurfaceAttribType::MinWidth => {
                            constraints.min_width = attr.value.integer();
                        }
                        VASurfaceAttribType::MinHeight => {
                            constraints.min_height = attr.value.integer();
                        }
                        VASurfaceAttribType::MaxWidth => {
                            constraints.max_width = attr.value.integer();
                        }
                        VASurfaceAttribType::MaxHeight => {
                            constraints.max_height = attr.value.integer();
                        }
                        _ => {}
                    }
                }
                if pix_fmt_count == 0 {
                    // Nothing usable found.  Presumably there exists something
                    // which works, so leave the set null to indicate unknown.
                    constraints.valid_sw_formats = None;
                } else {
                    // constraints->valid_sw_formats = av_malloc_array(pix_fmt_count + 1, ...);
                    let mut valid_sw_formats =
                        match av_malloc_array_i32(pix_fmt_count as usize + 1) {
                            Some(v) => v,
                            None => return AVERROR_ENOMEM,
                        };
                    let mut j = 0usize;
                    for i in 0..attr_count as usize {
                        let attr = list
                            .get(i)
                            .expect("vaQuerySurfaceAttributes filled attr_count entries");
                        if attr.type_ != VASurfaceAttribType::PixelFormat {
                            continue;
                        }
                        let fourcc = attr.value.integer() as u32;
                        let pix_fmt = vaapi_pix_fmt_from_fourcc(fourcc);
                        if pix_fmt == AV_PIX_FMT_NONE {
                            continue;
                        }
                        let mut k = 0usize;
                        while k < j {
                            if valid_sw_formats[k] == pix_fmt {
                                break;
                            }
                            k += 1;
                        }
                        if k == j {
                            valid_sw_formats[j] = pix_fmt;
                            j += 1;
                        }
                    }
                    valid_sw_formats[j] = AV_PIX_FMT_NONE;
                    // The C array is allocated pix_fmt_count + 1 long but
                    // only j + 1 entries are meaningful; trim the Vec.
                    valid_sw_formats.truncate(j + 1);
                    constraints.valid_sw_formats = Some(valid_sw_formats);
                }
            }
            // fail label / end of scope: av_freep(&attr_list)
            drop(attr_list);
        } else {
            // The SURFACE_ATTRIBUTES quirk fakes the query result: fall
            // through to the "no configuration supplied" branch below.
            if let Err(e) = vaapi_frames_constraints_all_formats(ctx, constraints) {
                return e;
            }
        }
    } else {
        // No configuration supplied.
        // Return the full set of image formats known by the implementation.
        if let Err(e) = vaapi_frames_constraints_all_formats(ctx, constraints) {
            return e;
        }
    }

    // constraints->valid_hw_formats = av_malloc_array(2, sizeof(pix_fmt));
    let mut valid_hw_formats = match av_malloc_array_i32(2) {
        Some(v) => v,
        None => return AVERROR_ENOMEM,
    };
    valid_hw_formats[0] = AV_PIX_FMT_VAAPI;
    valid_hw_formats[1] = AV_PIX_FMT_NONE;
    constraints.valid_hw_formats = Some(valid_hw_formats);

    0
}

/// The `else` branch of [`vaapi_frames_get_constraints`]: the full set of
/// image formats known by the device (deduplicated, NONE-terminated).
fn vaapi_frames_constraints_all_formats(
    ctx: &VAAPIDeviceContext,
    constraints: &mut AVHWFramesConstraints,
) -> Result<(), i32> {
    // constraints->valid_sw_formats = av_malloc_array(ctx->nb_formats + 1, ...);
    let mut valid_sw_formats =
        match av_malloc_array_i32(ctx.nb_formats.max(0) as usize + 1) {
            Some(v) => v,
            None => return Err(AVERROR_ENOMEM),
        };
    let mut j = 0usize;
    for i in 0..ctx.nb_formats.max(0) as usize {
        let pix_fmt = ctx
            .formats
            .get(i)
            .expect("nb_formats matches formats")
            .pix_fmt;
        let mut k = 0usize;
        while k < j {
            if valid_sw_formats[k] == pix_fmt {
                break;
            }
            k += 1;
        }
        if k == j {
            valid_sw_formats[j] = pix_fmt;
            j += 1;
        }
    }
    valid_sw_formats[j] = AV_PIX_FMT_NONE;
    valid_sw_formats.truncate(j + 1);
    constraints.valid_sw_formats = Some(valid_sw_formats);
    Ok(())
}

/// `static int vaapi_device_init(AVHWDeviceContext *hwdev)`.
pub fn vaapi_device_init(hwdev: &mut AVHWDeviceContext) -> i32 {
    let ctx = device_priv_mut(hwdev);
    let display = ctx.p.display;
    let va = ctx.va.clone();

    // image_count = vaMaxNumImageFormats(hwctx->display);
    let mut image_count = va.va_max_num_image_formats(display);
    if image_count <= 0 {
        return AVERROR_EIO;
    }
    // image_list = av_malloc(image_count * sizeof(*image_list));
    let mut image_list: Vec<VAImageFormat> = Vec::new();
    if image_list.try_reserve_exact(image_count as usize).is_err() {
        return AVERROR_ENOMEM;
    }
    image_list.resize_with(image_count as usize, VAImageFormat::default);
    // vas = vaQueryImageFormats(hwctx->display, image_list, &image_count);
    let vas = va.va_query_image_formats(display, &mut image_list, &mut image_count);
    if vas != VA_STATUS_SUCCESS {
        return AVERROR_EIO;
    }

    // ctx->formats = av_malloc(image_count * sizeof(*ctx->formats));
    let mut formats: Vec<VAAPISurfaceFormat> = Vec::new();
    if formats.try_reserve_exact(image_count.max(0) as usize).is_err() {
        return AVERROR_ENOMEM;
    }
    let mut nb_formats = 0i32;
    for i in 0..image_count.max(0) as usize {
        let image_format = image_list
            .get(i)
            .expect("vaQueryImageFormats filled image_count entries");
        let fourcc = image_format.fourcc;
        let pix_fmt = vaapi_pix_fmt_from_fourcc(fourcc);
        if pix_fmt == AV_PIX_FMT_NONE {
            av_log(
                None,
                AV_LOG_DEBUG,
                &format!("Format {:#x} -> unknown.\n", fourcc),
            );
        } else {
            av_log(
                None,
                AV_LOG_DEBUG,
                &format!(
                    "Format {:#x} -> {}.\n",
                    fourcc,
                    pix_fmt_name_or_null(pix_fmt)
                ),
            );
            formats.push(VAAPISurfaceFormat {
                pix_fmt,
                image_format: *image_format,
                fourcc,
            });
            nb_formats += 1;
        }
    }
    ctx.formats = formats;
    ctx.nb_formats = nb_formats;

    // vendor_string = vaQueryVendorString(hwctx->display);
    let vendor_string = va.va_query_vendor_string(display);
    if let Some(vendor_string) = &vendor_string {
        av_log(
            None,
            AV_LOG_VERBOSE,
            &format!("VAAPI driver: {}.\n", vendor_string),
        );
    }

    if ctx.p.driver_quirks & AV_VAAPI_DRIVER_QUIRK_USER_SET != 0 {
        av_log(
            None,
            AV_LOG_VERBOSE,
            &format!(
                "Using quirks set by user ({:#x}).\n",
                ctx.p.driver_quirks
            ),
        );
    } else {
        // Detect the driver in use and set quirk flags if necessary.
        ctx.p.driver_quirks = 0;
        if let Some(vendor_string) = &vendor_string {
            let mut matched = false;
            for i in 0..VAAPI_DRIVER_QUIRKS_TABLE.len() {
                let entry = &VAAPI_DRIVER_QUIRKS_TABLE[i];
                // strstr(vendor_string, match_string)
                if vendor_string.contains(entry.match_string) {
                    av_log(
                        None,
                        AV_LOG_VERBOSE,
                        &format!(
                            "Matched driver string as known nonstandard driver \"{}\", setting quirks ({:#x}).\n",
                            entry.friendly_name, entry.quirks
                        ),
                    );
                    ctx.p.driver_quirks |= entry.quirks;
                    matched = true;
                    break;
                }
            }
            if !matched {
                av_log(
                    None,
                    AV_LOG_VERBOSE,
                    "Driver not found in known nonstandard list, using standard behaviour.\n",
                );
            }
        } else {
            av_log(
                None,
                AV_LOG_VERBOSE,
                "Driver has no vendor string, assuming standard behaviour.\n",
            );
        }
    }

    0
}

/// `static void vaapi_device_uninit(AVHWDeviceContext *hwdev)`.
pub fn vaapi_device_uninit(hwdev: &mut AVHWDeviceContext) {
    let ctx = device_priv_mut(hwdev);
    ctx.formats = Vec::new(); // av_freep(&ctx->formats)
}

/// Pool opaque snapshot (deviation 4): the fields [`vaapi_pool_alloc`] reads
/// from the C `AVHWFramesContext *` opaque, copied at [`vaapi_frames_init`]
/// time.  The fixed-pool surface-ID list is the one piece of mutable state
/// shared with the frames context (deviation 11).
pub struct VAAPIPoolOpaque {
    /// `hwfc->device_ctx->hwctx` — the libva backend.
    pub va: Arc<dyn VaApi>,
    /// `hwctx->display`.
    pub display: VADisplay,
    /// `ctx->rt_format`.
    pub rt_format: u32,
    /// `hwfc->width`.
    pub width: i32,
    /// `hwfc->height`.
    pub height: i32,
    /// `ctx->attributes` (the expanded attribute list).
    pub attributes: Vec<VASurfaceAttrib>,
    /// `hwfc->initial_pool_size`.
    pub initial_pool_size: i32,
    /// `avfc->surface_ids` / `avfc->nb_surfaces` (C NULL for dynamic pools).
    pub surface_ids: Option<Arc<Mutex<Vec<VASurfaceID>>>>,
}

/// Opaque attached to the pool buffers.  C passes the `AVHWFramesContext *`
/// itself and re-derives `device_ctx->hwctx` in [`vaapi_buffer_free`]; the
/// port snapshots the two fields the free callback needs (deviation 4).
pub struct VAAPIBufferOpaque {
    /// `hwfc->device_ctx->hwctx` — the libva backend.
    pub va: Arc<dyn VaApi>,
    /// `hwctx->display`.
    pub display: VADisplay,
}

/// `static void vaapi_buffer_free(void *opaque, uint8_t *data)`.
///
/// C casts the data *pointer* back to `VASurfaceID`; this port decodes the
/// 4-byte little-endian handle from the buffer content (deviation 2).
pub fn vaapi_buffer_free(opaque: Option<&mut (dyn Any + Send + Sync)>, data: Vec<u8>) {
    let Some(opaque) = opaque else {
        return;
    };
    let Some(o) = opaque.downcast_ref::<VAAPIBufferOpaque>() else {
        return;
    };
    let Some(surface_id) = decode_surface_id(&data) else {
        // C would read the pointer value unconditionally; the pool only ever
        // stores 4-byte handle buffers, so this is unreachable.
        return;
    };
    let vas = o.va.va_destroy_surfaces(o.display, &[surface_id]);
    if vas != VA_STATUS_SUCCESS {
        av_log(
            None,
            AV_LOG_ERROR,
            &format!(
                "Failed to destroy surface {:#x}: {} ({}).\n",
                surface_id,
                vas,
                o.va.va_error_str(vas)
            ),
        );
    }
}

/// `static AVBufferRef *vaapi_pool_alloc(void *opaque, size_t size)`.
pub fn vaapi_pool_alloc(
    opaque: Option<&mut (dyn Any + Send + Sync)>,
    _size: usize,
) -> Option<AVBufferRef> {
    let opaque = opaque?;
    let o = opaque.downcast_ref::<VAAPIPoolOpaque>()?;

    if o.initial_pool_size > 0 {
        let ids = o
            .surface_ids
            .as_ref()
            .expect("fixed pool has a surface_ids list")
            .lock()
            .expect("vaapi surface_ids mutex");
        if ids.len() as i32 >= o.initial_pool_size {
            return None;
        }
    }

    // vas = vaCreateSurfaces(hwctx->display, ctx->rt_format, hwfc->width,
    //                        hwfc->height, &surface_id, 1, ctx->attributes,
    //                        ctx->nb_attributes);
    let mut surface_id: VASurfaceID = 0;
    let vas = o.va.va_create_surfaces(
        o.display,
        o.rt_format,
        o.width as u32,
        o.height as u32,
        std::slice::from_mut(&mut surface_id),
        1,
        &o.attributes,
    );
    if vas != VA_STATUS_SUCCESS {
        av_log(
            None,
            AV_LOG_ERROR,
            &format!(
                "Failed to create surface: {} ({}).\n",
                vas,
                o.va.va_error_str(vas)
            ),
        );
        return None;
    }
    av_log(
        None,
        AV_LOG_DEBUG,
        &format!("Created surface {:#x}.\n", surface_id),
    );

    // ref = av_buffer_create((uint8_t*)(uintptr_t)surface_id, sizeof(surface_id),
    //                        &vaapi_buffer_free, hwfc, AV_BUFFER_FLAG_READONLY)
    let data = surface_id.to_le_bytes().to_vec();
    let buf_opaque: Box<dyn Any + Send + Sync> = Box::new(VAAPIBufferOpaque {
        va: o.va.clone(),
        display: o.display,
    });
    let ret = av_buffer_create(
        data,
        Some(vaapi_buffer_free),
        Some(buf_opaque),
        AV_BUFFER_FLAG_READONLY,
    );
    let Some(ret) = ret else {
        // C: vaDestroySurfaces(hwctx->display, &surface_id, 1); return NULL;
        o.va.va_destroy_surfaces(o.display, &[surface_id]);
        return None;
    };

    if o.initial_pool_size > 0 {
        // This is a fixed-size pool, so we must still be in the initial
        // allocation sequence.
        let mut ids = o
            .surface_ids
            .as_ref()
            .expect("fixed pool has a surface_ids list")
            .lock()
            .expect("vaapi surface_ids mutex");
        assert!(
            ids.len() < o.initial_pool_size as usize,
            "av_assert0(avfc->nb_surfaces < hwfc->initial_pool_size)"
        );
        ids.push(surface_id);
    }

    Some(ret)
}

/// `static int vaapi_frames_init(AVHWFramesContext *hwfc)`.
pub fn vaapi_frames_init(hwfc: &mut AVHWFramesContext) -> i32 {
    // Copy the fields the C code reads through hwfc before borrowing hwctx.
    let sw_format = hwfc.sw_format;
    let width = hwfc.width;
    let height = hwfc.height;
    let initial_pool_size = hwfc.initial_pool_size;
    let pool_present = hwfc.pool.is_some();
    let device = hwfc.device_ctx.clone().expect("device_ctx must be set");
    let (display, driver_quirks, va) = {
        let d = device_priv(&device);
        (d.p.display, d.p.driver_quirks, d.va.clone())
    };

    let mut desc: Option<&'static VAAPIFormatDescriptor> = None;
    let mut expected_format: Option<VAImageFormat> = None;
    let err = vaapi_get_img_desc_and_format(&device, sw_format, &mut desc, &mut expected_format);
    if err < 0 {
        // Use a relaxed check when pool exist. It can be an external pool.
        if !pool_present || vaapi_format_from_pix_fmt(sw_format, None).is_none() {
            av_log(
                None,
                AV_LOG_ERROR,
                &format!(
                    "Unsupported format: {}.\n",
                    pix_fmt_name_or_null(sw_format)
                ),
            );
            return AVERROR_EINVAL;
        }
    }

    if !pool_present {
        let user_attributes = frames_priv(hwfc).p.attributes.clone();
        let user_nb_attributes = frames_priv(hwfc).p.nb_attributes;

        let mut attributes: Vec<VASurfaceAttrib> = Vec::new();
        let nb_attributes: i32;
        let rt_format;
        if driver_quirks & AV_VAAPI_DRIVER_QUIRK_SURFACE_ATTRIBUTES == 0 {
            let mut need_memory_type =
                driver_quirks & AV_VAAPI_DRIVER_QUIRK_ATTRIB_MEMTYPE == 0;
            let mut need_pixel_format = true;
            for i in 0..user_nb_attributes.max(0) as usize {
                let attr = user_attributes
                    .get(i)
                    .expect("nb_attributes matches attributes");
                if attr.type_ == VASurfaceAttribType::MemoryType {
                    need_memory_type = false;
                }
                if attr.type_ == VASurfaceAttribType::PixelFormat {
                    need_pixel_format = false;
                }
            }
            nb_attributes = user_nb_attributes
                + i32::from(need_memory_type)
                + i32::from(need_pixel_format);

            // ctx->attributes = av_malloc(ctx->nb_attributes * sizeof(*ctx->attributes));
            if attributes
                .try_reserve_exact(nb_attributes.max(0) as usize)
                .is_err()
            {
                return vaapi_frames_init_fail(hwfc, AVERROR_ENOMEM);
            }
            for i in 0..user_nb_attributes.max(0) as usize {
                attributes.push(
                    user_attributes
                        .get(i)
                        .expect("nb_attributes matches attributes")
                        .clone(),
                );
            }
            let mut i = user_nb_attributes.max(0) as usize;
            if need_memory_type {
                attributes.push(VASurfaceAttrib::integer(
                    VASurfaceAttribType::MemoryType,
                    VA_SURFACE_ATTRIB_SETTABLE,
                    VA_SURFACE_ATTRIB_MEM_TYPE_VA as i32,
                ));
                i += 1;
            }
            if need_pixel_format {
                let d = desc.expect("desc is set when the pool is absent");
                attributes.push(VASurfaceAttrib::integer(
                    VASurfaceAttribType::PixelFormat,
                    VA_SURFACE_ATTRIB_SETTABLE,
                    d.fourcc as i32,
                ));
                i += 1;
            }
            assert_eq!(
                i as i32,
                nb_attributes,
                "av_assert0(i == ctx->nb_attributes)"
            );
            rt_format = desc.expect("desc is set when the pool is absent").rt_format;
        } else {
            // ctx->attributes = NULL; ctx->nb_attributes = 0;
            attributes = Vec::new();
            nb_attributes = 0;
            rt_format = desc.expect("desc is set when the pool is absent").rt_format;
        }

        // avfc->nb_surfaces = 0; avfc->surface_ids = av_malloc(...) / NULL
        let surface_ids = if initial_pool_size > 0 {
            Some(Arc::new(Mutex::new(Vec::<VASurfaceID>::new())))
        } else {
            None
        };

        // ffhwframesctx(hwfc)->pool_internal =
        //     av_buffer_pool_init2(sizeof(VASurfaceID), hwfc, &vaapi_pool_alloc, NULL);
        let opaque = VAAPIPoolOpaque {
            va: va.clone(),
            display,
            rt_format,
            width,
            height,
            attributes: attributes.clone(),
            initial_pool_size,
            surface_ids: surface_ids.clone(),
        };
        let pool = av_buffer_pool_init2(
            core::mem::size_of::<VASurfaceID>(),
            Some(Box::new(opaque)),
            vaapi_pool_alloc,
            None,
        );
        let Some(pool) = pool else {
            av_log(
                None,
                AV_LOG_ERROR,
                "Failed to create VAAPI surface pool.\n",
            );
            return vaapi_frames_init_fail(hwfc, AVERROR_ENOMEM);
        };
        hwfc.pool_internal = Some(Arc::new(pool));

        {
            let f = frames_priv_mut(hwfc);
            f.attributes = attributes;
            f.nb_attributes = nb_attributes;
            f.rt_format = rt_format;
            f.p.surface_ids = surface_ids;
        }
    }

    // Allocate a single surface to test whether vaDeriveImage() is going to
    // work for the specific configuration.
    let test_surface = if let Some(pool) = &hwfc.pool {
        av_buffer_pool_get(pool)
    } else {
        let pool = hwfc
            .pool_internal
            .as_ref()
            .expect("pool_internal must be set");
        av_buffer_pool_get(pool)
    };
    let Some(test_surface) = test_surface else {
        if pool_present {
            av_log(
                None,
                AV_LOG_ERROR,
                "Unable to allocate a surface from user-configured buffer pool.\n",
            );
        } else {
            av_log(
                None,
                AV_LOG_ERROR,
                "Unable to allocate a surface from internal buffer pool.\n",
            );
        }
        return vaapi_frames_init_fail(hwfc, AVERROR_ENOMEM);
    };
    let test_surface_id =
        decode_surface_id(test_surface.data()).expect("pool buffer must carry a 4-byte VASurfaceID");

    {
        let f = frames_priv_mut(hwfc);
        f.derive_works = 0;
        if let Some(expected) = &expected_format {
            let mut test_image = VAImage::default();
            let vas = va.va_derive_image(display, test_surface_id, &mut test_image);
            if vas == VA_STATUS_SUCCESS {
                if expected.fourcc == test_image.format.fourcc {
                    av_log(None, AV_LOG_DEBUG, "Direct mapping possible.\n");
                    f.derive_works = 1;
                } else {
                    av_log(
                        None,
                        AV_LOG_DEBUG,
                        &format!(
                            "Direct mapping disabled: derived image format {:08x} does not match expected format {:08x}.\n",
                            expected.fourcc, test_image.format.fourcc
                        ),
                    );
                }
                va.va_destroy_image(display, test_image.image_id);
            } else {
                av_log(
                    None,
                    AV_LOG_DEBUG,
                    &format!(
                        "Direct mapping disabled: deriving image does not work: {} ({}).\n",
                        vas,
                        va.va_error_str(vas)
                    ),
                );
            }
        } else {
            av_log(
                None,
                AV_LOG_DEBUG,
                "Direct mapping disabled: image format is not supported.\n",
            );
        }
    }

    drop(test_surface); // av_buffer_unref(&test_surface)
    0
}

/// The `fail:` label of [`vaapi_frames_init`]: `av_buffer_unref(&test_surface)`
/// (the local drops), `av_freep(&avfc->surface_ids)`,
/// `av_freep(&ctx->attributes)`.
fn vaapi_frames_init_fail(hwfc: &mut AVHWFramesContext, err: i32) -> i32 {
    let f = frames_priv_mut(hwfc);
    f.p.surface_ids = None;
    f.attributes = Vec::new();
    err
}

/// `static void vaapi_frames_uninit(AVHWFramesContext *hwfc)`.
pub fn vaapi_frames_uninit(hwfc: &mut AVHWFramesContext) {
    let ctx = frames_priv_mut(hwfc);
    ctx.p.surface_ids = None; // av_freep(&avfc->surface_ids)
    ctx.attributes = Vec::new(); // av_freep(&ctx->attributes)
}

/// Core glue (hwcontext.c `av_hwframe_ctx_init()` tail, provisional):
/// `if (ctxi->pool_internal && !ctx->pool) ctx->pool = ctxi->pool_internal;`.
///
/// The VAAPI backend's [`vaapi_frames_init`] only fills `pool_internal`
/// (exactly like C); the core adopts it as the public `pool`.  Callers drive
/// the two-step flow explicitly: `vaapi_frames_init(ctx)` then
/// `vaapi_frames_ctx_adopt_pool(ctx)`.
pub fn vaapi_frames_ctx_adopt_pool(ctx: &mut AVHWFramesContext) {
    if ctx.pool.is_none() {
        ctx.pool = ctx.pool_internal.clone();
    }
}

/// `static int vaapi_get_buffer(AVHWFramesContext *hwfc, AVFrame *frame)`.
pub fn vaapi_get_buffer(hwfc: &mut AVHWFramesContext, frame: &mut AVFrame) -> i32 {
    let pool = hwfc
        .pool
        .as_ref()
        .expect("ctx->pool must be set (run vaapi_frames_ctx_adopt_pool)");
    let Some(buf) = av_buffer_pool_get(pool) else {
        return AVERROR_ENOMEM;
    };

    // C: frame->data[3] = frame->buf[0]->data — the handle IS the data pointer.
    let surface_id =
        decode_surface_id(buf.data()).expect("pool buffer must carry a 4-byte VASurfaceID");
    frame.buf[0] = Some(AVBuffer::from_bytes(&surface_id.to_le_bytes()));
    frame.data_offset[3] = surface_id as usize;
    // Deviation 3: the owning AVBufferRef rides in frame.opaque so the
    // surface is returned to the pool when the last frame reference drops.
    frame.opaque = AVOpaque::new(buf);
    frame.format = AV_PIX_FMT_VAAPI;
    frame.width = hwfc.width;
    frame.height = hwfc.height;
    0
}

/// Read the surface handle from a VAAPI frame (deviation 2).
///
/// C: `VASurfaceID surf = (VASurfaceID)(uintptr_t)src->data[3];`.  Returns
/// `None` when `buf[0]` is absent (C would read a garbage handle).
#[must_use]
pub fn vaapi_frame_surface(frame: &AVFrame) -> Option<VASurfaceID> {
    if frame.buf[0].is_none() {
        return None;
    }
    Some(frame.data_offset[3] as VASurfaceID)
}

/// `static int vaapi_transfer_get_formats(AVHWFramesContext *hwfc, enum AVHWFrameTransferDirection dir, enum AVPixelFormat **formats)`.
pub fn vaapi_transfer_get_formats(
    hwfc: &mut AVHWFramesContext,
    _dir: AVHWFrameTransferDirection,
    formats: &mut Option<Vec<i32>>,
) -> i32 {
    let device = hwfc.device_ctx.clone().expect("device_ctx must be set");
    let ctx = device_priv(&device);
    let sw_format = hwfc.sw_format;

    let mut sw_format_available = false;
    for i in 0..ctx.nb_formats.max(0) as usize {
        if ctx.formats.get(i).map(|f| f.pix_fmt) == Some(sw_format) {
            sw_format_available = true;
        }
    }

    // pix_fmts = av_malloc((ctx->nb_formats + 1) * sizeof(*pix_fmts));
    let mut pix_fmts =
        match av_malloc_array_i32(ctx.nb_formats.max(0) as usize + 1) {
            Some(v) => v,
            None => return AVERROR_ENOMEM,
        };

    let mut k = 0usize;
    if sw_format_available {
        pix_fmts[0] = sw_format;
        k = 1;
    }
    for i in 0..ctx.nb_formats.max(0) as usize {
        let pix_fmt = ctx
            .formats
            .get(i)
            .expect("nb_formats matches formats")
            .pix_fmt;
        if pix_fmt == sw_format {
            continue;
        }
        assert!(k < ctx.nb_formats.max(0) as usize, "av_assert0(k < ctx->nb_formats)");
        pix_fmts[k] = pix_fmt;
        k += 1;
    }
    pix_fmts[k] = AV_PIX_FMT_NONE;
    // The C array is allocated nb_formats + 1 long but only k + 1 entries
    // are meaningful; trim the Vec to the list.
    pix_fmts.truncate(k + 1);

    *formats = Some(pix_fmts);
    0
}

// ----------------------------------------------------------------------
// Frame mapping
// ----------------------------------------------------------------------

/// The self-contained unmap state for [`vaapi_map_frame`] (the C
/// `VAAPIMapping` plus the fields C reads back from `hwfc`).
pub struct VaapiMapState {
    /// libva backend (deviation 1).
    pub va: Arc<dyn VaApi>,
    /// `hwctx->display`.
    pub display: VADisplay,
    /// `map->image`.
    pub image: VAImage,
    /// `map->flags`.
    pub flags: i32,
    /// `hwmap->source->data[3]`.
    pub surface_id: VASurfaceID,
    /// `hwfc->width`.
    pub width: i32,
    /// `hwfc->height`.
    pub height: i32,
    disarmed: bool,
}

impl VaapiMapState {
    fn unmap(&mut self, data: Option<Vec<u8>>) {
        if self.disarmed {
            return;
        }
        self.disarmed = true;
        vaapi_unmap_state(
            &*self.va,
            self.display,
            &self.image,
            self.flags,
            self.surface_id,
            self.width,
            self.height,
            data,
        );
    }
}

/// The created surface of [`vaapi_map_from_drm`] (C `hwmap->priv` is the
/// surface id itself).
pub struct VaapiDrmSurfacePriv {
    /// libva backend.
    pub va: Arc<dyn VaApi>,
    /// `dst_dev->display`.
    pub display: VADisplay,
    /// The created surface.
    pub surface_id: VASurfaceID,
    disarmed: bool,
}

impl VaapiDrmSurfacePriv {
    fn unmap(&mut self) {
        if self.disarmed {
            return;
        }
        self.disarmed = true;
        av_log(
            None,
            AV_LOG_DEBUG,
            &format!("Destroy surface {:#x}.\n", self.surface_id),
        );
        // C ignores the VAStatus return of vaDestroySurfaces.
        self.va.va_destroy_surfaces(self.display, &[self.surface_id]);
    }
}

/// The exported DRM descriptor of [`vaapi_map_to_drm_esh`].
pub struct VaapiDrmEshPriv {
    /// libva backend (for `va_close_fd`, deviation 14).
    pub va: Arc<dyn VaApi>,
    /// `drm_desc` (C `hwmap->priv`).
    pub desc: Box<AVDRMFrameDescriptor>,
    closed: bool,
}

impl VaapiDrmEshPriv {
    fn unmap(&mut self) {
        if self.closed {
            return;
        }
        self.closed = true;
        for i in 0..self.desc.nb_objects.max(0) as usize {
            // C close(drm_desc->objects[i].fd)
            self.va.va_close_fd(self.desc.objects[i].fd);
        }
        // av_freep(&drm_desc) — the Box drops.
    }
}

/// `typedef struct VAAPIDRMImageBufferMapping { VAImage image; VABufferInfo buffer_info; AVDRMFrameDescriptor drm_desc; }`
/// (hwcontext_vaapi.c, `VA_CHECK_VERSION(0, 36, 0)`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VAAPIDRMImageBufferMapping {
    /// `image`.
    pub image: VAImage,
    /// `buffer_info`.
    pub buffer_info: VABufferInfo,
    /// `drm_desc`.
    pub drm_desc: AVDRMFrameDescriptor,
}

/// The derived-image mapping of [`vaapi_map_to_drm_abh`].
pub struct VaapiDrmAbhPriv {
    /// libva backend.
    pub va: Arc<dyn VaApi>,
    /// `hwctx->display`.
    pub display: VADisplay,
    /// `hwmap->source->data[3]` (for the log messages).
    pub surface_id: VASurfaceID,
    /// `mapping` (C `hwmap->priv`).
    pub mapping: Box<VAAPIDRMImageBufferMapping>,
    released: bool,
}

impl VaapiDrmAbhPriv {
    fn unmap(&mut self) {
        if self.released {
            return;
        }
        self.released = true;
        av_log(
            None,
            AV_LOG_DEBUG,
            &format!(
                "Unmap VAAPI surface {:#x} from DRM.\n",
                self.surface_id
            ),
        );
        // DRM PRIME file descriptors are closed by vaReleaseBufferHandle(),
        // so we shouldn't close them separately.
        let vas = self
            .va
            .va_release_buffer_handle(self.display, self.mapping.image.buf);
        if vas != VA_STATUS_SUCCESS {
            av_log(
                None,
                AV_LOG_ERROR,
                &format!(
                    "Failed to release buffer handle of image {:#x} (derived from surface {:#x}): {} ({}).\n",
                    self.mapping.image.buf,
                    self.surface_id,
                    vas,
                    self.va.va_error_str(vas)
                ),
            );
        }
        let vas = self
            .va
            .va_destroy_image(self.display, self.mapping.image.image_id);
        if vas != VA_STATUS_SUCCESS {
            av_log(
                None,
                AV_LOG_ERROR,
                &format!(
                    "Failed to destroy image derived from surface {:#x}: {} ({}).\n",
                    self.surface_id,
                    vas,
                    self.va.va_error_str(vas)
                ),
            );
        }
        // av_free(mapping) — the Box drops.
    }
}

/// C `void *priv` of the VAAPI `HWMapDescriptor`s, typed.
pub enum VaapiMapPriv {
    /// [`vaapi_map_frame`]: the mapped image.
    Frame(VaapiMapState),
    /// [`vaapi_map_from_drm`]: the created surface.
    DrmSurface(VaapiDrmSurfacePriv),
    /// [`vaapi_map_to_drm_esh`]: the exported DRM descriptor.
    DrmEsh(VaapiDrmEshPriv),
    /// [`vaapi_map_to_drm_abh`]: the derived image + buffer handle.
    DrmAbh(VaapiDrmAbhPriv),
}

impl VaapiMapPriv {
    /// Run the C unmap callback body.  Idempotent: the state is disarmed so
    /// a second call (or the `Drop` impl) does nothing.
    pub fn unmap(&mut self, data: Option<Vec<u8>>) {
        match self {
            VaapiMapPriv::Frame(s) => s.unmap(data),
            VaapiMapPriv::DrmSurface(s) => s.unmap(),
            VaapiMapPriv::DrmEsh(s) => s.unmap(),
            VaapiMapPriv::DrmAbh(s) => s.unmap(),
        }
    }
}

impl Drop for VaapiMapPriv {
    /// C runs the unmap when the last reference to the mapped frame's
    /// `buf[0]` disappears (`ff_hwframe_unmap`); the crate's `AVBuffer` has
    /// no drop callback, so the descriptor's `Drop` does it (deviation 9).
    fn drop(&mut self) {
        self.unmap(None);
    }
}

/// The C unmap body shared by [`vaapi_unmap_frame`] and [`VaapiMapState`].
#[allow(clippy::too_many_arguments)]
fn vaapi_unmap_state(
    va: &dyn VaApi,
    display: VADisplay,
    image: &VAImage,
    flags: i32,
    surface_id: VASurfaceID,
    width: i32,
    height: i32,
    data: Option<Vec<u8>>,
) {
    let vas = va.va_unmap_buffer(display, image.buf, data);
    if vas != VA_STATUS_SUCCESS {
        av_log(
            None,
            AV_LOG_ERROR,
            &format!(
                "Failed to unmap image from surface {:#x}: {} ({}).\n",
                surface_id,
                vas,
                va.va_error_str(vas)
            ),
        );
    }

    if flags & AV_HWFRAME_MAP_WRITE != 0 && flags & AV_HWFRAME_MAP_DIRECT == 0 {
        let vas = va.va_put_image(
            display, surface_id, image.image_id, 0, 0, width, height, 0, 0, width, height,
        );
        if vas != VA_STATUS_SUCCESS {
            av_log(
                None,
                AV_LOG_ERROR,
                &format!(
                    "Failed to write image to surface {:#x}: {} ({}).\n",
                    surface_id,
                    vas,
                    va.va_error_str(vas)
                ),
            );
        }
    }

    let vas = va.va_destroy_image(display, image.image_id);
    if vas != VA_STATUS_SUCCESS {
        av_log(
            None,
            AV_LOG_ERROR,
            &format!(
                "Failed to destroy image from surface {:#x}: {} ({}).\n",
                surface_id,
                vas,
                va.va_error_str(vas)
            ),
        );
    }
}

/// `static void vaapi_unmap_frame(AVHWFramesContext *hwfc, HWMapDescriptor *hwmap)`.
pub fn vaapi_unmap_frame(hwfc: &mut AVHWFramesContext, hwmap: &mut HWMapDescriptor) {
    let surface_id = hwmap.source.data_offset[3] as VASurfaceID;
    av_log(
        None,
        AV_LOG_DEBUG,
        &format!("Unmap surface {:#x}.\n", surface_id),
    );
    // C reads hwctx->display and hwfc->width/height from hwfc; the state
    // captured them at map time (equal by construction, deviation 8).
    let _ = hwfc;
    if let Some(priv_) = hwmap.priv_.as_mut() {
        priv_.unmap(None);
    }
}

/// `static int vaapi_map_frame(AVHWFramesContext *hwfc, AVFrame *dst, const AVFrame *src, int flags)`.
pub fn vaapi_map_frame(
    hwfc: &mut AVHWFramesContext,
    dst: &mut AVFrame,
    src: &AVFrame,
    flags: i32,
) -> i32 {
    let surface_id = src.data_offset[3] as VASurfaceID;
    av_log(
        None,
        AV_LOG_DEBUG,
        &format!("Map surface {:#x}.\n", surface_id),
    );

    let device = hwfc.device_ctx.clone().expect("device_ctx must be set");
    let (display, derive_works, sw_format, width, height, va) = {
        let d = device_priv(&device);
        let f = frames_priv(&hwfc);
        (
            d.p.display,
            f.derive_works,
            hwfc.sw_format,
            hwfc.width,
            hwfc.height,
            d.va.clone(),
        )
    };

    if !derive_works_is_set(derive_works) && flags & AV_HWFRAME_MAP_DIRECT != 0 {
        // Requested direct mapping but it is not possible.
        return AVERROR_EINVAL;
    }
    if dst.format == AV_PIX_FMT_NONE {
        dst.format = sw_format;
    }
    if dst.format != sw_format && flags & AV_HWFRAME_MAP_DIRECT != 0 {
        // Requested direct mapping but the formats do not match.
        return AVERROR_EINVAL;
    }

    let mut image_format: Option<VAImageFormat> = None;
    let err = vaapi_get_image_format(&device, dst.format, &mut image_format);
    if err < 0 {
        // Requested format is not a valid output format.
        return err;
    }
    let image_format = image_format.expect("vaapi_get_image_format succeeded");

    let mut map = VAAPIMapping {
        image: VAImage::default(),
        flags,
    };
    map.image.image_id = VA_INVALID_ID;

    let vas = va.va_sync_surface(display, surface_id);
    if vas != VA_STATUS_SUCCESS {
        av_log(
            None,
            AV_LOG_ERROR,
            &format!(
                "Failed to sync surface {:#x}: {} ({}).\n",
                surface_id,
                vas,
                va.va_error_str(vas)
            ),
        );
        return AVERROR_EIO;
    }

    // The memory which we map using derive need not be connected to the CPU
    // in a way conducive to fast access.  On Gen7-Gen9 Intel graphics, the
    // memory is mappable but not cached, so normal memcpy()-like access is
    // very slow to read it (but writing is ok).  It is possible to read much
    // faster with a copy routine which is aware of the limitation, but we
    // assume for now that the user is not aware of that and would therefore
    // prefer not to be given direct-mapped memory if they request read access.
    let address: Option<Vec<u8>>;
    if derive_works_is_set(derive_works)
        && dst.format == sw_format
        && (flags & AV_HWFRAME_MAP_DIRECT != 0 || flags & AV_HWFRAME_MAP_READ == 0)
    {
        let vas = va.va_derive_image(display, surface_id, &mut map.image);
        if vas != VA_STATUS_SUCCESS {
            av_log(
                None,
                AV_LOG_ERROR,
                &format!(
                    "Failed to derive image from surface {:#x}: {} ({}).\n",
                    surface_id,
                    vas,
                    va.va_error_str(vas)
                ),
            );
            return vaapi_map_fail(&*va, display, &map, None, AVERROR_EIO);
        }
        if map.image.format.fourcc != image_format.fourcc {
            av_log(
                None,
                AV_LOG_ERROR,
                &format!(
                    "Derive image of surface {:#x} is in wrong format: expected {:#010x}, got {:#010x}.\n",
                    surface_id, image_format.fourcc, map.image.format.fourcc
                ),
            );
            return vaapi_map_fail(&*va, display, &map, None, AVERROR_EIO);
        }
        map.flags |= AV_HWFRAME_MAP_DIRECT;
    } else {
        let vas = va.va_create_image(display, &image_format, width, height, &mut map.image);
        if vas != VA_STATUS_SUCCESS {
            av_log(
                None,
                AV_LOG_ERROR,
                &format!(
                    "Failed to create image for surface {:#x}: {} ({}).\n",
                    surface_id,
                    vas,
                    va.va_error_str(vas)
                ),
            );
            return vaapi_map_fail(&*va, display, &map, None, AVERROR_EIO);
        }
        if flags & AV_HWFRAME_MAP_OVERWRITE == 0 {
            let vas = va.va_get_image(
                display,
                surface_id,
                0,
                0,
                width,
                height,
                map.image.image_id,
            );
            if vas != VA_STATUS_SUCCESS {
                av_log(
                    None,
                    AV_LOG_ERROR,
                    &format!(
                        "Failed to read image from surface {:#x}: {} ({}).\n",
                        surface_id,
                        vas,
                        va.va_error_str(vas)
                    ),
                );
                return vaapi_map_fail(&*va, display, &map, None, AVERROR_EIO);
            }
        }
    }

    // VA_CHECK_VERSION(1, 21, 0) — assumed true (any modern libva).
    let mut vaflags = 0u32;
    if flags & AV_HWFRAME_MAP_READ != 0 {
        vaflags |= VA_MAPBUFFER_FLAG_READ;
    }
    if flags & AV_HWFRAME_MAP_WRITE != 0 {
        vaflags |= VA_MAPBUFFER_FLAG_WRITE;
    }
    // On drivers not implementing vaMapBuffer2 libva calls vaMapBuffer instead.
    match va.va_map_buffer2(display, map.image.buf, vaflags) {
        Ok(a) => address = Some(a),
        Err(vas) => {
            // fail: address is NULL (no unmap), image is destroyed.
            av_log(
                None,
                AV_LOG_ERROR,
                &format!(
                    "Failed to map image from surface {:#x}: {} ({}).\n",
                    surface_id,
                    vas,
                    va.va_error_str(vas)
                ),
            );
            return vaapi_map_fail(&*va, display, &map, None, AVERROR_EIO);
        }
    }

    let state = VaapiMapState {
        va: va.clone(),
        display,
        image: map.image,
        flags: map.flags,
        surface_id,
        width,
        height,
        disarmed: false,
    };
    let err = ff_hwframe_map_create(
        src.hw_frames_ctx.as_ref(),
        dst,
        src,
        vaapi_unmap_frame,
        VaapiMapPriv::Frame(state),
    );
    if err < 0 {
        return vaapi_map_fail(&*va, display, &map, address.as_ref(), err);
    }

    dst.width = src.width;
    dst.height = src.height;

    // Deviation 8/9: the mapped bytes become buf[0] (C's data[i] point into
    // the driver mapping; buf[0] is the descriptor there).
    dst.buf[0] = Some(AVBuffer::from_bytes(
        address.as_ref().expect("mapped address is set"),
    ));
    for i in 0..map.image.num_planes as usize {
        dst.data_offset[i] = map.image.offsets[i] as usize;
        dst.linesize[i] = map.image.pitches[i] as i32;
    }

    if let Some(d) = vaapi_format_from_fourcc(map.image.format.fourcc) {
        if d.chroma_planes_swapped != 0 {
            // Chroma planes are YVU rather than YUV, so swap them.
            dst.data_offset.swap(1, 2);
        }
    }

    0
}

/// C `ctx->derive_works` is an int flag; the C code tests it for zero.
fn derive_works_is_set(derive_works: i32) -> bool {
    derive_works != 0
}

/// The `fail:` label of [`vaapi_map_frame`]: `if (address) vaUnmapBuffer(...)`,
/// `if (map->image.image_id != VA_INVALID_ID) vaDestroyImage(...)`,
/// `av_free(map)`.
fn vaapi_map_fail(
    va: &dyn VaApi,
    display: VADisplay,
    map: &VAAPIMapping,
    address: Option<&Vec<u8>>,
    err: i32,
) -> i32 {
    if address.is_some() {
        let _ = va.va_unmap_buffer(display, map.image.buf, None);
    }
    if map.image.image_id != VA_INVALID_ID {
        let _ = va.va_destroy_image(display, map.image.image_id);
    }
    err
}

/// `static int vaapi_transfer_data_from(AVHWFramesContext *hwfc, AVFrame *dst, const AVFrame *src)`.
pub fn vaapi_transfer_data_from(
    hwfc: &mut AVHWFramesContext,
    dst: &mut AVFrame,
    src: &AVFrame,
) -> i32 {
    if dst.width > hwfc.width || dst.height > hwfc.height {
        return AVERROR_EINVAL;
    }

    let mut map = av_frame_alloc();
    map.format = dst.format;

    let mut err = vaapi_map_frame(hwfc, &mut map, src, AV_HWFRAME_MAP_READ);
    if err == 0 {
        map.width = dst.width;
        map.height = dst.height;
        err = av_frame_copy(dst, &map);
    }

    // av_frame_free(&map) — the descriptor Drop runs the unmap.
    drop(map);
    err
}

/// `static int vaapi_transfer_data_to(AVHWFramesContext *hwfc, AVFrame *dst, const AVFrame *src)`.
pub fn vaapi_transfer_data_to(
    hwfc: &mut AVHWFramesContext,
    dst: &mut AVFrame,
    src: &AVFrame,
) -> i32 {
    if src.width > hwfc.width || src.height > hwfc.height {
        return AVERROR_EINVAL;
    }

    let mut map = av_frame_alloc();
    map.format = src.format;

    let mut err = vaapi_map_frame(
        hwfc,
        &mut map,
        dst,
        AV_HWFRAME_MAP_WRITE | AV_HWFRAME_MAP_OVERWRITE,
    );
    if err == 0 {
        map.width = src.width;
        map.height = src.height;
        err = av_frame_copy(&mut map, src);
    }
    if err == 0 {
        // Deviation 8: hand the written mapped data back to the backend
        // before the frame is freed (C writes straight into driver memory).
        let _ = vaapi_frame_unmap(hwfc, &mut map);
    }

    // av_frame_free(&map)
    drop(map);
    err
}

/// `static int vaapi_map_to_memory(AVHWFramesContext *hwfc, AVFrame *dst, const AVFrame *src, int flags)`.
pub fn vaapi_map_to_memory(
    hwfc: &mut AVHWFramesContext,
    dst: &mut AVFrame,
    src: &AVFrame,
    flags: i32,
) -> i32 {
    let err = vaapi_map_frame(hwfc, dst, src, flags);
    if err != 0 {
        return err;
    }

    let err = av_frame_copy_props(dst, src);
    if err != 0 {
        return err;
    }

    0
}

// ----------------------------------------------------------------------
// DRM PRIME mapping (CONFIG_LIBDRM)
// ----------------------------------------------------------------------

/// Read the `AVDRMFrameDescriptor` of a DRM PRIME frame (C
/// `(AVDRMFrameDescriptor*)src->data[0]`; deviation 9: the descriptor lives
/// in `src.opaque`).
#[must_use]
pub fn vaapi_drm_frame_descriptor(frame: &AVFrame) -> Option<&AVDRMFrameDescriptor> {
    frame.opaque.get::<AVDRMFrameDescriptor>()
}

/// `static void vaapi_unmap_from_drm(AVHWFramesContext *dst_fc, HWMapDescriptor *hwmap)`.
pub fn vaapi_unmap_from_drm(dst_fc: &mut AVHWFramesContext, hwmap: &mut HWMapDescriptor) {
    let _ = dst_fc;
    if let Some(VaapiMapPriv::DrmSurface(s)) = hwmap.priv_.as_mut() {
        s.unmap();
    }
}

/// `static int vaapi_map_from_drm(AVHWFramesContext *src_fc, AVFrame *dst, const AVFrame *src, int flags)`
/// (`VA_CHECK_VERSION(1, 1, 0)` path).
pub fn vaapi_map_from_drm(
    src_fc: &mut AVHWFramesContext,
    dst: &mut AVFrame,
    src: &AVFrame,
    _flags: i32,
) -> i32 {
    // VA_CHECK_VERSION(1, 1, 0) — assumed true (deviation 13).
    let prime_2_import_unsupported = frames_priv(src_fc).prime_2_import_unsupported;
    // C: dst_fc = (AVHWFramesContext*)dst->hw_frames_ctx->data — the dispatch
    // passes the destination frames context as src_fc (deviation 10).
    let dst_dev = src_fc
        .device_ctx
        .clone()
        .expect("device_ctx must be set");
    let (display, va) = {
        let d = device_priv(&dst_dev);
        (d.p.display, d.va.clone())
    };

    let desc = match vaapi_drm_frame_descriptor(src) {
        Some(d) => d,
        // C would dereference a garbage data[0] pointer; the port fails
        // gracefully (documented safe degradation).
        None => {
            av_log(
                None,
                AV_LOG_ERROR,
                "VAAPI can only map frames made from a single DRM object.\n",
            );
            return AVERROR_EINVAL;
        }
    };

    if desc.nb_objects != 1 {
        av_log(
            None,
            AV_LOG_ERROR,
            "VAAPI can only map frames made from a single DRM object.\n",
        );
        return AVERROR_EINVAL;
    }

    let mut va_fourcc = 0u32;
    for entry in VAAPI_DRM_FORMAT_MAP {
        if desc.nb_layers != entry.nb_layer_formats {
            continue;
        }
        let mut j = 0usize;
        while j < desc.nb_layers.max(0) as usize {
            if desc.layers[j].format != entry.layer_formats[j] {
                break;
            }
            j += 1;
        }
        if j != desc.nb_layers.max(0) as usize {
            continue;
        }
        va_fourcc = entry.va_fourcc;
        break;
    }
    if va_fourcc == 0 {
        av_log(
            None,
            AV_LOG_ERROR,
            "DRM format not supported by VAAPI.\n",
        );
        return AVERROR_EINVAL;
    }

    av_log(
        None,
        AV_LOG_DEBUG,
        &format!(
            "Map DRM object {} to VAAPI as {:08x}.\n",
            desc.objects[0].fd, va_fourcc
        ),
    );

    let format_desc = vaapi_format_from_fourcc(va_fourcc)
        .expect("vaapi_drm_format_map fourccs are in vaapi_format_map");

    let use_prime2 = prime_2_import_unsupported == 0
        && desc.objects[0].format_modifier != DRM_FORMAT_MOD_INVALID;
    let mut surface_id: VASurfaceID = 0;
    let mut vas = VA_STATUS_SUCCESS;
    if use_prime2 {
        let mut prime_desc = VADRMPRIMESurfaceDescriptor::default();
        prime_desc.fourcc = va_fourcc;
        prime_desc.width = src_fc.width as u32;
        prime_desc.height = src_fc.height as u32;
        prime_desc.num_objects = desc.nb_objects as u32;
        for i in 0..desc.nb_objects.max(0) as usize {
            prime_desc.objects[i].fd = desc.objects[i].fd;
            prime_desc.objects[i].size = desc.objects[i].size as u32;
            prime_desc.objects[i].drm_format_modifier = desc.objects[i].format_modifier;
        }

        prime_desc.num_layers = desc.nb_layers as u32;
        for i in 0..desc.nb_layers.max(0) as usize {
            prime_desc.layers[i].drm_format = desc.layers[i].format;
            prime_desc.layers[i].num_planes = desc.layers[i].nb_planes as u32;
            for j in 0..desc.layers[i].nb_planes.max(0) as usize {
                prime_desc.layers[i].object_index[j] = desc.layers[i].planes[j].object_index as u32;
                prime_desc.layers[i].offset[j] = desc.layers[i].planes[j].offset as u32;
                prime_desc.layers[i].pitch[j] = desc.layers[i].planes[j].pitch as u32;
            }

            if format_desc.chroma_planes_swapped != 0 && desc.layers[i].nb_planes == 3 {
                prime_desc.layers[i].pitch.swap(1, 2);
                prime_desc.layers[i].offset.swap(1, 2);
            }
        }

        /*
         * We can query for PRIME_2 support with vaQuerySurfaceAttributes, but
         * that needs the config_id which we don't have here.  Both Intel and
         * Gallium seem to do the correct error checks, so lets just try the
         * PRIME_2 import first.
         */
        let prime_attrs = [
            VASurfaceAttrib::integer(
                VASurfaceAttribType::MemoryType,
                VA_SURFACE_ATTRIB_SETTABLE,
                VA_SURFACE_ATTRIB_MEM_TYPE_DRM_PRIME_2 as i32,
            ),
            VASurfaceAttrib {
                type_: VASurfaceAttribType::ExternalBufferDescriptor,
                flags: VA_SURFACE_ATTRIB_SETTABLE,
                value: VAGenericValue::DrmPrimeDescriptor(Box::new(prime_desc)),
            },
        ];
        vas = va.va_create_surfaces(
            display,
            format_desc.rt_format,
            src.width as u32,
            src.height as u32,
            std::slice::from_mut(&mut surface_id),
            1,
            &prime_attrs,
        );
        if vas != VA_STATUS_SUCCESS {
            frames_priv_mut(src_fc).prime_2_import_unsupported = 1;
        }
    }

    if !use_prime2 || vas != VA_STATUS_SUCCESS {
        let mut buffer_desc = VASurfaceAttribExternalBuffers::default();
        buffer_desc.pixel_format = va_fourcc;
        buffer_desc.width = src_fc.width as u32;
        buffer_desc.height = src_fc.height as u32;
        buffer_desc.data_size = desc.objects[0].size as u32;
        buffer_desc.buffers = vec![desc.objects[0].fd as usize];
        buffer_desc.num_buffers = 1;
        buffer_desc.flags = 0;

        let mut k = 0usize;
        for i in 0..desc.nb_layers.max(0) as usize {
            for j in 0..desc.layers[i].nb_planes.max(0) as usize {
                buffer_desc.pitches[k] = desc.layers[i].planes[j].pitch as u32;
                buffer_desc.offsets[k] = desc.layers[i].planes[j].offset as u32;
                k += 1;
            }
        }
        buffer_desc.num_planes = k as u32;

        if format_desc.chroma_planes_swapped != 0 && buffer_desc.num_planes == 3 {
            buffer_desc.pitches.swap(1, 2);
            buffer_desc.offsets.swap(1, 2);
        }

        let buffer_attrs = [
            VASurfaceAttrib::integer(
                VASurfaceAttribType::MemoryType,
                VA_SURFACE_ATTRIB_SETTABLE,
                VA_SURFACE_ATTRIB_MEM_TYPE_DRM_PRIME as i32,
            ),
            VASurfaceAttrib {
                type_: VASurfaceAttribType::ExternalBufferDescriptor,
                flags: VA_SURFACE_ATTRIB_SETTABLE,
                value: VAGenericValue::ExternalBuffers(Box::new(buffer_desc)),
            },
        ];
        vas = va.va_create_surfaces(
            display,
            format_desc.rt_format,
            src.width as u32,
            src.height as u32,
            std::slice::from_mut(&mut surface_id),
            1,
            &buffer_attrs,
        );
    }
    if vas != VA_STATUS_SUCCESS {
        av_log(
            None,
            AV_LOG_ERROR,
            &format!(
                "Failed to create surface from DRM object: {} ({}).\n",
                vas,
                va.va_error_str(vas)
            ),
        );
        return AVERROR_EIO;
    }
    av_log(
        None,
        AV_LOG_DEBUG,
        &format!("Create surface {:#x}.\n", surface_id),
    );

    // Clone the frames-context reference first: C passes dst->hw_frames_ctx
    // and &dst to ff_hwframe_map_create together, which Rust cannot borrow
    // immutably and mutably at once.
    let hw_frames_ctx = dst.hw_frames_ctx.clone();
    let err = ff_hwframe_map_create(
        hw_frames_ctx.as_ref(),
        dst,
        src,
        vaapi_unmap_from_drm,
        VaapiMapPriv::DrmSurface(VaapiDrmSurfacePriv {
            va: va.clone(),
            display,
            surface_id,
            disarmed: false,
        }),
    );
    if err < 0 {
        return err;
    }

    dst.width = src.width;
    dst.height = src.height;
    dst.data_offset[3] = surface_id as usize;
    dst.buf[0] = Some(AVBuffer::from_bytes(&surface_id.to_le_bytes()));

    av_log(
        None,
        AV_LOG_DEBUG,
        &format!(
            "Mapped DRM object {} to surface {:#x}.\n",
            desc.objects[0].fd, surface_id
        ),
    );

    0
}

/// `static void vaapi_unmap_to_drm_esh(AVHWFramesContext *hwfc, HWMapDescriptor *hwmap)`.
pub fn vaapi_unmap_to_drm_esh(hwfc: &mut AVHWFramesContext, hwmap: &mut HWMapDescriptor) {
    let _ = hwfc;
    if let Some(VaapiMapPriv::DrmEsh(s)) = hwmap.priv_.as_mut() {
        s.unmap();
    }
}

/// `static int vaapi_map_to_drm_esh(AVHWFramesContext *hwfc, AVFrame *dst, const AVFrame *src, int flags)`
/// (`VA_CHECK_VERSION(1, 1, 0)` path).
pub fn vaapi_map_to_drm_esh(
    hwfc: &mut AVHWFramesContext,
    dst: &mut AVFrame,
    src: &AVFrame,
    flags: i32,
) -> i32 {
    let device = hwfc
        .device_ctx
        .clone()
        .expect("device_ctx must be set");
    let (display, va) = {
        let d = device_priv(&device);
        (d.p.display, d.va.clone())
    };
    let surface_id = src.data_offset[3] as VASurfaceID;

    let mut export_flags = VA_EXPORT_SURFACE_SEPARATE_LAYERS;
    if flags & AV_HWFRAME_MAP_READ != 0 {
        export_flags |= VA_EXPORT_SURFACE_READ_ONLY;

        let vas = va.va_sync_surface(display, surface_id);
        if vas != VA_STATUS_SUCCESS {
            av_log(
                None,
                AV_LOG_ERROR,
                &format!(
                    "Failed to sync surface {:#x}: {} ({}).\n",
                    surface_id,
                    vas,
                    va.va_error_str(vas)
                ),
            );
            return AVERROR_EIO;
        }
    }

    if flags & AV_HWFRAME_MAP_WRITE != 0 {
        export_flags |= VA_EXPORT_SURFACE_WRITE_ONLY;
    }

    let mut va_desc = VADRMPRIMESurfaceDescriptor::default();
    let vas = va.va_export_surface_handle(
        display,
        surface_id,
        VA_SURFACE_ATTRIB_MEM_TYPE_DRM_PRIME_2,
        export_flags,
        &mut va_desc,
    );
    if vas != VA_STATUS_SUCCESS {
        if vas == VA_STATUS_ERROR_UNIMPLEMENTED {
            return AVERROR_ENOSYS;
        }
        av_log(
            None,
            AV_LOG_ERROR,
            &format!(
                "Failed to export surface {:#x}: {} ({}).\n",
                surface_id,
                vas,
                va.va_error_str(vas)
            ),
        );
        return AVERROR_EIO;
    }

    // av_mallocz(sizeof(*drm_desc))
    let mut drm_desc = AVDRMFrameDescriptor::default();

    // By some bizarre coincidence, these structures are very similar...
    drm_desc.nb_objects = va_desc.num_objects as i32;
    for i in 0..va_desc.num_objects as usize {
        drm_desc.objects[i].fd = va_desc.objects[i].fd;
        drm_desc.objects[i].size = va_desc.objects[i].size as usize;
        drm_desc.objects[i].format_modifier = va_desc.objects[i].drm_format_modifier;
    }
    drm_desc.nb_layers = va_desc.num_layers as i32;
    for i in 0..va_desc.num_layers as usize {
        drm_desc.layers[i].format = va_desc.layers[i].drm_format;
        drm_desc.layers[i].nb_planes = va_desc.layers[i].num_planes as i32;
        for j in 0..va_desc.layers[i].num_planes as usize {
            drm_desc.layers[i].planes[j].object_index = va_desc.layers[i].object_index[j] as i32;
            drm_desc.layers[i].planes[j].offset = va_desc.layers[i].offset[j] as isize;
            drm_desc.layers[i].planes[j].pitch = va_desc.layers[i].pitch[j] as isize;
        }
    }

    let err = ff_hwframe_map_create(
        src.hw_frames_ctx.as_ref(),
        dst,
        src,
        vaapi_unmap_to_drm_esh,
        VaapiMapPriv::DrmEsh(VaapiDrmEshPriv {
            va: va.clone(),
            desc: Box::new(drm_desc),
            closed: false,
        }),
    );
    if err < 0 {
        // fail: the priv Drop closes the exported fds and frees the
        // descriptor (C's fail path).
        return err;
    }

    dst.width = src.width;
    dst.height = src.height;
    // C: dst->data[0] = (uint8_t*)drm_desc; deviation 9: the descriptor is
    // readable through vaapi_drm_frame_descriptor().
    dst.opaque = AVOpaque::new(drm_desc);

    0
}

/// `static void vaapi_unmap_to_drm_abh(AVHWFramesContext *hwfc, HWMapDescriptor *hwmap)`.
pub fn vaapi_unmap_to_drm_abh(hwfc: &mut AVHWFramesContext, hwmap: &mut HWMapDescriptor) {
    let _ = hwfc;
    if let Some(VaapiMapPriv::DrmAbh(s)) = hwmap.priv_.as_mut() {
        s.unmap();
    }
}

/// `static int vaapi_map_to_drm_abh(AVHWFramesContext *hwfc, AVFrame *dst, const AVFrame *src, int flags)`
/// (`VA_CHECK_VERSION(0, 36, 0)` path).
pub fn vaapi_map_to_drm_abh(
    hwfc: &mut AVHWFramesContext,
    dst: &mut AVFrame,
    src: &AVFrame,
    _flags: i32,
) -> i32 {
    let device = hwfc
        .device_ctx
        .clone()
        .expect("device_ctx must be set");
    let (display, va) = {
        let d = device_priv(&device);
        (d.p.display, d.va.clone())
    };
    let surface_id = src.data_offset[3] as VASurfaceID;
    av_log(
        None,
        AV_LOG_DEBUG,
        &format!("Map VAAPI surface {:#x} to DRM.\n", surface_id),
    );

    // mapping = av_mallocz(sizeof(*mapping))
    let mut mapping = Box::new(VAAPIDRMImageBufferMapping::default());

    let vas = va.va_derive_image(display, surface_id, &mut mapping.image);
    if vas != VA_STATUS_SUCCESS {
        av_log(
            None,
            AV_LOG_ERROR,
            &format!(
                "Failed to derive image from surface {:#x}: {} ({}).\n",
                surface_id,
                vas,
                va.va_error_str(vas)
            ),
        );
        // fail: av_freep(&mapping)
        return AVERROR_EIO;
    }

    let mut i = 0usize;
    while i < VAAPI_DRM_FORMAT_MAP.len() {
        if VAAPI_DRM_FORMAT_MAP[i].va_fourcc == mapping.image.format.fourcc {
            break;
        }
        i += 1;
    }
    if i >= VAAPI_DRM_FORMAT_MAP.len() {
        av_log(
            None,
            AV_LOG_ERROR,
            &format!(
                "No matching DRM format for VAAPI format {:#x}.\n",
                mapping.image.format.fourcc
            ),
        );
        // fail_derived: vaDestroyImage
        let _ = va.va_destroy_image(display, mapping.image.image_id);
        return AVERROR_EINVAL;
    }

    mapping.buffer_info.mem_type = VA_SURFACE_ATTRIB_MEM_TYPE_DRM_PRIME;

    mapping.drm_desc.nb_layers = VAAPI_DRM_FORMAT_MAP[i].nb_layer_formats;
    if mapping.drm_desc.nb_layers > 1 {
        if mapping.drm_desc.nb_layers != mapping.image.num_planes as i32 {
            av_log(
                None,
                AV_LOG_ERROR,
                &format!(
                    "Image properties do not match expected format: got {} planes, but expected {}.\n",
                    mapping.image.num_planes, mapping.drm_desc.nb_layers
                ),
            );
            // fail_derived: vaDestroyImage
            let _ = va.va_destroy_image(display, mapping.image.image_id);
            return AVERROR_EINVAL;
        }

        for p in 0..mapping.drm_desc.nb_layers.max(0) as usize {
            mapping.drm_desc.layers[p].format = VAAPI_DRM_FORMAT_MAP[i].layer_formats[p];
            mapping.drm_desc.layers[p].nb_planes = 1;
            mapping.drm_desc.layers[p].planes[0] = AVDRMPlaneDescriptor {
                object_index: 0,
                offset: mapping.image.offsets[p] as isize,
                pitch: mapping.image.pitches[p] as isize,
            };
        }
    } else {
        mapping.drm_desc.layers[0].format = VAAPI_DRM_FORMAT_MAP[i].layer_formats[0];
        mapping.drm_desc.layers[0].nb_planes = mapping.image.num_planes as i32;
        for p in 0..mapping.image.num_planes as usize {
            mapping.drm_desc.layers[0].planes[p] = AVDRMPlaneDescriptor {
                object_index: 0,
                offset: mapping.image.offsets[p] as isize,
                pitch: mapping.image.pitches[p] as isize,
            };
        }
    }

    let vas = va.va_acquire_buffer_handle(
        display,
        mapping.image.buf,
        &mut mapping.buffer_info,
    );
    if vas != VA_STATUS_SUCCESS {
        av_log(
            None,
            AV_LOG_ERROR,
            &format!(
                "Failed to get buffer handle from image {:#x} (derived from surface {:#x}): {} ({}).\n",
                mapping.image.buf,
                surface_id,
                vas,
                va.va_error_str(vas)
            ),
        );
        // fail_derived: vaDestroyImage
        let _ = va.va_destroy_image(display, mapping.image.image_id);
        return AVERROR_EIO;
    }

    av_log(
        None,
        AV_LOG_DEBUG,
        &format!("DRM PRIME fd is {}.\n", mapping.buffer_info.handle),
    );

    mapping.drm_desc.nb_objects = 1;
    mapping.drm_desc.objects[0] = AVDRMObjectDescriptor {
        fd: mapping.buffer_info.handle as i32,
        size: mapping.image.data_size as usize,
        // There is no way to get the format modifier with this API.
        format_modifier: DRM_FORMAT_MOD_INVALID,
    };

    let drm_desc = mapping.drm_desc;
    let err = ff_hwframe_map_create(
        src.hw_frames_ctx.as_ref(),
        dst,
        src,
        vaapi_unmap_to_drm_abh,
        VaapiMapPriv::DrmAbh(VaapiDrmAbhPriv {
            va: va.clone(),
            display,
            surface_id,
            mapping,
            released: false,
        }),
    );
    if err < 0 {
        // fail_mapped: vaReleaseBufferHandle + vaDestroyImage (the priv
        // Drop) then av_freep(&mapping) — C's fail path.
        return err;
    }

    // C: dst->data[0] = (uint8_t*)&mapping->drm_desc; deviation 9.
    dst.opaque = AVOpaque::new(drm_desc);
    dst.width = src.width;
    dst.height = src.height;

    0
}

/// `static int vaapi_map_to_drm(AVHWFramesContext *hwfc, AVFrame *dst, const AVFrame *src, int flags)`.
pub fn vaapi_map_to_drm(
    hwfc: &mut AVHWFramesContext,
    dst: &mut AVFrame,
    src: &AVFrame,
    flags: i32,
) -> i32 {
    // VA_CHECK_VERSION(1, 1, 0) — assumed true (deviation 13).
    let err = vaapi_map_to_drm_esh(hwfc, dst, src, flags);
    if err != AVERROR_ENOSYS {
        return err;
    }
    // VA_CHECK_VERSION(0, 36, 0) — assumed true (deviation 13).
    vaapi_map_to_drm_abh(hwfc, dst, src, flags)
}

/// `static int vaapi_map_to(AVHWFramesContext *hwfc, AVFrame *dst, const AVFrame *src, int flags)`.
pub fn vaapi_map_to(
    hwfc: &mut AVHWFramesContext,
    dst: &mut AVFrame,
    src: &AVFrame,
    flags: i32,
) -> i32 {
    match src.format {
        // CONFIG_LIBDRM — assumed true (deviation 13).
        AV_PIX_FMT_DRM_PRIME => vaapi_map_from_drm(hwfc, dst, src, flags),
        _ => AVERROR_ENOSYS,
    }
}

/// `static int vaapi_map_from(AVHWFramesContext *hwfc, AVFrame *dst, const AVFrame *src, int flags)`.
pub fn vaapi_map_from(
    hwfc: &mut AVHWFramesContext,
    dst: &mut AVFrame,
    src: &AVFrame,
    flags: i32,
) -> i32 {
    match dst.format {
        // CONFIG_LIBDRM — assumed true (deviation 13).
        AV_PIX_FMT_DRM_PRIME => vaapi_map_to_drm(hwfc, dst, src, flags),
        _ => vaapi_map_to_memory(hwfc, dst, src, flags),
    }
}

// ----------------------------------------------------------------------
// Device lifecycle
// ----------------------------------------------------------------------

/// `static void vaapi_device_free(AVHWDeviceContext *ctx)`.
pub fn vaapi_device_free(ctx: &mut AVHWDeviceContext) {
    {
        let hwctx = device_priv_mut(ctx);
        if hwctx.p.display != 0 {
            let _ = hwctx.va.va_terminate(hwctx.p.display);
        }
    }
    // #if HAVE_VAAPI_X11 / HAVE_VAAPI_DRM — compiled out (deviation 5).
    ctx.user_opaque = None; // av_freep(&priv)
}

/// `static void vaapi_device_log_error(void *context, const char *message)`
/// (CONFIG_VAAPI_1).  The C context (device for `av_log` item naming) is
/// dropped per deviation 6.
pub fn vaapi_device_log_error(message: &str) {
    av_log(None, AV_LOG_ERROR, &format!("libva: {message}"));
}

/// `static void vaapi_device_log_info(void *context, const char *message)`
/// (CONFIG_VAAPI_1).
pub fn vaapi_device_log_info(message: &str) {
    av_log(None, AV_LOG_VERBOSE, &format!("libva: {message}"));
}

/// `static int vaapi_device_connect(AVHWDeviceContext *ctx, VADisplay display)`.
pub fn vaapi_device_connect(ctx: &mut AVHWDeviceContext, display: VADisplay) -> i32 {
    let hwctx = device_priv_mut(ctx);
    let va = hwctx.va.clone();

    // CONFIG_VAAPI_1 — assumed true (any libva >= 1.0).
    va.va_set_error_callback(display, Some(vaapi_device_log_error));
    va.va_set_info_callback(display, Some(vaapi_device_log_info));

    hwctx.p.display = display;

    let mut major = 0i32;
    let mut minor = 0i32;
    let vas = va.va_initialize(display, &mut major, &mut minor);
    if vas != VA_STATUS_SUCCESS {
        av_log(
            None,
            AV_LOG_ERROR,
            &format!(
                "Failed to initialise VAAPI connection: {} ({}).\n",
                vas,
                va.va_error_str(vas)
            ),
        );
        return AVERROR_EIO;
    }
    av_log(
        None,
        AV_LOG_VERBOSE,
        &format!(
            "Initialised VAAPI connection: version {}.{}\n",
            major, minor
        ),
    );

    0
}

/// `static int vaapi_device_create(AVHWDeviceContext *ctx, const char *device, AVDictionary *opts, int flags)`.
///
/// The `#if HAVE_VAAPI_DRM` / `#if HAVE_VAAPI_X11` / `#if HAVE_VAAPI_WIN32`
/// display-acquisition blocks are **not ported** (deviation 5): this build
/// has no VA display backend, so the function always takes the C
/// no-display error path.  The `connection_type` option parsing, the
/// `user_opaque`/`free` installation and the error messages are literal.
pub fn vaapi_device_create(
    ctx: &mut AVHWDeviceContext,
    device: Option<&str>,
    opts: Option<&AVDictionary>,
    flags: i32,
) -> i32 {
    let _ = flags;

    // priv = av_mallocz(sizeof(*priv)); if (!priv) return AVERROR(ENOMEM);
    // priv->drm_fd = -1;
    // ctx->user_opaque = priv; ctx->free = vaapi_device_free;
    ctx.user_opaque = Some(Box::new(VAAPIDevicePriv { drm_fd: -1 }));
    ctx.free = Some(vaapi_device_free);

    // ent = av_dict_get(opts, "connection_type", NULL, 0);
    let ent = av_dict_get(opts, "connection_type", None, 0);
    let mut try_all = true;
    let mut try_drm = HAVE_VAAPI_DRM;
    let mut try_x11 = HAVE_VAAPI_X11;
    let mut try_win32 = HAVE_VAAPI_WIN32;
    if let Some(ent) = ent {
        try_all = false;
        try_drm = false;
        try_x11 = false;
        try_win32 = false;
        match ent.value.as_deref() {
            Some("drm") => try_drm = true,
            Some("x11") => try_x11 = true,
            Some("win32") => try_win32 = true,
            _ => {
                av_log(
                    None,
                    AV_LOG_ERROR,
                    &format!(
                        "Invalid connection type {}.\n",
                        ent.value.as_deref().unwrap_or("")
                    ),
                );
                return AVERROR_EINVAL;
            }
        }
    }
    let _ = (try_all, try_drm, try_x11, try_win32);

    // #if HAVE_VAAPI_DRM
    // while (!display && try_drm) { ... open /dev/dri/renderD128+n, optional
    //   kernel_driver/vendor_id/vgem filtering, vaGetDisplayDRM ... }
    // #endif
    // #if HAVE_VAAPI_X11
    // if (!display && try_x11) { XOpenDisplay + vaGetDisplay }
    // #endif
    // #if HAVE_VAAPI_WIN32
    // if (!display && try_win32) { vaGetDisplayWin32 / DXGI EnumAdapters }
    // #endif
    // All three are compiled out in this build (deviation 5): no VA
    // display backend exists, so `display` stays NULL.
    let display: Option<VADisplay> = None;

    if display.is_none() {
        if let Some(device) = device {
            av_log(
                None,
                AV_LOG_ERROR,
                &format!("No VA display found for device {}.\n", device),
            );
        } else {
            av_log(
                None,
                AV_LOG_ERROR,
                "No VA display found for any default device.\n",
            );
        }
        return AVERROR_EINVAL;
    }

    // ent = av_dict_get(opts, "driver", NULL, 0);
    // #if VA_CHECK_VERSION(0, 38, 0)
    // vas = vaSetDriverName(display, ent->value); ... vaTerminate ... return AVERROR_EXTERNAL;
    // #else
    // av_log(... AV_LOG_WARNING, "Driver name setting is not supported ...");
    // #endif
    // return vaapi_device_connect(ctx, display);
    //
    // Unreachable in this build (`display` is always NULL); the driver-option
    // tail is exercised through vaapi_device_connect() directly.
    #[allow(unreachable_code)]
    {
        let _ = &display;
        0
    }
}

/// `static int vaapi_device_derive(AVHWDeviceContext *ctx, AVHWDeviceContext *src_ctx, AVDictionary *opts, int flags)`.
///
/// The `#if HAVE_VAAPI_DRM` derivation block is not ported (deviation 5);
/// the function returns `AVERROR(ENOSYS)` exactly like the C `#else` path.
pub fn vaapi_device_derive(
    ctx: &mut AVHWDeviceContext,
    src_ctx: &mut AVHWDeviceContext,
    opts: Option<&AVDictionary>,
    flags: i32,
) -> i32 {
    let _ = (ctx, src_ctx, opts, flags);
    AVERROR_ENOSYS
}

// ----------------------------------------------------------------------
// Core glue (hwcontext.c is not part of this module)
// ----------------------------------------------------------------------

/// `int ff_hwframe_map_create(AVBufferRef *hwframe_ref, AVFrame *dst, const AVFrame *src, void (*unmap)(...), void *priv)`
/// (hwcontext.c) — local equivalent.
///
/// C stores the descriptor in `dst->buf[0]` with a free callback that runs
/// the unmap; this port stores it in `dst.opaque` (deviation 9) and the
/// descriptor's `Drop` runs the unmap.  C's `av_buffer_create` OOM check is
/// a no-op here (`AVOpaque::new` cannot fail, deviation 12).
pub fn ff_hwframe_map_create(
    hwframe_ref: Option<&AVBuffer>,
    dst: &mut AVFrame,
    src: &AVFrame,
    unmap: HwMapUnmapFn,
    priv_: VaapiMapPriv,
) -> i32 {
    // hwmap = av_mallocz(sizeof(*hwmap))
    let mut source = av_frame_alloc();
    // ret = av_frame_ref(hwmap->source, src)
    if av_frame_ref(&mut source, src) < 0 {
        return AVERROR_ENOMEM;
    }
    // hwmap->hw_frames_ctx = av_buffer_ref(hwframe_ref)
    let hw_frames_ctx = hwframe_ref.cloned();
    let hwmap = HWMapDescriptor {
        source,
        hw_frames_ctx,
        unmap: Some(unmap),
        priv_: Some(priv_),
    };
    dst.opaque = AVOpaque::new(hwmap);
    0
}

/// Explicit unmap of a frame produced by [`vaapi_map_frame`] (the
/// `av_frame_unref` tail, deviation 8): takes the mapping descriptor out of
/// `frame.opaque`, hands the (possibly modified) mapped bytes back to the
/// backend and runs the VA cleanup.  Returns `AVERROR(EINVAL)` when the
/// frame carries no VAAPI mapping.
pub fn vaapi_frame_unmap(hwfc: &mut AVHWFramesContext, frame: &mut AVFrame) -> i32 {
    let _ = hwfc;
    let Some(arc) = frame.opaque.0.take() else {
        return AVERROR_EINVAL;
    };
    // The descriptor is the HWMapDescriptor (C's ff_hwframe_map_create
    // stores it in dst->buf[0]); the VAAPI mapping is its `priv_`.
    let arc = match arc.downcast::<HWMapDescriptor>() {
        Ok(a) => a,
        Err(arc) => {
            frame.opaque.0 = Some(arc);
            return AVERROR_EINVAL;
        }
    };
    let mut hwmap = match Arc::try_unwrap(arc) {
        Ok(h) => h,
        Err(arc) => {
            // Shared descriptor (cloned frame): the last reference's Drop
            // runs the unmap; nothing to hand back here.
            let restored: Arc<dyn Any + Send + Sync> = arc;
            frame.opaque.0 = Some(restored);
            return 0;
        }
    };
    // Take the mapped bytes out of the frame (the frame is the sole owner
    // when this succeeds; a shared frame copy-on-writes, deviation 8).
    let data = frame
        .buf[0]
        .take()
        .map(|mut b| b.as_mut_slice().to_vec());
    if let Some(priv_) = hwmap.priv_.as_mut() {
        priv_.unmap(data);
    }
    0
}

/// `void av_hwframe_constraints_free(AVHWFramesConstraints **constraints)`
/// (hwcontext.c; the `Vec` fields free themselves when the struct is
/// dropped, so this just releases the caller's handle).
pub fn av_hwframe_constraints_free(constraints: &mut Option<AVHWFramesConstraints>) {
    *constraints = None;
}

// ----------------------------------------------------------------------
// Build-time configuration (config.h)
// ----------------------------------------------------------------------

/// `CONFIG_LIBDRM` — assumed `true` (the DRM PRIME mapping logic is ported;
/// the libdrm FFI itself is part of the [`VaApi`] boundary).
pub const CONFIG_LIBDRM: bool = true;
/// `HAVE_VAAPI_DRM` — `false` in this clean-room build (deviation 5).
pub const HAVE_VAAPI_DRM: bool = false;
/// `HAVE_VAAPI_X11` — `false` in this clean-room build (deviation 5).
pub const HAVE_VAAPI_X11: bool = false;
/// `HAVE_VAAPI_WIN32` — `false` in this clean-room build (deviation 5).
pub const HAVE_VAAPI_WIN32: bool = false;

// ======================================================================
// const HWContextType ff_hwcontext_type_vaapi
// ======================================================================

/// `const HWContextType ff_hwcontext_type_vaapi` (hwcontext_vaapi.c).
///
/// Field-for-field the C designated initializer.  `.device_create` /
/// `.device_derive` are present but take the no-display / ENOSYS paths in
/// this build (deviation 5).
pub static FF_HWCONTEXT_TYPE_VAAPI: HWContextType = HWContextType {
    type_: AV_HWDEVICE_TYPE_VAAPI,
    name: "VAAPI",
    pix_fmts: &[AV_PIX_FMT_VAAPI, AV_PIX_FMT_NONE],
    device_hwctx_size: core::mem::size_of::<VAAPIDeviceContext>(),
    device_hwconfig_size: core::mem::size_of::<AVVAAPIHWConfig>(),
    frames_hwctx_size: core::mem::size_of::<VAAPIFramesContext>(),
    device_create: Some(vaapi_device_create),
    device_derive: Some(vaapi_device_derive),
    device_init: Some(vaapi_device_init),
    device_uninit: Some(vaapi_device_uninit),
    frames_get_constraints: Some(vaapi_frames_get_constraints),
    frames_init: Some(vaapi_frames_init),
    frames_uninit: Some(vaapi_frames_uninit),
    frames_get_buffer: Some(vaapi_get_buffer),
    transfer_buffer_alloc: None,
    transfer_get_formats: Some(vaapi_transfer_get_formats),
    transfer_data_to: Some(vaapi_transfer_data_to),
    transfer_data_from: Some(vaapi_transfer_data_from),
    map_to: Some(vaapi_map_to),
    map_from: Some(vaapi_map_from),
    frames_derive_to: None,
    frames_derive_from: None,
};

// ======================================================================
// Unit tests (the functional oracle lives in
// tests/oracle_util_hwcontext_vaapi.rs)
// ======================================================================

#[cfg(test)]
mod tests {
    use super::*;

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
    fn tables_are_complete() {
        // 28 entries: every #ifdef in vaapi_format_map[] is satisfied.
        assert_eq!(VAAPI_FORMAT_MAP.len(), 28);
        // 17 entries: every #if in vaapi_drm_format_map[] is satisfied.
        assert_eq!(VAAPI_DRM_FORMAT_MAP.len(), 17);
        // i965 excluded by VA_CHECK_VERSION(1, 0, 0).
        assert_eq!(VAAPI_DRIVER_QUIRKS_TABLE.len(), 2);
        assert_eq!(AV_DRM_MAX_PLANES, 4);
    }

    #[test]
    fn format_lookup_roundtrip() {
        for d in VAAPI_FORMAT_MAP {
            assert_eq!(vaapi_pix_fmt_from_fourcc(d.fourcc), d.pix_fmt);
            assert_eq!(vaapi_format_from_fourcc(d.fourcc), Some(d));
        }
        assert_eq!(vaapi_pix_fmt_from_fourcc(0x1234_5678), AV_PIX_FMT_NONE);
        assert_eq!(vaapi_format_from_fourcc(0x1234_5678), None);

        // vaapi_format_from_pix_fmt iterates in table order; YUV420P has
        // three entries (I420, YV12, IYUV).
        let mut seen = Vec::new();
        let mut prev = None;
        while let Some(d) = vaapi_format_from_pix_fmt(AV_PIX_FMT_YUV420P, prev) {
            seen.push(d.fourcc);
            prev = Some(d);
        }
        assert_eq!(seen, vec![VA_FOURCC_I420, VA_FOURCC_YV12, VA_FOURCC_IYUV]);
        // NV12 has a single entry.
        assert_eq!(
            vaapi_format_from_pix_fmt(AV_PIX_FMT_NV12, None),
            Some(&VAAPI_FORMAT_MAP[0])
        );
        assert_eq!(vaapi_format_from_pix_fmt(AV_PIX_FMT_NONE, None), None);
    }

    #[test]
    fn device_context_new() {
        let va = Arc::new(MockVa::default());
        let ctx = VAAPIDeviceContext::new(
            AVVAAPIDeviceContext { display: 7, driver_quirks: 0 },
            va,
        );
        assert_eq!(ctx.p.display, 7);
        assert_eq!(ctx.nb_formats, 0);
        assert!(ctx.formats.is_empty());
    }

    #[test]
    fn drm_format_constants() {
        assert_eq!(DRM_FORMAT_R8, 0x2020_3852);
        assert_eq!(DRM_FORMAT_NV12, 0x3231_564E);
        assert_eq!(DRM_FORMAT_ARGB8888, 0x3432_5241);
        assert_eq!(DRM_FORMAT_XVYU12_16161616, 0x3633_5658);
        assert_eq!(DRM_FORMAT_MOD_INVALID, 0x00FF_FFFF_FFFF_FFFF);
        assert_eq!(VA_FOURCC_NV12, 0x3231_564E);
        assert_eq!(VA_FOURCC_Y210, 0x3031_3259);
    }

    /// Minimal mock backend for the unit tests (the full mock lives in the
    /// oracle test file).
    #[derive(Default)]
    struct MockVa;

    impl VaApi for MockVa {
        fn va_initialize(&self, _dpy: VADisplay, major: &mut i32, minor: &mut i32) -> VAStatus {
            *major = 1;
            *minor = 21;
            VA_STATUS_SUCCESS
        }
        fn va_terminate(&self, _dpy: VADisplay) -> VAStatus {
            VA_STATUS_SUCCESS
        }
        fn va_max_num_image_formats(&self, _dpy: VADisplay) -> i32 {
            0
        }
        fn va_query_image_formats(&self, _dpy: VADisplay, _f: &mut [VAImageFormat], _n: &mut i32) -> VAStatus {
            VA_STATUS_SUCCESS
        }
        fn va_query_vendor_string(&self, _dpy: VADisplay) -> Option<String> {
            None
        }
        fn va_query_surface_attributes(&self, _dpy: VADisplay, _c: VAConfigID, _a: Option<&mut [VASurfaceAttrib]>, _n: &mut u32) -> VAStatus {
            VA_STATUS_SUCCESS
        }
        fn va_create_surfaces(&self, _dpy: VADisplay, _rt: u32, _w: u32, _h: u32, _s: &mut [VASurfaceID], _n: u32, _a: &[VASurfaceAttrib]) -> VAStatus {
            VA_STATUS_SUCCESS
        }
        fn va_destroy_surfaces(&self, _dpy: VADisplay, _s: &[VASurfaceID]) -> VAStatus {
            VA_STATUS_SUCCESS
        }
        fn va_derive_image(&self, _dpy: VADisplay, _s: VASurfaceID, _i: &mut VAImage) -> VAStatus {
            VA_STATUS_SUCCESS
        }
        fn va_destroy_image(&self, _dpy: VADisplay, _i: VAImageID) -> VAStatus {
            VA_STATUS_SUCCESS
        }
        fn va_create_image(&self, _dpy: VADisplay, _f: &VAImageFormat, _w: i32, _h: i32, _i: &mut VAImage) -> VAStatus {
            VA_STATUS_SUCCESS
        }
        fn va_get_image(&self, _dpy: VADisplay, _s: VASurfaceID, _x: i32, _y: i32, _w: i32, _h: i32, _i: VAImageID) -> VAStatus {
            VA_STATUS_SUCCESS
        }
        fn va_put_image(&self, _dpy: VADisplay, _s: VASurfaceID, _i: VAImageID, _x: i32, _y: i32, _w: i32, _h: i32, _dx: i32, _dy: i32, _dw: i32, _dh: i32) -> VAStatus {
            VA_STATUS_SUCCESS
        }
        fn va_sync_surface(&self, _dpy: VADisplay, _s: VASurfaceID) -> VAStatus {
            VA_STATUS_SUCCESS
        }
        fn va_map_buffer2(&self, _dpy: VADisplay, _b: VABufferID, _f: u32) -> Result<Vec<u8>, VAStatus> {
            Ok(Vec::new())
        }
        fn va_unmap_buffer(&self, _dpy: VADisplay, _b: VABufferID, _d: Option<Vec<u8>>) -> VAStatus {
            VA_STATUS_SUCCESS
        }
        fn va_export_surface_handle(&self, _dpy: VADisplay, _s: VASurfaceID, _m: u32, _f: u32, _d: &mut VADRMPRIMESurfaceDescriptor) -> VAStatus {
            VA_STATUS_SUCCESS
        }
        fn va_acquire_buffer_handle(&self, _dpy: VADisplay, _b: VABufferID, _i: &mut VABufferInfo) -> VAStatus {
            VA_STATUS_SUCCESS
        }
        fn va_release_buffer_handle(&self, _dpy: VADisplay, _b: VABufferID) -> VAStatus {
            VA_STATUS_SUCCESS
        }
        fn va_set_error_callback(&self, _dpy: VADisplay, _c: Option<VaapiMessageCallback>) {}
        fn va_set_info_callback(&self, _dpy: VADisplay, _c: Option<VaapiMessageCallback>) {}
        fn va_set_driver_name(&self, _dpy: VADisplay, _n: &str) -> VAStatus {
            VA_STATUS_SUCCESS
        }
        fn va_error_str(&self, _s: VAStatus) -> String {
            String::new()
        }
        fn va_close_fd(&self, _fd: i32) {}
    }
}
